"""Two-phase incompressible saturation transport solvers (implicit & explicit).

Ports ``solvers/incomp/transport/{implicitTransport,explicitTransport}.m`` and
``solvers/incomp/transport/private/{computeTransportSourceTerm,assembleTransportSource,twophaseJacobian,newtonRaphson2ph}.m``
from MRST-2026a.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any, Callable, Optional, Sequence, Tuple

import numpy as np
from scipy.sparse import coo_matrix, csc_matrix
from scipy.sparse.linalg import spsolve

from pymrst.core.bc import BC, Source
from pymrst.core.grid import Grid, grid_cell_no
from pymrst.core.rock import Rock, perm_tensor, pore_volume
from pymrst.core.state import State
from pymrst.core.well import Well
from pymrst.incomp.fluid import get_incomp_props
from pymrst.units import atm, gravity
from pymrst.utils import accumarray

ArrayLike = Any


@dataclass
class TransportReport:
    """Convergence report from ``newton_raphson_2ph`` / ``implicit_transport``."""

    success: bool
    iterations: int
    wasted_iterations: int
    sub_steps: int
    failed_steps: int
    residual: float
    convergence_rate: float


def compute_transport_source_term(
    state: State,
    G: Grid,
    wells: Optional[Sequence[Well]] = None,
    src: Optional[Source] = None,
    bc: Optional[BC] = None,
    *,
    use_compi: bool = True,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """Collect cell source/sink rates and injection compositions from wells, ``src``, and ``bc``."""
    cell_parts = []
    flux_parts = []
    comp_parts = []

    if wells:
        w_cells = []
        w_flux = []
        w_comp = []
        for idx, w in enumerate(wells):
            w_cells.append(w.cells)
            w_flux.append(state.well_sol[idx].flux)
            if use_compi:
                if w.compi is None or w.compi.size == 0:
                    raise ValueError("Wells must have valid 'compi' when use_compi=True.")
                w_comp.append(np.tile(w.compi[:2].reshape(1, -1), (w.cells.size, 1)))
        cell_parts.append(np.concatenate(w_cells))
        flux_parts.append(np.concatenate(w_flux))
        if use_compi:
            comp_parts.append(np.vstack(w_comp))

    if src is not None and src.cell.size > 0:
        if use_compi and (src.sat is None or src.sat.size == 0):
            raise ValueError("Explicit sources must have valid 'sat' when use_compi=True.")
        cell_parts.append(src.cell)
        flux_parts.append(src.rate)
        if use_compi and src.sat is not None:
            comp_parts.append(src.sat)

    if bc is not None and bc.face.size > 0:
        if use_compi and (bc.sat is None or bc.sat.size == 0):
            raise ValueError("Boundary conditions must have valid 'sat' when use_compi=True.")
        N_bc = G.faces.neighbors[bc.face]
        if not np.all(np.sum(N_bc == -1, axis=1) == 1):
            raise ValueError("Boundary condition supplied on internal face.")
        bdry_cell = np.max(N_bc, axis=1)
        bc_flux_sign = 2.0 * (N_bc[:, 0] == -1).astype(np.float64) - 1.0

        types = np.asarray([t.lower() for t in bc.type])
        is_dir = types == "pressure"
        is_neu = types == "flux"

        bc_cells = np.concatenate([bdry_cell[is_dir], bdry_cell[is_neu]])
        bc_flux = np.concatenate(
            [bc_flux_sign[is_dir] * state.flux[bc.face[is_dir]], bc.value[is_neu]]
        )
        cell_parts.append(bc_cells)
        flux_parts.append(bc_flux)
        if use_compi and bc.sat is not None:
            order = np.concatenate([np.flatnonzero(is_dir), np.flatnonzero(is_neu)])
            comp_parts.append(bc.sat[order])

    if not cell_parts:
        return (
            np.empty(0, dtype=np.intp),
            np.empty(0, dtype=np.float64),
            np.empty((0, 0), dtype=np.float64) if use_compi else None,
        )

    q_cell = np.concatenate(cell_parts).astype(np.intp, copy=False)
    q_flux = np.concatenate(flux_parts).astype(np.float64, copy=False)
    if use_compi:
        widths = {c.shape[1] for c in comp_parts}
        if len(widths) != 1:
            raise ValueError("Incompatible injection composition column counts across sources.")
        q_comp = np.vstack(comp_parts)
    else:
        q_comp = None
    return q_cell, q_flux, q_comp


def assemble_transport_source(
    state: State,
    fluid: Any,
    q_terms: Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]],
    nc: int,
    *,
    use_compi: bool = True,
) -> np.ndarray:
    """Assemble net cell water-transport source vector ``q`` [m^3/s]."""
    q_cell, q_flux, q_comp = q_terms
    if q_cell.size == 0:
        return np.zeros(nc, dtype=np.float64)

    inj = np.zeros(nc, dtype=bool)
    prod = np.zeros(nc, dtype=bool)
    inj[q_cell[q_flux > 0.0]] = True
    prod[q_cell[q_flux < 0.0]] = True
    if np.any(inj & prod):
        raise ValueError("MRST does not support both injection and production in the same cell.")

    flux_scaled = q_flux.copy()
    if use_compi:
        if q_comp is None or q_comp.shape[0] != q_cell.size:
            raise ValueError("Must specify injection composition for every source term.")
        pos = flux_scaled > 0.0
        if np.any(pos):
            p_cell = (
                state.pressure[q_cell]
                if state.pressure is not None
                else np.full(q_cell.size, atm, dtype=np.float64)
            )
            tmp_state = State(pressure=p_cell, flux=np.empty(0), s=q_comp)
            _, kr, mu = get_incomp_props(tmp_state, fluid)
            m = kr / mu
            fw = m[:, 0] / np.sum(m, axis=1)
            flux_scaled[pos] *= fw[pos]

    return accumarray(q_cell, flux_scaled, size=nc)


def _compute_gravity_flux(
    G: Grid,
    cell_no: np.ndarray,
    cf: np.ndarray,
    rock: Rock,
    rho: np.ndarray,
    grav_vec: np.ndarray,
    trans: Optional[np.ndarray],
) -> np.ndarray:
    """Compute gravity flux ``(rho_w - rho_o) * n · K · g`` across faces."""
    g = grav_vec[: G.griddim] * float(rho[0] - rho[1])
    N = G.faces.neighbors
    nif = G.faces.num
    gflux = np.zeros(nif, dtype=np.float64)

    if float(np.linalg.norm(g)) == 0.0:
        return gflux

    if trans is None:
        K, r_idx, c_idx = perm_tensor(rock, G.griddim)
        if G.faces.normals is None:
            raise ValueError("Gravity flux requires computed face normals.")
        nKg = np.sum(G.faces.normals[cf][:, r_idx] * (K[cell_no] * g[c_idx]), axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            inv_sum = accumarray(cf, 1.0 / nKg, size=nif)
            gflux = np.where(inv_sum != 0.0, 2.0 / inv_sum, 0.0)
            gflux = np.nan_to_num(gflux)
        return gflux

    N_mod = N.copy()
    bnd = np.any(N_mod == -1, axis=1)
    if np.any(bnd):
        c_bnd = np.max(N_mod[bnd], axis=1)
        N_mod[bnd, 0] = c_bnd
        N_mod[bnd, 1] = c_bnd
    with np.errstate(divide="ignore", invalid="ignore"):
        inv_sum = accumarray(cf, 1.0 / np.asarray(trans, dtype=np.float64).ravel(), size=nif)
        harm_c = np.where(inv_sum != 0.0, 1.0 / inv_sum, 0.0)
        harm_c = np.nan_to_num(harm_c)
    C = G.cells.centroids[N_mod[:, 1]] - G.cells.centroids[N_mod[:, 0]]
    return harm_c * (C @ g)


def _upwind_indices(
    N_int: np.ndarray,
    dflux_int: np.ndarray,
    gflux_int: np.ndarray,
    mob: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Determine 0-based upwind cell indices ``(iw, io)`` on each internal face."""
    nf_int = N_int.shape[0]
    iw = np.full(nf_int, -1, dtype=np.intp)
    io = np.full(nf_int, -1, dtype=np.intp)

    # Water phase
    a_w = ~(dflux_int < 0.0) & ~(gflux_int < 0.0)
    b_w = ~(dflux_int > 0.0) & ~(gflux_int > 0.0)
    c_w = a_w | b_w
    Nw = N_int.copy()
    Nw[b_w] = Nw[b_w][:, [1, 0]]
    iw[c_w] = Nw[c_w, 0]

    # Oil phase
    a_o = ~(dflux_int < 0.0) & ~(gflux_int > 0.0)
    b_o = ~(dflux_int > 0.0) & ~(gflux_int < 0.0)
    c_o = a_o | b_o
    No = N_int.copy()
    No[b_o] = No[b_o][:, [1, 0]]
    io[c_o] = No[c_o, 0]

    # Counter-current faces where phase flux sign depends on opposing mobility
    ambig_w = iw < 0
    ambig_o = io < 0
    if np.any(ambig_w) or np.any(ambig_o):
        mw = np.zeros(nf_int, dtype=np.float64)
        mo = np.zeros(nf_int, dtype=np.float64)
        mw[~ambig_w] = mob[iw[~ambig_w], 0]
        mo[~ambig_o] = mob[io[~ambig_o], 1]

        vw = dflux_int + gflux_int * mo
        vo = dflux_int - gflux_int * mw

        if np.any(ambig_w):
            N_w2 = N_int[ambig_w].copy()
            flip_w = vw[ambig_w] < 0.0
            N_w2[flip_w] = N_w2[flip_w][:, [1, 0]]
            iw[ambig_w] = N_w2[:, 0]
        if np.any(ambig_o):
            N_o2 = N_int[ambig_o].copy()
            flip_o = vo[ambig_o] < 0.0
            N_o2[flip_o] = N_o2[flip_o][:, [1, 0]]
            io[ambig_o] = N_o2[:, 0]

    return iw, io


def twophase_jacobian(
    G: Grid,
    state: State,
    rock: Rock,
    fluid: Any,
    *,
    wells: Optional[Sequence[Well]] = None,
    src: Optional[Source] = None,
    bc: Optional[BC] = None,
    trans: Optional[np.ndarray] = None,
    grav_vec: Optional[ArrayLike] = None,
) -> Tuple[
    Callable[[State, State, float], np.ndarray],
    Callable[[State, State, float], csc_matrix],
    np.ndarray,
    np.ndarray,
]:
    """Return ``(Res, Jac, gflux, q)`` closures for implicit two-phase transport."""
    if not np.all(np.isfinite(state.flux)):
        raise ValueError("Passed state contains non-finite fluxes.")

    g_vec = gravity() if grav_vec is None else np.asarray(grav_vec, dtype=np.float64).ravel()
    q_terms = compute_transport_source_term(state, G, wells, src, bc, use_compi=True)
    q = assemble_transport_source(state, fluid, q_terms, G.cells.num, use_compi=True)

    rho, _, _ = get_incomp_props(state, fluid)
    cell_no = grid_cell_no(G)
    cf = G.cells.faces[:, 0]
    gflux = _compute_gravity_flux(G, cell_no, cf, rock, rho, g_vec, trans)

    N = G.faces.neighbors
    internal = np.all(N != -1, axis=1)
    ic1 = N[internal, 0]
    ic2 = N[internal, 1]
    N_int = N[internal]
    dflux = state.flux.copy()
    dflux_int = dflux[internal]
    gflux_int = gflux[internal]
    pv = pore_volume(G, rock)
    nc = G.cells.num

    def residual(res_sol: State, res_sol_0: State, dt: float) -> np.ndarray:
        _, kr, mu = get_incomp_props(res_sol, fluid, need_derivs=False)
        m = kr / mu
        f_cell = m[:, 0] / np.sum(m, axis=1)
        Q = np.maximum(q, 0.0) + np.minimum(q, 0.0) * f_cell

        iw, io = _upwind_indices(N_int, dflux_int, gflux_int, m)
        m_face = np.column_stack([m[iw, 0], m[io, 1]])
        f_face = m_face[:, 0] / np.sum(m_face, axis=1)
        v_water = f_face * (dflux_int + gflux_int * m_face[:, 1])

        div_vw = accumarray(
            np.concatenate([ic1, ic2]),
            np.concatenate([v_water, -v_water]),
            size=nc,
        )
        return (res_sol.s[:, 0] - res_sol_0.s[:, 0]) + (dt / pv) * (div_vw - Q)

    def jacobian(res_sol: State, res_sol_0: State, dt: float) -> csc_matrix:
        _, kr, mu, dkr = get_incomp_props(res_sol, fluid, need_derivs=True)
        m = kr / mu
        # Differentiate wrt s_w = s[:, 0], so d(kr_o)/d(s_w) = -d(kr_o)/d(s_o)
        dkr_sw = np.column_stack([dkr[:, 0], -dkr[:, -1]])
        dm = dkr_sw / mu

        iw, io = _upwind_indices(N_int, dflux_int, gflux_int, m)
        m_face = np.column_stack([m[iw, 0], m[io, 1]])
        mt_face = np.sum(m_face, axis=1)
        f_face = m_face / mt_face[:, None]

        dmw_fo = f_face[:, 1] * dm[iw, 0]
        dmo_fw = f_face[:, 0] * dm[io, 1]

        dvw_ds1 = (dflux_int + gflux_int * m_face[:, 1]) * dmw_fo / mt_face
        dvw_ds2 = -(dflux_int - gflux_int * m_face[:, 0]) * dmo_fw / mt_face

        dF_iw1 = (dt / pv[ic1]) * dvw_ds1
        dF_iw2 = (dt / pv[ic2]) * dvw_ds1
        dF_io1 = (dt / pv[ic1]) * dvw_ds2
        dF_io2 = (dt / pv[ic2]) * dvw_ds2

        mt_cell = np.sum(m, axis=1)
        f_cell = m / mt_cell[:, None]
        df = (f_cell[:, 1] * dm[:, 0] - f_cell[:, 0] * dm[:, 1]) / mt_cell
        diag_val = 1.0 - (dt / pv) * (np.minimum(q, 0.0) * df)

        cid = np.arange(nc, dtype=np.intp)
        rows = np.concatenate([cid, ic1, ic2, ic1, ic2])
        cols = np.concatenate([cid, iw, iw, io, io])
        vals = np.concatenate([diag_val, dF_iw1, -dF_iw2, dF_io1, -dF_io2])
        return coo_matrix((vals, (rows, cols)), shape=(nc, nc), dtype=np.float64).tocsc()

    return residual, jacobian, gflux, q


def _avg_convergence_rate(err_hist: Sequence[float]) -> float:
    """Estimate average nonlinear convergence order from residual history."""
    if len(err_hist) < 2:
        return float("nan")
    arr = np.asarray(err_hist, dtype=np.float64)
    if np.any(arr <= 0.0):
        return float("nan")
    x = np.log(arr)
    n = x.size - 1
    xbm = np.sum(x[:-1]) / n
    xbp = np.sum(x[1:]) / n
    x2bm = np.sum(x[:-1] * x[:-1]) / n
    x2b = np.sum(x[:-1] * x[1:]) / n
    den = x2bm - xbm * xbm
    if abs(den) > 0.0:
        return float(-(xbm * xbp - x2b) / den)
    return float("nan")


def newton_raphson_2ph(
    state: State,
    tf: float,
    F: Callable[[State, State, float], np.ndarray],
    Jac: Callable[[State, State, float], csc_matrix],
    update: Callable[[State, State, np.ndarray, float, float], Tuple[State, np.ndarray, float, bool]],
    *,
    nltol: float = 1.0e-6,
    maxnewt: int = 25,
    tsref: int = 12,
    lin_solve: Optional[Callable[[csc_matrix, np.ndarray], np.ndarray]] = None,
    init_state: Optional[State] = None,
) -> Tuple[State, TransportReport]:
    """Solve ``F(s, s0, dt) = 0`` over ``[0, tf]`` with adaptive substepping."""
    solve_fn = spsolve if lin_solve is None else lin_solve
    cur_state = state.copy()
    mints = float(tf) * (2.0 ** (-tsref))
    t = 0.0
    dt = float(tf)
    dtprev = -float(tf)
    count = 0

    iterations = 0
    wasted_iterations = 0
    sub_steps = 0
    failed_steps = 0
    err = float("inf")
    err_hist = [err]

    while t < tf and dt >= mints:
        dt = min(dt, tf - t)
        redo_newton = True
        sn = cur_state.copy()

        while redo_newton:
            sn_0 = cur_state.copy()
            sn = cur_state.copy()
            if init_state is None:
                sn.s[:, 0] = np.minimum(1.0, sn.s[:, 0] + 0.05)
                if sn.s.shape[1] > 1:
                    sn.s[:, 1] = 1.0 - sn.s[:, 0]
            else:
                sn.s = init_state.s.copy()

            res = F(sn, sn_0, dt)
            err = float(np.linalg.norm(res, np.inf))
            err_hist = [err]
            nwtfail = err > nltol
            linfail = False
            it = 0

            while nwtfail and (not linfail) and (it < maxnewt):
                J = Jac(sn, sn_0, dt)
                ds = -np.asarray(solve_fn(J, res), dtype=np.float64).ravel()
                sn, res, _, linfail = update(sn, sn_0, ds, dt, err)
                it += 1
                err = float(np.linalg.norm(res, np.inf))
                err_hist.append(err)
                nwtfail = err > nltol

            count -= 1
            if nwtfail:
                dt = dtprev if (count > 0 and dtprev > 0.0) else (dt / 2.0)
                count = 5
                failed_steps += 1
                wasted_iterations += it
                if dt < mints:
                    break
            else:
                redo_newton = False
                t += dt
                dtprev = -dt
                if t < tf and it <= 5 and count < 0:
                    dtprev = dt
                    dt = min(1.5 * dt, tf - t)
                    count = 5

        if redo_newton:
            break

        cur_state = sn
        iterations += it
        sub_steps += 1

    success = (not (t < tf)) and (not np.any(np.isnan(cur_state.s[:, 0])))
    if cur_state.s.shape[1] > 1:
        cur_state.s[:, 1] = 1.0 - cur_state.s[:, 0]

    report = TransportReport(
        success=success,
        iterations=iterations,
        wasted_iterations=wasted_iterations,
        sub_steps=sub_steps,
        failed_steps=failed_steps,
        residual=err,
        convergence_rate=_avg_convergence_rate(err_hist),
    )
    return cur_state, report


def implicit_transport(
    state: State,
    G: Grid,
    tf: float,
    rock: Rock,
    fluid: Any,
    *,
    wells: Optional[Sequence[Well]] = None,
    src: Optional[Source] = None,
    bc: Optional[BC] = None,
    trans: Optional[np.ndarray] = None,
    grav_vec: Optional[ArrayLike] = None,
    nltol: float = 1.0e-6,
    lstrials: int = 20,
    maxnewt: int = 25,
    tsref: int = 12,
    resred: float = 0.99,
    lin_solve: Optional[Callable[[csc_matrix, np.ndarray], np.ndarray]] = None,
    init_state: Optional[State] = None,
    return_report: bool = False,
) -> Any:
    """Solve two-phase saturation transport over ``tf`` [s] via backward Euler Newton."""
    if tf <= 0.0:
        raise ValueError("Time step tf must be positive.")
    if np.any(rock.poro <= 0.0) or np.any(rock.poro > 1.0):
        raise ValueError("rock.poro must lie in (0, 1].")
    if rock.ntg is not None and np.any(rock.ntg <= 0.0):
        raise ValueError("rock.ntg must be strictly positive.")
    if not np.all(np.isfinite(state.flux)):
        raise ValueError("All state.flux values must be finite.")

    F, Jac, _, _ = twophase_jacobian(
        G,
        state,
        rock,
        fluid,
        wells=wells,
        src=src,
        bc=bc,
        trans=trans,
        grav_vec=grav_vec,
    )

    def _linesearch(
        res_sol: State,
        s0_sol: State,
        ds: np.ndarray,
        dt_step: float,
        cur_err: float,
    ) -> Tuple[State, np.ndarray, float, bool]:
        target = resred * cur_err
        sn = res_sol.copy()
        res = F(sn, s0_sol, dt_step)
        alph = 1.0
        for i in range(lstrials):
            alph = 2.0 ** (-i)
            sn.s[:, 0] = np.clip(res_sol.s[:, 0] + alph * ds, 0.0, 1.0)
            if sn.s.shape[1] > 1:
                sn.s[:, 1] = 1.0 - sn.s[:, 0]
            res = F(sn, s0_sol, dt_step)
            if float(np.linalg.norm(res, np.inf)) < target:
                return sn, res, alph, False
        return sn, res, alph, True

    out_state, report = newton_raphson_2ph(
        state,
        tf,
        F,
        Jac,
        _linesearch,
        nltol=nltol,
        maxnewt=maxnewt,
        tsref=tsref,
        lin_solve=lin_solve,
        init_state=init_state,
    )
    if not report.success:
        warnings.warn("implicit_transport failed to compute time step.", UserWarning)
    return (out_state, report) if return_report else out_state


def _estimate_dt(
    G: Grid,
    state: State,
    rock: Rock,
    fluid: Any,
    flux: np.ndarray,
    gflux: np.ndarray,
    sources: np.ndarray,
) -> float:
    """Compute CFL-based stable explicit timestep bound."""
    _, kr, mu, dkr = get_incomp_props(state, fluid, need_derivs=True)
    mob = kr / mu
    dkr_sw = np.column_stack([dkr[:, 0], -dkr[:, -1]])
    dmob = dkr_sw / mu

    internal = np.all(G.faces.neighbors != -1, axis=1)
    N = G.faces.neighbors[internal]

    df_cell = (mob[:, 1] * dmob[:, 0] - mob[:, 0] * dmob[:, 1]) / (np.sum(mob, axis=1) ** 2)
    m_adv = np.max(np.abs(df_cell[N]), axis=1) if N.size else np.zeros(0, dtype=np.float64)
    wavespeed = float(np.max(np.abs(m_adv * flux[internal]))) if m_adv.size else 0.0

    # Gravity segregation wave speed
    s_grid = np.linspace(0.0, 1.0, 101)
    s_probe = State(
        pressure=np.full(101, atm, dtype=np.float64),
        flux=np.empty(0),
        s=np.column_stack([s_grid, 1.0 - s_grid]),
    )
    _, kr_loc, mu_loc = get_incomp_props(s_probe, fluid, need_derivs=False)
    m_loc = kr_loc / np.min(mu_loc)
    g_curve = (m_loc[:, 0] * m_loc[:, 1]) / np.sum(m_loc, axis=1)
    dg = float(np.max(np.abs(np.diff(g_curve)) / np.diff(s_grid)))
    grav_speed = float(np.max(np.abs(gflux[internal])) * dg) if np.any(internal) else 0.0

    pv = pore_volume(G, rock)
    src_rate = np.abs(sources)
    dt_face = float(np.min(pv) / max(wavespeed + grav_speed, 1e-30))
    dt_src = float(np.min(pv / np.where(src_rate > 0.0, src_rate, 1e-30))) if np.any(src_rate > 0.0) else np.inf
    return min(dt_face, dt_src)


def explicit_transport(
    state: State,
    G: Grid,
    tf: float,
    rock: Rock,
    fluid: Any,
    *,
    wells: Optional[Sequence[Well]] = None,
    src: Optional[Source] = None,
    bc: Optional[BC] = None,
    trans: Optional[np.ndarray] = None,
    grav_vec: Optional[ArrayLike] = None,
    dt: Optional[float] = None,
    dt_factor: float = 0.5,
    max_dt: float = float("inf"),
    satwarn: Optional[float] = None,
) -> State:
    """Solve two-phase saturation transport over ``tf`` [s] via explicit forward Euler."""
    if tf <= 0.0:
        raise ValueError("Time step tf must be positive.")
    tol_sat = float(np.sqrt(np.finfo(np.float64).eps)) if satwarn is None else float(satwarn)

    out = state.copy()
    F, _, gflux, q = twophase_jacobian(
        G,
        out,
        rock,
        fluid,
        wells=wells,
        src=src,
        bc=bc,
        trans=trans,
        grav_vec=grav_vec,
    )

    t = 0.0
    s = out.s[:, 0].copy()
    while t < tf:
        if dt is None:
            dt_step = min(max_dt, dt_factor * _estimate_dt(G, out, rock, fluid, out.flux, gflux, q))
        else:
            dt_step = float(dt)
        dt_step = min(tf - t, dt_step)

        s = s - F(out, out, dt_step)
        t += dt_step

        if np.any(s < -tol_sat) or np.any(s > 1.0 + tol_sat):
            warnings.warn("Explicit transport saturation exceeded [0, 1] tolerance; clamping.", UserWarning)
        s = np.clip(s, 0.0, 1.0)
        out.s[:, 0] = s
        if out.s.shape[1] > 1:
            out.s[:, 1] = 1.0 - s

    if np.any(np.isnan(out.s)):
        raise RuntimeError("explicit_transport: Transport step failed (NaN saturation).")
    return out


__all__ = [
    "TransportReport",
    "compute_transport_source_term",
    "assemble_transport_source",
    "twophase_jacobian",
    "newton_raphson_2ph",
    "implicit_transport",
    "explicit_transport",
]
