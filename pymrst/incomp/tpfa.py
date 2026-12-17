"""Incompressible Two-Point Flux Approximation (TPFA) pressure solver.

Ports ``solvers/incomp/{computePressureRHS,computeIncompWellPressureDrop,capPressureRHS,incompTPFA}.m``
from MRST-2026a.
"""

from __future__ import annotations

from typing import Any, Callable, Optional, Sequence, Tuple

import numpy as np
from scipy.sparse import bmat, coo_matrix, csc_matrix, diags
from scipy.sparse.linalg import spsolve

from pymrst.core.bc import BC, Source
from pymrst.core.grid import Grid, grid_cell_no
from pymrst.core.state import State, WellSol
from pymrst.core.well import Well
from pymrst.incomp.fluid import get_incomp_props
from pymrst.units import gravity
from pymrst.utils import accumarray

ArrayLike = Any


def _dynamic_quantities(state: State, fluid: Any) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute cell phase mobilities, fractional-flow weighted density, and phase densities."""
    rho, kr, mu = get_incomp_props(state, fluid)
    mob = kr / mu
    totmob = np.sum(mob, axis=1)
    omega = (mob @ rho) / totmob
    return mob, omega, rho


def compute_pressure_rhs(
    G: Grid,
    omega: np.ndarray,
    bc: Optional[BC] = None,
    src: Optional[Source] = None,
    *,
    grav_vec: Optional[ArrayLike] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute pressure-equation RHS contributions ``(ff, gg, hh, gp, dF, dC)``."""
    nc = G.cells.num
    nf = G.faces.num
    dim = G.griddim
    g_vec = gravity() if grav_vec is None else np.asarray(grav_vec, dtype=np.float64).ravel()

    cell_no = grid_cell_no(G)
    cf = G.cells.faces[:, 0]

    if float(np.linalg.norm(g_vec[:dim])) > 0.0:
        if G.faces.centroids is None or G.cells.centroids is None:
            raise ValueError("Gravity pressure term requires computed grid centroids.")
        cvec = G.faces.centroids[cf] - G.cells.centroids[cell_no]
        gp = omega[cell_no] * (cvec @ g_vec[:dim])
    else:
        gp = np.zeros(cf.size, dtype=np.float64)

    ff = np.zeros(cf.size, dtype=np.float64)
    gg = np.zeros(nc, dtype=np.float64)
    hh = np.zeros(nf, dtype=np.float64)

    if src is not None and src.cell.size > 0:
        if np.any(src.cell < 0) or np.any(src.cell >= nc):
            raise ValueError("Source terms refer to cells outside grid.")
        gg += accumarray(src.cell, src.rate, size=nc)

    dF = np.zeros(nf, dtype=bool)
    dC = np.empty(0, dtype=np.float64)

    if bc is not None and bc.face.size > 0:
        if np.any(bc.face < 0) or np.any(bc.face >= nf):
            raise ValueError("Boundary condition refers to face outside grid.")
        if np.any(accumarray(bc.face, 1.0, size=nf) > 1.0):
            raise ValueError("Repeated faces in boundary condition.")

        types = np.asarray([t.lower() for t in bc.type])
        is_press = types == "pressure"
        if np.any(is_press):
            p_faces = bc.face[is_press]
            p_vals = bc.value[is_press]
            dir_val_by_face = np.zeros(nf, dtype=np.float64)
            dir_val_by_face[p_faces] = p_vals
            dF[p_faces] = True

            mask_hf = dF[cf]
            ff[mask_hf] = -dir_val_by_face[cf[mask_hf]]
            # Ordered by ascending face index to match boolean indexing fpress[dF] = dC
            dC = dir_val_by_face[dF]

        is_flux = types == "flux"
        if np.any(is_flux):
            hh[bc.face[is_flux]] = -bc.value[is_flux]

    return ff, gg, hh, gp, dF, dC


def compute_incomp_well_pressure_drop(
    w: Well,
    mob: np.ndarray,
    rho: np.ndarray,
    g_norm: float,
) -> np.ndarray:
    """Compute wellbore hydrostatic pressure drop ``dp`` from ``ref_depth``."""
    n_ph = int(rho.size)
    is_injector = (w.sign > 0) or (w.type.lower() == "rate" and w.val > 0.0)
    if is_injector:
        n_use = min(n_ph, w.compi.size)
        rho_mix = float(np.dot(rho[:n_use], w.compi[:n_use]))
    else:
        n_use = min(n_ph, mob.shape[1])
        mob_w = mob[w.cells]
        tot_w = np.sum(mob_w, axis=1, keepdims=True)
        frac = mob_w / tot_w
        rho_mix = float(np.sum(w.WI * (frac[:, :n_use] @ rho[:n_use])) / np.sum(w.WI))
    return float(g_norm) * (w.dZ * rho_mix)


def cap_pressure_rhs(
    G: Grid,
    mob: np.ndarray,
    pc: np.ndarray,
    pc_form: str = "nonwetting",
) -> np.ndarray:
    """Compute half-face capillary pressure contribution to pressure RHS."""
    if not np.any(np.abs(pc) > 0.0):
        return np.zeros(G.cells.faces.shape[0], dtype=np.float64)

    N = G.faces.neighbors
    cell_no = grid_cell_no(G)
    cf = G.cells.faces[:, 0]

    internal = np.all(N != -1, axis=1)
    pcf = np.zeros(G.faces.num, dtype=np.float64)
    pos_0 = N[:, 0] >= 0
    pos_1 = N[:, 1] >= 0
    pcf[pos_0] += pc[N[pos_0, 0]]
    pcf[pos_1] += pc[N[pos_1, 1]]
    pcf[internal] *= 0.5

    totmob = np.sum(mob, axis=1)
    dpc = pc[cell_no] - pcf[cf]

    form = pc_form.lower()
    if form == "wetting":
        return (mob[cell_no, 1] / totmob[cell_no]) * dpc
    if form == "nonwetting":
        return -(mob[cell_no, 0] / totmob[cell_no]) * dpc
    if form in ("symmetric", "symetric"):
        return ((mob[cell_no, 1] - mob[cell_no, 0]) / totmob[cell_no]) * dpc
    raise ValueError(f"Unknown capillary pressure formulation {pc_form!r}.")


def _compute_eff_trans(
    T: np.ndarray,
    cell_no: np.ndarray,
    cf: np.ndarray,
    N: np.ndarray,
    totmob: np.ndarray,
    use_trans: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute mobility-weighted half-face ``T_eff`` and harmonic/averaged face ``ft``."""
    nif = N.shape[0]
    if use_trans:
        if T.size != nif:
            raise ValueError(f"Expected {nif} face transmissibilities, got {T.size}.")
        ncount = np.sum(N >= 0, axis=1).astype(np.float64)
        fmob = accumarray(cf, totmob[cell_no], size=nif) / ncount
        ft = T * fmob
        th = ft * ncount
        T_eff = th[cf]
        return T_eff, ft

    if T.size != cell_no.size:
        raise ValueError(f"Expected {cell_no.size} half-face transmissibilities, got {T.size}.")
    T_eff = T * totmob[cell_no]
    with np.errstate(divide="ignore", invalid="ignore"):
        inv_sum = accumarray(cf, 1.0 / T_eff, size=nif)
        ft = np.where(inv_sum != 0.0, 1.0 / inv_sum, 0.0)
        ft = np.nan_to_num(ft)
    return T_eff, ft


def incomp_tpfa(
    state: State,
    G: Grid,
    T: np.ndarray,
    fluid: Any,
    *,
    bc: Optional[BC] = None,
    src: Optional[Source] = None,
    wells: Optional[Sequence[Well]] = None,
    lin_solve: Optional[Callable[[csc_matrix, np.ndarray], np.ndarray]] = None,
    matrix_output: bool = False,
    grav_vec: Optional[ArrayLike] = None,
    pc_form: str = "nonwetting",
    reduce: bool = False,
    use_trans: bool = False,
) -> State:
    """Solve incompressible two-phase pressure equation with TPFA."""
    out = state.copy()
    g_vec = gravity() if grav_vec is None else np.asarray(grav_vec, dtype=np.float64).ravel()
    g_norm = float(np.linalg.norm(g_vec))

    N = G.faces.neighbors
    cell_no = grid_cell_no(G)
    cf = G.cells.faces[:, 0]
    nif = G.faces.num
    nc = G.cells.num
    w_list = list(wells) if wells else []
    nw = len(w_list)

    if len(out.well_sol) != nw:
        out.well_sol = [
            WellSol(flux=np.zeros(w.cells.size, dtype=np.float64), pressure=float(out.pressure[0]))
            for w in w_list
        ]

    mob, omega, rho = _dynamic_quantities(out, fluid)
    totmob = np.sum(mob, axis=1)

    T_eff, ft = _compute_eff_trans(
        np.asarray(T, dtype=np.float64).ravel(), cell_no, cf, N, totmob, use_trans
    )

    internal = np.all(N != -1, axis=1)
    ff, gg, hh, gp, dF, dC = compute_pressure_rhs(G, omega, bc, src, grav_vec=g_vec)

    if getattr(fluid, "pc_fn", None) is not None:
        pc = fluid.pc_fn(out)
        if np.any(np.abs(pc) > 0.0):
            gp = gp + cap_pressure_rhs(G, mob, pc, pc_form)

    sgn = 2.0 * (N[cf, 0] == cell_no).astype(np.float64) - 1.0
    j = internal[cf] | dF[cf]
    fg = accumarray(cf[j], gp[j] * sgn[j], size=nif)

    rhs_cells = (
        accumarray(cell_no, -ft[cf] * (sgn * fg[cf] + ff), size=nc)
        + gg
        + accumarray(cell_no, -hh[cf], size=nc)
    )

    d_well = np.zeros(nc, dtype=np.float64)
    rhs_wells = np.zeros(nw, dtype=np.float64)
    C_rows = []
    C_cols = []
    C_vals = []
    D_diag = np.zeros(nw, dtype=np.float64)

    for k, w in enumerate(w_list):
        wc = w.cells
        wi = w.WI * totmob[wc]
        dp = compute_incomp_well_pressure_drop(w, mob, rho, g_norm)
        d_well[wc] += wi
        out.well_sol[k].cdp = dp

        w_type = w.type.lower()
        if w_type == "bhp":
            ww = float(np.max(wi))
            rhs_wells[k] = ww * w.val
            rhs_cells[wc] += wi * (w.val + dp)
            D_diag[k] = ww
        elif w_type == "rate":
            rhs_wells[k] = w.val - float(np.dot(wi, dp))
            rhs_cells[wc] += wi * dp
            C_rows.append(np.full(wc.size, k, dtype=np.intp))
            C_cols.append(wc)
            C_vals.append(-wi)
            D_diag[k] = float(np.sum(wi))
        else:
            raise ValueError(f"Unsupported well type {w.type!r}.")

    d_diag = (
        d_well
        + accumarray(cell_no[dF[cf]], T_eff[dF[cf]], size=nc)
        + accumarray(
            np.concatenate([N[internal, 0], N[internal, 1]]),
            np.concatenate([ft[internal], ft[internal]]),
            size=nc,
        )
    )

    I_idx = np.concatenate([N[internal, 0], N[internal, 1], np.arange(nc, dtype=np.intp)])
    J_idx = np.concatenate([N[internal, 1], N[internal, 0], np.arange(nc, dtype=np.intp)])
    V_val = np.concatenate([-ft[internal], -ft[internal], d_diag])
    A_cc = coo_matrix((V_val, (I_idx, J_idx)), shape=(nc, nc), dtype=np.float64).tocsc()

    if nw > 0:
        if C_rows:
            C = coo_matrix(
                (np.concatenate(C_vals), (np.concatenate(C_rows), np.concatenate(C_cols))),
                shape=(nw, nc),
                dtype=np.float64,
            ).tocsc()
        else:
            C = csc_matrix((nw, nc), dtype=np.float64)
        D = diags(D_diag, offsets=0, shape=(nw, nw), format="csc", dtype=np.float64)
        A = bmat([[A_cc, C.T], [C, D]], format="csc", dtype=np.float64)
        rhs = np.concatenate([rhs_cells, rhs_wells])
    else:
        C = csc_matrix((0, nc), dtype=np.float64)
        D = csc_matrix((0, 0), dtype=np.float64)
        A = A_cc
        rhs = rhs_cells

    # Pure-Neumann / rate-only pressure reference pinning (incompTPFA.m L316-323)
    if (not np.any(dF)) and (not any(w.type.lower() == "bhp" for w in w_list)):
        A_lil = A.tolil()
        if A_lil[0, 0] > 0.0:
            A_lil[0, 0] = 2.0 * A_lil[0, 0]
        else:
            diag_vals = A.diagonal()
            j_pin = int(np.argmax(diag_vals))
            A_lil[j_pin, j_pin] = 2.0 * A_lil[j_pin, j_pin]
        A = A_lil.tocsc()

    if matrix_output:
        out.A = A
        out.rhs = rhs

    solve_fn = spsolve if lin_solve is None else lin_solve
    if reduce and nw > 0:
        d_inv = 1.0 / D_diag
        A_cc_pin = A[:nc, :nc].tocsc()
        rhs_r = rhs[:nc] - C.T @ (d_inv * rhs[nc:])
        A_r = (A_cc_pin - C.T @ (diags(d_inv, format="csc") @ C)).tocsc()
        if matrix_output:
            out.A = A_r
            out.rhs = rhs_r
        p_r = np.asarray(solve_fn(A_r, rhs_r), dtype=np.float64).ravel()
        p_w = d_inv * (rhs[nc:] - C @ p_r)
        p = np.concatenate([p_r, p_w])
    else:
        p = np.asarray(solve_fn(A, rhs), dtype=np.float64).ravel()

    # Reconstruct face pressures and Darcy fluxes
    fpress_num = accumarray(cf, (p[cell_no] + gp) * T_eff, size=nif)
    fpress_den = accumarray(cf, T_eff, size=nif)
    fpress = np.where(
        fpress_den != 0.0,
        fpress_num / np.where(fpress_den != 0.0, fpress_den, 1.0),
        0.0,
    )
    bnd = np.any(N == -1, axis=1)
    if np.any(bnd):
        ft_bnd = np.where(ft[bnd] != 0.0, ft[bnd], 1.0)
        fpress[bnd] = fpress[bnd] - np.where(ft[bnd] != 0.0, hh[bnd] / ft_bnd, 0.0)
    fpress[dF] = dC

    flux = np.zeros(nif, dtype=np.float64)
    ni = N[internal]
    flux[internal] = -ft[internal] * (p[ni[:, 1]] - p[ni[:, 0]] - fg[internal])
    if np.any(~internal):
        ext = ~internal
        sgn_ext = 2.0 * (N[ext, 1] == -1).astype(np.float64) - 1.0
        c_ext = np.max(N[ext], axis=1)
        fg_all = accumarray(cf, gp, size=nif)
        flux[ext] = -sgn_ext * ft[ext] * (fpress[ext] - p[c_ext] - fg_all[ext])

    out.pressure = p[:nc].copy()
    out.flux = flux
    out.face_pressure = fpress

    for k, w in enumerate(w_list):
        wc = w.cells
        dp = out.well_sol[k].cdp
        out.well_sol[k].flux = w.WI * totmob[wc] * (p[nc + k] + dp - p[wc])
        out.well_sol[k].pressure = float(p[nc + k])

    return out


__all__ = [
    "compute_pressure_rhs",
    "compute_incomp_well_pressure_drop",
    "cap_pressure_rhs",
    "incomp_tpfa",
]
