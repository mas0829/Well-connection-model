"""Eclipse well schedule conversion, equilibrium state initialization, and problem setup.

Ports ``model-io/deckformat/params/wells_and_bc/processWells.m``,
``autodiff/ad-core/utils/{convertDeckScheduleToMRST,makeScheduleConsistent}.m``,
``autodiff/ad-core/initialization/{initStateDeck,initializeEquilibriumPressures,initializeEquilibriumSaturations,initEclipseProblemAD}.m``
from MRST-2026a.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.integrate import solve_ivp

from pymrst.ad.adi import value
from pymrst.ad.fluid import ADIFluid
from pymrst.ad.oilwater import TwoPhaseOilWaterModel
from pymrst.ad.solver import Control, Schedule, StepSpec
from pymrst.core.geometry import compute_geometry
from pymrst.core.grid import Grid, cart_to_active
from pymrst.core.rock import Rock, compress_rock
from pymrst.core.state import State, init_res_sol, init_state
from pymrst.core.well import Well, add_well, compute_well_index
from pymrst.io.deck import (
    convert_deck_units,
    read_eclipse_deck,
    replace_deck_permeability,
)
from pymrst.io.fluid import init_deck_adi_fluid
from pymrst.io.grdecl import init_eclipse_grid, init_eclipse_rock
from pymrst.units import atm, barsa, ft, gravity

ArrayLike = Any


def _project_compi(compi3: Sequence[float], phases: str) -> np.ndarray:
    """Project 3-phase ``[W, O, G]`` composition onto active model ``phases``."""
    idx_map = {"W": 0, "O": 1, "G": 2}
    vec = np.array([compi3[idx_map[ch]] for ch in phases.upper()], dtype=np.float64)
    s = float(np.sum(vec))
    return vec / s if s > 0.0 else np.ones_like(vec) / float(vec.size)


def _unique_last_preserve_order(cells: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return unique elements keeping last occurrence, sorted by retained index."""
    if cells.size == 0:
        return cells, np.empty(0, dtype=np.intp)
    _, rev_idx = np.unique(cells[::-1], return_index=True)
    last_idx = (cells.size - 1) - rev_idx
    last_idx = np.sort(last_idx)
    return cells[last_idx], last_idx


def _build_single_well(
    W: List[Well],
    G: Grid,
    rock: Rock,
    comp_rows: List[List[Any]],
    wspec_row: List[Any],
    *,
    wtype: str,
    val: float,
    compi: np.ndarray,
    sign: int,
    status: bool,
    lims: Dict[str, float],
    inner_product: str,
    cell_dims_arr: Optional[np.ndarray],
) -> List[Well]:
    """Construct and append one ``Well`` from grouped ``COMPDAT`` and ``WELSPECS`` records."""
    nx, ny, _ = G.cart_dims
    name = str(wspec_row[0])
    i_heel = int(wspec_row[2])
    j_heel = int(wspec_row[3])
    ref_depth_raw = float(wspec_row[4])

    perf_chunks: List[np.ndarray] = []
    dir_chunks: List[str] = []
    kh_chunks: List[float] = []
    wi_chunks: List[float] = []
    diam_chunks: List[float] = []
    skin_chunks: List[float] = []
    cstat_chunks: List[bool] = []

    for row in comp_rows:
        ci = i_heel if int(row[1]) < 1 else int(row[1])
        cj = j_heel if int(row[2]) < 1 else int(row[2])
        k1 = int(row[3])
        k2 = int(row[4])
        ks = np.arange(k1 - 1, k2, dtype=np.intp)
        cart_idx = (ci - 1) + nx * ((cj - 1) + ny * ks)
        active = cart_to_active(G, cart_idx, drop_inactive=True)
        nperf = int(active.size)
        if nperf == 0:
            continue

        perf_chunks.append(active)
        wdir = str(row[12]).upper()
        if wdir not in ("X", "Y", "Z"):
            wdir = "Z"
        dir_chunks.extend([wdir] * nperf)
        wi_val = float(row[7])
        wi_chunks.extend([-1.0 if wi_val <= 0.0 else wi_val] * nperf)
        diam_val = float(row[8])
        diam_chunks.extend([1.0 * ft if diam_val <= 0.0 else diam_val] * nperf)
        kh_val = float(row[9])
        kh_chunks.extend([-1.0 if kh_val <= 0.0 else kh_val] * nperf)
        skin_chunks.extend([float(row[10])] * nperf)
        flag = str(row[5]).upper()
        cstat_chunks.extend([flag not in ("SHUT", "HEAT")] * nperf)

    if not perf_chunks:
        return W

    perf_all = np.concatenate(perf_chunks)
    if np.isnan(ref_depth_raw):
        ref_depth = float(np.min(G.cells.centroids[perf_all, 2]))
    else:
        ref_depth = ref_depth_raw

    perf, ia = _unique_last_preserve_order(perf_all)
    wdir_arr = [dir_chunks[idx] for idx in ia]
    wi_arr = np.array([wi_chunks[idx] for idx in ia], dtype=np.float64)
    diam_arr = np.array([diam_chunks[idx] for idx in ia], dtype=np.float64)
    kh_arr = np.array([kh_chunks[idx] for idx in ia], dtype=np.float64)
    skin_arr = np.array([skin_chunks[idx] for idx in ia], dtype=np.float64)
    cstatus_arr = np.array([cstat_chunks[idx] for idx in ia], dtype=bool)

    return add_well(
        W,
        G,
        rock,
        perf,
        inner_product=inner_product,
        direction=wdir_arr,
        name=name,
        radius=diam_arr / 2.0,
        well_type=wtype,
        val=val,
        comp_i=compi,
        wi=wi_arr,
        kh=kh_arr,
        skin=skin_arr,
        ref_depth=ref_depth,
        sign=sign,
        status=status,
        cell_dims_arr=cell_dims_arr,
        lims=lims,
        heel=(i_heel, j_heel),
        cstatus=cstatus_arr,
    )


def process_wells(
    G: Grid,
    rock: Rock,
    control: Dict[str, Any],
    *,
    phases: str = "WO",
    inner_product: str = "ip_tpf",
    cell_dims_arr: Optional[np.ndarray] = None,
) -> List[Well]:
    """Construct ``Well`` list for a single Eclipse control period.

    Ports ``model-io/deckformat/params/wells_and_bc/processWells.m``.
    """
    wspecs = control.get("WELSPECS", [])
    if not wspecs:
        return []

    nz = int(G.cart_dims[2]) if len(G.cart_dims) >= 3 else 1
    wspec_map: Dict[str, List[Any]] = {str(r[0]): r for r in wspecs}

    comp_by_well: Dict[str, List[List[Any]]] = {}
    for row in control.get("COMPDAT", []):
        comp_by_well.setdefault(str(row[0]), []).append(list(row))

    # Default completion spanning all layers if well omitted from COMPDAT
    for wname in wspec_map:
        if wname not in comp_by_well:
            comp_by_well[wname] = [
                [wname, -1, -1, 1, nz, "OPEN", 0, 0.0, 0.1, -1.0, 0.0, "Default", "Z", -1.0]
            ]

    W: List[Well] = []

    # 1. Injectors (WCONINJ, WCONINJE, WCONINJH)
    for row in control.get("WCONINJ", []):
        nm = str(row[0])
        status = str(row[2]).upper() == "OPEN"
        wtype = str(row[3]).lower()
        val_map = {"rate": row[4], "resv": row[5], "bhp": row[8], "thp": row[9]}
        if wtype not in val_map:
            continue
        ph = str(row[1]).lower()[0]
        compi_map = {"w": [1.0, 0.0, 0.0], "o": [0.0, 1.0, 0.0], "g": [0.0, 0.0, 1.0]}
        if ph not in compi_map:
            continue
        W = _build_single_well(
            W,
            G,
            rock,
            comp_by_well[nm],
            wspec_map[nm],
            wtype=wtype,
            val=float(val_map[wtype]),
            compi=_project_compi(compi_map[ph], phases),
            sign=1,
            status=status,
            lims={"rate": float(row[4]), "bhp": float(row[8]), "thp": float(row[9])},
            inner_product=inner_product,
            cell_dims_arr=cell_dims_arr,
        )

    for row in control.get("WCONINJE", []):
        nm = str(row[0])
        status = str(row[2]).upper() == "OPEN"
        wtype = str(row[3]).lower()
        val_map = {"rate": row[4], "resv": row[5], "bhp": row[6], "thp": row[7]}
        val = float(val_map.get(wtype, 0.0))
        ph = str(row[1]).lower()[0]
        compi_map = {"w": [1.0, 0.0, 0.0], "o": [0.0, 1.0, 0.0], "g": [0.0, 0.0, 1.0]}
        if ph not in compi_map:
            continue
        bhp_lim = 6895.0 * barsa if np.isnan(row[6]) else float(row[6])
        W = _build_single_well(
            W,
            G,
            rock,
            comp_by_well[nm],
            wspec_map[nm],
            wtype=wtype,
            val=val,
            compi=_project_compi(compi_map[ph], phases),
            sign=1,
            status=status,
            lims={"rate": float(row[4]), "bhp": bhp_lim, "thp": float(row[7])},
            inner_product=inner_product,
            cell_dims_arr=cell_dims_arr,
        )

    for row in control.get("WCONINJH", []):
        nm = str(row[0])
        status = str(row[2]).upper() == "OPEN"
        ph = str(row[1]).lower()[0]
        compi_map = {"w": [1.0, 0.0, 0.0], "o": [0.0, 1.0, 0.0], "g": [0.0, 0.0, 1.0]}
        if ph not in compi_map:
            continue
        W = _build_single_well(
            W,
            G,
            rock,
            comp_by_well[nm],
            wspec_map[nm],
            wtype="rate",
            val=float(row[3]),
            compi=_project_compi(compi_map[ph], phases),
            sign=1,
            status=status,
            lims={"rate": float(row[3]), "bhp": 6895.0 * barsa},
            inner_product=inner_product,
            cell_dims_arr=cell_dims_arr,
        )

    # 2. Producers (WCONHIST, WCONPROD)
    for row in control.get("WCONHIST", []):
        nm = str(row[0])
        status = str(row[1]).upper() == "OPEN"
        wtype = str(row[2]).lower()
        if wtype == "orat":
            val, compi3 = -float(row[3]), [0.0, 1.0, 0.0]
        elif wtype == "wrat":
            val, compi3 = -float(row[4]), [1.0, 0.0, 0.0]
        elif wtype == "grat":
            val, compi3 = -float(row[5]), [0.0, 0.0, 1.0]
        elif wtype == "lrat":
            rates = -np.array([float(row[3]), float(row[4])], dtype=np.float64)
            val = float(np.sum(rates))
            compi3 = [rates[0] / val, rates[1] / val, 0.0] if val != 0.0 else [0.5, 0.5, 0.0]
        elif wtype == "bhp":
            val, compi3 = float(row[9]), [0.0, 1.0, 0.0]
        else:
            val, compi3 = 0.0, [0.0, 1.0, 0.0]
        lims = {
            "orat": -float(row[3]) if wtype == "orat" else -float("inf"),
            "wrat": -float(row[4]) if wtype == "wrat" else -float("inf"),
            "grat": -float(row[5]) if wtype == "grat" else -float("inf"),
            "lrat": -(float(row[3]) + float(row[4])) if wtype == "lrat" else -float("inf"),
            "bhp": float(row[9]) if wtype == "bhp" else 1.0 * atm,
        }
        W = _build_single_well(
            W,
            G,
            rock,
            comp_by_well[nm],
            wspec_map[nm],
            wtype=wtype,
            val=val,
            compi=_project_compi(compi3, phases),
            sign=-1,
            status=status,
            lims=lims,
            inner_product=inner_product,
            cell_dims_arr=cell_dims_arr,
        )

    for row in control.get("WCONPROD", []):
        nm = str(row[0])
        status = str(row[1]).upper() == "OPEN"
        wtype = str(row[2]).lower()
        if wtype == "orat":
            val, compi3 = -float(row[3]), [0.0, 1.0, 0.0]
        elif wtype == "wrat":
            val, compi3 = -float(row[4]), [1.0, 0.0, 0.0]
        elif wtype == "grat":
            val, compi3 = -float(row[5]), [0.0, 0.0, 1.0]
        elif wtype == "lrat":
            val, compi3 = -float(row[6]), [1.0, 1.0, 0.0]
        elif wtype == "resv":
            val, compi3 = -float(row[7]), [1.0, 1.0, 1.0]
        elif wtype == "bhp":
            val = 1.0 * atm if np.isnan(row[8]) else float(row[8])
            compi3 = [1.0, 1.0, 1.0]
        elif wtype == "thp":
            val, compi3 = float(row[9]), [1.0, 1.0, 1.0]
        else:
            val, compi3 = 0.0, [0.0, 1.0, 0.0]

        bhp_lim = 1.0 * atm if np.isnan(row[8]) else float(row[8])
        lims = {
            "orat": -float(row[3]),
            "wrat": -float(row[4]),
            "grat": -float(row[5]),
            "lrat": -float(row[6]),
            "bhp": bhp_lim,
            "thp": float(row[9]),
        }
        W = _build_single_well(
            W,
            G,
            rock,
            comp_by_well[nm],
            wspec_map[nm],
            wtype=wtype,
            val=val,
            compi=_project_compi(compi3, phases),
            sign=-1,
            status=status,
            lims=lims,
            inner_product=inner_product,
            cell_dims_arr=cell_dims_arr,
        )

    return W


def _reorder_well_perforations(w: Well, sort_ix: np.ndarray) -> None:
    """Apply permutation ``sort_ix`` to per-perforation arrays on ``w`` in-place."""
    w.cells = w.cells[sort_ix]
    w.WI = w.WI[sort_ix]
    w.dZ = w.dZ[sort_ix]
    w.dir = [w.dir[int(i)] for i in sort_ix]
    w.r = w.r[sort_ix]
    if w.rR is not None:
        w.rR = w.rR[sort_ix]
    w.cstatus = w.cstatus[sort_ix]


def _make_schedule_consistent(
    G: Grid,
    controls: List[Control],
    raw_controls: List[Dict[str, Any]],
) -> List[Control]:
    """Align well names, perforation lists, depth ordering, and ``ref_depth`` across controls.

    Ports ``autodiff/ad-core/utils/makeScheduleConsistent.m``.
    """
    if not controls:
        return controls

    all_names = sorted({w.name for ctrl in controls for w in (ctrl.W or [])})
    if not all_names:
        return controls

    # Superset of cells per well preserving encounter order
    cells_superset: Dict[str, List[int]] = {nm: [] for nm in all_names}
    first_active: Dict[str, Well] = {}
    for ctrl in controls:
        for w in (ctrl.W or []):
            seen = set(cells_superset[w.name])
            for c in w.cells.tolist():
                if c not in seen:
                    cells_superset[w.name].append(c)
                    seen.add(c)
            if w.name not in first_active and w.status:
                first_active[w.name] = w

    z_all = G.cells.centroids[:, 2]
    out_controls: List[Control] = []
    for ctrl in controls:
        w_map = {w.name: w for w in (ctrl.W or [])}
        aligned: List[Well] = []
        for nm in all_names:
            global_cells = np.asarray(cells_superset[nm], dtype=np.intp)
            n_tot = global_cells.size
            if nm in w_map:
                w = copy.deepcopy(w_map[nm])
                if not (
                    w.cells.size == n_tot and np.array_equal(w.cells, global_cells)
                ):
                    loc = {int(c): idx for idx, c in enumerate(w.cells.tolist())}
                    new_wi = np.zeros(n_tot, dtype=np.float64)
                    new_dz = np.zeros(n_tot, dtype=np.float64)
                    new_r = np.zeros(n_tot, dtype=np.float64)
                    new_rr = np.zeros(n_tot, dtype=np.float64) if w.rR is not None else None
                    new_dir = ["Z"] * n_tot
                    new_cstat = np.zeros(n_tot, dtype=bool)
                    for g_i, c in enumerate(global_cells.tolist()):
                        if c in loc:
                            src_i = loc[c]
                            new_wi[g_i] = w.WI[src_i]
                            new_dz[g_i] = w.dZ[src_i]
                            new_r[g_i] = w.r[src_i]
                            if new_rr is not None and w.rR is not None:
                                new_rr[g_i] = w.rR[src_i]
                            new_dir[g_i] = w.dir[src_i]
                            new_cstat[g_i] = bool(w.cstatus[src_i])
                    w.cells = global_cells
                    w.WI = new_wi
                    w.dZ = new_dz
                    w.r = new_r
                    w.rR = new_rr
                    w.dir = new_dir
                    w.cstatus = new_cstat
            else:
                tmpl = first_active.get(nm)
                if tmpl is None:
                    tmpl = next(c_w for c_w in w_map.values())
                w = copy.deepcopy(tmpl)
                w.cells = global_cells
                w.WI = np.zeros(n_tot, dtype=np.float64)
                w.dZ = np.zeros(n_tot, dtype=np.float64)
                w.r = np.zeros(n_tot, dtype=np.float64)
                w.rR = np.zeros(n_tot, dtype=np.float64) if w.rR is not None else None
                w.dir = ["Z"] * n_tot
                w.status = False
                w.cstatus = np.zeros(n_tot, dtype=bool)

            # Reorder vertical well perforations by depth and align ref_depth to top cell
            if all(d.upper() == "Z" for d in w.dir):
                z_w = z_all[w.cells]
                sort_ix = np.argsort(z_w, kind="mergesort")
                _reorder_well_perforations(w, sort_ix)

            # If WELSPECS had defaulted refDepth, update to top perforation centroid depth
            wspec_rows = [
                r for rc in raw_controls for r in rc.get("WELSPECS", []) if str(r[0]) == nm
            ]
            if wspec_rows and np.isnan(float(wspec_rows[-1][4])):
                ref_d = float(z_all[w.cells[0]])
                w.ref_depth = ref_d
                w.dZ = z_all[w.cells] - ref_d

            aligned.append(w)
        out_controls.append(Control(W=aligned, bc=ctrl.bc, src=ctrl.src))
    return out_controls


def convert_deck_schedule(
    G: Grid,
    rock: Rock,
    deck: Dict[str, Any],
    *,
    phases: str = "WO",
    step_limit: Optional[int] = None,
    ensure_consistent: bool = True,
) -> Schedule:
    """Convert an SI Eclipse ``deck['SCHEDULE']`` into a ``pymrst.ad.Schedule``.

    Ports ``autodiff/ad-core/utils/convertDeckScheduleToMRST.m``.
    """
    schd = deck["SCHEDULE"]
    raw_ctrls = schd["control"]
    step_vals = np.asarray(schd["step"]["val"], dtype=np.float64).ravel()
    step_ctrls_1 = np.asarray(schd["step"]["control"], dtype=np.intp).ravel()

    if step_limit is not None:
        step_vals = step_vals[:step_limit]
        step_ctrls_1 = step_ctrls_1[:step_limit]

    # Pre-compute cell_dims once if Cartesian dimensions are available in GRID
    controls: List[Control] = []
    for rc in raw_ctrls:
        W = process_wells(G, rock, rc, phases=phases)
        controls.append(Control(W=W))

    if ensure_consistent:
        controls = _make_schedule_consistent(G, controls, raw_ctrls)

    return Schedule(
        control=controls,
        step=StepSpec(val=step_vals.copy(), control=step_ctrls_1 - 1),
    )


def _solve_hydrostatic_pressure(
    p0: float,
    z0: float,
    rho_fn: Callable[[np.ndarray], np.ndarray],
    g_norm: float,
    z_eval: np.ndarray,
    z_min: float,
    z_max: float,
) -> Tuple[np.ndarray, Callable[[np.ndarray], np.ndarray]]:
    """Integrate ``dp/dz = g * rho(p)`` up and down from ``(z0, p0)``."""
    def rhs(_z: float, y: np.ndarray) -> List[float]:
        return [g_norm * float(rho_fn(y)[0])]

    sol_u = None
    if not (z0 < z_min) and abs(z_min - z0) > 0.0:
        sol_u = solve_ivp(
            rhs, (z0, z_min), [p0], method="RK45", rtol=5e-8, atol=1e-10, dense_output=True
        )
        if not sol_u.success:
            raise RuntimeError(f"Equilibrium upward integration failed: {sol_u.message}")

    sol_d = None
    if not (z0 > z_max) and abs(z_max - z0) > 0.0:
        sol_d = solve_ivp(
            rhs, (z0, z_max), [p0], method="RK45", rtol=5e-8, atol=1e-10, dense_output=True
        )
        if not sol_d.success:
            raise RuntimeError(f"Equilibrium downward integration failed: {sol_d.message}")

    def eval_fn(zq: np.ndarray) -> np.ndarray:
        zq_arr = np.asarray(zq, dtype=np.float64).ravel()
        out = np.full(zq_arr.shape, float(p0), dtype=np.float64)
        if sol_d is not None:
            down = zq_arr > z0
            if np.any(down):
                out[down] = sol_d.sol(zq_arr[down])[0]
        if sol_u is not None:
            up = zq_arr < z0
            if np.any(up):
                out[up] = sol_u.sol(zq_arr[up])[0]
        return out

    return eval_fn(z_eval), eval_fn


def init_state_deck(
    model: TwoPhaseOilWaterModel,
    deck: Dict[str, Any],
) -> State:
    """Initialize reservoir state from ``SOLUTION`` (``EQUIL`` or direct fields).

    Ports ``autodiff/ad-core/initialization/{initStateDeck,initStateBlackOilAD,initializeEquilibriumPressures,initializeEquilibriumSaturations}.m``.
    """
    sln = deck.get("SOLUTION", {})
    G = model.G
    fluid: ADIFluid = model.fluid
    nc = G.cells.num

    if "EQUIL" in sln:
        eql = np.asarray(sln["EQUIL"], dtype=np.float64)[0]
        z_datum = float(eql[0])
        p_datum = float(eql[1])
        z_woc = float(eql[2])
        pc_woc = float(eql[3])

        z = G.cells.centroids[:, 2]
        z_min = float(min(np.min(z), z_woc, z_datum))
        z_max = float(max(np.max(z), z_woc, z_datum))
        g_norm = float(np.linalg.norm(model.gravity_vec[: G.griddim]))

        def rho_o(p_arr: np.ndarray) -> np.ndarray:
            return value(fluid.bO(p_arr)) * float(fluid.rhoOS)

        def rho_w(p_arr: np.ndarray) -> np.ndarray:
            return value(fluid.bW(p_arr)) * float(fluid.rhoWS)

        pO, pO_fn = _solve_hydrostatic_pressure(
            p_datum, z_datum, rho_o, g_norm, z, z_min, z_max
        )
        p_ref_w = float(pO_fn(np.array([z_woc]))[0]) - pc_woc
        pW, _ = _solve_hydrostatic_pressure(
            p_ref_w, z_woc, rho_w, g_norm, z, z_min, z_max
        )

        # Determine connate / maximum water saturation endpoints
        if fluid.krPts is not None and "w" in fluid.krPts:
            sW_min = float(fluid.krPts["w"][0])
            sW_max = float(fluid.krPts["w"][2])
        else:
            sW_min = 0.0
            sW_max = 1.0

        pcow_fn = getattr(fluid, "pcOW", None)
        dp = pW - pO
        if pcow_fn is None:
            sW = np.where(dp <= 0.0, sW_min, sW_max)
        else:
            s_grid = np.linspace(0.0, 1.0, 10001)
            pc_curve = -value(pcow_fn(s_grid))  # pc_sign = -1 for water vs oil
            sW = np.empty(nc, dtype=np.float64)
            to_min = dp <= float(np.min(pc_curve))
            to_max = dp > float(np.max(pc_curve))
            sW[to_min] = sW_min
            sW[to_max] = sW_max
            mid = ~(to_min | to_max)
            if np.any(mid):
                if pc_curve[0] == pc_curve[-1]:
                    sW[mid] = sW_max
                else:
                    # Keep last unique pc values sorted ascending for np.interp
                    _, rev_idx = np.unique(pc_curve[::-1], return_index=True)
                    idx = (pc_curve.size - 1) - rev_idx
                    pc_u = pc_curve[idx]
                    s_u = s_grid[idx]
                    order = np.argsort(pc_u)
                    s_inv = np.interp(dp[mid], pc_u[order], s_u[order])
                    sW[mid] = np.maximum(s_inv, sW_min)

        sO = 1.0 - sW
        krO_vals = value(fluid.krOW(sO) if fluid.krO is None else fluid.krO(sO))
        oil_immobile = krO_vals < 1e-8
        pressure = pO.copy()
        if np.any(oil_immobile):
            pc_w_imm = -value(pcow_fn(sW[oil_immobile])) if pcow_fn is not None else 0.0
            pressure[oil_immobile] = pW[oil_immobile] - pc_w_imm

        return init_res_sol(G, pressure, np.column_stack([sW, sO]))

    if "PRESSURE" in sln and ("SWAT" in sln or "SOIL" in sln):
        imap = G.cells.index_map
        p = np.asarray(sln["PRESSURE"], dtype=np.float64).ravel()[imap]
        if "SWAT" in sln:
            sw = np.asarray(sln["SWAT"], dtype=np.float64).ravel()[imap]
            so = 1.0 - sw
        else:
            so = np.asarray(sln["SOIL"], dtype=np.float64).ravel()[imap]
            sw = 1.0 - so
        return init_res_sol(G, p, np.column_stack([sw, so]))

    raise ValueError("Unsupported SOLUTION initialization scheme in Eclipse deck.")


def init_eclipse_problem_ad(
    deck_or_path: Union[str, Path, Dict[str, Any]],
    *,
    perm_inc_path: Optional[Union[str, Path]] = None,
    step_limit: Optional[int] = None,
    perm_tolerance: float = 0.0,
) -> Tuple[State, TwoPhaseOilWaterModel, Schedule]:
    """Initialize state, AD model, and schedule from an Eclipse deck or ``.DATA`` file.

    Ports ``autodiff/ad-core/initialization/initEclipseProblemAD.m``.
    """
    gravity("reset", "on")

    if isinstance(deck_or_path, (str, Path)):
        deck = read_eclipse_deck(deck_or_path)
    else:
        deck = copy.deepcopy(deck_or_path)

    if perm_inc_path is not None:
        deck = replace_deck_permeability(deck, perm_inc_path)

    deck = convert_deck_units(deck)
    rock_full = init_eclipse_rock(deck)

    nc_global = int(np.prod(deck["RUNSPEC"]["cartDims"]))
    act = (
        np.asarray(deck["GRID"]["ACTNUM"]).ravel() > 0
        if "ACTNUM" in deck["GRID"]
        else np.ones(nc_global, dtype=bool)
    )
    pv_local = rock_full.poro * rock_full.ntg if rock_full.ntg is not None else rock_full.poro
    perm_ok = np.any(rock_full.perm > float(perm_tolerance), axis=1)
    deck["GRID"]["ACTNUM"] = (act & (pv_local > 0.0) & perm_ok).astype(np.int32)

    G = init_eclipse_grid(deck)
    G = compute_geometry(G)
    rock = compress_rock(rock_full, G.cells.index_map)
    fluid = init_deck_adi_fluid(deck)
    model = TwoPhaseOilWaterModel(G, rock, fluid, dp_max_rel=0.2)

    state0 = init_state_deck(model, deck)
    schedule = convert_deck_schedule(
        G, rock, deck, phases=fluid.phases, step_limit=step_limit
    )
    if schedule.control and schedule.control[0].W:
        state0 = init_state(G, schedule.control[0].W, state0.pressure, state0.s)
        # Keep empty well_sol matching MRST initStateDeck unless caller initializes
    return state0, model, schedule


__all__ = [
    "process_wells",
    "convert_deck_schedule",
    "init_state_deck",
    "init_eclipse_problem_ad",
]
