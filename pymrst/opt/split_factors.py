"""Waterflood split-factor analysis, CSV export, and network/heatmap visualization.

Implements Phase 2 Requirement R4 (split factors) non-destructively inside
``pymrst/opt/`` with full compatibility for both :class:`DeadEndFreeGPSNet` and
legacy :class:`pymrst.network.gpsnet.GPSNet`:

- Static transmissibility conductance weights (``"static_trans"``),
- Staged dynamic flux allocations (e.g. ``"stage_1"``, ``"stage_2"``, ``"stage_3"``),
- Full-cycle cumulative flux allocations (``"full_cycle"``),
- Both injector-to-producer allocation ``alpha_{i -> p}`` and producer inflow
  source share ``beta_{p <- s}`` (including optional virtual ``"AQUIFER"``),
- Both ``"water"`` and ``"liquid"`` phase definitions plus explicit aquifer
  water/liquid breakdown and exact well-node / aquifer conservation checks,
- Atomic export of 4 CSV tables and Matplotlib 2.2.3-compatible topology and
  multi-regime heatmap PNG plots.
"""

from __future__ import annotations

import csv
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import FancyArrowPatch
import matplotlib.pyplot as plt
import numpy as np

from pymrst.ad.solver import Schedule
from pymrst.core.state import State
from pymrst.opt.fast_oilwater import FastOilWaterAdapter
from pymrst.units import day

ArrayLike = Any


@dataclass
class StageSpec:
    """Contiguous half-open timestep interval ``[start_step, end_step)``."""

    name: str
    start_step: int
    end_step: int
    start_day: float
    end_day: float


@dataclass
class SplitFactorResult:
    """Complete multi-regime waterflood split-factor, channel, and conservation summary."""

    inj_names: List[str]
    prod_names: List[str]
    source_names: List[str]
    has_aquifer: bool
    phase: str
    regimes: Dict[str, Dict[str, Any]]
    channel_summary: List[Dict[str, Any]]
    aquifer_summary: Dict[str, Any]
    conservation_checks: Dict[str, Any]
    stages: List[StageSpec] = field(default_factory=list)
    inj_indices: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.intp))
    prod_indices: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.intp))


def make_time_stages(
    schedule: Schedule,
    *,
    stage_days: Optional[Sequence[Tuple[float, float]]] = None,
    n_stages: int = 3,
    stage_names: Optional[Sequence[str]] = None,
) -> List[StageSpec]:
    """Partition a ``Schedule`` into contiguous non-empty :class:`StageSpec` intervals.

    Parameters
    ----------
    schedule:
        Simulation schedule providing ``schedule.step.val`` in seconds.
    stage_days:
        Optional explicit sequence of ``(start_day, end_day)`` intervals. Cutoff
        days are snapped to nearest timestep boundaries and clamped so the stages
        form contiguous non-empty intervals covering ``[0, n_steps)``.
    n_stages:
        Number of near-equal time/step stages when ``stage_days`` is ``None``.
        If ``n_steps < n_stages``, automatically reduces to ``n_steps`` stages.
    stage_names:
        Optional custom names matching the resulting stage count.
    """
    dts = np.asarray(schedule.step.val, dtype=np.float64).ravel()
    n_steps = int(dts.size)
    if n_steps <= 0:
        raise ValueError("schedule must contain at least one timestep.")

    t_days_end = np.cumsum(dts) / day
    t_days_bounds = np.concatenate((np.array([0.0], dtype=np.float64), t_days_end))

    if stage_days is not None:
        sd_list = [(float(pair[0]), float(pair[1])) for pair in stage_days]
        m = len(sd_list)
        if m <= 0:
            raise ValueError("stage_days must be non-empty when supplied.")
        for idx_s, (d0, d1) in enumerate(sd_list):
            if not (np.isfinite(d0) and np.isfinite(d1)) or d1 <= d0:
                raise ValueError(
                    f"stage_days[{idx_s}] must satisfy finite end_day > start_day, got {(d0, d1)}."
                )
        if m > n_steps:
            raise ValueError(
                f"Cannot create {m} non-empty stages from only {n_steps} timesteps."
            )
        if stage_names is not None:
            names = [str(x) for x in stage_names]
            if len(names) != m:
                raise ValueError(
                    f"stage_names length ({len(names)}) must match len(stage_days) ({m})."
                )
        else:
            names = [f"stage_{i + 1}" for i in range(m)]

        bounds = [0]
        for i in range(1, m):
            cutoff_day = 0.5 * (sd_list[i - 1][1] + sd_list[i][0])
            snapped = int(np.argmin(np.abs(t_days_bounds - cutoff_day)))
            min_idx = bounds[-1] + 1
            max_idx = n_steps - (m - i)
            idx_clamped = max(min_idx, min(max_idx, snapped))
            bounds.append(idx_clamped)
        bounds.append(n_steps)
    else:
        req_stages = int(n_stages)
        if req_stages < 1:
            raise ValueError(f"n_stages must be >= 1, got {n_stages}.")
        m = min(req_stages, n_steps)
        if stage_names is not None:
            names_in = [str(x) for x in stage_names]
            if len(names_in) < m:
                raise ValueError(
                    f"stage_names length ({len(names_in)}) must be >= {m}."
                )
            names = names_in[:m]
        else:
            names = [f"stage_{i + 1}" for i in range(m)]

        total_days = float(t_days_bounds[-1])
        bounds = [0]
        for i in range(1, m):
            cutoff_day = total_days * (float(i) / float(m))
            snapped = int(np.argmin(np.abs(t_days_bounds - cutoff_day)))
            min_idx = bounds[-1] + 1
            max_idx = n_steps - (m - i)
            idx_clamped = max(min_idx, min(max_idx, snapped))
            bounds.append(idx_clamped)
        bounds.append(n_steps)

    out: List[StageSpec] = []
    for i in range(m):
        s0 = int(bounds[i])
        s1 = int(bounds[i + 1])
        out.append(
            StageSpec(
                name=names[i],
                start_step=s0,
                end_step=s1,
                start_day=float(t_days_bounds[s0]),
                end_day=float(t_days_bounds[s1]),
            )
        )
    return out


def _row_normalize(mat: np.ndarray, tol: float = 1e-12) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Row-normalize ``mat`` on active rows (``raw_sum > tol``).

    Returns ``(normalized, normalized_row_sums, raw_row_sums)``.
    """
    raw_sums = np.sum(mat, axis=1)
    norm = np.zeros_like(mat, dtype=np.float64)
    active = raw_sums > float(tol)
    if np.any(active):
        norm[active, :] = mat[active, :] / raw_sums[active, None]
    norm_sums = np.sum(norm, axis=1)
    return norm, norm_sums, raw_sums


def _resolve_node_to_well(graph: Any, nw: int) -> np.ndarray:
    """Return length-``num_nodes`` array mapping graph node index -> 0-based well index."""
    n_nodes = int(graph.num_nodes)
    if hasattr(graph, "well") and graph.well is not None and len(graph.well) == n_nodes:
        return np.asarray(graph.well, dtype=np.intp).ravel()
    return np.arange(nw, dtype=np.intp)


def _resolve_node_cell(graph: Any, node_idx: int) -> int:
    """Return backing reservoir cell index for graph node ``node_idx``."""
    well_cells = getattr(graph, "well_cells", None)
    if well_cells is not None and np.asarray(well_cells).size > node_idx:
        return int(well_cells[node_idx])
    return int(graph.cells[node_idx][0])


def _resolve_well_cells(graph: Any, gpsnet: Any, nw: int, node_to_well: np.ndarray) -> List[np.ndarray]:
    """Return per-well array of grid cell indices for well-node mass conservation."""
    well_cells = getattr(graph, "well_cells", None)
    if well_cells is not None and np.asarray(well_cells).size == nw:
        return [np.array([int(well_cells[k])], dtype=np.intp) for k in range(nw)]

    out: List[List[int]] = [[] for _ in range(nw)]
    for node_idx in range(int(graph.num_nodes)):
        w_idx = int(node_to_well[node_idx])
        if 0 <= w_idx < nw:
            out[w_idx].extend(int(c) for c in graph.cells[node_idx])
    res: List[np.ndarray] = []
    for k in range(nw):
        if out[k]:
            res.append(np.unique(np.asarray(out[k], dtype=np.intp)))
        else:
            res.append(np.asarray(gpsnet.W[k].cells, dtype=np.intp).ravel().copy())
    return res


def _find_incident_face_and_sign(
    N: np.ndarray,
    face_indices: np.ndarray,
    cell_idx: int,
    *,
    positive_leaving: bool,
) -> Tuple[int, float]:
    """Locate the face in ``face_indices`` touching ``cell_idx`` and its flux sign.

    In ``TwoPhaseOilWaterModel`` / ``FastOilWaterAdapter``, face flux is positive
    from ``N[f, 0]`` to ``N[f, 1]``. Therefore:
    - leaving ``cell_idx``: ``+1.0`` if ``N[f, 0] == cell_idx``, else ``-1.0``
    - entering ``cell_idx``: ``+1.0`` if ``N[f, 1] == cell_idx``, else ``-1.0``
    """
    for f_raw in face_indices:
        f = int(f_raw)
        c0 = int(N[f, 0])
        c1 = int(N[f, 1])
        if c0 == cell_idx:
            return f, (1.0 if positive_leaving else -1.0)
        if c1 == cell_idx:
            return f, (-1.0 if positive_leaving else 1.0)
    raise ValueError(
        f"No face in {face_indices.tolist()} is incident to cell {cell_idx}."
    )


def compute_waterflood_split_factors(
    states: Sequence[State],
    model: Any,
    gpsnet: Any,
    schedule: Schedule,
    *,
    state0: Optional[State] = None,
    stages: Optional[Sequence[StageSpec]] = None,
    stage_days: Optional[Sequence[Tuple[float, float]]] = None,
    n_stages: int = 3,
    phase: str = "water",
    include_aquifer: bool = True,
    adapter: Optional[FastOilWaterAdapter] = None,
) -> SplitFactorResult:
    """Compute static, staged dynamic, and full-cycle waterflood split factors.

    Works seamlessly with both :class:`DeadEndFreeGPSNet` and legacy
    :class:`pymrst.network.gpsnet.GPSNet`. Handles arbitrary edge ordering
    (including canonicalized ``(prod, inj)`` edges) and categorizes same-type
    or lateral edges as ``"lateral_or_same_type"`` without error.
    """
    phase_norm = str(phase).lower()
    if phase_norm not in ("water", "liquid"):
        raise ValueError(f"Unsupported phase {phase!r}; expected 'water' or 'liquid'.")

    dts = np.asarray(schedule.step.val, dtype=np.float64).ravel()
    n_steps = int(dts.size)
    if len(states) != n_steps:
        raise ValueError(
            f"len(states) ({len(states)}) must match schedule steps ({n_steps})."
        )
    if n_steps <= 0:
        raise ValueError("schedule must contain at least one timestep.")

    if stages is not None:
        stages_list = list(stages)
        if not stages_list:
            raise ValueError("stages must be non-empty when explicitly supplied.")
        for st in stages_list:
            if st.start_step < 0 or st.end_step > n_steps or st.end_step <= st.start_step:
                raise ValueError(
                    f"Invalid stage interval [{st.start_step}, {st.end_step}) for n_steps={n_steps}."
                )
    else:
        stages_list = make_time_stages(
            schedule, stage_days=stage_days, n_stages=n_stages
        )

    adp = FastOilWaterAdapter(model) if adapter is None else adapter
    graph = gpsnet.graph

    ctrl0 = schedule.control[int(schedule.step.control[0])]
    wells = list(ctrl0.W) if ctrl0.W is not None else list(gpsnet.W)
    nw = len(wells)
    well_names = [str(w.name) for w in wells]
    signs = np.array([int(w.sign) for w in wells], dtype=np.intp)
    for k in range(nw):
        if signs[k] == 0 and len(states[0].well_sol) > k:
            signs[k] = int(states[0].well_sol[k].sign)

    inj_indices_list = [k for k in range(nw) if int(signs[k]) > 0]
    prod_indices_list = [k for k in range(nw) if int(signs[k]) < 0]
    inj_indices = np.asarray(inj_indices_list, dtype=np.intp)
    prod_indices = np.asarray(prod_indices_list, dtype=np.intp)
    inj_names = [well_names[k] for k in inj_indices_list]
    prod_names = [well_names[k] for k in prod_indices_list]
    inj_pos = {k: idx for idx, k in enumerate(inj_indices_list)}
    prod_pos = {k: idx for idx, k in enumerate(prod_indices_list)}

    aq_cell_ix = np.asarray(
        getattr(graph, "aquifer_cell_ix", np.empty(0, dtype=np.intp)), dtype=np.intp
    ).ravel()
    aq_face_ix = np.asarray(
        getattr(graph, "aquifer_face_ix", np.empty(0, dtype=np.intp)), dtype=np.intp
    ).ravel()
    aq_target_nodes = np.asarray(
        getattr(graph, "aquifer_target_nodes", np.empty(0, dtype=np.intp)), dtype=np.intp
    ).ravel()
    has_aq_topo = bool(
        getattr(gpsnet, "has_aquifer", False)
        and aq_cell_ix.size > 0
        and aq_face_ix.size > 0
    )
    has_aquifer = bool(include_aquifer and has_aq_topo)
    aq_label = (
        str(gpsnet.aquifer_spec.name)
        if getattr(gpsnet, "aquifer_spec", None) is not None
        else "AQUIFER"
    )
    source_names = list(inj_names) + ([aq_label] if has_aquifer else [])

    n_I = len(inj_names)
    n_P = len(prod_names)
    n_S = len(source_names)

    N = np.asarray(model.operators.N, dtype=np.intp)
    T_vec = np.asarray(model.operators.T, dtype=np.float64).ravel()
    nf = int(adp.nf)

    node_to_well = _resolve_node_to_well(graph, nw)
    well_cells_list = _resolve_well_cells(graph, gpsnet, nw, node_to_well)
    cell_to_well: Dict[int, int] = {}
    for w_idx, c_arr in enumerate(well_cells_list):
        for c_val in c_arr:
            cell_to_well[int(c_val)] = w_idx

    # Resolve edge metadata, roles, endpoint face indices, and flux signs
    en = np.asarray(graph.end_nodes, dtype=np.intp)
    n_edges = int(en.shape[0])
    edge_specs = getattr(graph, "edge_specs", None)

    edge_meta: List[Dict[str, Any]] = []
    for e in range(n_edges):
        u_node = int(en[e, 0])
        v_node = int(en[e, 1])
        wu = int(node_to_well[u_node])
        wv = int(node_to_well[v_node])
        f_arr = np.asarray(graph.face_ix[e], dtype=np.intp).ravel()

        if signs[wu] > 0 and signs[wv] < 0:
            edge_role = "inj_to_prod"
            inj_node, prod_node = u_node, v_node
            inj_well, prod_well = wu, wv
        elif signs[wu] < 0 and signs[wv] > 0:
            edge_role = "inj_to_prod"
            inj_node, prod_node = v_node, u_node
            inj_well, prod_well = wv, wu
        else:
            edge_role = "lateral_or_same_type"
            inj_node, prod_node = u_node, v_node
            inj_well, prod_well = wu, wv

        cell_src = _resolve_node_cell(graph, inj_node)
        cell_dst = _resolve_node_cell(graph, prod_node)
        f_inj, sgn_inj = _find_incident_face_and_sign(
            N, f_arr, cell_src, positive_leaving=True
        )
        f_prod, sgn_prod = _find_incident_face_and_sign(
            N, f_arr, cell_dst, positive_leaving=False
        )

        T_e_faces = np.maximum(T_vec[f_arr], 1e-300)
        G_e = 1.0 / float(np.sum(1.0 / T_e_faces))

        if edge_specs is not None and len(edge_specs) == n_edges:
            ch_id = int(edge_specs[e].channel)
            ch_name = str(edge_specs[e].channel_name)
        else:
            ch_id = 0
            ch_name = "main"

        edge_meta.append(
            {
                "edge_id": e,
                "edge_role": edge_role,
                "inj_well": inj_well,
                "prod_well": prod_well,
                "source": well_names[inj_well],
                "target": well_names[prod_well],
                "channel": ch_id,
                "channel_name": ch_name,
                "f_inj": f_inj,
                "sgn_inj": sgn_inj,
                "f_prod": f_prod,
                "sgn_prod": sgn_prod,
                "static_conductance": G_e,
            }
        )

    # Resolve aquifer face orientations and producer mappings
    aq_cells_set = set(int(c) for c in aq_cell_ix.tolist())
    aq_conns: List[Dict[str, Any]] = []
    if has_aq_topo:
        for j, f_raw in enumerate(aq_face_ix):
            f_aq = int(f_raw)
            c0, c1 = int(N[f_aq, 0]), int(N[f_aq, 1])
            if c0 in aq_cells_set:
                sgn_aq = 1.0
                target_cell = c1
            elif c1 in aq_cells_set:
                sgn_aq = -1.0
                target_cell = c0
            else:
                raise ValueError(
                    f"Aquifer face {f_aq} with neighbors {(c0, c1)} does not touch aquifer cells {aq_cell_ix.tolist()}."
                )

            if j < aq_target_nodes.size:
                tgt_node = int(aq_target_nodes[j])
                tgt_well = int(node_to_well[tgt_node])
            else:
                tgt_well = int(cell_to_well[target_cell])

            aq_conns.append(
                {
                    "face": f_aq,
                    "sgn_aq": sgn_aq,
                    "target_well": tgt_well,
                    "prod_idx": prod_pos.get(tgt_well, None),
                }
            )

    # Compute per-step internal face surface phase fluxes (bWvW, bOvO) across ALL faces
    bWvW_all = np.zeros((n_steps, nf), dtype=np.float64)
    bOvO_all = np.zeros((n_steps, nf), dtype=np.float64)
    if nf > 0:
        c1_arr = adp.c1
        c2_arr = adp.c2
        gdz = adp.gdz
        for t, st in enumerate(states):
            p = st.pressure.astype(np.float64, copy=False)
            sW = st.s[:, 0].astype(np.float64, copy=False)
            pr = adp._eval_state_props(p, sW)
            pW = pr["pW"]
            rhoW = pr["rhoW"]
            rhoO = pr["rhoO"]
            dpW = (pW[c2_arr] - pW[c1_arr]) - 0.5 * (rhoW[c1_arr] + rhoW[c2_arr]) * gdz
            dpO = (p[c2_arr] - p[c1_arr]) - 0.5 * (rhoO[c1_arr] + rhoO[c2_arr]) * gdz
            ucw = np.where(dpW <= 0.0, c1_arr, c2_arr)
            uco = np.where(dpO <= 0.0, c1_arr, c2_arr)
            vW = -pr["mobW"][ucw] * T_vec * dpW
            vO = -pr["mobO"][uco] * T_vec * dpO
            bWvW_all[t] = pr["bW"][ucw] * vW
            bOvO_all[t] = pr["bO"][uco] * vO

    bLvL_all = bWvW_all + bOvO_all
    flux_primary = bWvW_all if phase_norm == "water" else bLvL_all

    # 1. Static Transmissibility Conductance Regime
    inj_out_static = np.zeros((n_I, n_P), dtype=np.float64)
    prod_in_static = np.zeros((n_P, n_S), dtype=np.float64)
    for em in edge_meta:
        if em["edge_role"] != "inj_to_prod":
            continue
        i_idx = inj_pos[em["inj_well"]]
        p_idx = prod_pos[em["prod_well"]]
        G_e = float(em["static_conductance"])
        inj_out_static[i_idx, p_idx] += G_e
        prod_in_static[p_idx, i_idx] += G_e

    if has_aquifer:
        aq_col = n_I
        for conn in aq_conns:
            p_idx = conn["prod_idx"]
            if p_idx is not None:
                G_aq = float(max(T_vec[conn["face"]], 0.0))
                prod_in_static[p_idx, aq_col] += G_aq

    a_static, inj_rsum_static, inj_rawtot_static = _row_normalize(inj_out_static)
    b_static, prod_rsum_static, prod_rawtot_static = _row_normalize(prod_in_static)

    regimes: Dict[str, Dict[str, Any]] = {
        "static_trans": {
            "inj_to_prod": a_static,
            "prod_from_source": b_static,
            "inj_outflow_raw": inj_out_static,
            "prod_inflow_raw": prod_in_static,
            "inj_row_sums": inj_rsum_static,
            "prod_row_sums": prod_rsum_static,
            "inj_outflow_total": inj_rawtot_static,
            "prod_inflow_total": prod_rawtot_static,
            "unit": "m3/(s*Pa)",
        }
    }

    def _compute_dynamic_regime(s0_idx: int, s1_idx: int) -> Dict[str, Any]:
        dt_sub = dts[s0_idx:s1_idx]
        flux_sub = flux_primary[s0_idx:s1_idx]
        inj_out = np.zeros((n_I, n_P), dtype=np.float64)
        prod_in = np.zeros((n_P, n_S), dtype=np.float64)

        for em in edge_meta:
            if em["edge_role"] != "inj_to_prod":
                continue
            i_idx = inj_pos[em["inj_well"]]
            p_idx = prod_pos[em["prod_well"]]
            q_inj = np.maximum(em["sgn_inj"] * flux_sub[:, em["f_inj"]], 0.0)
            q_prod = np.maximum(em["sgn_prod"] * flux_sub[:, em["f_prod"]], 0.0)
            inj_out[i_idx, p_idx] += float(np.sum(dt_sub * q_inj))
            prod_in[p_idx, i_idx] += float(np.sum(dt_sub * q_prod))

        if has_aquifer:
            aq_col = n_I
            for conn in aq_conns:
                p_idx = conn["prod_idx"]
                if p_idx is not None:
                    q_aq = np.maximum(conn["sgn_aq"] * flux_sub[:, conn["face"]], 0.0)
                    prod_in[p_idx, aq_col] += float(np.sum(dt_sub * q_aq))

        a_norm, inj_rsum, inj_rawtot = _row_normalize(inj_out)
        b_norm, prod_rsum, prod_rawtot = _row_normalize(prod_in)
        return {
            "inj_to_prod": a_norm,
            "prod_from_source": b_norm,
            "inj_outflow_raw": inj_out,
            "prod_inflow_raw": prod_in,
            "inj_row_sums": inj_rsum,
            "prod_row_sums": prod_rsum,
            "inj_outflow_total": inj_rawtot,
            "prod_inflow_total": prod_rawtot,
            "unit": "m3",
            "start_step": int(s0_idx),
            "end_step": int(s1_idx),
        }

    # 2. Staged Dynamic Regimes
    for st in stages_list:
        if st.name in ("static_trans", "full_cycle"):
            raise ValueError(
                f"Stage name {st.name!r} collides with reserved regime key."
            )
        regimes[st.name] = _compute_dynamic_regime(st.start_step, st.end_step)

    # 3. Full-Cycle Cumulative Regime
    full_reg = _compute_dynamic_regime(0, n_steps)
    regimes["full_cycle"] = full_reg
    inj_rawtot_full = full_reg["inj_outflow_total"]
    prod_rawtot_full = full_reg["prod_inflow_total"]

    # 4. Per-Edge / Per-Channel Breakdown Summary
    channel_summary: List[Dict[str, Any]] = []
    for em in edge_meta:
        f_inj = em["f_inj"]
        f_prod = em["f_prod"]
        s_inj = em["sgn_inj"]
        s_prod = em["sgn_prod"]

        cum_w_inj = float(np.sum(dts * np.maximum(s_inj * bWvW_all[:, f_inj], 0.0)))
        cum_w_prod = float(np.sum(dts * np.maximum(s_prod * bWvW_all[:, f_prod], 0.0)))
        cum_o_prod = float(np.sum(dts * np.maximum(s_prod * bOvO_all[:, f_prod], 0.0)))
        cum_l_prod = float(np.sum(dts * np.maximum(s_prod * bLvL_all[:, f_prod], 0.0)))

        cum_prim_inj = float(
            np.sum(dts * np.maximum(s_inj * flux_primary[:, f_inj], 0.0))
        )
        cum_prim_prod = float(
            np.sum(dts * np.maximum(s_prod * flux_primary[:, f_prod], 0.0))
        )

        if em["edge_role"] == "inj_to_prod":
            i_idx = inj_pos[em["inj_well"]]
            p_idx = prod_pos[em["prod_well"]]
            G_e = float(em["static_conductance"])
            st_i_tot = float(inj_rawtot_static[i_idx])
            st_p_tot = float(prod_rawtot_static[p_idx])
            fc_i_tot = float(inj_rawtot_full[i_idx])
            fc_p_tot = float(prod_rawtot_full[p_idx])

            static_inj_share = G_e / st_i_tot if st_i_tot > 1e-12 else 0.0
            static_prod_share = G_e / st_p_tot if st_p_tot > 1e-12 else 0.0
            fc_inj_share = cum_prim_inj / fc_i_tot if fc_i_tot > 1e-12 else 0.0
            fc_prod_share = cum_prim_prod / fc_p_tot if fc_p_tot > 1e-12 else 0.0
        else:
            static_inj_share = 0.0
            static_prod_share = 0.0
            fc_inj_share = 0.0
            fc_prod_share = 0.0

        # Also store per-regime edge shares for plotting staged topologies cleanly
        per_regime_edge_share: Dict[str, float] = {
            "static_trans": static_inj_share if em["edge_role"] == "inj_to_prod" else 0.0,
            "full_cycle": fc_inj_share if em["edge_role"] == "inj_to_prod" else 0.0,
        }
        for st in stages_list:
            if em["edge_role"] == "inj_to_prod":
                i_idx = inj_pos[em["inj_well"]]
                s0_i, s1_i = st.start_step, st.end_step
                v_e_st = float(
                    np.sum(
                        dts[s0_i:s1_i]
                        * np.maximum(s_inj * flux_primary[s0_i:s1_i, f_inj], 0.0)
                    )
                )
                tot_i_st = float(regimes[st.name]["inj_outflow_total"][i_idx])
                per_regime_edge_share[st.name] = (
                    v_e_st / tot_i_st if tot_i_st > 1e-12 else 0.0
                )
            else:
                per_regime_edge_share[st.name] = 0.0

        channel_summary.append(
            {
                "edge_id": int(em["edge_id"]),
                "edge_role": str(em["edge_role"]),
                "source": str(em["source"]),
                "target": str(em["target"]),
                "channel": int(em["channel"]),
                "channel_name": str(em["channel_name"]),
                "static_conductance": float(em["static_conductance"]),
                "static_inj_share": float(static_inj_share),
                "static_prod_share": float(static_prod_share),
                "cum_water_inj_end_m3": cum_w_inj,
                "cum_water_prod_end_m3": cum_w_prod,
                "cum_oil_prod_end_m3": cum_o_prod,
                "cum_liquid_prod_end_m3": cum_l_prod,
                "full_cycle_inj_share": float(fc_inj_share),
                "full_cycle_prod_share": float(fc_prod_share),
                "regime_inj_shares": per_regime_edge_share,
            }
        )

    # 5. Aquifer Summary (always computing BOTH "water" and "liquid" totals & shares)
    use_state0 = state0 if state0 is not None else getattr(gpsnet, "state0", None)
    pr0 = (
        adp._eval_state_props(
            use_state0.pressure.astype(np.float64, copy=False),
            use_state0.s[:, 0].astype(np.float64, copy=False),
        )
        if use_state0 is not None
        else None
    )
    st_end = states[-1]
    pr_end = adp._eval_state_props(
        st_end.pressure.astype(np.float64, copy=False),
        st_end.s[:, 0].astype(np.float64, copy=False),
    )

    # Total producer inflow from injector edges in both water and liquid phases
    prod_inj_water_tot = 0.0
    prod_inj_liquid_tot = 0.0
    for em in edge_meta:
        if em["edge_role"] != "inj_to_prod":
            continue
        f_p = em["f_prod"]
        s_p = em["sgn_prod"]
        prod_inj_water_tot += float(np.sum(dts * np.maximum(s_p * bWvW_all[:, f_p], 0.0)))
        prod_inj_liquid_tot += float(np.sum(dts * np.maximum(s_p * bLvL_all[:, f_p], 0.0)))

    per_prod_aq_water: Dict[str, float] = {pname: 0.0 for pname in prod_names}
    per_prod_aq_liquid: Dict[str, float] = {pname: 0.0 for pname in prod_names}
    total_aq_water = 0.0
    total_aq_liquid = 0.0
    aq_mass_err = 0.0

    if has_aq_topo:
        for conn in aq_conns:
            f_aq = conn["face"]
            s_aq = conn["sgn_aq"]
            v_w_pos = float(np.sum(dts * np.maximum(s_aq * bWvW_all[:, f_aq], 0.0)))
            v_l_pos = float(np.sum(dts * np.maximum(s_aq * bLvL_all[:, f_aq], 0.0)))
            p_idx = conn["prod_idx"]
            if p_idx is not None:
                pname = prod_names[p_idx]
                per_prod_aq_water[pname] += v_w_pos
                per_prod_aq_liquid[pname] += v_l_pos
                total_aq_water += v_w_pos
                total_aq_liquid += v_l_pos

        if pr0 is not None and use_state0 is not None:
            m_aq_0 = float(
                np.sum(pr0["pv"][aq_cell_ix] * pr0["bW"][aq_cell_ix] * use_state0.s[aq_cell_ix, 0])
            )
            m_aq_end = float(
                np.sum(
                    pr_end["pv"][aq_cell_ix]
                    * pr_end["bW"][aq_cell_ix]
                    * st_end.s[aq_cell_ix, 0]
                )
            )
            v_aq_net_out = 0.0
            for conn in aq_conns:
                f_aq = conn["face"]
                s_aq = conn["sgn_aq"]
                v_aq_net_out += float(np.sum(dts * (s_aq * bWvW_all[:, f_aq])))
            aq_mass_err = abs((m_aq_end - m_aq_0) + v_aq_net_out) / max(
                m_aq_0, abs(v_aq_net_out), 1.0
            )

    tot_prod_water_all = prod_inj_water_tot + total_aq_water
    tot_prod_liquid_all = prod_inj_liquid_tot + total_aq_liquid
    aq_share_water = (
        total_aq_water / tot_prod_water_all if tot_prod_water_all > 1e-12 else 0.0
    )
    aq_share_liquid = (
        total_aq_liquid / tot_prod_liquid_all if tot_prod_liquid_all > 1e-12 else 0.0
    )

    per_prod_aq_primary = (
        dict(per_prod_aq_water) if phase_norm == "water" else dict(per_prod_aq_liquid)
    )
    aquifer_summary: Dict[str, Any] = {
        "has_aquifer": bool(has_aquifer),
        "total_aquifer_water_m3": float(total_aq_water),
        "total_aquifer_liquid_m3": float(total_aq_liquid),
        "per_producer_aquifer_m3": per_prod_aq_primary,
        "per_producer_aquifer_water_m3": per_prod_aq_water,
        "per_producer_aquifer_liquid_m3": per_prod_aq_liquid,
        "aquifer_share_of_total_prod_water": float(aq_share_water),
        "aquifer_share_of_total_prod_liquid": float(aq_share_liquid),
        "aquifer_mass_balance_err": float(aq_mass_err),
    }

    # 6. Conservation Checks (Row-Sum Normalization & Well-Cell Node Mass Balance)
    per_regime_inj_err: Dict[str, float] = {}
    per_regime_prod_err: Dict[str, float] = {}
    max_inj_row_err = 0.0
    max_prod_row_err = 0.0

    for reg_name, rdata in regimes.items():
        inj_active = rdata["inj_outflow_total"] > 1e-12
        prod_active = rdata["prod_inflow_total"] > 1e-12
        if np.any(inj_active):
            err_i = float(np.max(np.abs(rdata["inj_row_sums"][inj_active] - 1.0)))
        else:
            err_i = 0.0
        if np.any(prod_active):
            err_p = float(np.max(np.abs(rdata["prod_row_sums"][prod_active] - 1.0)))
        else:
            err_p = 0.0
        per_regime_inj_err[reg_name] = err_i
        per_regime_prod_err[reg_name] = err_p
        if err_i > max_inj_row_err:
            max_inj_row_err = err_i
        if err_p > max_prod_row_err:
            max_prod_row_err = err_p

    # Well-cell node conservation: |Delta M_W,well(k) + V_W,out,k - V_W,well,k| / scale
    well_node_w_res: Dict[str, float] = {}
    well_node_o_res: Dict[str, float] = {}
    if pr0 is not None and use_state0 is not None:
        # Compute net surface flux leaving every cell across all internal faces
        net_w_out_cell = np.zeros(adp.nc, dtype=np.float64)
        net_o_out_cell = np.zeros(adp.nc, dtype=np.float64)
        if nf > 0:
            v_w_face = np.sum(dts[:, None] * bWvW_all, axis=0)
            v_o_face = np.sum(dts[:, None] * bOvO_all, axis=0)
            np.add.at(net_w_out_cell, adp.c1, v_w_face)
            np.add.at(net_w_out_cell, adp.c2, -v_w_face)
            np.add.at(net_o_out_cell, adp.c1, v_o_face)
            np.add.at(net_o_out_cell, adp.c2, -v_o_face)

        for k in range(nw):
            wc = well_cells_list[k]
            m_w0 = float(np.sum(pr0["pv"][wc] * pr0["bW"][wc] * use_state0.s[wc, 0]))
            m_wend = float(np.sum(pr_end["pv"][wc] * pr_end["bW"][wc] * st_end.s[wc, 0]))
            dm_w = m_wend - m_w0

            m_o0 = float(
                np.sum(pr0["pv"][wc] * pr0["bO"][wc] * (1.0 - use_state0.s[wc, 0]))
            )
            m_oend = float(
                np.sum(pr_end["pv"][wc] * pr_end["bO"][wc] * (1.0 - st_end.s[wc, 0]))
            )
            dm_o = m_oend - m_o0

            v_w_well = 0.0
            v_o_well = 0.0
            for t in range(n_steps):
                if len(states[t].well_sol) > k and states[t].well_sol[k].status:
                    v_w_well += float(dts[t]) * float(states[t].well_sol[k].qWs)
                    v_o_well += float(dts[t]) * float(states[t].well_sol[k].qOs)

            v_w_out = float(np.sum(net_w_out_cell[wc]))
            v_o_out = float(np.sum(net_o_out_cell[wc]))

            r_w = abs(dm_w + v_w_out - v_w_well) / max(abs(v_w_well), abs(v_w_out), 1.0)
            r_o = abs(dm_o + v_o_out - v_o_well) / max(abs(v_o_well), abs(v_o_out), 1.0)
            well_node_w_res[well_names[k]] = float(r_w)
            well_node_o_res[well_names[k]] = float(r_o)
    else:
        for k in range(nw):
            well_node_w_res[well_names[k]] = 0.0
            well_node_o_res[well_names[k]] = 0.0

    max_w_node_res = max(well_node_w_res.values()) if well_node_w_res else 0.0
    max_o_node_res = max(well_node_o_res.values()) if well_node_o_res else 0.0

    conservation_checks: Dict[str, Any] = {
        "max_inj_row_sum_err": float(max_inj_row_err),
        "max_prod_row_sum_err": float(max_prod_row_err),
        "per_regime_max_inj_row_sum_err": per_regime_inj_err,
        "per_regime_max_prod_row_sum_err": per_regime_prod_err,
        "well_node_water_residuals": well_node_w_res,
        "well_node_oil_residuals": well_node_o_res,
        "max_well_node_water_residual": float(max_w_node_res),
        "max_well_node_oil_residual": float(max_o_node_res),
        "aquifer_mass_balance_err": float(aq_mass_err),
    }

    return SplitFactorResult(
        inj_names=inj_names,
        prod_names=prod_names,
        source_names=source_names,
        has_aquifer=has_aquifer,
        phase=phase_norm,
        regimes=regimes,
        channel_summary=channel_summary,
        aquifer_summary=aquifer_summary,
        conservation_checks=conservation_checks,
        stages=stages_list,
        inj_indices=inj_indices,
        prod_indices=prod_indices,
    )


def _atomic_write_csv(
    path: Path,
    fieldnames: Sequence[str],
    rows: Sequence[Dict[str, Any]],
) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(str(tmp), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(fieldnames))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row[k] for k in fieldnames})
    os.replace(str(tmp), str(path))


def export_split_factors_csv(
    result: SplitFactorResult,
    output_dir: Union[str, Path],
    *,
    prefix: str = "",
) -> Dict[str, Path]:
    """Atomically export the 4 waterflood split-factor CSV tables into ``output_dir``."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pfx = str(prefix)

    # 1. split_factors_long.csv
    long_path = out_dir / f"{pfx}split_factors_long.csv"
    long_cols = [
        "regime",
        "direction",
        "source",
        "target",
        "split_factor",
        "raw_value",
        "unit",
        "phase",
        "row_sum",
    ]
    long_rows: List[Dict[str, Any]] = []
    for reg_name, rdata in result.regimes.items():
        unit = str(rdata.get("unit", "m3/(s*Pa)" if reg_name == "static_trans" else "m3"))
        a_mat = rdata["inj_to_prod"]
        a_raw = rdata["inj_outflow_raw"]
        a_rsum = rdata["inj_row_sums"]
        for i_idx, inj_name in enumerate(result.inj_names):
            for p_idx, prod_name in enumerate(result.prod_names):
                long_rows.append(
                    {
                        "regime": reg_name,
                        "direction": "inj_to_prod",
                        "source": inj_name,
                        "target": prod_name,
                        "split_factor": float(a_mat[i_idx, p_idx]),
                        "raw_value": float(a_raw[i_idx, p_idx]),
                        "unit": unit,
                        "phase": result.phase,
                        "row_sum": float(a_rsum[i_idx]),
                    }
                )

        b_mat = rdata["prod_from_source"]
        b_raw = rdata["prod_inflow_raw"]
        b_rsum = rdata["prod_row_sums"]
        for p_idx, prod_name in enumerate(result.prod_names):
            for s_idx, src_name in enumerate(result.source_names):
                long_rows.append(
                    {
                        "regime": reg_name,
                        "direction": "prod_from_source",
                        "source": src_name,
                        "target": prod_name,
                        "split_factor": float(b_mat[p_idx, s_idx]),
                        "raw_value": float(b_raw[p_idx, s_idx]),
                        "unit": unit,
                        "phase": result.phase,
                        "row_sum": float(b_rsum[p_idx]),
                    }
                )
    _atomic_write_csv(long_path, long_cols, long_rows)

    # 2. inj_to_prod_allocation.csv
    inj_path = out_dir / f"{pfx}inj_to_prod_allocation.csv"
    inj_cols = ["regime", "injector"] + list(result.prod_names) + ["row_sum"]
    inj_rows: List[Dict[str, Any]] = []
    for reg_name, rdata in result.regimes.items():
        a_mat = rdata["inj_to_prod"]
        a_rsum = rdata["inj_row_sums"]
        for i_idx, inj_name in enumerate(result.inj_names):
            row: Dict[str, Any] = {
                "regime": reg_name,
                "injector": inj_name,
                "row_sum": float(a_rsum[i_idx]),
            }
            for p_idx, prod_name in enumerate(result.prod_names):
                row[prod_name] = float(a_mat[i_idx, p_idx])
            inj_rows.append(row)
    _atomic_write_csv(inj_path, inj_cols, inj_rows)

    # 3. prod_from_source_share.csv
    prod_path = out_dir / f"{pfx}prod_from_source_share.csv"
    prod_cols = ["regime", "producer"] + list(result.source_names) + ["row_sum"]
    prod_rows: List[Dict[str, Any]] = []
    for reg_name, rdata in result.regimes.items():
        b_mat = rdata["prod_from_source"]
        b_rsum = rdata["prod_row_sums"]
        for p_idx, prod_name in enumerate(result.prod_names):
            row = {
                "regime": reg_name,
                "producer": prod_name,
                "row_sum": float(b_rsum[p_idx]),
            }
            for s_idx, src_name in enumerate(result.source_names):
                row[src_name] = float(b_mat[p_idx, s_idx])
            prod_rows.append(row)
    _atomic_write_csv(prod_path, prod_cols, prod_rows)

    # 4. channel_split_summary.csv
    chan_path = out_dir / f"{pfx}channel_split_summary.csv"
    chan_cols = [
        "edge_id",
        "edge_role",
        "source",
        "target",
        "channel",
        "channel_name",
        "static_conductance",
        "static_inj_share",
        "static_prod_share",
        "cum_water_inj_end_m3",
        "cum_water_prod_end_m3",
        "cum_oil_prod_end_m3",
        "cum_liquid_prod_end_m3",
        "full_cycle_inj_share",
        "full_cycle_prod_share",
    ]
    _atomic_write_csv(chan_path, chan_cols, result.channel_summary)

    return {
        "split_factors_long": long_path,
        "inj_to_prod_allocation": inj_path,
        "prod_from_source_share": prod_path,
        "channel_split_summary": chan_path,
    }


def _resolve_plot_well_xy(
    gpsnet: Any,
    split_result: SplitFactorResult,
    well_xy: Optional[ArrayLike],
) -> np.ndarray:
    """Resolve 2D ``(nw, 2)`` coordinates with coincident/degenerate layout guard."""
    nw = len(gpsnet.W)
    if well_xy is not None:
        arr = np.asarray(well_xy, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] != nw or arr.shape[1] < 2:
            raise ValueError(
                f"well_xy must have shape ({nw}, >=2), got {arr.shape}."
            )
        xy = arr[:, :2].copy()
    else:
        g = gpsnet.graph
        x_arr = np.asarray(g.x_data, dtype=np.float64).ravel()
        y_arr = np.asarray(g.y_data, dtype=np.float64).ravel()
        if x_arr.size == nw and y_arr.size == nw:
            xy = np.column_stack([x_arr, y_arr])
        else:
            node_to_well = _resolve_node_to_well(g, nw)
            xy = np.zeros((nw, 2), dtype=np.float64)
            for k in range(nw):
                mask = node_to_well == k
                if np.any(mask):
                    xy[k, 0] = float(np.mean(x_arr[mask]))
                    xy[k, 1] = float(np.mean(y_arr[mask]))

    x_span = float(np.ptp(xy[:, 0])) if xy.shape[0] > 0 else 0.0
    y_span = float(np.ptp(xy[:, 1])) if xy.shape[0] > 0 else 0.0
    max_span = max(x_span, y_span)

    inj_set = set(int(k) for k in split_result.inj_indices.tolist())
    prod_set = set(int(k) for k in split_result.prod_indices.tolist())

    if max_span < 1e-6:
        # Degenerate/all-coincident coordinates: bipartite left/right column layout
        inj_list = [k for k in range(nw) if k in inj_set]
        prod_list = [k for k in range(nw) if k in prod_set]
        other_list = [k for k in range(nw) if k not in inj_set and k not in prod_set]

        def _spread_y(n: int) -> np.ndarray:
            if n <= 1:
                return np.array([50.0], dtype=np.float64)
            return np.linspace(100.0, 0.0, n, dtype=np.float64)

        if inj_list:
            ys = _spread_y(len(inj_list))
            for idx, k in enumerate(inj_list):
                xy[k, 0] = 0.0
                xy[k, 1] = float(ys[idx])
        if prod_list:
            ys = _spread_y(len(prod_list))
            for idx, k in enumerate(prod_list):
                xy[k, 0] = 100.0
                xy[k, 1] = float(ys[idx])
        if other_list:
            ys = _spread_y(len(other_list))
            for idx, k in enumerate(other_list):
                xy[k, 0] = 50.0
                xy[k, 1] = float(ys[idx])
        return xy

    # Partial coincidence guard: separate any overlapping well pairs deterministically
    tol = 1e-6 * max(max_span, 1.0)
    for i in range(nw):
        for j in range(i + 1, nw):
            dx = xy[j, 0] - xy[i, 0]
            dy = xy[j, 1] - xy[i, 1]
            if float(np.hypot(dx, dy)) < tol:
                angle = 2.0 * np.pi * float(j) / float(max(nw, 2))
                offset = 0.04 * max_span
                xy[j, 0] += offset * np.cos(angle)
                xy[j, 1] += offset * np.sin(angle)
    return xy


def _save_figure_atomic(fig: Figure, out_path: Path, dpi: int) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.name + ".tmp")
    fig.savefig(str(tmp), format="png", dpi=int(dpi), bbox_inches="tight")
    os.replace(str(tmp), str(out_path))
    return out_path


def plot_network_topology(
    gpsnet: Any,
    split_result: SplitFactorResult,
    out_path: Union[str, Path],
    *,
    regime: str = "full_cycle",
    well_xy: Optional[ArrayLike] = None,
    title: Optional[str] = None,
    min_show_share: float = 0.01,
    figsize: Tuple[float, float] = (9.0, 7.0),
    dpi: int = 150,
) -> Path:
    """Plot waterflood network topology with split-factor weighted arrows (Matplotlib 2.2.3).

    Draws parallel edges using ``FancyArrowPatch(..., connectionstyle="arc3,rad=±0.14")``
    so dual/multi-channels do not overlap, includes a coincident-coordinate fallback
    layout, and applies explicit 15% axis limit padding.
    """
    if regime not in split_result.regimes:
        raise ValueError(
            f"Unknown regime {regime!r}; available: {list(split_result.regimes.keys())}."
        )

    xy = _resolve_plot_well_xy(gpsnet, split_result, well_xy)
    well_names = [str(w.name) for w in gpsnet.W]
    name_to_idx = {name: k for k, name in enumerate(well_names)}

    fig = Figure(figsize=figsize, dpi=int(dpi))
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)

    all_x = list(xy[:, 0].tolist())
    all_y = list(xy[:, 1].tolist())

    x_span0 = max(float(np.ptp(xy[:, 0])), 1.0)
    y_span0 = max(float(np.ptp(xy[:, 1])), 1.0)
    span0 = max(x_span0, y_span0)

    aq_xy: Optional[Tuple[float, float]] = None
    if split_result.has_aquifer:
        aq_x = 0.5 * (float(np.min(xy[:, 0])) + float(np.max(xy[:, 0])))
        aq_y = float(np.min(xy[:, 1])) - 0.22 * span0
        aq_xy = (aq_x, aq_y)
        all_x.append(aq_x)
        all_y.append(aq_y)

    # Group edges by unordered well pair so parallel channels receive distinct curvature
    pair_groups: Dict[Tuple[int, int], List[Dict[str, Any]]] = {}
    for item in split_result.channel_summary:
        u_idx = name_to_idx.get(item["source"])
        v_idx = name_to_idx.get(item["target"])
        if u_idx is None or v_idx is None:
            continue
        key = (min(u_idx, v_idx), max(u_idx, v_idx))
        pair_groups.setdefault(key, []).append(item)

    # Determine visible edges (fall back to showing all if all are below min_show_share)
    visible_items: List[Tuple[Dict[str, Any], float, float]] = []
    fallback_items: List[Tuple[Dict[str, Any], float, float]] = []
    for key, grp in pair_groups.items():
        m = len(grp)
        if m == 1:
            rads = [0.0]
        elif m == 2:
            rads = [-0.14, 0.14]
        else:
            rads = np.linspace(-0.20, 0.20, m).tolist()
        for item, rad in zip(grp, rads):
            share_map = item.get("regime_inj_shares", {})
            share = float(
                share_map.get(
                    regime,
                    item["static_inj_share"]
                    if regime == "static_trans"
                    else item["full_cycle_inj_share"],
                )
            )
            fallback_items.append((item, share, float(rad)))
            if share >= float(min_show_share):
                visible_items.append((item, share, float(rad)))

    draw_items = visible_items if visible_items else fallback_items
    channel_palette = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd"]

    # Deterministic pair indexing for staggering label positions along curves
    pair_order: Dict[Tuple[int, int], int] = {}
    for item, _, _ in draw_items:
        u_idx = name_to_idx[item["source"]]
        v_idx = name_to_idx[item["target"]]
        pkey = (min(u_idx, v_idx), max(u_idx, v_idx))
        if pkey not in pair_order:
            pair_order[pkey] = len(pair_order)

    t_cycle = (0.35, 0.65, 0.28, 0.72)
    t_candidates = (0.35, 0.65, 0.28, 0.72, 0.22, 0.78, 0.42, 0.58)
    placed_label_xy: List[Tuple[float, float]] = [
        (float(xy[k, 0]), float(xy[k, 1])) for k in range(len(well_names))
    ]
    if aq_xy is not None:
        placed_label_xy.append(aq_xy)
    min_sep = 0.14 * span0

    def _bezier_ctrl(
        x0_v: float, y0_v: float, x1_v: float, y1_v: float, rad_v: float
    ) -> Tuple[float, float]:
        xc = 0.5 * (x0_v + x1_v) + rad_v * (y1_v - y0_v)
        yc = 0.5 * (y0_v + y1_v) - rad_v * (x1_v - x0_v)
        return xc, yc

    def _bezier_point(
        x0_v: float, y0_v: float, x1_v: float, y1_v: float, rad_v: float, t_v: float
    ) -> Tuple[float, float]:
        xc, yc = _bezier_ctrl(x0_v, y0_v, x1_v, y1_v, rad_v)
        omt = 1.0 - t_v
        bx = (omt * omt) * x0_v + 2.0 * t_v * omt * xc + (t_v * t_v) * x1_v
        by = (omt * omt) * y0_v + 2.0 * t_v * omt * yc + (t_v * t_v) * y1_v
        return bx, by

    for edge_draw_idx, (item, share, rad) in enumerate(draw_items):
        u_idx = name_to_idx[item["source"]]
        v_idx = name_to_idx[item["target"]]
        x0, y0 = float(xy[u_idx, 0]), float(xy[u_idx, 1])
        x1, y1 = float(xy[v_idx, 0]), float(xy[v_idx, 1])

        if item["edge_role"] == "lateral_or_same_type":
            color = "#7f7f7f"
            lw = 1.2
            ls = "dashed"
            alpha = 0.6
        else:
            ch = int(item.get("channel", 0))
            color = channel_palette[ch % len(channel_palette)]
            lw = 1.0 + 4.5 * min(max(share, 0.0), 1.0)
            ls = "solid"
            alpha = 0.85

        patch = FancyArrowPatch(
            (x0, y0),
            (x1, y1),
            connectionstyle="arc3,rad={:.4f}".format(rad),
            arrowstyle="-|>",
            mutation_scale=13.0,
            linewidth=lw,
            linestyle=ls,
            color=color,
            alpha=alpha,
            zorder=2,
        )
        ax.add_patch(patch)
        xc, yc = _bezier_ctrl(x0, y0, x1, y1, rad)
        bx, by = _bezier_point(x0, y0, x1, y1, rad, 0.5)
        all_x.extend([float(xc), float(bx)])
        all_y.extend([float(yc), float(by)])

        if item["edge_role"] == "inj_to_prod" and share >= float(min_show_share):
            pkey = (min(u_idx, v_idx), max(u_idx, v_idx))
            p_idx_ord = pair_order[pkey]
            if len(draw_items) > 2:
                t_pref = t_cycle[(p_idx_ord + int(item.get("channel", 0)) * 0) % len(t_cycle)]
                # Check candidate t positions to avoid colliding with crossing labels or nodes
                ordered_cands = [t_pref] + [tc for tc in t_candidates if abs(tc - t_pref) > 1e-6]
                best_xy = _bezier_point(x0, y0, x1, y1, rad, t_pref)
                best_min_d = -1.0
                for tc in ordered_cands:
                    cand_x, cand_y = _bezier_point(x0, y0, x1, y1, rad, tc)
                    d_min = min(
                        float(np.hypot(cand_x - px_l, cand_y - py_l))
                        for px_l, py_l in placed_label_xy
                    )
                    if d_min >= min_sep:
                        best_xy = (cand_x, cand_y)
                        break
                    if d_min > best_min_d:
                        best_min_d = d_min
                        best_xy = (cand_x, cand_y)
                mx, my = best_xy
            else:
                mx, my = _bezier_point(x0, y0, x1, y1, rad, 0.5)

            placed_label_xy.append((mx, my))
            all_x.append(float(mx))
            all_y.append(float(my))
            lbl_txt = "{:.0f}%".format(100.0 * share)
            if item.get("channel_name", "main") != "main":
                lbl_txt = "{} {}".format(item["channel_name"], lbl_txt)
            ax.text(
                mx,
                my,
                lbl_txt,
                fontsize=7.5,
                color=color,
                ha="center",
                va="center",
                bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.75),
                zorder=3,
            )

    # Plot virtual aquifer arrows to producers
    if aq_xy is not None:
        rdata = split_result.regimes[regime]
        b_mat = rdata["prod_from_source"]
        aq_col = len(split_result.inj_names)
        for p_idx, pname in enumerate(split_result.prod_names):
            aq_share = float(b_mat[p_idx, aq_col])
            if aq_share < float(min_show_share):
                continue
            k_p = name_to_idx[pname]
            px, py = float(xy[k_p, 0]), float(xy[k_p, 1])
            aq_rad = 0.10
            patch = FancyArrowPatch(
                aq_xy,
                (px, py),
                connectionstyle="arc3,rad={:.4f}".format(aq_rad),
                arrowstyle="-|>",
                mutation_scale=13.0,
                linewidth=1.0 + 4.5 * min(max(aq_share, 0.0), 1.0),
                linestyle="solid",
                color="#17becf",
                alpha=0.85,
                zorder=2,
            )
            ax.add_patch(patch)
            xc_aq, yc_aq = _bezier_ctrl(aq_xy[0], aq_xy[1], px, py, aq_rad)
            mx, my = _bezier_point(aq_xy[0], aq_xy[1], px, py, aq_rad, 0.5)
            all_x.extend([float(xc_aq), float(mx)])
            all_y.extend([float(yc_aq), float(my)])
            ax.text(
                mx,
                my,
                "{:.0f}%".format(100.0 * aq_share),
                fontsize=7.5,
                color="#0e7c86",
                ha="center",
                va="center",
                bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.75),
                zorder=3,
            )

    # Scatter nodes
    inj_idx_list = [int(k) for k in split_result.inj_indices.tolist()]
    prod_idx_list = [int(k) for k in split_result.prod_indices.tolist()]
    if inj_idx_list:
        ax.scatter(
            xy[inj_idx_list, 0],
            xy[inj_idx_list, 1],
            marker="^",
            s=130,
            color="#1f77b4",
            edgecolors="black",
            linewidths=0.8,
            label="Injector",
            zorder=4,
        )
    if prod_idx_list:
        ax.scatter(
            xy[prod_idx_list, 0],
            xy[prod_idx_list, 1],
            marker="o",
            s=130,
            color="#d62728",
            edgecolors="black",
            linewidths=0.8,
            label="Producer",
            zorder=4,
        )
    if aq_xy is not None:
        aq_name = split_result.source_names[-1]
        ax.scatter(
            [aq_xy[0]],
            [aq_xy[1]],
            marker="D",
            s=150,
            color="#17becf",
            edgecolors="black",
            linewidths=0.8,
            label=aq_name,
            zorder=4,
        )
        aq_lbl_y = aq_xy[1] - 0.05 * span0
        all_x.append(float(aq_xy[0]))
        all_y.append(float(aq_lbl_y))
        ax.text(
            aq_xy[0],
            aq_lbl_y,
            aq_name,
            fontsize=9.0,
            fontweight="bold",
            color="#0e7c86",
            ha="center",
            va="top",
            zorder=5,
        )

    for k, wname in enumerate(well_names):
        wx = float(xy[k, 0])
        wy_lbl = float(xy[k, 1]) + 0.03 * span0
        all_x.append(wx)
        all_y.append(wy_lbl)
        ax.text(
            wx,
            wy_lbl,
            wname,
            fontsize=8.5,
            fontweight="bold",
            ha="center",
            va="bottom",
            zorder=5,
        )

    # Explicit 15% axis padding with proportional minimum transverse span floor
    # (FancyArrowPatch does not reliably trigger autoscale_view in mpl 2.2.3)
    xmin, xmax = float(min(all_x)), float(max(all_x))
    ymin, ymax = float(min(all_y)), float(max(all_y))
    min_transverse_span = max(0.35 * span0, 1.0)
    if (xmax - xmin) < min_transverse_span:
        xmid = 0.5 * (xmin + xmax)
        xmin = xmid - 0.5 * min_transverse_span
        xmax = xmid + 0.5 * min_transverse_span
    if (ymax - ymin) < min_transverse_span:
        ymid = 0.5 * (ymin + ymax)
        ymin = ymid - 0.5 * min_transverse_span
        ymax = ymid + 0.5 * min_transverse_span
    xspan = max(xmax - xmin, 1.0)
    yspan = max(ymax - ymin, 1.0)
    ax.set_xlim(xmin - 0.15 * xspan, xmax + 0.15 * xspan)
    ax.set_ylim(ymin - 0.15 * yspan, ymax + 0.15 * yspan)

    ax.set_xlabel("X [m]")
    ax.set_ylabel("Y [m]")
    ax.grid(True, linestyle="--", alpha=0.35)
    handles, _labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 1.01),
            ncol=min(4, max(1, len(handles))),
            frameon=True,
            fontsize=8,
        )
    ax.set_title(
        title
        if title is not None
        else f"Waterflood Network Split Factors ({regime}, {split_result.phase})",
        y=1.10,
    )
    fig.subplots_adjust(top=0.80)

    return _save_figure_atomic(fig, Path(out_path), dpi)


def plot_split_factor_heatmaps(
    split_result: SplitFactorResult,
    out_path: Union[str, Path],
    *,
    regimes: Optional[Sequence[str]] = None,
    title: Optional[str] = None,
    figsize: Optional[Tuple[float, float]] = None,
    dpi: int = 150,
) -> Path:
    """Plot multi-regime annotated heatmaps for ``inj -> prod`` and ``prod <- source``."""
    reg_list = (
        list(split_result.regimes.keys())
        if regimes is None
        else [str(r) for r in regimes]
    )
    if not reg_list:
        raise ValueError("regimes must be non-empty.")
    for r in reg_list:
        if r not in split_result.regimes:
            raise ValueError(
                f"Unknown regime {r!r}; available: {list(split_result.regimes.keys())}."
            )

    n_reg = len(reg_list)
    n_I = max(len(split_result.inj_names), 1)
    n_P = max(len(split_result.prod_names), 1)
    n_S = max(len(split_result.source_names), 1)

    if figsize is None:
        width = max(4.2 * n_reg + 1.5, 6.0)
        height = max(0.55 * (n_I + n_P) + 3.2, 5.8)
        use_figsize = (width, height)
    else:
        use_figsize = figsize

    fig = Figure(figsize=use_figsize, dpi=int(dpi))
    FigureCanvasAgg(fig)
    axes = fig.subplots(2, n_reg, squeeze=False)

    im_ref = None
    for col_idx, reg_name in enumerate(reg_list):
        rdata = split_result.regimes[reg_name]
        a_mat = rdata["inj_to_prod"]
        b_mat = rdata["prod_from_source"]

        # Row 0: Injector -> Producer allocation
        ax0 = axes[0, col_idx]
        if a_mat.size > 0:
            im0 = ax0.imshow(a_mat, vmin=0.0, vmax=1.0, cmap="YlGnBu", aspect="auto")
            im_ref = im0
            for r in range(a_mat.shape[0]):
                for c in range(a_mat.shape[1]):
                    val = float(a_mat[r, c])
                    ax0.text(
                        c,
                        r,
                        "{:.1f}%".format(100.0 * val),
                        ha="center",
                        va="center",
                        fontsize=7.5,
                        color="white" if val > 0.55 else "black",
                    )
        ax0.set_xticks(np.arange(len(split_result.prod_names)))
        ax0.set_xticklabels(split_result.prod_names, fontsize=8.0)
        plt.setp(ax0.get_xticklabels(), rotation=45, ha="right")
        ax0.set_yticks(np.arange(len(split_result.inj_names)))
        ax0.set_yticklabels(split_result.inj_names, fontsize=8.0)
        ax0.set_title(f"{reg_name}\ninj -> prod", fontsize=9.5)
        if col_idx == 0:
            ax0.set_ylabel("Injector")

        # Row 1: Producer <- Source share
        ax1 = axes[1, col_idx]
        if b_mat.size > 0:
            im1 = ax1.imshow(b_mat, vmin=0.0, vmax=1.0, cmap="YlGnBu", aspect="auto")
            im_ref = im1
            for r in range(b_mat.shape[0]):
                for c in range(b_mat.shape[1]):
                    val = float(b_mat[r, c])
                    ax1.text(
                        c,
                        r,
                        "{:.1f}%".format(100.0 * val),
                        ha="center",
                        va="center",
                        fontsize=7.5,
                        color="white" if val > 0.55 else "black",
                    )
        ax1.set_xticks(np.arange(len(split_result.source_names)))
        ax1.set_xticklabels(split_result.source_names, fontsize=8.0)
        plt.setp(ax1.get_xticklabels(), rotation=45, ha="right")
        ax1.set_yticks(np.arange(len(split_result.prod_names)))
        ax1.set_yticklabels(split_result.prod_names, fontsize=8.0)
        ax1.set_title(f"{reg_name}\nprod <- source", fontsize=9.5)
        if col_idx == 0:
            ax1.set_ylabel("Producer")

    fig.suptitle(
        title
        if title is not None
        else f"Waterflood Split Factors ({split_result.phase})",
        fontsize=12.0,
    )
    fig.subplots_adjust(left=0.10, right=0.88, top=0.88, bottom=0.12, wspace=0.35, hspace=0.45)
    if im_ref is not None:
        cax = fig.add_axes([0.91, 0.15, 0.02, 0.70])
        fig.colorbar(im_ref, cax=cax, label="Split Factor [-]")

    return _save_figure_atomic(fig, Path(out_path), dpi)


__all__ = [
    "StageSpec",
    "SplitFactorResult",
    "make_time_stages",
    "compute_waterflood_split_factors",
    "export_split_factors_csv",
    "plot_network_topology",
    "plot_split_factor_heatmaps",
]
