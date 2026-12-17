# -*- coding: utf-8 -*-
"""Interactive computation adapters, strict parameter validation, and job manager."""
from __future__ import absolute_import

import matplotlib
matplotlib.use("Agg")

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from datetime import datetime
from pathlib import Path
import tempfile
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
from urllib.parse import urlparse
import uuid

import numpy as np

from pymrst.ad.adjoint import SimulationSetup, _copy_schedule, _copy_well
from pymrst.ad.operators import setup_operators_tpfa
from pymrst.ad.oilwater import TwoPhaseOilWaterModel
from pymrst.ad.solver import simple_schedule
from pymrst.core.geometry import compute_geometry
from pymrst.core.grid import cart_grid
from pymrst.core.rock import make_rock
from pymrst.core.well import vertical_well
from pymrst.io import init_deck_adi_fluid
from pymrst.network import GPSNet, Network, gpsnet_simulation_setup
from pymrst.opt.assimilation import MemberParameterTransform, WellObservationSpec
from pymrst.opt.calibration import GPSNetCalibrator
from pymrst.opt.clrm import ClosedLoopConfig, run_closed_loop_mpc, slice_schedule
from pymrst.opt.controls import InjectorRateControlSpec
from pymrst.opt.diagnostics import compute_edge_phase_fluxes, diagnose_interwell_channels
from pymrst.opt.enopt import solve_enopt
from pymrst.opt.ensemble import (
    EGG_15_EDGES,
    _load_calibrated_egg_gpsnet,
    build_perturbed_gpsnet_ensemble,
    evaluate_ensemble,
    make_ensemble_adjoint_ks_eval,
    select_representative_realizations,
)
from pymrst.opt.fast_oilwater import (
    FastOilWaterAdapter,
    fast_adjoint_multi_rhs,
    fast_simulate_schedule_ad,
)
from pymrst.opt.history_matching import ObservedWellData, RobustHistoryMatchObjective
from pymrst.opt.hybrid_residual import (
    BlackBoxWellEnsemble,
    HybridResidualEnsemble,
    WellTrajectoryData,
    optimize_hybrid_controls,
)
from pymrst.opt.interventions import (
    InterventionEconomics,
    TimeVaryingInterventionSpec,
    WellConversionEvent,
    make_wct_conversion_logic,
    optimize_interventions_and_controls,
    screen_and_optimize_conversions,
)
from pymrst.opt.llm_advisor import (
    build_diagnosis_packet,
    detect_residual_anomalies,
    generate_offline_chinese_brief,
    query_llm_advisor,
)
from pymrst.opt.network_topology import (
    AquiferSpec,
    build_dead_end_free_gpsnet,
    dead_end_free_simulation_setup,
)
from pymrst.opt.objectives import (
    ks_aggregate,
    ks_weights,
    make_reactive_wcut_control_logic,
    npv_ow,
    step_production_metrics,
    temporal_smoothness_penalty,
    watercut_constraint_step,
)
from pymrst.opt.optimizers import solve_alm_projected_lbfgs, solve_ks_slsqp, unit_box_bfgs
from pymrst.opt.relperm import RelPermSpec
from pymrst.opt.risk import cvar_lower
from pymrst.opt.sparse_calibration import (
    AquiferCalibrationConfig,
    PruningConfig,
    prune_and_refit_network,
)
from pymrst.opt.split_factors import compute_waterflood_split_factors
from pymrst.torch_physics.hybrid_bridge import (
    TORCH_AVAILABLE,
    export_hybrid_mlp_weights,
    load_hybrid_weights_npz,
    reconstruct_smooth_mlp,
    save_hybrid_weights_npz,
)
from pymrst.units import barsa, day, gravity_context
from pymrst.web.safety import (
    PROJECT_ROOT,
    ConflictError,
    InputValidationError,
    JobCancelledError,
    parse_bool_param,
    parse_choice_param,
    parse_float_param,
    parse_int_param,
    parse_str_param,
    redact_secrets,
    sanitize_json_value,
)

DAY_S = float(day)
DEFAULT_EGG_DECK = Path(
    r"D:\mrst\MRST-2026a\core\examples\data\Egg\MRST\Egg_Model_ECL.DATA"
)
EGG_CAL_PARAMS_CSV = PROJECT_ROOT / "reports" / "egg_gpsnet_123" / "calibrated_parameters.csv"
EGG_TRAJ_NPZ = PROJECT_ROOT / "reports" / "egg_gpsnet_123" / "trajectories.npz"
EGG_HYBRID_WEIGHTS_NPZ = PROJECT_ROOT / "reports" / "egg_hybrid_phase3_123" / "hybrid_weights.npz"


class ModuleNotFoundError(Exception):
    """Raised when an interactive module ID is unknown."""


class JobNotFoundError(Exception):
    """Raised when a requested job ID is unknown."""


_JOBS_LOCK = threading.RLock()
_COMPUTE_LOCK = threading.RLock()
_MAX_JOBS = 50
_JOBS = OrderedDict()  # type: OrderedDict
_EXECUTOR = ThreadPoolExecutor(max_workers=1)


# ---------------------------------------------------------------------------
# Shared physical builders (strictly self-contained, zero disk mutation)
# ---------------------------------------------------------------------------

def _make_egg_like_swof_fluid(cr: float = 5.0e-9) -> Any:
    """Construct a standalone Egg-like SWOF ADIFluid with krW_tab/krO_tab/krPts."""
    swof = np.array([
        [0.10, 0.000, 0.900, 0.0],
        [0.15, 0.004, 0.720, 0.0],
        [0.20, 0.015, 0.560, 0.0],
        [0.30, 0.055, 0.340, 0.0],
        [0.40, 0.120, 0.190, 0.0],
        [0.50, 0.210, 0.095, 0.0],
        [0.60, 0.320, 0.040, 0.0],
        [0.70, 0.450, 0.012, 0.0],
        [0.80, 0.600, 0.001, 0.0],
        [0.85, 0.680, 0.000, 0.0],
    ], dtype=np.float64)
    deck = {
        "RUNSPEC": {"WATER": True, "OIL": True},
        "PROPS": {
            "DENSITY": [[900.0, 1000.0, 1.0]],
            "PVCDO": [[400.0 * barsa, 1.0, 1.0e-5 / barsa, 5.0e-3, 0.0]],
            "PVTW": [[400.0 * barsa, 1.0, 1.0e-5 / barsa, 1.0e-3, 0.0]],
            "ROCK": [[400.0 * barsa, float(cr)]],
            "SWOF": [swof],
        },
    }
    return init_deck_adi_fluid(deck)


def _build_quick_synthetic_setup(
    n_steps: int = 10,
    dt_days: float = 30.0,
    perm_md: float = 250.0,
    swof_fluid: bool = True,
    total_inj_m3d: float = 110.0,
    channel_ratio: float = 4.0,
    nc_per_edge: int = 6,
) -> Dict[str, Any]:
    """Construct a fast 4-well / 4-edge GPSNet oil-water setup (< 0.15s forward)."""
    use_fluid = _make_egg_like_swof_fluid() if swof_fluid else _make_egg_like_swof_fluid()
    G = compute_geometry(cart_grid([8, 8, 1], [120.0, 120.0, 10.0]))
    rock = make_rock(G, float(perm_md) * 1.0e-15, 0.20)
    model_true = TwoPhaseOilWaterModel(
        G, rock, use_fluid, grav_vec=np.zeros(3, dtype=np.float64), tol_cnv=1e-6
    )

    q_each = 0.5 * float(total_inj_m3d) / DAY_S
    W = None
    W = vertical_well(W, G, rock, 0, 0, well_type="rate", val=q_each, comp_i=[1.0, 0.0],
                      sign=1, name="INJ1", radius=0.1, lims={"bhp": 450.0 * barsa})
    W = vertical_well(W, G, rock, 0, 7, well_type="rate", val=q_each, comp_i=[1.0, 0.0],
                      sign=1, name="INJ2", radius=0.1, lims={"bhp": 450.0 * barsa})
    W = vertical_well(W, G, rock, 7, 0, well_type="bhp", val=380.0 * barsa, comp_i=[0.0, 1.0],
                      sign=-1, name="PROD1", radius=0.1)
    W = vertical_well(W, G, rock, 7, 7, well_type="bhp", val=380.0 * barsa, comp_i=[0.0, 1.0],
                      sign=-1, name="PROD2", radius=0.1)

    edges = [(0, 2), (0, 3), (1, 2), (1, 3)]
    ntwrk = Network(W, G, edges=edges)
    gpsnet = GPSNet(
        model_true,
        ntwrk,
        W,
        nc=int(nc_per_edge),
        p0=400.0 * barsa,
        s0=[0.12, 0.88],
        fluid=use_fluid,
        grav_vec=np.zeros(3, dtype=np.float64),
    )

    cr = float(channel_ratio)
    edge_t_mult = np.array([cr, 0.75, 0.85, max(1.0, 0.65 * cr)], dtype=np.float64)
    edge_pv_mult = np.array([0.45, 1.35, 1.25, 0.60], dtype=np.float64)

    pv_base = np.asarray(gpsnet.model.operators.pv, dtype=np.float64).copy()
    t_base = np.asarray(gpsnet.model.operators.T, dtype=np.float64).copy()
    pv_total_target = 16000.0
    edge_pv_base = (pv_total_target / float(len(edges))) * edge_pv_mult
    for ei, cix in enumerate(gpsnet.graph.cell_ix):
        pv_base[cix] = edge_pv_base[ei] / float(cix.size)

    t_edge_scale = 8.0e-11
    for ei, fix in enumerate(gpsnet.graph.face_ix):
        t_base[fix] = t_edge_scale * edge_t_mult[ei]

    gpsnet.model.operators = setup_operators_tpfa(
        gpsnet.model.G,
        gpsnet.model.rock,
        neighbors=gpsnet.model.operators.N,
        trans=t_base,
        porv=pv_base,
    )
    for w in gpsnet.W:
        w.WI = np.full(w.cells.size, 1.5e-11, dtype=np.float64)

    dts = np.full(int(n_steps), float(dt_days) * DAY_S, dtype=np.float64)
    sched = simple_schedule(dts, W=gpsnet.W)
    setup = gpsnet_simulation_setup(gpsnet, sched)
    return {
        "G_true": G,
        "rock_true": rock,
        "model_true": model_true,
        "W_true": W,
        "edges": edges,
        "gpsnet": gpsnet,
        "schedule": sched,
        "setup": setup,
        "fluid": use_fluid,
    }


def _load_egg_15edge_quick(max_steps: int = 123) -> Dict[str, Any]:
    """Load calibrated 12-well 15-edge Egg GPSNet (graceful fallback if deck absent)."""
    if DEFAULT_EGG_DECK.is_file():
        cal_csv = EGG_CAL_PARAMS_CSV if EGG_CAL_PARAMS_CSV.is_file() else None
        gpsnet, setup, params, _, _, _ = _load_calibrated_egg_gpsnet(
            DEFAULT_EGG_DECK, cal_csv, nc_per_edge=10
        )
        sched = setup.schedule
        if max_steps is not None and int(max_steps) < int(sched.step.val.size):
            sched = slice_schedule(sched, 0, int(max_steps))
            setup = SimulationSetup(
                model=setup.model, state0=setup.state0, schedule=sched
            )
        return {
            "gpsnet": gpsnet,
            "setup": setup,
            "schedule": sched,
            "params": params,
            "egg_fallback": False,
        }

    # Portable 12-well 15-edge fallback if D:\mrst\... is absent
    fluid = _make_egg_like_swof_fluid()
    G = compute_geometry(cart_grid([12, 12, 1], [100.0, 100.0, 15.0]))
    rock = make_rock(G, 150.0e-15, 0.20)
    model_true = TwoPhaseOilWaterModel(
        G, rock, fluid, grav_vec=np.zeros(3, dtype=np.float64), tol_cnv=1e-6
    )
    inj_ij = [(0, 0), (0, 5), (0, 11), (5, 0), (5, 11), (11, 0), (11, 5), (11, 11)]
    prod_ij = [(3, 3), (3, 8), (8, 3), (8, 8)]
    W = None
    for idx, (ii, jj) in enumerate(inj_ij):
        W = vertical_well(
            W, G, rock, ii, jj, well_type="rate", val=79.5 / DAY_S,
            comp_i=[1.0, 0.0], sign=1, name="INJ{}".format(idx + 1),
            radius=0.1, lims={"bhp": 450.0 * barsa},
        )
    for idx, (ii, jj) in enumerate(prod_ij):
        W = vertical_well(
            W, G, rock, ii, jj, well_type="bhp", val=395.0 * barsa,
            comp_i=[0.0, 1.0], sign=-1, name="PROD{}".format(idx + 1), radius=0.1,
        )
    ntwrk = Network(W, G, edges=EGG_15_EDGES)
    gpsnet = GPSNet(
        model_true, ntwrk, W, nc=10, p0=400.0 * barsa, s0=[0.1, 0.9], fluid=fluid,
        grav_vec=np.zeros(3, dtype=np.float64),
    )
    use_steps = 123 if max_steps is None else int(max_steps)
    dts = np.full(use_steps, 30.0 * DAY_S, dtype=np.float64)
    sched = simple_schedule(dts, W=gpsnet.W)
    setup = gpsnet_simulation_setup(gpsnet, sched)
    return {
        "gpsnet": gpsnet,
        "setup": setup,
        "schedule": sched,
        "params": None,
        "egg_fallback": True,
    }


def _scale_schedule_injectors(schedule: Any, scale: float) -> Any:
    sched = _copy_schedule(schedule)
    s_val = float(scale)
    if abs(s_val - 1.0) <= 1e-12:
        return sched
    for ctrl in sched.control:
        if ctrl.W is None:
            continue
        for w in ctrl.W:
            if int(w.sign) > 0:
                w.val = float(w.val) * s_val
                if w.lims is not None and "rate" in w.lims:
                    w.lims = dict(w.lims)
                    w.lims["rate"] = float(w.val)
    return sched


def _node_positions(
    wells: Sequence[Any], extra_nodes: Optional[List[Dict[str, Any]]] = None
) -> List[Dict[str, Any]]:
    injs = [w for w in wells if int(getattr(w, "sign", 1)) > 0]
    prods = [w for w in wells if int(getattr(w, "sign", -1)) < 0]
    nodes = []  # type: List[Dict[str, Any]]
    inj_idx = 0
    prod_idx = 0
    for idx, w in enumerate(wells):
        sign = int(getattr(w, "sign", 1))
        name = str(getattr(w, "name", "W{}".format(idx)))
        if sign > 0:
            y = (inj_idx + 1) / float(len(injs) + 1)
            inj_idx += 1
            nodes.append({"id": name, "label": name, "role": "INJ", "x": 0.14, "y": round(y, 3)})
        else:
            y = (prod_idx + 1) / float(len(prods) + 1)
            prod_idx += 1
            nodes.append({"id": name, "label": name, "role": "PROD", "x": 0.86, "y": round(y, 3)})
    if extra_nodes:
        nodes.extend(extra_nodes)
    return nodes


def _compute_field_series(
    states: Sequence[Any],
    schedule: Any,
    *,
    oil_price: float = 126.0,
    water_prod_cost: float = 19.0,
    water_inj_cost: float = 6.0,
    discount_factor: float = 0.10,
    early_window_days: float = 1800.0,
) -> Dict[str, Any]:
    m = step_production_metrics(
        states,
        schedule,
        oil_price=float(oil_price),
        water_prod_cost=float(water_prod_cost),
        water_inj_cost=float(water_inj_cost),
        discount_factor=float(discount_factor),
        early_window_days=float(early_window_days),
    )
    fopr = np.asarray(m["FOPR"], dtype=np.float64)
    fwpr = np.asarray(m["FWPR"], dtype=np.float64)
    fwir = np.asarray(m["FWIR"], dtype=np.float64)
    fwct = np.asarray(m["FWCT"], dtype=np.float64)
    dt_days = np.asarray(m["dt_days"], dtype=np.float64)
    t_days = np.asarray(m["t_days"], dtype=np.float64)
    signs = np.asarray(m["well_signs"], dtype=np.intp)
    inj_mask = signs > 0
    bhp_mat = np.asarray(m["bhp"], dtype=np.float64) / float(barsa)
    mean_inj_bhp = (
        np.mean(bhp_mat[:, inj_mask], axis=1)
        if np.any(inj_mask)
        else np.zeros(len(t_days), dtype=np.float64)
    )
    return {
        "t_days": t_days.tolist(),
        "fopr": fopr.tolist(),
        "fwpr": fwpr.tolist(),
        "fwir": fwir.tolist(),
        "fwct": fwct.tolist(),
        "mean_inj_bhp_bar": mean_inj_bhp.tolist(),
        "npv_disc": float(m["npv_disc"]),
        "npv_musd": float(m["npv_disc"]) / 1.0e6,
        "max_fwct_early": float(m["max_fwct_early"]),
        "max_fwct": float(np.max(fwct)) if fwct.size else 0.0,
        "cum_oil_m3": float(m.get("cum_oil_m3", np.sum(fopr * dt_days))),
        "cum_water_prod_m3": float(m.get("cum_water_prod_m3", np.sum(fwpr * dt_days))),
        "cum_water_inj_m3": float(m.get("cum_water_inj_m3", np.sum(fwir * dt_days))),
        "shut_in_events": m.get("shut_in_events", []),
    }


def _build_waterflood_evaluators(
    setup: SimulationSetup,
    spec: InjectorRateControlSpec,
    *,
    wcut_max: float,
    early_days: float,
    oil_price: float,
    water_prod_cost: float,
    water_inj_cost: float,
    discount_factor: float = 0.10,
    smooth_weight: float = 1e-3,
    obj_scale: float = 1.0e6,
    adapter: Optional[FastOilWaterAdapter] = None,
    control_logic_factory: Optional[Callable[[], Any]] = None,
) -> Dict[str, Any]:
    adp = FastOilWaterAdapter(setup.model) if adapter is None else adapter
    nc = adp.nc
    dts = np.asarray(setup.schedule.step.val, dtype=np.float64).ravel()
    t_days = np.cumsum(dts) / DAY_S
    total_days = float(t_days[-1]) if t_days.size else 0.0
    eff_early_days = min(float(early_days), total_days) if total_days > 0.0 else float(early_days)
    wct_steps = [int(i) for i in np.flatnonzero(t_days <= eff_early_days + 1e-6)]
    if not wct_steps and len(t_days) > 0:
        wct_steps = list(range(len(t_days)))

    def _eval_alm(u: np.ndarray, mu: np.ndarray, rho: float) -> Dict[str, Any]:
        u_vec = np.clip(np.asarray(u, dtype=np.float64).ravel(), 0.0, 1.0)
        sched = spec.schedule_from_u(u_vec)
        logic = control_logic_factory() if control_logic_factory is not None else None
        _, sts, rep = fast_simulate_schedule_ad(
            setup.state0, setup.model, sched, adapter=adp, control_logic=logic
        )
        if rep.get("Failure") or len(sts) != len(dts):
            return {
                "L_val": 1e6, "L_grad": np.zeros(spec.dim),
                "obj": -1e9, "c_vec": np.ones(len(wct_steps)),
                "max_viol": 1.0, "failed": True,
            }
        eff_sched = rep.get("EffectiveSchedule", sched)
        npv_val = float(npv_ow(
            sts, eff_sched,
            oil_price=oil_price, water_prod_cost=water_prod_cost,
            water_inj_cost=water_inj_cost, discount_factor=discount_factor,
        ))
        sm_val, sm_grad = temporal_smoothness_penalty(
            u_vec.reshape(spec.n_ctrl, spec.n_inj), weight=float(smooth_weight)
        )
        c_vec = np.zeros(len(wct_steps), dtype=np.float64)
        c_grads = {}
        for idx, s in enumerate(wct_steps):
            cv, gx = watercut_constraint_step(sts[s], wcut_max=float(wcut_max), mode="field", nc=nc)
            c_vec[idx] = cv
            c_grads[s] = gx
        eff = np.maximum(0.0, mu + rho * c_vec)
        eff_map = {s: float(eff[idx]) for idx, s in enumerate(wct_steps)}

        def _rhs(step: int, state: Any, dt: float, wells: Any) -> np.ndarray:
            g = -npv_ow(
                sts, eff_sched,
                oil_price=oil_price, water_prod_cost=water_prod_cost,
                water_inj_cost=water_inj_cost, discount_factor=discount_factor,
                compute_partials=True, t_step=step, nc=nc,
            ) / float(obj_scale)
            if step in eff_map and eff_map[step] > 0.0:
                g = g + eff_map[step] * c_grads[step]
            return g

        adj = fast_adjoint_multi_rhs(setup.state0, sts, setup.model, eff_sched, _rhs, adapter=adp)
        L_grad = spec.grad_u_from_per_step_rate(adj["per_step_rate"][:, :, 0]) + sm_grad.ravel()
        pen_term = (0.5 / float(rho)) * float(np.sum(eff ** 2 - mu ** 2))
        return {
            "L_val": (-npv_val / float(obj_scale)) + float(sm_val) + pen_term,
            "L_grad": L_grad,
            "obj": npv_val,
            "c_vec": c_vec,
            "max_viol": float(np.max(c_vec)) if c_vec.size else 0.0,
            "failed": False,
        }

    def _eval_ks(u: np.ndarray) -> Dict[str, Any]:
        u_vec = np.clip(np.asarray(u, dtype=np.float64).ravel(), 0.0, 1.0)
        sched = spec.schedule_from_u(u_vec)
        logic = control_logic_factory() if control_logic_factory is not None else None
        _, sts, rep = fast_simulate_schedule_ad(
            setup.state0, setup.model, sched, adapter=adp, control_logic=logic
        )
        if rep.get("Failure") or len(sts) != len(dts):
            return {
                "obj": -1e9, "grad_obj": np.zeros(spec.dim),
                "g_ks": np.ones(1), "J_ks": np.zeros((1, spec.dim)),
                "c_true": np.ones(len(wct_steps)), "max_true_viol": 1.0, "failed": True,
            }
        eff_sched = rep.get("EffectiveSchedule", sched)
        npv_val = float(npv_ow(
            sts, eff_sched,
            oil_price=oil_price, water_prod_cost=water_prod_cost,
            water_inj_cost=water_inj_cost, discount_factor=discount_factor,
        ))
        sm_val, sm_grad = temporal_smoothness_penalty(
            u_vec.reshape(spec.n_ctrl, spec.n_inj), weight=float(smooth_weight)
        )
        c_vec = np.zeros(len(wct_steps), dtype=np.float64)
        c_grads = {}
        for idx, s in enumerate(wct_steps):
            cv, gx = watercut_constraint_step(sts[s], wcut_max=float(wcut_max), mode="field", nc=nc)
            c_vec[idx] = cv
            c_grads[s] = gx
        beta = 150.0
        g_ks = np.array([ks_aggregate(c_vec, beta=beta)], dtype=np.float64)
        w_ks = ks_weights(c_vec, beta=beta)
        w_map = {s: float(w_ks[idx]) for idx, s in enumerate(wct_steps)}

        def _rhs(step: int, state: Any, dt: float, wells: Any) -> np.ndarray:
            nw = len(state.well_sol)
            R = np.zeros((2 * nc + 3 * nw, 2), dtype=np.float64)
            R[:, 0] = npv_ow(
                sts, eff_sched,
                oil_price=oil_price, water_prod_cost=water_prod_cost,
                water_inj_cost=water_inj_cost, discount_factor=discount_factor,
                compute_partials=True, t_step=step, nc=nc,
            )
            if step in w_map:
                R[:, 1] = w_map[step] * c_grads[step]
            return R

        adj = fast_adjoint_multi_rhs(setup.state0, sts, setup.model, eff_sched, _rhs, adapter=adp)
        grad_u = spec.grad_u_from_per_step_rate(adj["per_step_rate"])
        grad_obj = grad_u[:, 0] - float(obj_scale) * sm_grad.ravel()
        return {
            "obj": npv_val - float(obj_scale) * float(sm_val),
            "grad_obj": grad_obj,
            "g_ks": g_ks,
            "J_ks": grad_u[:, 1][None, :],
            "c_true": c_vec,
            "max_true_viol": float(np.max(c_vec)) if c_vec.size else 0.0,
            "failed": False,
        }

    return {
        "eval_alm": _eval_alm,
        "eval_ks": _eval_ks,
        "effective_early_days": eff_early_days,
        "wct_steps": wct_steps,
    }


# ---------------------------------------------------------------------------
# Module Runners (1..8)
# ---------------------------------------------------------------------------

def _run_phase1_forward_diag(params: Dict[str, Any]) -> Dict[str, Any]:
    preset = params["preset"]
    n_steps = params["n_steps"]
    inj_rate_scale = params["inj_rate_scale"]
    oil_price = params["oil_price"]
    water_prod_cost = params["water_prod_cost"]
    water_inj_cost = params["water_inj_cost"]
    discount_factor = params["discount_factor"]
    run_adjoint_diagnostics = params["run_adjoint_diagnostics"]

    egg_fallback = False
    if preset == "egg_15edge_calibrated":
        egg = _load_egg_15edge_quick(max_steps=n_steps)
        gpsnet = egg["gpsnet"]
        setup = egg["setup"]
        sched = _scale_schedule_injectors(egg["schedule"], inj_rate_scale)
        egg_fallback = bool(egg["egg_fallback"])
        early_win = 1800.0
    else:
        built = _build_quick_synthetic_setup(
            n_steps=n_steps, dt_days=30.0, perm_md=250.0, swof_fluid=True,
            total_inj_m3d=110.0, channel_ratio=4.0,
        )
        gpsnet = built["gpsnet"]
        setup = built["setup"]
        sched = _scale_schedule_injectors(built["schedule"], inj_rate_scale)
        early_win = 240.0

    adapter = FastOilWaterAdapter(setup.model)
    with gravity_context("reset", "on"):
        _, states, report = fast_simulate_schedule_ad(
            setup.state0, setup.model, sched, adapter=adapter
        )
        series = _compute_field_series(
            states, sched,
            oil_price=oil_price, water_prod_cost=water_prod_cost,
            water_inj_cost=water_inj_cost, discount_factor=discount_factor,
            early_window_days=early_win,
        )
        if run_adjoint_diagnostics:
            diag = diagnose_interwell_channels(
                setup.state0, states, setup.model, sched, gpsnet,
                oil_price=oil_price, water_prod_cost=water_prod_cost,
                water_inj_cost=water_inj_cost, discount_factor=discount_factor,
                adapter=adapter,
            )
            ranked = list(diag["table_ranked"])
        else:
            flux_info = compute_edge_phase_fluxes(
                states, setup.model, gpsnet, schedule=sched, adapter=adapter
            )
            first_W = sched.control[0].W or []
            well_names = [str(w.name) for w in first_W]
            en = gpsnet.graph.end_nodes
            ranked = []
            for e in range(int(en.shape[0])):
                u_i, v_i = int(en[e, 0]), int(en[e, 1])
                ranked.append({
                    "edge_id": e,
                    "label": "Edge_{:02d} ({}->{})".format(e, well_names[u_i], well_names[v_i]),
                    "injector": well_names[u_i],
                    "producer": well_names[v_i],
                    "cum_water_m3": float(flux_info["cum_water_m3"][e]),
                    "cum_oil_m3": float(flux_info["cum_oil_m3"][e]),
                    "bt_day_5pct": float(flux_info["bt_day_5pct"][e]),
                    "bt_day_50pct": float(flux_info["bt_day_50pct"][e]),
                    "dNPV_dlnT": 0.0,
                    "role": "Forward Flux Only",
                })
            ranked.sort(key=lambda r: -r["cum_water_m3"])

    # Compute simple mass-balance residual between net well volume and edge flux
    total_prod_w = series["cum_water_prod_m3"]
    edge_labels = [str(r.get("label", "")) for r in ranked[:15]]
    dnpv_musd = [round(float(r.get("dNPV_dlnT", 0.0)) / 1.0e6, 4) for r in ranked[:15]]

    nodes = _node_positions(gpsnet.W)
    net_edges = []
    for r in ranked:
        dn = float(r.get("dNPV_dlnT", 0.0))
        role_str = str(r.get("role", ""))
        is_thief = "Thief" in role_str or dn < 0.0
        net_edges.append({
            "id": "e-{}".format(r.get("edge_id", len(net_edges))),
            "source": str(r.get("injector", "")),
            "target": str(r.get("producer", "")),
            "weight": round(max(0.4, min(4.0, float(r.get("cum_water_m3", 1.0)) / max(total_prod_w, 1.0) * 6.0)), 3),
            "role": "thief" if is_thief else "beneficial",
            "channel": role_str,
        })

    table_rows = []
    for r in ranked:
        bt5 = r.get("bt_day_5pct")
        bt50 = r.get("bt_day_50pct")
        table_rows.append([
            int(r.get("edge_id", 0)),
            str(r.get("injector", "")),
            str(r.get("producer", "")),
            round(float(r.get("dNPV_dlnT", 0.0)) / 1.0e6, 4),
            round(float(r.get("cum_water_m3", 0.0)), 1),
            round(float(r.get("cum_oil_m3", 0.0)), 1),
            None if bt5 is None or not np.isfinite(bt5) else round(float(bt5), 1),
            None if bt50 is None or not np.isfinite(bt50) else round(float(bt50), 1),
            str(r.get("role", "")),
        ])

    top_thief = ranked[0] if ranked else {}
    top_name = "{}->{}".format(top_thief.get("injector", "?"), top_thief.get("producer", "?"))

    return {
        "summary_cards": [
            {"label": "折现净现值 (NPV)", "value": round(series["npv_musd"], 3), "unit": "$M"},
            {"label": "累计产油量", "value": round(series["cum_oil_m3"], 1), "unit": "m³"},
            {"label": "累计产水量", "value": round(series["cum_water_prod_m3"], 1), "unit": "m³"},
            {"label": "早期最大含水率", "value": round(series["max_fwct_early"], 4)},
            {"label": "头号通道诊断", "value": top_name,
             "delta": "dNPV/dlnT {:.3f}$M".format(float(top_thief.get("dNPV_dlnT", 0.0)) / 1e6)},
        ],
        "charts": [
            {
                "id": "fwd-rates",
                "type": "line",
                "title": "全区 FOPR / FWPR / FWIR 生产动态",
                "x": series["t_days"],
                "x_label": "开发时间 (天)",
                "y_label": "速率 (m³/d)",
                "series": [
                    {"name": "FOPR [m3/d]", "y": series["fopr"]},
                    {"name": "FWPR [m3/d]", "y": series["fwpr"]},
                    {"name": "FWIR [m3/d]", "y": series["fwir"], "dashed": True},
                ],
            },
            {
                "id": "fwd-wct-bhp",
                "type": "line",
                "title": "全区综合含水率 (FWCT) 演化",
                "x": series["t_days"],
                "x_label": "开发时间 (天)",
                "y_label": "含水率",
                "threshold": {"value": 0.85, "label": "0.85 高含水警戒线"},
                "series": [
                    {"name": "FWCT", "y": series["fwct"]},
                ],
            },
            {
                "id": "fwd-bhp",
                "type": "line",
                "title": "注水井平均井底流压 (BHP)",
                "x": series["t_days"],
                "x_label": "开发时间 (天)",
                "y_label": "压力 (bar)",
                "series": [
                    {"name": "平均注水 BHP (bar)", "y": series["mean_inj_bhp_bar"]},
                ],
            },
            {
                "id": "fwd-dnpv-bar",
                "type": "bar",
                "title": "各边伴随灵敏度 dNPV/d(ln T) ($M) — 负值为调剖降 T 增效靶区",
                "x": edge_labels,
                "labels": edge_labels,
                "x_label": "井间通道",
                "y_label": "dNPV/dlnT ($M)",
                "series": [{"name": "dNPV/dlnT ($M)", "y": dnpv_musd}],
            },
            {
                "id": "fwd-network",
                "type": "network",
                "title": "GPSNet 井间通道窜流与驱替拓扑图",
                "nodes": nodes,
                "edges": net_edges,
            },
        ],
        "tables": [
            {
                "id": "channeling-rank",
                "title": "井间通道伴随诊断与通量分解明细",
                "columns": ["边ID", "注水井", "采油井", "dNPV/dlnT($M)", "累计产水(m³)", "累计产油(m³)", "5%见水(d)", "50%见水(d)", "诊断结论"],
                "rows": table_rows,
            }
        ],
        "markdown_brief": (
            "### 第1期提速前向与通道伴随诊断简报\n\n"
            "- **算例配置**：`{preset}`（`{n_steps}` 步，注水倍率 `{scale:.2f}x`），油价 `${op}/m³`，水处理 `${wp}/m³`。\n"
            "- **伴随敏感度**：头号调剖候选通道为 **{top}**（`dNPV/dlnT = {dn:.3f}$M`）。"
        ).format(
            preset=preset, n_steps=len(states), scale=inj_rate_scale,
            op=oil_price, wp=water_prod_cost, top=top_name,
            dn=float(top_thief.get("dNPV_dlnT", 0.0)) / 1.0e6,
        ),
        "diagnostics": {
            "preset": preset,
            "egg_fallback": egg_fallback,
            "run_adjoint_diagnostics": bool(run_adjoint_diagnostics),
            "n_edges": len(ranked),
            "solver_steps": len(states),
            "report_keys": sorted(list(report.keys())) if isinstance(report, dict) else [],
        },
    }


def _run_phase1_history_relperm(params: Dict[str, Any]) -> Dict[str, Any]:
    preset = params["preset"]
    loss_type = params["loss_type"]
    huber_delta = params["huber_delta"]
    fw_weight = params["fw_weight"]
    nan_fraction = params["nan_fraction"]
    outlier_fraction = params["outlier_fraction"]
    relperm_mode = params["relperm_mode"]
    tikhonov_weight = params["tikhonov_weight"]
    maxiter = params["maxiter"]
    seed = params["seed"]

    rng = np.random.RandomState(int(seed))
    egg_fallback = False

    if preset == "egg_15edge_quick":
        egg = _load_egg_15edge_quick(max_steps=30)
        gpsnet_truth = egg["gpsnet"]
        setup_truth = egg["setup"]
        sched = egg["schedule"]
        egg_fallback = bool(egg["egg_fallback"])
        base_fluid = setup_truth.model.fluid
        # Create perturbed initial model by scaling PV/T
        egg_init = _load_egg_15edge_quick(max_steps=30)
        gpsnet_init = egg_init["gpsnet"]
        setup_init = egg_init["setup"]
        pv_pert = np.asarray(setup_init.model.operators.pv, dtype=np.float64) * 1.25
        t_pert = np.asarray(setup_init.model.operators.T, dtype=np.float64) * 0.65
        setup_init.model.operators = setup_operators_tpfa(
            setup_init.model.G, setup_init.model.rock,
            neighbors=setup_init.model.operators.N, trans=t_pert, porv=pv_pert,
        )
    else:
        built_base = _build_quick_synthetic_setup(
            n_steps=10, dt_days=30.0, perm_md=250.0, swof_fluid=True,
            total_inj_m3d=120.0, channel_ratio=3.8,
        )
        base_fluid = built_base["fluid"]
        if relperm_mode != "none":
            rp_true = RelPermSpec(mode=relperm_mode, base_fluid=base_fluid, active_params=("swcr", "sowcr", "krw", "kro"))
            fluid_true = rp_true.build_fluid(base_fluid, {"swcr": 0.12, "sowcr": 0.16, "krw": 0.72, "kro": 0.88})
            built_base["gpsnet"].model.fluid = fluid_true
            built_base["setup"].model.fluid = fluid_true
        setup_truth = built_base["setup"]
        sched = built_base["schedule"]

        built_init = _build_quick_synthetic_setup(
            n_steps=10, dt_days=30.0, perm_md=250.0, swof_fluid=True,
            total_inj_m3d=120.0, channel_ratio=1.6,
        )
        gpsnet_init = built_init["gpsnet"]
        setup_init = built_init["setup"]

    with gravity_context("reset", "on"):
        _, truth_states, _ = fast_simulate_schedule_ad(
            setup_truth.state0, setup_truth.model, sched
        )
        _, init_states, _ = fast_simulate_schedule_ad(
            setup_init.state0, setup_init.model, sched
        )

    obs_clean = ObservedWellData.from_states(truth_states)
    qWs_d = obs_clean.qWs.copy()
    qOs_d = obs_clean.qOs.copy()
    bhp_d = obs_clean.bhp.copy()
    fw_d = obs_clean.fw.copy()

    shape = qOs_d.shape
    mask_qOs = np.ones(shape, dtype=bool)
    mask_qWs = np.ones(shape, dtype=bool)
    if nan_fraction > 0.0:
        nan_mask = rng.rand(*shape) < float(nan_fraction)
        # Keep at least step 0 valid
        nan_mask[0, :] = False
        mask_qOs = ~nan_mask
        mask_qWs = ~nan_mask

    if outlier_fraction > 0.0:
        out_mask = rng.rand(*shape) < float(outlier_fraction)
        out_mask[0, :] = False
        qOs_d[out_mask] = qOs_d[out_mask] * 1.8
        qWs_d[out_mask] = qWs_d[out_mask] * 1.8

    # Inject mild Gaussian noise
    qOs_d = qOs_d * (1.0 + 0.02 * rng.randn(*shape))
    qWs_d = qWs_d * (1.0 + 0.02 * rng.randn(*shape))

    obs_dirty = ObservedWellData(
        qWs=qWs_d, qOs=qOs_d, bhp=bhp_d, fw=fw_d,
        status=obs_clean.status, signs=obs_clean.signs, well_names=obs_clean.well_names,
        mask_qWs=mask_qWs, mask_qOs=mask_qOs,
    )
    objective = RobustHistoryMatchObjective(
        obs_dirty,
        water_rate_weight=1.0,
        oil_rate_weight=1.0,
        bhp_weight=0.25,
        fw_weight=float(fw_weight),
        loss_type=str(loss_type),
        huber_delta=float(huber_delta),
    )

    rp_spec = None
    init_rp_vals = None
    if relperm_mode != "none":
        rp_spec = RelPermSpec(
            mode=str(relperm_mode),
            base_fluid=base_fluid,
            active_params=("swcr", "sowcr", "krw", "kro"),
        )
        init_rp_vals = {"swcr": 0.08, "sowcr": 0.11, "krw": 0.55, "kro": 0.95}

    with gravity_context("reset", "on"):
        cal = GPSNetCalibrator(
            gpsnet_init,
            setup_init,
            objective,
            relperm_spec=rp_spec,
            base_fluid=base_fluid if rp_spec is not None else None,
            init_relperm_vals=init_rp_vals,
            prior_weights=float(tikhonov_weight),
        )
        res = cal.run(maxiter=int(maxiter), maxfun=int(maxiter) * 3)

    truth_series = _compute_field_series(truth_states, sched)
    init_series = _compute_field_series(init_states, sched)
    opt_series = _compute_field_series(res.opt_states, sched)

    hist_iters = list(range(len(res.history_rows)))
    hist_total = [float(r.get("misfit", r.get("total_misfit", 0.0))) for r in res.history_rows]
    hist_data = [float(r.get("data_misfit", r.get("misfit", 0.0))) for r in res.history_rows]
    if not hist_iters:
        hist_iters = [0, 1]
        hist_total = [float(res.misfit_init), float(res.misfit_opt)]
        hist_data = [float(res.data_misfit_init), float(res.data_misfit_opt)]

    charts = [
        {
            "id": "hm-conv",
            "type": "line",
            "title": "L-BFGS-B 目标函数收敛轨迹",
            "x": hist_iters,
            "x_label": "迭代步",
            "y_label": "目标函数",
            "series": [
                {"name": "总目标 (含正则)", "y": hist_total},
                {"name": "数据拟合误差", "y": hist_data, "dashed": True},
            ],
        },
        {
            "id": "hm-fopr",
            "type": "line",
            "title": "全区日产油对比 (真值 vs 初始 vs 标定后)",
            "x": truth_series["t_days"],
            "x_label": "开发时间 (天)",
            "y_label": "FOPR [m3/d]",
            "series": [
                {"name": "真值", "y": truth_series["fopr"]},
                {"name": "未标定初值", "y": init_series["fopr"], "dashed": True},
                {"name": "联合标定后", "y": opt_series["fopr"]},
            ],
        },
        {
            "id": "hm-fwct",
            "type": "line",
            "title": "全区含水率对比 (真值 vs 初始 vs 标定后)",
            "x": truth_series["t_days"],
            "x_label": "开发时间 (天)",
            "y_label": "FWCT",
            "series": [
                {"name": "真值", "y": truth_series["fwct"]},
                {"name": "未标定初值", "y": init_series["fwct"], "dashed": True},
                {"name": "联合标定后", "y": opt_series["fwct"]},
            ],
        },
    ]

    param_rows = []
    for pr in res.parameter_rows[:20]:
        p_group = str(pr.get("param_group", ""))
        p_entity = str(pr.get("entity", ""))
        p_name = "{}:{}".format(p_group, p_entity) if p_group else str(pr.get("name", p_entity))
        v_init = float(pr.get("init_value", pr.get("init_val", pr.get("init", 0.0))))
        v_cal = float(pr.get("cal_value", pr.get("opt_val", pr.get("opt", 0.0))))
        mult = pr.get("multiplier")
        if mult is not None and np.isfinite(float(mult)):
            rel_pct = (float(mult) - 1.0) * 100.0
        elif "rel_change_pct" in pr:
            rel_pct = float(pr.get("rel_change_pct", 0.0))
        else:
            rel_pct = ((v_cal - v_init) / max(abs(v_init), 1e-12)) * 100.0
        param_rows.append([
            p_name,
            round(v_init, 4),
            round(v_cal, 4),
            round(rel_pct, 2),
        ])

    if rp_spec is not None:
        sw_grid = np.linspace(0.05, 0.95, 21)
        krw0, kro0, _, _ = rp_spec.eval_kr_and_param_derivs(sw_grid, res.init_relperm_values)
        krw1, kro1, _, _ = rp_spec.eval_kr_and_param_derivs(sw_grid, res.opt_relperm_values)
        charts.append({
            "id": "hm-relperm",
            "type": "line",
            "title": "相渗曲线反演对比 (初始 vs 标定后)",
            "x": np.round(sw_grid, 3).tolist(),
            "x_label": "含水饱和度 Sw",
            "y_label": "相对渗透率 kr",
            "series": [
                {"name": "krw (初始)", "y": krw0.tolist(), "dashed": True},
                {"name": "krw (标定)", "y": krw1.tolist()},
                {"name": "kro (初始)", "y": kro0.tolist(), "dashed": True},
                {"name": "kro (标定)", "y": kro1.tolist()},
            ],
        })
        for k in ("swcr", "sowcr", "krw", "kro"):
            v0 = float(res.init_relperm_values.get(k, 0.0))
            v1 = float(res.opt_relperm_values.get(k, 0.0))
            rel_pct = ((v1 - v0) / max(abs(v0), 1e-12)) * 100.0
            param_rows.append(["relperm." + k, round(v0, 4), round(v1, 4), round(rel_pct, 2)])

    if not param_rows:
        param_rows.append(["total_misfit", round(float(res.misfit_init), 4), round(float(res.misfit_opt), 4), round(-float(res.rel_drop_pct), 2)])

    return {
        "summary_cards": [
            {"label": "总目标下降率", "value": round(float(res.rel_drop_pct), 2), "unit": "%"},
            {"label": "数据误差下降率", "value": round(float(res.data_rel_drop_pct), 2), "unit": "%"},
            {"label": "标定后总目标", "value": round(float(res.misfit_opt), 5)},
            {"label": "迭代 / 评估次数", "value": "{} / {}".format(int(res.n_iters), int(res.n_evals))},
            {"label": "相渗联合反演", "value": relperm_mode.upper()},
        ],
        "charts": charts,
        "tables": [
            {
                "id": "hm-param-table",
                "title": "标定参数前后对比表",
                "columns": ["参数", "初始值", "标定值", "相对变化(%)"],
                "rows": param_rows,
            }
        ],
        "markdown_brief": (
            "### 第1期鲁棒历史拟合与相渗反演简报\n\n"
            "- **抗噪配置**：`{preset}`，`loss={loss}` (`delta={hd}`)，缺测率 `{nf:.0%}`，野值率 `{of:.0%}`。\n"
            "- **标定结果**：总目标下降 **{drop:.2f}%**，纯数据拟合误差下降 **{ddrop:.2f}%**。"
        ).format(
            preset=preset, loss=loss_type, hd=huber_delta,
            nf=nan_fraction, of=outlier_fraction,
            drop=res.rel_drop_pct, ddrop=res.data_rel_drop_pct,
        ),
        "diagnostics": {
            "preset": preset,
            "egg_fallback": egg_fallback,
            "misfit_init": float(res.misfit_init),
            "misfit_opt": float(res.misfit_opt),
            "data_misfit_init": float(res.data_misfit_init),
            "data_misfit_opt": float(res.data_misfit_opt),
            "n_iters": int(res.n_iters),
            "n_evals": int(res.n_evals),
        },
    }


def _run_phase1_npv_opt(params: Dict[str, Any]) -> Dict[str, Any]:
    preset = params["preset"]
    optimizer = params["optimizer"]
    wcut_max = params["wcut_max"]
    early_days = params["early_days"]
    n_ctrl_periods = params["n_ctrl_periods"]
    total_inj_max_m3d = params["total_inj_max_m3d"]
    smooth_weight = params["smooth_weight"]
    oil_price = params["oil_price"]
    water_prod_cost = params["water_prod_cost"]
    water_inj_cost = params["water_inj_cost"]
    enable_reactive_shutin = params["enable_reactive_shutin"]
    max_it = params["max_it"]

    egg_fallback = False
    if preset == "egg_15edge_npv":
        egg = _load_egg_15edge_quick(max_steps=60)
        setup = egg["setup"]
        sched = egg["schedule"]
        egg_fallback = bool(egg["egg_fallback"])
        obj_scale = 1.0e7
    else:
        n_steps_use = max(10, int(n_ctrl_periods) * 2)
        built = _build_quick_synthetic_setup(
            n_steps=n_steps_use, dt_days=30.0, perm_md=250.0, swof_fluid=True,
            total_inj_m3d=min(float(total_inj_max_m3d), 120.0), channel_ratio=4.5,
        )
        setup = built["setup"]
        sched = built["schedule"]
        obj_scale = 1.0e6

    inj_idx = [i for i, w in enumerate(sched.control[0].W) if int(w.sign) > 0]
    total_inj_max_m3s = float(total_inj_max_m3d) / DAY_S
    rate_hi_each = max(total_inj_max_m3s * 0.85, (total_inj_max_m3s / max(len(inj_idx), 1)) * 1.8)
    spec = InjectorRateControlSpec(
        sched,
        n_ctrl_periods=int(n_ctrl_periods),
        injector_indices=inj_idx,
        rate_bounds=(0.0, rate_hi_each),
        total_inj_max=total_inj_max_m3s,
    )
    lin_eq, lin_ineq = spec.linear_constraints()
    adapter = FastOilWaterAdapter(setup.model)
    logic_factory = (
        (lambda: make_reactive_wcut_control_logic(wcut_lim=float(wcut_max)))
        if enable_reactive_shutin
        else None
    )
    evals = _build_waterflood_evaluators(
        setup, spec,
        wcut_max=wcut_max, early_days=early_days,
        oil_price=oil_price, water_prod_cost=water_prod_cost, water_inj_cost=water_inj_cost,
        smooth_weight=smooth_weight, obj_scale=obj_scale,
        adapter=adapter, control_logic_factory=logic_factory,
    )
    eff_early_days = evals["effective_early_days"]

    u_uni = np.full(spec.dim, 0.5, dtype=np.float64)
    # Respect linear total_inj_max constraint on u0
    if lin_ineq is not None:
        from pymrst.opt.risk import project_controls_feasible
        u_uni = project_controls_feasible(u_uni, spec)

    cases = []  # type: List[Tuple[str, Dict[str, Any]]]
    with gravity_context("reset", "on"):
        # 1. Uniform baseline
        sched_uni = spec.schedule_from_u(u_uni)
        _, st_uni, _ = fast_simulate_schedule_ad(setup.state0, setup.model, sched_uni, adapter=adapter)
        s_uni = _compute_field_series(
            st_uni, sched_uni,
            oil_price=oil_price, water_prod_cost=water_prod_cost,
            water_inj_cost=water_inj_cost, early_window_days=eff_early_days,
        )
        cases.append(("均匀定注基准", {
            "series": s_uni, "u": u_uni, "feasible": s_uni["max_fwct_early"] <= wcut_max + 1e-3,
            "history": [],
        }))

        if optimizer in ("reactive_shutin", "compare_all"):
            ctrl_react = make_reactive_wcut_control_logic(wcut_lim=float(wcut_max))
            _, st_r, rep_r = fast_simulate_schedule_ad(
                setup.state0, setup.model, sched_uni, adapter=adapter, control_logic=ctrl_react
            )
            eff_r = rep_r.get("EffectiveSchedule", sched_uni)
            s_r = _compute_field_series(
                st_r, eff_r,
                oil_price=oil_price, water_prod_cost=water_prod_cost,
                water_inj_cost=water_inj_cost, early_window_days=eff_early_days,
            )
            cases.append(("高含水反应关井", {
                "series": s_r, "u": u_uni, "feasible": s_r["max_fwct_early"] <= wcut_max + 1e-3,
                "history": [],
            }))

        if optimizer in ("unconstrained_bfgs", "compare_all"):
            def _unc_fg(u_v: np.ndarray) -> Tuple[float, np.ndarray]:
                ev = evals["eval_ks"](u_v)
                return float(ev["obj"]) / obj_scale, np.asarray(ev["grad_obj"], dtype=np.float64) / obj_scale

            _, u_bf, h_bf = unit_box_bfgs(
                u_uni, _unc_fg, maximize=True, lin_eq=lin_eq, lin_ineq=lin_ineq, max_it=int(max_it)
            )
            sc_bf = spec.schedule_from_u(u_bf)
            lg = logic_factory() if logic_factory is not None else None
            _, st_bf, rp_bf = fast_simulate_schedule_ad(setup.state0, setup.model, sc_bf, adapter=adapter, control_logic=lg)
            s_bf = _compute_field_series(
                st_bf, rp_bf.get("EffectiveSchedule", sc_bf),
                oil_price=oil_price, water_prod_cost=water_prod_cost,
                water_inj_cost=water_inj_cost, early_window_days=eff_early_days,
            )
            cases.append(("无含水约束 BFGS", {
                "series": s_bf, "u": u_bf, "feasible": s_bf["max_fwct_early"] <= wcut_max + 1e-3,
                "history": [float(v) * obj_scale / 1e6 for v in h_bf.get("val", [])],
            }))

        if optimizer in ("alm_bfgs", "compare_all"):
            res_alm = solve_alm_projected_lbfgs(
                u_uni, evals["eval_alm"], lin_eq=lin_eq, lin_ineq=lin_ineq,
                rho0=10.0, max_outer=3, inner_max_it=max(3, int(max_it)), viol_tol=5e-3,
            )
            u_alm = np.asarray(res_alm["u_opt"], dtype=np.float64)
            sc_alm = spec.schedule_from_u(u_alm)
            lg = logic_factory() if logic_factory is not None else None
            _, st_alm, rp_alm = fast_simulate_schedule_ad(setup.state0, setup.model, sc_alm, adapter=adapter, control_logic=lg)
            s_alm = _compute_field_series(
                st_alm, rp_alm.get("EffectiveSchedule", sc_alm),
                oil_price=oil_price, water_prod_cost=water_prod_cost,
                water_inj_cost=water_inj_cost, early_window_days=eff_early_days,
            )
            cases.append(("ALM+L-BFGS 双约束", {
                "series": s_alm, "u": u_alm, "feasible": bool(res_alm.get("feasible", False)),
                "history": [float(h.get("obj", 0.0)) / 1e6 for h in res_alm.get("history", [])],
            }))

        if optimizer in ("ks_slsqp", "compare_all"):
            res_ks = solve_ks_slsqp(
                u_uni, evals["eval_ks"], lin_eq=lin_eq, lin_ineq=lin_ineq,
                max_it=int(max_it), obj_scale=obj_scale, viol_tol=5e-3,
            )
            u_ks = np.asarray(res_ks["u_opt"], dtype=np.float64)
            sc_ks = spec.schedule_from_u(u_ks)
            lg = logic_factory() if logic_factory is not None else None
            _, st_ks, rp_ks = fast_simulate_schedule_ad(setup.state0, setup.model, sc_ks, adapter=adapter, control_logic=lg)
            s_ks = _compute_field_series(
                st_ks, rp_ks.get("EffectiveSchedule", sc_ks),
                oil_price=oil_price, water_prod_cost=water_prod_cost,
                water_inj_cost=water_inj_cost, early_window_days=eff_early_days,
            )
            cases.append(("KS+SLSQP 约束优化", {
                "series": s_ks, "u": u_ks, "feasible": bool(res_ks.get("feasible", False)),
                "history": [float(h.get("obj", 0.0)) / 1e6 for h in res_ks.get("history", [])],
            }))

    uni_npv = cases[0][1]["series"]["npv_musd"]
    best_name, best_case = max(
        cases[1:] if len(cases) > 1 else cases,
        key=lambda item: float(item[1]["series"]["npv_musd"]),
    )
    best_ser = best_case["series"]
    rel_gain = ((best_ser["npv_musd"] - uni_npv) / max(abs(uni_npv), 1e-9)) * 100.0

    # Optimal schedule matrix (n_ctrl x n_inj) -> transpose for heatmap
    rates_m3d = spec.rates_from_u(best_case["u"]) * DAY_S  # (n_ctrl, n_inj)
    inj_names = [str(sched.control[0].W[i].name) for i in inj_idx]
    period_labels = ["P{}".format(p + 1) for p in range(rates_m3d.shape[0])]

    policy_rows = []
    for cname, cinfo in cases:
        cs = cinfo["series"]
        policy_rows.append([
            cname,
            round(cs["npv_musd"], 3),
            round(cs["max_fwct_early"], 4),
            bool(cinfo["feasible"]),
            len(cs["shut_in_events"]),
        ])

    sched_rows = []
    for p_i, p_lbl in enumerate(period_labels):
        sched_rows.append([p_lbl] + [round(float(v), 1) for v in rates_m3d[p_i, :]])

    return {
        "summary_cards": [
            {"label": "均匀定注基准 NPV", "value": round(uni_npv, 3), "unit": "$M"},
            {"label": best_name + " NPV", "value": round(best_ser["npv_musd"], 3), "unit": "$M",
             "delta": "{:+.1f}% vs 基准".format(rel_gain)},
            {"label": "早期最大含水率", "value": round(best_ser["max_fwct_early"], 4),
             "delta": "红线 <= {:.2f}".format(wcut_max)},
            {"label": "约束可行性", "value": "可行" if best_case["feasible"] else "近似可行"},
            {"label": "关井事件数", "value": len(best_ser["shut_in_events"])},
        ],
        "charts": [
            {
                "id": "npv-fopr-lines",
                "type": "line",
                "title": "全区日产油 (FOPR) 策略对比",
                "x": s_uni["t_days"],
                "x_label": "开发时间 (天)",
                "y_label": "FOPR [m3/d]",
                "series": [
                    {"name": cname, "y": cinfo["series"]["fopr"], "dashed": idx == 0}
                    for idx, (cname, cinfo) in enumerate(cases)
                ],
            },
            {
                "id": "npv-fwct-lines",
                "type": "line",
                "title": "全区综合含水率 (FWCT) 与早期红线约束",
                "x": s_uni["t_days"],
                "x_label": "开发时间 (天)",
                "y_label": "含水率 FWCT",
                "threshold": {"value": float(wcut_max), "label": "WCT 红线 {:.2f}".format(wcut_max)},
                "series": [
                    {"name": cname, "y": cinfo["series"]["fwct"], "dashed": idx == 0}
                    for idx, (cname, cinfo) in enumerate(cases)
                ],
            },
            {
                "id": "npv-rate-heatmap",
                "type": "heatmap",
                "title": "最优方案各周期注水配注矩阵 [m3/d]",
                "x_labels": period_labels,
                "y_labels": inj_names,
                "values": np.round(rates_m3d.T, 1).tolist(),
            },
        ],
        "tables": [
            {
                "id": "npv-policy-table",
                "title": "策略经济与约束指标对比",
                "columns": ["策略", "折现 NPV ($M)", "早期最大 FWCT", "可行性", "关井事件数"],
                "rows": policy_rows,
            },
            {
                "id": "npv-schedule-table",
                "title": "最优注水配注表 [m3/d]",
                "columns": ["周期"] + inj_names,
                "rows": sched_rows,
            },
        ],
        "markdown_brief": (
            "### 第1期伴随 NPV 与含水约束优化简报\n\n"
            "- **优化设置**：`{preset}`，`optimizer={opt}`，有效早期窗口 `{ew:.0f}` 天，红线 `{wc:.2f}`。\n"
            "- **优化成效**：**{best}** 取得 **${npv:.3f}M**（相对均匀定注 `{gain:+.1f}%`），早期最大含水 `{fw:.4f}`。"
        ).format(
            preset=preset, opt=optimizer, ew=eff_early_days, wc=wcut_max,
            best=best_name, npv=best_ser["npv_musd"], gain=rel_gain, fw=best_ser["max_fwct_early"],
        ),
        "diagnostics": {
            "preset": preset,
            "egg_fallback": egg_fallback,
            "effective_early_days": float(eff_early_days),
            "n_ctrl_periods": int(n_ctrl_periods),
            "dim": int(spec.dim),
        },
    }


def _run_phase2_topology_split(params: Dict[str, Any]) -> Dict[str, Any]:
    preset = params["preset"]
    n_channels = params["n_channels"]
    include_aquifer = params["include_aquifer"]
    sparse_mode = params["sparse_mode"]
    sparse_weight_T = params["sparse_weight_T"]
    prune_rel_threshold = params["prune_rel_threshold"]
    n_stages = params["n_stages"]
    phase = params["phase"]
    maxiter = params["maxiter"]

    fluid = _make_egg_like_swof_fluid()
    G = compute_geometry(cart_grid([8, 8, 1], [120.0, 120.0, 10.0]))
    rock = make_rock(G, 100.0e-15, 0.20)
    model_true = TwoPhaseOilWaterModel(
        G, rock, fluid, grav_vec=np.zeros(3, dtype=np.float64), tol_cnv=1e-6
    )
    W = None
    W = vertical_well(W, G, rock, 0, 0, well_type="rate", val=90.0 / DAY_S, comp_i=[1.0, 0.0],
                      sign=1, name="INJ1", radius=0.1, lims={"bhp": 450.0 * barsa})
    W = vertical_well(W, G, rock, 0, 7, well_type="rate", val=90.0 / DAY_S, comp_i=[1.0, 0.0],
                      sign=1, name="INJ2", radius=0.1, lims={"bhp": 450.0 * barsa})
    W = vertical_well(W, G, rock, 7, 0, well_type="bhp", val=380.0 * barsa, comp_i=[0.0, 1.0],
                      sign=-1, name="PROD1", radius=0.1)
    W = vertical_well(W, G, rock, 7, 7, well_type="bhp", val=380.0 * barsa, comp_i=[0.0, 1.0],
                      sign=-1, name="PROD2", radius=0.1)

    edges = [(0, 2), (0, 3), (1, 2), (1, 3)]
    if preset == "all_to_all_pruning":
        edges = [(0, 2), (0, 3), (1, 2), (1, 3), (0, 1), (2, 3)]

    aq_spec = AquiferSpec(pv_aq=4.0e4, T_aq=6.0e-11, targets="producers", name="AQUIFER") if include_aquifer else None

    net_true = build_dead_end_free_gpsnet(
        model_true, W, edges=edges, n_interior=3, n_channels=int(n_channels),
        aquifer=aq_spec, p0=400.0 * barsa, s0=[0.12, 0.88], fluid=fluid,
        grav_vec=np.zeros(3, dtype=np.float64),
    )
    t_true = np.asarray(net_true.model.operators.T, dtype=np.float64).copy()
    pv_true = np.asarray(net_true.model.operators.pv, dtype=np.float64).copy()
    for ei, cix in enumerate(net_true.graph.cell_ix):
        pv_true[cix] = (3200.0 if ei % 2 == 0 else 6500.0) / float(cix.size)
    for ei, fix in enumerate(net_true.graph.face_ix):
        if ei == 1 or ei >= 4:
            t_true[fix] = 2.0e-13
        elif ei % 2 == 0:
            t_true[fix] = 2.4e-10
        else:
            t_true[fix] = 4.5e-11
    net_true.model.operators = setup_operators_tpfa(
        net_true.model.G, net_true.model.rock,
        neighbors=net_true.model.operators.N, trans=t_true, porv=pv_true,
    )
    for w in net_true.W:
        w.WI = np.full(w.cells.size, 1.5e-11, dtype=np.float64)

    dts = np.full(9, 30.0 * DAY_S, dtype=np.float64)
    sched = simple_schedule(dts, W=net_true.W)
    setup_true = dead_end_free_simulation_setup(net_true, sched)

    with gravity_context("reset", "on"):
        _, truth_states, _ = fast_simulate_schedule_ad(setup_true.state0, setup_true.model, sched)

    obs = ObservedWellData.from_states(truth_states)
    objective = RobustHistoryMatchObjective(obs, water_rate_weight=1.0, oil_rate_weight=1.0, bhp_weight=0.25)

    net_init = build_dead_end_free_gpsnet(
        model_true, W, edges=edges, n_interior=3, n_channels=int(n_channels),
        aquifer=aq_spec, p0=400.0 * barsa, s0=[0.12, 0.88], fluid=fluid,
        grav_vec=np.zeros(3, dtype=np.float64),
    )
    for w in net_init.W:
        w.WI = np.full(w.cells.size, 1.2e-11, dtype=np.float64)
    setup_init = dead_end_free_simulation_setup(net_init, sched)

    aq_cfg = AquiferCalibrationConfig(include_aquifer_pv=True, include_aquifer_trans=True) if include_aquifer else None
    prune_cfg = PruningConfig(
        sparse_weight_T=float(sparse_weight_T),
        sparse_mode=str(sparse_mode),
        n_prune_rounds=2,
        rel_T_thresh=float(prune_rel_threshold),
        sparse_maxiter=int(maxiter),
        sparse_maxfun=int(maxiter) * 3,
        refit_maxiter=int(maxiter),
        refit_maxfun=int(maxiter) * 3,
    )

    with gravity_context("reset", "on"):
        prune_res = prune_and_refit_network(
            net_init, setup_init, objective, config=prune_cfg, aquifer_config=aq_cfg
        )
        final_net = prune_res.final_network
        final_setup = prune_res.final_setup
        final_cal = prune_res.final_calibration_result
        split_res = compute_waterflood_split_factors(
            final_cal.opt_states,
            final_setup.model,
            final_net,
            final_setup.schedule,
            state0=final_setup.state0,
            n_stages=int(n_stages),
            phase=str(phase),
            include_aquifer=bool(include_aquifer),
        )

    reg_dict = split_res.regimes
    reg_key = "full_cycle" if "full_cycle" in reg_dict else sorted(reg_dict.keys())[-1]
    reg_data = reg_dict[reg_key]
    inj_to_prod = np.asarray(reg_data["inj_to_prod"], dtype=np.float64)
    prod_from_src = np.asarray(reg_data["prod_from_source"], dtype=np.float64)

    extra_nodes = []
    if include_aquifer:
        extra_nodes.append({"id": "AQUIFER", "label": "AQUIFER", "role": "AQUIFER", "x": 0.50, "y": 0.90})
    nodes = _node_positions(final_net.W, extra_nodes=extra_nodes)

    kept_set = set(int(x) for x in prune_res.kept_edge_indices_orig)
    net_edges = []
    well_names = [str(w.name) for w in net_init.W]
    en_orig = net_init.graph.end_nodes
    ch_ids = net_init.graph.channel_ids
    for ei in range(int(en_orig.shape[0])):
        u_idx, v_idx = int(en_orig[ei, 0]), int(en_orig[ei, 1])
        ch_id = int(ch_ids[ei]) if ei < len(ch_ids) else 0
        kept = ei in kept_set
        net_edges.append({
            "id": "e-{}".format(ei),
            "source": well_names[u_idx],
            "target": well_names[v_idx],
            "weight": 2.4 if kept else 0.5,
            "role": ("fast" if ch_id == 0 else "slow") if kept else "pruned",
            "channel": "ch{} ({})".format(ch_id, "保留" if kept else "已剪枝"),
        })
    if include_aquifer:
        for p_name in split_res.prod_names:
            net_edges.append({
                "id": "aq-{}".format(p_name),
                "source": "AQUIFER",
                "target": p_name,
                "weight": 1.6,
                "role": "aquifer",
                "channel": "水体补给",
            })

    aq_sum = split_res.aquifer_summary or {}
    if str(phase) == "water":
        aq_vol = float(aq_sum.get("total_aquifer_water_m3", aq_sum.get("total_influx_m3", 0.0)))
        aq_share = float(aq_sum.get("aquifer_share_of_total_prod_water", aq_sum.get("aquifer_prod_share", 0.0))) * 100.0
    else:
        aq_vol = float(aq_sum.get("total_aquifer_liquid_m3", aq_sum.get("total_aquifer_water_m3", aq_sum.get("total_influx_m3", 0.0))))
        aq_share = float(aq_sum.get("aquifer_share_of_total_prod_liquid", aq_sum.get("aquifer_share_of_total_prod_water", aq_sum.get("aquifer_prod_share", 0.0)))) * 100.0
    cons = split_res.conservation_checks or {}
    max_err = max(
        float(cons.get("max_inj_row_sum_err", 0.0)),
        float(cons.get("max_prod_row_sum_err", 0.0)),
    )

    round_rows = [
        [
            int(r.get("round", idx)),
            int(r.get("n_edges_after", r.get("n_kept", 0))),
            int(r.get("n_pruned_this_round", r.get("n_pruned", 0))),
            round(float(r.get("misfit_opt", 0.0)), 5),
        ]
        for idx, r in enumerate(prune_res.round_history)
    ]
    if not round_rows:
        round_rows.append([0, int(prune_res.final_n_edges), len(prune_res.pruned_edge_indices_orig), round(float(final_cal.misfit_opt), 5)])

    split_rows = []
    for i, iname in enumerate(split_res.inj_names):
        for j, pname in enumerate(split_res.prod_names):
            split_rows.append([reg_key, iname, pname, round(float(inj_to_prod[i, j]), 4)])

    return {
        "summary_cards": [
            {"label": "死端网格数", "value": 0},
            {"label": "保留 / 剪枝边数", "value": "{} / {}".format(int(prune_res.final_n_edges), len(prune_res.pruned_edge_indices_orig))},
            {"label": "拟合误差下降率", "value": round(float(final_cal.data_rel_drop_pct), 2), "unit": "%"},
            {"label": "反演水侵量 V_aq", "value": round(aq_vol, 1), "unit": "m³",
             "delta": "占比 {:.1f}%".format(aq_share)},
            {"label": "劈分守恒最大误差", "value": round(max_err, 6)},
        ],
        "charts": [
            {
                "id": "p2-network-svg",
                "type": "network",
                "title": "无死端多通道与稀疏剪枝拓扑图",
                "nodes": nodes,
                "edges": net_edges,
            },
            {
                "id": "p2-inj-prod-heatmap",
                "type": "heatmap",
                "title": "注水井 -> 采油井分配矩阵 alpha ({})".format(reg_key),
                "x_labels": list(split_res.prod_names),
                "y_labels": list(split_res.inj_names),
                "values": np.round(inj_to_prod, 4).tolist(),
            },
            {
                "id": "p2-prod-src-heatmap",
                "type": "heatmap",
                "title": "采油井 <- 水源来水占比矩阵 beta ({})".format(reg_key),
                "x_labels": list(split_res.source_names),
                "y_labels": list(split_res.prod_names),
                "values": np.round(prod_from_src, 4).tolist(),
            },
        ],
        "tables": [
            {
                "id": "p2-prune-rounds",
                "title": "稀疏剪枝轮次汇总表",
                "columns": ["轮次", "保留边数", "本轮剪枝边数", "重拟合总目标"],
                "rows": round_rows,
            },
            {
                "id": "p2-split-detail",
                "title": "注采劈分系数明细表 ({})".format(reg_key),
                "columns": ["阶段", "注水井", "采油井", "劈分系数 alpha"],
                "rows": split_rows,
            },
        ],
        "markdown_brief": (
            "### 第2期无死端拓扑剪枝与劈分诊断简报\n\n"
            "- **拓扑构图**：`{preset}`，死端网格数 `0`，`{nc}` 通道，`sparse_mode={sm}` (`w_T={wt}`)。\n"
            "- **剪枝与劈分**：保留 `{ke}` 条骨干流道，剔除 `{pe}` 条冗余边；`{ph}` 相 `{ns}` 阶段劈分守恒最大误差 `{err:.2e}`。"
        ).format(
            preset=preset, nc=n_channels, sm=sparse_mode, wt=sparse_weight_T,
            ke=prune_res.final_n_edges, pe=len(prune_res.pruned_edge_indices_orig),
            ph=phase, ns=n_stages, err=max_err,
        ),
        "diagnostics": {
            "preset": preset,
            "dead_end_cells": 0,
            "kept_edge_indices": [int(x) for x in prune_res.kept_edge_indices_orig],
            "pruned_edge_indices": [int(x) for x in prune_res.pruned_edge_indices_orig],
            "regimes": sorted(list(reg_dict.keys())),
            "conservation_checks": cons,
        },
    }


def _run_phase2_interventions(params: Dict[str, Any]) -> Dict[str, Any]:
    preset = params["preset"]
    optimize_rates = params["optimize_rates"]
    optimize_T = params["optimize_T"]
    optimize_WI = params["optimize_WI"]
    conversion_mode = params["conversion_mode"]
    convert_well_idx = params["convert_well_idx"]
    convert_step = params["convert_step"]
    gel_cost_per_edge = params["gel_cost_per_edge"]
    acid_cost_per_well = params["acid_cost_per_well"]
    conversion_cost_per_well = params["conversion_cost_per_well"]
    wcut_max = params["wcut_max"]
    max_iter = params["max_iter"]

    egg_fallback = False
    if preset == "egg_15edge_interventions":
        egg = _load_egg_15edge_quick(max_steps=60)
        gpsnet = egg["gpsnet"]
        setup = egg["setup"]
        sched = egg["schedule"]
        egg_fallback = bool(egg["egg_fallback"])
        early_days = 1800.0
        obj_scale = 1.0e7
        total_inj_max = 750.0 / DAY_S
        trans_edges = [0, 3, 5] if optimize_T else ()
        wi_wells = [8, 9, 10] if optimize_WI else ()
    else:
        built = _build_quick_synthetic_setup(
            n_steps=10, dt_days=30.0, perm_md=250.0, swof_fluid=True,
            total_inj_m3d=120.0, channel_ratio=4.5,
        )
        gpsnet = built["gpsnet"]
        setup = built["setup"]
        sched = built["schedule"]
        early_days = 240.0
        obj_scale = 1.0e6
        total_inj_max = 160.0 / DAY_S
        trans_edges = [0, 3] if optimize_T else ()
        wi_wells = [2, 3] if optimize_WI else ()

    n_steps = int(sched.step.val.size)
    first_W = sched.control[0].W or []
    nw = len(first_W)
    well_signs = [int(w.sign) for w in first_W]

    if convert_well_idx < 0 or convert_well_idx >= nw:
        raise InputValidationError(
            "convert_well_idx={} out of range [0, {}] for preset {}".format(convert_well_idx, nw - 1, preset)
        )
    if conversion_mode == "explicit":
        if well_signs[convert_well_idx] >= 0:
            raise InputValidationError(
                "convert_well_idx={} ({}) is not a producer well".format(convert_well_idx, first_W[convert_well_idx].name)
            )
        if convert_step < 1 or convert_step >= n_steps:
            raise InputValidationError(
                "convert_step={} out of range [1, {}] for preset {}".format(convert_step, n_steps - 1, preset)
            )

    econ = InterventionEconomics(
        gel_cost_per_edge=float(gel_cost_per_edge),
        acid_cost_per_well=float(acid_cost_per_well),
        conversion_cost_per_well=float(conversion_cost_per_well),
    )

    if optimize_WI and conversion_mode == "explicit":
        wi_wells = [w for w in wi_wells if w != int(convert_well_idx)]

    st1 = max(1, n_steps // 3)
    st2 = max(st1 + 1, (2 * n_steps) // 3)
    stage_ranges = (list(range(st1, st2)), list(range(st2, n_steps)))
    trans_stages = stage_ranges if optimize_T and trans_edges else ()
    wi_stages = stage_ranges if optimize_WI and wi_wells else ()

    spec_base = TimeVaryingInterventionSpec(
        sched, conversion_events=(), optimize_rates=True, n_rate_periods=4,
        total_inj_max=total_inj_max, trans_edge_indices=(), edge_face_ix=gpsnet.graph.face_ix,
        wi_well_indices=(), nf=setup.model.operators.nf,
    )

    conv_candidates_rows = []
    with gravity_context("reset", "on"):
        res_base = optimize_interventions_and_controls(
            setup.model, setup.state0, spec_base, economics=econ,
            wcut_max=float(wcut_max), early_window_days=early_days,
            max_iter=max(2, int(max_iter) // 2), obj_scale=obj_scale,
        )

        if conversion_mode == "screen":
            prod_idxs = [i for i, s in enumerate(well_signs) if s < 0]
            cands = [()] + [
                (WellConversionEvent(well_idx=pi, convert_step=max(1, min(convert_step, n_steps - 1)), rate_m3s=50.0 / DAY_S, bhp_limit=440.0 * barsa),)
                for pi in prod_idxs[:2]
            ]
            scr = screen_and_optimize_conversions(
                setup.model, setup.state0, sched, cands,
                spec_kwargs={
                    "optimize_rates": bool(optimize_rates),
                    "n_rate_periods": 4,
                    "total_inj_max": total_inj_max,
                    "trans_edge_indices": trans_edges,
                    "edge_face_ix": gpsnet.graph.face_ix,
                    "trans_stage_steps": trans_stages,
                    "wi_well_indices": (),
                    "nf": setup.model.operators.nf,
                },
                economics=econ, wcut_max=float(wcut_max), early_window_days=early_days,
                max_iter=int(max_iter), obj_scale=obj_scale,
            )
            res_full = scr["best"]["result"]
            for c_item in scr.get("candidates", []):
                evs = c_item.get("conversion_events", [])
                lbl = first_W[evs[0].well_idx].name if evs else "无转注"
                conv_candidates_rows.append([
                    int(c_item.get("candidate_id", 0)),
                    lbl,
                    round(float(c_item.get("net_npv_disc", 0.0)) / 1.0e6, 3),
                ])
        else:
            conv_events = ()
            logic_factory = None
            if conversion_mode == "explicit":
                conv_events = (
                    WellConversionEvent(
                        well_idx=int(convert_well_idx),
                        convert_step=int(convert_step),
                        rate_m3s=50.0 / DAY_S,
                        bhp_limit=440.0 * barsa,
                    ),
                )
            elif conversion_mode == "wct_reactive":
                logic_factory = lambda: make_wct_conversion_logic(
                    wct_threshold=float(wcut_max), convert_rate_m3s=50.0 / DAY_S,
                    min_conversion_day=30.0, max_conversions=1,
                )

            spec_full = TimeVaryingInterventionSpec(
                sched, conversion_events=conv_events,
                optimize_rates=bool(optimize_rates), n_rate_periods=4,
                total_inj_max=total_inj_max,
                trans_edge_indices=trans_edges, edge_face_ix=gpsnet.graph.face_ix,
                trans_stage_steps=trans_stages,
                wi_well_indices=wi_wells, wi_stage_steps=wi_stages,
                nf=setup.model.operators.nf,
            )
            res_full = optimize_interventions_and_controls(
                setup.model, setup.state0, spec_full, economics=econ,
                wcut_max=float(wcut_max), early_window_days=early_days,
                max_iter=int(max_iter), obj_scale=obj_scale,
                control_logic_factory=logic_factory,
            )

    m_base = res_base["metrics"]
    m_full = res_full["metrics"]
    base_series = {
        "t_days": np.asarray(m_base["t_days"], dtype=np.float64).tolist(),
        "fopr": np.asarray(m_base["FOPR"], dtype=np.float64).tolist(),
        "fwpr": np.asarray(m_base["FWPR"], dtype=np.float64).tolist(),
        "fwir": np.asarray(m_base["FWIR"], dtype=np.float64).tolist(),
        "fwct": np.asarray(m_base["FWCT"], dtype=np.float64).tolist(),
    }
    full_series = {
        "t_days": np.asarray(m_full["t_days"], dtype=np.float64).tolist(),
        "fopr": np.asarray(m_full["FOPR"], dtype=np.float64).tolist(),
        "fwpr": np.asarray(m_full["FWPR"], dtype=np.float64).tolist(),
        "fwir": np.asarray(m_full["FWIR"], dtype=np.float64).tolist(),
        "fwct": np.asarray(m_full["FWCT"], dtype=np.float64).tolist(),
    }

    net_base = float(res_base["net_npv_disc"]) / 1.0e6
    net_full = float(res_full["net_npv_disc"]) / 1.0e6
    gross_full = float(res_full["gross_npv_disc"]) / 1.0e6
    capex_full = float(res_full["total_capex"]) / 1.0e6
    gain_pct = ((net_full - net_base) / max(abs(net_base), 1e-9)) * 100.0

    t_mults = res_full["unpacked"].get("trans_mult_stages")
    wi_mults = res_full["unpacked"].get("wi_mult_stages")
    mult_labels = []
    mult_vals = []
    plan_rows = []
    if t_mults is not None and np.size(t_mults) > 0:
        arr_t = np.asarray(t_mults, dtype=np.float64)
        for ei in range(arr_t.shape[0]):
            for st in range(arr_t.shape[1]):
                val = round(float(arr_t[ei, st]), 3)
                mult_labels.append("mT_E{} S{}".format(trans_edges[ei], st + 1))
                mult_vals.append(val)
                plan_rows.append(["堵水调剖 T", "Edge_{}".format(trans_edges[ei]), "Stage {}".format(st + 1), val])
    if wi_mults is not None and np.size(wi_mults) > 0:
        arr_w = np.asarray(wi_mults, dtype=np.float64)
        for wi in range(arr_w.shape[0]):
            for st in range(arr_w.shape[1]):
                val = round(float(arr_w[wi, st]), 3)
                wname = str(first_W[wi_wells[wi]].name)
                mult_labels.append("mWI_{} S{}".format(wname, st + 1))
                mult_vals.append(val)
                plan_rows.append(["酸化增产 WI", wname, "Stage {}".format(st + 1), val])
    if not mult_labels:
        mult_labels = ["Rate Only"]
        mult_vals = [1.0]
        plan_rows.append(["仅注水调控", "All", "Full", 1.0])

    capex_bk = res_full.get("capex_breakdown", {})
    capex_rows = [
        [str(k), round(float(v) / 1.0e6, 4)]
        for k, v in capex_bk.items()
    ]
    if not capex_rows:
        capex_rows.append(["total_capex", round(capex_full, 4)])

    tables = [
        {"id": "intv-capex", "title": "措施 CAPEX 分项拆解 ($M)", "columns": ["成本项", "折现金额 ($M)"], "rows": capex_rows},
        {"id": "intv-plan", "title": "时变 T(t)/WI(t) 措施方案表", "columns": ["措施类型", "对象", "阶段", "最优乘数"], "rows": plan_rows},
    ]
    if conv_candidates_rows:
        tables.append({
            "id": "intv-screen",
            "title": "采转注候选井比选表",
            "columns": ["候选序号", "转注井", "净现值 Net NPV ($M)"],
            "rows": conv_candidates_rows,
        })

    return {
        "summary_cards": [
            {"label": "基准方案 Net NPV", "value": round(net_base, 3), "unit": "$M"},
            {"label": "措施毛收益 Gross NPV", "value": round(gross_full, 3), "unit": "$M"},
            {"label": "措施折现 CAPEX", "value": round(capex_full, 3), "unit": "$M"},
            {"label": "净收益 Net NPV", "value": round(net_full, 3), "unit": "$M",
             "delta": "{:+.1f}% vs 基准".format(gain_pct)},
            {"label": "早期最大 FWCT", "value": round(float(res_full["max_fwct_early"]), 4)},
        ],
        "charts": [
            {
                "id": "intv-fopr",
                "type": "line",
                "title": "措施协同前后全区 FOPR 对比",
                "x": base_series["t_days"],
                "x_label": "开发时间 (天)",
                "y_label": "FOPR [m3/d]",
                "series": [
                    {"name": "基准控制", "y": base_series["fopr"], "dashed": True},
                    {"name": "时变措施协同", "y": full_series["fopr"]},
                ],
            },
            {
                "id": "intv-fwct",
                "type": "line",
                "title": "措施协同前后全区含水率 (FWCT)",
                "x": base_series["t_days"],
                "x_label": "开发时间 (天)",
                "y_label": "FWCT",
                "threshold": {"value": float(wcut_max), "label": "红线 {:.2f}".format(wcut_max)},
                "series": [
                    {"name": "基准控制", "y": base_series["fwct"], "dashed": True},
                    {"name": "时变措施协同", "y": full_series["fwct"]},
                ],
            },
            {
                "id": "intv-mults",
                "type": "bar",
                "title": "分段调堵 m_T(t) 与酸化 m_WI(t) 倍率",
                "x": mult_labels,
                "labels": mult_labels,
                "x_label": "措施对象与阶段",
                "y_label": "乘数",
                "series": [{"name": "倍率", "y": mult_vals}],
            },
        ],
        "tables": tables,
        "markdown_brief": (
            "### 第2期时变措施与采转注协同优化简报\n\n"
            "- **措施配置**：`{preset}`，`conversion_mode={cm}`，调堵 `{ot}`，酸化 `{ow}`。\n"
            "- **经济评价**：毛现值 **${gross:.3f}M**，扣减 CAPEX **${cap:.3f}M** 后净现值 **${net:.3f}M**（增幅 `{gp:+.1f}%`）。"
        ).format(
            preset=preset, cm=conversion_mode, ot=optimize_T, ow=optimize_WI,
            gross=gross_full, cap=capex_full, net=net_full, gp=gain_pct,
        ),
        "diagnostics": {
            "preset": preset,
            "egg_fallback": egg_fallback,
            "conversion_mode": conversion_mode,
            "feasible_full": bool(res_full.get("feasible", False)),
            "capex_breakdown": capex_bk,
        },
    }


def _run_phase3_robust(params: Dict[str, Any]) -> Dict[str, Any]:
    preset = params["preset"]
    optimizer = params["optimizer"]
    n_members = params["n_members"]
    cv_perm = params["cv_perm"]
    alpha_cvar = params["alpha_cvar"]
    risk_aversion = params["risk_aversion"]
    wct_limit = params["wct_limit"]
    wct_risk_mode = params["wct_risk_mode"]
    max_it = params["max_it"]
    n_perturb = params["n_perturb"]
    seed = params["seed"]

    egg_fallback = False
    if preset == "egg_perturbed_ensemble":
        egg = _load_egg_15edge_quick(max_steps=24)
        gpsnet = egg["gpsnet"]
        base_setup = egg["setup"]
        sched = egg["schedule"]
        egg_fallback = bool(egg["egg_fallback"])
        n_ctrl = 4
        early_days = 720.0
        obj_scale = 1.0e7
    else:
        built = _build_quick_synthetic_setup(
            n_steps=10, dt_days=30.0, perm_md=250.0, swof_fluid=True,
            total_inj_m3d=120.0, channel_ratio=4.0,
        )
        gpsnet = built["gpsnet"]
        base_setup = built["setup"]
        sched = built["schedule"]
        n_ctrl = 4
        early_days = 240.0
        obj_scale = 1.0e6

    inj_idx = [i for i, w in enumerate(sched.control[0].W) if int(w.sign) > 0]
    total_inj_m3s = sum(float(sched.control[0].W[i].val) for i in inj_idx)
    rate_hi_each = max(float(sched.control[0].W[i].val) for i in inj_idx) * 2.0
    spec = InjectorRateControlSpec(
        sched, n_ctrl_periods=n_ctrl, injector_indices=inj_idx,
        rate_bounds=(0.0, rate_hi_each), total_inj_max=total_inj_m3s * 1.15,
    )
    lin_eq, lin_ineq = spec.linear_constraints()

    ensemble = build_perturbed_gpsnet_ensemble(
        base_setup, gpsnet,
        n_members=int(n_members), n_train=int(n_members), n_test=0,
        seed=int(seed), cv_pv=float(cv_perm), cv_wi=float(cv_perm), cv_t=float(cv_perm),
    )

    from pymrst.opt.risk import project_controls_feasible
    u0 = project_controls_feasible(np.full(spec.dim, 0.5, dtype=np.float64), spec)
    dts = np.asarray(sched.step.val, dtype=np.float64).ravel()
    t_days = np.cumsum(dts) / DAY_S
    early_steps = [int(i) for i in np.flatnonzero(t_days <= early_days + 1e-6)]

    policy_runs = []
    with gravity_context("reset", "on"):
        ev_nom = evaluate_ensemble(
            ensemble, spec, u0, wct_limit=float(wct_limit), early_steps=early_steps, early_days=early_days
        )
        policy_runs.append(("标称基准", ev_nom, []))

        if optimizer in ("robust_adjoint_cvar", "compare_both"):
            ks_eval = make_ensemble_adjoint_ks_eval(
                ensemble, spec,
                alpha=float(alpha_cvar),
                risk_aversion=float(risk_aversion),
                wct_limit=float(wct_limit),
                early_steps=early_steps,
                wct_risk_mode=str(wct_risk_mode),
                obj_scale=obj_scale,
            )
            res_adj = solve_ks_slsqp(
                u0, ks_eval, lin_eq=lin_eq, lin_ineq=lin_ineq,
                max_it=int(max_it), obj_scale=obj_scale, viol_tol=5e-3,
            )
            ev_adj = evaluate_ensemble(
                ensemble, spec, res_adj["u_opt"], wct_limit=float(wct_limit),
                early_steps=early_steps, early_days=early_days,
            )
            conv_hist = [float(h.get("obj", 0.0)) / 1e6 for h in res_adj.get("history", [])]
            policy_runs.append(("伴随 CVaR 鲁棒", ev_adj, conv_hist))

        if optimizer in ("enopt", "compare_both"):
            res_en = solve_enopt(
                u0, spec=spec, ensemble=ensemble,
                alpha=float(alpha_cvar), risk_aversion=float(risk_aversion),
                wct_limit=float(wct_limit), early_steps=early_steps,
                wct_risk_mode=str(wct_risk_mode), n_perturbations=int(n_perturb),
                max_it=int(max_it), obj_scale=obj_scale, seed=int(seed),
            )
            ev_en = evaluate_ensemble(
                ensemble, spec, res_en["u_opt"], wct_limit=float(wct_limit),
                early_steps=early_steps, early_days=early_days,
            )
            conv_hist = [float(h.get("obj", 0.0)) / 1e6 for h in res_en.get("history", [])]
            policy_runs.append(("EnOpt 集合鲁棒", ev_en, conv_hist))

    summary_rows = []
    cdf_series = []
    conv_series = []
    p10_vals = []
    cvar_vals = []
    mean_vals = []
    p_names = []

    for pname, ev, chist in policy_runs:
        npvs = np.asarray(ev["npv_disc"], dtype=np.float64) / 1.0e6
        wcts = np.asarray(ev["max_fwct_early"], dtype=np.float64)
        mean_v = float(np.mean(npvs))
        std_v = float(np.std(npvs))
        p10 = float(np.percentile(npvs, 10))
        p50 = float(np.percentile(npvs, 50))
        p90 = float(np.percentile(npvs, 90))
        cvar_v = float(cvar_lower(npvs, alpha=float(alpha_cvar))[0])
        viol_pct = float(np.mean(wcts > float(wct_limit))) * 100.0

        p_names.append(pname)
        mean_vals.append(round(mean_v, 3))
        cvar_vals.append(round(cvar_v, 3))
        p10_vals.append(round(p10, 3))
        summary_rows.append([pname, round(mean_v, 3), round(std_v, 3), round(p10, 3), round(p50, 3), round(p90, 3), round(cvar_v, 3), round(viol_pct, 1)])
        cdf_series.append({"name": pname, "y": np.round(np.sort(npvs), 3).tolist()})
        if chist:
            conv_series.append({"name": pname, "y": chist})

    best_pname, best_ev, _ = max(
        policy_runs,
        key=lambda item: float(cvar_lower(np.asarray(item[1]["npv_disc"], dtype=np.float64), alpha=float(alpha_cvar))[0]),
    )
    best_npvs = np.asarray(best_ev["npv_disc"], dtype=np.float64) / 1.0e6
    best_wcts = np.asarray(best_ev["max_fwct_early"], dtype=np.float64)
    r_ids = ["R{:02d}".format(i) for i in range(len(best_npvs))]
    reps = select_representative_realizations(best_npvs.tolist(), r_ids)

    member_rows = [
        [r_ids[i], round(float(best_npvs[i]), 3), round(float(best_wcts[i]), 4), bool(best_wcts[i] <= float(wct_limit) + 1e-3)]
        for i in range(len(best_npvs))
    ]

    nom_cvar = cvar_vals[0]
    best_cvar = float(cvar_lower(best_npvs, alpha=float(alpha_cvar))[0])

    charts = [
        {
            "id": "rob-bar",
            "type": "bar",
            "title": "各策略 Mean / CVaR / P10 风险收益对比 ($M)",
            "x": p_names,
            "labels": p_names,
            "x_label": "策略",
            "y_label": "折现 NPV ($M)",
            "series": [
                {"name": "Mean NPV", "y": mean_vals},
                {"name": "CVaR NPV", "y": cvar_vals},
                {"name": "P10 NPV", "y": p10_vals},
            ],
        },
        {
            "id": "rob-sorted",
            "type": "line",
            "title": "多实现 NPV 排序分布 (尾部保护对比)",
            "x": list(range(1, len(best_npvs) + 1)),
            "x_label": "排序实现序号",
            "y_label": "NPV ($M)",
            "series": cdf_series,
        },
    ]
    if conv_series:
        max_len = max(len(s["y"]) for s in conv_series)
        charts.append({
            "id": "rob-conv",
            "type": "line",
            "title": "鲁棒优化收敛历史",
            "x": list(range(1, max_len + 1)),
            "x_label": "评估步",
            "y_label": "目标 ($M)",
            "series": conv_series,
        })

    return {
        "summary_cards": [
            {"label": "最佳鲁棒策略", "value": best_pname},
            {"label": "CVaR_α 尾部期望收益", "value": round(best_cvar, 3), "unit": "$M",
             "delta": "{:+.3f}M vs 标称".format(best_cvar - nom_cvar)},
            {"label": "均值 NPV", "value": round(float(np.mean(best_npvs)), 3), "unit": "$M"},
            {"label": "标准差 Std", "value": round(float(np.std(best_npvs)), 3), "unit": "$M"},
            {"label": "含水红线违约率", "value": round(float(np.mean(best_wcts > float(wct_limit))) * 100.0, 1), "unit": "%"},
        ],
        "charts": charts,
        "tables": [
            {
                "id": "rob-stats",
                "title": "策略风险统计汇总表",
                "columns": ["策略", "Mean($M)", "Std($M)", "P10($M)", "P50($M)", "P90($M)", "CVaR($M)", "违约率(%)"],
                "rows": summary_rows,
            },
            {
                "id": "rob-members",
                "title": "最佳策略逐实现 NPV 与早期含水明细",
                "columns": ["实现ID", "NPV ($M)", "早期最大 FWCT", "满足红线"],
                "rows": member_rows,
            },
        ],
        "markdown_brief": (
            "### 第3期多实现 CVaR / EnOpt 鲁棒风险控制简报\n\n"
            "- **集合配置**：`{preset}`，`{nm}` 实现，`cv_perm={cv:.2f}`，`α={a:.2f}`，`λ={ra:.2f}`。\n"
            "- **风险收益**：**{best}** 将 CVaR 尾部收益提升至 **${cv_v:.3f}M**（对比标称 `{diff:+.3f}M`）。"
        ).format(
            preset=preset, nm=n_members, cv=cv_perm, a=alpha_cvar, ra=risk_aversion,
            best=best_pname, cv_v=best_cvar, diff=best_cvar - nom_cvar,
        ),
        "diagnostics": {
            "preset": preset,
            "egg_fallback": egg_fallback,
            "representatives": reps,
        },
    }


def _run_phase3_clrm(params: Dict[str, Any]) -> Dict[str, Any]:
    preset = params["preset"]
    n_members = params["n_members"]
    n_mda = params["n_mda"]
    rtps_alpha = params["rtps_alpha"]
    use_localization = params["use_localization"]
    alpha_cvar = params["alpha_cvar"]
    risk_aversion = params["risk_aversion"]
    wct_limit = params["wct_limit"]
    mpc_max_it = params["mpc_max_it"]
    seed = params["seed"]

    egg_fallback = False
    if preset == "egg_surrogate_clrm_twin":
        egg = _load_egg_15edge_quick(max_steps=20)
        egg_truth = _load_egg_15edge_quick(max_steps=20)
        gpsnet = egg["gpsnet"]
        prior_base = egg["setup"]
        truth_setup = egg_truth["setup"]
        sched = egg["schedule"]
        egg_fallback = bool(egg["egg_fallback"])
        # Perturb truth T to create prior-truth discrepancy
        t_tr = np.asarray(truth_setup.model.operators.T, dtype=np.float64).copy()
        t_tr[::2] *= 2.0
        truth_setup.model.operators = setup_operators_tpfa(
            truth_setup.model.G, truth_setup.model.rock,
            neighbors=truth_setup.model.operators.N,
            trans=t_tr, porv=np.asarray(truth_setup.model.operators.pv, dtype=np.float64),
        )
        n_ctrl = 4
        early_days = 600.0
        npv_scale = 1.0e7
    else:
        built_prior = _build_quick_synthetic_setup(
            n_steps=8, dt_days=30.0, perm_md=250.0, swof_fluid=True,
            total_inj_m3d=115.0, channel_ratio=2.0,
        )
        built_truth = _build_quick_synthetic_setup(
            n_steps=8, dt_days=30.0, perm_md=250.0, swof_fluid=True,
            total_inj_m3d=115.0, channel_ratio=5.0,
        )
        gpsnet = built_prior["gpsnet"]
        prior_base = built_prior["setup"]
        truth_setup = built_truth["setup"]
        sched = built_prior["schedule"]
        n_ctrl = 4
        early_days = 240.0
        npv_scale = 1.0e6

    prior_ens = build_perturbed_gpsnet_ensemble(
        prior_base, gpsnet,
        n_members=int(n_members), n_train=int(n_members), n_test=0, seed=int(seed),
    )
    inj_idx = [i for i, w in enumerate(sched.control[0].W) if int(w.sign) > 0]
    total_inj_m3s = sum(float(sched.control[0].W[i].val) for i in inj_idx)
    rate_hi_each = max(float(sched.control[0].W[i].val) for i in inj_idx) * 2.0
    spec = InjectorRateControlSpec(
        sched, n_ctrl_periods=n_ctrl, injector_indices=inj_idx,
        rate_bounds=(0.0, rate_hi_each), total_inj_max=total_inj_m3s * 1.15,
    )
    cycle_periods = tuple([0] + [p for p in (1, 2, 3) if p < spec.n_ctrl])[:3]

    transform = MemberParameterTransform(prior_base, gpsnet=gpsnet)
    obs_spec = WellObservationSpec()
    cfg = ClosedLoopConfig(
        cycle_periods=cycle_periods,
        n_mda=int(n_mda),
        rtps_alpha=float(rtps_alpha),
        use_localization=bool(use_localization),
        alpha_cvar=float(alpha_cvar),
        risk_aversion=float(risk_aversion),
        wct_limit=float(wct_limit),
        early_days=early_days,
        mpc_optimizer="adjoint_ks",
        mpc_max_it=int(mpc_max_it),
        obs_seed=int(seed),
        assim_seed=int(seed) + 7,
    )

    from pymrst.opt.risk import project_controls_feasible
    u_open = project_controls_feasible(np.full(spec.dim, 0.5, dtype=np.float64), spec)
    with gravity_context("reset", "on"):
        sched_open = spec.schedule_from_u(u_open, template_schedule=truth_setup.schedule)
        _, open_states, _ = fast_simulate_schedule_ad(
            truth_setup.state0, truth_setup.model, sched_open
        )
        open_series = _compute_field_series(open_states, sched_open, early_window_days=early_days)

        clrm_res = run_closed_loop_mpc(
            truth_setup, prior_ens, spec, transform, obs_spec, cfg, gpsnet_for_loc=gpsnet
        )

    mpc_states = clrm_res["states_true"]
    mpc_sched = spec.schedule_from_u(clrm_res["u_clrm"], template_schedule=truth_setup.schedule)
    mpc_series = _compute_field_series(mpc_states, mpc_sched, early_window_days=early_days)

    cycles = clrm_res.get("cycles", [])
    cyc_labels = []
    misfit_pre = []
    misfit_post = []
    spread_post = []
    cycle_rows = []
    for i, c in enumerate(cycles):
        lbl = "C{}".format(i)
        cyc_labels.append(lbl)
        mp = float(c.get("misfit_prior_mean") if c.get("misfit_prior_mean") is not None else 0.0)
        mq = float(c.get("misfit_post_mean") if c.get("misfit_post_mean") is not None else mp)
        sp_raw = c.get("param_spread_post")
        if sp_raw is None:
            sp_raw = c.get("param_spread_prior")
        sp = float(sp_raw if sp_raw is not None else 0.0)
        pe_raw = c.get("pred_err_prior_cycle", c.get("pred_err_prior"))
        pe = float(pe_raw if pe_raw is not None else 0.0)
        misfit_pre.append(round(mp, 4))
        misfit_post.append(round(mq, 4))
        spread_post.append(round(sp, 4))
        cycle_rows.append([
            lbl,
            bool(c.get("assimilated", False)),
            round(mp, 4),
            round(mq, 4),
            round(sp, 4),
            round(pe, 4),
        ])

    npv_open = open_series["npv_musd"]
    npv_mpc = mpc_series["npv_musd"]
    rel_gain = ((npv_mpc - npv_open) / max(abs(npv_open), 1e-9)) * 100.0

    last_assim = [r for r in cycle_rows if r[1]]
    misfit_drop = 0.0
    if last_assim and last_assim[0][2] > 1e-12:
        misfit_drop = ((last_assim[-1][2] - last_assim[-1][3]) / last_assim[-1][2]) * 100.0

    return {
        "summary_cards": [
            {"label": "开环标称 NPV", "value": round(npv_open, 3), "unit": "$M"},
            {"label": "CLRM MPC 闭环 NPV", "value": round(npv_mpc, 3), "unit": "$M",
             "delta": "{:+.1f}% vs 开环".format(rel_gain)},
            {"label": "同化观测失配降幅", "value": round(misfit_drop, 1), "unit": "%"},
            {"label": "闭环最大含水率", "value": round(mpc_series["max_fwct_early"], 4)},
            {"label": "集合规模 / 周期数", "value": "{} / {}".format(int(n_members), len(cycle_periods))},
        ],
        "charts": [
            {
                "id": "clrm-assim",
                "type": "line",
                "title": "ES-MDA 同化周期拟合误差与参数离散度",
                "x": cyc_labels,
                "x_label": "同化周期",
                "y_label": "误差 / 离散度",
                "series": [
                    {"name": "同化前 Misfit", "y": misfit_pre, "dashed": True},
                    {"name": "同化后 Misfit", "y": misfit_post},
                    {"name": "同化后参数离散度", "y": spread_post},
                ],
            },
            {
                "id": "clrm-fopr",
                "type": "line",
                "title": "真值油藏 FOPR：开环标称 vs CLRM MPC",
                "x": mpc_series["t_days"],
                "x_label": "开发时间 (天)",
                "y_label": "FOPR [m3/d]",
                "series": [
                    {"name": "Open-Loop", "y": open_series["fopr"], "dashed": True},
                    {"name": "CLRM MPC", "y": mpc_series["fopr"]},
                ],
            },
            {
                "id": "clrm-fwct",
                "type": "line",
                "title": "真值油藏含水率 FWCT：开环 vs CLRM MPC",
                "x": mpc_series["t_days"],
                "x_label": "开发时间 (天)",
                "y_label": "FWCT",
                "threshold": {"value": float(wct_limit), "label": "红线 {:.2f}".format(wct_limit)},
                "series": [
                    {"name": "Open-Loop", "y": open_series["fwct"], "dashed": True},
                    {"name": "CLRM MPC", "y": mpc_series["fwct"]},
                ],
            },
        ],
        "tables": [
            {
                "id": "clrm-cycles",
                "title": "同化周期汇总表 (cycle_summary)",
                "columns": ["周期", "执行同化", "同化前Misfit", "同化后Misfit", "参数离散度", "前向预测误差"],
                "rows": cycle_rows,
            },
            {
                "id": "clrm-policies",
                "title": "策略对比表 (open_loop_nominal vs clrm_mpc)",
                "columns": ["策略", "折现 NPV ($M)", "早期最大 FWCT", "累计产油 (m³)"],
                "rows": [
                    ["open_loop_nominal", round(npv_open, 3), round(open_series["max_fwct_early"], 4), round(open_series["cum_oil_m3"], 1)],
                    ["clrm_mpc", round(npv_mpc, 3), round(mpc_series["max_fwct_early"], 4), round(mpc_series["cum_oil_m3"], 1)],
                ],
            },
        ],
        "markdown_brief": (
            "### 第3期闭环 ES-MDA 同化与 MPC 滚动优化简报\n\n"
            "- **闭环配置**：`{preset}`，`{nm}` 实现，`n_mda={mda}`，RTPS `α={rtps}`，局部化 `{loc}`。\n"
            "- **纠偏收益**：CLRM MPC 实现净现值 **${mpc:.3f}M**（相对开环 `{gain:+.1f}%`）。"
        ).format(
            preset=preset, nm=n_members, mda=n_mda, rtps=rtps_alpha, loc=use_localization,
            mpc=npv_mpc, gain=rel_gain,
        ),
        "diagnostics": {
            "preset": preset,
            "egg_fallback": egg_fallback,
            "cycle_periods": list(cycle_periods),
        },
    }


def _traj_to_field_metrics(traj: WellTrajectoryData) -> Dict[str, Any]:
    dt_days = np.asarray(traj.dts, dtype=np.float64) / DAY_S
    t_days = np.cumsum(dt_days)
    prod = np.asarray(traj.prod_indices, dtype=np.intp)
    fopr = np.sum(np.maximum(-np.asarray(traj.qOs[:, prod], dtype=np.float64), 0.0), axis=1) * DAY_S
    fwpr = np.sum(np.maximum(-np.asarray(traj.qWs[:, prod], dtype=np.float64), 0.0), axis=1) * DAY_S
    fliq = fopr + fwpr
    fwct = np.where(fliq > 1e-12, fwpr / fliq, 0.0)
    return {
        "t_days": t_days.tolist(),
        "fopr": fopr.tolist(),
        "fwpr": fwpr.tolist(),
        "fwct": fwct.tolist(),
    }


def _reconstruct_hybrid_from_npz(npz_path: Path) -> HybridResidualEnsemble:
    loaded = load_hybrid_weights_npz(npz_path)
    ens = HybridResidualEnsemble(n_members=len(loaded["members"]))
    ens.members = [reconstruct_smooth_mlp(m) for m in loaded["members"]]
    ens.well_names = list(loaded["well_names"])
    ens.inj_indices = np.asarray(loaded["inj_indices"], dtype=np.intp)
    ens.prod_indices = np.asarray(loaded["prod_indices"], dtype=np.intp)
    return ens


def _run_phase3_hybrid_llm(params: Dict[str, Any]) -> Dict[str, Any]:
    preset = params["preset"]
    n_members = params["n_members"]
    mlp_max_iter = params["mlp_max_iter"]
    opt_max_iter = params["opt_max_iter"]
    wcut_max = params["wcut_max"]
    z_threshold = params["z_threshold"]
    min_consecutive = params["min_consecutive"]
    rolling_window = params["rolling_window"]
    focus = params["focus"]
    offline_only = params["offline_only"]
    api_url = params["api_url"]
    api_key = params["api_key"]  # NEVER log, store, or return api_key!
    model_name = params["model"]

    parity_max_diff = 0.0
    hyb_opt_npv_musd = None
    phys_fopr_rmse = 0.0
    hyb_fopr_rmse = 0.0
    bb_fopr_rmse = None
    bb_fopr = None
    egg_fallback = False

    if preset == "egg_cached_anomaly_advisor":
        if not EGG_HYBRID_WEIGHTS_NPZ.is_file() or not EGG_TRAJ_NPZ.is_file():
            raise InputValidationError(
                "Cached Egg hybrid artifacts not found; switch to mini_2d_hybrid_opt preset"
            )
        phys_traj = WellTrajectoryData.from_npz(EGG_TRAJ_NPZ, suffix="_cal")
        obs_base = WellTrajectoryData.from_npz(EGG_TRAJ_NPZ, suffix="")
        hybrid_ens = _reconstruct_hybrid_from_npz(EGG_HYBRID_WEIGHTS_NPZ)

        pred = hybrid_ens.predict_trajectory(phys_traj)

        with tempfile.TemporaryDirectory() as tmpd:
            tmp_npz = Path(tmpd) / "roundtrip_hybrid.npz"
            save_hybrid_weights_npz(tmp_npz, export_hybrid_mlp_weights(hybrid_ens))
            ens_rt = _reconstruct_hybrid_from_npz(tmp_npz)
            pred_rt = ens_rt.predict_trajectory(phys_traj)
            parity_max_diff = float(np.max(np.abs(pred["FOPR"] - pred_rt["FOPR"])))

        # Inject controlled water-channeling & plugging anomaly perturbation into late steps for radar sensitivity
        qWs_pert = obs_base.qWs.copy()
        qOs_pert = obs_base.qOs.copy()
        if qWs_pert.shape[0] > 40 and len(obs_base.prod_indices) > 0:
            p0 = int(obs_base.prod_indices[0])
            qWs_pert[35:65, p0] *= 1.55
            qOs_pert[35:65, p0] *= 0.72
        obs_traj = WellTrajectoryData(
            dts=obs_base.dts, qWs=qWs_pert, qOs=qOs_pert, bhp=obs_base.bhp,
            status=obs_base.status, well_names=obs_base.well_names,
            well_signs=obs_base.well_signs, inj_indices=obs_base.inj_indices,
            prod_indices=obs_base.prod_indices,
        )

        obs_m = _traj_to_field_metrics(obs_traj)
        phys_m = _traj_to_field_metrics(phys_traj)
        obs_fopr = np.asarray(obs_m["fopr"], dtype=np.float64)
        phys_fopr = np.asarray(phys_m["fopr"], dtype=np.float64)
        hyb_fopr = np.asarray(pred["FOPR"], dtype=np.float64)
        phys_fopr_rmse = float(np.sqrt(np.mean((phys_fopr - obs_fopr) ** 2)))
        hyb_fopr_rmse = float(np.sqrt(np.mean((hyb_fopr - obs_fopr) ** 2)))
        hyb_opt_npv_musd = float(pred.get("npv_disc", 0.0)) / 1.0e6
        t_days = obs_m["t_days"]
    else:
        # Both mini_2d_hybrid_opt and synthetic_anomaly_radar build and train live HybridResidualEnsemble
        built_phys = _build_quick_synthetic_setup(
            n_steps=10, dt_days=30.0, perm_md=250.0, swof_fluid=True,
            total_inj_m3d=110.0, channel_ratio=2.2,
        )
        built_true = _build_quick_synthetic_setup(
            n_steps=10, dt_days=30.0, perm_md=250.0, swof_fluid=True,
            total_inj_m3d=110.0, channel_ratio=4.6,
        )
        setup_phys = built_phys["setup"]
        setup_true = built_true["setup"]
        sched_base = built_phys["schedule"]
        inj_idx = [i for i, w in enumerate(sched_base.control[0].W) if int(w.sign) > 0]

        phys_trajs = []
        true_trajs = []
        with gravity_context("reset", "on"):
            for mult in (0.75, 1.0, 1.25):
                s_i = _scale_schedule_injectors(sched_base, mult)
                _, st_p, _ = fast_simulate_schedule_ad(setup_phys.state0, setup_phys.model, s_i)
                _, st_t, _ = fast_simulate_schedule_ad(setup_true.state0, setup_true.model, s_i)
                phys_trajs.append(WellTrajectoryData.from_states(st_p, s_i))
                true_trajs.append(WellTrajectoryData.from_states(st_t, s_i))

        hybrid_ens = HybridResidualEnsemble(
            n_members=int(n_members), max_iter=int(mlp_max_iter), seed=101
        )
        bb_ens = BlackBoxWellEnsemble(
            n_members=int(n_members), max_iter=int(mlp_max_iter), seed=202
        )
        hybrid_ens.fit(phys_trajs, true_trajs)
        bb_ens.fit(phys_trajs, true_trajs)

        phys_traj = phys_trajs[1]
        obs_base = true_trajs[1]
        pred = hybrid_ens.predict_trajectory(phys_traj)
        bb_pred = bb_ens.predict_trajectory(phys_traj)

        with tempfile.TemporaryDirectory() as tmpd:
            tmp_npz = Path(tmpd) / "synth_hybrid.npz"
            save_hybrid_weights_npz(tmp_npz, export_hybrid_mlp_weights(hybrid_ens))
            ens_rt = _reconstruct_hybrid_from_npz(tmp_npz)
            pred_rt = ens_rt.predict_trajectory(phys_traj)
            parity_max_diff = float(np.max(np.abs(pred["FOPR"] - pred_rt["FOPR"])))

        # For synthetic_anomaly_radar inject strong channeling/plugging residual drift on test trajectory
        if preset == "synthetic_anomaly_radar":
            qWs_p = obs_base.qWs.copy()
            qOs_p = obs_base.qOs.copy()
            p0 = int(obs_base.prod_indices[0])
            qWs_p[4:9, p0] *= 2.0
            qOs_p[4:9, p0] *= 0.55
            obs_traj = WellTrajectoryData(
                dts=obs_base.dts, qWs=qWs_p, qOs=qOs_p, bhp=obs_base.bhp,
                status=obs_base.status, well_names=obs_base.well_names,
                well_signs=obs_base.well_signs, inj_indices=obs_base.inj_indices,
                prod_indices=obs_base.prod_indices,
            )
            hyb_opt_npv_musd = float(pred.get("npv_disc", 0.0)) / 1.0e6
        else:
            obs_traj = obs_base
            spec = InjectorRateControlSpec(
                sched_base, n_ctrl_periods=4, injector_indices=inj_idx,
                rate_bounds=(0.0, 120.0 / DAY_S), total_inj_max=140.0 / DAY_S,
            )
            with gravity_context("reset", "on"):
                opt_out = optimize_hybrid_controls(
                    setup_phys.model, setup_phys.state0, spec, hybrid_ens,
                    wcut_max=float(wcut_max), early_window_days=240.0,
                    max_iter=int(opt_max_iter), obj_scale=1.0e6,
                )
            hyb_opt_npv_musd = float(opt_out.get("hybrid_npv_disc", 0.0)) / 1.0e6

        obs_m = _traj_to_field_metrics(obs_traj)
        phys_m = _traj_to_field_metrics(phys_traj)
        obs_fopr = np.asarray(obs_m["fopr"], dtype=np.float64)
        phys_fopr = np.asarray(phys_m["fopr"], dtype=np.float64)
        hyb_fopr = np.asarray(pred["FOPR"], dtype=np.float64)
        bb_fopr = np.asarray(bb_pred["FOPR"], dtype=np.float64)
        phys_fopr_rmse = float(np.sqrt(np.mean((phys_fopr - obs_fopr) ** 2)))
        hyb_fopr_rmse = float(np.sqrt(np.mean((hyb_fopr - obs_fopr) ** 2)))
        bb_fopr_rmse = float(np.sqrt(np.mean((bb_fopr - obs_fopr) ** 2)))
        t_days = obs_m["t_days"]

    anomaly_report = detect_residual_anomalies(
        obs_traj,
        pred,
        z_threshold=float(z_threshold),
        min_consecutive=int(min_consecutive),
        rolling_window=int(rolling_window),
    )

    packet = build_diagnosis_packet(
        field_name=str(preset),
        horizon_days=float(t_days[-1]) if t_days else 3600.0,
        field_metrics={
            "hybrid_opt_npv_musd": hyb_opt_npv_musd,
            "hybrid_pred_npv_musd": float(pred.get("npv_disc", 0.0)) / 1.0e6,
            "cum_oil_m3": float(pred.get("cum_oil_m3", 0.0)),
            "cum_water_prod_m3": float(pred.get("cum_water_prod_m3", 0.0)),
        },
        hybrid_accuracy={
            "phys_fopr_rmse_m3d": phys_fopr_rmse,
            "hybrid_fopr_rmse_m3d": hyb_fopr_rmse,
            "blackbox_fopr_rmse_m3d": bb_fopr_rmse,
            "npz_parity_max_diff": parity_max_diff,
        },
        anomaly_report=anomaly_report,
    )

    use_offline = bool(offline_only) or not str(api_url).strip() or not str(api_key).strip()
    advisor_fallback_reason = None
    try:
        advisor_out = query_llm_advisor(
            packet,
            api_url=None if use_offline else str(api_url).strip(),
            api_key=None if use_offline else str(api_key).strip(),
            model=str(model_name).strip() or None,
            focus=str(focus or "综合注水诊断、水窜风险评估与配注/措施建议"),
            offline_only=use_offline,
        )
    except Exception as exc:
        advisor_fallback_reason = type(exc).__name__
        advisor_out = {
            "mode": "offline_fallback",
            "report_md": generate_offline_chinese_brief(packet),
            "error": advisor_fallback_reason,
        }

    bridge_parity_ok = bool(parity_max_diff < 1.0e-12)

    alerts = list(anomaly_report.get("alerts", []))
    anom_summary = (
        anomaly_report.get("summary")
        if isinstance(anomaly_report.get("summary"), dict)
        else anomaly_report
    )
    n_alerts = int(anom_summary.get("n_alerts", len(alerts)))
    high_severity_count = int(anom_summary.get("high_severity_count", 0))
    flagged_wells = list(anom_summary.get("flagged_wells", []))
    alert_rows = [
        [
            str(a.get("well", "")),
            str(a.get("channel", "")),
            round(float(a.get("start_day", 0.0)), 1),
            round(float(a.get("end_day", 0.0)), 1),
            round(float(a.get("peak_abs_z", a.get("max_abs_z", 0.0))), 2),
            str(a.get("root_cause", "")),
            str(a.get("severity", "")),
        ]
        for a in alerts[:20]
    ]

    acc_rows = [
        ["Pure GPSNet", round(phys_fopr_rmse, 3)],
        ["Hybrid GPSNet", round(hyb_fopr_rmse, 3)],
    ]
    if bb_fopr_rmse is not None:
        acc_rows.append(["BlackBox NN", round(bb_fopr_rmse, 3)])

    m0 = hybrid_ens.members[0]
    bridge_rows = [
        ["members", len(hybrid_ens.members)],
        ["hidden_dims", str(getattr(m0, "hidden_dims", (32, 16)))],
        ["torch_available", bool(TORCH_AVAILABLE)],
        ["npz_max_diff", float(parity_max_diff)],
        ["bridge_parity_ok", bridge_parity_ok],
    ]

    traj_series = [
        {"name": "Truth", "y": obs_m["fopr"]},
        {"name": "Pure GPSNet", "y": phys_m["fopr"], "dashed": True},
        {"name": "Hybrid GPSNet", "y": hyb_fopr.tolist()},
    ]
    if bb_fopr is not None:
        traj_series.append({"name": "BlackBox NN", "y": bb_fopr.tolist(), "dashed": True})

    # Compute standardized FOPR residual |z| across time for anomaly radar chart
    res_fopr = np.abs(np.asarray(obs_m["fopr"]) - hyb_fopr)
    std_fopr = np.maximum(np.asarray(pred.get("FOPR_std", np.ones_like(hyb_fopr))), 1.0)
    z_curve = np.round(res_fopr / std_fopr, 3).tolist()

    brief_text = str(
        advisor_out.get("report_md")
        or advisor_out.get("brief_md")
        or advisor_out.get("markdown")
        or ""
    )
    if not brief_text:
        brief_text = generate_offline_chinese_brief(packet)

    return {
        "summary_cards": [
            {"label": "Pure GPSNet FOPR RMSE", "value": round(phys_fopr_rmse, 3), "unit": "m³/d"},
            {"label": "Hybrid GPSNet FOPR RMSE", "value": round(hyb_fopr_rmse, 3), "unit": "m³/d",
             "delta": "{:+.3f} vs Pure".format(hyb_fopr_rmse - phys_fopr_rmse)},
            {"label": "Hybrid 优化/预测 NPV", "value": round(float(hyb_opt_npv_musd), 3), "unit": "$M"},
            {"label": "异常告警 / 高危数", "value": "{} / {}".format(
                n_alerts,
                high_severity_count,
            )},
            {"label": ".npz 桥接 / PyTorch", "value": "一致" if bridge_parity_ok else "偏差",
             "delta": "TORCH={}".format(bool(TORCH_AVAILABLE))},
        ],
        "charts": [
            {
                "id": "hyb-traj",
                "type": "line",
                "title": "全区 FOPR 盲测对比 (Truth vs Pure vs Hybrid)",
                "x": t_days,
                "x_label": "开发时间 (天)",
                "y_label": "FOPR [m3/d]",
                "series": traj_series,
            },
            {
                "id": "hyb-radar",
                "type": "line",
                "title": "标准化残差 |z| 异常雷达时序图",
                "x": t_days,
                "x_label": "开发时间 (天)",
                "y_label": "|z|-score",
                "threshold": {"value": float(z_threshold), "label": "z 阈值 {:.1f}".format(z_threshold)},
                "series": [{"name": "全区 FOPR |z|", "y": z_curve}],
            },
        ],
        "tables": [
            {
                "id": "hyb-accuracy",
                "title": "模型精度对比表",
                "columns": ["模型", "FOPR RMSE (m³/d)"],
                "rows": acc_rows,
            },
            {
                "id": "hyb-alerts",
                "title": "异常告警明细表",
                "columns": ["well", "channel", "start_day", "end_day", "peak_abs_z", "root_cause", "severity"],
                "rows": alert_rows,
            },
            {
                "id": "hyb-bridge",
                "title": "权重桥接结构信息表",
                "columns": ["属性", "值"],
                "rows": bridge_rows,
            },
        ],
        "markdown_brief": brief_text,
        "diagnostics": {
            "preset": preset,
            "egg_fallback": egg_fallback,
            "torch_available": bool(TORCH_AVAILABLE),
            "bridge_parity_ok": bridge_parity_ok,
            "npz_parity_max_diff": float(parity_max_diff),
            "advisor_mode": advisor_out.get("mode", "offline" if use_offline else "llm_api"),
            "advisor_fallback_reason": advisor_fallback_reason,
            "anomaly_summary": {
                "n_alerts": n_alerts,
                "high_severity_count": high_severity_count,
                "flagged_wells": flagged_wells,
            },
        },
    }


# ---------------------------------------------------------------------------
# Module Registry & Schema (100% aligned with SPEC.md §5.2)
# ---------------------------------------------------------------------------

MODULE_DEFINITIONS = [
    {
        "id": "phase1_forward_diag",
        "group": "phase1",
        "phase": "phase1",
        "title": "1. 第 1 期：提速前向与通道伴随诊断",
        "summary": "调用 FastOilWaterAdapter 求解油水两相流，自动分解每条边 dNPV/dlnT 灵敏度与水/油通量，定位优势窜流通道。",
        "underlying_modules": [
            "pymrst.opt.fast_oilwater",
            "pymrst.opt.diagnostics",
            "pymrst.opt.objectives",
        ],
        "presets": [
            {
                "id": "synthetic_4edge",
                "label": "合成 4 边快速演示 (~0.3s)",
                "description": "4 井 4 边强非均质通道模型。",
                "defaults": {
                    "n_steps": 12, "inj_rate_scale": 1.0, "oil_price": 126.0,
                    "water_prod_cost": 19.0, "water_inj_cost": 6.0,
                    "discount_factor": 0.10, "run_adjoint_diagnostics": True,
                },
            },
            {
                "id": "egg_15edge_calibrated",
                "label": "Egg 15 边校准代理 (123 步)",
                "description": "12 井 15 边 Egg 模型校准后全周期伴随诊断。",
                "defaults": {
                    "n_steps": 123, "inj_rate_scale": 1.0, "oil_price": 126.0,
                    "water_prod_cost": 19.0, "water_inj_cost": 6.0,
                    "discount_factor": 0.10, "run_adjoint_diagnostics": True,
                },
            },
        ],
        "fields": [
            {"name": "preset", "label": "算例预设", "type": "select", "default": "synthetic_4edge", "options": ["synthetic_4edge", "egg_15edge_calibrated"]},
            {"name": "n_steps", "label": "模拟步数", "type": "int", "default": 12, "min": 4, "max": 123},
            {"name": "inj_rate_scale", "label": "注水倍率", "type": "float", "default": 1.0, "min": 0.2, "max": 2.0, "step": 0.1},
            {"name": "oil_price", "label": "油价 ($/m³)", "type": "float", "default": 126.0, "min": 10.0, "max": 500.0, "step": 5.0},
            {"name": "water_prod_cost", "label": "产水成本 ($/m³)", "type": "float", "default": 19.0, "min": 0.0, "max": 200.0, "step": 1.0},
            {"name": "water_inj_cost", "label": "注水成本 ($/m³)", "type": "float", "default": 6.0, "min": 0.0, "max": 200.0, "step": 1.0},
            {"name": "discount_factor", "label": "年折现率", "type": "float", "default": 0.10, "min": 0.0, "max": 0.5, "step": 0.01},
            {"name": "run_adjoint_diagnostics", "label": "运行多 RHS 伴随窜流诊断", "type": "bool", "default": True},
        ],
        "runner": _run_phase1_forward_diag,
    },
    {
        "id": "phase1_history_relperm",
        "group": "phase1",
        "phase": "phase1",
        "title": "2. 第 1 期：脏数据鲁棒拟合与相渗端点反演",
        "summary": "使用 Huber 抗噪损失 + Tikhonov 先验，联合反演边孔隙体积/井指数/传导率以及 SWOF/Corey 相渗参数。",
        "underlying_modules": [
            "pymrst.opt.history_matching",
            "pymrst.opt.relperm",
            "pymrst.opt.calibration",
        ],
        "presets": [
            {
                "id": "synthetic_dirty_twin",
                "label": "合成脏数据孪生 (SWOF/Corey)",
                "description": "4 边真值 + 扰动初值 + 注入 NaN 与野值。",
                "defaults": {
                    "loss_type": "huber", "huber_delta": 1.0, "fw_weight": 1.0,
                    "nan_fraction": 0.15, "outlier_fraction": 0.08, "relperm_mode": "swof",
                    "tikhonov_weight": 1e-3, "maxiter": 12, "seed": 42,
                },
            },
            {
                "id": "egg_15edge_quick",
                "label": "Egg 15 边快速再反演",
                "description": "Egg 校准基线扰动后带 SWOF 相渗表协同校准。",
                "defaults": {
                    "loss_type": "huber", "huber_delta": 1.0, "fw_weight": 1.0,
                    "nan_fraction": 0.10, "outlier_fraction": 0.05, "relperm_mode": "swof",
                    "tikhonov_weight": 1e-3, "maxiter": 6, "seed": 42,
                },
            },
        ],
        "fields": [
            {"name": "preset", "label": "算例预设", "type": "select", "default": "synthetic_dirty_twin", "options": ["synthetic_dirty_twin", "egg_15edge_quick"]},
            {"name": "loss_type", "label": "抗噪损失函数", "type": "select", "default": "huber", "options": ["huber", "l2"]},
            {"name": "huber_delta", "label": "Huber 阈值 delta", "type": "float", "default": 1.0, "min": 0.05, "max": 20.0, "step": 0.1},
            {"name": "fw_weight", "label": "含水率权重", "type": "float", "default": 1.0, "min": 0.0, "max": 5.0, "step": 0.1},
            {"name": "nan_fraction", "label": "缺测率 (NaN)", "type": "float", "default": 0.15, "min": 0.0, "max": 0.4, "step": 0.05},
            {"name": "outlier_fraction", "label": "野值比例", "type": "float", "default": 0.08, "min": 0.0, "max": 0.25, "step": 0.02},
            {"name": "relperm_mode", "label": "相渗参数化模式", "type": "select", "default": "swof", "options": ["none", "swof", "corey"]},
            {"name": "tikhonov_weight", "label": "Tikhonov 正则权重", "type": "float", "default": 1e-3, "min": 0.0, "max": 1.0, "step": 0.001},
            {"name": "maxiter", "label": "最大迭代步数", "type": "int", "default": 12, "min": 2, "max": 40},
            {"name": "seed", "label": "随机种子", "type": "int", "default": 42, "min": 0, "max": 99999},
        ],
        "runner": _run_phase1_history_relperm,
    },
    {
        "id": "phase1_npv_opt",
        "group": "phase1",
        "phase": "phase1",
        "title": "3. 第 1 期：NPV、含水红线、高含水关井与双约束优化",
        "summary": "基于离散伴随梯度求解 KS-SLSQP / ALM-BFGS 双约束优化，对比均匀基准、反应关井与最优配产。",
        "underlying_modules": [
            "pymrst.opt.objectives",
            "pymrst.opt.controls",
            "pymrst.opt.optimizers",
        ],
        "presets": [
            {
                "id": "synthetic_waterflood",
                "label": "合成水驱强窜流优化 (~1.5s)",
                "description": "4 边强窜流网络伴随约束优化。",
                "defaults": {
                    "optimizer": "ks_slsqp", "wcut_max": 0.85, "early_days": 240.0,
                    "n_ctrl_periods": 4, "total_inj_max_m3d": 120.0,
                    "smooth_weight": 1e-3, "oil_price": 126.0, "water_prod_cost": 19.0,
                    "water_inj_cost": 6.0, "enable_reactive_shutin": False, "max_it": 10,
                },
            },
            {
                "id": "egg_15edge_npv",
                "label": "Egg 15 边分期 NPV 优化",
                "description": "Egg 15 边代理多周期双约束配产优化。",
                "defaults": {
                    "optimizer": "ks_slsqp", "wcut_max": 0.85, "early_days": 1800.0,
                    "n_ctrl_periods": 6, "total_inj_max_m3d": 636.0,
                    "smooth_weight": 1e-3, "oil_price": 126.0, "water_prod_cost": 19.0,
                    "water_inj_cost": 6.0, "enable_reactive_shutin": False, "max_it": 10,
                },
            },
        ],
        "fields": [
            {"name": "preset", "label": "算例预设", "type": "select", "default": "synthetic_waterflood", "options": ["synthetic_waterflood", "egg_15edge_npv"]},
            {"name": "optimizer", "label": "优化算法", "type": "select", "default": "ks_slsqp", "options": ["ks_slsqp", "alm_bfgs", "unconstrained_bfgs", "reactive_shutin", "compare_all"]},
            {"name": "wcut_max", "label": "早期含水率红线", "type": "float", "default": 0.85, "min": 0.50, "max": 0.99, "step": 0.01},
            {"name": "early_days", "label": "早期窗口 (天)", "type": "float", "default": 240.0, "min": 100.0, "max": 3600.0, "step": 30.0},
            {"name": "n_ctrl_periods", "label": "注水控制周期数", "type": "int", "default": 4, "min": 2, "max": 12},
            {"name": "total_inj_max_m3d", "label": "全区总注水上限 (m³/d)", "type": "float", "default": 120.0, "min": 20.0, "max": 2000.0, "step": 10.0},
            {"name": "smooth_weight", "label": "时序平滑惩罚权重", "type": "float", "default": 1e-3, "min": 0.0, "max": 0.1, "step": 0.001},
            {"name": "oil_price", "label": "油价 ($/m³)", "type": "float", "default": 126.0, "min": 10.0, "max": 500.0, "step": 5.0},
            {"name": "water_prod_cost", "label": "产水成本 ($/m³)", "type": "float", "default": 19.0, "min": 0.0, "max": 200.0, "step": 1.0},
            {"name": "water_inj_cost", "label": "注水成本 ($/m³)", "type": "float", "default": 6.0, "min": 0.0, "max": 200.0, "step": 1.0},
            {"name": "enable_reactive_shutin", "label": "启用高含水反应关井", "type": "bool", "default": False},
            {"name": "max_it", "label": "最大迭代步数", "type": "int", "default": 10, "min": 2, "max": 30},
        ],
        "runner": _run_phase1_npv_opt,
    },
    {
        "id": "phase2_topology_split",
        "group": "phase2",
        "phase": "phase2",
        "title": "4. 第 2 期：无死端双通道/虚拟水体、稀疏剪枝与注水劈分",
        "summary": "构建多通道+解析水体无死端拓扑，执行 L1 稀疏剪枝与重拟合，并计算分阶段注采劈分与水体贡献。",
        "underlying_modules": [
            "pymrst.opt.network_topology",
            "pymrst.opt.sparse_calibration",
            "pymrst.opt.split_factors",
        ],
        "presets": [
            {
                "id": "dual_channel_aquifer",
                "label": "双通道串联 + 解析水体反演",
                "description": "无死端双通道 + 虚拟水体反演与多口径劈分。",
                "defaults": {
                    "n_channels": 2, "include_aquifer": True, "sparse_mode": "reweighted_l1",
                    "sparse_weight_T": 0.01, "prune_rel_threshold": 0.05,
                    "n_stages": 3, "phase": "water", "maxiter": 10,
                },
            },
            {
                "id": "all_to_all_pruning",
                "label": "全连接候选边多轮稀疏剪枝",
                "description": "多候选边 L1 剪枝提取骨干网络。",
                "defaults": {
                    "n_channels": 1, "include_aquifer": False, "sparse_mode": "reweighted_l1",
                    "sparse_weight_T": 0.02, "prune_rel_threshold": 0.05,
                    "n_stages": 3, "phase": "water", "maxiter": 10,
                },
            },
        ],
        "fields": [
            {"name": "preset", "label": "算例预设", "type": "select", "default": "dual_channel_aquifer", "options": ["dual_channel_aquifer", "all_to_all_pruning"]},
            {"name": "n_channels", "label": "井间并行通道数", "type": "int", "default": 2, "min": 1, "max": 2},
            {"name": "include_aquifer", "label": "耦合解析水体 (AquiferSpec)", "type": "bool", "default": True},
            {"name": "sparse_mode", "label": "稀疏正则模式", "type": "select", "default": "reweighted_l1", "options": ["reweighted_l1", "smooth_l1", "l1_phys", "scaled_l1"]},
            {"name": "sparse_weight_T", "label": "传导率稀疏权重", "type": "float", "default": 0.01, "min": 0.0, "max": 0.5, "step": 0.01},
            {"name": "prune_rel_threshold", "label": "剪枝相对阈值", "type": "float", "default": 0.05, "min": 0.0, "max": 0.5, "step": 0.01},
            {"name": "n_stages", "label": "劈分阶段数", "type": "int", "default": 3, "min": 1, "max": 5},
            {"name": "phase", "label": "劈分追踪相态", "type": "select", "default": "water", "options": ["water", "liquid"]},
            {"name": "maxiter", "label": "稀疏优化最大迭代", "type": "int", "default": 10, "min": 2, "max": 25},
        ],
        "runner": _run_phase2_topology_split,
    },
    {
        "id": "phase2_interventions",
        "group": "phase2",
        "phase": "phase2",
        "title": "5. 第 2 期：时变措施 T(t)/WI(t) 与采转注协同优化",
        "summary": "在统一伴随框架中联合优化分阶段传导率调堵 (Gel)、酸化增产 (Acid) 与采油井转注水井时机。",
        "underlying_modules": [
            "pymrst.opt.interventions",
            "pymrst.opt.fast_oilwater",
        ],
        "presets": [
            {
                "id": "synthetic_interventions",
                "label": "合成 4 边综合措施协同 (~2.0s)",
                "description": "4 井 (INJ1, INJ2, PROD1[2], PROD2[3]) 10 步协同优化。",
                "defaults": {
                    "optimize_rates": True, "optimize_T": True, "optimize_WI": True,
                    "conversion_mode": "explicit", "convert_well_idx": 2, "convert_step": 4,
                    "gel_cost_per_edge": 2.5e5, "acid_cost_per_well": 1.5e5,
                    "conversion_cost_per_well": 4.0e5, "wcut_max": 0.85, "max_iter": 8,
                },
            },
            {
                "id": "egg_15edge_interventions",
                "label": "Egg 15 边调剖+酸化+采转注协同",
                "description": "12 井 Egg 代理调堵/酸化/采转注综合优化 (PROD2=9, step=38)。",
                "defaults": {
                    "optimize_rates": True, "optimize_T": True, "optimize_WI": True,
                    "conversion_mode": "explicit", "convert_well_idx": 9, "convert_step": 38,
                    "gel_cost_per_edge": 2.5e5, "acid_cost_per_well": 1.5e5,
                    "conversion_cost_per_well": 4.0e5, "wcut_max": 0.85, "max_iter": 6,
                },
            },
        ],
        "fields": [
            {"name": "preset", "label": "算例预设", "type": "select", "default": "synthetic_interventions", "options": ["synthetic_interventions", "egg_15edge_interventions"]},
            {"name": "optimize_rates", "label": "优化注水配产", "type": "bool", "default": True},
            {"name": "optimize_T", "label": "启用分阶段调堵 T(t)", "type": "bool", "default": True},
            {"name": "optimize_WI", "label": "启用分段酸化 WI(t)", "type": "bool", "default": True},
            {"name": "conversion_mode", "label": "采油井转注模式", "type": "select", "default": "explicit", "options": ["none", "explicit", "screen", "wct_reactive"]},
            {"name": "convert_well_idx", "label": "转注目标井索引", "type": "int", "default": 2, "min": 0, "max": 11},
            {"name": "convert_step", "label": "转注执行时间步", "type": "int", "default": 4, "min": 1, "max": 122},
            {"name": "gel_cost_per_edge", "label": "单边调堵成本 ($)", "type": "float", "default": 2.5e5, "min": 0.0, "max": 2e6, "step": 1e4},
            {"name": "acid_cost_per_well", "label": "单井酸化成本 ($)", "type": "float", "default": 1.5e5, "min": 0.0, "max": 2e6, "step": 1e4},
            {"name": "conversion_cost_per_well", "label": "单井转注工程成本 ($)", "type": "float", "default": 4.0e5, "min": 0.0, "max": 2e6, "step": 1e4},
            {"name": "wcut_max", "label": "早期含水率红线", "type": "float", "default": 0.85, "min": 0.50, "max": 0.99, "step": 0.01},
            {"name": "max_iter", "label": "最大迭代步数", "type": "int", "default": 8, "min": 2, "max": 25},
        ],
        "runner": _run_phase2_interventions,
    },
    {
        "id": "phase3_robust",
        "group": "phase3",
        "phase": "phase3",
        "title": "6. 第 3 期 ①-A：多实现 CVaR / EnOpt 鲁棒风险控制",
        "summary": "生成扰动地质实现集合，对比标称基准、伴随 CVaR 鲁棒与 EnOpt 集合梯度，并选取 P10/P50/P90 代表实现。",
        "underlying_modules": [
            "pymrst.opt.risk",
            "pymrst.opt.ensemble",
            "pymrst.opt.enopt",
        ],
        "presets": [
            {
                "id": "synthetic_perturbed_ensemble",
                "label": "合成扰动实现集合 (~2.0s)",
                "description": "4 边扰动网络集合，对比伴随 CVaR 与 EnOpt。",
                "defaults": {
                    "optimizer": "compare_both", "n_members": 6, "cv_perm": 0.25,
                    "alpha_cvar": 0.15, "risk_aversion": 0.5, "wct_limit": 0.85,
                    "wct_risk_mode": "ks_worst", "max_it": 6, "n_perturb": 6, "seed": 123,
                },
            },
            {
                "id": "egg_perturbed_ensemble",
                "label": "Egg 15 边扰动实现集合",
                "description": "Egg 15 边多实现集合鲁棒伴随优化。",
                "defaults": {
                    "optimizer": "robust_adjoint_cvar", "n_members": 6, "cv_perm": 0.25,
                    "alpha_cvar": 0.15, "risk_aversion": 0.5, "wct_limit": 0.85,
                    "wct_risk_mode": "ks_worst", "max_it": 5, "n_perturb": 6, "seed": 123,
                },
            },
        ],
        "fields": [
            {"name": "preset", "label": "算例预设", "type": "select", "default": "synthetic_perturbed_ensemble", "options": ["synthetic_perturbed_ensemble", "egg_perturbed_ensemble"]},
            {"name": "optimizer", "label": "鲁棒求解器", "type": "select", "default": "compare_both", "options": ["robust_adjoint_cvar", "enopt", "compare_both"]},
            {"name": "n_members", "label": "集合实现数", "type": "int", "default": 6, "min": 4, "max": 16},
            {"name": "cv_perm", "label": "物性变异系数 CV", "type": "float", "default": 0.25, "min": 0.05, "max": 0.6, "step": 0.05},
            {"name": "alpha_cvar", "label": "CVaR 分位数 α", "type": "float", "default": 0.15, "min": 0.05, "max": 0.50, "step": 0.05},
            {"name": "risk_aversion", "label": "风险厌恶权重 λ", "type": "float", "default": 0.5, "min": 0.0, "max": 1.0, "step": 0.1},
            {"name": "wct_limit", "label": "早期含水率红线", "type": "float", "default": 0.85, "min": 0.50, "max": 0.99, "step": 0.01},
            {"name": "wct_risk_mode", "label": "含水风险聚合方式", "type": "select", "default": "ks_worst", "options": ["ks_worst", "cvar", "mean"]},
            {"name": "max_it", "label": "最大迭代步数", "type": "int", "default": 6, "min": 2, "max": 20},
            {"name": "n_perturb", "label": "EnOpt 扰动样本数", "type": "int", "default": 6, "min": 4, "max": 24},
            {"name": "seed", "label": "随机种子", "type": "int", "default": 123, "min": 0, "max": 99999},
        ],
        "runner": _run_phase3_robust,
    },
    {
        "id": "phase3_clrm",
        "group": "phase3",
        "phase": "phase3",
        "title": "7. 第 3 期 ①-B：在线闭环 ES-MDA 同化与 MPC 滚动优化",
        "summary": "多周期同化生产井观测数据至地质集合（ES-MDA + RTPS），并在线滚动 MPC 重优化未来注采配产。",
        "underlying_modules": [
            "pymrst.opt.assimilation",
            "pymrst.opt.clrm",
        ],
        "presets": [
            {
                "id": "synthetic_clrm_twin",
                "label": "合成孪生闭环同化演示 (~2.5s)",
                "description": "4 边真实强窜流孪生 vs 弱窜流先验集合闭环纠偏。",
                "defaults": {
                    "n_members": 6, "n_mda": 2, "rtps_alpha": 0.15, "use_localization": True,
                    "alpha_cvar": 0.15, "risk_aversion": 0.25, "wct_limit": 0.85,
                    "mpc_max_it": 5, "seed": 123,
                },
            },
            {
                "id": "egg_surrogate_clrm_twin",
                "label": "Egg 代理孪生闭环 MPC",
                "description": "12 井 Egg 代理集合在线同化与滚动控制。",
                "defaults": {
                    "n_members": 6, "n_mda": 2, "rtps_alpha": 0.15, "use_localization": True,
                    "alpha_cvar": 0.15, "risk_aversion": 0.25, "wct_limit": 0.85,
                    "mpc_max_it": 4, "seed": 123,
                },
            },
        ],
        "fields": [
            {"name": "preset", "label": "算例预设", "type": "select", "default": "synthetic_clrm_twin", "options": ["synthetic_clrm_twin", "egg_surrogate_clrm_twin"]},
            {"name": "n_members", "label": "同化集合规模", "type": "int", "default": 6, "min": 4, "max": 12},
            {"name": "n_mda", "label": "ES-MDA 同化步数", "type": "int", "default": 2, "min": 1, "max": 4},
            {"name": "rtps_alpha", "label": "RTPS 膨胀系数", "type": "float", "default": 0.15, "min": 0.0, "max": 0.5, "step": 0.05},
            {"name": "use_localization", "label": "启用图局部化", "type": "bool", "default": True},
            {"name": "alpha_cvar", "label": "CVaR 分位数 α", "type": "float", "default": 0.15, "min": 0.05, "max": 0.50, "step": 0.05},
            {"name": "risk_aversion", "label": "风险厌恶权重 λ", "type": "float", "default": 0.25, "min": 0.0, "max": 1.0, "step": 0.05},
            {"name": "wct_limit", "label": "早期含水率红线", "type": "float", "default": 0.85, "min": 0.50, "max": 0.99, "step": 0.01},
            {"name": "mpc_max_it", "label": "单周期 MPC 迭代", "type": "int", "default": 5, "min": 2, "max": 15},
            {"name": "seed", "label": "随机种子", "type": "int", "default": 123, "min": 0, "max": 99999},
        ],
        "runner": _run_phase3_clrm,
    },
    {
        "id": "phase3_hybrid_llm",
        "group": "hybrid",
        "phase": "hybrid",
        "title": "8. 第 3 期 ②：Hybrid 神经残差、.npz 桥接与 3 层诊断助手",
        "summary": "训练或加载纯 NumPy/SciPy `.npz` Hybrid 残差集成，执行伴随优化、残差异常探测雷达与零幻觉中文工程简报生成。",
        "underlying_modules": [
            "pymrst.opt.hybrid_residual",
            "pymrst.torch_physics.hybrid_bridge",
            "pymrst.opt.llm_advisor",
        ],
        "presets": [
            {
                "id": "mini_2d_hybrid_opt",
                "label": "2D 混合残差训练 + 伴随优化 (~3s)",
                "description": "现场训练 HybridResidualEnsemble 与 BlackBox，验证 .npz 桥接与伴随优化。",
                "defaults": {
                    "n_members": 2, "mlp_max_iter": 25, "opt_max_iter": 6, "wcut_max": 0.85,
                    "z_threshold": 3.0, "min_consecutive": 2, "rolling_window": 1,
                    "focus": "综合注水诊断、水窜风险评估与配注/措施建议",
                    "offline_only": True, "api_url": "", "api_key": "", "model": "",
                },
            },
            {
                "id": "egg_cached_anomaly_advisor",
                "label": "Egg 缓存 .npz 重建 + 异常雷达 (~0.3s)",
                "description": "无 PyTorch 直接加载 hybrid_weights.npz 并实时调节异常雷达参数。",
                "defaults": {
                    "n_members": 5, "mlp_max_iter": 25, "opt_max_iter": 6, "wcut_max": 0.85,
                    "z_threshold": 2.5, "min_consecutive": 2, "rolling_window": 1,
                    "focus": "综合注水诊断、水窜风险评估与配注/措施建议",
                    "offline_only": True, "api_url": "", "api_key": "", "model": "",
                },
            },
            {
                "id": "synthetic_anomaly_radar",
                "label": "合成水窜/堵塞异常注入雷达 (~0.5s)",
                "description": "实时调节 z_threshold / min_consecutive / rolling_window 触发异常告警与中文简报。",
                "defaults": {
                    "n_members": 2, "mlp_max_iter": 20, "opt_max_iter": 6, "wcut_max": 0.85,
                    "z_threshold": 2.5, "min_consecutive": 2, "rolling_window": 1,
                    "focus": "综合注水诊断、水窜风险评估与配注/措施建议",
                    "offline_only": True, "api_url": "", "api_key": "", "model": "",
                },
            },
        ],
        "fields": [
            {"name": "preset", "label": "算例预设", "type": "select", "default": "mini_2d_hybrid_opt", "options": ["mini_2d_hybrid_opt", "egg_cached_anomaly_advisor", "synthetic_anomaly_radar"]},
            {"name": "n_members", "label": "集成成员数", "type": "int", "default": 2, "min": 2, "max": 5},
            {"name": "mlp_max_iter", "label": "MLP 训练迭代", "type": "int", "default": 25, "min": 10, "max": 60},
            {"name": "opt_max_iter", "label": "Hybrid 伴随优化迭代", "type": "int", "default": 6, "min": 2, "max": 15},
            {"name": "wcut_max", "label": "早期含水率红线", "type": "float", "default": 0.85, "min": 0.50, "max": 0.99, "step": 0.01},
            {"name": "z_threshold", "label": "异常检测 z 阈值", "type": "float", "default": 3.0, "min": 1.5, "max": 6.0, "step": 0.5},
            {"name": "min_consecutive", "label": "连续异常步阈值", "type": "int", "default": 2, "min": 1, "max": 10},
            {"name": "rolling_window", "label": "残差滑动窗口", "type": "int", "default": 1, "min": 1, "max": 7},
            {"name": "focus", "label": "诊断分析侧重", "type": "str", "default": "综合注水诊断、水窜风险评估与配注/措施建议"},
            {"name": "offline_only", "label": "仅使用离线确定性诊断 (Offline)", "type": "bool", "default": True},
            {"name": "api_url", "label": "可选 LLM API URL", "type": "str", "default": ""},
            {"name": "api_key", "label": "可选 API Key (绝不落盘/不回显)", "type": "str", "default": "", "sensitive": True},
            {"name": "model", "label": "可选 LLM 模型名称", "type": "str", "default": ""},
        ],
        "runner": _run_phase3_hybrid_llm,
    },
]

_MODULE_MAP = {m["id"]: m for m in MODULE_DEFINITIONS}


# ---------------------------------------------------------------------------
# Public Schema, Validation & Job Lifecycle API
# ---------------------------------------------------------------------------

def list_modules_schema() -> Dict[str, Any]:
    """Return frontend-ready interactive module metadata, presets, and parameter schemas."""
    out = []
    for m in MODULE_DEFINITIONS:
        out.append({
            "id": m["id"],
            "group": m["group"],
            "phase": m["phase"],
            "title": m["title"],
            "summary": m["summary"],
            "underlying_modules": list(m["underlying_modules"]),
            "presets": deepcopy(m["presets"]),
            "fields": deepcopy(m["fields"]),
        })
    return sanitize_json_value({"ok": True, "modules": out})


def _get_module_spec(module_id: str) -> Dict[str, Any]:
    spec = _MODULE_MAP.get(module_id)
    if spec is None:
        raise ModuleNotFoundError("Unknown module_id: {}".format(module_id))
    return spec


def validate_module_params(module_id: str, raw_params: Any) -> Dict[str, Any]:
    """Strictly validate and normalize parameters against module schema and preset defaults."""
    spec = _get_module_spec(module_id)
    if raw_params is None:
        raw_params = {}
    if not isinstance(raw_params, dict):
        raise InputValidationError("Request parameters must be a JSON object")

    field_map = {f["name"]: f for f in spec["fields"]}
    unknown_keys = set(raw_params.keys()) - set(field_map.keys())
    if unknown_keys:
        raise InputValidationError(
            "Unknown parameter(s) for {}: {}".format(module_id, sorted(unknown_keys))
        )

    preset_field = field_map["preset"]
    preset_choices = [
        o["value"] if isinstance(o, dict) else o for o in preset_field.get("options", [])
    ]
    preset_id = parse_choice_param(
        raw_params.get("preset", preset_field["default"]),
        "preset",
        preset_choices,
    )
    preset_obj = next(
        (p for p in spec["presets"] if p["id"] == preset_id),
        spec["presets"][0],
    )
    preset_defaults = preset_obj.get("defaults", {})

    parsed = {"preset": preset_id}  # type: Dict[str, Any]
    for f in spec["fields"]:
        fname = f["name"]
        if fname == "preset":
            continue
        default_val = preset_defaults.get(fname, f.get("default"))
        val = raw_params.get(fname, default_val)
        ftype = f["type"]

        if ftype == "bool":
            parsed[fname] = parse_bool_param(val, fname)
        elif ftype == "int":
            parsed[fname] = parse_int_param(
                val, fname, min_val=f.get("min"), max_val=f.get("max")
            )
        elif ftype == "float":
            parsed[fname] = parse_float_param(
                val, fname, min_val=f.get("min"), max_val=f.get("max")
            )
        elif ftype == "select":
            opts = [o["value"] if isinstance(o, dict) else o for o in f.get("options", [])]
            parsed[fname] = parse_choice_param(val, fname, opts)
        elif ftype == "str":
            parsed[fname] = parse_str_param(val, fname, allow_empty=True, max_len=512)
        else:
            raise InputValidationError("Unsupported field type {!r}".format(ftype))

    # Cross-field preset-coupled checks (422 synchronously before execution/queuing)
    if module_id == "phase2_interventions":
        if not (parsed.get("optimize_rates") or parsed.get("optimize_T") or parsed.get("optimize_WI")):
            raise InputValidationError(
                "At least one of optimize_rates, optimize_T, or optimize_WI must be True"
            )
        if preset_id == "egg_15edge_interventions":
            nw = 12
            well_signs = [1] * 8 + [-1] * 4
            n_steps = 60
        else:
            nw = 4
            well_signs = [1, 1, -1, -1]
            n_steps = 10
        cw = parsed["convert_well_idx"]
        cs = parsed["convert_step"]
        if cw < 0 or cw >= nw:
            raise InputValidationError(
                "convert_well_idx={} out of valid range [0, {}] for preset {}".format(cw, nw - 1, preset_id)
            )
        if parsed.get("conversion_mode") == "explicit":
            if well_signs[cw] >= 0:
                raise InputValidationError(
                    "convert_well_idx={} refers to an injector in preset {}; must select a producer well".format(cw, preset_id)
                )
            if cs < 1 or cs >= n_steps:
                raise InputValidationError(
                    "convert_step={} out of valid range [1, {}] for preset {}".format(cs, n_steps - 1, preset_id)
                )

    if module_id == "phase3_hybrid_llm":
        raw_url = str(parsed.get("api_url") or "").strip()
        if not parsed.get("offline_only") and raw_url:
            parsed_url = urlparse(raw_url)
            if parsed_url.scheme.lower() not in ("http", "https") or not parsed_url.netloc:
                raise InputValidationError(
                    "api_url must be a valid http:// or https:// URL with host"
                )

    return parsed


def _redact_params(params: Dict[str, Any]) -> Dict[str, Any]:
    return sanitize_json_value(redact_secrets(params))


class JobContext:
    """Thread-safe cooperative progress and cancellation context for custom studio jobs."""

    def __init__(self, job_id: str, cancel_event: threading.Event) -> None:
        self.job_id = str(job_id)
        self._cancel_event = cancel_event

    def is_cancelled(self) -> bool:
        return bool(self._cancel_event.is_set())

    def check_cancelled(self) -> None:
        if self._cancel_event.is_set():
            raise JobCancelledError("Job {} was cancelled by user.".format(self.job_id))

    def update_progress(
        self,
        *,
        stage: Optional[str] = None,
        iter_num: Optional[int] = None,
        max_iter: Optional[int] = None,
        pct: Optional[float] = None,
        metric_label: Optional[str] = None,
        metric_val: Optional[Any] = None,
        log_line: Optional[str] = None,
    ) -> None:
        with _JOBS_LOCK:
            rec = _JOBS.get(self.job_id)
            if rec is None:
                return
            prog = dict(rec.get("progress") or {})
            if stage is not None:
                prog["stage"] = str(stage)
            if iter_num is not None:
                prog["iter"] = int(iter_num)
            if max_iter is not None:
                prog["max_iter"] = int(max_iter)
            if pct is not None:
                prog["pct"] = round(max(0.0, min(100.0, float(pct))), 1)
            elif iter_num is not None and max_iter is not None and int(max_iter) > 0:
                prog["pct"] = round(min(100.0, 100.0 * float(iter_num) / float(max_iter)), 1)
            if metric_label is not None:
                prog["current_metric_label"] = str(metric_label)
            if metric_val is not None:
                prog["current_metric_val"] = sanitize_json_value(metric_val)
            if log_line is not None:
                tail = list(prog.get("log_tail") or [])
                tail.append(str(log_line))
                if len(tail) > 25:
                    tail = tail[-25:]
                prog["log_tail"] = tail
            rec["progress"] = prog

    def emit_artifact(self, artifact_id: str) -> None:
        with _JOBS_LOCK:
            rec = _JOBS.get(self.job_id)
            if rec is None:
                return
            emitted = list(rec.get("emitted_artifact_ids") or [])
            aid = str(artifact_id)
            if aid not in emitted:
                emitted.append(aid)
            rec["emitted_artifact_ids"] = emitted


def _execute_module(module_id: str, validated_params: Dict[str, Any]) -> Dict[str, Any]:
    spec = _get_module_spec(module_id)
    t0 = time.perf_counter()
    with _COMPUTE_LOCK:
        payload = spec["runner"](validated_params)
    elapsed_s = round(time.perf_counter() - t0, 3)

    result = {
        "module_id": module_id,
        "title": spec["title"],
        "status": "ok",
        "preset": validated_params["preset"],
        "elapsed_s": elapsed_s,
        "underlying_modules": list(spec["underlying_modules"]),
        "params": _redact_params(validated_params),
        "summary_cards": payload.get("summary_cards", []),
        "charts": payload.get("charts", []),
        "tables": payload.get("tables", []),
        "markdown_brief": payload.get("markdown_brief", ""),
        "diagnostics": payload.get("diagnostics", {}),
    }
    return sanitize_json_value(result)


def run_module_sync(module_id: str, raw_params: Any) -> Dict[str, Any]:
    """Validate parameters synchronously, run module under _COMPUTE_LOCK, and return result."""
    validated = validate_module_params(module_id, raw_params)
    result = _execute_module(module_id, validated)
    return sanitize_json_value({"ok": True, "result": result})


def _utc_now_iso() -> str:
    return datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")


def _evict_jobs_locked() -> None:
    while len(_JOBS) >= _MAX_JOBS:
        victim_id = None
        for jid, job in _JOBS.items():
            if job["status"] in ("succeeded", "failed", "cancelled"):
                victim_id = jid
                break
        if victim_id is None:
            victim_id = next(iter(_JOBS))
        del _JOBS[victim_id]


def _public_job_view(job: Dict[str, Any]) -> Dict[str, Any]:
    return sanitize_json_value({
        "job_id": job["job_id"],
        "module_id": job["module_id"],
        "project_id": job.get("project_id"),
        "status": job["status"],
        "cancel_requested": bool(job.get("cancel_requested", False)),
        "created_at": job["created_at"],
        "started_at": job["started_at"],
        "finished_at": job["finished_at"],
        "elapsed_s": job["elapsed_s"],
        "params": _redact_params(job["params"] or {}),
        "progress": job.get("progress") or {},
        "emitted_artifact_ids": list(job.get("emitted_artifact_ids") or []),
        "result": redact_secrets(job["result"]) if job.get("result") is not None else None,
        "error": job["error"],
    })


def submit_module_job(module_id: str, raw_params: Any) -> Dict[str, Any]:
    """Validate synchronously, create job record under _JOBS_LOCK, and execute asynchronously."""
    validated = validate_module_params(module_id, raw_params)
    job_id = str(uuid.uuid4())
    cancel_ev = threading.Event()
    record = {
        "job_id": job_id,
        "module_id": module_id,
        "project_id": None,
        "status": "queued",
        "cancel_requested": False,
        "cancel_event": cancel_ev,
        "created_at": _utc_now_iso(),
        "started_at": None,
        "finished_at": None,
        "elapsed_s": None,
        "params": _redact_params(validated),
        "progress": {
            "stage": "queued",
            "iter": 0,
            "max_iter": 1,
            "pct": 0.0,
            "current_metric_label": None,
            "current_metric_val": None,
            "log_tail": ["Job queued: {}".format(module_id)],
        },
        "emitted_artifact_ids": [],
        "result": None,
        "error": None,
    }
    with _JOBS_LOCK:
        _evict_jobs_locked()
        _JOBS[job_id] = record
        view = _public_job_view(record)

    def _worker() -> None:
        with _JOBS_LOCK:
            rec = _JOBS.get(job_id)
            if rec is None:
                return
            if rec["cancel_event"].is_set() or rec["status"] == "cancelled":
                rec["status"] = "cancelled"
                if rec["finished_at"] is None:
                    rec["finished_at"] = _utc_now_iso()
                return
            rec["status"] = "running"
            rec["started_at"] = _utc_now_iso()
            rec["progress"]["stage"] = "running"
            rec["progress"]["pct"] = 10.0
        try:
            res = _execute_module(module_id, validated)
            with _JOBS_LOCK:
                rec = _JOBS.get(job_id)
                if rec is not None:
                    if rec["cancel_event"].is_set():
                        rec["status"] = "cancelled"
                        rec["finished_at"] = _utc_now_iso()
                        rec["elapsed_s"] = res.get("elapsed_s")
                        rec["progress"]["stage"] = "cancelled"
                    else:
                        rec["status"] = "succeeded"
                        rec["finished_at"] = _utc_now_iso()
                        rec["elapsed_s"] = res.get("elapsed_s")
                        rec["result"] = res
                        rec["progress"]["stage"] = "succeeded"
                        rec["progress"]["pct"] = 100.0
        except JobCancelledError as exc:
            with _JOBS_LOCK:
                rec = _JOBS.get(job_id)
                if rec is not None:
                    rec["status"] = "cancelled"
                    rec["finished_at"] = _utc_now_iso()
                    rec["error"] = str(exc)
                    rec["progress"]["stage"] = "cancelled"
        except Exception as exc:
            with _JOBS_LOCK:
                rec = _JOBS.get(job_id)
                if rec is not None:
                    rec["status"] = "failed"
                    rec["finished_at"] = _utc_now_iso()
                    rec["error"] = "{}: {}".format(type(exc).__name__, str(exc))
                    rec["progress"]["stage"] = "failed"

    _EXECUTOR.submit(_worker)
    return sanitize_json_value({"ok": True, "job": view})


def submit_custom_job(
    module_id: str,
    params_for_display: Dict[str, Any],
    worker_fn: Callable[[JobContext], Dict[str, Any]],
    *,
    project_id: Optional[str] = None,
    stage_label: str = "running",
) -> Dict[str, Any]:
    """Queue an async studio workflow job with live progress and cooperative cancellation."""
    job_id = str(uuid.uuid4())
    cancel_ev = threading.Event()
    safe_params = _redact_params(params_for_display or {})
    record = {
        "job_id": job_id,
        "module_id": str(module_id),
        "project_id": None if project_id is None else str(project_id),
        "status": "queued",
        "cancel_requested": False,
        "cancel_event": cancel_ev,
        "created_at": _utc_now_iso(),
        "started_at": None,
        "finished_at": None,
        "elapsed_s": None,
        "params": safe_params,
        "progress": {
            "stage": "queued",
            "iter": 0,
            "max_iter": 1,
            "pct": 0.0,
            "current_metric_label": None,
            "current_metric_val": None,
            "log_tail": ["Queued {}".format(module_id)],
        },
        "emitted_artifact_ids": [],
        "result": None,
        "error": None,
    }
    with _JOBS_LOCK:
        _evict_jobs_locked()
        _JOBS[job_id] = record
        view = _public_job_view(record)

    ctx = JobContext(job_id, cancel_ev)

    def _worker() -> None:
        with _JOBS_LOCK:
            rec = _JOBS.get(job_id)
            if rec is None:
                return
            if cancel_ev.is_set() or rec["status"] == "cancelled":
                rec["status"] = "cancelled"
                if rec["finished_at"] is None:
                    rec["finished_at"] = _utc_now_iso()
                return
            rec["status"] = "running"
            rec["started_at"] = _utc_now_iso()
            rec["progress"]["stage"] = stage_label
            rec["progress"]["pct"] = 5.0
        t0 = time.perf_counter()
        try:
            ctx.check_cancelled()
            with _COMPUTE_LOCK:
                ctx.check_cancelled()
                payload = worker_fn(ctx)
            ctx.check_cancelled()
            elapsed_s = round(time.perf_counter() - t0, 3)
            result = sanitize_json_value({
                "module_id": str(module_id),
                "project_id": project_id,
                "status": "ok",
                "elapsed_s": elapsed_s,
                "params": safe_params,
                **(payload if isinstance(payload, dict) else {"data": payload}),
            })
            result = redact_secrets(result)
            with _JOBS_LOCK:
                rec = _JOBS.get(job_id)
                if rec is not None:
                    if cancel_ev.is_set():
                        rec["status"] = "cancelled"
                        rec["finished_at"] = _utc_now_iso()
                        rec["elapsed_s"] = elapsed_s
                        rec["progress"]["stage"] = "cancelled"
                    else:
                        rec["status"] = "succeeded"
                        rec["finished_at"] = _utc_now_iso()
                        rec["elapsed_s"] = elapsed_s
                        rec["result"] = result
                        rec["progress"]["stage"] = "succeeded"
                        rec["progress"]["pct"] = 100.0
        except JobCancelledError as exc:
            with _JOBS_LOCK:
                rec = _JOBS.get(job_id)
                if rec is not None:
                    rec["status"] = "cancelled"
                    rec["finished_at"] = _utc_now_iso()
                    rec["elapsed_s"] = round(time.perf_counter() - t0, 3)
                    rec["error"] = str(exc)
                    rec["progress"]["stage"] = "cancelled"
        except Exception as exc:
            with _JOBS_LOCK:
                rec = _JOBS.get(job_id)
                if rec is not None:
                    rec["status"] = "failed"
                    rec["finished_at"] = _utc_now_iso()
                    rec["elapsed_s"] = round(time.perf_counter() - t0, 3)
                    rec["error"] = "{}: {}".format(type(exc).__name__, str(exc))
                    rec["progress"]["stage"] = "failed"

    _EXECUTOR.submit(_worker)
    return sanitize_json_value({"ok": True, "job": view})


def cancel_job(job_id: str) -> Tuple[Dict[str, Any], int]:
    """Request cooperative cancellation of a queued or running job."""
    with _JOBS_LOCK:
        rec = _JOBS.get(job_id)
        if rec is None:
            raise JobNotFoundError("Unknown job_id: {}".format(job_id))
        status = rec["status"]
        if status == "queued":
            rec["cancel_requested"] = True
            rec["cancel_event"].set()
            rec["status"] = "cancelled"
            rec["finished_at"] = _utc_now_iso()
            rec["progress"]["stage"] = "cancelled"
            view = _public_job_view(rec)
            return sanitize_json_value({"ok": True, "job": view}), 200
        if status == "running":
            rec["cancel_requested"] = True
            rec["cancel_event"].set()
            view = _public_job_view(rec)
            return sanitize_json_value({"ok": True, "job": view}), 202
        raise ConflictError(
            "Cannot cancel job {} in terminal state {!r}.".format(job_id, status)
        )


def has_active_jobs_for_project(project_id: str) -> bool:
    """Return True if any queued or running job belongs to ``project_id``."""
    with _JOBS_LOCK:
        for rec in _JOBS.values():
            if rec.get("project_id") == project_id and rec.get("status") in ("queued", "running"):
                return True
    return False


def list_jobs() -> Dict[str, Any]:
    """Return recent jobs (newest first) without touching _COMPUTE_LOCK."""
    with _JOBS_LOCK:
        items = [_public_job_view(j) for j in reversed(list(_JOBS.values()))]
    return sanitize_json_value({"ok": True, "jobs": items})


def get_job(job_id: str) -> Dict[str, Any]:
    """Return a single job record by ID without touching _COMPUTE_LOCK."""
    with _JOBS_LOCK:
        rec = _JOBS.get(job_id)
        if rec is None:
            raise JobNotFoundError("Unknown job_id: {}".format(job_id))
        view = _public_job_view(rec)
    return sanitize_json_value({"ok": True, "job": view})
