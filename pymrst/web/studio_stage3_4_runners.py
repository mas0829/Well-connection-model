# -*- coding: utf-8 -*-
"""Stage 3 & Stage 4 real-model closed-loop Studio runners."""

from __future__ import absolute_import

import matplotlib
matplotlib.use("Agg")

from pathlib import Path
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
from urllib.parse import urlparse

import numpy as np

from pymrst.ad.adjoint import SimulationSetup
from pymrst.ad.oilwater import TwoPhaseOilWaterModel
from pymrst.ad.operators import setup_operators_tpfa
from pymrst.ad.solver import simulate_schedule_ad
from pymrst.opt.assimilation import MemberParameterTransform, WellObservationSpec
from pymrst.opt.clrm import ClosedLoopConfig, run_closed_loop_mpc
from pymrst.opt.controls import InjectorRateControlSpec
from pymrst.opt.diagnostics import diagnose_interwell_channels
from pymrst.opt.enopt import solve_enopt
from pymrst.opt.ensemble import (
    GeologicalEnsemble,
    _apply_member_to_setup,
    _apply_member_wi_to_schedule,
    build_egg_3d_gpsnet_ensemble,
    build_perturbed_gpsnet_ensemble,
    build_real_3d_gpsnet_ensemble,
    evaluate_ensemble,
    make_ensemble_adjoint_alm_eval,
    make_ensemble_adjoint_ks_eval,
    select_representative_realizations,
)
from pymrst.opt.fast_oilwater import FastOilWaterAdapter, fast_simulate_schedule_ad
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
    apply_well_conversions,
    make_wct_conversion_logic,
    optimize_interventions_and_controls,
    screen_and_optimize_conversions,
)
from pymrst.opt.llm_advisor import (
    build_diagnosis_packet,
    detect_residual_anomalies,
    query_llm_advisor,
)
from pymrst.opt.objectives import (
    make_reactive_wcut_control_logic,
    npv_ow,
)
from pymrst.opt.optimizers import (
    solve_alm_projected_lbfgs,
    solve_ks_slsqp,
    unit_box_bfgs,
)
from pymrst.opt.risk import cvar_lower, project_controls_feasible
from pymrst.torch_physics.hybrid_bridge import (
    TORCH_AVAILABLE,
    export_hybrid_mlp_weights,
    load_hybrid_weights_npz,
    reconstruct_smooth_mlp,
    save_hybrid_weights_npz,
)
from pymrst.units import barsa, day, gravity_context
from pymrst.web.projects_service import (
    get_project_dir,
    load_artifact_payload,
    save_artifact,
)
from pymrst.web.runners import (
    DEFAULT_EGG_DECK,
    EGG_CAL_PARAMS_CSV,
    JobContext,
    _build_waterflood_evaluators,
    _compute_field_series,
    submit_custom_job,
)
from pymrst.web.safety import (
    InputValidationError,
    JobCancelledError,
    parse_bool_param,
    parse_choice_param,
    parse_float_param,
    parse_int_param,
    redact_secrets,
    safe_resolve_under,
    sanitize_json_value,
)
from pymrst.web.studio_runners import _resolve_net_from_artifact

DAY_S = float(day)


# ---------------------------------------------------------------------------
# Stage 3A: Economics, Rate Control Matrix & WCT Redline Optimization
# ---------------------------------------------------------------------------

def run_stage3_optimize_controls_api(
    project_id: str,
    body: Dict[str, Any],
    workspaces_root: Optional[Union[str, Path]] = None,
) -> Tuple[Dict[str, Any], int]:
    get_project_dir(project_id, workspaces_root=workspaces_root)
    net_aid = str(body.get("net_artifact_id") or "").strip()
    if not net_aid:
        raise InputValidationError(
            "net_artifact_id is required.",
            error_fields=[{"field": "net_artifact_id", "reason": "请先在 Stage 1/2 准备网络模型"}],
        )

    econ = body.get("economics") or {}
    oil_price = parse_float_param(econ.get("oil_price", 126.0), "oil_price", min_val=0.0)
    water_prod_cost = parse_float_param(econ.get("water_prod_cost", 19.0), "water_prod_cost", min_val=0.0)
    water_inj_cost = parse_float_param(econ.get("water_inj_cost", 6.0), "water_inj_cost", min_val=0.0)
    discount_factor = parse_float_param(econ.get("discount_factor", 0.10), "discount_factor", min_val=0.0, max_val=0.5)

    ctrl = body.get("control_spec") or {}
    n_ctrl_periods = parse_int_param(ctrl.get("n_ctrl_periods", 4), "n_ctrl_periods", min_val=1, max_val=24)
    total_inj_max_m3d = ctrl.get("total_inj_max")
    total_inj_eq = parse_bool_param(ctrl.get("total_inj_eq", False), "total_inj_eq")
    ramp_max_m3d = ctrl.get("ramp_max")
    bhp_limit_bar = parse_float_param(ctrl.get("bhp_limit", 450.0), "bhp_limit", min_val=1.0, max_val=2000.0)

    wcut_raw = body.get("wcut") or {}
    wcut_max = parse_float_param(wcut_raw.get("wcut_max", 0.85), "wcut_max", min_val=0.2, max_val=0.99)
    early_window_days = parse_float_param(wcut_raw.get("early_window_days", 240.0), "early_window_days", min_val=1.0)
    smooth_weight = parse_float_param(wcut_raw.get("smooth_weight", 1e-4), "smooth_weight", min_val=0.0)

    solver_raw = body.get("solver") or {}
    method = parse_choice_param(
        str(solver_raw.get("method", "compare_policies")),
        "solver.method",
        ("ks_slsqp", "alm_bfgs", "unconstrained_bfgs", "reactive_shutin", "compare_policies"),
    )
    max_it = parse_int_param(solver_raw.get("max_it", 8), "solver.max_it", min_val=1, max_val=120)
    enable_shutin = parse_bool_param(solver_raw.get("enable_reactive_shutin", False), "enable_reactive_shutin")
    validate_on_3d = parse_bool_param(body.get("validate_on_3d", False), "validate_on_3d")
    is_async = parse_bool_param(body.get("async", False), "async")

    gpsnet, setup, coords, net_payload = _resolve_net_from_artifact(project_id, net_aid, workspaces_root=workspaces_root)
    sched = setup.schedule
    first_W = sched.control[0].W or []
    n_steps = int(sched.step.val.size)
    if n_ctrl_periods > n_steps:
        n_ctrl_periods = n_steps

    inj_all = [i for i, w in enumerate(first_W) if int(w.sign) > 0]
    if ctrl.get("injector_indices"):
        inj_idx = [parse_int_param(i, "injector_indices[]", min_val=0, max_val=len(first_W) - 1) for i in ctrl["injector_indices"]]
    else:
        inj_idx = inj_all

    # Build per-injector bounds in SI m3/s
    per_inj_bounds = ctrl.get("rate_bounds_per_inj")
    if isinstance(per_inj_bounds, list) and len(per_inj_bounds) == len(inj_idx):
        lo_arr: List[float] = []
        hi_arr: List[float] = []
        for idx_b, pair in enumerate(per_inj_bounds):
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                raise InputValidationError("rate_bounds_per_inj[{}] must be [q_min, q_max].".format(idx_b))
            lo = parse_float_param(pair[0], "q_min", min_val=0.0)
            hi = parse_float_param(pair[1], "q_max", min_val=0.0)
            if lo >= hi:
                raise InputValidationError(
                    "Injector {} q_min ({}) must be < q_max ({}).".format(idx_b, lo, hi),
                    error_fields=[{"field": "rate_bounds", "reason": "注水下限必须小于上限"}],
                )
            lo_arr.append(lo / DAY_S)
            hi_arr.append(hi / DAY_S)
        rate_bounds_use: Any = (np.asarray(lo_arr, dtype=np.float64), np.asarray(hi_arr, dtype=np.float64))
    else:
        q_lo = parse_float_param(ctrl.get("q_min", 0.0), "q_min", min_val=0.0)
        q_hi_def = max([float(first_W[i].val) * DAY_S * 2.0 for i in inj_idx] + [120.0])
        q_hi = parse_float_param(ctrl.get("q_max", q_hi_def), "q_max", min_val=1.0)
        if q_lo >= q_hi:
            raise InputValidationError("q_min must be < q_max.", error_fields=[{"field": "q_min", "reason": "注水下限须小于上限"}])
        rate_bounds_use = (q_lo / DAY_S, q_hi / DAY_S)

    total_inj_max_si = None
    if total_inj_max_m3d not in (None, ""):
        total_inj_max_si = parse_float_param(total_inj_max_m3d, "total_inj_max", min_val=1.0) / DAY_S

    ramp_max_si = None
    if ramp_max_m3d not in (None, ""):
        ramp_max_si = parse_float_param(ramp_max_m3d, "ramp_max", min_val=0.1) / DAY_S

    spec = InjectorRateControlSpec(
        sched,
        n_ctrl_periods=n_ctrl_periods,
        injector_indices=inj_idx,
        rate_bounds=rate_bounds_use,
        total_inj_max=total_inj_max_si,
        total_inj_eq=total_inj_eq,
        ramp_max=ramp_max_si,
        bhp_limit=bhp_limit_bar * float(barsa),
    )
    if spec.total_inj_max is not None and float(np.sum(spec.q_lo)) > spec.total_inj_max + 1e-12:
        raise InputValidationError(
            "Sum of injector lower bounds exceeds total_inj_max.",
            error_fields=[{"field": "total_inj_max", "reason": "总注水上限小于各井下限之和"}],
        )

    # Warm-start u0 (optional matrix in m3/d)
    u0_raw = body.get("u0")
    if isinstance(u0_raw, list) and len(u0_raw) == spec.dim:
        u0 = np.clip(np.asarray(u0_raw, dtype=np.float64), 0.0, 1.0)
    elif isinstance(body.get("rate_matrix_m3d"), list):
        mat = np.asarray(body["rate_matrix_m3d"], dtype=np.float64)
        if mat.shape == (spec.n_ctrl, spec.n_inj):
            u0 = np.clip((mat / DAY_S - spec.q_lo[None, :]) / np.maximum(spec.q_span[None, :], 1e-12), 0.0, 1.0).ravel()
        else:
            u0 = np.full(spec.dim, 0.5, dtype=np.float64)
    else:
        u0 = np.full(spec.dim, 0.5, dtype=np.float64)
    u0 = project_controls_feasible(u0, spec)

    def _exec(ctx: Optional[JobContext]) -> Dict[str, Any]:
        adapter = FastOilWaterAdapter(setup.model)
        obj_scale = 1.0e6
        logic_factory = (lambda: make_reactive_wcut_control_logic(wcut_lim=float(wcut_max))) if enable_shutin else None
        evals = _build_waterflood_evaluators(
            setup,
            spec,
            wcut_max=wcut_max,
            early_days=early_window_days,
            oil_price=oil_price,
            water_prod_cost=water_prod_cost,
            water_inj_cost=water_inj_cost,
            discount_factor=discount_factor,
            smooth_weight=smooth_weight,
            obj_scale=obj_scale,
            adapter=adapter,
            control_logic_factory=logic_factory,
        )
        eff_early = evals["effective_early_days"]
        lin_eq, lin_ineq = spec.linear_constraints()

        def _wrapped_ks(u: np.ndarray) -> Dict[str, Any]:
            if ctx is not None:
                ctx.check_cancelled()
            return evals["eval_ks"](u)

        def _wrapped_alm(u: np.ndarray, mu: np.ndarray, rho: float) -> Dict[str, Any]:
            if ctx is not None:
                ctx.check_cancelled()
            return evals["eval_alm"](u, mu, rho)

        cases: List[Tuple[str, Dict[str, Any]]] = []
        with gravity_context("reset", "on"):
            sc_uni = spec.schedule_from_u(u0)
            _, st_uni, _ = fast_simulate_schedule_ad(setup.state0, setup.model, sc_uni, adapter=adapter)
            ser_uni = _compute_field_series(
                st_uni, sc_uni, oil_price=oil_price, water_prod_cost=water_prod_cost,
                water_inj_cost=water_inj_cost, discount_factor=discount_factor, early_window_days=eff_early,
            )
            cases.append(("基准/初始配注", {"series": ser_uni, "u": u0, "feasible": ser_uni["max_fwct_early"] <= wcut_max + 1e-3, "history": []}))

            if method in ("reactive_shutin", "compare_policies"):
                lg_r = make_reactive_wcut_control_logic(wcut_lim=float(wcut_max))
                _, st_r, rep_r = fast_simulate_schedule_ad(setup.state0, setup.model, sc_uni, adapter=adapter, control_logic=lg_r)
                eff_r = rep_r.get("EffectiveSchedule", sc_uni)
                ser_r = _compute_field_series(
                    st_r, eff_r, oil_price=oil_price, water_prod_cost=water_prod_cost,
                    water_inj_cost=water_inj_cost, discount_factor=discount_factor, early_window_days=eff_early,
                )
                cases.append(("高含水反应关井", {"series": ser_r, "u": u0, "feasible": ser_r["max_fwct_early"] <= wcut_max + 1e-3, "history": []}))

            if method in ("unconstrained_bfgs", "compare_policies"):
                if ctx is not None:
                    ctx.update_progress(stage="unconstrained_bfgs", pct=30.0)
                def _fg(uv: np.ndarray) -> Tuple[float, np.ndarray]:
                    ev = _wrapped_ks(uv)
                    return float(ev["obj"]) / obj_scale, np.asarray(ev["grad_obj"], dtype=np.float64) / obj_scale
                _, u_bf, h_bf = unit_box_bfgs(u0, _fg, maximize=True, lin_eq=lin_eq, lin_ineq=lin_ineq, max_it=max_it)
                sc_bf = spec.schedule_from_u(u_bf)
                _, st_bf, rp_bf = fast_simulate_schedule_ad(setup.state0, setup.model, sc_bf, adapter=adapter, control_logic=logic_factory() if logic_factory else None)
                ser_bf = _compute_field_series(
                    st_bf, rp_bf.get("EffectiveSchedule", sc_bf), oil_price=oil_price, water_prod_cost=water_prod_cost,
                    water_inj_cost=water_inj_cost, discount_factor=discount_factor, early_window_days=eff_early,
                )
                cases.append(("无红线 BFGS", {"series": ser_bf, "u": u_bf, "feasible": ser_bf["max_fwct_early"] <= wcut_max + 1e-3, "history": [float(v) * obj_scale / 1e6 for v in h_bf.get("val", [])]}))

            if method in ("alm_bfgs", "compare_policies"):
                if ctx is not None:
                    ctx.update_progress(stage="alm_bfgs", pct=55.0)
                res_alm = solve_alm_projected_lbfgs(u0, _wrapped_alm, lin_eq=lin_eq, lin_ineq=lin_ineq, rho0=10.0, max_outer=3, inner_max_it=max(3, max_it), viol_tol=5e-3)
                u_alm = np.asarray(res_alm["u_opt"], dtype=np.float64)
                sc_alm = spec.schedule_from_u(u_alm)
                _, st_alm, rp_alm = fast_simulate_schedule_ad(setup.state0, setup.model, sc_alm, adapter=adapter, control_logic=logic_factory() if logic_factory else None)
                ser_alm = _compute_field_series(
                    st_alm, rp_alm.get("EffectiveSchedule", sc_alm), oil_price=oil_price, water_prod_cost=water_prod_cost,
                    water_inj_cost=water_inj_cost, discount_factor=discount_factor, early_window_days=eff_early,
                )
                cases.append(("ALM+L-BFGS", {"series": ser_alm, "u": u_alm, "feasible": bool(res_alm.get("feasible", False)), "history": [float(h.get("obj", 0.0)) / 1e6 for h in res_alm.get("history", [])]}))

            if method in ("ks_slsqp", "compare_policies"):
                if ctx is not None:
                    ctx.update_progress(stage="ks_slsqp", pct=80.0)
                res_ks = solve_ks_slsqp(u0, _wrapped_ks, lin_eq=lin_eq, lin_ineq=lin_ineq, max_it=max_it, obj_scale=obj_scale, viol_tol=5e-3)
                u_ks = np.asarray(res_ks["u_opt"], dtype=np.float64)
                sc_ks = spec.schedule_from_u(u_ks)
                _, st_ks, rp_ks = fast_simulate_schedule_ad(setup.state0, setup.model, sc_ks, adapter=adapter, control_logic=logic_factory() if logic_factory else None)
                ser_ks = _compute_field_series(
                    st_ks, rp_ks.get("EffectiveSchedule", sc_ks), oil_price=oil_price, water_prod_cost=water_prod_cost,
                    water_inj_cost=water_inj_cost, discount_factor=discount_factor, early_window_days=eff_early,
                )
                cases.append(("KS+SLSQP", {"series": ser_ks, "u": u_ks, "feasible": bool(res_ks.get("feasible", False)), "history": [float(h.get("obj", 0.0)) / 1e6 for h in res_ks.get("history", [])]}))

            # Interwell channeling sensitivity ranking on best policy
            best_name, best_case = max(cases[1:] if len(cases) > 1 else cases, key=lambda it: float(it[1]["series"]["npv_disc_usd"] if "npv_disc_usd" in it[1]["series"] else it[1]["series"]["npv_musd"]))
            best_sched = spec.schedule_from_u(best_case["u"])
            _, best_states, _ = fast_simulate_schedule_ad(setup.state0, setup.model, best_sched, adapter=adapter)
            diag = diagnose_interwell_channels(
                setup.state0, best_states, setup.model, best_sched, gpsnet,
                oil_price=oil_price, water_prod_cost=water_prod_cost, water_inj_cost=water_inj_cost, discount_factor=discount_factor,
            )

            validation_3d = None
            if validate_on_3d and net_payload.get("deck_artifact_id"):
                deck_pl = load_artifact_payload(project_id, net_payload["deck_artifact_id"], workspaces_root=workspaces_root)
                setup_3d: SimulationSetup = deck_pl["setup"]
                sc_3d_opt = spec.apply_to_3d_schedule(best_case["u"], setup_3d.schedule)
                _, st_3d, rep_3d = simulate_schedule_ad(setup_3d.state0, setup_3d.model, sc_3d_opt)
                ser_3d = _compute_field_series(
                    st_3d, rep_3d.get("EffectiveSchedule", sc_3d_opt), oil_price=oil_price, water_prod_cost=water_prod_cost,
                    water_inj_cost=water_inj_cost, discount_factor=discount_factor, early_window_days=eff_early,
                )
                validation_3d = {
                    "npv_3d_musd": round(ser_3d["npv_musd"], 3),
                    "npv_surr_musd": round(best_case["series"]["npv_musd"], 3),
                    "gap_musd": round(abs(best_case["series"]["npv_musd"] - ser_3d["npv_musd"]), 3),
                    "max_fwct_early_3d": round(ser_3d["max_fwct_early"], 4),
                    "fopr_3d": ser_3d["fopr"],
                }

        rates_m3d = np.round(spec.rates_from_u(best_case["u"]) * DAY_S, 2)
        inj_names = [str(first_W[i].name) for i in inj_idx]
        policy_rows = [
            {
                "policy": cname,
                "npv_musd": round(cinfo["series"]["npv_musd"], 3),
                "cum_oil_m3": round(cinfo["series"]["cum_oil_m3"], 1),
                "cum_water_m3": round(cinfo["series"]["cum_water_prod_m3"], 1),
                "max_fwct_early": round(cinfo["series"]["max_fwct_early"], 4),
                "feasible": bool(cinfo["feasible"]),
                "n_shutins": len(cinfo["series"]["shut_in_events"]),
            }
            for cname, cinfo in cases
        ]
        ch_ranked = [
            {
                "edge_id": row.get("edge_id"),
                "label": row.get("label"),
                "dNPV_dlnT_MUSD": round(float(row.get("dNPV_dlnT", 0.0)) / 1e6, 4),
                "cum_water_m3": round(float(row.get("cum_water_m3", 0.0)), 1),
                "role": row.get("role", ""),
            }
            for row in (diag.get("table_ranked") or [])
        ]

        art_meta = save_artifact(
            project_id,
            stage=3,
            kind="opt_schedule",
            parent_ids=[net_aid],
            summary_meta={
                "best_policy": best_name,
                "best_npv_musd": round(best_case["series"]["npv_musd"], 3),
                "baseline_npv_musd": round(cases[0][1]["series"]["npv_musd"], 3),
                "max_fwct_early": round(best_case["series"]["max_fwct_early"], 4),
                "validation_3d": validation_3d,
            },
            payload_obj={
                "spec": spec,
                "u_opt": best_case["u"],
                "opt_schedule": best_sched,
                "opt_states": best_states,
                "channeling_ranked": ch_ranked,
                "net_artifact_id": net_aid,
                "deck_artifact_id": net_payload.get("deck_artifact_id"),
                "economics": {
                    "oil_price": oil_price,
                    "water_prod_cost": water_prod_cost,
                    "water_inj_cost": water_inj_cost,
                    "discount_factor": discount_factor,
                    "early_window_days": eff_early,
                },
            },
            workspaces_root=workspaces_root,
        )
        if ctx is not None:
            ctx.emit_artifact(art_meta["artifact_id"])

        return sanitize_json_value({
            "ok": True,
            "opt_sched_artifact_id": art_meta["artifact_id"],
            "artifact": art_meta,
            "best_policy": best_name,
            "inj_names": inj_names,
            "schedule_matrix": rates_m3d.tolist(),
            "policy_comparison_table": policy_rows,
            "shut_in_events": best_case["series"]["shut_in_events"],
            "channeling_table": ch_ranked,
            "validation_3d": validation_3d,
            "charts": {
                "fopr": {
                    "x": cases[0][1]["series"]["t_days"],
                    "traces": [{"name": cn, "y": ci["series"]["fopr"]} for cn, ci in cases],
                    "x_label": "Time [days]",
                },
                "fwct": {
                    "x": cases[0][1]["series"]["t_days"],
                    "traces": [{"name": cn, "y": ci["series"]["fwct"]} for cn, ci in cases],
                    "threshold": wcut_max,
                    "x_label": "Time [days]",
                },
            },
        })

    if is_async:
        resp = submit_custom_job(
            "studio_stage3_optimize_controls",
            {"net_artifact_id": net_aid, "method": method, "n_ctrl_periods": n_ctrl_periods},
            _exec,
            project_id=project_id,
            stage_label="stage3_optimize",
        )
        return resp, 202
    return _exec(None), 200


# ---------------------------------------------------------------------------
# Stage 3B: Time-Varying T(t)/WI(t) Interventions & Well Conversions
# ---------------------------------------------------------------------------

def run_stage3_optimize_interventions_api(
    project_id: str,
    body: Dict[str, Any],
    workspaces_root: Optional[Union[str, Path]] = None,
) -> Tuple[Dict[str, Any], int]:
    get_project_dir(project_id, workspaces_root=workspaces_root)
    net_aid = str(body.get("net_artifact_id") or "").strip()
    if not net_aid:
        raise InputValidationError("net_artifact_id is required.")

    gpsnet, setup, _coords, net_payload = _resolve_net_from_artifact(project_id, net_aid, workspaces_root=workspaces_root)
    sched = setup.schedule
    first_W = sched.control[0].W or []
    nw = len(first_W)
    n_steps = int(sched.step.val.size)
    n_edges = int(gpsnet.graph.num_edges)

    econ_raw = body.get("economics") or {}
    econ = InterventionEconomics(
        oil_price=parse_float_param(econ_raw.get("oil_price", 126.0), "oil_price", min_val=0.0),
        water_prod_cost=parse_float_param(econ_raw.get("water_prod_cost", 19.0), "water_prod_cost", min_val=0.0),
        water_inj_cost=parse_float_param(econ_raw.get("water_inj_cost", 6.0), "water_inj_cost", min_val=0.0),
        discount_factor=parse_float_param(econ_raw.get("discount_factor", 0.10), "discount_factor", min_val=0.0, max_val=0.5),
        gel_cost_per_edge=parse_float_param(econ_raw.get("gel_cost_per_edge", 250000.0), "gel_cost_per_edge", min_val=0.0),
        acid_cost_per_well=parse_float_param(econ_raw.get("acid_cost_per_well", 150000.0), "acid_cost_per_well", min_val=0.0),
        conversion_cost_per_well=parse_float_param(econ_raw.get("conversion_cost_per_well", 400000.0), "conversion_cost_per_well", min_val=0.0),
    )

    sp_raw = body.get("spec") or {}
    opt_rates = parse_bool_param(sp_raw.get("optimize_rates", True), "optimize_rates")
    opt_T = parse_bool_param(sp_raw.get("optimize_T", True), "optimize_T")
    opt_WI = parse_bool_param(sp_raw.get("optimize_WI", True), "optimize_WI")
    if not (opt_rates or opt_T or opt_WI):
        raise InputValidationError(
            "At least one of optimize_rates, optimize_T, optimize_WI must be enabled.",
            error_fields=[{"field": "optimize_rates", "reason": "至少勾选一种调控或措施优化变量"}],
        )

    trans_edges = [parse_int_param(i, "trans_edge_indices[]", min_val=0, max_val=max(0, n_edges - 1)) for i in (sp_raw.get("trans_edge_indices") or list(range(min(3, n_edges))))] if opt_T else ()
    prod_idxs = [i for i, w in enumerate(first_W) if int(w.sign) < 0]
    wi_wells = [parse_int_param(i, "wi_well_indices[]", min_val=0, max_val=nw - 1) for i in (sp_raw.get("wi_well_indices") or prod_idxs[:2])] if opt_WI else ()

    conv_raw = body.get("conversion") or {}
    conv_mode = parse_choice_param(str(conv_raw.get("mode", "none")), "conversion.mode", ("none", "explicit", "screen_candidates", "wct_reactive"))
    wcut_max = parse_float_param(body.get("wcut_max", 0.85), "wcut_max", min_val=0.2, max_val=0.99)
    early_days = parse_float_param(body.get("early_window_days", 240.0), "early_window_days", min_val=1.0)
    max_iter = parse_int_param(body.get("max_iter", 5), "max_iter", min_val=1, max_val=60)
    n_rate_periods = parse_int_param(sp_raw.get("n_rate_periods", 4), "n_rate_periods", min_val=1, max_val=12)

    if conv_mode == "explicit":
        c_well = parse_int_param(conv_raw.get("convert_well_idx", prod_idxs[0] if prod_idxs else 0), "convert_well_idx", min_val=0, max_val=nw - 1)
        if int(first_W[c_well].sign) >= 0:
            raise InputValidationError(
                "Well {} ({}) must be a producer for explicit conversion.".format(c_well, first_W[c_well].name),
                error_fields=[{"field": "convert_well_idx", "reason": "必须选择采油井进行转注"}],
            )
        if len(prod_idxs) < 2:
            raise InputValidationError("Must retain at least 1 active producer after conversion.")
        wi_wells = [w for w in wi_wells if w != c_well]

    total_inj_max_si = None
    if sp_raw.get("total_inj_max") not in (None, ""):
        total_inj_max_si = parse_float_param(sp_raw["total_inj_max"], "total_inj_max", min_val=1.0) / DAY_S

    st1 = max(1, n_steps // 3)
    st2 = max(st1 + 1, (2 * n_steps) // 3)
    stage_ranges = (list(range(st1, st2)), list(range(st2, n_steps))) if n_steps >= 3 else (list(range(max(1, n_steps - 1), n_steps)),)

    def _exec(ctx: Optional[JobContext]) -> Dict[str, Any]:
        with gravity_context("reset", "on"):
            spec_base = TimeVaryingInterventionSpec(
                sched, conversion_events=(), optimize_rates=True, n_rate_periods=min(n_rate_periods, n_steps),
                total_inj_max=total_inj_max_si, trans_edge_indices=(), edge_face_ix=gpsnet.graph.face_ix,
                wi_well_indices=(), nf=setup.model.operators.nf,
            )
            res_base = optimize_interventions_and_controls(
                setup.model, setup.state0, spec_base, economics=econ,
                wcut_max=wcut_max, early_window_days=early_days, max_iter=max(2, max_iter // 2), obj_scale=1.0e6,
            )

            scr_rows = []
            if conv_mode == "screen_candidates":
                c_step = max(1, n_steps // 2)
                cands = [()] + [
                    (WellConversionEvent(well_idx=pi, convert_step=c_step, rate_m3s=50.0 / DAY_S, bhp_limit=440.0 * barsa),)
                    for pi in prod_idxs[:2]
                ]
                scr = screen_and_optimize_conversions(
                    setup.model, setup.state0, sched, cands,
                    spec_kwargs={
                        "optimize_rates": opt_rates,
                        "n_rate_periods": min(n_rate_periods, n_steps),
                        "total_inj_max": total_inj_max_si,
                        "trans_edge_indices": trans_edges,
                        "edge_face_ix": gpsnet.graph.face_ix,
                        "trans_stage_steps": stage_ranges if opt_T and trans_edges else (),
                        "wi_well_indices": (),
                        "nf": setup.model.operators.nf,
                    },
                    economics=econ, wcut_max=wcut_max, early_window_days=early_days, max_iter=max_iter, obj_scale=1.0e6,
                )
                res_full = scr["best"]["result"]
                for ci in scr.get("candidates", []):
                    evs = ci.get("conversion_events", [])
                    scr_rows.append({
                        "candidate_id": int(ci.get("candidate_id", 0)),
                        "label": first_W[evs[0].well_idx].name if evs else "无转注",
                        "net_npv_musd": round(float(ci.get("net_npv_disc", 0.0)) / 1e6, 3),
                    })
            else:
                conv_events: Any = ()
                logic_factory = None
                if conv_mode == "explicit":
                    c_well = int(conv_raw.get("convert_well_idx", prod_idxs[0]))
                    c_step = parse_int_param(conv_raw.get("convert_step", max(1, n_steps // 2)), "convert_step", min_val=1, max_val=max(1, n_steps - 1))
                    c_rate = parse_float_param(conv_raw.get("rate_m3d", 50.0), "rate_m3d", min_val=0.0) / DAY_S
                    conv_events = (WellConversionEvent(well_idx=c_well, convert_step=c_step, rate_m3s=c_rate, bhp_limit=440.0 * barsa),)
                elif conv_mode == "wct_reactive":
                    logic_factory = lambda: make_wct_conversion_logic(
                        wct_threshold=wcut_max, convert_rate_m3s=50.0 / DAY_S, min_conversion_day=30.0, max_conversions=1,
                    )

                spec_full = TimeVaryingInterventionSpec(
                    sched, conversion_events=conv_events, optimize_rates=opt_rates, n_rate_periods=min(n_rate_periods, n_steps),
                    total_inj_max=total_inj_max_si,
                    trans_edge_indices=trans_edges, edge_face_ix=gpsnet.graph.face_ix,
                    trans_stage_steps=stage_ranges if opt_T and trans_edges else (),
                    wi_well_indices=wi_wells,
                    wi_stage_steps=stage_ranges if opt_WI and wi_wells else (),
                    nf=setup.model.operators.nf,
                )
                res_full = optimize_interventions_and_controls(
                    setup.model, setup.state0, spec_full, economics=econ,
                    wcut_max=wcut_max, early_window_days=early_days, max_iter=max_iter, obj_scale=1.0e6,
                    control_logic_factory=logic_factory,
                )

        m_b = res_base["metrics"]
        m_f = res_full["metrics"]
        capex_bd = {
            "gross_npv_musd": round(float(res_full["gross_npv_disc"]) / 1e6, 3),
            "total_capex_musd": round(float(res_full["total_capex"]) / 1e6, 3),
            "net_npv_musd": round(float(res_full["net_npv_disc"]) / 1e6, 3),
            "base_net_npv_musd": round(float(res_base["net_npv_disc"]) / 1e6, 3),
        }

        art_meta = save_artifact(
            project_id,
            stage=3,
            kind="intv_result",
            parent_ids=[net_aid],
            summary_meta=capex_bd,
            payload_obj={"res_full": res_full, "net_artifact_id": net_aid},
            workspaces_root=workspaces_root,
        )
        if ctx is not None:
            ctx.emit_artifact(art_meta["artifact_id"])

        return sanitize_json_value({
            "ok": True,
            "intv_artifact_id": art_meta["artifact_id"],
            "artifact": art_meta,
            "capex_breakdown": capex_bd,
            "net_npv_disc": float(res_full["net_npv_disc"]),
            "gross_npv_disc": float(res_full["gross_npv_disc"]),
            "screening_table": scr_rows,
            "charts": {
                "fopr": {
                    "x": np.asarray(m_f["t_days"], dtype=np.float64).tolist(),
                    "traces": [
                        {"name": "仅控注对比基准", "y": np.asarray(m_b["FOPR"], dtype=np.float64).tolist(), "dashed": True},
                        {"name": "措施 + 转注协同优化", "y": np.asarray(m_f["FOPR"], dtype=np.float64).tolist()},
                    ],
                    "x_label": "Time [days]",
                },
                "fwct": {
                    "x": np.asarray(m_f["t_days"], dtype=np.float64).tolist(),
                    "traces": [
                        {"name": "仅控注基准 FWCT", "y": np.asarray(m_b["FWCT"], dtype=np.float64).tolist(), "dashed": True},
                        {"name": "联合优化 FWCT", "y": np.asarray(m_f["FWCT"], dtype=np.float64).tolist()},
                    ],
                    "threshold": wcut_max,
                    "x_label": "Time [days]",
                },
            },
        })

    if parse_bool_param(body.get("async", False), "async"):
        resp = submit_custom_job("studio_stage3_interventions", {"net_artifact_id": net_aid, "conv_mode": conv_mode}, _exec, project_id=project_id, stage_label="interventions")
        return resp, 202
    return _exec(None), 200


# ---------------------------------------------------------------------------
# Stage 4A: Geological Ensemble Builder & Robust Optimization
# ---------------------------------------------------------------------------

def build_stage4_ensemble_api(
    project_id: str,
    body: Dict[str, Any],
    workspaces_root: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    pdir = get_project_dir(project_id, workspaces_root=workspaces_root)
    net_aid = str(body.get("net_artifact_id") or "").strip()
    if not net_aid:
        raise InputValidationError("net_artifact_id is required.")

    mode = parse_choice_param(
        str(body.get("mode", "perturbed")),
        "mode",
        ("egg_3d_perm", "real_3d_perm", "perturbed", "cached_npz"),
    )
    allow_fallback = parse_bool_param(body.get("allow_fallback", False), "allow_fallback")
    n_train = parse_int_param(body.get("n_train", 4), "n_train", min_val=2, max_val=50)
    n_test = parse_int_param(body.get("n_test", 2), "n_test", min_val=1, max_val=80)
    cv_pv = parse_float_param(body.get("cv_pv", 0.20), "cv_pv", min_val=0.01, max_val=1.5)
    cv_wi = parse_float_param(body.get("cv_wi", 0.20), "cv_wi", min_val=0.01, max_val=1.5)
    cv_t = parse_float_param(body.get("cv_t", 0.35), "cv_t", min_val=0.01, max_val=1.5)
    seed = parse_int_param(body.get("seed", 123), "seed", min_val=0, max_val=999999)

    gpsnet, setup, _coords, net_payload = _resolve_net_from_artifact(project_id, net_aid, workspaces_root=workspaces_root)

    if mode == "real_3d_perm":
        perm_rels = body.get("perm_files") or []
        upload_dir = pdir / "uploads"
        perm_paths = [safe_resolve_under(upload_dir, str(pf), allowed_extensions=(".inc", ".grdecl", ".txt")) for pf in perm_rels]
        if len(perm_paths) == 0 and not allow_fallback:
            raise InputValidationError(
                "No real PERM realization files provided under uploads/ (and allow_fallback=false).",
                error_fields=[{"field": "perm_files", "reason": "未提供 PERM*.INC 实现文件（已禁止静默回退）"}],
            )
        deck_pl = load_artifact_payload(project_id, net_payload["deck_artifact_id"], workspaces_root=workspaces_root)
        ens = build_real_3d_gpsnet_ensemble(
            Path(deck_pl["entry_path"]),
            setup,
            gpsnet,
            perm_paths,
            n_train=n_train,
            n_test=n_test,
            seed=seed,
            allow_fallback=allow_fallback,
        )
    elif mode == "egg_3d_perm":
        if not DEFAULT_EGG_DECK.is_file() and not allow_fallback:
            raise InputValidationError(
                "DEFAULT_EGG_DECK not found on machine and allow_fallback=false.",
                error_fields=[{"field": "mode", "reason": "本地缺少 Egg 3D 模型路径"}],
            )
        ens = build_egg_3d_gpsnet_ensemble(
            DEFAULT_EGG_DECK, EGG_CAL_PARAMS_CSV, n_train=n_train, n_test=n_test, seed=seed
        )
    else:
        ens = build_perturbed_gpsnet_ensemble(
            setup, gpsnet, n_members=n_train + n_test, n_train=n_train, n_test=n_test,
            seed=seed, cv_pv=cv_pv, cv_wi=cv_wi, cv_t=cv_t,
        )

    art_meta = save_artifact(
        project_id,
        stage=4,
        kind="ensemble_set",
        parent_ids=[net_aid],
        summary_meta={
            "source": ens.source,
            "n_members": len(ens.members),
            "n_train": len(ens.train_indices),
            "n_test": len(ens.test_indices),
        },
        payload_obj={
            "ensemble": ens,
            "gpsnet": gpsnet,
            "net_artifact_id": net_aid,
        },
        workspaces_root=workspaces_root,
    )
    return sanitize_json_value({
        "ok": True,
        "ens_artifact_id": art_meta["artifact_id"],
        "artifact": art_meta,
        "source": ens.source,
        "n_members": len(ens.members),
        "train_indices": np.asarray(ens.train_indices).tolist(),
        "test_indices": np.asarray(ens.test_indices).tolist(),
    })


def run_stage4_robust_opt_api(
    project_id: str,
    body: Dict[str, Any],
    workspaces_root: Optional[Union[str, Path]] = None,
) -> Tuple[Dict[str, Any], int]:
    get_project_dir(project_id, workspaces_root=workspaces_root)
    ens_aid = str(body.get("ens_artifact_id") or "").strip()
    if not ens_aid:
        raise InputValidationError("ens_artifact_id is required.")

    method = parse_choice_param(str(body.get("method", "compare")), "method", ("adjoint_ks", "adjoint_alm", "enopt", "compare"))
    risk_raw = body.get("risk") or {}
    alpha = parse_float_param(risk_raw.get("alpha", 0.25), "risk.alpha", min_val=0.05, max_val=1.0)
    risk_aversion = parse_float_param(risk_raw.get("risk_aversion", 0.7), "risk.risk_aversion", min_val=0.0, max_val=1.0)
    wct_limit = parse_float_param(risk_raw.get("wct_limit", 0.85), "risk.wct_limit", min_val=0.2, max_val=0.99)
    max_it = parse_int_param(body.get("max_it", 4), "max_it", min_val=1, max_val=40)
    n_perturb = parse_int_param((body.get("enopt_cfg") or {}).get("n_perturbations", 6), "n_perturbations", min_val=2, max_val=32)

    ens_pl = load_artifact_payload(project_id, ens_aid, workspaces_root=workspaces_root)
    ens: GeologicalEnsemble = ens_pl["ensemble"]
    setup = ens.base_setup
    sched = setup.schedule
    first_W = sched.control[0].W or []
    inj_idx = [i for i, w in enumerate(first_W) if int(w.sign) > 0]
    n_ctrl = min(4, int(sched.step.val.size))
    rate_hi = max([float(first_W[i].val) * 2.0 for i in inj_idx] + [120.0 / DAY_S])
    spec = InjectorRateControlSpec(sched, n_ctrl_periods=n_ctrl, injector_indices=inj_idx, rate_bounds=(0.0, rate_hi))
    u0 = project_controls_feasible(np.full(spec.dim, 0.5, dtype=np.float64), spec)
    dts = np.asarray(sched.step.val, dtype=np.float64).ravel()
    t_days = np.cumsum(dts) / DAY_S
    early_days = min(240.0, float(t_days[-1]))
    early_steps = [int(i) for i in np.flatnonzero(t_days <= early_days + 1e-6)]
    if not early_steps:
        early_steps = list(range(dts.size))

    def _exec(ctx: Optional[JobContext]) -> Dict[str, Any]:
        runs = []
        lin_eq, lin_ineq = spec.linear_constraints()
        with gravity_context("reset", "on"):
            ev_nom = evaluate_ensemble(ens, spec, u0, wct_limit=wct_limit, early_steps=early_steps, early_days=early_days)
            runs.append(("标称初始方案", u0, ev_nom))

            if method in ("adjoint_ks", "compare"):
                ks_ev = make_ensemble_adjoint_ks_eval(ens, spec, alpha=alpha, risk_aversion=risk_aversion, wct_limit=wct_limit, early_steps=early_steps, obj_scale=1.0e6)
                res_k = solve_ks_slsqp(u0, ks_ev, lin_eq=lin_eq, lin_ineq=lin_ineq, max_it=max_it, obj_scale=1.0e6, viol_tol=5e-3)
                ev_k = evaluate_ensemble(ens, spec, res_k["u_opt"], wct_limit=wct_limit, early_steps=early_steps, early_days=early_days)
                runs.append(("集成伴随 CVaR", res_k["u_opt"], ev_k))

            if method in ("enopt", "compare"):
                res_e = solve_enopt(u0, spec=spec, ensemble=ens, alpha=alpha, risk_aversion=risk_aversion, wct_limit=wct_limit, early_steps=early_steps, n_perturbations=n_perturb, max_it=max_it, obj_scale=1.0e6, seed=123)
                ev_e = evaluate_ensemble(ens, spec, res_e["u_opt"], wct_limit=wct_limit, early_steps=early_steps, early_days=early_days)
                runs.append(("无梯度 EnOpt", res_e["u_opt"], ev_e))

            if method == "adjoint_alm":
                alm_ev = make_ensemble_adjoint_alm_eval(ens, spec, alpha=alpha, risk_aversion=risk_aversion, wct_limit=wct_limit, early_steps=early_steps, obj_scale=1.0e6)
                res_a = solve_alm_projected_lbfgs(u0, alm_ev, lin_eq=lin_eq, lin_ineq=lin_ineq, rho0=10.0, max_outer=2, inner_max_it=max(2, max_it))
                ev_a = evaluate_ensemble(ens, spec, res_a["u_opt"], wct_limit=wct_limit, early_steps=early_steps, early_days=early_days)
                runs.append(("集成 ALM 鲁棒", res_a["u_opt"], ev_a))

        summary_rows = []
        best_ev = runs[-1][2]
        best_u = runs[-1][1]
        for pname, _u, ev in runs:
            npvs = np.asarray(ev["npv_disc"], dtype=np.float64) / 1e6
            wcts = np.asarray(ev["max_fwct_early"], dtype=np.float64)
            cvar_v = float(cvar_lower(npvs, alpha=alpha)[0])
            summary_rows.append({
                "policy": pname,
                "mean_npv_musd": round(float(np.mean(npvs)), 3),
                "cvar_npv_musd": round(cvar_v, 3),
                "p10_npv_musd": round(float(np.percentile(npvs, 10)), 3),
                "p50_npv_musd": round(float(np.percentile(npvs, 50)), 3),
                "p90_npv_musd": round(float(np.percentile(npvs, 90)), 3),
                "wct_viol_prob_pct": round(float(np.mean(wcts > wct_limit)) * 100.0, 1),
            })

        # Compute real P10/P50/P90 FOPR trajectory envelopes from ensemble members
        sc_best_tmpl = spec.schedule_from_u(np.clip(np.asarray(best_u, dtype=np.float64).ravel(), 0.0, 1.0))
        fopr_rows: List[np.ndarray] = []
        with gravity_context("reset", "on"):
            for mem in ens.members:
                m_setup = _apply_member_to_setup(ens.base_setup, mem)
                m_sched = spec.schedule_from_u(
                    np.clip(np.asarray(best_u, dtype=np.float64).ravel(), 0.0, 1.0),
                    template_schedule=sc_best_tmpl,
                )
                _apply_member_wi_to_schedule(m_sched, mem.WI)
                _, m_states, _ = fast_simulate_schedule_ad(m_setup.state0, m_setup.model, m_sched)
                m_ser = _compute_field_series(m_states, m_sched, early_window_days=early_days)
                fopr_rows.append(np.asarray(m_ser["fopr"], dtype=np.float64))
        fopr_mat = np.vstack(fopr_rows) if fopr_rows else np.zeros((1, dts.size), dtype=np.float64)
        p10_curve = np.percentile(fopr_mat, 10, axis=0)
        p50_curve = np.percentile(fopr_mat, 50, axis=0)
        p90_curve = np.percentile(fopr_mat, 90, axis=0)

        npvs_best = np.asarray(best_ev["npv_disc"], dtype=np.float64) / 1e6
        reps = select_representative_realizations(
            npvs_best, [str(m.realization_id) for m in ens.members]
        )
        art_meta = save_artifact(
            project_id,
            stage=4,
            kind="robust_opt",
            parent_ids=[ens_aid],
            summary_meta={"heldout_summary": summary_rows[-1], "representatives": reps},
            payload_obj={"spec": spec, "u_opt": best_u, "eval": best_ev},
            series_arrays={"t_days": t_days, "fopr_members": fopr_mat.T, "p10_fopr": p10_curve, "p50_fopr": p50_curve, "p90_fopr": p90_curve},
            workspaces_root=workspaces_root,
        )
        if ctx is not None:
            ctx.emit_artifact(art_meta["artifact_id"])

        return sanitize_json_value({
            "ok": True,
            "robust_opt_artifact_id": art_meta["artifact_id"],
            "artifact": art_meta,
            "heldout_summary": summary_rows[-1],
            "summary_table": summary_rows,
            "representatives": reps,
            "fan_charts": {
                "fopr": {"x": t_days.tolist(), "p10": p10_curve.tolist(), "p50": p50_curve.tolist(), "p90": p90_curve.tolist(), "x_label": "Time [days]"}
            },
        })

    if parse_bool_param(body.get("async", False), "async"):
        resp = submit_custom_job("studio_stage4_robust_opt", {"ens_artifact_id": ens_aid, "method": method}, _exec, project_id=project_id, stage_label="robust_opt")
        return resp, 202
    return _exec(None), 200


# ---------------------------------------------------------------------------
# Stage 4B: ES-MDA + RTPS + Receding-Horizon CLRM MPC
# ---------------------------------------------------------------------------

def run_stage4_clrm_api(
    project_id: str,
    body: Dict[str, Any],
    workspaces_root: Optional[Union[str, Path]] = None,
) -> Tuple[Dict[str, Any], int]:
    get_project_dir(project_id, workspaces_root=workspaces_root)
    ens_aid = str(body.get("ens_artifact_id") or "").strip()
    if not ens_aid:
        raise InputValidationError("ens_artifact_id is required.")

    ens_pl = load_artifact_payload(project_id, ens_aid, workspaces_root=workspaces_root)
    ens: GeologicalEnsemble = ens_pl["ensemble"]
    gpsnet = ens_pl["gpsnet"]
    setup = ens.base_setup
    sched = setup.schedule
    n_ctrl = min(4, int(sched.step.val.size))

    cfg_raw = body.get("clrm_cfg") or {}
    n_mda = parse_int_param(cfg_raw.get("n_mda", 2), "clrm_cfg.n_mda", min_val=1, max_val=8)
    rtps_alpha = parse_float_param(cfg_raw.get("rtps_alpha", 0.5), "clrm_cfg.rtps_alpha", min_val=0.0, max_val=1.0)
    use_loc = parse_bool_param(cfg_raw.get("use_localization", True), "clrm_cfg.use_localization")
    mpc_max_it = parse_int_param(cfg_raw.get("mpc_max_it", 3), "clrm_cfg.mpc_max_it", min_val=1, max_val=40)
    wct_limit = parse_float_param(cfg_raw.get("wct_limit", 0.85), "clrm_cfg.wct_limit", min_val=0.2, max_val=0.99)

    truth_src = body.get("truth_source") or {}
    truth_type = str(truth_src.get("type", "synthetic_twin"))
    truth_setup = setup
    warnings = []
    if truth_type == "deck_artifact" and truth_src.get("deck_artifact_id"):
        deck_pl = load_artifact_payload(project_id, str(truth_src["deck_artifact_id"]), workspaces_root=workspaces_root)
        truth_setup = deck_pl["setup"]
    else:
        # Perturb synthetic twin rock slightly from prior mean
        truth_setup = setup.copy()
        truth_setup.model.operators = setup_operators_tpfa(
            truth_setup.model.G, truth_setup.model.rock,
            neighbors=truth_setup.model.operators.N,
            trans=np.asarray(truth_setup.model.operators.T) * 1.18,
            porv=np.asarray(truth_setup.model.operators.pv) * 0.92,
        )

    n_truth_cells = int(truth_setup.model.G.cells.num)
    if n_truth_cells > 500:
        warnings.append("Truth setup has {} cells (>500); full AD simulate_schedule_ad applies per MPC rollout.".format(n_truth_cells))

    first_W = sched.control[0].W or []
    inj_idx = [i for i, w in enumerate(first_W) if int(w.sign) > 0]
    rate_hi = max([float(first_W[i].val) * 2.0 for i in inj_idx] + [120.0 / DAY_S])
    spec = InjectorRateControlSpec(sched, n_ctrl_periods=n_ctrl, injector_indices=inj_idx, rate_bounds=(0.0, rate_hi))
    cycle_periods = tuple([0] + [p for p in (1, 2) if p < spec.n_ctrl])

    def _exec(ctx: Optional[JobContext]) -> Dict[str, Any]:
        transform = MemberParameterTransform(ens.base_setup, gpsnet=gpsnet)
        obs_spec = WellObservationSpec()
        early_days = min(240.0, float(np.sum(sched.step.val)) / DAY_S)
        cfg = ClosedLoopConfig(
            cycle_periods=cycle_periods,
            n_mda=n_mda,
            rtps_alpha=rtps_alpha,
            use_localization=use_loc,
            wct_limit=wct_limit,
            early_days=early_days,
            mpc_optimizer="adjoint_ks",
            mpc_max_it=mpc_max_it,
        )
        u_open = project_controls_feasible(np.full(spec.dim, 0.5, dtype=np.float64), spec)
        with gravity_context("reset", "on"):
            sc_open = spec.schedule_from_u(u_open, template_schedule=truth_setup.schedule)
            if n_truth_cells > 500:
                _, open_states, _ = simulate_schedule_ad(truth_setup.state0, truth_setup.model, sc_open)
            else:
                _, open_states, _ = fast_simulate_schedule_ad(truth_setup.state0, truth_setup.model, sc_open)
            open_ser = _compute_field_series(open_states, sc_open, early_window_days=early_days)
            clrm_res = run_closed_loop_mpc(truth_setup, ens, spec, transform, obs_spec, cfg, gpsnet_for_loc=gpsnet)

        mpc_sched = spec.schedule_from_u(clrm_res["u_clrm"], template_schedule=truth_setup.schedule)
        mpc_ser = _compute_field_series(clrm_res["states_true"], mpc_sched, early_window_days=early_days)
        cycles_out = [
            {
                "cycle": i,
                "assimilated": bool(c.get("assimilated", False)),
                "misfit_prior": round(float(c.get("misfit_prior_mean") or 0.0), 4),
                "misfit_post": round(float(c.get("misfit_post_mean") or c.get("misfit_prior_mean") or 0.0), 4),
                "spread_post": round(float(c.get("param_spread_post") or c.get("param_spread_prior") or 0.0), 4),
                "n_reverted": int(c.get("n_reverted", 0)),
                "pred_err": round(float(c.get("pred_err_prior_cycle", c.get("pred_err_prior")) or 0.0), 4),
            }
            for i, c in enumerate(clrm_res.get("cycles", []))
        ]

        art_meta = save_artifact(
            project_id,
            stage=4,
            kind="clrm_run",
            parent_ids=[ens_aid],
            summary_meta={
                "open_npv_musd": round(open_ser["npv_musd"], 3),
                "clrm_npv_musd": round(mpc_ser["npv_musd"], 3),
                "n_cycles": len(cycles_out),
            },
            payload_obj={"clrm_res": clrm_res, "u_clrm": clrm_res["u_clrm"], "spec": spec},
            workspaces_root=workspaces_root,
        )
        if ctx is not None:
            ctx.emit_artifact(art_meta["artifact_id"])

        return sanitize_json_value({
            "ok": True,
            "clrm_artifact_id": art_meta["artifact_id"],
            "artifact": art_meta,
            "warnings": warnings,
            "cycles": cycles_out,
            "metrics_true": {
                "open_npv_musd": round(open_ser["npv_musd"], 3),
                "clrm_npv_musd": round(mpc_ser["npv_musd"], 3),
                "clrm_max_fwct_early": round(mpc_ser["max_fwct_early"], 4),
            },
            "charts": {
                "fopr": {
                    "x": mpc_ser["t_days"],
                    "traces": [
                        {"name": "Open-Loop Nominal", "y": open_ser["fopr"], "dashed": True},
                        {"name": "CLRM ES-MDA+MPC", "y": mpc_ser["fopr"]},
                    ],
                    "x_label": "Time [days]",
                }
            },
        })

    if parse_bool_param(body.get("async", False), "async"):
        resp = submit_custom_job("studio_stage4_clrm", {"ens_artifact_id": ens_aid, "n_mda": n_mda}, _exec, project_id=project_id, stage_label="clrm_mpc")
        return resp, 202
    return _exec(None), 200


# ---------------------------------------------------------------------------
# Stage 4C: Hybrid Residual Surrogate & 3-Tier LLM Anomaly Radar
# ---------------------------------------------------------------------------

def run_stage4_hybrid_train_opt_api(
    project_id: str,
    body: Dict[str, Any],
    workspaces_root: Optional[Union[str, Path]] = None,
) -> Tuple[Dict[str, Any], int]:
    get_project_dir(project_id, workspaces_root=workspaces_root)
    mode = parse_choice_param(str(body.get("mode", "train")), "mode", ("train", "load_npz"))
    net_aid = str(body.get("net_artifact_id") or "").strip()
    if not net_aid:
        raise InputValidationError("net_artifact_id is required.")

    gpsnet, setup, _coords, _net_pl = _resolve_net_from_artifact(project_id, net_aid, workspaces_root=workspaces_root)
    mlp_cfg = body.get("mlp_cfg") or {}
    n_members = parse_int_param(mlp_cfg.get("n_members", 3), "mlp_cfg.n_members", min_val=1, max_val=10)
    max_iter = parse_int_param(mlp_cfg.get("max_iter", 40), "mlp_cfg.max_iter", min_val=5, max_val=300)
    run_opt = parse_bool_param(body.get("run_opt", True), "run_opt")
    wcut_max = parse_float_param((body.get("opt_cfg") or {}).get("wcut_max", 0.85), "opt_cfg.wcut_max", min_val=0.2, max_val=0.99)
    opt_max_iter = parse_int_param((body.get("opt_cfg") or {}).get("max_iter", 4), "opt_cfg.max_iter", min_val=1, max_val=40)

    def _exec(ctx: Optional[JobContext]) -> Dict[str, Any]:
        with gravity_context("reset", "on"):
            sched = setup.schedule
            first_W = sched.control[0].W or []
            inj_idx = np.array([i for i, w in enumerate(first_W) if int(w.sign) > 0], dtype=np.intp)
            n_ctrl = min(4, int(sched.step.val.size))
            rate_hi = max([float(first_W[i].val) * 2.0 for i in inj_idx] + [120.0 / DAY_S])
            spec = InjectorRateControlSpec(sched, n_ctrl_periods=n_ctrl, injector_indices=inj_idx, rate_bounds=(0.0, rate_hi))

            # Build multi-regime training & blind-test trajectories by perturbing control rates
            phys_trajs = []
            true_trajs = []
            setup_true = setup.copy()
            setup_true.model.operators = setup_operators_tpfa(
                setup_true.model.G, setup_true.model.rock,
                neighbors=setup_true.model.operators.N,
                trans=np.asarray(setup_true.model.operators.T) * 1.15,
                porv=np.asarray(setup_true.model.operators.pv) * 0.90,
            )
            for idx_r, frac in enumerate((0.35, 0.55, 0.75)):
                u_s = project_controls_feasible(np.full(spec.dim, frac, dtype=np.float64), spec)
                sc_s = spec.schedule_from_u(u_s)
                _, st_p, _ = fast_simulate_schedule_ad(setup.state0, setup.model, sc_s)
                _, st_t, _ = fast_simulate_schedule_ad(setup_true.state0, setup_true.model, sc_s)
                phys_trajs.append(WellTrajectoryData.from_states(st_p, sc_s))
                true_trajs.append(WellTrajectoryData.from_states(st_t, sc_s))

            if mode == "load_npz" and body.get("npz_path"):
                pdir = get_project_dir(project_id, workspaces_root=workspaces_root)
                npz_p = safe_resolve_under(pdir / "uploads", str(body["npz_path"]), allowed_extensions=(".npz",))
                loaded = load_hybrid_weights_npz(npz_p)
                hybrid_ens = HybridResidualEnsemble(n_members=len(loaded["members"]))
                hybrid_ens.members = [reconstruct_smooth_mlp(m) for m in loaded["members"]]
                hybrid_ens.well_names = list(loaded["well_names"])
                hybrid_ens.inj_indices = np.asarray(loaded["inj_indices"], dtype=np.intp)
                hybrid_ens.prod_indices = np.asarray(loaded["prod_indices"], dtype=np.intp)
            else:
                hybrid_ens = HybridResidualEnsemble(hidden_dims=(16, 8), n_members=n_members, max_iter=max_iter, seed=42)
                hybrid_ens.fit(phys_trajs[:2], true_trajs[:2])

            bb_ens = BlackBoxWellEnsemble(hidden_dims=(16, 8), n_members=min(2, n_members), max_iter=max_iter, seed=99)
            bb_ens.fit(phys_trajs[:2], true_trajs[:2])

            pred_h = hybrid_ens.predict_trajectory(phys_trajs[2])
            pred_b = bb_ens.predict_trajectory(phys_trajs[2])
            true_fopr = np.sum(np.maximum(-true_trajs[2].qOs[:, true_trajs[2].prod_indices], 0.0), axis=1) * DAY_S
            phys_fopr = np.sum(np.maximum(-phys_trajs[2].qOs[:, phys_trajs[2].prod_indices], 0.0), axis=1) * DAY_S
            hyb_fopr = np.asarray(pred_h["FOPR"], dtype=np.float64)
            bb_fopr = np.asarray(pred_b["FOPR"], dtype=np.float64)

            with tempfile.TemporaryDirectory() as td:
                npz_out = Path(td) / "hybrid_weights.npz"
                save_hybrid_weights_npz(npz_out, export_hybrid_mlp_weights(hybrid_ens))
                npz_bytes = npz_out.read_bytes()
                rt_loaded = load_hybrid_weights_npz(npz_out)
                rt_ens = HybridResidualEnsemble(n_members=len(rt_loaded["members"]))
                rt_ens.members = [reconstruct_smooth_mlp(m) for m in rt_loaded["members"]]
                rt_ens.well_names = list(rt_loaded["well_names"])
                rt_ens.inj_indices = np.asarray(rt_loaded["inj_indices"], dtype=np.intp)
                rt_ens.prod_indices = np.asarray(rt_loaded["prod_indices"], dtype=np.intp)
                pred_rt = rt_ens.predict_trajectory(phys_trajs[2])
                parity_max_diff = float(np.max(np.abs(hyb_fopr - np.asarray(pred_rt["FOPR"], dtype=np.float64))))

            phys_viol = int(
                np.sum(np.asarray(pred_h["qO_prod_m3d"]) < -1e-9)
                + np.sum(np.asarray(pred_h["qW_prod_m3d"]) < -1e-9)
                + np.sum(np.asarray(pred_h["bhp_inj_bar"]) <= 0.0)
            )

            opt_out = None
            if run_opt:
                early_d = min(240.0, float(np.sum(sched.step.val)) / DAY_S)
                opt_res = optimize_hybrid_controls(
                    setup.model, setup.state0, spec, hybrid_ens,
                    wcut_max=wcut_max, early_window_days=early_d, max_iter=opt_max_iter, obj_scale=1.0e6,
                )
                opt_out = {
                    "hybrid_npv_musd": round(float(opt_res.get("hybrid_npv_disc", 0.0)) / 1e6, 3),
                    "feasible": bool(opt_res.get("feasible", False)),
                }

        acc_rows = [
            {"model": "pure_gpsnet", "blind_fopr_rmse": round(float(np.sqrt(np.mean((phys_fopr - true_fopr) ** 2))), 3)},
            {"model": "blackbox_nn", "blind_fopr_rmse": round(float(np.sqrt(np.mean((bb_fopr - true_fopr) ** 2))), 3)},
            {"model": "hybrid_gpsnet", "blind_fopr_rmse": round(float(np.sqrt(np.mean((hyb_fopr - true_fopr) ** 2))), 3)},
        ]
        art_meta = save_artifact(
            project_id,
            stage=4,
            kind="hybrid_surrogate",
            parent_ids=[net_aid],
            summary_meta={"accuracy_table": acc_rows, "parity_max_diff": parity_max_diff, "opt_result": opt_out},
            payload_obj={
                "hybrid_ens": hybrid_ens,
                "phys_traj_test": phys_trajs[2],
                "true_traj_test": true_trajs[2],
                "pred_test": pred_h,
            },
            exports={"hybrid_weights.npz": npz_bytes},
            workspaces_root=workspaces_root,
        )
        if ctx is not None:
            ctx.emit_artifact(art_meta["artifact_id"])

        aid = art_meta["artifact_id"]
        return sanitize_json_value({
            "ok": True,
            "hybrid_artifact_id": aid,
            "artifact": art_meta,
            "accuracy_table": acc_rows,
            "bridge_parity": {
                "torch_available": bool(TORCH_AVAILABLE),
                "npz_parity_max_diff": parity_max_diff,
                "physics_violations": phys_viol,
                "npz_download_url": "/api/projects/{}/artifacts/{}/download?file=hybrid_weights.npz".format(project_id, aid),
            },
            "opt_result": opt_out,
            "charts": {
                "blind_test": {
                    "x": np.asarray(pred_h["t_days"], dtype=np.float64).tolist(),
                    "traces": [
                        {"name": "Truth FOPR", "y": true_fopr.tolist(), "dashed": True},
                        {"name": "Pure GPSNet", "y": phys_fopr.tolist()},
                        {"name": "Hybrid GPSNet", "y": hyb_fopr.tolist()},
                    ],
                    "x_label": "Time [days]",
                }
            },
        })

    if parse_bool_param(body.get("async", False), "async"):
        resp = submit_custom_job("studio_stage4_hybrid", {"net_artifact_id": net_aid, "mode": mode}, _exec, project_id=project_id, stage_label="hybrid_mlp")
        return resp, 202
    return _exec(None), 200


def run_stage4_llm_diagnose_api(
    project_id: str,
    body: Dict[str, Any],
    workspaces_root: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    get_project_dir(project_id, workspaces_root=workspaces_root)
    hyb_aid = str(body.get("hybrid_artifact_id") or "").strip()
    if not hyb_aid:
        raise InputValidationError("hybrid_artifact_id is required.")

    anom_cfg = body.get("anomaly_cfg") or {}
    z_thresh = parse_float_param(anom_cfg.get("z_threshold", 2.5), "z_threshold", min_val=0.5, max_val=20.0)
    min_cons = parse_int_param(anom_cfg.get("min_consecutive", 1), "min_consecutive", min_val=1, max_val=20)
    roll_win = parse_int_param(anom_cfg.get("rolling_window", 1), "rolling_window", min_val=1, max_val=10)
    inject_demo_anomaly = parse_bool_param(anom_cfg.get("inject_demo_anomaly", True), "inject_demo_anomaly")

    adv_cfg = body.get("advisor_cfg") or {}
    focus = str(adv_cfg.get("focus", "waterflood_diagnosis"))
    offline_only = parse_bool_param(adv_cfg.get("offline_only", True), "offline_only")
    api_url = str(adv_cfg.get("api_url") or "").strip()
    api_key = str(adv_cfg.get("api_key") or "").strip()  # NEVER persisted, logged, or returned!
    model_name = str(adv_cfg.get("model") or "gpt-4o-mini").strip()

    if not offline_only and api_url:
        parsed_u = urlparse(api_url)
        if parsed_u.scheme.lower() not in ("http", "https") or not parsed_u.netloc:
            raise InputValidationError("api_url must be a valid http:// or https:// URL.")

    hyb_pl = load_artifact_payload(project_id, hyb_aid, workspaces_root=workspaces_root)
    obs_traj: WellTrajectoryData = hyb_pl["true_traj_test"]
    pred_h: Dict[str, Any] = hyb_pl["pred_test"]

    n_st = int(np.asarray(obs_traj.dts).size)
    if inject_demo_anomaly and n_st >= 6 and obs_traj.prod_indices.size > 0:
        qWs_mod = obs_traj.qWs.copy()
        qOs_mod = obs_traj.qOs.copy()
        p0 = int(obs_traj.prod_indices[0])
        s_a, s_b = max(1, n_st // 3), min(n_st, max(3, (2 * n_st) // 3))
        qWs_mod[s_a:s_b, p0] = np.minimum(qWs_mod[s_a:s_b, p0] * 2.5 - 35.0 / DAY_S, -35.0 / DAY_S)
        obs_use = WellTrajectoryData(
            dts=obs_traj.dts, qWs=qWs_mod, qOs=qOs_mod, bhp=obs_traj.bhp, status=obs_traj.status,
            well_names=obs_traj.well_names, well_signs=obs_traj.well_signs,
            inj_indices=obs_traj.inj_indices, prod_indices=obs_traj.prod_indices,
        )
    else:
        obs_use = obs_traj

    anom_rep = detect_residual_anomalies(
        obs_use, pred_h, z_threshold=z_thresh, min_consecutive=min_cons, rolling_window=roll_win
    )
    raw_tdays = pred_h.get("t_days")
    t_days = np.asarray([] if raw_tdays is None else raw_tdays, dtype=np.float64).ravel()
    packet = build_diagnosis_packet(
        field_name=str(project_id),
        horizon_days=float(t_days[-1]) if t_days.size else 360.0,
        field_metrics={"hybrid_pred_npv_musd": round(float(pred_h.get("npv_disc", 0.0)) / 1e6, 3)},
        anomaly_report=anom_rep,
    )
    adv_out = query_llm_advisor(
        packet,
        focus=focus,
        offline_only=offline_only,
        api_url=api_url or None,
        api_key=api_key or None,
        model=model_name,
        timeout_s=15.0,
    )

    adv_err = adv_out.get("error")
    if adv_err and api_key and api_key in str(adv_err):
        adv_err = "http_request_failed (credentials redacted)"

    out = sanitize_json_value({
        "ok": True,
        "diagnosis_packet": packet.to_dict(),
        "anomaly_alerts": anom_rep.get("alerts", []),
        "anomaly_summary": anom_rep.get("summary", {}),
        "advisor_mode": adv_out.get("mode"),
        "advisor_error": adv_err,
        "report_md": adv_out.get("report_md", ""),
    })
    return redact_secrets(out)


__all__ = [
    "run_stage3_optimize_controls_api",
    "run_stage3_optimize_interventions_api",
    "build_stage4_ensemble_api",
    "run_stage4_robust_opt_api",
    "run_stage4_clrm_api",
    "run_stage4_hybrid_train_opt_api",
    "run_stage4_llm_diagnose_api",
]
