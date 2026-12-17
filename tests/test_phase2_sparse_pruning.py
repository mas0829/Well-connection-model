"""Tests for Phase 2 Milestone M2: Sparse regularizer, extended aquifer calibration, and iterative pruning."""

from __future__ import annotations

from typing import Any, List, Tuple

import numpy as np
import pytest

from pymrst.ad import (
    ADIFluid,
    Control,
    ModelParameter,
    Schedule,
    SimulationSetup,
    StepSpec,
    TwoPhaseOilWaterModel,
    init_simple_adi_fluid,
    simple_schedule,
)
from pymrst.ad.adjoint import _copy_well
from pymrst.core import (
    cart_grid,
    compute_geometry,
    make_rock,
    vertical_well,
)
from pymrst.network import GPSNet, Network, gpsnet_simulation_setup
from pymrst.opt import (
    CoreyRelPerm,
    FastOilWaterAdapter,
    ObservedWellData,
    RobustHistoryMatchObjective,
    fast_simulate_schedule_ad,
)
from pymrst.opt.network_topology import (
    AquiferSpec,
    DeadEndFreeGPSNet,
    build_dead_end_free_gpsnet,
    dead_end_free_simulation_setup,
)
from pymrst.opt.sparse_calibration import (
    AquiferCalibrationConfig,
    ExtendedGPSNetCalibrator,
    PruningConfig,
    SparsePruningResult,
    SparseRegularizer,
    prune_and_refit_network,
)
from pymrst.units import barsa, centi, darcy, day, gravity_context, kilogram, meter, milli, poise


def _make_compressible_fluid(*, with_pcow: bool = True, c_r: float = 1e-5 / barsa) -> ADIFluid:
    fluid = init_simple_adi_fluid(
        phases="WO",
        mu=[1.0 * centi * poise, 2.5 * centi * poise],
        rho=[1000.0 * kilogram / (meter ** 3), 820.0 * kilogram / (meter ** 3)],
        n=[2.0, 2.0],
        s_min=[0.1, 0.1],
        c=[4e-5 / barsa, 3e-5 / barsa],
        p_ref=100.0 * barsa,
        c_r=c_r,
    )
    if with_pcow:
        fluid.pcOW = lambda sW: 0.4 * barsa * ((1.0 - sW) ** 2)
    return fluid


def _make_2x2_setup(
    *,
    n_steps: int = 6,
    dt_days: float = 15.0,
    inj_rate_m3d: float = 10.0,
    prod_bhp_bar: float = 80.0,
    with_pcow: bool = True,
) -> Tuple[TwoPhaseOilWaterModel, List[Any], Schedule]:
    with gravity_context("reset", "off"):
        G = compute_geometry(cart_grid([6, 6, 2], [300.0, 300.0, 20.0]))
        rock = make_rock(G, 150.0 * milli * darcy, 0.22)
        fluid = _make_compressible_fluid(with_pcow=with_pcow)
        model_true = TwoPhaseOilWaterModel(
            G, rock, fluid, grav_vec=np.zeros(3, dtype=np.float64), tol_cnv=1e-9
        )
        W: List[Any] = []
        W = vertical_well(
            W, G, rock, 0, 0, [0, 1], well_type="rate", val=inj_rate_m3d / day,
            comp_i=[1.0, 0.0], name="INJ1", sign=1,
        )
        W = vertical_well(
            W, G, rock, 0, 5, [0, 1], well_type="rate", val=0.8 * inj_rate_m3d / day,
            comp_i=[1.0, 0.0], name="INJ2", sign=1,
        )
        W = vertical_well(
            W, G, rock, 5, 0, [0, 1], well_type="bhp", val=prod_bhp_bar * barsa,
            comp_i=[0.0, 1.0], name="PROD1", sign=-1,
        )
        W = vertical_well(
            W, G, rock, 5, 5, [0, 1], well_type="bhp", val=(prod_bhp_bar - 2.0) * barsa,
            comp_i=[0.0, 1.0], name="PROD2", sign=-1,
        )
        dts = np.full(int(n_steps), float(dt_days) * day, dtype=np.float64)
        sched = simple_schedule(dts, W=W)
    return model_true, W, sched


def _make_2x3_setup(
    *,
    n_steps: int = 16,
    dt_days: float = 45.0,
    inj_rate_high_m3d: float = 180.0,
    inj_rate_low_m3d: float = 40.0,
    prod_bhp_bar: float = 75.0,
) -> Tuple[TwoPhaseOilWaterModel, List[Any], Schedule]:
    with gravity_context("reset", "off"):
        G = compute_geometry(cart_grid([6, 6, 2], [300.0, 300.0, 20.0]))
        rock = make_rock(G, 180.0 * milli * darcy, 0.22)
        fluid = _make_compressible_fluid(with_pcow=False)
        model_true = TwoPhaseOilWaterModel(
            G, rock, fluid, grav_vec=np.zeros(3, dtype=np.float64), tol_cnv=1e-9
        )
        W: List[Any] = []
        W = vertical_well(
            W, G, rock, 0, 1, [0, 1], well_type="rate", val=inj_rate_high_m3d / day,
            comp_i=[1.0, 0.0], name="INJ1", sign=1,
        )
        W = vertical_well(
            W, G, rock, 0, 4, [0, 1], well_type="rate", val=inj_rate_low_m3d / day,
            comp_i=[1.0, 0.0], name="INJ2", sign=1,
        )
        W = vertical_well(
            W, G, rock, 5, 0, [0, 1], well_type="bhp", val=prod_bhp_bar * barsa,
            comp_i=[0.0, 1.0], name="PROD1", sign=-1,
        )
        W = vertical_well(
            W, G, rock, 5, 2, [0, 1], well_type="bhp", val=(prod_bhp_bar - 2.0) * barsa,
            comp_i=[0.0, 1.0], name="PROD2", sign=-1,
        )
        W = vertical_well(
            W, G, rock, 5, 5, [0, 1], well_type="bhp", val=(prod_bhp_bar - 4.0) * barsa,
            comp_i=[0.0, 1.0], name="PROD3", sign=-1,
        )
        W2 = [_copy_well(w) for w in W]
        W2[0].val = inj_rate_low_m3d / day
        W2[1].val = inj_rate_high_m3d / day
        half = int(n_steps) // 2
        dts = np.full(int(n_steps), float(dt_days) * day, dtype=np.float64)
        ctrl_idx = np.array([0] * half + [1] * (int(n_steps) - half), dtype=np.intp)
        sched = Schedule(
            control=[Control(W=W), Control(W=W2)],
            step=StepSpec(val=dts, control=ctrl_idx),
        )
    return model_true, W, sched


@pytest.mark.parametrize("mode", ["l1_phys", "smooth_l1", "scaled_l1", "reweighted_l1"])
@pytest.mark.parametrize("scaling", ["log", "linear", "exp"])
def test_sparse_regularizer_finite_diff_all_modes_and_pv(mode: str, scaling: str) -> None:
    model_true, W, sched = _make_2x2_setup(n_steps=3, dt_days=10.0)
    net = build_dead_end_free_gpsnet(
        model_true, W, injectors=[0, 1], producers=[2, 3], nc=4, p0=100.0 * barsa, s0=[0.18, 0.82]
    )
    setup = dead_end_free_simulation_setup(net, sched)
    ce, cix = net.get_mapping("cells")
    fe, fix = net.get_mapping("faces")

    p_pv = ModelParameter(
        setup, name="porevolume", scaling=scaling, lumping=ce, subset=cix, relative_limits=(0.05, 5.0)
    )
    p_t = ModelParameter(
        setup, name="transmissibility", scaling=scaling, lumping=fe, subset=fix, relative_limits=(0.01, 50.0)
    )
    n_pv = p_pv.n_param
    n_t = p_t.n_param
    n_tot = n_pv + n_t

    t_ref = p_t.get_parameter(setup)
    pv_ref = p_pv.get_parameter(setup)
    prev_t = t_ref * np.array([1.2, 0.08, 0.5, 2.0], dtype=np.float64)
    prev_pv = pv_ref * np.array([0.8, 1.1, 0.4, 1.5], dtype=np.float64)

    reg = SparseRegularizer(
        trans_slice=slice(n_pv, n_tot),
        trans_param=p_t,
        weight_T=0.07,
        mode=mode,
        pv_slice=slice(0, n_pv),
        pv_param=p_pv,
        weight_pv=0.03,
        n_params=n_tot,
        T_ref=t_ref,
        pv_ref=pv_ref,
        prev_T=prev_t,
        prev_pv=prev_pv,
        eps=1e-3,
    )

    rng = np.random.RandomState(42)
    p0 = rng.uniform(0.1, 0.9, size=n_tot)
    val0, grad0 = reg.value_and_grad(p0)

    eps = 1e-6
    grad_fd = np.zeros_like(p0)
    for idx in range(n_tot):
        pp = p0.copy()
        pm = p0.copy()
        pp[idx] += eps
        pm[idx] -= eps
        vp, _ = reg.value_and_grad(pp)
        vm, _ = reg.value_and_grad(pm)
        grad_fd[idx] = (vp - vm) / (2.0 * eps)

    assert np.isfinite(val0) and val0 > 0.0
    assert np.allclose(grad0, grad_fd, rtol=1e-6, atol=1e-9), (
        f"Mode={mode}, scaling={scaling} FD mismatch: analytic={grad0}, fd={grad_fd}"
    )


def test_sparse_regularizer_validation_errors() -> None:
    model_true, W, sched = _make_2x2_setup(n_steps=2, dt_days=10.0)
    net = build_dead_end_free_gpsnet(model_true, W, injectors=[0, 1], producers=[2, 3], nc=4)
    setup = dead_end_free_simulation_setup(net, sched)
    fe, fix = net.get_mapping("faces")
    p_t = ModelParameter(setup, name="transmissibility", scaling="log", lumping=fe, subset=fix)

    with pytest.raises(ValueError, match="sparse_mode"):
        SparseRegularizer(slice(0, 4), p_t, weight_T=0.1, mode="invalid_mode")
    with pytest.raises(ValueError, match="weight_T"):
        SparseRegularizer(slice(0, 4), p_t, weight_T=-0.1)
    with pytest.raises(ValueError, match="weight_pv"):
        SparseRegularizer(slice(0, 4), p_t, weight_pv=-0.1)
    with pytest.raises(ValueError, match="trans_slice"):
        SparseRegularizer(None, p_t, weight_T=0.1)
    with pytest.raises(ValueError, match="pv_slice"):
        SparseRegularizer(slice(0, 4), p_t, weight_pv=0.1)


def test_extended_calibrator_conflicting_flags_and_aquifer_lumping_precedence() -> None:
    model_true, W, sched = _make_2x2_setup(n_steps=4, dt_days=15.0)
    T_ref = float(150.0 * milli * darcy * 20.0 / 50.0)
    aq = AquiferSpec(pv_aq=2.0e6, T_aq=[0.5 * T_ref, 0.8 * T_ref], targets="producers", lump_T=False)
    net = build_dead_end_free_gpsnet(
        model_true, W, injectors=[0, 1], producers=[2, 3], nc=4, aquifer=aq, p0=100.0 * barsa, s0=[0.18, 0.82]
    )
    setup = dead_end_free_simulation_setup(net, sched)
    _, obs_states, _ = fast_simulate_schedule_ad(setup.state0, setup.model, setup.schedule)
    obj = RobustHistoryMatchObjective(ObservedWellData.from_states(obs_states), loss_type="l2")

    with pytest.raises(ValueError, match="sparse_weight_T"):
        ExtendedGPSNetCalibrator(net, setup, obj, sparse_weight_T=-0.1)
    with pytest.raises(ValueError, match="sparse_weight_pv"):
        ExtendedGPSNetCalibrator(net, setup, obj, sparse_weight_pv=-0.05)
    with pytest.raises(ValueError, match="include_trans=True"):
        ExtendedGPSNetCalibrator(net, setup, obj, include_trans=False, sparse_weight_T=0.05)
    with pytest.raises(ValueError, match="include_pv=True"):
        ExtendedGPSNetCalibrator(net, setup, obj, include_pv=False, sparse_weight_pv=0.05)

    # Precedence rule: lump_aquifer_T=None inherits AquiferSpec.lump_T=False -> 2 params
    cal_inherit = ExtendedGPSNetCalibrator(net, setup, obj)
    assert cal_inherit.group_slices["aquifer_trans"].stop - cal_inherit.group_slices["aquifer_trans"].start == 2

    # Explicit override lump_aquifer_T=True -> 1 param
    cal_lumped = ExtendedGPSNetCalibrator(
        net, setup, obj, aquifer_config=AquiferCalibrationConfig(lump_aquifer_T=True)
    )
    assert cal_lumped.group_slices["aquifer_trans"].stop - cal_lumped.group_slices["aquifer_trans"].start == 1

    # Reverse inheritance: AquiferSpec.lump_T=True overridden by lump_aquifer_T=False
    aq_lumped = AquiferSpec(pv_aq=2.0e6, T_aq=0.6 * T_ref, targets="producers", lump_T=True)
    net_l = build_dead_end_free_gpsnet(
        model_true, W, injectors=[0, 1], producers=[2, 3], nc=4, aquifer=aq_lumped, p0=100.0 * barsa, s0=[0.18, 0.82]
    )
    setup_l = dead_end_free_simulation_setup(net_l, sched)
    cal_inh_l = ExtendedGPSNetCalibrator(net_l, setup_l, obj)
    assert cal_inh_l.group_slices["aquifer_trans"].stop - cal_inh_l.group_slices["aquifer_trans"].start == 1
    cal_unl_ov = ExtendedGPSNetCalibrator(
        net_l, setup_l, obj, aquifer_config=AquiferCalibrationConfig(lump_aquifer_T=False)
    )
    assert cal_unl_ov.group_slices["aquifer_trans"].stop - cal_unl_ov.group_slices["aquifer_trans"].start == 2


def test_extended_calibrator_legacy_gpsnet_compatibility() -> None:
    model_true, W, sched = _make_2x2_setup(n_steps=4, dt_days=15.0)
    Wnw = [_copy_well(w) for w in W]
    for wc, w in zip(Wnw, W):
        wc.cells = w.cells[-1:].copy()
    net_graph = Network(Wnw, model_true.G, injectors=[0, 1], producers=[2, 3])
    legacy_net = GPSNet(model_true, net_graph, W, nc=4, p0=100.0 * barsa, s0=[0.18, 0.82])
    setup = gpsnet_simulation_setup(legacy_net, sched)

    setup_obs = setup.copy()
    setup_obs.model.operators.T *= 1.4
    _, obs_states, _ = fast_simulate_schedule_ad(setup_obs.state0, setup_obs.model, setup_obs.schedule)
    obj = RobustHistoryMatchObjective(ObservedWellData.from_states(obs_states), fw_weight=0.25)

    cal = ExtendedGPSNetCalibrator(
        legacy_net,
        setup,
        obj,
        sparse_weight_T=0.005,
        sparse_mode="l1_phys",
        prior_weights=1e-4,
        obj_scale=1.5,
    )
    res = cal.run(maxiter=6, maxfun=12)
    assert res.success
    assert res.misfit_recompute_diff <= 1e-10
    assert "sparse_loss_opt" in res.opt_report
    assert res.misfit_opt < res.misfit_init


@pytest.mark.parametrize("lump_aquifer_T", [False, True])
def test_extended_calibrator_fd_gradient_with_aquifer_sparse_and_relperm(lump_aquifer_T: bool) -> None:
    model_true, W, sched = _make_2x2_setup(
        n_steps=5, dt_days=18.0, inj_rate_m3d=6.0, prod_bhp_bar=75.0, with_pcow=True
    )
    T_ref = float(150.0 * milli * darcy * 20.0 / 50.0)
    aq = AquiferSpec(
        pv_aq=2.0e6,
        T_aq=[0.4 * T_ref, 0.7 * T_ref],
        targets="producers",
        lump_T=False,
    )
    net = build_dead_end_free_gpsnet(
        model_true, W, injectors=[0, 1], producers=[2, 3], nc=4, n_channels=2,
        aquifer=aq, p0=100.0 * barsa, s0=[0.18, 0.82],
    )
    setup = dead_end_free_simulation_setup(net, sched)
    setup.model.tol_cnv = 1e-10
    setup.model.tol_mb = 1e-12
    setup.model.tol_well = 1e-12

    setup_obs = setup.copy()
    setup_obs.model.operators.T *= 1.4
    setup_obs.model.operators.pv *= 0.85
    _, obs_states, rep_obs = fast_simulate_schedule_ad(
        setup_obs.state0, setup_obs.model, setup_obs.schedule
    )
    assert not rep_obs["Failure"]
    obj = RobustHistoryMatchObjective(ObservedWellData.from_states(obs_states), fw_weight=0.5, loss_type="l2")

    rp_spec = CoreyRelPerm(
        setup.model.fluid,
        active_params=("swcr", "sowcr", "krw", "kro"),
        defaults={"swcr": 0.12, "sowcr": 0.12, "krw": 0.9, "kro": 0.85},
    )

    cal = ExtendedGPSNetCalibrator(
        net,
        setup,
        obj,
        relperm_spec=rp_spec,
        aquifer_config=AquiferCalibrationConfig(lump_aquifer_T=lump_aquifer_T),
        sparse_weight_T=0.05,
        sparse_weight_pv=0.02,
        sparse_mode="smooth_l1",
        prior_weights=1e-3,
        obj_scale=1.25,
    )

    p_test = np.clip(cal.get_initial_pvec() + 0.03, 0.05, 0.95)
    f0, g_adj = cal.evaluate_objective_and_grad(p_test)

    eps = 1e-6
    g_fd = np.zeros_like(p_test)
    for idx in range(p_test.size):
        pp = p_test.copy()
        pm = p_test.copy()
        pp[idx] += eps
        pm[idx] -= eps
        fp, _ = cal.evaluate_objective_and_grad(pp)
        fm, _ = cal.evaluate_objective_and_grad(pm)
        g_fd[idx] = (fp - fm) / (2.0 * eps)

    rel_err = np.abs(g_adj - g_fd) / np.maximum(np.abs(g_fd), 1e-12)
    assert np.all(rel_err < 1e-4), (
        f"lump_aquifer_T={lump_aquifer_T} max FD rel_err={np.max(rel_err)}:\nadj={g_adj}\nfd={g_fd}"
    )
    assert np.isfinite(f0)

    # Verify run() post-calibration recompute parity & reporting
    res = cal.run(maxiter=4, maxfun=8)
    assert res.misfit_recompute_diff <= 1e-10
    assert "aquifer_pv" in res.parameter_summary
    assert "aquifer_trans" in res.parameter_summary
    assert "relperm" in res.parameter_summary
    assert "sparse_loss_init" in res.opt_report
    assert "sparse_loss_opt" in res.opt_report
    assert "tikhonov_loss_opt" in res.opt_report
    assert res.opt_report["sparse_loss_opt"] > 0.0
    assert all("sparse_loss" in row for row in res.history_rows)


def test_virtual_aquifer_inversion_recovers_pv_aq_and_T_aq() -> None:
    model_true, W, sched = _make_2x2_setup(
        n_steps=8, dt_days=20.0, inj_rate_m3d=4.0, prod_bhp_bar=70.0, with_pcow=False
    )
    T_ref = float(150.0 * milli * darcy * 20.0 / 50.0)
    pv_aq_true = 4.0e6
    T_aq_true = np.array([2.2 * T_ref, 0.7 * T_ref], dtype=np.float64)

    aq_true = AquiferSpec(pv_aq=pv_aq_true, T_aq=T_aq_true.tolist(), targets="producers", lump_T=False)
    net_true = build_dead_end_free_gpsnet(
        model_true, W, injectors=[0, 1], producers=[2, 3], nc=4,
        aquifer=aq_true, p0=100.0 * barsa, s0=[0.18, 0.82],
    )
    setup_true = dead_end_free_simulation_setup(net_true, sched)
    _, obs_states, rep_obs = fast_simulate_schedule_ad(
        setup_true.state0, setup_true.model, setup_true.schedule
    )
    assert not rep_obs["Failure"]

    # Initial guess with wrong pv_aq, T_aq, and slightly perturbed edge T
    pv_aq_init = 0.8e6
    T_aq_init = np.array([0.4 * T_ref, 2.0 * T_ref], dtype=np.float64)
    aq_init = AquiferSpec(pv_aq=pv_aq_init, T_aq=T_aq_init.tolist(), targets="producers", lump_T=False)
    net_init = build_dead_end_free_gpsnet(
        model_true, W, injectors=[0, 1], producers=[2, 3], nc=4,
        edge_T=net_true.graph.T * 0.7,
        aquifer=aq_init, p0=100.0 * barsa, s0=[0.18, 0.82],
    )
    setup_init = dead_end_free_simulation_setup(net_init, sched)

    obs = ObservedWellData.from_states(obs_states)
    obj = RobustHistoryMatchObjective(obs, fw_weight=0.5, loss_type="l2")

    cal = ExtendedGPSNetCalibrator(
        net_init,
        setup_init,
        obj,
        include_wi=False,
        include_pv=False,
        aquifer_config=AquiferCalibrationConfig(
            pv_aq_relative_limits=(0.05, 20.0),
            T_aq_relative_limits=(0.05, 20.0),
        ),
    )
    res = cal.run(maxiter=40, maxfun=75)
    assert res.success
    assert res.misfit_recompute_diff <= 1e-10
    assert res.data_rel_drop_pct > 99.0

    pv_aq_cal = float(res.opt_setup.model.operators.pv[net_init.graph.aquifer_cell_ix[0]])
    T_aq_cal = np.asarray(res.opt_setup.model.operators.T, dtype=np.float64)[net_init.graph.aquifer_face_ix]
    assert abs(pv_aq_cal - pv_aq_true) / pv_aq_true < 0.15
    assert np.all(np.abs(T_aq_cal - T_aq_true) / T_aq_true < 0.10)


def test_prune_and_refit_network_recovers_true_edges_and_preserves_invariants() -> None:
    model_true, W, sched = _make_2x3_setup(
        n_steps=16, dt_days=45.0, inj_rate_high_m3d=180.0, inj_rate_low_m3d=40.0, prod_bhp_bar=75.0
    )
    # 6 candidate edges for injectors=[0,1], producers=[2,3,4]:
    # 0:(0,2), 1:(0,3), 2:(0,4), 3:(1,2), 4:(1,3), 5:(1,4)
    # True active edges: [0, 1, 5] -> (0->2), (0->3), (1->4).
    # Spurious edges: [2, 3, 4] -> (0->4), (1->2), (1->3) have ~0 transmissibility in truth.
    T_base = float(180.0 * milli * darcy * 20.0 / 50.0)
    T_truth = np.array(
        [1.8 * T_base, 1.2 * T_base, 1e-6 * T_base, 1e-6 * T_base, 1e-6 * T_base, 2.0 * T_base],
        dtype=np.float64,
    )
    net_truth = build_dead_end_free_gpsnet(
        model_true, W, injectors=[0, 1], producers=[2, 3, 4], nc=4,
        edge_T=T_truth, p0=100.0 * barsa, s0=[0.18, 0.82],
    )
    setup_truth = dead_end_free_simulation_setup(net_truth, sched)
    _, obs_states, rep_obs = fast_simulate_schedule_ad(
        setup_truth.state0, setup_truth.model, setup_truth.schedule
    )
    assert not rep_obs["Failure"]

    # Dense candidate network starts with uniform T across all 6 edges
    net_cand = build_dead_end_free_gpsnet(
        model_true, W, injectors=[0, 1], producers=[2, 3, 4], nc=4,
        edge_T=np.full(6, 1.0 * T_base, dtype=np.float64),
        p0=100.0 * barsa, s0=[0.18, 0.82],
    )
    setup_cand = dead_end_free_simulation_setup(net_cand, sched)

    obs = ObservedWellData.from_states(obs_states)
    obj = RobustHistoryMatchObjective(obs, fw_weight=1.0, loss_type="l2")
    _, init_states, _ = fast_simulate_schedule_ad(
        setup_cand.state0, setup_cand.model, setup_cand.schedule
    )
    d0 = obj.evaluate(init_states, setup_cand.schedule)

    cfg = PruningConfig(
        sparse_weight_T=0.02,
        sparse_mode="scaled_l1",
        n_prune_rounds=2,
        rel_T_thresh=0.05,
        rel_flow_thresh=0.02,
        require_both_T_and_flow=False,
        max_prune_fraction_per_round=0.6,
        preserve_well_connectivity=True,
        sparse_maxiter=35,
        sparse_maxfun=60,
        refit_maxiter=40,
        refit_maxfun=75,
    )
    res: SparsePruningResult = prune_and_refit_network(
        net_cand,
        setup_cand,
        obj,
        config=cfg,
        t_relative_limits=(1e-4, 20.0),
        obj_scale=d0,
    )

    assert res.initial_n_edges == 6
    assert res.final_n_edges == 3
    assert np.array_equal(res.kept_edge_indices_orig, np.array([0, 1, 5], dtype=np.intp))
    assert np.array_equal(res.pruned_edge_indices_orig, np.array([2, 3, 4], dtype=np.intp))

    # Disjoint partition check
    union = np.sort(np.concatenate([res.kept_edge_indices_orig, res.pruned_edge_indices_orig]))
    assert np.array_equal(union, np.arange(6, dtype=np.intp))
    assert np.intersect1d(res.kept_edge_indices_orig, res.pruned_edge_indices_orig).size == 0

    # Dead-end-free & unbiased refit invariants
    topo_rep = res.final_network.validate_dead_end_free(allow_disconnected_wells=False)
    assert topo_rep["valid"] is True
    assert topo_rep["n_edges"] == 3
    assert res.final_calibration_result.opt_report["sparse_loss_opt"] == 0.0
    assert res.final_calibration_result.misfit_recompute_diff <= 1e-10
    assert res.final_calibration_result.data_misfit_opt < 0.01 * res.initial_calibration_result.data_misfit_init


def test_prune_and_refit_master_bounds_reweighted_l1_relperm_and_connectivity_guard() -> None:
    model_true, W, sched = _make_2x2_setup(
        n_steps=5, dt_days=15.0, inj_rate_m3d=8.0, prod_bhp_bar=76.0, with_pcow=False
    )
    T_base = float(150.0 * milli * darcy * 20.0 / 50.0)
    # True edges: diagonal (0->2) and (1->3); cross edges (0->3) and (1->2) weak
    T_truth = np.array([1.5 * T_base, 1e-5 * T_base, 1e-5 * T_base, 1.5 * T_base], dtype=np.float64)
    aq = AquiferSpec(pv_aq=2.0e6, T_aq=0.3 * T_base, targets="producers", lump_T=True)
    net_truth = build_dead_end_free_gpsnet(
        model_true, W, injectors=[0, 1], producers=[2, 3], nc=4,
        edge_T=T_truth, aquifer=aq, p0=100.0 * barsa, s0=[0.18, 0.82],
    )
    setup_truth = dead_end_free_simulation_setup(net_truth, sched)
    _, obs_states, _ = fast_simulate_schedule_ad(
        setup_truth.state0, setup_truth.model, setup_truth.schedule
    )
    obj = RobustHistoryMatchObjective(ObservedWellData.from_states(obs_states), fw_weight=0.3, loss_type="l2")

    net_cand = build_dead_end_free_gpsnet(
        model_true, W, injectors=[0, 1], producers=[2, 3], nc=4,
        edge_T=np.full(4, T_base, dtype=np.float64),
        aquifer=aq, p0=100.0 * barsa, s0=[0.18, 0.82],
    )
    setup_cand = dead_end_free_simulation_setup(net_cand, sched)

    rp_spec = CoreyRelPerm(
        setup_cand.model.fluid,
        active_params=("swcr", "sowcr", "krw", "kro"),
        defaults={"swcr": 0.12, "sowcr": 0.12, "krw": 0.9, "kro": 0.9},
    )

    # 1. Test reweighted_l1_rounds=True + RelPerm + Aquifer + fixed master bounds
    cfg_rw = PruningConfig(
        sparse_weight_T=0.01,
        sparse_mode="l1_phys",
        reweighted_l1_rounds=True,
        n_prune_rounds=2,
        rel_T_thresh=0.08,
        rel_flow_thresh=0.02,
        max_prune_fraction_per_round=0.5,
        preserve_well_connectivity=True,
        sparse_maxiter=20,
        sparse_maxfun=35,
        refit_maxiter=20,
        refit_maxfun=35,
    )
    t_lims_rel = (0.002, 25.0)
    pv_lims_rel = (0.05, 4.0)
    res_rw = prune_and_refit_network(
        net_cand,
        setup_cand,
        obj,
        config=cfg_rw,
        relperm_spec=rp_spec,
        prior_weights=1e-4,
        pv_relative_limits=pv_lims_rel,
        t_relative_limits=t_lims_rel,
    )
    assert res_rw.final_network.validate_dead_end_free(allow_disconnected_wells=False)["valid"]
    assert res_rw.final_calibration_result.opt_relperm_values is not None
    assert res_rw.final_calibration_result.opt_report["sparse_loss_opt"] == 0.0
    assert res_rw.final_calibration_result.misfit_recompute_diff <= 1e-10
    if len(res_rw.round_history) >= 2:
        assert res_rw.round_history[0]["sparse_mode"] == "l1_phys"
        assert res_rw.round_history[1]["sparse_mode"] == "reweighted_l1"

    # Verify box bounds on surviving edges equal Round-0 master bounds, NOT rescaled
    t_rows = [r for r in res_rw.final_calibration_result.parameter_rows if r["param_group"] == "transmissibility"]
    expected_t_lo = T_base * t_lims_rel[0]
    expected_t_hi = T_base * t_lims_rel[1]
    for row in t_rows:
        assert np.isclose(row["box_lo"], expected_t_lo, rtol=1e-12)
        assert np.isclose(row["box_hi"], expected_t_hi, rtol=1e-12)

    # 2. Test preserve_well_connectivity=True + max_prune_fraction_per_round cap
    # Aggressive threshold rel_T_thresh=0.99 would prune almost everything if unguarded
    cfg_guard = PruningConfig(
        sparse_weight_T=0.01,
        sparse_mode="scaled_l1",
        n_prune_rounds=1,
        rel_T_thresh=0.99,
        rel_flow_thresh=0.99,
        require_both_T_and_flow=False,
        max_prune_fraction_per_round=0.25,  # at most floor(0.25 * 4) = 1 edge
        preserve_well_connectivity=True,
        sparse_maxiter=5,
        sparse_maxfun=10,
        refit_maxiter=5,
        refit_maxfun=10,
    )
    res_cap = prune_and_refit_network(net_cand, setup_cand, obj, config=cfg_guard)
    assert res_cap.round_history[0]["n_pruned"] <= 1
    assert res_cap.final_network.validate_dead_end_free(allow_disconnected_wells=False)["valid"]

    # Aggressive threshold without fraction cap still preserves >= 1 edge per well
    cfg_conn = PruningConfig(
        sparse_weight_T=0.01,
        sparse_mode="scaled_l1",
        n_prune_rounds=2,
        rel_T_thresh=0.999,
        rel_flow_thresh=0.999,
        require_both_T_and_flow=False,
        max_prune_fraction_per_round=1.0,
        preserve_well_connectivity=True,
        sparse_maxiter=5,
        sparse_maxfun=10,
        refit_maxiter=5,
        refit_maxfun=10,
    )
    res_conn = prune_and_refit_network(net_cand, setup_cand, obj, config=cfg_conn)
    rep_conn = res_conn.final_network.validate_dead_end_free(allow_disconnected_wells=False)
    assert rep_conn["valid"] is True
    assert rep_conn["disconnected_wells"] == []
    assert res_conn.final_n_edges >= 2
