"""Adversarial Gate 2 challenger regression probes for Phase 2 modules."""

from __future__ import annotations

from pathlib import Path
from typing import Any, List, Tuple

import numpy as np
import pytest

from pymrst.ad import (
    ADIFluid,
    Control,
    Schedule,
    StepSpec,
    TwoPhaseOilWaterModel,
    init_simple_adi_fluid,
    simple_schedule,
    simulate_schedule_ad,
)
from pymrst.ad.adjoint import _copy_well
from pymrst.core import cart_grid, compute_geometry, make_rock, vertical_well
from pymrst.core.state import init_state
from pymrst.network import GPSNet, Network, gpsnet_simulation_setup
import pymrst.opt as opt
from pymrst.opt import (
    AquiferCalibrationConfig,
    AquiferSpec,
    DeadEndFreeGPSNet,
    ExtendedGPSNetCalibrator,
    GPSNetCalibrator,
    ObservedWellData,
    PruningConfig,
    RelPermSpec,
    RobustHistoryMatchObjective,
    build_dead_end_free_gpsnet,
    compute_waterflood_split_factors,
    dead_end_free_simulation_setup,
    diagnose_interwell_channels,
    export_split_factors_csv,
    fast_simulate_schedule_ad,
    make_time_stages,
    plot_network_topology,
    plot_split_factor_heatmaps,
    prune_and_refit_network,
)
from pymrst.units import barsa, centi, darcy, day, gravity_context, kilogram, meter, milli, poise


def _make_fluid(
    *,
    with_pcow: bool = True,
    c_w: float = 4e-5 / barsa,
    c_o: float = 3e-5 / barsa,
    c_r: float = 1e-5 / barsa,
) -> ADIFluid:
    fluid = init_simple_adi_fluid(
        phases="WO",
        mu=[1.0 * centi * poise, 2.5 * centi * poise],
        rho=[1000.0 * kilogram / (meter ** 3), 820.0 * kilogram / (meter ** 3)],
        n=[2.0, 2.0],
        s_min=[0.1, 0.1],
        c=[c_w, c_o],
        p_ref=100.0 * barsa,
        c_r=c_r,
    )
    if with_pcow:
        fluid.pcOW = lambda sW: 0.4 * barsa * ((1.0 - sW) ** 2)
    return fluid


def _make_2x2_setup(
    *,
    n_steps: int = 6,
    dt_days: float = 20.0,
    with_pcow: bool = True,
    well_radius: float = 0.1,
    multi_perf: bool = False,
) -> Tuple[TwoPhaseOilWaterModel, List[Any], Schedule]:
    with gravity_context("reset", "off"):
        nz = 3 if multi_perf else 2
        G = compute_geometry(cart_grid([6, 6, nz], [300.0, 300.0, 30.0]))
        rock = make_rock(G, 150.0 * milli * darcy, 0.22)
        fluid = _make_fluid(with_pcow=with_pcow)
        model_true = TwoPhaseOilWaterModel(
            G, rock, fluid, grav_vec=np.zeros(3, dtype=np.float64), tol_cnv=1e-9
        )
        perfs = [0, 1, 2] if multi_perf else [0, 1]
        W: List[Any] = []
        W = vertical_well(
            W, G, rock, 0, 0, perfs, radius=well_radius, well_type="rate",
            val=15.0 / day, comp_i=[1.0, 0.0], name="INJ1", sign=1,
        )
        W = vertical_well(
            W, G, rock, 0, 5, perfs, radius=well_radius, well_type="rate",
            val=10.0 / day, comp_i=[1.0, 0.0], name="INJ2", sign=1,
        )
        W = vertical_well(
            W, G, rock, 5, 0, perfs, radius=well_radius, well_type="bhp",
            val=75.0 * barsa, comp_i=[0.0, 1.0], name="PROD1", sign=-1,
        )
        W = vertical_well(
            W, G, rock, 5, 5, perfs, radius=well_radius, well_type="bhp",
            val=72.0 * barsa, comp_i=[0.0, 1.0], name="PROD2", sign=-1,
        )
        dts = np.full(int(n_steps), float(dt_days) * day, dtype=np.float64)
        sched = simple_schedule(dts, W=W)
    return model_true, W, sched


def test_challenger_reversed_edges_k3_multiperf_large_rw_nc3_and_parity() -> None:
    model_true, W_in, sched = _make_2x2_setup(
        n_steps=5, dt_days=20.0, with_pcow=True, well_radius=2.5, multi_perf=True
    )
    rev_edges = [[2, 0], [2, 1], [3, 0], [3, 1]]
    aq = AquiferSpec(
        pv_aq=5e5,
        T_aq=[2e-9, 3e-9],
        targets="producers",
        p0_aq=105.0 * barsa,
        sW0_aq=1.0,
        lump_T=False,
    )
    net = build_dead_end_free_gpsnet(
        model_true,
        W_in,
        edges=rev_edges,
        nc=3,
        n_channels=3,
        aquifer=aq,
        p0=100.0 * barsa,
        s0=[0.2, 0.8],
        tol_cnv=1e-9,
    )
    v = net.validate_dead_end_free()
    assert v["valid"] is True
    assert v["n_edges"] == 12
    assert v["n_interior_cells"] == 12
    assert v["min_interior_degree"] == 2 and v["max_interior_degree"] == 2
    assert v["n_deg0_non_well"] == 0 and v["n_deg1_non_well"] == 0
    assert np.allclose(net.graph.z_data, 15.0)
    dx_dummy = float(net.model.G.cells.volumes[0] ** (1.0 / 3.0))
    assert dx_dummy >= 500.0 - 1e-6

    setup = dead_end_free_simulation_setup(net, sched)
    for w_fine, w_net in zip(W_in, setup.schedule.control[0].W):
        assert w_net.cells.size == 1
        assert np.isclose(float(w_net.WI[0]), float(np.sum(w_fine.WI)), rtol=1e-12)

    # Full TwoPhaseOilWaterModel vs FastOilWaterAdapter state/flux parity with dual-channel + aquifer + pcOW
    net_dual = build_dead_end_free_gpsnet(
        model_true,
        W_in,
        edges=rev_edges,
        nc=5,
        n_channels=2,
        aquifer=aq,
        p0=100.0 * barsa,
        s0=[0.2, 0.8],
        tol_cnv=1e-9,
    )
    setup_dual = dead_end_free_simulation_setup(net_dual, sched)
    _, states_ref, rep_ref = simulate_schedule_ad(
        setup_dual.state0, setup_dual.model, setup_dual.schedule
    )
    _, states_fast, rep_fast = fast_simulate_schedule_ad(
        setup_dual.state0, setup_dual.model, setup_dual.schedule
    )
    assert not rep_ref.get("Failure", False) and not rep_fast.get("Failure", False)
    max_p_diff = max(
        float(np.max(np.abs(sr.pressure - sf.pressure))) / barsa
        for sr, sf in zip(states_ref, states_fast)
    )
    max_s_diff = max(
        float(np.max(np.abs(sr.s - sf.s))) for sr, sf in zip(states_ref, states_fast)
    )
    max_qw_diff = max(
        abs(float(wsr.qWs) - float(wsf.qWs)) * day
        for sr, sf in zip(states_ref, states_fast)
        for wsr, wsf in zip(sr.well_sol, sf.well_sol)
    )
    max_qo_diff = max(
        abs(float(wsr.qOs) - float(wsf.qOs)) * day
        for sr, sf in zip(states_ref, states_fast)
        for wsr, wsf in zip(sr.well_sol, sf.well_sol)
    )
    assert max_p_diff < 1e-6
    assert max_s_diff < 1e-8
    assert max_qw_diff < 1e-6
    assert max_qo_diff < 1e-6


def test_challenger_aquifer_invalid_configs_and_extract_subgraph_disconnected() -> None:
    model_true, W_in, sched = _make_2x2_setup(n_steps=3, dt_days=15.0)
    for bad_kw in [
        dict(pv_aq=0.0, T_aq=1e-9),
        dict(pv_aq=-10.0, T_aq=1e-9),
        dict(pv_aq=np.nan, T_aq=1e-9),
        dict(pv_aq=1e4, T_aq=0.0),
        dict(pv_aq=1e4, T_aq=[1e-9, -1e-9]),
        dict(pv_aq=1e4, T_aq=1e-9, sW0_aq=1.2),
        dict(pv_aq=1e4, T_aq=1e-9, targets="invalid"),
        dict(pv_aq=1e4, T_aq=1e-9, targets=[]),
        dict(pv_aq=1e4, T_aq=1e-9, targets=[2, 2]),
    ]:
        with pytest.raises(ValueError):
            AquiferSpec(**bad_kw)

    for bad_aq in [
        AquiferSpec(pv_aq=1e4, T_aq=[1e-9, 2e-9, 3e-9], targets="producers"),
        AquiferSpec(pv_aq=1e4, T_aq=1e-9, targets=[0, 10]),
    ]:
        with pytest.raises(ValueError):
            build_dead_end_free_gpsnet(
                model_true, W_in, edges=[[0, 2], [1, 3]], aquifer=bad_aq
            )

    incomp_fluid = _make_fluid(with_pcow=False, c_w=0.0, c_o=0.0, c_r=0.0)
    with pytest.raises(ValueError):
        build_dead_end_free_gpsnet(
            model_true,
            W_in,
            edges=[[0, 2], [1, 3]],
            aquifer=AquiferSpec(pv_aq=1e4, T_aq=1e-9, allow_incompressible=False),
            fluid=incomp_fluid,
        )
    net_incomp = build_dead_end_free_gpsnet(
        model_true,
        W_in,
        edges=[[0, 2], [1, 3]],
        aquifer=AquiferSpec(pv_aq=1e4, T_aq=1e-9, allow_incompressible=True),
        fluid=incomp_fluid,
    )
    assert net_incomp.has_aquifer

    aq = AquiferSpec(pv_aq=4e5, T_aq=[2e-9, 3e-9], targets="producers", p0_aq=103.0 * barsa)
    net_dual = build_dead_end_free_gpsnet(
        model_true, W_in, edges=[[0, 2], [1, 3]], nc=4, n_channels=2, aquifer=aq
    )
    setup_dual = dead_end_free_simulation_setup(net_dual, sched)
    with pytest.raises(ValueError):
        net_dual.extract_subgraph([0, 1], base_setup=setup_dual, allow_disconnected_wells=False)
    sub_net, sub_setup = net_dual.extract_subgraph(
        [0, 1], base_setup=setup_dual, allow_disconnected_wells=True
    )
    v_sub = sub_net.validate_dead_end_free(allow_disconnected_wells=True)
    assert v_sub["disconnected_wells"] == [1]
    assert sub_setup is not None


def test_challenger_extended_calibrator_fd_joint_lumped_and_unlumped() -> None:
    model_true, W_in, sched = _make_2x2_setup(n_steps=4, dt_days=20.0, with_pcow=True)
    state0_t = init_state(model_true.G, W_in, 100.0 * barsa, [0.2, 0.8])
    _, states_t, _ = fast_simulate_schedule_ad(state0_t, model_true, sched)
    obs = ObservedWellData.from_states(states_t)
    obj = RobustHistoryMatchObjective(obs)
    obj_scale = max(obj.evaluate(states_t, sched), 1.0)

    rp_spec = RelPermSpec(active_params=["swcr", "nw", "no"], mode="corey")
    edges_2x2 = [[0, 2], [1, 3]]

    for lump_flag, sp_mode in [
        (False, "l1_phys"),
        (True, "reweighted_l1"),
    ]:
        aq = AquiferSpec(
            pv_aq=4e5, T_aq=[2e-9, 3e-9], targets="producers", p0_aq=103.0 * barsa, lump_T=lump_flag
        )
        net = build_dead_end_free_gpsnet(
            model_true, W_in, edges=edges_2x2, nc=4, n_channels=2, aquifer=aq, p0=100.0 * barsa, s0=[0.2, 0.8]
        )
        setup = dead_end_free_simulation_setup(net, sched)
        cal = ExtendedGPSNetCalibrator(
            net,
            setup,
            obj,
            relperm_spec=rp_spec,
            base_fluid=model_true.fluid,
            aquifer_config=AquiferCalibrationConfig(lump_aquifer_T=None),
            sparse_weight_T=0.05,
            sparse_weight_pv=0.02,
            sparse_mode=sp_mode,
            sparse_prev_T=np.full(net.graph.num_edges, 1e-10) if sp_mode == "reweighted_l1" else None,
            sparse_prev_pv=np.full(net.graph.num_edges, 1e3) if sp_mode == "reweighted_l1" else None,
            prior_weights={
                "porevolume": 0.1,
                "transmissibility": 0.1,
                "conntrans": 0.1,
                "aquifer_pv": 0.1,
                "aquifer_trans": 0.1,
                "relperm": 0.1,
            },
            obj_scale=obj_scale,
        )
        p_probe = np.clip(
            cal.init_pvec + 0.03 * np.sin(np.arange(cal.n_params) + 1.0), 0.05, 0.95
        )
        _, g_adj = cal.evaluate_objective_and_grad(p_probe)
        h = 1e-6
        for idx in range(cal.n_params):
            ep = np.zeros(cal.n_params, dtype=np.float64)
            ep[idx] = h
            fp, _ = cal.evaluate_objective_and_grad(p_probe + ep)
            fm, _ = cal.evaluate_objective_and_grad(p_probe - ep)
            g_fd = (fp - fm) / (2.0 * h)
            rel = abs(g_adj[idx] - g_fd) / max(abs(g_fd), abs(g_adj[idx]), 1e-8)
            assert rel < 1e-4, f"FD mismatch lump={lump_flag}, mode={sp_mode}, idx={idx}: rel={rel}"

    # Verify run() parity + GPSNetCalibrator backward compatibility on DeadEndFreeGPSNet
    res_cal = cal.run(maxiter=3, maxfun=5)
    assert res_cal.misfit_recompute_diff <= 1e-10
    assert "aquifer_pv" in res_cal.group_slices and "aquifer_trans" in res_cal.group_slices

    net_plain = build_dead_end_free_gpsnet(
        model_true, W_in, edges=[[0, 2], [0, 3], [1, 2], [1, 3]], nc=4, p0=100.0 * barsa, s0=[0.2, 0.8]
    )
    setup_plain = dead_end_free_simulation_setup(net_plain, sched)
    base_cal = GPSNetCalibrator(net_plain, setup_plain, obj, obj_scale=obj_scale)
    res_b = base_cal.run(maxiter=2, maxfun=4)
    assert res_b.misfit_recompute_diff <= 1e-10


def test_challenger_prune_high_init_spurious_and_connectivity_guard() -> None:
    with gravity_context("reset", "off"):
        G = compute_geometry(cart_grid([6, 6, 2], [300.0, 300.0, 20.0]))
        rock = make_rock(G, 180.0 * milli * darcy, 0.22)
        fluid = _make_fluid(with_pcow=False)
        model_true = TwoPhaseOilWaterModel(
            G, rock, fluid, grav_vec=np.zeros(3, dtype=np.float64), tol_cnv=1e-9
        )
        W: List[Any] = []
        W = vertical_well(W, G, rock, 0, 0, [0, 1], well_type="rate", val=180.0 / day, comp_i=[1.0, 0.0], name="INJ1", sign=1)
        W = vertical_well(W, G, rock, 0, 5, [0, 1], well_type="rate", val=40.0 / day, comp_i=[1.0, 0.0], name="INJ2", sign=1)
        W = vertical_well(W, G, rock, 5, 0, [0, 1], well_type="bhp", val=75.0 * barsa, comp_i=[0.0, 1.0], name="PROD1", sign=-1)
        W = vertical_well(W, G, rock, 5, 2, [0, 1], well_type="bhp", val=75.0 * barsa, comp_i=[0.0, 1.0], name="PROD2", sign=-1)
        W = vertical_well(W, G, rock, 5, 5, [0, 1], well_type="bhp", val=75.0 * barsa, comp_i=[0.0, 1.0], name="PROD3", sign=-1)
        sched = simple_schedule(np.full(14, 45.0 * day, dtype=np.float64), W=W)

    T_base = float(180.0 * milli * darcy * 20.0 / 50.0)
    T_truth = np.array(
        [1.8 * T_base, 1.2 * T_base, 1e-6 * T_base, 1e-6 * T_base, 1e-6 * T_base, 2.0 * T_base],
        dtype=np.float64,
    )
    net_truth = build_dead_end_free_gpsnet(
        model_true, W, injectors=[0, 1], producers=[2, 3, 4], nc=4,
        edge_T=T_truth, p0=100.0 * barsa, s0=[0.18, 0.82],
    )
    setup_t = dead_end_free_simulation_setup(net_truth, sched)
    _, obs_states, _ = fast_simulate_schedule_ad(setup_t.state0, setup_t.model, setup_t.schedule)
    obs = ObservedWellData.from_states(obs_states)
    obj = RobustHistoryMatchObjective(obs, fw_weight=1.0, loss_type="l2")

    # Start with all spurious edges [2, 3, 4] having 2.5x HIGHER initial T than true edges [0, 1, 5]
    T_cand = np.array(
        [1.0 * T_base, 1.0 * T_base, 2.5 * T_base, 2.5 * T_base, 2.5 * T_base, 1.0 * T_base],
        dtype=np.float64,
    )
    net_cand = build_dead_end_free_gpsnet(
        model_true, W, injectors=[0, 1], producers=[2, 3, 4], nc=4,
        edge_T=T_cand, p0=100.0 * barsa, s0=[0.18, 0.82],
    )
    setup_c = dead_end_free_simulation_setup(net_cand, sched)
    _, init_states, _ = fast_simulate_schedule_ad(setup_c.state0, setup_c.model, setup_c.schedule)
    d0 = obj.evaluate(init_states, setup_c.schedule)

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
        refit_maxiter=30,
        refit_maxfun=50,
    )
    res = prune_and_refit_network(
        net_cand, setup_c, obj, config=cfg, t_relative_limits=(1e-4, 20.0), obj_scale=d0
    )
    assert res.kept_edge_indices_orig.tolist() == [0, 1, 5]
    assert res.pruned_edge_indices_orig.tolist() == [2, 3, 4]
    assert res.final_network.validate_dead_end_free(allow_disconnected_wells=False)["valid"]

    # Parallel-only well connectivity guard: INJ2 only has 2 parallel edges [1, 4], both tiny T
    net_par = build_dead_end_free_gpsnet(
        model_true, W, edges=[[0, 2], [0, 3], [1, 4], [1, 4]], nc=4,
        edge_T=[T_base, T_base, 1e-14, 2e-14], p0=100.0 * barsa, s0=[0.18, 0.82],
    )
    setup_par = dead_end_free_simulation_setup(net_par, sched)
    cfg_par = PruningConfig(
        sparse_weight_T=0.05,
        sparse_mode="scaled_l1",
        n_prune_rounds=1,
        rel_T_thresh=0.1,
        rel_flow_thresh=0.05,
        max_prune_fraction_per_round=0.75,
        preserve_well_connectivity=True,
        sparse_maxiter=3,
        sparse_maxfun=5,
        refit_maxiter=3,
        refit_maxfun=5,
    )
    res_par = prune_and_refit_network(net_par, setup_par, obj, config=cfg_par, obj_scale=d0)
    assert (2 in res_par.kept_edge_indices_orig) or (3 in res_par.kept_edge_indices_orig)
    assert res_par.final_network.validate_dead_end_free(allow_disconnected_wells=False)["valid"]

    # n_prune_rounds=0 edge case
    res_0 = prune_and_refit_network(
        net_par, setup_par, obj,
        config=PruningConfig(n_prune_rounds=0, refit_maxiter=2, refit_maxfun=4),
        obj_scale=d0,
    )
    assert res_0.final_n_edges == res_0.initial_n_edges == 4
    assert res_0.round_history == []


def test_challenger_split_factors_reversed_lateral_inactive_multicontrol_and_exports(
    tmpdir: Any,
) -> None:
    out_dir = Path(str(tmpdir))
    model_true, W_in, _ = _make_2x2_setup(n_steps=6, dt_days=20.0, with_pcow=True)
    W_ctrl0 = [_copy_well(w) for w in W_in]
    W_ctrl1 = [_copy_well(w) for w in W_in]
    W_ctrl1[1].status = False
    W_ctrl1[1].val = 0.0
    sched_mc = Schedule(
        step=StepSpec(val=np.full(6, 20.0 * day), control=np.array([0, 0, 1, 1, 1, 1], dtype=np.intp)),
        control=[Control(W=W_ctrl0), Control(W=W_ctrl1)],
    )

    edges_mix = [[2, 0], [3, 0], [0, 1], [3, 1], [2, 1]]
    aq = AquiferSpec(
        pv_aq=4e5, T_aq=[2e-9, 3e-9], targets="producers", p0_aq=104.0 * barsa, lump_T=False
    )
    net = build_dead_end_free_gpsnet(
        model_true,
        W_ctrl0,
        edges=edges_mix,
        nc=5,
        n_channels=2,
        aquifer=aq,
        p0=100.0 * barsa,
        s0=[0.2, 0.8],
        tol_cnv=1e-9,
    )
    setup = dead_end_free_simulation_setup(net, sched_mc)
    _, states, rep = fast_simulate_schedule_ad(setup.state0, setup.model, setup.schedule)
    assert not rep.get("Failure", False)

    for phase in ("water", "liquid"):
        res_sf = compute_waterflood_split_factors(
            states, setup.model, net, setup.schedule, state0=setup.state0, n_stages=3, phase=phase
        )
        roles = [row["edge_role"] for row in res_sf.channel_summary]
        assert roles.count("lateral_or_same_type") == 2
        assert roles.count("inj_to_prod") == 8
        chk = res_sf.conservation_checks
        assert chk["max_inj_row_sum_err"] < 1e-9
        assert chk["max_prod_row_sum_err"] < 1e-9
        assert chk["max_well_node_water_residual"] < 1e-8
        assert chk["max_well_node_oil_residual"] < 1e-8
        assert chk["aquifer_mass_balance_err"] < 1e-8

    csv_paths = export_split_factors_csv(res_sf, out_dir, prefix="probe_")
    assert len(csv_paths) == 4
    for p in csv_paths.values():
        assert p.exists() and p.stat().st_size > 0

    topo_png = plot_network_topology(net, res_sf, out_dir / "topo.png")
    topo_coinc = plot_network_topology(
        net, res_sf, out_dir / "topo_coinc.png", well_xy=np.zeros((4, 2))
    )
    hm_png = plot_split_factor_heatmaps(res_sf, out_dir / "heatmap.png")
    for png in (topo_png, topo_coinc, hm_png):
        assert png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

    # Short schedule edge case in make_time_stages
    stages_short = make_time_stages(
        simple_schedule(np.array([10.0 * day, 20.0 * day]), W=W_in), n_stages=5
    )
    assert len(stages_short) == 2 and [(s.start_step, s.end_step) for s in stages_short] == [(0, 1), (1, 2)]

    # Legacy GPSNet compatibility with compute_waterflood_split_factors
    with gravity_context("reset", "off"):
        W_leg = []
        for w in W_ctrl0:
            wl = _copy_well(w)
            wl.cells = w.cells[:1].copy()
            wl.WI = np.array([float(np.sum(w.WI))], dtype=np.float64)
            W_leg.append(wl)
        nw_leg = Network(
            W_leg, model_true.G, edges=np.array([[0, 2], [0, 3], [1, 2], [1, 3]], dtype=np.intp)
        )
        net_leg = GPSNet(model_true, nw_leg, W_leg, nc=5, p0=100.0 * barsa, s0=[0.2, 0.8])
        setup_leg = gpsnet_simulation_setup(net_leg, sched_mc)
        _, states_leg, rep_leg = fast_simulate_schedule_ad(
            setup_leg.state0, setup_leg.model, setup_leg.schedule
        )
        assert not rep_leg.get("Failure", False)
        res_leg = compute_waterflood_split_factors(
            states_leg, setup_leg.model, net_leg, setup_leg.schedule, state0=setup_leg.state0, n_stages=2
        )
        assert res_leg.conservation_checks["max_inj_row_sum_err"] < 1e-9
        assert res_leg.conservation_checks["max_prod_row_sum_err"] < 1e-9


def test_challenger_diagnostics_and_opt_exports() -> None:
    expected_phase2 = (
        "AquiferSpec",
        "WaterfloodEdgeSpec",
        "WaterfloodNetworkGraph",
        "DeadEndFreeGPSNet",
        "build_dead_end_free_gpsnet",
        "dead_end_free_simulation_setup",
        "SparseRegularizer",
        "AquiferCalibrationConfig",
        "ExtendedGPSNetCalibrator",
        "PruningConfig",
        "SparsePruningResult",
        "prune_and_refit_network",
        "StageSpec",
        "SplitFactorResult",
        "make_time_stages",
        "compute_waterflood_split_factors",
        "export_split_factors_csv",
        "plot_network_topology",
        "plot_split_factor_heatmaps",
    )
    for sym in expected_phase2:
        assert hasattr(opt, sym) and sym in opt.__all__

    model_true, W_in, sched = _make_2x2_setup(n_steps=4, dt_days=20.0, with_pcow=True)
    aq = AquiferSpec(pv_aq=4e5, T_aq=2e-9, targets="producers")
    net = build_dead_end_free_gpsnet(
        model_true,
        W_in,
        edges=[[0, 2], [0, 3], [1, 2], [1, 3]],
        nc=4,
        n_channels=2,
        aquifer=aq,
        p0=100.0 * barsa,
        s0=[0.2, 0.8],
    )
    setup = dead_end_free_simulation_setup(net, sched)
    _, states, _ = fast_simulate_schedule_ad(setup.state0, setup.model, setup.schedule)
    diag = diagnose_interwell_channels(setup.state0, states, setup.model, setup.schedule, net)
    assert diag["dNPV_dlnT"].shape == (8,)
    assert np.all(np.isfinite(diag["dNPV_dlnT"]))


def test_challenger_plot_topology_collinear_wells_bounds(tmpdir: Any) -> None:
    """Collinear horizontal/vertical wells must not collapse transverse xlim/ylim or crash savefig."""
    out_dir = Path(str(tmpdir))
    fluid = _make_fluid(with_pcow=False)
    with gravity_context("reset", "off"):
        G = compute_geometry(cart_grid([6, 4, 1], [300.0, 200.0, 10.0]))
        rock = make_rock(G, 150.0 * milli * darcy, 0.22)
        m = TwoPhaseOilWaterModel(G, rock, fluid, grav_vec=np.zeros(3), tol_cnv=1e-9)
        W: List[Any] = []
        W = vertical_well(
            W, G, rock, 0, 1, [0], well_type="rate", val=10.0 / day, comp_i=[1.0, 0.0], name="INJ1", sign=1
        )
        W = vertical_well(
            W, G, rock, 5, 1, [0], well_type="bhp", val=75.0 * barsa, comp_i=[0.0, 1.0], name="PROD1", sign=-1
        )
        sched = simple_schedule(np.full(3, 20.0 * day), W=W)

    net_dual = build_dead_end_free_gpsnet(
        m, W, edges=[[0, 1]], nc=4, n_channels=2, aquifer=None, p0=100.0 * barsa, s0=[0.2, 0.8]
    )
    setup_dual = dead_end_free_simulation_setup(net_dual, sched)
    _, st_dual, rep = fast_simulate_schedule_ad(
        setup_dual.state0, setup_dual.model, setup_dual.schedule
    )
    assert not rep.get("Failure", False)
    sf_dual = compute_waterflood_split_factors(
        st_dual, setup_dual.model, net_dual, setup_dual.schedule, state0=setup_dual.state0, n_stages=2
    )

    horiz_xy = np.array([[0.0, 100.0], [400.0, 100.0]], dtype=np.float64)
    vert_xy = np.array([[100.0, 0.0], [100.0, 400.0]], dtype=np.float64)
    for name, wxy in (("collinear_horiz.png", horiz_xy), ("collinear_vert.png", vert_xy)):
        png = plot_network_topology(net_dual, sf_dual, out_dir / name, well_xy=wxy)
        assert png.exists()
        raw = png.read_bytes()
        assert raw[:8] == b"\x89PNG\r\n\x1a\n"
        assert len(raw) > 5000
