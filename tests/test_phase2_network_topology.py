"""Tests for Phase 2 Milestone M1: Dead-end-free topology, parallel channels, and virtual aquifer."""

from __future__ import annotations

from pathlib import Path
from typing import Any, List, Tuple

import numpy as np
import pytest

from pymrst.ad import (
    ADIFluid,
    ModelParameter,
    Schedule,
    SimulationSetup,
    TwoPhaseOilWaterModel,
    compute_sensitivities_adjoint_ad,
    init_simple_adi_fluid,
    simple_schedule,
    simulate_schedule_ad,
)
from pymrst.ad.adjoint import _copy_well
from pymrst.ad.adi import value
from pymrst.core import (
    cart_grid,
    compute_geometry,
    make_rock,
    vertical_well,
)
from pymrst.network import GPSNet, Network, gpsnet_simulation_setup
from pymrst.opt import (
    EGG_15_EDGES,
    FastOilWaterAdapter,
    GPSNetCalibrator,
    ObservedWellData,
    RobustHistoryMatchObjective,
    diagnose_interwell_channels,
    fast_adjoint_multi_rhs,
    fast_simulate_schedule_ad,
)
from pymrst.opt.network_topology import (
    AquiferSpec,
    DeadEndFreeGPSNet,
    WaterfloodEdgeSpec,
    WaterfloodNetworkGraph,
    build_dead_end_free_gpsnet,
    dead_end_free_simulation_setup,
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


def _make_2x2_reference_setup(
    *,
    fluid: Any = None,
    n_steps: int = 8,
    dt_days: float = 15.0,
    inj_rate_m3d: float = 12.0,
    prod_bhp_bar: float = 80.0,
    p0_bar: float = 100.0,
    well_radius: float = 0.1,
) -> Tuple[TwoPhaseOilWaterModel, List[Any], Schedule]:
    with gravity_context("reset", "off"):
        G = compute_geometry(cart_grid([6, 6, 2], [300.0, 300.0, 20.0]))
        rock = make_rock(G, 150.0 * milli * darcy, 0.22)
        use_fluid = _make_compressible_fluid(with_pcow=True) if fluid is None else fluid
        model_true = TwoPhaseOilWaterModel(
            G, rock, use_fluid, grav_vec=np.zeros(3, dtype=np.float64), tol_cnv=1e-9
        )

        W: List[Any] = []
        W = vertical_well(
            W,
            G,
            rock,
            0,
            0,
            [0, 1],
            radius=well_radius,
            well_type="rate",
            val=inj_rate_m3d / day,
            comp_i=[1.0, 0.0],
            name="INJ1",
            sign=1,
        )
        W = vertical_well(
            W,
            G,
            rock,
            0,
            5,
            [0, 1],
            radius=well_radius,
            well_type="rate",
            val=(0.8 * inj_rate_m3d) / day,
            comp_i=[1.0, 0.0],
            name="INJ2",
            sign=1,
        )
        W = vertical_well(
            W,
            G,
            rock,
            5,
            0,
            [0, 1],
            radius=well_radius,
            well_type="bhp",
            val=prod_bhp_bar * barsa,
            comp_i=[0.0, 1.0],
            name="PROD1",
            sign=-1,
        )
        W = vertical_well(
            W,
            G,
            rock,
            5,
            5,
            [0, 1],
            radius=well_radius,
            well_type="bhp",
            val=(prod_bhp_bar - 2.0) * barsa,
            comp_i=[0.0, 1.0],
            name="PROD2",
            sign=-1,
        )
        dts = np.full(int(n_steps), float(dt_days) * day, dtype=np.float64)
        sched = simple_schedule(dts, W=W)
    return model_true, W, sched


def _make_egg_12well_dummy_model() -> Tuple[TwoPhaseOilWaterModel, List[Any], Schedule]:
    fluid = _make_compressible_fluid(with_pcow=False)
    with gravity_context("reset", "off"):
        G = compute_geometry(cart_grid([8, 8, 2], [480.0, 480.0, 28.0]))
        rock = make_rock(G, 200.0 * milli * darcy, 0.2)
        model_ref = TwoPhaseOilWaterModel(
            G, rock, fluid, grav_vec=np.zeros(3, dtype=np.float64)
        )
        inj_coords = [(0, 1), (0, 5), (2, 0), (3, 3), (3, 7), (5, 0), (7, 2), (7, 6)]
        prod_coords = [(2, 2), (2, 5), (5, 2), (5, 5)]
        W: List[Any] = []
        for idx, (ix, iy) in enumerate(inj_coords):
            W = vertical_well(
                W,
                G,
                rock,
                ix,
                iy,
                [0, 1],
                well_type="rate",
                val=75.0 / day,
                comp_i=[1.0, 0.0],
                name=f"INJECT{idx + 1}",
                sign=1,
            )
        for idx, (ix, iy) in enumerate(prod_coords):
            W = vertical_well(
                W,
                G,
                rock,
                ix,
                iy,
                [0, 1],
                well_type="bhp",
                val=85.0 * barsa,
                comp_i=[0.0, 1.0],
                name=f"PROD{idx + 1}",
                sign=-1,
            )
        sched = simple_schedule(np.full(4, 20.0 * day, dtype=np.float64), W=W)
    return model_ref, W, sched


def _compute_global_mass_balance_errors(
    state0: Any,
    states: List[Any],
    model: Any,
    schedule: Schedule,
) -> Tuple[float, float]:
    adp = FastOilWaterAdapter(model)
    dts = np.asarray(schedule.step.val, dtype=np.float64).ravel()

    def _phase_mass(st: Any) -> Tuple[float, float]:
        p = st.pressure.astype(np.float64, copy=False)
        sW = st.s[:, 0].astype(np.float64, copy=False)
        pr = adp._eval_state_props(p, sW)
        mw = float(np.sum(pr["pv"] * pr["bW"] * sW))
        mo = float(np.sum(pr["pv"] * pr["bO"] * (1.0 - sW)))
        return mw, mo

    mw0, mo0 = _phase_mass(state0)
    mw_end, mo_end = _phase_mass(states[-1])

    q_w_wells = 0.0
    q_o_wells = 0.0
    for step, st in enumerate(states):
        dt = float(dts[step])
        for ws in st.well_sol:
            if ws.status:
                q_w_wells += dt * float(ws.qWs)
                q_o_wells += dt * float(ws.qOs)

    err_w = abs((mw_end - mw0) - q_w_wells) / max(abs(mw0), abs(q_w_wells), 1.0)
    err_o = abs((mo_end - mo0) - q_o_wells) / max(abs(mo0), abs(q_o_wells), 1.0)
    return float(err_w), float(err_o)


def test_r1_dead_end_free_egg_15_and_32_cell_counts_and_invariants() -> None:
    model_ref, W, _ = _make_egg_12well_dummy_model()

    # Native GPSNet vs DeadEndFreeGPSNet on 15 edges (nc=10)
    Wnw = [_copy_well(w) for w in W]
    for wc, w in zip(Wnw, W):
        wc.cells = w.cells[-1:].copy()

    native_15 = GPSNet(model_ref, Network(Wnw, model_ref.G, edges=EGG_15_EDGES), W, nc=10)
    def_15 = build_dead_end_free_gpsnet(model_ref, W, edges=EGG_15_EDGES, nc=10)
    rep_15 = def_15.validate_dead_end_free()

    assert native_15.model.G.cells.num == 150
    assert def_15.model.G.cells.num == 132
    assert rep_15["valid"] is True
    assert rep_15["n_wells"] == 12
    assert rep_15["n_edges"] == 15
    assert rep_15["n_interior_cells"] == 120
    assert rep_15["min_interior_degree"] == 2
    assert rep_15["max_interior_degree"] == 2
    assert rep_15["n_deg0_non_well"] == 0
    assert rep_15["n_deg1_non_well"] == 0
    assert rep_15["n_unused_faces"] == 0
    assert rep_15["disconnected_wells"] == []

    # Native vs DeadEndFree on full 8x4 = 32 edges (nc=10)
    inj_idx = list(range(8))
    prod_idx = list(range(8, 12))
    native_32 = GPSNet(
        model_ref,
        Network(Wnw, model_ref.G, injectors=inj_idx, producers=prod_idx),
        W,
        nc=10,
    )
    def_32 = build_dead_end_free_gpsnet(
        model_ref, W, injectors=inj_idx, producers=prod_idx, nc=10
    )
    rep_32 = def_32.validate_dead_end_free()

    assert native_32.model.G.cells.num == 320
    assert def_32.model.G.cells.num == 268
    assert rep_32["n_interior_cells"] == 256
    assert rep_32["n_deg0_non_well"] == 0
    assert rep_32["n_deg1_non_well"] == 0
    assert rep_32["min_interior_degree"] == 2
    assert rep_32["max_interior_degree"] == 2

    # Multi-perforation centroid extraction matches mean centroid of W_in[k].cells
    for k, w in enumerate(W):
        expected_xyz = np.mean(model_ref.G.cells.centroids[w.cells], axis=0)
        assert np.allclose(
            [def_15.graph.x_data[k], def_15.graph.y_data[k], def_15.graph.z_data[k]],
            expected_xyz,
            rtol=1e-12,
            atol=1e-12,
        )
        assert def_15.W[k].cells.size == 1
        assert int(def_15.W[k].cells[0]) == k


def test_r1_large_wellbore_radius_and_forward_parity() -> None:
    # Verify L_cell = max(10.0, 200.0 * r_max) prevents re < r_w failure even for r_w = 0.6 m
    model_true, W, sched = _make_2x2_reference_setup(well_radius=0.6, n_steps=6, dt_days=10.0)
    net = build_dead_end_free_gpsnet(
        model_true,
        W,
        injectors=[0, 1],
        producers=[2, 3],
        nc=6,
        well_pv_fraction=0.05,
        p0=100.0 * barsa,
        s0=[0.2, 0.8],
    )
    assert net.model.G.cells.volumes[0] >= (200.0 * 0.6) ** 3 * 0.999
    assert net.well_pv_fraction == pytest.approx(0.05)

    setup = dead_end_free_simulation_setup(net, sched)
    ws_ad, states_ad, rep_ad = simulate_schedule_ad(setup.state0, setup.model, setup.schedule)
    ws_fast, states_fast, rep_fast = fast_simulate_schedule_ad(
        setup.state0, setup.model, setup.schedule
    )
    assert not rep_ad["Failure"]
    assert not rep_fast["Failure"]

    for s_a, s_f in zip(states_ad, states_fast):
        assert np.allclose(s_a.pressure, s_f.pressure, rtol=1e-10, atol=1e-6)
        assert np.allclose(s_a.s, s_f.s, rtol=1e-10, atol=1e-10)
    for wl_a, wl_f in zip(ws_ad, ws_fast):
        for wa, wf in zip(wl_a, wl_f):
            assert np.isclose(wa.qWs, wf.qWs, rtol=1e-9, atol=1e-12)
            assert np.isclose(wa.qOs, wf.qOs, rtol=1e-9, atol=1e-12)
            assert np.isclose(wa.pressure, wf.pressure, rtol=1e-9, atol=1e-6)

    err_w, err_o = _compute_global_mass_balance_errors(
        setup.state0, states_fast, setup.model, setup.schedule
    )
    assert err_w < 1e-8
    assert err_o < 1e-8


def test_r2_dual_and_k_channel_parallel_edges_symmetry_breaking() -> None:
    model_true, W, sched = _make_2x2_reference_setup(n_steps=6, dt_days=15.0)

    # Mode A: (injectors/producers, n_channels=2)
    net_dual = build_dead_end_free_gpsnet(
        model_true,
        W,
        injectors=[0, 1],
        producers=[2, 3],
        nc=5,
        n_channels=2,
        p0=100.0 * barsa,
        s0=[0.18, 0.82],
    )
    rep = net_dual.validate_dead_end_free()
    assert rep["n_edges"] == 8
    assert rep["n_wells"] == 4
    assert rep["n_interior_cells"] == 24
    assert rep["nc_total"] == 28

    # Parallel edges preserved without deduplication & distinct T, pv at iter 0
    assert net_dual.graph.end_nodes.shape == (8, 2)
    assert np.array_equal(net_dual.graph.end_nodes[0], net_dual.graph.end_nodes[1])
    assert net_dual.graph.edge_specs[0].channel_name == "fast"
    assert net_dual.graph.edge_specs[1].channel_name == "slow"
    assert net_dual.graph.T[0] > net_dual.graph.T[1]
    assert net_dual.graph.pv[0] < net_dual.graph.pv[1]

    # Mode B: explicit duplicate edges without n_channels>1
    dup_edges = np.array([[0, 2], [0, 2], [1, 3]], dtype=np.intp)
    net_dup = build_dead_end_free_gpsnet(
        model_true,
        W,
        edges=dup_edges,
        nc=5,
        p0=100.0 * barsa,
        s0=[0.18, 0.82],
    )
    assert net_dup.graph.num_edges == 3
    assert net_dup.graph.T[0] > net_dup.graph.T[1]
    assert net_dup.graph.pv[0] < net_dup.graph.pv[1]
    assert net_dup.graph.edge_specs[2].channel_name == "main"

    # Mode C: K=3 channels
    net_k3 = build_dead_end_free_gpsnet(
        model_true,
        W,
        edges=np.array([[0, 2], [1, 3]], dtype=np.intp),
        nc=4,
        n_channels=3,
        p0=100.0 * barsa,
        s0=[0.18, 0.82],
    )
    assert net_k3.graph.num_edges == 6
    assert net_k3.graph.T[0] > net_k3.graph.T[1] > net_k3.graph.T[2]
    assert net_k3.graph.pv[0] < net_k3.graph.pv[1] < net_k3.graph.pv[2]

    # Verify non-degenerate, distinct adjoint gradients between fast & slow channels at iter 0
    setup = dead_end_free_simulation_setup(net_dual, sched)
    adp = FastOilWaterAdapter(setup.model)
    _, states, rep_sim = fast_simulate_schedule_ad(
        setup.state0, setup.model, setup.schedule, adapter=adp
    )
    assert not rep_sim["Failure"]

    def _rhs(step: int, state: Any, dt: float, wells: Any) -> np.ndarray:
        nw = len(state.well_sol)
        rhs = np.zeros(2 * adp.nc + 3 * nw, dtype=np.float64)
        for k, ws in enumerate(state.well_sol):
            if ws.sign < 0:
                rhs[2 * adp.nc + k] = -dt
                rhs[2 * adp.nc + nw + k] = -0.5 * dt
        return rhs

    adj = fast_adjoint_multi_rhs(
        setup.state0,
        states,
        setup.model,
        setup.schedule,
        _rhs,
        adapter=adp,
        compute_edge_trans_grad=True,
        edge_face_ix=net_dual.graph.face_ix,
        compute_pv_grad=True,
        cell_ix_lumps=net_dual.graph.cell_ix,
    )
    d_t = adj["dJ_dlnT_edge"][:, 0]
    d_pv = adj["dJ_dpv_edge"][:, 0]
    assert abs(d_t[0] - d_t[1]) > 1e-10
    assert abs(d_pv[0] - d_pv[1]) > 1e-10


def test_r3_aquifer_spec_validation_and_compressibility_guard() -> None:
    model_true, W, _ = _make_2x2_reference_setup()

    with pytest.raises(ValueError, match="pv_aq"):
        AquiferSpec(pv_aq=0.0, T_aq=1e-12)
    with pytest.raises(ValueError, match="pv_aq"):
        AquiferSpec(pv_aq=-10.0, T_aq=1e-12)
    with pytest.raises(ValueError, match="T_aq"):
        AquiferSpec(pv_aq=1e5, T_aq=0.0)
    with pytest.raises(ValueError, match="T_aq"):
        AquiferSpec(pv_aq=1e5, T_aq=[1e-12, -1e-12])
    with pytest.raises(ValueError, match="sW0_aq"):
        AquiferSpec(pv_aq=1e5, T_aq=1e-12, sW0_aq=1.2)
    with pytest.raises(ValueError, match="targets"):
        AquiferSpec(pv_aq=1e5, T_aq=1e-12, targets=[])
    with pytest.raises(ValueError, match="duplicate"):
        AquiferSpec(pv_aq=1e5, T_aq=1e-12, targets=[2, 2])

    # Mismatched T_aq length vs resolved targets
    with pytest.raises(ValueError, match="length"):
        build_dead_end_free_gpsnet(
            model_true,
            W,
            injectors=[0, 1],
            producers=[2, 3],
            nc=4,
            aquifer=AquiferSpec(pv_aq=1e6, T_aq=[1e-12, 2e-12, 3e-12], targets="producers"),
        )

    # Out-of-range targets
    with pytest.raises(ValueError, match="targets"):
        build_dead_end_free_gpsnet(
            model_true,
            W,
            injectors=[0, 1],
            producers=[2, 3],
            nc=4,
            aquifer=AquiferSpec(pv_aq=1e6, T_aq=1e-12, targets=[0, 99]),
        )

    # targets="producers" when no producer wells exist
    W_inj_only = [_copy_well(W[0]), _copy_well(W[1])]
    with pytest.raises(ValueError, match="producer"):
        build_dead_end_free_gpsnet(
            model_true,
            W_inj_only,
            edges=np.array([[0, 1]], dtype=np.intp),
            nc=4,
            aquifer=AquiferSpec(pv_aq=1e6, T_aq=1e-12, targets="producers"),
        )

    # Deterministic compressibility check when cW == 0 and cR == 0
    incomp_fluid = init_simple_adi_fluid(
        phases="WO",
        mu=[1.0 * centi * poise, 2.0 * centi * poise],
        rho=[1000.0, 800.0],
        n=[2.0, 2.0],
        c=[0.0, 0.0],
        p_ref=100.0 * barsa,
        c_r=None,
    )
    with pytest.raises(ValueError, match="compressibility"):
        build_dead_end_free_gpsnet(
            model_true,
            W,
            injectors=[0, 1],
            producers=[2, 3],
            nc=4,
            fluid=incomp_fluid,
            aquifer=AquiferSpec(pv_aq=1e6, T_aq=1e-12, allow_incompressible=False),
        )

    # allow_incompressible=True explicitly allows override
    net_incomp = build_dead_end_free_gpsnet(
        model_true,
        W,
        injectors=[0, 1],
        producers=[2, 3],
        nc=4,
        fluid=incomp_fluid,
        aquifer=AquiferSpec(pv_aq=1e6, T_aq=1e-12, allow_incompressible=True),
    )
    assert net_incomp.has_aquifer


def test_r3_virtual_aquifer_internal_mass_conservation_and_influx() -> None:
    model_true, W, sched = _make_2x2_reference_setup(
        n_steps=8, dt_days=20.0, inj_rate_m3d=4.0, prod_bhp_bar=70.0
    )
    T_ref = float(150.0 * milli * darcy * 20.0 / 50.0)
    aq = AquiferSpec(pv_aq=5.0e6, T_aq=[0.5 * T_ref, 0.8 * T_ref], targets="producers")
    net = build_dead_end_free_gpsnet(
        model_true,
        W,
        injectors=[0, 1],
        producers=[2, 3],
        nc=5,
        n_channels=2,
        aquifer=aq,
        p0=100.0 * barsa,
        s0=[0.18, 0.82],
    )
    rep_topo = net.validate_dead_end_free()
    assert rep_topo["n_aquifer_cells"] == 1
    assert rep_topo["n_aquifer_faces"] == 2
    assert rep_topo["nc_total"] == 29
    assert rep_topo["nf_total"] == 8 * 4 + 2

    setup = dead_end_free_simulation_setup(net, sched)
    for ctrl in setup.schedule.control:
        assert ctrl.bc is None
        assert ctrl.src is None

    _, states_ad, rep_ad = simulate_schedule_ad(setup.state0, setup.model, setup.schedule)
    _, states_fast, rep_fast = fast_simulate_schedule_ad(
        setup.state0, setup.model, setup.schedule
    )
    assert not rep_ad["Failure"]
    assert not rep_fast["Failure"]

    for name, states in (("TwoPhaseOilWaterModel", states_ad), ("FastOilWaterAdapter", states_fast)):
        err_w, err_o = _compute_global_mass_balance_errors(
            setup.state0, states, setup.model, setup.schedule
        )
        assert err_w < 1e-8, f"{name} water mass balance err {err_w}"
        assert err_o < 1e-8, f"{name} oil mass balance err {err_o}"

    # Verify positive natural water influx out of aquifer cell and exact aquifer-only balance
    adp = FastOilWaterAdapter(setup.model)
    aq_c = int(net.graph.aquifer_cell_ix[0])
    aq_f = net.graph.aquifer_face_ix
    T_aq = np.asarray(setup.model.operators.T, dtype=np.float64)[aq_f]
    c1_aq = adp.c1[aq_f]
    c2_aq = adp.c2[aq_f]
    assert np.all(c1_aq == aq_c)

    dts = np.asarray(setup.schedule.step.val, dtype=np.float64)
    v_aq_out = 0.0
    for step, st in enumerate(states_fast):
        pr = adp._eval_state_props(st.pressure, st.s[:, 0])
        dpW = (pr["pW"][c2_aq] - pr["pW"][c1_aq]) - 0.5 * (
            pr["rhoW"][c1_aq] + pr["rhoW"][c2_aq]
        ) * adp.gdz[aq_f]
        ucw = np.where(dpW <= 0.0, c1_aq, c2_aq)
        bWvW_aq = -pr["bW"][ucw] * pr["mobW"][ucw] * T_aq * dpW
        v_aq_out += float(dts[step]) * float(np.sum(bWvW_aq))

    pr0 = adp._eval_state_props(setup.state0.pressure, setup.state0.s[:, 0])
    pr_end = adp._eval_state_props(states_fast[-1].pressure, states_fast[-1].s[:, 0])
    m_aq_0 = float(pr0["pv"][aq_c] * pr0["bW"][aq_c] * setup.state0.s[aq_c, 0])
    m_aq_end = float(pr_end["pv"][aq_c] * pr_end["bW"][aq_c] * states_fast[-1].s[aq_c, 0])
    aq_err = abs((m_aq_end - m_aq_0) + v_aq_out) / max(m_aq_0, abs(v_aq_out), 1.0)
    assert v_aq_out > 1.0  # Substantial natural water influx under drawdown
    assert aq_err < 1e-8


@pytest.mark.parametrize("lump_T", [False, True])
def test_r2_r3_exact_finite_difference_gradients_dual_channel_and_aquifer(lump_T: bool) -> None:
    model_true, W, sched = _make_2x2_reference_setup(
        n_steps=5, dt_days=20.0, inj_rate_m3d=6.0, prod_bhp_bar=75.0
    )
    T_ref = float(150.0 * milli * darcy * 20.0 / 50.0)
    aq = AquiferSpec(
        pv_aq=2.0e6,
        T_aq=(0.55 * T_ref if lump_T else [0.4 * T_ref, 0.7 * T_ref]),
        targets="producers",
        lump_T=lump_T,
    )
    net = build_dead_end_free_gpsnet(
        model_true,
        W,
        injectors=[0, 1],
        producers=[2, 3],
        nc=4,
        n_channels=2,
        aquifer=aq,
        p0=100.0 * barsa,
        s0=[0.18, 0.82],
    )
    setup = dead_end_free_simulation_setup(net, sched)
    setup.model.tol_cnv = 1e-10
    setup.model.tol_mb = 1e-12
    setup.model.tol_well = 1e-12

    # Generate synthetic target data from perturbed model so objective & gradients are nonzero
    setup_obs = setup.copy()
    setup_obs.model.operators.T *= 1.35
    setup_obs.model.operators.pv *= 0.85
    _, obs_states, rep_obs = fast_simulate_schedule_ad(
        setup_obs.state0, setup_obs.model, setup_obs.schedule
    )
    assert not rep_obs["Failure"]

    obs_data = ObservedWellData.from_states(obs_states)
    obj = RobustHistoryMatchObjective(obs_data, fw_weight=0.5, loss_type="l2")

    ce, cix = net.get_mapping("cells")
    fe, fix = net.get_mapping("faces")
    aq_ce, aq_cix = net.get_mapping("aquifer_cells")
    aq_fe, aq_fix = net.get_mapping("aquifer_faces")

    p_pv = ModelParameter(setup, name="porevolume", scaling="linear", lumping=ce, subset=cix, relative_limits=(0.05, 5.0))
    p_wi = ModelParameter(setup, name="conntrans", scaling="log", relative_limits=(0.01, 20.0))
    p_t = ModelParameter(setup, name="transmissibility", scaling="log", lumping=fe, subset=fix, relative_limits=(0.01, 50.0))

    p_aq_pv = ModelParameter(setup, name="porevolume", scaling="log", lumping=aq_ce, subset=aq_cix, relative_limits=(0.01, 100.0))
    p_aq_pv.name = "aquifer_pv"
    p_aq_t = ModelParameter(setup, name="transmissibility", scaling="log", lumping=aq_fe, subset=aq_fix, relative_limits=(1e-4, 100.0))
    p_aq_t.name = "aquifer_trans"

    params = [p_pv, p_wi, p_t, p_aq_pv, p_aq_t]
    p0_scaled = net.get_scaled_parameter_vector(setup, params)

    # Check get_scaled_parameter_vector handles aquifer_pv & aquifer_trans cleanly
    expected_len = net.graph.num_edges + len(W) + net.graph.num_edges + 1 + (1 if lump_T else 2)
    assert p0_scaled.size == expected_len

    # Evaluate forward & fast_adjoint_multi_rhs at p0_scaled
    adp = FastOilWaterAdapter(setup.model)
    _, states, rep = fast_simulate_schedule_ad(
        setup.state0, setup.model, setup.schedule, adapter=adp
    )
    assert not rep["Failure"]
    j0 = obj.evaluate(states, setup.schedule)

    all_cell_groups = list(net.graph.cell_ix) + [net.graph.aquifer_cell_ix]
    if lump_T:
        all_face_groups = list(net.graph.face_ix) + [net.graph.aquifer_face_ix]
    else:
        all_face_groups = list(net.graph.face_ix) + [
            np.array([int(f)], dtype=np.intp) for f in net.graph.aquifer_face_ix
        ]

    adj = fast_adjoint_multi_rhs(
        setup.state0,
        states,
        setup.model,
        setup.schedule,
        lambda step, st, dt, wells: obj.step_partials(step, st, setup.schedule, nc=adp.nc),
        adapter=adp,
        compute_edge_trans_grad=True,
        edge_face_ix=all_face_groups,
        compute_pv_grad=True,
        cell_ix_lumps=all_cell_groups,
        compute_wi_grad=True,
    )

    E = net.graph.num_edges
    g_pv_phys = adj["dJ_dpv_edge"][:E, 0]
    g_aq_pv_phys = adj["dJ_dpv_edge"][E:, 0]
    g_wi_phys = adj["dJ_dwi_well"][:, 0]
    g_t_phys = adj["dJ_dlnT_edge"][:E, 0] / np.maximum(p_t.get_parameter(setup), 1e-300)
    g_aq_t_phys = adj["dJ_dlnT_edge"][E:, 0] / np.maximum(p_aq_t.get_parameter(setup), 1e-300)

    grad_fast_scaled = np.concatenate(
        [
            p_pv.scale_gradient(g_pv_phys, p_pv.get_parameter(setup)),
            p_wi.scale_gradient(g_wi_phys, p_wi.get_parameter(setup)),
            p_t.scale_gradient(g_t_phys, p_t.get_parameter(setup)),
            p_aq_pv.scale_gradient(g_aq_pv_phys, p_aq_pv.get_parameter(setup)),
            p_aq_t.scale_gradient(g_aq_t_phys, p_aq_t.get_parameter(setup)),
        ]
    )

    # Also verify compute_sensitivities_adjoint_ad matches fast_adjoint_multi_rhs
    sens_ad = compute_sensitivities_adjoint_ad(
        setup,
        states,
        params,
        lambda tstep, model, st: obj(
            model, states, setup.schedule, compute_partials=True, t_step=tstep, state=st, from_states=False
        ),
    )
    grad_ad_scaled = np.concatenate(
        [p.scale_gradient(sens_ad[p.name], p.get_parameter(setup)) for p in params]
    )
    assert np.allclose(grad_fast_scaled, grad_ad_scaled, rtol=1e-6, atol=1e-10)

    # Central finite-difference verification across all parameter groups
    eps = 1e-6
    grad_fd = np.zeros_like(p0_scaled)
    for idx in range(p0_scaled.size):
        def _eval_at(pv_vec: np.ndarray) -> float:
            s_work = setup.copy()
            off = 0
            for p in params:
                chunk = pv_vec[off : off + p.n_param]
                off += p.n_param
                p.set_parameter(s_work, p.unscale(chunk))
            _, st_w, rep_w = fast_simulate_schedule_ad(s_work.state0, s_work.model, s_work.schedule)
            assert not rep_w["Failure"]
            return obj.evaluate(st_w, s_work.schedule)

        p_plus = p0_scaled.copy()
        p_plus[idx] += eps
        p_minus = p0_scaled.copy()
        p_minus[idx] -= eps
        grad_fd[idx] = (_eval_at(p_plus) - _eval_at(p_minus)) / (2.0 * eps)

    rel_err = np.abs(grad_fast_scaled - grad_fd) / np.maximum(np.abs(grad_fd), 1e-12)
    assert np.all(rel_err < 1e-4), f"Max FD rel_err={np.max(rel_err)}:\nfast={grad_fast_scaled}\nfd={grad_fd}"
    # Ensure aquifer gradients are strictly active (non-zero)
    n_aq_start = p_pv.n_param + p_wi.n_param + p_t.n_param
    assert np.max(np.abs(grad_fast_scaled[n_aq_start:])) > 1e-8
    assert j0 > 0.0


def test_extract_subgraph_and_gpsnet_calibrator_diagnostics_compatibility() -> None:
    model_true, W, sched = _make_2x2_reference_setup(n_steps=6, dt_days=15.0)
    aq = AquiferSpec(pv_aq=3.0e6, T_aq=1e-12, targets="producers", lump_T=True)
    net = build_dead_end_free_gpsnet(
        model_true,
        W,
        injectors=[0, 1],
        producers=[2, 3],
        nc=5,
        n_channels=2,
        aquifer=aq,
        p0=100.0 * barsa,
        s0=[0.2, 0.8],
    )
    setup = dead_end_free_simulation_setup(net, sched)

    # 1. Compatibility with existing GPSNetCalibrator (no modifications to calibration.py)
    setup_obs = setup.copy()
    setup_obs.model.operators.T *= 1.5
    _, obs_states, _ = fast_simulate_schedule_ad(
        setup_obs.state0, setup_obs.model, setup_obs.schedule
    )
    obs = ObservedWellData.from_states(obs_states)
    obj = RobustHistoryMatchObjective(obs, fw_weight=0.5, loss_type="huber")

    cal = GPSNetCalibrator(net, setup, obj)
    res = cal.run(maxiter=4, maxfun=8)
    assert res.success
    assert res.misfit_opt < res.misfit_init

    # 2. Compatibility with diagnose_interwell_channels
    diag = diagnose_interwell_channels(
        res.opt_setup.state0,
        res.opt_states,
        res.opt_setup.model,
        res.opt_setup.schedule,
        net,
    )
    assert len(diag["table_unsorted"]) == 8
    assert diag["dNPV_dlnT"].shape == (8,)

    # 3. extract_subgraph preserves well_pv, fluid, aquifer, and validates invariants
    custom_fluid = _make_compressible_fluid(with_pcow=False, c_r=2e-5 / barsa)
    kept_connected = [0, 2, 5, 6]  # connects all 4 wells (0->2, 0->3, 1->2, 1->3)
    sub_net, sub_setup = net.extract_subgraph(
        kept_connected,
        fluid=custom_fluid,
        base_setup=res.opt_setup,
        allow_disconnected_wells=False,
    )
    assert sub_setup is not None
    sub_rep = sub_net.validate_dead_end_free(allow_disconnected_wells=False)
    assert sub_rep["n_edges"] == 4
    assert sub_rep["n_aquifer_cells"] == 1
    assert sub_setup.model.fluid is custom_fluid
    assert np.allclose(
        sub_net.model.operators.pv[sub_net.graph.well_cells],
        net.model.operators.pv[net.graph.well_cells],
    )
    assert np.isclose(
        sub_setup.model.operators.pv[sub_net.graph.aquifer_cell_ix[0]],
        res.opt_setup.model.operators.pv[net.graph.aquifer_cell_ix[0]],
    )

    # Disconnecting well 1: must fail if allow_disconnected_wells=False, succeed if True
    kept_disconnect_w1 = [0, 2]  # only connects 0->2 and 0->3
    with pytest.raises(ValueError, match="Disconnected"):
        net.extract_subgraph(kept_disconnect_w1, allow_disconnected_wells=False)

    disc_net, _ = net.extract_subgraph(kept_disconnect_w1, allow_disconnected_wells=True)
    disc_rep = disc_net.validate_dead_end_free(allow_disconnected_wells=True)
    assert disc_rep["disconnected_wells"] == [1]


def test_r1_r2_custom_ratios_n_interior_and_single_target_aquifer() -> None:
    model_true, W, sched = _make_2x2_reference_setup(n_steps=4, dt_days=10.0)
    custom_xy = np.array([[0.0, 0.0], [0.0, 100.0], [100.0, 0.0], [100.0, 100.0]], dtype=np.float64)
    aq_single = AquiferSpec(pv_aq=1.0e6, T_aq=1e-12, targets=[2], p0_aq=102.0 * barsa, sW0_aq=1.0)
    net = build_dead_end_free_gpsnet(
        model_true,
        W,
        edges=np.array([[0, 2], [1, 3]], dtype=np.intp),
        n_interior=3,
        n_channels=[2, 1],
        channel_T_ratios=[[2.5, 0.5], [1.0]],
        channel_pv_ratios=[[0.3, 0.7], [1.0]],
        aquifer=aq_single,
        well_coords=custom_xy,
        p0=100.0 * barsa,
        s0=[0.15, 0.85],
    )
    rep = net.validate_dead_end_free()
    assert rep["valid"] is True
    assert rep["n_edges"] == 3
    assert rep["n_interior_cells"] == 9
    assert rep["n_aquifer_cells"] == 1
    assert rep["n_aquifer_faces"] == 1
    assert rep["n_deg1_non_well"] == 0
    assert net.nc == 5
    assert np.allclose(net.graph.x_data, custom_xy[:, 0])
    assert np.allclose(net.graph.y_data, custom_xy[:, 1])
    assert np.isclose(net.state0.pressure[net.graph.aquifer_cell_ix[0]], 102.0 * barsa)
    assert np.isclose(net.graph.T[0] / net.graph.T[1], 5.0)
    assert np.isclose(net.graph.pv[0] / net.graph.pv[1], 0.3 / 0.7)

    setup = dead_end_free_simulation_setup(net, sched)
    _, states, rep_sim = fast_simulate_schedule_ad(setup.state0, setup.model, setup.schedule)
    assert not rep_sim["Failure"]
    err_w, err_o = _compute_global_mass_balance_errors(setup.state0, states, setup.model, setup.schedule)
    assert err_w < 1e-8
    assert err_o < 1e-8

