"""Tests for Phase 2 Milestone M3: Waterflood split factors, CSV export, and plots."""

from __future__ import annotations

from pathlib import Path
from typing import Any, List, Tuple

import numpy as np
import pandas as pd
import pytest

from pymrst.ad import (
    ADIFluid,
    Schedule,
    TwoPhaseOilWaterModel,
    init_simple_adi_fluid,
    simple_schedule,
)
from pymrst.ad.adjoint import _copy_well
from pymrst.core import cart_grid, compute_geometry, make_rock, vertical_well
from pymrst.network import GPSNet, Network, gpsnet_simulation_setup
from pymrst.opt.fast_oilwater import fast_simulate_schedule_ad
from pymrst.opt.network_topology import (
    AquiferSpec,
    build_dead_end_free_gpsnet,
    dead_end_free_simulation_setup,
)
from pymrst.opt.split_factors import (
    SplitFactorResult,
    StageSpec,
    compute_waterflood_split_factors,
    export_split_factors_csv,
    make_time_stages,
    plot_network_topology,
    plot_split_factor_heatmaps,
)
from pymrst.units import barsa, centi, darcy, day, gravity_context, kilogram, meter, milli, poise


def _make_compressible_fluid(*, with_pcow: bool = True) -> ADIFluid:
    fluid = init_simple_adi_fluid(
        phases="WO",
        mu=[1.0 * centi * poise, 2.5 * centi * poise],
        rho=[1000.0 * kilogram / (meter ** 3), 820.0 * kilogram / (meter ** 3)],
        n=[2.0, 2.0],
        s_min=[0.1, 0.1],
        c=[4e-5 / barsa, 3e-5 / barsa],
        p_ref=100.0 * barsa,
        c_r=1e-5 / barsa,
    )
    if with_pcow:
        fluid.pcOW = lambda sW: 0.5 * barsa * ((1.0 - sW) ** 2)
    return fluid


def _make_2x2_reference(
    *,
    producers_first: bool = False,
    with_pcow: bool = True,
    n_steps: int = 9,
    dt_days: float = 20.0,
    inj_rate_m3d: float = 6.0,
    prod_bhp_bar: float = 72.0,
) -> Tuple[TwoPhaseOilWaterModel, List[Any], Schedule]:
    with gravity_context("reset", "off"):
        G = compute_geometry(cart_grid([6, 6, 2], [300.0, 300.0, 20.0]))
        rock = make_rock(G, 150.0 * milli * darcy, 0.22)
        fluid = _make_compressible_fluid(with_pcow=with_pcow)
        model_true = TwoPhaseOilWaterModel(
            G, rock, fluid, grav_vec=np.zeros(3, dtype=np.float64), tol_cnv=1e-9
        )

        W: List[Any] = []
        if not producers_first:
            W = vertical_well(
                W, G, rock, 0, 0, [0, 1], well_type="rate",
                val=inj_rate_m3d / day, comp_i=[1.0, 0.0], name="INJ1", sign=1,
            )
            W = vertical_well(
                W, G, rock, 0, 5, [0, 1], well_type="rate",
                val=(0.75 * inj_rate_m3d) / day, comp_i=[1.0, 0.0], name="INJ2", sign=1,
            )
            W = vertical_well(
                W, G, rock, 5, 0, [0, 1], well_type="bhp",
                val=prod_bhp_bar * barsa, comp_i=[0.0, 1.0], name="PROD1", sign=-1,
            )
            W = vertical_well(
                W, G, rock, 5, 5, [0, 1], well_type="bhp",
                val=(prod_bhp_bar - 3.0) * barsa, comp_i=[0.0, 1.0], name="PROD2", sign=-1,
            )
        else:
            W = vertical_well(
                W, G, rock, 5, 0, [0, 1], well_type="bhp",
                val=prod_bhp_bar * barsa, comp_i=[0.0, 1.0], name="PROD1", sign=-1,
            )
            W = vertical_well(
                W, G, rock, 5, 5, [0, 1], well_type="bhp",
                val=(prod_bhp_bar - 3.0) * barsa, comp_i=[0.0, 1.0], name="PROD2", sign=-1,
            )
            W = vertical_well(
                W, G, rock, 0, 0, [0, 1], well_type="rate",
                val=inj_rate_m3d / day, comp_i=[1.0, 0.0], name="INJ1", sign=1,
            )
            W = vertical_well(
                W, G, rock, 0, 5, [0, 1], well_type="rate",
                val=(0.75 * inj_rate_m3d) / day, comp_i=[1.0, 0.0], name="INJ2", sign=1,
            )

        dts = np.full(int(n_steps), float(dt_days) * day, dtype=np.float64)
        sched = simple_schedule(dts, W=W)
    return model_true, W, sched


def test_make_time_stages_partition_snapping_and_short_schedule() -> None:
    _, _, sched_9 = _make_2x2_reference(n_steps=9, dt_days=20.0)
    stages_def = make_time_stages(sched_9, n_stages=3)
    assert len(stages_def) == 3
    assert [(s.start_step, s.end_step) for s in stages_def] == [(0, 3), (3, 6), (6, 9)]
    assert stages_def[0].start_day == pytest.approx(0.0)
    assert stages_def[-1].end_day == pytest.approx(180.0)

    # Explicit stage_days with non-exact boundary snapping
    _, _, sched_120 = _make_2x2_reference(n_steps=12, dt_days=30.0)
    stages_snap = make_time_stages(
        sched_120,
        stage_days=[(0.0, 125.0), (125.0, 235.0), (235.0, 360.0)],
        stage_names=["early", "mid", "late"],
    )
    assert [s.name for s in stages_snap] == ["early", "mid", "late"]
    assert stages_snap[0].start_step == 0
    assert stages_snap[0].end_step == stages_snap[1].start_step == 4
    assert stages_snap[1].end_step == stages_snap[2].start_step == 8
    assert stages_snap[2].end_step == 12
    assert stages_snap[0].end_day == pytest.approx(120.0)
    assert stages_snap[1].end_day == pytest.approx(240.0)
    assert stages_snap[2].end_day == pytest.approx(360.0)

    # n_steps < n_stages graceful handling
    _, _, sched_2 = _make_2x2_reference(n_steps=2, dt_days=15.0)
    stages_short = make_time_stages(sched_2, n_stages=4)
    assert len(stages_short) == 2
    assert [(s.start_step, s.end_step) for s in stages_short] == [(0, 1), (1, 2)]

    with pytest.raises(ValueError, match="n_stages"):
        make_time_stages(sched_9, n_stages=0)


@pytest.mark.parametrize("phase", ["water", "liquid"])
def test_split_factors_dual_channel_and_aquifer(phase: str) -> None:
    model_true, W, sched = _make_2x2_reference(
        producers_first=False, with_pcow=True, n_steps=9, dt_days=25.0, inj_rate_m3d=12.0, prod_bhp_bar=70.0
    )
    T_ref = float(150.0 * milli * darcy * 20.0 / 50.0)
    aq = AquiferSpec(
        pv_aq=4.0e6,
        T_aq=[0.05 * T_ref, 0.08 * T_ref],
        targets="producers",
        lump_T=False,
    )
    net = build_dead_end_free_gpsnet(
        model_true,
        W,
        injectors=[0, 1],
        producers=[2, 3],
        nc=5,
        n_channels=2,
        aquifer=aq,
        p0=100.0 * barsa,
        s0=[0.22, 0.78],
    )
    setup = dead_end_free_simulation_setup(net, sched)
    setup.model.tol_cnv = 1e-10
    setup.model.tol_mb = 1e-12
    setup.model.tol_well = 1e-12

    _, states, rep = fast_simulate_schedule_ad(
        setup.state0, setup.model, setup.schedule
    )
    assert not rep["Failure"]

    res = compute_waterflood_split_factors(
        states,
        setup.model,
        net,
        setup.schedule,
        state0=setup.state0,
        n_stages=3,
        phase=phase,
        include_aquifer=True,
    )
    assert isinstance(res, SplitFactorResult)
    assert res.inj_names == ["INJ1", "INJ2"]
    assert res.prod_names == ["PROD1", "PROD2"]
    assert res.source_names == ["INJ1", "INJ2", "AQUIFER"]
    assert res.has_aquifer is True
    assert res.phase == phase

    expected_regimes = ["static_trans", "stage_1", "stage_2", "stage_3", "full_cycle"]
    assert list(res.regimes.keys()) == expected_regimes

    for reg_name in expected_regimes:
        rdata = res.regimes[reg_name]
        a_mat = rdata["inj_to_prod"]
        b_mat = rdata["prod_from_source"]
        assert a_mat.shape == (2, 2)
        assert b_mat.shape == (2, 3)
        assert np.all(a_mat >= 0.0)
        assert np.all(b_mat >= 0.0)
        assert np.allclose(np.sum(a_mat, axis=1), 1.0, atol=1e-9)
        assert np.allclose(np.sum(b_mat, axis=1), 1.0, atol=1e-9)

    # Conservation checks
    chk = res.conservation_checks
    assert chk["max_inj_row_sum_err"] < 1e-9
    assert chk["max_prod_row_sum_err"] < 1e-9
    assert chk["aquifer_mass_balance_err"] < 1e-8
    assert chk["max_well_node_water_residual"] < 1e-6
    assert chk["max_well_node_oil_residual"] < 1e-6

    # Aquifer summary must always provide both water and liquid totals/shares
    aq_sum = res.aquifer_summary
    assert aq_sum["total_aquifer_water_m3"] > 1.0
    assert aq_sum["total_aquifer_liquid_m3"] >= aq_sum["total_aquifer_water_m3"] * 0.999
    assert 0.0 < aq_sum["aquifer_share_of_total_prod_water"] < 1.0
    assert 0.0 < aq_sum["aquifer_share_of_total_prod_liquid"] < 1.0
    assert set(aq_sum["per_producer_aquifer_m3"].keys()) == {"PROD1", "PROD2"}

    # Distinct fast vs slow channel entries in channel_summary
    assert len(res.channel_summary) == 8
    fast_rows = [r for r in res.channel_summary if r["channel_name"] == "fast"]
    slow_rows = [r for r in res.channel_summary if r["channel_name"] == "slow"]
    assert len(fast_rows) == 4
    assert len(slow_rows) == 4
    for fr, sr in zip(fast_rows, slow_rows):
        assert fr["static_conductance"] > sr["static_conductance"]
        assert fr["static_inj_share"] > sr["static_inj_share"]
        assert fr["cum_water_inj_end_m3"] > sr["cum_water_inj_end_m3"]
        assert fr["cum_liquid_prod_end_m3"] > sr["cum_liquid_prod_end_m3"]

    # include_aquifer=False omits AQUIFER from source_names while keeping row sums == 1.0
    res_no_aq = compute_waterflood_split_factors(
        states,
        setup.model,
        net,
        setup.schedule,
        state0=setup.state0,
        n_stages=3,
        phase=phase,
        include_aquifer=False,
    )
    assert res_no_aq.has_aquifer is False
    assert res_no_aq.source_names == ["INJ1", "INJ2"]
    assert res_no_aq.regimes["full_cycle"]["prod_from_source"].shape == (2, 2)
    assert np.allclose(
        np.sum(res_no_aq.regimes["full_cycle"]["prod_from_source"], axis=1), 1.0, atol=1e-9
    )


def test_split_factors_reversed_prod_inj_edges_and_lateral_edge() -> None:
    # Producers listed FIRST (0=PROD1, 1=PROD2), Injectors SECOND (2=INJ1, 3=INJ2)
    # Edges include reversed (prod, inj) pairs AND a lateral (inj, inj) edge (2, 3)
    model_true, W, sched = _make_2x2_reference(
        producers_first=True, with_pcow=False, n_steps=6, dt_days=20.0
    )
    edges = np.array(
        [
            [0, 2],  # PROD1 -> INJ1 (reversed!)
            [1, 2],  # PROD2 -> INJ1 (reversed!)
            [0, 3],  # PROD1 -> INJ2 (reversed!)
            [1, 3],  # PROD2 -> INJ2 (reversed!)
            [2, 3],  # INJ1 -> INJ2 (lateral same-type edge!)
        ],
        dtype=np.intp,
    )
    net = build_dead_end_free_gpsnet(
        model_true,
        W,
        edges=edges,
        nc=5,
        p0=100.0 * barsa,
        s0=[0.2, 0.8],
    )
    setup = dead_end_free_simulation_setup(net, sched)
    setup.model.tol_cnv = 1e-10
    setup.model.tol_mb = 1e-12
    setup.model.tol_well = 1e-12

    _, states, rep = fast_simulate_schedule_ad(
        setup.state0, setup.model, setup.schedule
    )
    assert not rep["Failure"]

    res = compute_waterflood_split_factors(
        states, setup.model, net, setup.schedule, state0=setup.state0, n_stages=2
    )
    assert res.inj_names == ["INJ1", "INJ2"]
    assert res.prod_names == ["PROD1", "PROD2"]
    assert res.source_names == ["INJ1", "INJ2"]

    for reg_name, rdata in res.regimes.items():
        assert np.allclose(np.sum(rdata["inj_to_prod"], axis=1), 1.0, atol=1e-9), reg_name
        assert np.allclose(np.sum(rdata["prod_from_source"], axis=1), 1.0, atol=1e-9), reg_name
        assert np.all(rdata["inj_outflow_raw"] > 0.0)
        assert np.all(rdata["prod_inflow_raw"] > 0.0)

    roles = [r["edge_role"] for r in res.channel_summary]
    assert roles.count("inj_to_prod") == 4
    assert roles.count("lateral_or_same_type") == 1
    assert res.channel_summary[-1]["edge_role"] == "lateral_or_same_type"
    assert res.channel_summary[-1]["full_cycle_inj_share"] == 0.0
    assert res.conservation_checks["max_well_node_water_residual"] < 1e-6


def test_split_factors_legacy_gpsnet_compatibility() -> None:
    model_true, W, sched = _make_2x2_reference(
        producers_first=True, with_pcow=False, n_steps=6, dt_days=20.0
    )
    Wnw = [_copy_well(w) for w in W]
    for wc, w in zip(Wnw, W):
        wc.cells = w.cells[-1:].copy()

    # Legacy Network canonicalizes edges to u < v, so with producers first, all edges are (prod, inj)!
    network = Network(Wnw, model_true.G, injectors=[2, 3], producers=[0, 1])
    legacy_net = GPSNet(
        model_true, network, W, nc=6, p0=100.0 * barsa, s0=[0.2, 0.8]
    )
    setup = gpsnet_simulation_setup(legacy_net, sched)
    setup.model.tol_cnv = 1e-10
    setup.model.tol_mb = 1e-12
    setup.model.tol_well = 1e-12

    _, states, rep = fast_simulate_schedule_ad(
        setup.state0, setup.model, setup.schedule
    )
    assert not rep["Failure"]

    res = compute_waterflood_split_factors(
        states, setup.model, legacy_net, setup.schedule, state0=setup.state0, n_stages=3
    )
    assert res.has_aquifer is False
    assert res.inj_names == ["INJ1", "INJ2"]
    assert res.prod_names == ["PROD1", "PROD2"]
    assert len(res.channel_summary) == 4
    assert all(r["edge_role"] == "inj_to_prod" for r in res.channel_summary)
    assert res.conservation_checks["max_inj_row_sum_err"] < 1e-9
    assert res.conservation_checks["max_prod_row_sum_err"] < 1e-9
    assert res.conservation_checks["max_well_node_water_residual"] < 1e-6


def test_export_csv_and_plots_dual_channel_and_coincident_layout(tmpdir: Any) -> None:
    tmp_path = Path(str(tmpdir))
    model_true, W, sched = _make_2x2_reference(
        producers_first=False, with_pcow=True, n_steps=6, dt_days=20.0, inj_rate_m3d=4.0, prod_bhp_bar=72.0
    )
    T_ref = float(150.0 * milli * darcy * 20.0 / 50.0)
    aq = AquiferSpec(pv_aq=3.0e6, T_aq=0.6 * T_ref, targets="producers", lump_T=True)
    net = build_dead_end_free_gpsnet(
        model_true,
        W,
        edges=np.array([[0, 2], [0, 2], [1, 2], [1, 3], [0, 1]], dtype=np.intp),
        nc=5,
        aquifer=aq,
        p0=100.0 * barsa,
        s0=[0.2, 0.8],
    )
    setup = dead_end_free_simulation_setup(net, sched)
    _, states, rep = fast_simulate_schedule_ad(setup.state0, setup.model, setup.schedule)
    assert not rep["Failure"]

    res = compute_waterflood_split_factors(
        states, setup.model, net, setup.schedule, state0=setup.state0, n_stages=3
    )

    # 1. CSV Export & Pandas 0.23.4 validation
    csv_dir = tmp_path / "csv_out"
    paths = export_split_factors_csv(res, csv_dir, prefix="egg_")
    expected_keys = {
        "split_factors_long",
        "inj_to_prod_allocation",
        "prod_from_source_share",
        "channel_split_summary",
    }
    assert set(paths.keys()) == expected_keys
    for p in paths.values():
        assert p.exists()
        assert p.stat().st_size > 0

    df_long = pd.read_csv(str(paths["split_factors_long"]))
    assert list(df_long.columns) == [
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
    n_reg = len(res.regimes)
    assert len(df_long) == n_reg * (2 * 2 + 2 * 3)

    df_inj = pd.read_csv(str(paths["inj_to_prod_allocation"]))
    assert list(df_inj.columns) == ["regime", "injector", "PROD1", "PROD2", "row_sum"]
    assert len(df_inj) == n_reg * 2
    fc_inj_df = df_inj[df_inj["regime"] == "full_cycle"]
    assert np.allclose(
        fc_inj_df[["PROD1", "PROD2"]].values,
        res.regimes["full_cycle"]["inj_to_prod"],
        atol=1e-10,
    )

    df_prod = pd.read_csv(str(paths["prod_from_source_share"]))
    assert list(df_prod.columns) == [
        "regime",
        "producer",
        "INJ1",
        "INJ2",
        "AQUIFER",
        "row_sum",
    ]
    assert len(df_prod) == n_reg * 2
    fc_prod_df = df_prod[df_prod["regime"] == "full_cycle"]
    assert np.allclose(
        fc_prod_df[["INJ1", "INJ2", "AQUIFER"]].values,
        res.regimes["full_cycle"]["prod_from_source"],
        atol=1e-10,
    )

    df_chan = pd.read_csv(str(paths["channel_split_summary"]))
    assert len(df_chan) == 5
    assert list(df_chan["channel_name"].values)[:2] == ["fast", "slow"]

    # 2. Plots: normal topology, stage topology, coincident-coordinate fallback, and heatmaps
    topo_png = plot_network_topology(
        net, res, tmp_path / "topo_full.png", regime="full_cycle"
    )
    topo_stage_png = plot_network_topology(
        net, res, tmp_path / "topo_stage1.png", regime="stage_1"
    )
    coincident_xy = np.full((4, 2), 50.0, dtype=np.float64)
    topo_coincident_png = plot_network_topology(
        net, res, tmp_path / "topo_coincident.png", regime="full_cycle", well_xy=coincident_xy
    )
    heat_png = plot_split_factor_heatmaps(res, tmp_path / "heatmaps.png")

    for png in (topo_png, topo_stage_png, topo_coincident_png, heat_png):
        assert png.exists()
        raw = png.read_bytes()
        assert raw[:8] == b"\x89PNG\r\n\x1a\n"
        assert len(raw) > 5000

    # Partial coincidence guard + default prefix="" CSV export
    partial_xy = np.array([[0.0, 0.0], [0.0, 0.0], [100.0, 0.0], [100.0, 100.0]], dtype=np.float64)
    topo_partial_png = plot_network_topology(
        net, res, tmp_path / "topo_partial.png", regime="static_trans", well_xy=partial_xy
    )
    assert topo_partial_png.exists()
    assert topo_partial_png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

    default_paths = export_split_factors_csv(res, tmp_path / "csv_default")
    assert (tmp_path / "csv_default" / "split_factors_long.csv").exists()
    assert len(default_paths) == 4


def test_plot_topology_crossing_diagonals_and_external_legend(tmpdir: Any) -> None:
    tmp_path = Path(str(tmpdir))
    model_true, W, sched = _make_2x2_reference(
        producers_first=False, with_pcow=False, n_steps=4, dt_days=20.0, inj_rate_m3d=8.0, prod_bhp_bar=72.0
    )
    T_ref = float(150.0 * milli * darcy * 20.0 / 50.0)
    aq = AquiferSpec(pv_aq=3.0e6, T_aq=0.05 * T_ref, targets="producers", lump_T=True)
    net = build_dead_end_free_gpsnet(
        model_true,
        W,
        injectors=[0, 1],
        producers=[2, 3],
        nc=4,
        n_channels=2,
        aquifer=aq,
        p0=100.0 * barsa,
        s0=[0.2, 0.8],
    )
    setup = dead_end_free_simulation_setup(net, sched)
    _, states, rep = fast_simulate_schedule_ad(setup.state0, setup.model, setup.schedule)
    assert not rep["Failure"]

    res = compute_waterflood_split_factors(
        states, setup.model, net, setup.schedule, state0=setup.state0, n_stages=2
    )
    out_png = plot_network_topology(
        net, res, tmp_path / "dual_crossing.png", regime="full_cycle", min_show_share=0.005
    )
    assert out_png.exists()
    raw = out_png.read_bytes()
    assert raw[:8] == b"\x89PNG\r\n\x1a\n"
    assert len(raw) > 8000


def test_split_factors_inactive_injector_remains_zero() -> None:
    model_true, W, sched = _make_2x2_reference(
        producers_first=False, with_pcow=False, n_steps=4, dt_days=15.0
    )
    # Shut in INJ2 completely and set both producers to initial reservoir pressure (100 bar)
    W[1].status = False
    W[1].val = 0.0
    W[2].val = 100.0 * barsa
    W[3].val = 100.0 * barsa
    sched = simple_schedule(np.full(4, 15.0 * day, dtype=np.float64), W=W)

    net = build_dead_end_free_gpsnet(
        model_true,
        W,
        injectors=[0, 1],
        producers=[2, 3],
        nc=4,
        p0=100.0 * barsa,
        s0=[0.2, 0.8],
    )
    setup = dead_end_free_simulation_setup(net, sched)
    _, states, rep = fast_simulate_schedule_ad(setup.state0, setup.model, setup.schedule)
    assert not rep["Failure"]

    res = compute_waterflood_split_factors(
        states, setup.model, net, setup.schedule, state0=setup.state0, n_stages=2
    )
    fc = res.regimes["full_cycle"]
    assert np.isclose(fc["inj_row_sums"][0], 1.0, atol=1e-9)
    assert fc["inj_row_sums"][1] == 0.0
    assert np.all(fc["inj_to_prod"][1, :] == 0.0)
    assert res.conservation_checks["max_inj_row_sum_err"] < 1e-9
    assert res.conservation_checks["max_well_node_water_residual"] < 1e-6
