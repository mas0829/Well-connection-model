"""Black-box acceptance, mathematical parity, and closed-loop tests for Phase 3 (CLRM)."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pytest

from pymrst.ad import TwoPhaseOilWaterModel, init_simple_adi_fluid, simple_schedule
from pymrst.ad.adjoint import SimulationSetup
from pymrst.core import cart_grid, compute_geometry, init_state, make_rock, vertical_well
from pymrst.core.state import State, WellSol
from pymrst.network import GPSNet, Network, gpsnet_simulation_setup
from pymrst.opt import (
    FastOilWaterAdapter,
    GeologicalEnsemble,
    InjectorRateControlSpec,
    RealizationMember,
    build_perturbed_gpsnet_ensemble,
    evaluate_ensemble_member,
    fast_simulate_schedule_ad,
    make_ensemble_adjoint_ks_eval,
    npv_ow,
    project_controls_feasible,
    solve_ks_slsqp,
    step_production_metrics,
)
from pymrst.opt.assimilation import (
    MemberParameterTransform,
    WellObservationSpec,
    assimilate_ensemble_esmda,
    build_graph_localization,
    compute_data_mismatch,
    compute_observation_std,
    esmda_parameter_update,
    extract_well_observations,
    generate_synthetic_observations,
)
from pymrst.opt.clrm import (
    ClosedLoopConfig,
    evaluate_remaining_ensemble,
    evaluate_remaining_member,
    make_remaining_ensemble_adjoint_ks_eval,
    npv_ow_offset,
    optimize_receding_horizon,
    run_closed_loop_mpc,
    slice_control_spec,
    slice_schedule,
)
from pymrst.units import barsa, darcy, day, milli

REPO_ROOT = Path(__file__).resolve().parents[1]
CLRM_SCRIPT_PATH = REPO_ROOT / "benchmarks" / "run_egg_clrm.py"
CLRM_REPORT_DIR = REPO_ROOT / "reports" / "egg_clrm_123"

BASELINE_CORE_SHA256: Dict[str, str] = {
    "pymrst/ad/adi.py": "B35FC5EA4B82B335AD60D37DD1CD3F6081284B01EBFC6FDECB39087B3918CA2C",
    "pymrst/ad/adjoint.py": "E93D5A88948F793D5FE81FAE79CB0159C6AB556D01A92688340250C1728BA127",
    "pymrst/ad/fluid.py": "BC09012BAAC91D411A8CDB99AA3527765043B801FC6CB77A8D6D1694CF1FE73E",
    "pymrst/ad/oilwater.py": "28F0BFDF0ECEAC84F9FF6702BBE5CA897965464BA57B0191C6987626728F37EB",
    "pymrst/ad/operators.py": "AC4ACC2938BDB8A16331B8D8FFCCA42CE5162387587FB03ADF6801B01AC67D34",
    "pymrst/ad/solver.py": "1FD0057FC25FFD200C411DF6160A5E8A73F2ECE92304B5A3534ED004FA95E563",
    "pymrst/ad/__init__.py": "F1F9880C75E85A56372265C9C97AC8725BA18A6BEA0F63AB142B349EFD072FD0",
    "pymrst/network/gpsnet.py": "9AF54E5A212F96970A10D58A228F89784444416400574B410F8DF7764618D76C",
    "pymrst/network/network.py": "30F5EE279375B2EC7687C02E15079754ACD2361C8783C1744E253DEB3FA6DD23",
    "pymrst/network/__init__.py": "17386035DD30FBDE366BCB4BD4F611C65B88298B1182EB5F81DFEF1032EE8EB1",
}

EXPECTED_CLRM_PLOTS = (
    "01_clrm_vs_openloop_npv_and_cashflow.png",
    "02_field_rates_and_wct_redline.png",
    "03_assimilation_mismatch_and_param_spread.png",
    "04_forward_prediction_improvement.png",
    "05_clrm_adaptive_injector_schedules.png",
)

EXPECTED_PHASE3_EXPORTS = (
    "WellObservationSpec",
    "MemberParameterTransform",
    "extract_well_observations",
    "compute_observation_std",
    "generate_synthetic_observations",
    "compute_data_mismatch",
    "build_graph_localization",
    "esmda_parameter_update",
    "assimilate_ensemble_esmda",
    "ClosedLoopConfig",
    "slice_schedule",
    "slice_control_spec",
    "npv_ow_offset",
    "evaluate_remaining_member",
    "evaluate_remaining_ensemble",
    "make_remaining_ensemble_adjoint_ks_eval",
    "optimize_receding_horizon",
    "run_closed_loop_mpc",
)


# ---------------------------------------------------------------------------
# Fast mini-GPSNet and 2D fixtures
# ---------------------------------------------------------------------------


def _egg_econ() -> Dict[str, float]:
    return {
        "oil_price": 126.0,
        "water_prod_cost": 19.0,
        "water_inj_cost": 6.0,
        "discount_factor": 0.10,
    }


def _make_mini_gpsnet_base(
    *,
    n_steps: int = 10,
    dt_days: float = 20.0,
    nc_per_edge: int = 5,
    bhp_lim_bar: float = 420.0,
    base_rate_m3d: float = 50.0,
    edge_t_mult: Optional[Sequence[float]] = None,
    edge_pv_mult: Optional[Sequence[float]] = None,
    edges: Optional[np.ndarray] = None,
) -> Tuple[GPSNet, SimulationSetup]:
    G = compute_geometry(cart_grid([6, 6, 1], [300.0, 300.0, 15.0]))
    rock = make_rock(G, 180.0 * milli * darcy, 0.25)
    fluid = init_simple_adi_fluid(
        phases="WO",
        mu=[0.8e-3, 3.0e-3],
        rho=[1000.0, 820.0],
        n=[2.0, 2.0],
        c=[4e-9, 1e-8],
        p_ref=350.0 * barsa,
        c_r=2e-9,
        s_min=[0.1, 0.1],
    )
    model_true = TwoPhaseOilWaterModel(G, rock, fluid, tol_cnv=1e-7, tol_well=1e-8)
    W = vertical_well(
        [],
        G,
        rock,
        0,
        0,
        well_type="rate",
        val=base_rate_m3d / day,
        name="INJ1",
        comp_i=[1.0, 0.0],
        sign=1,
        lims={"rate": base_rate_m3d / day, "bhp": bhp_lim_bar * barsa},
    )
    W = vertical_well(
        W,
        G,
        rock,
        0,
        5,
        well_type="rate",
        val=base_rate_m3d / day,
        name="INJ2",
        comp_i=[1.0, 0.0],
        sign=1,
        lims={"rate": base_rate_m3d / day, "bhp": bhp_lim_bar * barsa},
    )
    W = vertical_well(
        W,
        G,
        rock,
        5,
        0,
        well_type="bhp",
        val=340.0 * barsa,
        name="PROD1",
        comp_i=[0.0, 1.0],
        sign=-1,
        lims={"bhp": 340.0 * barsa},
    )
    W = vertical_well(
        W,
        G,
        rock,
        5,
        5,
        well_type="bhp",
        val=340.0 * barsa,
        name="PROD2",
        comp_i=[0.0, 1.0],
        sign=-1,
        lims={"bhp": 340.0 * barsa},
    )
    if edges is None:
        # 2x2 bipartite graph:
        # edge 0: INJ1->PROD1, edge 1: INJ1->PROD2, edge 2: INJ2->PROD1, edge 3: INJ2->PROD2
        edges_arr = np.array([[0, 2], [0, 3], [1, 2], [1, 3]], dtype=np.intp)
    else:
        edges_arr = np.asarray(edges, dtype=np.intp)

    net = Network(W, G, edges=edges_arr)
    gpsnet = GPSNet(
        model_true,
        net,
        W,
        nc=int(nc_per_edge),
        p0=350.0 * barsa,
        s0=[0.1, 0.9],
        grav_vec=np.zeros(3, dtype=np.float64),
    )

    n_e = int(edges_arr.shape[0])
    t_mults = [2.0] * n_e if edge_t_mult is None else list(edge_t_mult)
    pv_mults = [1.2] * n_e if edge_pv_mult is None else list(edge_pv_mult)
    for e in range(n_e):
        gpsnet.model.operators.T[gpsnet.graph.face_ix[e]] *= float(t_mults[e])
        gpsnet.model.operators.pv[gpsnet.graph.cell_ix[e]] *= float(pv_mults[e])

    dts = np.full(int(n_steps), float(dt_days) * day, dtype=np.float64)
    sched = simple_schedule(dts, W=W)
    setup = gpsnet_simulation_setup(gpsnet, sched)
    return gpsnet, setup


def _make_mini_2d_setup(n_steps: int = 4, dt_days: float = 20.0) -> SimulationSetup:
    G = compute_geometry(cart_grid([4, 3, 1], [80.0, 60.0, 10.0]))
    rock = make_rock(G, 150.0 * milli * darcy, 0.22)
    fluid = init_simple_adi_fluid(
        phases="WO",
        mu=[1.0e-3, 2.5e-3],
        rho=[1000.0, 820.0],
        n=[2.0, 2.0],
        c=[4e-9, 1e-8],
        p_ref=200.0 * barsa,
        c_r=2e-9,
        s_min=[0.1, 0.1],
    )
    model = TwoPhaseOilWaterModel(G, rock, fluid, tol_cnv=1e-7, tol_well=1e-8)
    W = vertical_well(
        [],
        G,
        rock,
        0,
        0,
        well_type="rate",
        val=20.0 / day,
        name="INJ1",
        comp_i=[1.0, 0.0],
        sign=1,
        lims={"rate": 20.0 / day, "bhp": 280.0 * barsa},
    )
    W = vertical_well(
        W,
        G,
        rock,
        3,
        2,
        well_type="bhp",
        val=180.0 * barsa,
        name="PROD1",
        comp_i=[0.0, 1.0],
        sign=-1,
        lims={"bhp": 180.0 * barsa},
    )
    state0 = init_state(G, W, 200.0 * barsa, [0.1, 0.9])
    dts = np.full(int(n_steps), float(dt_days) * day, dtype=np.float64)
    sched = simple_schedule(dts, W=W)
    return SimulationSetup(state0=state0, model=model, schedule=sched)


def _clone_member(member: RealizationMember, idx: Optional[int] = None) -> RealizationMember:
    return RealizationMember(
        realization_id=str(member.realization_id),
        index=int(member.index if idx is None else idx),
        weight=float(member.weight),
        pv=member.pv.copy(),
        T=member.T.copy(),
        WI=[w.copy() for w in member.WI],
        perm_inc_path=member.perm_inc_path,
        metadata=dict(member.metadata),
    )


# ---------------------------------------------------------------------------
# 1. Core Solver Integrity
# ---------------------------------------------------------------------------


def test_core_solver_10_files_sha256_untouched():
    mismatches = {}
    for rel_path, expected in BASELINE_CORE_SHA256.items():
        fpath = REPO_ROOT / rel_path
        assert fpath.is_file(), "Missing core solver file: {}".format(fpath)
        h = hashlib.sha256()
        with open(str(fpath), "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
        actual = h.hexdigest().upper()
        if actual != expected.upper():
            mismatches[rel_path] = {"expected": expected, "actual": actual}
    assert not mismatches, "Core solver SHA-256 mismatch: {}".format(mismatches)


# ---------------------------------------------------------------------------
# 2. Parameter Transform & Observation Contracts
# ---------------------------------------------------------------------------


def test_parameter_transform_and_observation_contracts():
    # A. Mini-GPSNet MemberParameterTransform
    gpsnet, setup = _make_mini_gpsnet_base(n_steps=4, dt_days=20.0, nc_per_edge=5)
    tf = MemberParameterTransform(setup, gpsnet=gpsnet)
    # 4 edges pv + 4 wells WI + 4 edges T = 12 parameters
    assert tf.n_param == 12
    assert len(tf.param_groups) == 12
    assert tf.param_groups.count("pv") == 4
    assert tf.param_groups.count("wi") == 4
    assert tf.param_groups.count("T") == 4
    assert tf.param_entity_indices.shape == (12,)

    lo_log, hi_log = tf.log_bounds
    assert lo_log.shape == (12,) and hi_log.shape == (12,)
    assert np.all(np.isfinite(lo_log)) and np.all(np.isfinite(hi_log))
    assert np.all(lo_log < hi_log)

    ens = build_perturbed_gpsnet_ensemble(
        setup,
        gpsnet,
        n_members=4,
        n_train=4,
        n_test=0,
        seed=11,
        cv_pv=0.20,
        cv_wi=0.20,
        cv_t=0.35,
    )
    pv_orig = [m.pv.copy() for m in ens.members]
    T_orig = [m.T.copy() for m in ens.members]
    WI_orig = [[w.copy() for w in m.WI] for m in ens.members]

    M = tf.encode_ensemble(ens)
    assert M.shape == (12, 4)
    assert np.all(M >= lo_log[:, None] - 1e-12)
    assert np.all(M <= hi_log[:, None] + 1e-12)

    ens_rt = tf.decode_ensemble(ens, M)
    assert ens_rt is not ens
    for k, m_rt in enumerate(ens_rt.members):
        np.testing.assert_allclose(m_rt.pv, pv_orig[k], rtol=1e-12, atol=1e-15)
        np.testing.assert_allclose(m_rt.T, T_orig[k], rtol=1e-12, atol=1e-15)
        for w_rt, w_0 in zip(m_rt.WI, WI_orig[k]):
            np.testing.assert_allclose(w_rt, w_0, rtol=1e-12, atol=1e-15)

    # Verify input ensemble was never mutated
    for k, m0 in enumerate(ens.members):
        np.testing.assert_array_equal(m0.pv, pv_orig[k])
        np.testing.assert_array_equal(m0.T, T_orig[k])
        for w_cur, w_0 in zip(m0.WI, WI_orig[k]):
            np.testing.assert_array_equal(w_cur, w_0)

    # Strict box clamping on out-of-bounds latent vectors
    m_low = lo_log - 4.0
    m_high = hi_log + 4.0
    mem_low = tf.decode(m_low, ens.members[0])
    mem_high = tf.decode(m_high, ens.members[0])
    np.testing.assert_allclose(tf.encode(mem_low), lo_log, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(tf.encode(mem_high), hi_log, rtol=1e-12, atol=1e-12)

    # Subset encode/decode leaves unselected members cloned & unmodified
    M_sub = tf.encode_ensemble(ens, indices=[1, 3])
    assert M_sub.shape == (12, 2)
    ens_sub = tf.decode_ensemble(ens, M_sub + 0.05, indices=[1, 3])
    np.testing.assert_allclose(ens_sub.members[0].pv, pv_orig[0], rtol=1e-14)
    np.testing.assert_allclose(ens_sub.members[2].T, T_orig[2], rtol=1e-14)
    assert ens_sub.members[0] is not ens.members[0]

    # Non-uniform WI bounds mode
    tf_nonuni = MemberParameterTransform(setup, gpsnet=gpsnet, uniform_wi_bounds=False)
    assert tf_nonuni.n_param == 12

    # B. Generic (gpsnet=None) global and explicit region-lumped modes
    setup_2d = _make_mini_2d_setup(n_steps=3)
    tf_global = MemberParameterTransform(setup_2d, gpsnet=None)
    # 1 global pv + 2 wells WI + 1 active-face T = 4
    assert tf_global.n_param == 4
    W_2d = setup_2d.schedule.control[0].W or []
    mem_2d = RealizationMember(
        realization_id="G0",
        index=0,
        weight=1.0,
        pv=np.asarray(setup_2d.model.operators.pv, dtype=np.float64).copy(),
        T=np.asarray(setup_2d.model.operators.T, dtype=np.float64).copy(),
        WI=[np.asarray(w.WI, dtype=np.float64).copy() for w in W_2d],
    )
    m_2d = tf_global.encode(mem_2d)
    assert np.all(np.isfinite(m_2d))
    mem_2d_rt = tf_global.decode(m_2d + np.array([0.2, -0.1, 0.15, -0.25]), mem_2d)
    np.testing.assert_allclose(
        mem_2d_rt.pv / mem_2d.pv, np.exp(0.2), rtol=1e-12
    )
    # Zeroed faces (if any) stay untouched while positive faces scale cleanly
    pos_faces = mem_2d.T > 0.0
    np.testing.assert_allclose(
        mem_2d_rt.T[pos_faces] / mem_2d.T[pos_faces], np.exp(-0.25), rtol=1e-12
    )

    # Explicit cell_lumping and face_lumping
    nc_2d = int(setup_2d.model.G.cells.num)
    pos_face_idx = np.flatnonzero(mem_2d.T > 0.0)
    cell_lump = np.arange(nc_2d, dtype=np.intp) % 2
    face_lump = np.arange(pos_face_idx.size, dtype=np.intp) % 2
    tf_reg = MemberParameterTransform(
        setup_2d,
        gpsnet=None,
        cell_lumping=cell_lump,
        face_subset=pos_face_idx,
        face_lumping=face_lump,
    )
    assert tf_reg.n_param == 2 + 2 + 2
    m_reg = tf_reg.encode(mem_2d)
    mem_reg_rt = tf_reg.decode(m_reg, mem_2d)
    np.testing.assert_allclose(mem_reg_rt.pv, mem_2d.pv, rtol=1e-12)
    np.testing.assert_allclose(mem_reg_rt.T, mem_2d.T, rtol=1e-12)

    # C. WellObservationSpec & Observation Contracts
    # 2 injectors (sign=+1), 2 producers (sign=-1; PROD2 shut at step 1)
    def _mk_state(p_inj1: float, p_inj2: float, qo1: float, qw1: float, qo2: float, qw2: float, shut2: bool) -> State:
        ws = [
            WellSol(flux=np.empty(0), pressure=p_inj1 * barsa, qWs=50.0 / day, qOs=0.0, status=True, name="INJ1", type="rate", sign=1),
            WellSol(flux=np.empty(0), pressure=p_inj2 * barsa, qWs=60.0 / day, qOs=0.0, status=True, name="INJ2", type="rate", sign=1),
            WellSol(flux=np.empty(0), pressure=340.0 * barsa, qWs=-qw1 / day, qOs=-qo1 / day, status=True, name="PROD1", type="bhp", sign=-1),
            WellSol(flux=np.empty(0), pressure=340.0 * barsa, qWs=-qw2 / day, qOs=-qo2 / day, status=(not shut2), name="PROD2", type="bhp", sign=-1),
        ]
        return State(pressure=np.full(4, 350.0 * barsa), s=np.tile([0.1, 0.9], (4, 1)), flux=np.zeros(4), well_sol=ws)

    states_obs = [
        _mk_state(400.0, 410.0, 45.0, 0.0, 55.0, 5.0, shut2=False),
        _mk_state(405.0, 415.0, 40.0, 10.0, 0.0, 0.0, shut2=True),
    ]
    obs_spec = WellObservationSpec(
        channels=("prod_qo", "prod_qw", "inj_bhp", "prod_bhp", "inj_qw", "fwct"),
        sigma_qo_m3d=2.5,
        sigma_qw_m3d=3.0,
        sigma_bhp_bar=1.0,
        sigma_wct=0.02,
        rel_sigma_qo=0.03,
        rel_sigma_qw=0.03,
        rel_sigma_bhp=0.0,
        step_stride=1,
        include_shut_wells=False,
    )
    ext = extract_well_observations(states_obs, obs_spec)
    # Per step: 2 prod_qo + 2 prod_qw + 2 inj_bhp + 2 prod_bhp + 2 inj_qw + 1 fwct = 11 -> 22 total
    assert ext["values"].shape == (22,)
    assert ext["valid_mask"].shape == (22,)
    assert len(ext["channel_types"]) == 22
    assert ext["well_indices"].shape == (22,)
    assert ext["step_indices"].shape == (22,)

    # Check exact step-0 values in SI units
    # Order per step: (prod_qo[2,3], prod_qw[2,3], inj_bhp[0,1], prod_bhp[2,3], inj_qw[0,1], fwct[-1])
    np.testing.assert_allclose(ext["values"][0:2], [45.0 / day, 55.0 / day], rtol=1e-12)
    np.testing.assert_allclose(ext["values"][2:4], [0.0, 5.0 / day], rtol=1e-12)
    np.testing.assert_allclose(ext["values"][4:6], [400.0 * barsa, 410.0 * barsa], rtol=1e-12)
    np.testing.assert_allclose(ext["values"][6:8], [340.0 * barsa, 340.0 * barsa], rtol=1e-12)
    np.testing.assert_allclose(ext["values"][8:10], [50.0 / day, 60.0 / day], rtol=1e-12)
    assert ext["values"][10] == pytest.approx(5.0 / 105.0, abs=1e-12)
    assert ext["well_indices"][10] == -1
    assert np.all(ext["valid_mask"][:11])

    # Step 1: PROD2 (well_index=3) is shut -> fixed shape preserved, PROD2 channels have valid_mask=False
    step1_prod2 = (ext["step_indices"] == 1) & (ext["well_indices"] == 3)
    assert np.count_nonzero(step1_prod2) == 3  # prod_qo, prod_qw, prod_bhp
    assert np.all(~ext["valid_mask"][step1_prod2])
    assert np.all(ext["valid_mask"][(ext["step_indices"] == 1) & (ext["well_indices"] != 3)])

    # Positive-definite noise std even at qw1 == 0.0
    sigma = compute_observation_std(ext["values"], ext["channel_types"], obs_spec)
    assert sigma.shape == (22,)
    assert np.all(np.isfinite(sigma)) and np.all(sigma > 0.0)
    assert sigma[2] == pytest.approx(3.0 / day, rel=1e-12)
    assert sigma[4] == pytest.approx(1.0 * barsa, rel=1e-12)
    assert sigma[10] == pytest.approx(0.02, rel=1e-12)

    # Synthetic observation reproducibility & mismatch calculation
    syn_a = generate_synthetic_observations(states_obs, obs_spec, seed=123, add_noise=True)
    syn_b = generate_synthetic_observations(states_obs, obs_spec, seed=123, add_noise=True)
    syn_c = generate_synthetic_observations(states_obs, obs_spec, seed=999, add_noise=True)
    syn_clean = generate_synthetic_observations(states_obs, obs_spec, seed=123, add_noise=False)
    np.testing.assert_array_equal(syn_a["d_obs"], syn_b["d_obs"])
    assert not np.allclose(syn_a["d_obs"], syn_c["d_obs"])
    np.testing.assert_array_equal(syn_clean["d_obs"], syn_clean["d_true"])

    # Invalid masked entries with extreme values MUST be ignored by compute_data_mismatch
    d_corrupt = syn_clean["d_true"].copy()
    d_corrupt[~syn_clean["valid_mask"]] = 1e30
    assert compute_data_mismatch(d_corrupt, syn_clean["d_true"], syn_clean["sigma"], syn_clean["valid_mask"]) == pytest.approx(0.0, abs=1e-15)
    mm_noisy = compute_data_mismatch(syn_a["d_obs"], syn_a["d_true"], syn_a["sigma"], syn_a["valid_mask"])
    assert np.isfinite(mm_noisy) and mm_noisy > 0.0


# ---------------------------------------------------------------------------
# 3. ES-MDA Algebra, Graph Localization, RTPS, and Failure Resilience
# ---------------------------------------------------------------------------


def test_esmda_algebra_localization_rtps_and_failure_resilience(monkeypatch):
    # A. Algebraic parity: Woodbury with L = ones matches unlocalized subspace ES-MDA
    rng_data = np.random.RandomState(42)
    n_p, n_d, N_e = 12, 24, 10
    M = rng_data.randn(n_p, N_e)
    H = rng_data.randn(n_d, n_p)
    D = H.dot(M) + 0.05 * rng_data.randn(n_d, N_e)
    d_obs = rng_data.randn(n_d)
    sigma = np.full(n_d, 0.25, dtype=np.float64)

    M_unloc = esmda_parameter_update(
        M, D, d_obs, sigma, alpha_m=4.0, rng=np.random.RandomState(77), localization_matrix=None
    )
    M_loc_ones = esmda_parameter_update(
        M,
        D,
        d_obs,
        sigma,
        alpha_m=4.0,
        rng=np.random.RandomState(77),
        localization_matrix=np.ones((n_p, n_d), dtype=np.float64),
    )
    np.testing.assert_allclose(M_loc_ones, M_unloc, rtol=1e-11, atol=1e-11)

    # B. Graph localization on disconnected 2-component network
    # Component A: INJ1 (0) -> PROD1 (2) [edge 0]
    # Component B: INJ2 (1) -> PROD2 (3) [edge 1]
    disconn_edges = np.array([[0, 2], [1, 3]], dtype=np.intp)
    gpsnet_disc, setup_disc = _make_mini_gpsnet_base(
        n_steps=2, dt_days=15.0, nc_per_edge=4, edges=disconn_edges
    )
    tf_disc = MemberParameterTransform(setup_disc, gpsnet=gpsnet_disc)
    # 2 pv + 4 wi + 2 T = 8 params
    assert tf_disc.n_param == 8
    obs_spec_disc = WellObservationSpec(channels=("prod_qo", "inj_bhp", "fwct"))
    _, states_disc, _ = fast_simulate_schedule_ad(
        setup_disc.state0, setup_disc.model, setup_disc.schedule
    )
    ext_disc = extract_well_observations(states_disc, obs_spec_disc)
    L_zero_floor = build_graph_localization(
        tf_disc,
        gpsnet_disc,
        ext_disc["well_indices"],
        ext_disc["channel_types"],
        hop_scale=1.5,
        floor_weight=0.0,
    )
    assert L_zero_floor.shape == (tf_disc.n_param, ext_disc["values"].size)

    comp_a_wells = {0, 2}
    comp_b_wells = {1, 3}
    for p_i, (grp, ent) in enumerate(zip(tf_disc.param_groups, tf_disc.param_entity_indices)):
        p_wells = (
            {int(gpsnet_disc.graph.end_nodes[int(ent), 0]), int(gpsnet_disc.graph.end_nodes[int(ent), 1])}
            if grp in ("pv", "T")
            else {int(ent)}
        )
        for d_j, (ch, w_j) in enumerate(zip(ext_disc["channel_types"], ext_disc["well_indices"])):
            if ch == "fwct" or int(w_j) < 0:
                assert L_zero_floor[p_i, d_j] == pytest.approx(1.0, abs=1e-12)
            elif int(w_j) in p_wells:
                assert L_zero_floor[p_i, d_j] == pytest.approx(1.0, abs=1e-12)
            elif (p_wells <= comp_a_wells and int(w_j) in comp_b_wells) or (
                p_wells <= comp_b_wells and int(w_j) in comp_a_wells
            ):
                assert L_zero_floor[p_i, d_j] == pytest.approx(0.0, abs=1e-12)

    # With only component A observations active, component B parameters MUST receive zero update
    n_p_d = tf_disc.n_param
    n_d_d = ext_disc["values"].size
    M_d = np.random.RandomState(5).randn(n_p_d, 8) * 0.2
    D_d = np.random.RandomState(6).randn(n_d_d, 8)
    d_obs_d = ext_disc["values"] + 0.5 * np.std(D_d, axis=1)
    sigma_d = compute_observation_std(ext_disc["values"], ext_disc["channel_types"], obs_spec_disc)
    only_a_obs = np.array([int(w) in comp_a_wells for w in ext_disc["well_indices"]], dtype=bool)
    M_d_post = esmda_parameter_update(
        M_d,
        D_d,
        d_obs_d,
        sigma_d,
        alpha_m=2.0,
        rng=np.random.RandomState(7),
        valid_obs=only_a_obs,
        localization_matrix=L_zero_floor,
    )
    comp_b_param_mask = np.array(
        [
            (int(ent) in comp_b_wells)
            if grp == "wi"
            else (int(gpsnet_disc.graph.end_nodes[int(ent), 0]) in comp_b_wells)
            for grp, ent in zip(tf_disc.param_groups, tf_disc.param_entity_indices)
        ],
        dtype=bool,
    )
    np.testing.assert_allclose(M_d_post[comp_b_param_mask], M_d[comp_b_param_mask], rtol=1e-13, atol=1e-13)

    # C. RTPS Spread Inflation prevents collapse under very informative observations
    rng_rtps = np.random.RandomState(10)
    M_prior = rng_rtps.randn(6, 12) * 0.5
    H_r = rng_rtps.randn(10, 6)
    D_r = H_r.dot(M_prior)
    d_obs_r = np.zeros(10)
    sigma_r = np.full(10, 1e-3)
    M_no_rtps = esmda_parameter_update(
        M_prior, D_r, d_obs_r, sigma_r, alpha_m=1.0, rng=np.random.RandomState(11),
        rtps_alpha=0.0, M_prior_for_rtps=M_prior,
    )
    M_with_rtps = esmda_parameter_update(
        M_prior, D_r, d_obs_r, sigma_r, alpha_m=1.0, rng=np.random.RandomState(11),
        rtps_alpha=0.5, M_prior_for_rtps=M_prior,
    )
    spread_no = float(np.mean(np.std(M_no_rtps, axis=1, ddof=1)))
    spread_yes = float(np.mean(np.std(M_with_rtps, axis=1, ddof=1)))
    assert spread_yes > spread_no * 1.5
    assert spread_yes >= 0.45 * float(np.mean(np.std(M_prior, axis=1, ddof=1)))

    # D. Failure resilience in esmda_parameter_update (NaNs & invalid member)
    D_fail = D.copy()
    D_fail[:, 2] = np.nan
    valid_m = np.ones(N_e, dtype=bool)
    valid_m[2] = False
    M_fail_post = esmda_parameter_update(
        M, D_fail, d_obs, sigma, alpha_m=4.0, rng=np.random.RandomState(77), valid_members=valid_m
    )
    assert np.all(np.isfinite(M_fail_post))
    np.testing.assert_allclose(M_fail_post[:, 2], M[:, 2], rtol=1e-14, atol=1e-14)

    # E. Failure resilience in assimilate_ensemble_esmda (iter failure + final-run reversion)
    import pymrst.opt.assimilation as assim_mod

    gpsnet_m, setup_m = _make_mini_gpsnet_base(n_steps=4, dt_days=15.0, nc_per_edge=4)
    tf_m = MemberParameterTransform(setup_m, gpsnet=gpsnet_m)
    ens_m = build_perturbed_gpsnet_ensemble(
        setup_m, gpsnet_m, n_members=6, n_train=6, n_test=0, seed=21
    )
    _, states_m_ref, _ = fast_simulate_schedule_ad(setup_m.state0, setup_m.model, setup_m.schedule)
    obs_spec_m = WellObservationSpec(channels=("prod_qo", "inj_bhp"))
    syn_m = generate_synthetic_observations(states_m_ref, obs_spec_m, seed=22)

    orig_fast_sim = assim_mod.fast_simulate_schedule_ad
    call_counter = {"n": 0}

    def _flaky_sim(state0_in, model_in, sched_in, **kwargs):
        idx_call = call_counter["n"]
        call_counter["n"] += 1
        # Fail member 1 on iter 0 (call 1) and fail member 2 on final clean posterior run (last 6 calls)
        if idx_call == 1 or idx_call == (2 * 6 + 2):
            return [], [], {"Failure": True}
        return orig_fast_sim(state0_in, model_in, sched_in, **kwargs)

    monkeypatch.setattr(assim_mod, "fast_simulate_schedule_ad", _flaky_sim)
    res_flaky = assimilate_ensemble_esmda(
        ens_m,
        setup_m.schedule,
        syn_m["d_obs"],
        syn_m["sigma"],
        obs_spec_m,
        tf_m,
        valid_obs_mask=syn_m["valid_mask"],
        n_mda=2,
        workers=1,
        seed=33,
    )
    assert np.all(np.isfinite(res_flaky["M_post"]))
    assert res_flaky["n_failed_per_iter"][0] >= 1
    assert res_flaky["n_reverted"] >= 1
    # Reverted member 2 still has a valid converged state in states_end
    assert set(res_flaky["states_end"].keys()) == set(range(6))


# ---------------------------------------------------------------------------
# 4. End-to-End ES-MDA History Matching & Out-of-Sample Forecast Improvement
# ---------------------------------------------------------------------------


def test_esmda_history_matching_reduces_mismatch_and_prediction_error():
    gpsnet, setup_nom = _make_mini_gpsnet_base(
        n_steps=10,
        dt_days=20.0,
        nc_per_edge=5,
        edge_t_mult=[2.0, 2.0, 2.0, 2.0],
        edge_pv_mult=[1.2, 1.2, 1.2, 1.2],
    )
    # Synthetic truth with a strong thief channel on edge 0 and slower edge 2
    setup_true = setup_nom.copy()
    setup_true.model.operators.T[gpsnet.graph.face_ix[0]] *= 4.0
    setup_true.model.operators.pv[gpsnet.graph.cell_ix[0]] *= 0.45
    setup_true.model.operators.T[gpsnet.graph.face_ix[2]] *= 0.45
    setup_true.model.operators.pv[gpsnet.graph.cell_ix[2]] *= 1.5

    _, states_true, rep_true = fast_simulate_schedule_ad(
        setup_true.state0, setup_true.model, setup_true.schedule
    )
    assert not rep_true["Failure"]

    obs_spec = WellObservationSpec(
        channels=("prod_qo", "prod_qw", "inj_bhp"),
        sigma_qo_m3d=1.5,
        sigma_qw_m3d=1.5,
        sigma_bhp_bar=0.5,
        rel_sigma_qo=0.02,
        rel_sigma_qw=0.02,
    )
    # Assimilate first half [0..4], evaluate unseen forecast on second half [5..9]
    syn_hist = generate_synthetic_observations(states_true[:5], obs_spec, seed=123, add_noise=True)
    syn_fut = generate_synthetic_observations(states_true[5:], obs_spec, seed=456, add_noise=False)

    prior_ens = build_perturbed_gpsnet_ensemble(
        setup_nom,
        gpsnet,
        n_members=16,
        n_train=16,
        n_test=0,
        seed=123,
        cv_pv=0.35,
        cv_wi=0.25,
        cv_t=0.65,
    )
    tf = MemberParameterTransform(setup_nom, gpsnet=gpsnet)
    lo_log, hi_log = tf.log_bounds
    sched_hist = slice_schedule(setup_nom.schedule, 0, 5)
    L = build_graph_localization(
        tf, gpsnet, syn_hist["well_indices"], syn_hist["channel_types"], floor_weight=0.15
    )

    M_prior_snap = tf.encode_ensemble(prior_ens)
    hm_res = assimilate_ensemble_esmda(
        prior_ens,
        sched_hist,
        syn_hist["d_obs"],
        syn_hist["sigma"],
        obs_spec,
        tf,
        valid_obs_mask=syn_hist["valid_mask"],
        n_mda=4,
        rtps_alpha=0.15,
        min_std_floor=0.02,
        localization_matrix=L,
        seed=123,
        workers=1,
    )

    # Prior ensemble untouched
    np.testing.assert_allclose(tf.encode_ensemble(prior_ens), M_prior_snap, rtol=1e-14)
    # Significant in-sample data mismatch reduction (> 50%)
    assert hm_res["misfit_post_mean"] < 0.5 * hm_res["misfit_prior_mean"], (
        "Expected >50% mismatch reduction, got prior={} post={}".format(
            hm_res["misfit_prior_mean"], hm_res["misfit_post_mean"]
        )
    )
    # Finite & strictly bounded posterior parameters
    M_post = hm_res["M_post"]
    assert np.all(np.isfinite(M_post))
    assert np.all(M_post >= lo_log[:, None] - 1e-12)
    assert np.all(M_post <= hi_log[:, None] + 1e-12)

    # Unassimilated second-half forward prediction error comparison
    post_ens = hm_res["ensemble"]
    prior_fut_mismatches: List[float] = []
    post_fut_mismatches: List[float] = []
    for pos in range(len(prior_ens)):
        s_pr = prior_ens.apply_member(pos)
        _, st_pr, r_pr = fast_simulate_schedule_ad(s_pr.state0, s_pr.model, s_pr.schedule)
        assert not r_pr["Failure"]
        d_pr_fut = extract_well_observations(st_pr[5:], obs_spec)["values"]
        prior_fut_mismatches.append(
            compute_data_mismatch(d_pr_fut, syn_fut["d_true"], syn_fut["sigma"], syn_fut["valid_mask"])
        )

        s_po = post_ens.apply_member(pos)
        _, st_po, r_po = fast_simulate_schedule_ad(s_po.state0, s_po.model, s_po.schedule)
        assert not r_po["Failure"]
        d_po_fut = extract_well_observations(st_po[5:], obs_spec)["values"]
        post_fut_mismatches.append(
            compute_data_mismatch(d_po_fut, syn_fut["d_true"], syn_fut["sigma"], syn_fut["valid_mask"])
        )

    assert float(np.mean(post_fut_mismatches)) < float(np.mean(prior_fut_mismatches)), (
        "Expected lower out-of-sample forecast error, got prior={} post={}".format(
            np.mean(prior_fut_mismatches), np.mean(post_fut_mismatches)
        )
    )


# ---------------------------------------------------------------------------
# 5. Schedule / State Continuation & Remaining-Horizon Adjoint Parity
# ---------------------------------------------------------------------------


def test_schedule_state_continuation_and_remaining_adjoint_parity():
    gpsnet, setup = _make_mini_gpsnet_base(
        n_steps=10,
        dt_days=25.0,
        nc_per_edge=5,
        edge_t_mult=[5.0, 2.0, 1.5, 3.0],
        edge_pv_mult=[0.6, 1.2, 1.3, 0.9],
    )
    ens = build_perturbed_gpsnet_ensemble(
        setup, gpsnet, n_members=4, n_train=4, n_test=0, seed=55
    )
    spec = InjectorRateControlSpec(
        setup.schedule,
        n_ctrl_periods=5,  # 2 steps per period -> step 4 is start of period 2
        rate_bounds=(0.0, 100.0 / day),
        total_inj_max=140.0 / day,
        bhp_limit=420.0 * barsa,
    )
    rng = np.random.RandomState(56)
    u_full = project_controls_feasible(rng.uniform(0.15, 0.85, size=spec.dim), spec)
    econ = _egg_econ()

    # A. Unsplit vs split at step=4 (period=2)
    mem0 = ens.members[1]
    full_res = evaluate_ensemble_member(
        mem0,
        setup,
        spec,
        u_full,
        econ=econ,
        wct_limit=0.85,
        early_steps=list(range(10)),
        compute_grad_npv=True,
    )
    assert not full_res["failed"]

    sched_full_applied = spec.schedule_from_u(u_full, template_schedule=setup.schedule)
    # Apply member WI onto full applied schedule to match evaluate_ensemble_member
    for ctrl in sched_full_applied.control:
        if ctrl.W is not None:
            for k, w in enumerate(ctrl.W):
                w.WI = mem0.WI[k].copy()
    _, states_full, rep_full = fast_simulate_schedule_ad(
        setup.state0, ens.apply_member(1).model, sched_full_applied
    )
    assert not rep_full["Failure"]

    split_step = 4
    split_period = 2
    t_offset = float(np.sum(sched_full_applied.step.val[:split_step]))
    sched_p1 = slice_schedule(sched_full_applied, 0, split_step)
    sched_p2 = slice_schedule(sched_full_applied, split_step, None)

    npv_total = npv_ow(states_full, sched_full_applied, **econ)
    npv_p1 = npv_ow(states_full[:split_step], sched_p1, **econ)
    npv_p2 = npv_ow_offset(states_full[split_step:], sched_p2, time_offset=t_offset, **econ)
    assert npv_p1 + npv_p2 == pytest.approx(npv_total, rel=1e-12, abs=1e-12)

    # Partials equivalence for npv_ow_offset
    nc_g = int(setup.model.G.cells.num)
    g_full_step = npv_ow(
        states_full, sched_full_applied, **econ, compute_partials=True, t_step=split_step + 2, nc=nc_g
    )
    g_rem_step = npv_ow_offset(
        states_full[split_step:], sched_p2, time_offset=t_offset, **econ, compute_partials=True, t_step=2, nc=nc_g
    )
    np.testing.assert_allclose(g_rem_step, g_full_step, rtol=1e-12, atol=1e-12)

    # Remaining-horizon member simulation & Multi-RHS adjoint gradient parity
    rem_template = slice_schedule(spec.template_schedule, split_step, None)
    rem_spec = slice_control_spec(spec, split_period, template_schedule=rem_template)
    u_rem = u_full[split_period * spec.n_inj :]

    rem_res = evaluate_remaining_member(
        mem0,
        setup,
        states_full[split_step - 1],
        rem_template,
        rem_spec,
        u_rem,
        time_offset=t_offset,
        econ=econ,
        wct_limit=0.85,
        early_steps=list(range(len(states_full) - split_step)),
        compute_grad_npv=True,
    )
    assert not rem_res["failed"]
    assert rem_res["npv_disc"] == pytest.approx(npv_p2, rel=1e-11)

    # Direct state continuation parity over remaining schedule
    sched_rem_applied = rem_spec.schedule_from_u(u_rem, template_schedule=rem_template)
    for ctrl in sched_rem_applied.control:
        if ctrl.W is not None:
            for k, w in enumerate(ctrl.W):
                w.WI = mem0.WI[k].copy()
    _, states_rem_direct, rep_rem_direct = fast_simulate_schedule_ad(
        states_full[split_step - 1].copy(), ens.apply_member(1).model, sched_rem_applied
    )
    assert not rep_rem_direct["Failure"]
    for st_r, st_f in zip(states_rem_direct, states_full[split_step:]):
        np.testing.assert_allclose(st_r.pressure, st_f.pressure, rtol=1e-12, atol=1e-8)
        np.testing.assert_allclose(st_r.s, st_f.s, rtol=1e-12, atol=1e-12)

    grad_full_tail = np.asarray(full_res["grad_npv_u"], dtype=np.float64)[split_period * spec.n_inj :]
    grad_rem = np.asarray(rem_res["grad_npv_u"], dtype=np.float64)
    np.testing.assert_allclose(grad_rem, grad_full_tail, rtol=1e-10, atol=1e-6)

    # B. make_remaining_ensemble_adjoint_ks_eval FD parity (early-active & post-early)
    states_at_split = {pos: states_full[split_step - 1].copy() for pos in range(len(ens))}
    # Case 1: Active early window (time_offset = 100 d < early_days = 160 d, remaining steps at 125, 150, 175, ...)
    ks_eval_early = make_remaining_ensemble_adjoint_ks_eval(
        ens,
        states_at_split,
        rem_template,
        rem_spec,
        time_offset=t_offset,
        econ=econ,
        alpha=0.25,
        risk_aversion=0.5,
        wct_limit=0.85,
        early_days=160.0,
        wct_risk_mode="ks_worst",
        smooth_weight=1e-3,
    )
    out_e = ks_eval_early(u_rem)
    assert not out_e["failed"]
    assert out_e["g_ks"].size >= 1
    assert out_e["J_ks"].shape == (out_e["g_ks"].size, rem_spec.dim)

    eps = 1e-5
    fd_obj = np.zeros(rem_spec.dim, dtype=np.float64)
    fd_J = np.zeros_like(out_e["J_ks"])
    for d in range(rem_spec.dim):
        up = u_rem.copy()
        um = u_rem.copy()
        up[d] += eps
        um[d] -= eps
        rp = ks_eval_early(up)
        rm = ks_eval_early(um)
        fd_obj[d] = (rp["obj"] - rm["obj"]) / (2.0 * eps)
        fd_J[:, d] = (rp["g_ks"] - rm["g_ks"]) / (2.0 * eps)

    np.testing.assert_allclose(out_e["grad_obj"], fd_obj, rtol=1e-4, atol=1e-2)
    np.testing.assert_allclose(out_e["J_ks"], fd_J, rtol=1e-4, atol=1e-6)

    # Case 2: Post-early window (time_offset = 100 d >= early_days = 90 d -> empty early_steps)
    ks_eval_late = make_remaining_ensemble_adjoint_ks_eval(
        ens,
        states_at_split,
        rem_template,
        rem_spec,
        time_offset=t_offset,
        econ=econ,
        alpha=0.25,
        risk_aversion=0.5,
        wct_limit=0.85,
        early_days=90.0,
        wct_risk_mode="ks_worst",
        smooth_weight=1e-3,
    )
    out_l = ks_eval_late(u_rem)
    assert not out_l["failed"]
    assert out_l["g_ks"].size == 0
    assert out_l["J_ks"].shape == (0, rem_spec.dim)

    fd_obj_l = np.zeros(rem_spec.dim, dtype=np.float64)
    for d in range(rem_spec.dim):
        up = u_rem.copy()
        um = u_rem.copy()
        up[d] += eps
        um[d] -= eps
        fd_obj_l[d] = (ks_eval_late(up)["obj"] - ks_eval_late(um)["obj"]) / (2.0 * eps)
    np.testing.assert_allclose(out_l["grad_obj"], fd_obj_l, rtol=1e-4, atol=1e-2)


# ---------------------------------------------------------------------------
# 6. End-to-End Closed-Loop MPC Effectiveness & Constraints
# ---------------------------------------------------------------------------


def test_closed_loop_mpc_effectiveness_and_egg_constraints():
    # Symmetric nominal model vs unknown asymmetric thief-zone truth
    gpsnet, setup_nom = _make_mini_gpsnet_base(
        n_steps=12,
        dt_days=30.0,
        nc_per_edge=5,
        bhp_lim_bar=420.0,
        base_rate_m3d=60.0,
        edge_t_mult=[2.0, 2.0, 2.0, 2.0],
        edge_pv_mult=[1.0, 1.0, 1.0, 1.0],
    )
    # Unknown truth has thief channel on INJ1->PROD1 (edge 0) and slow rich channel on INJ2->PROD2 (edge 3)
    setup_true = setup_nom.copy()
    setup_true.model.operators.T[gpsnet.graph.face_ix[0]] *= 4.5
    setup_true.model.operators.pv[gpsnet.graph.cell_ix[0]] *= 0.40
    setup_true.model.operators.T[gpsnet.graph.face_ix[1]] *= 2.5
    setup_true.model.operators.pv[gpsnet.graph.cell_ix[1]] *= 0.65
    setup_true.model.operators.T[gpsnet.graph.face_ix[2]] *= 0.50
    setup_true.model.operators.pv[gpsnet.graph.cell_ix[2]] *= 1.40
    setup_true.model.operators.T[gpsnet.graph.face_ix[3]] *= 1.20
    setup_true.model.operators.pv[gpsnet.graph.cell_ix[3]] *= 1.80

    spec = InjectorRateControlSpec(
        setup_nom.schedule,
        n_ctrl_periods=6,  # 2 steps = 60 d per period, 360 d total
        rate_bounds=(0.0, 120.0 / day),
        total_inj_max=150.0 / day,
        bhp_limit=420.0 * barsa,
    )
    econ = _egg_econ()

    # Open-loop nominal baseline: optimize purely on the symmetric nominal setup
    nom_ens = GeologicalEnsemble(
        base_setup=setup_nom,
        members=[
            RealizationMember(
                realization_id="NOM",
                index=0,
                weight=1.0,
                pv=np.asarray(setup_nom.model.operators.pv, dtype=np.float64).copy(),
                T=np.asarray(setup_nom.model.operators.T, dtype=np.float64).copy(),
                WI=[np.asarray(w.WI, dtype=np.float64).copy() for w in (setup_nom.schedule.control[0].W or [])],
            )
        ],
        train_indices=np.array([0], dtype=np.intp),
        test_indices=np.empty(0, dtype=np.intp),
        source="nominal",
    )
    u_open_start = project_controls_feasible(np.full(spec.dim, 0.5, dtype=np.float64), spec)
    nom_eval = make_ensemble_adjoint_ks_eval(
        nom_ens,
        spec,
        econ=econ,
        alpha=1.0,
        risk_aversion=0.0,
        wct_limit=0.85,
        early_steps=[i for i, td in enumerate(np.cumsum(spec.dts) / day) if td <= 180.0 + 1e-6],
        wct_risk_mode="ks_worst",
        smooth_weight=1e-3,
    )
    lin_eq, lin_ineq = spec.linear_constraints()
    opt_nom = solve_ks_slsqp(
        u_open_start,
        nom_eval,
        lin_eq=lin_eq,
        lin_ineq=lin_ineq,
        max_it=15,
        ftol=1e-5,
        obj_scale=1e6,
        viol_tol=1e-3,
    )
    u_nom = np.asarray(opt_nom["u_opt"], dtype=np.float64)

    sched_nom_true = spec.schedule_from_u(u_nom, template_schedule=setup_true.schedule)
    _, states_nom_true, rep_nom_true = fast_simulate_schedule_ad(
        setup_true.state0, setup_true.model, sched_nom_true
    )
    assert not rep_nom_true["Failure"]
    metrics_nom_true = step_production_metrics(
        states_nom_true, sched_nom_true, **econ, early_window_days=180.0
    )

    # Prior ensemble centered around nominal with broad heterogeneity covering thief zones
    prior_ens = build_perturbed_gpsnet_ensemble(
        setup_nom,
        gpsnet,
        n_members=16,
        n_train=16,
        n_test=0,
        seed=77,
        cv_pv=0.35,
        cv_wi=0.25,
        cv_t=0.65,
    )
    tf = MemberParameterTransform(setup_nom, gpsnet=gpsnet)
    obs_spec = WellObservationSpec(
        channels=("prod_qo", "prod_qw", "inj_bhp"),
    )
    cfg = ClosedLoopConfig(
        cycle_periods=(0, 1, 2, 4),
        n_mda=4,
        rtps_alpha=0.15,
        min_std_floor=0.02,
        use_localization=True,
        alpha_cvar=0.20,
        risk_aversion=0.25,
        wct_limit=0.85,
        wct_safety_buffer=0.01,
        early_days=180.0,
        mpc_optimizer="adjoint_ks",
        mpc_max_it=15,
        obs_seed=123,
        assim_seed=456,
        workers=1,
    )

    clrm_res = run_closed_loop_mpc(
        setup_true,
        prior_ens,
        spec,
        tf,
        obs_spec,
        cfg,
        u_init=u_nom,
        econ=econ,
        gpsnet_for_loc=gpsnet,
    )

    # Strict control & safety constraints
    u_clrm = np.asarray(clrm_res["u_clrm"], dtype=np.float64)
    q_clrm = np.asarray(clrm_res["q_clrm_m3d"], dtype=np.float64).reshape(spec.n_ctrl, spec.n_inj)
    assert np.all(u_clrm >= -1e-12) and np.all(u_clrm <= 1.0 + 1e-12)
    assert np.all(q_clrm >= -1e-6) and np.all(q_clrm <= 120.0 + 1e-6)
    assert np.all(np.sum(q_clrm, axis=1) <= 150.0 + 1e-4)

    m_true = clrm_res["metrics_true"]
    assert float(m_true["max_fwct_early"]) <= 0.85 + 1e-3
    max_inj_bhp_bar = float(np.max(m_true["bhp"][:, spec.inj_indices]) / barsa)
    assert max_inj_bhp_bar <= 420.0 + 1e-3

    # Cycle assimilation & prediction diagnostics
    cycles = clrm_res["cycles"]
    assert len(cycles) == len(cfg.cycle_periods)
    assim_cycles = [c for c in cycles if "misfit_post_mean" in c and c["misfit_post_mean"] is not None]
    assert len(assim_cycles) >= 1
    for c in assim_cycles:
        assert float(c["misfit_post_mean"]) < float(c["misfit_prior_mean"])

    # Out-of-sample forecast improvement after assimilation (c >= 1)
    oos_cycles = [
        c for c in cycles[1:]
        if c.get("pred_err_assimilated_cycle") is not None and c.get("pred_err_prior_cycle") is not None
    ]
    assert len(oos_cycles) >= 1
    assert float(np.mean([c["pred_err_assimilated_cycle"] for c in oos_cycles])) < float(
        np.mean([c["pred_err_prior_cycle"] for c in oos_cycles])
    )

    # Closed-loop MPC achieves strictly higher realized true NPV than open-loop nominal baseline
    assert float(m_true["npv_disc"]) > float(metrics_nom_true["npv_disc"]), (
        "CLRM NPV {} did not exceed open-loop nominal NPV {}".format(
            m_true["npv_disc"], metrics_nom_true["npv_disc"]
        )
    )


# ---------------------------------------------------------------------------
# 7. Benchmark CLI & Public Exports
# ---------------------------------------------------------------------------


def test_clrm_benchmark_cli_help():
    import pymrst.opt as opt_pkg

    missing_exports = [name for name in EXPECTED_PHASE3_EXPORTS if not hasattr(opt_pkg, name)]
    assert not missing_exports, "Missing Phase 3 exports in pymrst.opt: {}".format(missing_exports)

    assert CLRM_SCRIPT_PATH.is_file(), "Missing CLRM benchmark script: {}".format(CLRM_SCRIPT_PATH)
    proc = subprocess.run(
        [sys.executable, str(CLRM_SCRIPT_PATH), "--help"],
        cwd=str(REPO_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        universal_newlines=True,
        timeout=30,
    )
    assert proc.returncode == 0, "CLI --help failed: {}".format(proc.stderr)
    expected_flags = (
        "--deck",
        "--perm-dir",
        "--cal-dir",
        "--phase1-dir",
        "--phase2-dir",
        "--output-dir",
        "--truth-realization",
        "--truth-mode",
        "--cycle-periods",
        "--n-mda",
        "--alphas",
        "--workers",
        "--include-uniform-3d",
    )
    for flag in expected_flags:
        assert flag in proc.stdout, "Missing CLI flag {} in --help output".format(flag)


# ---------------------------------------------------------------------------
# 8. 3D Egg CLRM Report Deliverables (Gated on PYMRST_REQUIRE_EGG_REPORT=1)
# ---------------------------------------------------------------------------


def _find_first_present(d: Dict[str, Any], keys: Sequence[str]) -> Optional[Any]:
    for k in keys:
        if k in d:
            return d[k]
    return None


def test_clrm_egg_report_deliverables():
    if os.environ.get("PYMRST_REQUIRE_EGG_REPORT") != "1":
        pytest.skip(
            "Full 3D Egg CLRM report deliverables check gated on PYMRST_REQUIRE_EGG_REPORT=1."
        )

    rdir = CLRM_REPORT_DIR
    required_files = [
        rdir / "REPORT.md",
        rdir / "metrics.json",
        rdir / "cycle_summary.csv",
        rdir / "assimilation_history.csv",
        rdir / "policy_comparison.csv",
        rdir / "trajectories.npz",
        rdir / "schedules.npz",
    ]
    for fpath in required_files:
        assert fpath.is_file(), "Missing deliverable file: {}".format(fpath)
        assert fpath.stat().st_size > 0, "Empty deliverable file: {}".format(fpath)

    # Plots check
    plots_dir = rdir / "plots"
    assert plots_dir.is_dir(), "Missing plots directory: {}".format(plots_dir)
    for pname in EXPECTED_CLRM_PLOTS:
        ppath = plots_dir / pname
        assert ppath.is_file(), "Missing plot: {}".format(ppath)
        assert ppath.stat().st_size > 0, "Empty plot: {}".format(ppath)
        with open(str(ppath), "rb") as f:
            magic = f.read(8)
        assert magic.startswith(b"\x89PNG"), "Invalid PNG header in {}".format(ppath)

    # metrics.json schema & integrity
    with open(str(rdir / "metrics.json"), "r", encoding="utf-8") as f:
        metrics = json.load(f)

    expected_top_keys = {
        "meta",
        "economics",
        "observations",
        "assimilation_summary",
        "cycles",
        "policies",
        "core_solver_verification",
        "plots",
    }
    assert expected_top_keys.issubset(set(metrics.keys()))

    meta = metrics["meta"]
    for mk in (
        "deck",
        "perm_dir",
        "ensemble_source",
        "n_total",
        "n_train",
        "n_test",
        "truth_realization",
        "truth_index",
        "truth_split",
        "truth_in_train",
        "truth_mode",
        "cycle_periods",
        "n_mda",
        "alphas",
        "clrm_wall_time_s",
        "wall_time_s",
        "core_hashes_all_match",
    ):
        assert mk in meta, "Missing meta key: {}".format(mk)
    assert meta["truth_in_train"] is False
    assert meta["truth_split"] == "test"
    assert meta["truth_mode"] == "3d"
    assert meta["core_hashes_all_match"] is True
    assert float(meta["clrm_wall_time_s"]) > 0.0
    assert float(meta["wall_time_s"]) > 0.0

    assert metrics["core_solver_verification"]["all_match"] is True
    assert set(metrics["plots"]) == set(EXPECTED_CLRM_PLOTS)

    assim_sum = metrics["assimilation_summary"]
    assert int(assim_sum["n_assim_cycles"]) >= 1
    assert float(assim_sum["final_misfit_post_mean"]) < float(assim_sum["initial_misfit_prior_mean"])
    assert float(assim_sum["mean_pred_err_assimilated_post_assim"]) < float(
        assim_sum["mean_pred_err_prior_post_assim"]
    )

    for pol_req in ("det_nominal", "robust_adjoint_cvar", "robust_enopt", "clrm_mpc"):
        assert pol_req in metrics["policies"], "Missing policy {} in metrics.json".format(pol_req)
    assert metrics["policies"]["clrm_mpc"]["all_feasible"] is True

    # Check schedules.npz feasibility for all stored policies
    with np.load(str(rdir / "schedules.npz"), allow_pickle=False) as sched_data:
        assert len(sched_data.files) > 0
        for pol in ("det_nominal", "robust_adjoint_cvar", "robust_enopt", "clrm_mpc"):
            u_key = "u_" + pol
            q_key = "q_" + pol + "_m3d"
            assert u_key in sched_data, "Missing {} in schedules.npz".format(u_key)
            assert q_key in sched_data, "Missing {} in schedules.npz".format(q_key)
            u_arr = np.asarray(sched_data[u_key], dtype=np.float64)
            q_arr = np.asarray(sched_data[q_key], dtype=np.float64).reshape(-1, 8)
            assert np.all(u_arr >= -1e-12) and np.all(u_arr <= 1.0 + 1e-12)
            assert np.all(q_arr >= -1e-6) and np.all(q_arr <= 150.0 + 1e-6)
            assert np.all(np.sum(q_arr, axis=1) <= 636.0 + 1e-4)

    # Check trajectories.npz arrays are finite & full 123-step / 3600-day horizon
    with np.load(str(rdir / "trajectories.npz"), allow_pickle=False) as traj_data:
        assert "t_days" in traj_data and "dts_days" in traj_data
        t_days = np.asarray(traj_data["t_days"], dtype=np.float64)
        assert t_days.size == 123
        assert float(t_days[-1]) == pytest.approx(3600.0, abs=1e-9)
        for pol in ("det_nominal", "robust_adjoint_cvar", "robust_enopt", "clrm_mpc"):
            for suffix in ("_fwct", "_oil_rate_m3d", "_water_rate_m3d", "_cum_npv_disc_usd"):
                assert (pol + suffix) in traj_data, "Missing {} in trajectories.npz".format(pol + suffix)
        for k in traj_data.files:
            arr = traj_data[k]
            if np.issubdtype(arr.dtype, np.number):
                assert np.all(np.isfinite(arr)), "Non-finite array {} in trajectories.npz".format(k)

    # Exact CSV headers & quantitative checks
    expected_csv_headers = {
        "cycle_summary.csv": [
            "cycle", "p_start", "p_end", "s_start", "s_end", "t_start_days", "t_end_days",
            "assimilated", "n_obs_cycle", "n_obs_cum", "pred_err_prior_cycle",
            "pred_err_assimilated_cycle", "pred_err_reduction_pct", "misfit_prior_mean",
            "misfit_post_mean", "misfit_reduction_pct", "param_spread_prior",
            "param_spread_post", "mpc_obj_opt", "mpc_mean_npv", "mpc_cvar_npv",
            "mpc_max_viol", "mpc_feasible", "mpc_n_evals", "mpc_n_iters", "mpc_wall_time_s",
        ],
        "assimilation_history.csv": [
            "cycle", "t_end_days", "iter", "alpha", "n_failed", "misfit_mean", "param_spread",
        ],
        "policy_comparison.csv": [
            "policy", "label", "mode", "truth_realization", "truth_mode",
            "npv_disc_usd", "npv_undisc_usd", "cum_oil_m3", "cum_water_prod_m3",
            "cum_water_inj_m3", "max_fwct_early", "fwct_end", "max_inj_bhp_bar",
            "max_inj_rate_m3d", "min_inj_rate_m3d", "max_period_inj_m3d",
            "wct_feasible", "bhp_feasible", "rate_feasible", "all_feasible",
            "wall_time_s", "npv_gain_vs_det_usd", "npv_gain_vs_det_pct",
            "npv_gain_vs_cvar_usd", "npv_gain_vs_cvar_pct",
        ],
    }
    csv_rows_map: Dict[str, List[Dict[str, str]]] = {}
    for fname, cols in expected_csv_headers.items():
        with open(str(rdir / fname), "r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            assert reader.fieldnames == cols, "Bad CSV header in {}".format(fname)
            rows = list(reader)
        assert len(rows) >= 1, "Empty CSV {}".format(fname)
        csv_rows_map[fname] = rows

    pol_rows = csv_rows_map["policy_comparison.csv"]
    assert len(pol_rows) >= 4
    pol_map = {str(r["policy"]): r for r in pol_rows}
    assert "clrm_mpc" in pol_map and "det_nominal" in pol_map
    clrm_row = pol_map["clrm_mpc"]

    # Redline & BHP compliance for clrm_mpc
    max_fwct_early = float(clrm_row["max_fwct_early"])
    max_inj_bhp = float(clrm_row["max_inj_bhp_bar"])
    assert max_fwct_early <= 0.85 + 1e-3, "CLRM violated early WCT redline: {}".format(max_fwct_early)
    assert max_inj_bhp <= 420.0 + 1e-3, "CLRM violated injector BHP limit: {}".format(max_inj_bhp)
    assert clrm_row["all_feasible"] == "True"

    # Realized 3D NPV effectiveness vs open-loop baselines
    clrm_npv = float(clrm_row["npv_disc_usd"])
    det_npv = float(pol_map["det_nominal"]["npv_disc_usd"])
    assert clrm_npv > det_npv, "CLRM NPV {} did not exceed det_nominal {}".format(clrm_npv, det_npv)
    if "uniform_base" in pol_map:
        assert clrm_npv > float(pol_map["uniform_base"]["npv_disc_usd"])
    for rob_name in ("robust_adjoint_cvar", "robust_enopt"):
        if rob_name in pol_map:
            assert clrm_npv >= float(pol_map[rob_name]["npv_disc_usd"]) - 1e-6

    cyc_rows = csv_rows_map["cycle_summary.csv"]
    assert len(cyc_rows) >= 2

    # Mismatch reduction across assimilation cycles
    assim_cyc = [
        r for r in cyc_rows
        if r.get("misfit_prior_mean", "") not in ("", "None", "nan", "NaN")
        and r.get("misfit_post_mean", "") not in ("", "None", "nan", "NaN")
    ]
    assert len(assim_cyc) >= 1
    for r in assim_cyc:
        assert float(r["misfit_post_mean"]) < float(r["misfit_prior_mean"])

    # Out-of-sample prediction error reduction on unseen cycle windows
    oos_cyc = [
        r for r in cyc_rows[1:]
        if r.get("pred_err_prior_cycle", "") not in ("", "None", "nan", "NaN")
        and r.get("pred_err_assimilated_cycle", "") not in ("", "None", "nan", "NaN")
    ]
    assert len(oos_cyc) >= 1
    assert any(
        float(r["pred_err_assimilated_cycle"]) < float(r["pred_err_prior_cycle"])
        for r in oos_cyc
    )
    assert float(np.mean([float(r["pred_err_assimilated_cycle"]) for r in oos_cyc])) < float(
        np.mean([float(r["pred_err_prior_cycle"]) for r in oos_cyc])
    )

    # REPORT.md required sections & plot references
    report_text = (rdir / "REPORT.md").read_text(encoding="utf-8")
    for sec in (
        "## 1. Executive Summary",
        "## 2. Experimental Setup & Core Integrity",
        "## 3. Cycle-by-Cycle Assimilation & Prediction Diagnostics",
        "## 4. Closed-Loop vs Open-Loop Performance on Held-Out 3D Egg",
        "## 5. Control Schedule Adaptation",
        "## 6. Core Solver Verification",
        "## 7. Generated Plots",
    ):
        assert sec in report_text, "Missing required section '{}' in REPORT.md".format(sec)
    for pname in EXPECTED_CLRM_PLOTS:
        assert pname in report_text, "Plot {} not referenced in REPORT.md".format(pname)
