"""Black-box acceptance & mathematical verification tests for Phase 2 robust optimization."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pytest

from pymrst.ad import TwoPhaseOilWaterModel, init_simple_adi_fluid, simple_schedule
from pymrst.core import cart_grid, compute_geometry, make_rock, vertical_well
from pymrst.network import GPSNet, Network, gpsnet_simulation_setup
from pymrst.opt import (
    FastOilWaterAdapter,
    GeologicalEnsemble,
    InjectorRateControlSpec,
    RealizationMember,
    build_egg_3d_gpsnet_ensemble,
    build_perturbed_gpsnet_ensemble,
    compute_egg_3d_corridor_descriptors,
    cvar_lower,
    cvar_upper,
    enopt_covariance_gradient,
    evaluate_ensemble,
    evaluate_ensemble_member,
    ks_aggregate,
    make_ensemble_adjoint_alm_eval,
    make_ensemble_adjoint_ks_eval,
    mean_cvar_value_and_weights,
    project_controls_feasible,
    select_representative_realizations,
    smooth_cvar_lower,
    smooth_cvar_upper,
    solve_enopt,
    solve_ks_slsqp,
    temporal_control_covariance,
)
from pymrst.units import barsa, darcy, day, milli

REPO_ROOT = Path(__file__).resolve().parents[1]
ROBUST_SCRIPT_PATH = REPO_ROOT / "benchmarks" / "optimize_egg_robust_npv.py"
ROBUST_REPORT_DIR = REPO_ROOT / "reports" / "egg_robust_opt_123"
CAL_PARAMS_CSV = REPO_ROOT / "reports" / "egg_gpsnet_123" / "calibrated_parameters.csv"

EGG_DATA_DIR = Path(r"D:\mrst\MRST-2026a\core\examples\data\Egg")
EGG_DECK_PATH = EGG_DATA_DIR / "MRST" / "Egg_Model_ECL.DATA"
EGG_PERM_DIR = EGG_DATA_DIR / "Permeability_Realizations"

EGG_15_EDGES = np.array(
    [
        [0, 8], [1, 8], [1, 9], [2, 8], [2, 10],
        [3, 8], [3, 9], [3, 10], [3, 11],
        [4, 9], [4, 11], [5, 10], [6, 10], [6, 11], [7, 11],
    ],
    dtype=np.intp,
)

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

EXPECTED_ROBUST_PLOTS = (
    "01_heldout_npv_cdf_and_boxplot.png",
    "02_tail_risk_cvar_vs_mean.png",
    "03_early_wct_risk_envelopes.png",
    "04_robust_opt_convergence.png",
    "05_policy_schedule_comparison.png",
    "06_3d_p10_p50_p90_validation.png",
)


# ---------------------------------------------------------------------------
# Helpers for fast mini-GPSNet ensembles
# ---------------------------------------------------------------------------


def _make_mini_gpsnet_base(
    *,
    n_steps: int = 10,
    dt_days: float = 20.0,
    nc_per_edge: int = 6,
    bhp_lim_bar: float = 420.0,
    base_rate_m3d: float = 40.0,
) -> Tuple[GPSNet, Any]:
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
        [], G, rock, 0, 0, well_type="rate", val=base_rate_m3d / day, name="INJ1",
        comp_i=[1.0, 0.0], sign=1, lims={"rate": base_rate_m3d / day, "bhp": bhp_lim_bar * barsa},
    )
    W = vertical_well(
        W, G, rock, 0, 5, well_type="rate", val=base_rate_m3d / day, name="INJ2",
        comp_i=[1.0, 0.0], sign=1, lims={"rate": base_rate_m3d / day, "bhp": bhp_lim_bar * barsa},
    )
    W = vertical_well(
        W, G, rock, 5, 0, well_type="bhp", val=340.0 * barsa, name="PROD1",
        comp_i=[0.0, 1.0], sign=-1, lims={"bhp": 340.0 * barsa},
    )
    W = vertical_well(
        W, G, rock, 5, 5, well_type="bhp", val=340.0 * barsa, name="PROD2",
        comp_i=[0.0, 1.0], sign=-1, lims={"bhp": 340.0 * barsa},
    )
    # 2x2 bipartite graph:
    # edge 0: INJ1->PROD1, edge 1: INJ1->PROD2, edge 2: INJ2->PROD1, edge 3: INJ2->PROD2
    edges = np.array([[0, 2], [0, 3], [1, 2], [1, 3]], dtype=np.intp)
    net = Network(W, G, edges=edges)
    gpsnet = GPSNet(
        model_true, net, W, nc=int(nc_per_edge), p0=350.0 * barsa, s0=[0.1, 0.9],
        grav_vec=np.zeros(3, dtype=np.float64),
    )
    # Nominal baseline favors INJ1 slightly (edge 2 is moderate, edge 0 is moderate)
    edge_t_mult = [2.5, 1.8, 1.5, 2.0]
    edge_pv_mult = [1.3, 1.5, 1.4, 1.5]
    for e in range(4):
        gpsnet.model.operators.T[gpsnet.graph.face_ix[e]] *= edge_t_mult[e]
        gpsnet.model.operators.pv[gpsnet.graph.cell_ix[e]] *= edge_pv_mult[e]

    dts = np.full(n_steps, dt_days * day, dtype=np.float64)
    sched = simple_schedule(dts, W=W)
    setup = gpsnet_simulation_setup(gpsnet, sched)
    return gpsnet, setup


def _build_heterogeneous_4member_ensemble(
    gpsnet: GPSNet, base_setup: Any
) -> GeologicalEnsemble:
    pv0 = np.asarray(base_setup.model.operators.pv, dtype=np.float64).copy()
    T0 = np.asarray(base_setup.model.operators.T, dtype=np.float64).copy()
    W0 = base_setup.schedule.control[0].W or []
    WI0 = [np.asarray(w.WI, dtype=np.float64).copy() for w in W0]

    # Distinct pv, T, and WI scales across all 4 realizations
    pv_edge_scales = [
        [1.0, 1.0, 1.0, 1.0],
        [0.45, 1.3, 1.1, 0.85],
        [1.4, 0.55, 0.9, 1.25],
        [0.75, 1.15, 0.50, 1.45],
    ]
    t_edge_scales = [
        [1.0, 1.0, 1.0, 1.0],
        [4.5, 0.8, 1.2, 2.2],
        [0.7, 3.8, 1.5, 0.9],
        [2.0, 1.1, 5.0, 0.6],
    ]
    wi_well_scales = [
        [1.0, 1.0, 1.0, 1.0],
        [1.4, 0.75, 1.2, 0.9],
        [0.8, 1.35, 0.85, 1.25],
        [1.15, 0.9, 1.3, 0.7],
    ]
    raw_weights = [0.15, 0.35, 0.20, 0.30]

    members: List[RealizationMember] = []
    for r in range(4):
        pv_r = pv0.copy()
        T_r = T0.copy()
        for e in range(4):
            pv_r[gpsnet.graph.cell_ix[e]] *= pv_edge_scales[r][e]
            T_r[gpsnet.graph.face_ix[e]] *= t_edge_scales[r][e]
        wi_r = [WI0[w_i] * wi_well_scales[r][w_i] for w_i in range(len(WI0))]
        members.append(
            RealizationMember(
                realization_id="MINI_R{}".format(r),
                index=r,
                weight=raw_weights[r],
                pv=pv_r,
                T=T_r,
                WI=wi_r,
            )
        )

    return GeologicalEnsemble(
        base_setup=base_setup,
        members=members,
        train_indices=np.arange(4, dtype=np.intp),
        test_indices=np.empty(0, dtype=np.intp),
        source="perturbed_gpsnet",
    )


def _egg_econ() -> Dict[str, float]:
    return {
        "oil_price": 126.0,
        "water_prod_cost": 19.0,
        "water_inj_cost": 6.0,
        "discount_factor": 0.10,
    }


# ---------------------------------------------------------------------------
# 1. Mathematical & Gradient Verification
# ---------------------------------------------------------------------------


def test_cvar_exact_and_smooth_envelope_derivatives():
    # 1. Exact closed-form analytical cases (distinct values, uniform weights)
    vals = np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float64)

    c1, w1, nu1 = cvar_lower(vals, alpha=0.25)
    assert c1 == pytest.approx(10.0, abs=1e-12)
    assert nu1 == pytest.approx(10.0, abs=1e-12)
    assert float(np.sum(w1)) == pytest.approx(1.0, abs=1e-14)
    np.testing.assert_allclose(w1, [1.0, 0.0, 0.0, 0.0], atol=1e-13)

    c2, w2, nu2 = cvar_lower(vals, alpha=0.375)
    assert nu2 == pytest.approx(20.0, abs=1e-12)
    assert float(np.sum(w2)) == pytest.approx(1.0, abs=1e-14)
    np.testing.assert_allclose(w2, [2.0 / 3.0, 1.0 / 3.0, 0.0, 0.0], atol=1e-13)
    assert c2 == pytest.approx(40.0 / 3.0, abs=1e-12)

    cu, wu, nu_u = cvar_upper(vals, alpha=0.375)
    assert nu_u == pytest.approx(30.0, abs=1e-12)
    assert float(np.sum(wu)) == pytest.approx(1.0, abs=1e-14)
    np.testing.assert_allclose(wu, [0.0, 0.0, 1.0 / 3.0, 2.0 / 3.0], atol=1e-13)
    assert cu == pytest.approx(110.0 / 3.0, abs=1e-12)

    # 2. Exact proportional tie-splitting (uniform & non-uniform weights)
    tied = np.array([10.0, 20.0, 20.0, 30.0], dtype=np.float64)
    ct, wt, nut = cvar_lower(tied, alpha=0.50)
    assert nut == pytest.approx(20.0, abs=1e-12)
    assert float(np.sum(wt)) == pytest.approx(1.0, abs=1e-14)
    np.testing.assert_allclose(wt, [0.5, 0.25, 0.25, 0.0], atol=1e-13)
    assert ct == pytest.approx(15.0, abs=1e-12)

    # Non-uniform weights [1, 2, 4, 3] -> normalized p = [0.1, 0.2, 0.4, 0.3], alpha = 0.4
    raw_w = np.array([1.0, 2.0, 4.0, 3.0], dtype=np.float64)
    ctn, wtn, nutn = cvar_lower(tied, alpha=0.40, weights=raw_w)
    assert nutn == pytest.approx(20.0, abs=1e-12)
    assert float(np.sum(wtn)) == pytest.approx(1.0, abs=1e-14)
    np.testing.assert_allclose(wtn, [0.25, 0.25, 0.50, 0.0], atol=1e-13)
    assert ctn == pytest.approx(17.5, abs=1e-12)

    # Upper tail with ties & non-uniform weights
    cutn, wutn, nuutn = cvar_upper(tied, alpha=0.50, weights=raw_w)
    # p=[0.1, 0.2, 0.4, 0.3]; largest is 30 (p=0.3), rem=0.2 on ties at 20 (sum p_ties=0.6)
    # w_grad = [0.0, (0.2/0.6)*(0.2/0.5), (0.4/0.6)*(0.2/0.5), 0.3/0.5] = [0.0, 2/15, 4/15, 0.6]
    assert nuutn == pytest.approx(20.0, abs=1e-12)
    assert float(np.sum(wutn)) == pytest.approx(1.0, abs=1e-14)
    np.testing.assert_allclose(wutn, [0.0, 2.0 / 15.0, 4.0 / 15.0, 0.6], atol=1e-13)
    assert cutn == pytest.approx(0.4 * 20.0 + 0.6 * 30.0, abs=1e-12)

    # 3. R == 1 edge case across all functions
    single = np.array([42.5], dtype=np.float64)
    for fn in (
        lambda v: cvar_lower(v, alpha=0.15),
        lambda v: cvar_upper(v, alpha=0.15),
        lambda v: smooth_cvar_lower(v, alpha=0.15, tau=0.1),
        lambda v: smooth_cvar_upper(v, alpha=0.15, tau=0.1),
    ):
        val_1, w_1, nu_1 = fn(single)
        assert val_1 == pytest.approx(42.5, abs=1e-13)
        assert nu_1 == pytest.approx(42.5, abs=1e-13)
        np.testing.assert_allclose(w_1, [1.0], atol=1e-14)

    # 4. alpha == 1.0 edge case (must match exact weighted mean, finite nu)
    p_norm = raw_w / np.sum(raw_w)
    exp_mean = float(np.sum(p_norm * vals))
    for fn in (
        lambda v: cvar_lower(v, alpha=1.0, weights=raw_w),
        lambda v: smooth_cvar_lower(v, alpha=1.0, tau=0.5, weights=raw_w),
        lambda v: cvar_upper(v, alpha=1.0, weights=raw_w),
        lambda v: smooth_cvar_upper(v, alpha=1.0, tau=0.5, weights=raw_w),
    ):
        vm, wm, num = fn(vals)
        assert np.isfinite(num)
        assert vm == pytest.approx(exp_mean, abs=1e-12)
        assert float(np.sum(wm)) == pytest.approx(1.0, abs=1e-14)
        np.testing.assert_allclose(wm, p_norm, atol=1e-13)

    # 5. tau <= 0 delegates to exact CVaR
    for tau_nonpos in (0.0, -1e-2):
        sl_v, sl_w, sl_nu = smooth_cvar_lower(tied, alpha=0.40, tau=tau_nonpos, weights=raw_w)
        assert sl_v == pytest.approx(ctn, abs=1e-13)
        assert sl_nu == pytest.approx(nutn, abs=1e-13)
        np.testing.assert_allclose(sl_w, wtn, atol=1e-13)

        su_v, su_w, su_nu = smooth_cvar_upper(tied, alpha=0.50, tau=tau_nonpos, weights=raw_w)
        assert su_v == pytest.approx(cutn, abs=1e-13)
        assert su_nu == pytest.approx(nuutn, abs=1e-13)
        np.testing.assert_allclose(su_w, wutn, atol=1e-13)

    # 6. Extreme small tau & large-scale bracket stability (no NaN/Inf, weights sum to 1)
    npv_vals = np.array([3.2e7, 3.8e7, 4.1e7, 4.5e7, 4.9e7], dtype=np.float64)
    c_exact, _, _ = cvar_lower(npv_vals, alpha=0.20)
    for tau_tiny in (1e-2, 1e-8):
        vs, ws, nus = smooth_cvar_lower(npv_vals, alpha=0.20, tau=tau_tiny)
        assert np.isfinite(vs) and np.isfinite(nus)
        assert np.all(np.isfinite(ws)) and np.all(ws >= 0.0)
        assert float(np.sum(ws)) == pytest.approx(1.0, abs=1e-12)
        assert vs == pytest.approx(c_exact, rel=1e-6, abs=1.0)

    # 7. Central FD checks (rtol < 1e-6) for smooth_cvar_lower, smooth_cvar_upper, mean_cvar_value_and_weights
    rng = np.random.RandomState(2026)
    j_vec = np.array([12.3, 18.7, 15.1, 24.9, 9.8, 21.4], dtype=np.float64)
    w_vec = rng.uniform(0.5, 2.5, size=j_vec.size)
    eps = 1e-6

    for tail_mode, fn_smooth in (
        ("lower", lambda v: smooth_cvar_lower(v, alpha=0.30, tau=0.8, weights=w_vec)),
        ("upper", lambda v: smooth_cvar_upper(v, alpha=0.30, tau=0.8, weights=w_vec)),
    ):
        val0, grad0, _ = fn_smooth(j_vec)
        assert float(np.sum(grad0)) == pytest.approx(1.0, abs=1e-12)
        assert np.all(grad0 >= 0.0)
        for i in range(j_vec.size):
            ej = np.zeros_like(j_vec)
            ej[i] = eps
            vp, _, _ = fn_smooth(j_vec + ej)
            vm, _, _ = fn_smooth(j_vec - ej)
            fd = (vp - vm) / (2.0 * eps)
            assert grad0[i] == pytest.approx(fd, rel=1e-6, abs=1e-8), (
                "Mismatch for smooth_cvar_{} index {}".format(tail_mode, i)
            )

    for tail_mode in ("lower", "upper"):
        for lam in (0.0, 0.5, 1.0):
            mv0, mw0, info = mean_cvar_value_and_weights(
                j_vec, alpha=0.30, risk_aversion=lam, tau=0.8, weights=w_vec, tail=tail_mode
            )
            assert float(np.sum(mw0)) == pytest.approx(1.0, abs=1e-12)
            assert mv0 == pytest.approx((1.0 - lam) * info["mean"] + lam * info["cvar"], abs=1e-12)
            for i in range(j_vec.size):
                ej = np.zeros_like(j_vec)
                ej[i] = eps
                mvp, _, _ = mean_cvar_value_and_weights(
                    j_vec + ej, alpha=0.30, risk_aversion=lam, tau=0.8, weights=w_vec, tail=tail_mode
                )
                mvm, _, _ = mean_cvar_value_and_weights(
                    j_vec - ej, alpha=0.30, risk_aversion=lam, tau=0.8, weights=w_vec, tail=tail_mode
                )
                fd = (mvp - mvm) / (2.0 * eps)
                assert mw0[i] == pytest.approx(fd, rel=1e-6, abs=1e-8)

    # 8. Input validation errors
    with pytest.raises(ValueError):
        cvar_lower([], alpha=0.15)
    with pytest.raises(ValueError):
        cvar_lower([1.0, np.nan], alpha=0.15)
    with pytest.raises(ValueError):
        cvar_lower([1.0, 2.0], alpha=0.0)
    with pytest.raises(ValueError):
        cvar_lower([1.0, 2.0], alpha=1.2)
    with pytest.raises(ValueError):
        cvar_lower([1.0, 2.0], alpha=0.5, weights=[-1.0, 2.0])
    with pytest.raises(ValueError):
        cvar_lower([1.0, 2.0], alpha=0.5, weights=[0.0, 0.0])
    with pytest.raises(ValueError):
        cvar_lower([1.0, 2.0], alpha=0.5, weights=[1.0])
    with pytest.raises(ValueError):
        mean_cvar_value_and_weights([1.0, 2.0], risk_aversion=1.5)
    with pytest.raises(ValueError):
        mean_cvar_value_and_weights([1.0, 2.0], tail="middle")


def test_ensemble_adjoint_cvar_and_wct_gradients_vs_fd():
    gpsnet, base_setup = _make_mini_gpsnet_base(n_steps=8, dt_days=20.0, nc_per_edge=6)
    pv_orig = base_setup.model.operators.pv.copy()
    T_orig = base_setup.model.operators.T.copy()

    ens = _build_heterogeneous_4member_ensemble(gpsnet, base_setup)
    spec = InjectorRateControlSpec(
        base_setup.schedule,
        n_ctrl_periods=2,
        rate_bounds=(0.0, 120.0 / day),
        total_inj_max=150.0 / day,
        bhp_limit=420.0 * barsa,
    )
    econ = _egg_econ()
    early_steps = [0, 1, 2, 3, 4]
    u_test = np.array([0.55, 0.35, 0.40, 0.65], dtype=np.float64)

    # Verify template_schedule does NOT overwrite member.WI
    r0_res = evaluate_ensemble_member(
        ens.members[0], base_setup, spec, u_test, econ=econ,
        wct_limit=0.35, early_steps=early_steps, template_schedule=base_setup.schedule,
    )
    mem_scaled_wi = RealizationMember(
        realization_id="WI_HALF",
        index=99,
        weight=1.0,
        pv=ens.members[0].pv.copy(),
        T=ens.members[0].T.copy(),
        WI=[w * 0.25 for w in ens.members[0].WI],
    )
    r0_half_wi = evaluate_ensemble_member(
        mem_scaled_wi, base_setup, spec, u_test, econ=econ,
        wct_limit=0.35, early_steps=early_steps, template_schedule=base_setup.schedule,
    )
    assert abs(r0_res["npv_disc"] - r0_half_wi["npv_disc"]) > 1e-2
    # Confirm base_setup remains completely unmutated
    np.testing.assert_allclose(base_setup.model.operators.pv, pv_orig, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(base_setup.model.operators.T, T_orig, rtol=0.0, atol=0.0)

    # Probe NPV spread to choose a well-conditioned smooth CVaR tau_npv
    fwd = evaluate_ensemble(ens, spec, u_test, econ=econ, wct_limit=0.35, early_steps=early_steps)
    assert not fwd["any_failed"]
    assert float(np.sum(fwd["weights"])) == pytest.approx(1.0, abs=1e-13)
    npv_spread = max(float(np.ptp(fwd["npv_disc"])), 1.0)
    tau_npv = 0.20 * npv_spread
    wct_limit = max(0.05, float(np.median(fwd["max_fwct_early"])) - 0.05)

    eps = 1e-5

    # 1. KS-SLSQP evaluators: Mean-NPV (lam=0), Smooth CVaR-NPV (lam=1), Mean-CVaR (lam=0.5)
    #    combined with WCT modes ("ks_worst", "cvar", "mean")
    configs = [
        {"risk_aversion": 0.0, "wct_risk_mode": "ks_worst", "alpha": 0.25, "wct_alpha": 0.25},
        {"risk_aversion": 1.0, "wct_risk_mode": "cvar", "alpha": 0.25, "wct_alpha": 0.35},
        {"risk_aversion": 0.5, "wct_risk_mode": "mean", "alpha": 0.25, "wct_alpha": 0.25},
    ]

    for cfg in configs:
        eval_ks = make_ensemble_adjoint_ks_eval(
            ens,
            spec,
            econ=econ,
            alpha=cfg["alpha"],
            risk_aversion=cfg["risk_aversion"],
            tau_npv=tau_npv,
            wct_limit=wct_limit,
            early_steps=early_steps,
            wct_risk_mode=cfg["wct_risk_mode"],
            wct_alpha=cfg["wct_alpha"],
            tau_wct=0.02,
            ks_beta_time=60.0,
            ks_beta_ens=60.0,
            smooth_weight=1e-3,
            obj_scale=1e5,
            workers=1,
        )
        res0 = eval_ks(u_test)
        assert not res0["failed"]
        grad_obj = np.asarray(res0["grad_obj"], dtype=np.float64)
        g_ks0 = np.asarray(res0["g_ks"], dtype=np.float64)
        J_ks0 = np.asarray(res0["J_ks"], dtype=np.float64)

        for idx in range(spec.dim):
            du = np.zeros(spec.dim, dtype=np.float64)
            du[idx] = eps
            rp = eval_ks(u_test + du)
            rm = eval_ks(u_test - du)
            fd_obj = (rp["obj"] - rm["obj"]) / (2.0 * eps)
            assert grad_obj[idx] == pytest.approx(fd_obj, rel=1e-4, abs=1e-3), (
                "obj grad mismatch cfg={} idx={}".format(cfg, idx)
            )
            fd_g = (np.asarray(rp["g_ks"]) - np.asarray(rm["g_ks"])) / (2.0 * eps)
            for k_row in range(g_ks0.size):
                assert J_ks0[k_row, idx] == pytest.approx(fd_g[k_row], rel=1e-4, abs=1e-5), (
                    "J_ks mismatch cfg={} row={} idx={}".format(cfg, k_row, idx)
                )

    # 2. ALM scalar-RHS evaluator across "all_steps", "per_realization", and "cvar"
    for alm_mode in ("all_steps", "per_realization", "cvar"):
        eval_alm = make_ensemble_adjoint_alm_eval(
            ens,
            spec,
            econ=econ,
            alpha=0.25,
            risk_aversion=0.5,
            tau_npv=tau_npv,
            wct_limit=wct_limit,
            early_steps=early_steps,
            wct_risk_mode=alm_mode,
            wct_alpha=0.35,
            tau_wct=0.02,
            ks_beta_time=60.0,
            smooth_weight=1e-3,
            obj_scale=1e5,
            workers=2,
        )
        probe = eval_alm(u_test, np.array(0.0, dtype=np.float64), 15.0)
        assert not probe["failed"]
        m_con = int(np.asarray(probe["c_vec"]).size)
        # Positive multipliers ensure active WCT terms enter the scalar combined adjoint RHS
        mu_vec = np.linspace(0.3, 0.9, m_con, dtype=np.float64)
        rho_val = 15.0

        res_alm = eval_alm(u_test, mu_vec, rho_val)
        L_grad = np.asarray(res_alm["L_grad"], dtype=np.float64)

        for idx in range(spec.dim):
            du = np.zeros(spec.dim, dtype=np.float64)
            du[idx] = eps
            rp = eval_alm(u_test + du, mu_vec, rho_val)
            rm = eval_alm(u_test - du, mu_vec, rho_val)
            fd_L = (rp["L_val"] - rm["L_val"]) / (2.0 * eps)
            assert L_grad[idx] == pytest.approx(fd_L, rel=1e-4, abs=1e-5), (
                "ALM L_grad mismatch mode={} idx={}".format(alm_mode, idx)
            )


# ---------------------------------------------------------------------------
# 2. Feasibility, EnOpt & End-to-End Risk Control
# ---------------------------------------------------------------------------


def test_control_projection_strict_feasibility():
    # Build 8-injector, 12-period Egg-like schedule
    G = compute_geometry(cart_grid([8, 2, 1], [80.0, 20.0, 10.0]))
    rock = make_rock(G, 100.0 * milli * darcy, 0.2)
    W: List[Any] = []
    for j in range(8):
        W = vertical_well(
            W, G, rock, j, 0, well_type="rate", val=79.5 / day, name="INJ{}".format(j + 1),
            comp_i=[1.0, 0.0], sign=1, lims={"rate": 79.5 / day, "bhp": 420.0 * barsa},
        )
    W = vertical_well(
        W, G, rock, 0, 1, well_type="bhp", val=395.0 * barsa, name="PROD1",
        comp_i=[0.0, 1.0], sign=-1, lims={"bhp": 395.0 * barsa},
    )
    sched = simple_schedule(np.full(12, 300.0 * day), W=W)

    # 1. Fast exact water-filling path: [0, 150] m3/d and sum(q_inj) <= 636 m3/d
    spec_cap = InjectorRateControlSpec(
        sched,
        n_ctrl_periods=12,
        rate_bounds=(0.0, 150.0 / day),
        total_inj_max=636.0 / day,
    )
    rng = np.random.RandomState(42)
    u_raw = rng.uniform(-0.3, 1.4, size=spec_cap.dim)
    # Force one period already strictly feasible (< 636) and one severely over capacity
    u_raw[:8] = 0.20  # sum = 8 * 30 = 240 m3/d < 636
    u_raw[8:16] = 1.25  # clips to 1.0 -> 1200 m3/d > 636

    u_proj = project_controls_feasible(u_raw, spec_cap)
    assert u_proj.shape == (spec_cap.dim,)
    assert np.all(u_proj >= -1e-15) and np.all(u_proj <= 1.0 + 1e-15)
    q_m3d = spec_cap.rates_from_u(u_proj) * day
    assert np.all(q_m3d >= -1e-10)
    assert np.all(q_m3d <= 150.0 + 1e-10)
    assert np.all(np.sum(q_m3d, axis=1) <= 636.0 + 1e-9)
    # Period 0 was already feasible -> unchanged
    np.testing.assert_allclose(u_proj[:8], 0.20, atol=1e-12)
    # Period 1 was over capacity -> hits exact capacity 636 m3/d equally (79.5 each)
    assert float(np.sum(q_m3d[1])) == pytest.approx(636.0, abs=1e-9)
    np.testing.assert_allclose(q_m3d[1], 79.5, atol=1e-9)
    # Idempotence
    np.testing.assert_allclose(project_controls_feasible(u_proj, spec_cap), u_proj, atol=1e-12)

    # 2. Unconstrained box-only path
    spec_box = InjectorRateControlSpec(
        sched, n_ctrl_periods=12, rate_bounds=(0.0, 150.0 / day), total_inj_max=None
    )
    u_box = project_controls_feasible(u_raw, spec_box)
    np.testing.assert_allclose(u_box, np.clip(u_raw, 0.0, 1.0), atol=1e-14)

    # 3. General SLSQP fallback: total_inj_eq=True
    spec_eq = InjectorRateControlSpec(
        sched,
        n_ctrl_periods=4,
        rate_bounds=(0.0, 150.0 / day),
        total_inj_max=636.0 / day,
        total_inj_eq=True,
    )
    u_eq_raw = rng.uniform(-0.2, 1.2, size=spec_eq.dim)
    u_eq = project_controls_feasible(u_eq_raw, spec_eq)
    assert np.all(u_eq >= -1e-9) and np.all(u_eq <= 1.0 + 1e-9)
    q_eq_m3d = spec_eq.rates_from_u(u_eq) * day
    np.testing.assert_allclose(np.sum(q_eq_m3d, axis=1), 636.0, atol=1e-3)

    # 4. General SLSQP fallback: ramp_max + inequality cap (+ equality)
    spec_ramp = InjectorRateControlSpec(
        sched,
        n_ctrl_periods=4,
        rate_bounds=(0.0, 150.0 / day),
        total_inj_max=636.0 / day,
        ramp_max=0.15,
    )
    u_ramp_raw = np.zeros(spec_ramp.dim, dtype=np.float64)
    u_ramp_raw[:8] = 0.05
    u_ramp_raw[8:16] = 0.95
    u_ramp_raw[16:24] = 0.10
    u_ramp_raw[24:32] = 0.90
    u_ramp = project_controls_feasible(u_ramp_raw, spec_ramp)
    assert np.all(u_ramp >= -1e-9) and np.all(u_ramp <= 1.0 + 1e-9)
    u_ramp_2d = u_ramp.reshape(4, 8)
    diffs = np.abs(np.diff(u_ramp_2d, axis=0))
    assert np.all(diffs <= 0.15 + 1e-5)
    q_ramp_m3d = spec_ramp.rates_from_u(u_ramp) * day
    assert np.all(np.sum(q_ramp_m3d, axis=1) <= 636.0 + 1e-4)

    spec_eq_ramp = InjectorRateControlSpec(
        sched,
        n_ctrl_periods=4,
        rate_bounds=(0.0, 150.0 / day),
        total_inj_max=636.0 / day,
        total_inj_eq=True,
        ramp_max=0.20,
    )
    u_eq_ramp = project_controls_feasible(u_ramp_raw, spec_eq_ramp)
    assert np.all(u_eq_ramp >= -1e-9) and np.all(u_eq_ramp <= 1.0 + 1e-9)
    assert np.all(np.abs(np.diff(u_eq_ramp.reshape(4, 8), axis=0)) <= 0.20 + 1e-5)
    np.testing.assert_allclose(np.sum(spec_eq_ramp.rates_from_u(u_eq_ramp) * day, axis=1), 636.0, atol=1e-2)


def test_enopt_monotonic_improvement_and_reproducibility():
    # 1. Temporal control covariance & covariance gradient unit contracts
    cov = temporal_control_covariance(4, 3, sigma=0.15, corr_len_periods=2.0, ridge=1e-6)
    assert cov.shape == (12, 12)
    np.testing.assert_allclose(cov, cov.T, atol=1e-14)
    eigvals = np.linalg.eigvalsh(cov)
    assert np.all(eigvals > 0.0)

    u_c = np.array([0.5, 0.5, 0.5], dtype=np.float64)
    u_perts = np.array(
        [
            [0.6, 0.4, 0.5, 0.8],
            [0.5, 0.5, 0.7, 0.1],
            [0.5, 0.6, 0.4, 0.9],
        ],
        dtype=np.float64,
    )
    f_perts = np.array([1.2, 0.8, np.nan, 99.0], dtype=np.float64)
    valid_mask = np.array([True, True, True, False], dtype=bool)
    g_pre = enopt_covariance_gradient(
        u_c, u_perts, f_perts, f_curr=1.0, preconditioned=True, valid_mask=valid_mask
    )
    g_reg = enopt_covariance_gradient(
        u_c, u_perts, f_perts, f_curr=1.0, preconditioned=False, ridge=1e-2, valid_mask=valid_mask
    )
    assert g_pre.shape == (3,) and np.all(np.isfinite(g_pre))
    assert g_reg.shape == (3,) and np.all(np.isfinite(g_reg))
    assert g_pre[0] > 0.0  # u[0] > 0.5 increased f_pert

    # All-failed perturbations -> zero gradient without NaN
    g_zero = enopt_covariance_gradient(
        u_c, u_perts, np.array([np.nan, 1.0, 2.0, 3.0]), f_curr=1.0,
        valid_mask=np.array([True, False, False, False]),
    )
    np.testing.assert_allclose(g_zero, 0.0, atol=1e-15)

    # 2. Synthetic ensemble (with linear feasibility spec & occasional failed perturbations)
    G = compute_geometry(cart_grid([2, 2, 1], [20.0, 20.0, 10.0]))
    rock = make_rock(G, 100.0 * milli * darcy, 0.2)
    W = vertical_well(
        [], G, rock, 0, 0, well_type="rate", val=40.0 / day, name="I1",
        comp_i=[1.0, 0.0], sign=1, lims={"rate": 40.0 / day, "bhp": 420.0 * barsa},
    )
    W = vertical_well(
        W, G, rock, 0, 1, well_type="rate", val=40.0 / day, name="I2",
        comp_i=[1.0, 0.0], sign=1, lims={"rate": 40.0 / day, "bhp": 420.0 * barsa},
    )
    W = vertical_well(
        W, G, rock, 1, 1, well_type="bhp", val=395.0 * barsa, name="P1",
        comp_i=[0.0, 1.0], sign=-1, lims={"bhp": 395.0 * barsa},
    )
    sched_syn = simple_schedule(np.full(3, 10.0 * day), W=W)
    spec_syn = InjectorRateControlSpec(
        sched_syn, n_ctrl_periods=3, rate_bounds=(0.0, 100.0 / day), total_inj_max=110.0 / day
    )

    u_star = np.array([0.8, 0.2, 0.7, 0.3, 0.6, 0.4], dtype=np.float64)
    shifts = np.array([-0.5e6, -0.2e6, 0.1e6, 0.3e6], dtype=np.float64)
    w_syn = np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float64)
    eval_counter = {"n": 0}

    def _synth_eval(u_vec: np.ndarray, subset_indices: Optional[Sequence[int]] = None) -> Dict[str, Any]:
        eval_counter["n"] += 1
        idx_arr = np.arange(4, dtype=np.intp) if subset_indices is None else np.asarray(list(subset_indices), dtype=np.intp)
        # Inject an occasional failed perturbation (never on u0 itself)
        if eval_counter["n"] % 7 == 0 and not np.allclose(u_vec, 0.35):
            return {
                "values": np.full(idx_arr.size, np.nan),
                "wct_viol": np.full(idx_arr.size, np.nan),
                "failed": True,
                "weights": w_syn[idx_arr],
            }
        diff = np.asarray(u_vec, dtype=np.float64) - u_star
        base_npv = 5.0e6 - 4.0e6 * float(np.sum(diff * diff))
        vals = base_npv + shifts[idx_arr]
        # WCT violation rises if total injection in period 0 exceeds 0.9 or u[0] > 0.85
        viol = (0.4 * (u_vec[0] - 0.75) + 0.1 * (u_vec[2] - 0.65)) - 0.02 * shifts[idx_arr] / 1e6
        return {
            "values": vals,
            "wct_viol": viol,
            "failed": False,
            "weights": w_syn[idx_arr],
        }

    u0_syn = np.full(spec_syn.dim, 0.35, dtype=np.float64)
    eval_counter["n"] = 0
    res_a = solve_enopt(
        u0_syn, spec_syn, eval_ensemble_fn=_synth_eval,
        alpha=0.25, risk_aversion=0.5, tau_npv=1e5, wct_risk_mode="cvar",
        n_perturbations=8, antithetic=True, pairing="full",
        max_it=12, penalty_ramp=False, seed=777,
    )
    eval_counter["n"] = 0
    res_b = solve_enopt(
        u0_syn, spec_syn, eval_ensemble_fn=_synth_eval,
        alpha=0.25, risk_aversion=0.5, tau_npv=1e5, wct_risk_mode="cvar",
        n_perturbations=8, antithetic=True, pairing="full",
        max_it=12, penalty_ramp=False, seed=777,
    )
    # Bit-identical reproducibility
    np.testing.assert_array_equal(res_a["u_opt"], res_b["u_opt"])
    assert res_a["obj_opt"] == res_b["obj_opt"]
    assert res_a["n_evals"] == res_b["n_evals"]
    assert len(res_a["history"]) == len(res_b["history"])
    for ha, hb in zip(res_a["history"], res_b["history"]):
        assert ha["F_risk"] == hb["F_risk"]
        assert ha["obj"] == hb["obj"]

    # Strict feasibility & global monotonic F_risk when penalty_ramp=False
    assert np.all(res_a["u_opt"] >= -1e-12) and np.all(res_a["u_opt"] <= 1.0 + 1e-12)
    q_syn_m3d = spec_syn.rates_from_u(res_a["u_opt"]) * day
    assert np.all(np.sum(q_syn_m3d, axis=1) <= 110.0 + 1e-7)
    f_hist = [h["F_risk"] for h in res_a["history"]]
    assert all(np.isfinite(f) for f in f_hist)
    for k in range(1, len(f_hist)):
        assert f_hist[k] >= f_hist[k - 1] - 1e-12
    assert f_hist[-1] > f_hist[0]

    # 3. Multi-realization mini-GPSNet with pairing="full" and pairing="one_to_one"
    gpsnet, base_setup = _make_mini_gpsnet_base(n_steps=8, dt_days=20.0, nc_per_edge=6)
    ens = _build_heterogeneous_4member_ensemble(gpsnet, base_setup)
    spec_mini = InjectorRateControlSpec(
        base_setup.schedule,
        n_ctrl_periods=2,
        rate_bounds=(0.0, 120.0 / day),
        total_inj_max=130.0 / day,
        bhp_limit=420.0 * barsa,
    )
    u0_mini = np.array([0.85, 0.85, 0.85, 0.85], dtype=np.float64)  # starts infeasible (204 > 130 m3/d)

    for pairing_mode in ("full", "one_to_one"):
        res_m = solve_enopt(
            u0_mini,
            spec_mini,
            ens,
            econ=_egg_econ(),
            alpha=0.25,
            risk_aversion=0.5,
            tau_npv=2e4,
            wct_limit=0.50,
            early_steps=[0, 1, 2, 3, 4],
            wct_risk_mode="cvar",
            wct_alpha=0.25,
            tau_wct=5e-3,
            wct_penalty_weight=20.0,
            penalty_ramp=True,
            n_perturbations=6,
            antithetic=True,
            pairing=pairing_mode,
            max_it=8,
            seed=123,
            workers=1,
        )
        u_opt = res_m["u_opt"]
        assert np.all(u_opt >= -1e-12) and np.all(u_opt <= 1.0 + 1e-12)
        q_m3d = spec_mini.rates_from_u(u_opt) * day
        assert np.all(q_m3d >= -1e-9) and np.all(q_m3d <= 120.0 + 1e-9)
        assert np.all(np.sum(q_m3d, axis=1) <= 130.0 + 1e-7)

        # Monotonic F_risk within each constant-penalty phase
        hist = res_m["history"]
        assert len(hist) >= 2
        for k in range(1, len(hist)):
            if hist[k]["phase"] == hist[k - 1]["phase"]:
                assert hist[k]["F_risk"] >= hist[k - 1]["F_risk"] - 1e-12
        assert np.isfinite(res_m["obj_opt"])
        assert np.isfinite(res_m["cvar_npv"])


def test_robust_adjoint_and_enopt_out_of_sample_risk_control():
    # End-to-end 4-train / 8-heldout mini-GPSNet integration test.
    # Edge 0 (INJ1 -> PROD1) exhibits severe thief-channel uncertainty across realizations,
    # whereas Edge 2/3 (INJ2 -> PROD1/2) are safe. On nominal, INJ1 looks slightly better
    # so det_nominal allocates heavily to INJ1 and breaks through early on thief realizations.
    gpsnet, base_setup = _make_mini_gpsnet_base(
        n_steps=10, dt_days=20.0, nc_per_edge=6, bhp_lim_bar=420.0, base_rate_m3d=40.0
    )
    pv_nom = np.asarray(base_setup.model.operators.pv, dtype=np.float64).copy()
    T_nom = np.asarray(base_setup.model.operators.T, dtype=np.float64).copy()
    W_nom = base_setup.schedule.control[0].W or []
    WI_nom = [np.asarray(w.WI, dtype=np.float64).copy() for w in W_nom]

    # Tweak nominal so INJ1 corridor (edge 0, 1) is slightly more productive on nominal
    pv_nom[gpsnet.graph.cell_ix[0]] *= 1.3
    T_nom[gpsnet.graph.face_ix[0]] *= 1.2
    base_setup.model.operators.pv[:] = pv_nom
    base_setup.model.operators.T[:] = T_nom

    # Build 12 realizations (indices 0..3 = train, 4..11 = held-out)
    # Mix benign and severe edge-0 thief realizations in both train and held-out
    thief_t_scales = [
        1.0, 14.0, 2.0, 18.0,   # 4 train: 2 moderate/benign, 2 severe thief
        1.1, 12.0, 1.5, 16.0, 2.2, 20.0, 1.3, 15.0,  # 8 held-out: 4 benign, 4 severe thief
    ]
    thief_pv_scales = [
        1.0, 0.22, 0.90, 0.18,
        1.0, 0.25, 0.95, 0.20, 0.85, 0.16, 0.95, 0.22,
    ]
    safe_t_scales = [
        1.0, 0.85, 1.05, 0.80,
        1.0, 0.88, 1.02, 0.82, 0.95, 0.78, 1.04, 0.84,
    ]

    members: List[RealizationMember] = []
    for r in range(12):
        pv_r = pv_nom.copy()
        T_r = T_nom.copy()
        pv_r[gpsnet.graph.cell_ix[0]] *= thief_pv_scales[r]
        T_r[gpsnet.graph.face_ix[0]] *= thief_t_scales[r]
        T_r[gpsnet.graph.face_ix[3]] *= safe_t_scales[r]
        wi_r = [w.copy() for w in WI_nom]
        if thief_t_scales[r] > 5.0:
            wi_r[0] = wi_r[0] * 1.4
        members.append(
            RealizationMember(
                realization_id="ENS_{:02d}".format(r),
                index=r,
                weight=1.0,
                pv=pv_r,
                T=T_r,
                WI=wi_r,
            )
        )

    ens = GeologicalEnsemble(
        base_setup=base_setup,
        members=members,
        train_indices=np.arange(0, 4, dtype=np.intp),
        test_indices=np.arange(4, 12, dtype=np.intp),
        source="perturbed_gpsnet",
    )

    spec = InjectorRateControlSpec(
        base_setup.schedule,
        n_ctrl_periods=2,
        rate_bounds=(0.0, 120.0 / day),
        total_inj_max=140.0 / day,
        bhp_limit=420.0 * barsa,
    )
    lin_eq, lin_ineq = spec.linear_constraints()
    econ = _egg_econ()
    early_steps = [0, 1, 2, 3, 4, 5]  # first 120 days

    # Determine an informative WCT redline: feasible on nominal at moderate injection,
    # violated by aggressive INJ1 injection on thief realizations
    u0 = np.full(spec.dim, 0.45, dtype=np.float64)
    u0 = project_controls_feasible(u0, spec)

    nom_ens = GeologicalEnsemble(
        base_setup=base_setup,
        members=[
            RealizationMember(
                realization_id="NOM", index=0, weight=1.0,
                pv=pv_nom.copy(), T=T_nom.copy(), WI=[w.copy() for w in WI_nom],
            )
        ],
        train_indices=np.array([0], dtype=np.intp),
        test_indices=np.empty(0, dtype=np.intp),
        source="perturbed_gpsnet",
    )
    fwd_nom0 = evaluate_ensemble(nom_ens, spec, u0, econ=econ, wct_limit=0.0, early_steps=early_steps)
    wct_limit = float(fwd_nom0["max_fwct_early"][0]) + 0.08
    obj_scale = max(abs(float(fwd_nom0["npv_disc"][0])), 1e4)

    # 1. Deterministic Nominal baseline
    det_eval = make_ensemble_adjoint_ks_eval(
        nom_ens, spec, indices=[0], econ=econ,
        alpha=0.25, risk_aversion=0.0, wct_limit=wct_limit, early_steps=early_steps,
        wct_risk_mode="mean", ks_beta_time=120.0, smooth_weight=1e-3, obj_scale=obj_scale,
    )
    res_det = solve_ks_slsqp(
        u0, det_eval, lin_eq=lin_eq, lin_ineq=lin_ineq,
        max_it=20, ftol=1e-6, obj_scale=obj_scale, viol_tol=5e-3,
    )
    u_det = res_det["u_opt"]

    # 2. Robust Ensemble-Adjoint (Mean-CVaR with CVaR WCT risk control)
    rob_adj_eval = make_ensemble_adjoint_ks_eval(
        ens, spec, indices=ens.train_indices, econ=econ,
        alpha=0.25, risk_aversion=0.5, tau_npv=0.05 * obj_scale,
        wct_limit=wct_limit, early_steps=early_steps,
        wct_risk_mode="cvar", wct_alpha=0.25, tau_wct=4e-3,
        ks_beta_time=160.0, smooth_weight=1e-3, obj_scale=obj_scale,
    )
    res_adj = solve_ks_slsqp(
        u0, rob_adj_eval, lin_eq=lin_eq, lin_ineq=lin_ineq,
        max_it=25, ftol=1e-6, obj_scale=obj_scale, viol_tol=5e-3,
    )
    u_adj = res_adj["u_opt"]

    # 3. Robust EnOpt
    res_enopt = solve_enopt(
        u0, spec, ens, indices=ens.train_indices, econ=econ,
        alpha=0.25, risk_aversion=0.5, tau_npv=0.05 * obj_scale,
        wct_limit=wct_limit, early_steps=early_steps,
        wct_risk_mode="cvar", wct_alpha=0.25, tau_wct=4e-3,
        wct_penalty_weight=40.0, penalty_ramp=True, smooth_weight=1e-3,
        obj_scale=obj_scale, n_perturbations=8, antithetic=True, pairing="full",
        max_it=16, step_size0=0.20, viol_tol=5e-3, seed=123,
    )
    u_enopt = res_enopt["u_opt"]

    # Verify strict control & training feasibility for both robust methods
    for name, u_pol, res_pol in (
        ("robust_adjoint", u_adj, res_adj),
        ("robust_enopt", u_enopt, res_enopt),
    ):
        assert res_pol["feasible"], "{} failed to converge to a feasible schedule".format(name)
        assert np.all(u_pol >= -1e-12) and np.all(u_pol <= 1.0 + 1e-12)
        q_m3d = spec.rates_from_u(u_pol) * day
        assert np.all(q_m3d >= -1e-9) and np.all(q_m3d <= 120.0 + 1e-9)
        assert np.all(np.sum(q_m3d, axis=1) <= 140.0 + 1e-6)

    # Evaluate all 3 policies on the 8 held-out realizations
    ho_det = evaluate_ensemble(ens, spec, u_det, indices=ens.test_indices, econ=econ, wct_limit=wct_limit, early_steps=early_steps)
    ho_adj = evaluate_ensemble(ens, spec, u_adj, indices=ens.test_indices, econ=econ, wct_limit=wct_limit, early_steps=early_steps)
    ho_enopt = evaluate_ensemble(ens, spec, u_enopt, indices=ens.test_indices, econ=econ, wct_limit=wct_limit, early_steps=early_steps)

    def _summarize_ho(ev: Dict[str, Any]) -> Dict[str, float]:
        npvs = ev["npv_disc"]
        cvar_npv, _, _ = cvar_lower(npvs, alpha=0.25, weights=ev["weights"])
        p10_npv = float(np.percentile(npvs, 10.0))
        exceed_prob = float(np.mean(ev["max_fwct_early"] > wct_limit + 5e-3))
        cvar_wct, _, _ = cvar_upper(ev["max_fwct_early"], alpha=0.25, weights=ev["weights"])
        max_bhp = float(np.max(ev["max_inj_bhp_bar"]))
        return {
            "cvar_npv": cvar_npv,
            "p10_npv": p10_npv,
            "exceed_prob": exceed_prob,
            "cvar_wct": cvar_wct,
            "max_bhp": max_bhp,
        }

    s_det = _summarize_ho(ho_det)
    s_adj = _summarize_ho(ho_adj)
    s_enopt = _summarize_ho(ho_enopt)

    assert s_adj["max_bhp"] <= 420.0 + 1e-2
    assert s_enopt["max_bhp"] <= 420.0 + 1e-2

    # Both robust methods beat det_nominal on held-out tail NPV (CVaR/P10) AND early-WCT risk
    assert s_adj["cvar_npv"] > s_det["cvar_npv"] or s_adj["p10_npv"] > s_det["p10_npv"]
    assert s_enopt["cvar_npv"] > s_det["cvar_npv"] or s_enopt["p10_npv"] > s_det["p10_npv"]
    assert s_adj["exceed_prob"] <= s_det["exceed_prob"]
    assert s_enopt["exceed_prob"] <= s_det["exceed_prob"]
    assert s_adj["cvar_wct"] < s_det["cvar_wct"]
    assert s_enopt["cvar_wct"] < s_det["cvar_wct"]


# ---------------------------------------------------------------------------
# 3. R1 Ensemble Builders & Integrity
# ---------------------------------------------------------------------------


def test_r1_perturbed_fallback_and_3d_corridor_descriptors(tmpdir):
    tmp_path = Path(str(tmpdir))
    gpsnet, base_setup = _make_mini_gpsnet_base(n_steps=6, dt_days=20.0, nc_per_edge=6)

    ens1 = build_perturbed_gpsnet_ensemble(
        base_setup, gpsnet, cal_params_csv=None,
        n_members=15, n_train=5, n_test=10, seed=321,
    )
    ens2 = build_perturbed_gpsnet_ensemble(
        base_setup, gpsnet, cal_params_csv=None,
        n_members=15, n_train=5, n_test=10, seed=321,
    )

    assert ens1.source == "perturbed_gpsnet"
    assert len(ens1.members) == 15
    assert ens1.train_indices.size == 5
    assert ens1.test_indices.size == 10
    assert set(ens1.train_indices.tolist()).isdisjoint(set(ens1.test_indices.tolist()))
    np.testing.assert_array_equal(ens1.train_indices, ens2.train_indices)
    np.testing.assert_array_equal(ens1.test_indices, ens2.test_indices)

    pv_init = np.asarray(base_setup.model.operators.pv, dtype=np.float64)
    T_init = np.asarray(base_setup.model.operators.T, dtype=np.float64)
    WI_init = [np.asarray(w.WI, dtype=np.float64) for w in (base_setup.schedule.control[0].W or [])]

    for m1, m2 in zip(ens1.members, ens2.members):
        np.testing.assert_allclose(m1.pv, m2.pv, rtol=0.0, atol=0.0)
        np.testing.assert_allclose(m1.T, m2.T, rtol=0.0, atol=0.0)
        assert np.all(m1.pv >= 0.01 * pv_init - 1e-18) and np.all(m1.pv <= 5.0 * pv_init + 1e-18)
        assert np.all(m1.T >= 0.001 * T_init - 1e-30) and np.all(m1.T <= 100.0 * T_init + 1e-18)
        for wi_m, wi_0 in zip(m1.WI, WI_init):
            assert np.all(wi_m >= 0.001 * wi_0 - 1e-30) and np.all(wi_m <= 20.0 * wi_0 + 1e-18)

    # Invalid split counts raise ValueError
    with pytest.raises(ValueError):
        build_perturbed_gpsnet_ensemble(base_setup, gpsnet, n_members=10, n_train=0, n_test=5)
    with pytest.raises(ValueError):
        build_perturbed_gpsnet_ensemble(base_setup, gpsnet, n_members=10, n_train=6, n_test=5)

    # Representative P10/P50/P90 selection
    rep = select_representative_realizations(
        [10.0, 50.0, 20.0, 90.0, 30.0, 40.0, 60.0, 70.0, 80.0, 100.0],
        ["R{}".format(i) for i in range(10)],
    )
    assert set(rep.keys()) == {"P10", "P50", "P90"}
    assert rep["P10"]["value"] <= rep["P50"]["value"] <= rep["P90"]["value"]

    # Conditional 3D Egg natural sort & corridor descriptor extraction
    if EGG_DECK_PATH.is_file() and EGG_PERM_DIR.is_dir():
        unsorted_paths = [
            EGG_PERM_DIR / "PERM10_ECL.INC",
            EGG_PERM_DIR / "PERM2_ECL.INC",
            EGG_PERM_DIR / "PERM1_ECL.INC",
        ]
        if all(p.is_file() for p in unsorted_paths):
            desc = compute_egg_3d_corridor_descriptors(
                EGG_DECK_PATH, unsorted_paths, edges=EGG_15_EDGES, corridor_radius_m=40.0, n_bins=8
            )
            # Verify natural numeric sorting: PERM1, PERM2, PERM10
            if "realization_ids" in desc:
                ids = list(desc["realization_ids"])
                nums = [int(re.search(r"(\d+)", str(s)).group(1)) for s in ids]
                assert nums == [1, 2, 10]
            if "perm_inc_paths" in desc:
                stems = [Path(str(p)).stem for p in desc["perm_inc_paths"]]
                nums = [int(re.search(r"(\d+)", s).group(1)) for s in stems]
                assert nums == [1, 2, 10]

            WI_arr = np.asarray(desc["WI"], dtype=np.float64)
            K_harm = np.asarray(desc["K_harm"], dtype=np.float64)
            eta_sw = np.asarray(desc["eta_sweep"], dtype=np.float64)
            assert WI_arr.shape == (3, 12)
            assert K_harm.shape == (3, 15)
            assert eta_sw.shape == (3, 15)
            assert np.all(np.isfinite(WI_arr)) and np.all(WI_arr > 0.0)
            assert np.all(np.isfinite(K_harm)) and np.all(K_harm >= 0.0)
            assert np.all(np.isfinite(eta_sw)) and np.all((eta_sw >= 0.0) & (eta_sw <= 1.0 + 1e-12))
            assert np.asarray(desc["WI_nom"]).shape == (12,)
            assert np.asarray(desc["K_harm_nom"]).shape == (15,)
            assert np.asarray(desc["eta_sweep_nom"]).shape == (15,)

            # Also verify build_egg_3d_gpsnet_ensemble on a tiny 3-file subset + cache roundtrip
            if CAL_PARAMS_CSV.is_file():
                mini_perm_dir = tmp_path / "mini_perms"
                mini_perm_dir.mkdir()
                for p_src in unsorted_paths:
                    shutil.copy2(str(p_src), str(mini_perm_dir / p_src.name))
                cache_file = tmp_path / "egg_ens_cache.npz"
                ens_3d = build_egg_3d_gpsnet_ensemble(
                    EGG_DECK_PATH,
                    CAL_PARAMS_CSV,
                    perm_dir=mini_perm_dir,
                    n_train=2,
                    n_test=1,
                    seed=123,
                    cache_path=cache_file,
                )
                assert ens_3d.source == "egg_3d_perm"
                assert len(ens_3d.members) == 3
                assert cache_file.is_file()
                nums_m = [int(re.search(r"(\d+)", m.realization_id).group(1)) for m in ens_3d.members]
                assert nums_m == [1, 2, 10]
                assert ens_3d.train_indices.size == 2 and ens_3d.test_indices.size == 1
                assert set(ens_3d.train_indices.tolist()).isdisjoint(set(ens_3d.test_indices.tolist()))

                # Reload from cache
                ens_3d_cached = build_egg_3d_gpsnet_ensemble(
                    EGG_DECK_PATH,
                    CAL_PARAMS_CSV,
                    perm_dir=mini_perm_dir,
                    n_train=2,
                    n_test=1,
                    seed=123,
                    cache_path=cache_file,
                    force_rebuild=False,
                )
                assert len(ens_3d_cached.members) == 3
                np.testing.assert_allclose(ens_3d_cached.members[0].T, ens_3d.members[0].T, rtol=1e-12)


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


def test_robust_benchmark_cli_help():
    if not ROBUST_SCRIPT_PATH.is_file():
        if os.environ.get("PYMRST_REQUIRE_EGG_REPORT") == "1":
            pytest.fail("Missing robust benchmark entrypoint: {}".format(ROBUST_SCRIPT_PATH))
        pytest.skip("Robust benchmark script not yet generated at {}".format(ROBUST_SCRIPT_PATH))

    proc = subprocess.run(
        [sys.executable, str(ROBUST_SCRIPT_PATH), "--help"],
        cwd=str(REPO_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        universal_newlines=True,
        timeout=30,
    )
    assert proc.returncode == 0, "CLI --help failed: {}".format(proc.stderr)
    expected_flags = (
        "--deck", "--perm-dir", "--cal-dir", "--phase1-dir", "--output-dir",
        "--n-train", "--n-test", "--alpha", "--risk-aversion",
        "--wcut-redline", "--early-days", "--discount", "--n-ctrl",
        "--smooth-weight", "--seed", "--workers",
        "--skip-3d", "--force-ensemble", "--force-opt",
    )
    for flag in expected_flags:
        assert flag in proc.stdout, "Missing CLI flag {} in --help output".format(flag)


def test_robust_report_deliverables():
    if os.environ.get("PYMRST_REQUIRE_EGG_REPORT") != "1":
        pytest.skip(
            "Full robust optimization deliverables check gated on PYMRST_REQUIRE_EGG_REPORT=1."
        )

    rdir = ROBUST_REPORT_DIR
    required_files = [
        rdir / "REPORT.md",
        rdir / "metrics.json",
        rdir / "ensemble_manifest.csv",
        rdir / "heldout_evaluation.csv",
        rdir / "policy_summary.csv",
        rdir / "validation_3d.csv",
        rdir / "schedules.npz",
        rdir / "ensemble_cache.npz",
        rdir / "opt_cache.npz",
    ]
    for fpath in required_files:
        assert fpath.is_file(), "Missing deliverable file: {}".format(fpath)
        assert fpath.stat().st_size > 0, "Empty deliverable file: {}".format(fpath)

    # Plots check
    plots_dir = rdir / "plots"
    assert plots_dir.is_dir(), "Missing plots directory: {}".format(plots_dir)
    for pname in EXPECTED_ROBUST_PLOTS:
        ppath = plots_dir / pname
        assert ppath.is_file(), "Missing plot: {}".format(ppath)
        assert ppath.stat().st_size > 0, "Empty plot: {}".format(ppath)
        with open(str(ppath), "rb") as f:
            magic = f.read(8)
        assert magic.startswith(b"\x89PNG"), "Invalid PNG header in {}".format(ppath)

    # metrics.json schema check
    with open(str(rdir / "metrics.json"), "r", encoding="utf-8") as f:
        metrics = json.load(f)

    expected_top_keys = {
        "meta", "economics", "optimization", "train_summary", "heldout_summary",
        "representative_3d_realizations", "validation_3d",
        "core_solver_verification", "plots",
    }
    assert expected_top_keys.issubset(set(metrics.keys()))

    meta = metrics["meta"]
    for mk in (
        "deck", "perm_dir", "ensemble_source", "n_total", "n_train", "n_test",
        "alpha", "risk_aversion", "wcut_redline", "early_days", "seed",
        "winning_robust_adjoint", "core_hashes_all_match",
    ):
        assert mk in meta, "Missing meta key: {}".format(mk)
    assert meta["core_hashes_all_match"] is True

    for ek in ("oil_price", "water_prod_cost", "water_inj_cost", "discount_factor"):
        assert ek in metrics["economics"]

    opt = metrics["optimization"]
    for opt_pol in ("robust_adjoint_mean_cvar", "robust_adjoint_cvar", "robust_enopt"):
        assert opt_pol in opt
        for ok in (
            "obj_opt", "feasible", "max_viol", "n_evals",
            "wall_time_s", "max_inj_bhp_bar", "max_period_inj_m3d",
        ):
            assert ok in opt[opt_pol]
        assert opt[opt_pol]["feasible"] is True, "{} not feasible".format(opt_pol)
        assert opt[opt_pol]["max_inj_bhp_bar"] <= 420.0 + 1e-3
        assert opt[opt_pol]["max_period_inj_m3d"] <= 636.0 + 1e-4

    policies = (
        "uniform_base", "det_nominal", "robust_adjoint_mean_cvar",
        "robust_adjoint_cvar", "robust_enopt",
    )
    summary_keys = (
        "mean_npv", "std_npv", "p10_npv", "p50_npv", "p90_npv", "cvar_npv",
        "wct_exceed_prob", "mean_max_fwct_early", "cvar_max_fwct_early",
        "worst_fwct_early", "mean_cum_oil_m3", "mean_cum_water_prod_m3", "max_inj_bhp_bar",
    )
    for split_key in ("train_summary", "heldout_summary"):
        for pol in policies:
            assert pol in metrics[split_key]
            for sk in summary_keys:
                assert sk in metrics[split_key][pol]
                assert np.isfinite(float(metrics[split_key][pol][sk]))

    # Out-of-sample held-out risk-control acceptance criteria
    win_adj = meta["winning_robust_adjoint"]
    assert win_adj in ("robust_adjoint_mean_cvar", "robust_adjoint_cvar")
    ho = metrics["heldout_summary"]
    det_ho = ho["det_nominal"]
    for rob_pol in (win_adj, "robust_enopt"):
        rob_ho = ho[rob_pol]
        assert (
            rob_ho["cvar_npv"] > det_ho["cvar_npv"]
            or rob_ho["p10_npv"] > det_ho["p10_npv"]
        ), "{} failed to beat det_nominal on held-out CVaR/P10 NPV".format(rob_pol)
        assert rob_ho["wct_exceed_prob"] <= det_ho["wct_exceed_prob"] + 1e-12, (
            "{} wct_exceed_prob {} > det_nominal {}".format(
                rob_pol, rob_ho["wct_exceed_prob"], det_ho["wct_exceed_prob"]
            )
        )
        assert rob_ho["max_inj_bhp_bar"] <= 420.0 + 1e-3

    rep_3d = metrics["representative_3d_realizations"]
    for q_lbl in ("Nominal", "P10", "P50", "P90"):
        assert q_lbl in rep_3d

    expected_3d_pairs = set(
        (q_lbl, pol)
        for q_lbl in ("Nominal", "P10", "P50", "P90")
        for pol in ("det_nominal", win_adj, "robust_enopt")
    )
    val_3d = metrics["validation_3d"]
    assert isinstance(val_3d, dict) and len(val_3d) > 0
    seen_3d_pairs = set()
    for v_rec in val_3d.values():
        for vk in (
            "realization_id", "quantile_label", "policy",
            "npv_disc_usd", "npv_undisc_usd", "cum_oil_m3", "cum_water_prod_m3",
            "max_fwct_early", "fwct_end", "max_inj_bhp_bar", "t_3d_s",
        ):
            assert vk in v_rec
        assert float(v_rec["max_fwct_early"]) <= 0.85 + 1e-3
        assert float(v_rec["max_inj_bhp_bar"]) <= 420.0 + 1e-3
        seen_3d_pairs.add((str(v_rec["quantile_label"]), str(v_rec["policy"])))
    assert expected_3d_pairs.issubset(seen_3d_pairs), (
        "Missing 3D validation pairs in metrics.json: {}".format(expected_3d_pairs - seen_3d_pairs)
    )

    assert metrics["core_solver_verification"]["all_match"] is True
    assert set(metrics["plots"]) == set(EXPECTED_ROBUST_PLOTS)

    # CSV schema checks
    csv_schemas = {
        "ensemble_manifest.csv": [
            "index", "realization_id", "split", "perm_inc_path",
            "wi_scale_mean", "t_scale_mean", "pv_scale_mean",
            "base_npv_disc_usd", "det_npv_disc_usd",
        ],
        "heldout_evaluation.csv": [
            "policy", "index", "realization_id", "npv_disc_usd", "npv_undisc_usd",
            "cum_oil_m3", "cum_water_prod_m3", "cum_water_inj_m3",
            "max_fwct_early", "fwct_end", "max_inj_bhp_bar", "wct_exceeded",
        ],
        "policy_summary.csv": [
            "policy", "split", "mean_npv_usd", "std_npv_usd",
            "p10_npv_usd", "p50_npv_usd", "p90_npv_usd", "cvar_npv_usd",
            "wct_exceed_prob", "mean_max_fwct_early", "cvar_max_fwct_early",
            "worst_fwct_early", "max_inj_bhp_bar",
        ],
        "validation_3d.csv": [
            "quantile_label", "realization_id", "policy",
            "npv_disc_usd", "npv_undisc_usd", "cum_oil_m3", "cum_water_prod_m3",
            "max_fwct_early", "fwct_end", "max_inj_bhp_bar", "t_3d_s",
        ],
    }
    for fname, expected_cols in csv_schemas.items():
        with open(str(rdir / fname), "r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            assert reader.fieldnames == expected_cols, "Bad CSV header in {}".format(fname)
            rows = list(reader)
        assert len(rows) >= 1, "Empty CSV {}".format(fname)
        if fname == "validation_3d.csv":
            csv_3d_pairs = set()
            for r in rows:
                assert float(r["max_fwct_early"]) <= 0.85 + 1e-3
                assert float(r["max_inj_bhp_bar"]) <= 420.0 + 1e-3
                csv_3d_pairs.add((str(r["quantile_label"]), str(r["policy"])))
            assert expected_3d_pairs.issubset(csv_3d_pairs), (
                "Missing 3D validation pairs in validation_3d.csv: {}".format(
                    expected_3d_pairs - csv_3d_pairs
                )
            )

    # NPZ schema & schedule feasibility checks
    with np.load(str(rdir / "schedules.npz"), allow_pickle=False) as sched_data:
        for pol in policies:
            u_key = "u_" + pol
            q_key = "q_" + pol + "_m3d"
            assert u_key in sched_data, "Missing {} in schedules.npz".format(u_key)
            assert q_key in sched_data, "Missing {} in schedules.npz".format(q_key)
            u_arr = np.asarray(sched_data[u_key], dtype=np.float64)
            q_arr = np.asarray(sched_data[q_key], dtype=np.float64)
            assert np.all(u_arr >= -1e-12) and np.all(u_arr <= 1.0 + 1e-12)
            assert np.all(q_arr >= -1e-6) and np.all(q_arr <= 150.0 + 1e-6)
            assert np.all(np.sum(q_arr.reshape(-1, 8), axis=1) <= 636.0 + 1e-4)

    for cache_name in ("ensemble_cache.npz", "opt_cache.npz"):
        with np.load(str(rdir / cache_name), allow_pickle=True) as cdata:
            assert len(cdata.files) > 0, "Empty archive {}".format(cache_name)

    # REPORT.md required sections
    report_text = (rdir / "REPORT.md").read_text(encoding="utf-8")
    required_sections = (
        "## 1. Executive Summary",
        "## 2. Multi-Realization Geological Ensemble & Split (R1)",
        "## 3. Training Convergence & Feasibility",
        "## 4. Out-of-Sample Held-Out Risk-Control Comparison",
        "## 5. 3D Fine-Scale Egg Transfer Validation (Nominal, P10, P50, P90)",
        "## 6. Core Solver Verification",
    )
    for sec in required_sections:
        assert sec in report_text, "Missing section in REPORT.md: {}".format(sec)
    for pname in EXPECTED_ROBUST_PLOTS:
        assert pname in report_text, "Plot {} not referenced in REPORT.md".format(pname)
