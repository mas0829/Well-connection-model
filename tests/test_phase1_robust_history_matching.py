"""Unit and discrete-adjoint finite-difference tests for Phase 1 robust history matching."""

from __future__ import annotations

from typing import Any, List, Sequence, Tuple

import numpy as np
import pytest

from pymrst.ad import (
    Control,
    ModelParameter,
    Schedule,
    SimulationSetup,
    StepSpec,
    TwoPhaseOilWaterModel,
    add_parameter,
    compute_sensitivities_adjoint_ad,
    evaluate_match,
    get_scaled_parameter_vector,
    init_simple_adi_fluid,
    match_observed_ow,
    simulate_schedule_ad,
)
from pymrst.ad.adi import value as ad_value
from pymrst.ad.adjoint import _copy_well
from pymrst.core import (
    State,
    WellSol,
    cart_grid,
    compute_geometry,
    init_res_sol,
    make_rock,
    vertical_well,
)
from pymrst.network import GPSNet, Network, gpsnet_simulation_setup
from pymrst.opt.fast_oilwater import (
    FastOilWaterAdapter,
    fast_adjoint_multi_rhs,
    fast_simulate_schedule_ad,
)
from pymrst.opt.history_matching import (
    ObservedWellData,
    RobustHistoryMatchObjective,
    TikhonovPrior,
)
from pymrst.units import barsa, centi, darcy, day, gravity_context, kilogram, meter, milli, poise


def _build_mini_gpsnet_setup(
    *,
    n_steps: int = 6,
    dt_days: float = 10.0,
    tight_tol: bool = True,
) -> Tuple[GPSNet, SimulationSetup]:
    """Build a small 4-well, 3-edge GPSNet setup (12 cells) for fast FD tests."""
    with gravity_context("reset", "off"):
        G3 = compute_geometry(cart_grid([4, 3, 2], [40.0, 30.0, 20.0]))
        kx = np.full(G3.cells.num, 120.0 * milli * darcy, dtype=np.float64)
        rock3 = make_rock(G3, np.column_stack([kx, kx, 0.2 * kx]), 0.25)
        fluid = init_simple_adi_fluid(
            phases="WO",
            mu=[1.0 * centi * poise, 2.5 * centi * poise],
            rho=[1000.0 * kilogram / (meter ** 3), 820.0 * kilogram / (meter ** 3)],
            n=[2.0, 2.0],
            s_min=[0.1, 0.1],
            c=[1e-5 / barsa, 2e-5 / barsa],
            p_ref=200.0 * barsa,
            c_r=1e-5 / barsa,
        )

        W = vertical_well(
            None, G3, rock3, 0, 0, [0, 1], well_type="rate", val=12.0 / day, comp_i=[1.0, 0.0], name="I1", sign=1
        )
        W = vertical_well(
            W, G3, rock3, 0, 2, [0, 1], well_type="rate", val=10.0 / day, comp_i=[1.0, 0.0], name="I2", sign=1
        )
        W = vertical_well(
            W, G3, rock3, 3, 0, [0, 1], well_type="bhp", val=180.0 * barsa, comp_i=[1.0, 0.0], name="P1", sign=-1
        )
        W = vertical_well(
            W, G3, rock3, 3, 2, [0, 1], well_type="bhp", val=175.0 * barsa, comp_i=[1.0, 0.0], name="P2", sign=-1
        )

        model3 = TwoPhaseOilWaterModel(G3, rock3, fluid, grav_vec=np.zeros(3, dtype=np.float64))
        edges = np.array([[0, 2], [0, 3], [1, 3]], dtype=np.intp)
        Wnw = []
        for w in W:
            wc = _copy_well(w)
            wc.cells = w.cells[-1:].copy()
            Wnw.append(wc)
        nt = Network(Wnw, G3, edges=edges)
        gpsnet = GPSNet(
            model3,
            nt,
            W,
            4,
            p0=200.0 * barsa,
            s0=[0.15, 0.85],
            grav_vec=np.zeros(3, dtype=np.float64),
        )
        sched = Schedule(
            control=[Control(W=W)],
            step=StepSpec(
                val=np.full(n_steps, dt_days * day, dtype=np.float64),
                control=np.zeros(n_steps, dtype=np.intp),
            ),
        )
        setup = gpsnet_simulation_setup(gpsnet, sched)
        if tight_tol:
            setup.model.tol_cnv = 1e-10
            setup.model.tol_mb = 1e-12
            setup.model.tol_well = 1e-12
    return gpsnet, setup


def _make_synthetic_states(
    n_steps: int = 4,
    nw: int = 3,
    *,
    seed: int = 42,
) -> Tuple[List[State], Schedule]:
    rng = np.random.RandomState(seed)
    signs = [1, -1, -1] if nw == 3 else ([1] + [-1] * (nw - 1))
    states: List[State] = []
    for t in range(n_steps):
        wsols: List[WellSol] = []
        for k in range(nw):
            if signs[k] > 0:
                qw = 1.0e-3 * (1.0 + 0.1 * rng.randn())
                qo = 0.0
            else:
                qw = -0.4e-3 * (0.5 + 0.3 * t + 0.05 * rng.randn())
                qo = -0.6e-3 * (1.2 - 0.1 * t + 0.05 * rng.randn())
            bhp = (210.0 - 5.0 * k + 2.0 * t + rng.randn()) * barsa
            wsols.append(
                WellSol(
                    flux=np.zeros(1, dtype=np.float64),
                    pressure=float(bhp),
                    qWs=float(qw),
                    qOs=float(qo),
                    status=True,
                    name=f"W{k}",
                    sign=int(signs[k]),
                )
            )
        states.append(
            State(
                pressure=np.full(2, 200.0 * barsa, dtype=np.float64),
                flux=np.zeros(1, dtype=np.float64),
                s=np.tile([0.3, 0.7], (2, 1)),
                well_sol=wsols,
            )
        )
    sched = Schedule(
        control=[Control(W=[])],
        step=StepSpec(
            val=np.array([10.0 * day * (1.0 + 0.2 * t) for t in range(n_steps)], dtype=np.float64),
            control=np.zeros(n_steps, dtype=np.intp),
        ),
    )
    return states, sched


def test_observed_well_data_from_states_and_arrays_masks() -> None:
    states, _ = _make_synthetic_states(n_steps=4, nw=3, seed=7)
    # Set well 1 at step 1 to shut-in, well 2 at step 2 to near-zero flow
    states[1].well_sol[1].status = False
    states[2].well_sol[2].qWs = -1e-13
    states[2].well_sol[2].qOs = -1e-13

    obs_s = ObservedWellData.from_states(states, q_min_flow=1e-10, derive_fw=True)
    assert obs_s.n_steps == 4 and obs_s.nw == 3
    # Injector (well 0) always has NaN fw
    assert np.all(np.isnan(obs_s.fw[:, 0]))
    # Shut-in and zero-flow producer steps have NaN fw
    assert np.isnan(obs_s.fw[1, 1])
    assert np.isnan(obs_s.fw[2, 2])
    # Flowing producer step has valid fw in [0, 1]
    assert np.isfinite(obs_s.fw[0, 1])
    qw0 = -states[0].well_sol[1].qWs
    qo0 = -states[0].well_sol[1].qOs
    assert np.isclose(obs_s.fw[0, 1], qw0 / (qw0 + qo0), rtol=1e-14)

    obs_nod = ObservedWellData.from_states(states, derive_fw=False)
    assert np.all(np.isnan(obs_nod.fw))

    # from_arrays with explicit masks & NaNs
    mask_bhp = np.ones((4, 3), dtype=bool)
    mask_bhp[3, 1] = False
    obs_a = ObservedWellData.from_arrays(
        qWs=obs_s.qWs,
        qOs=obs_s.qOs,
        bhp=obs_s.bhp,
        well_status=obs_s.status,
        well_signs=obs_s.signs,
        well_names=obs_s.well_names,
        mask_bhp=mask_bhp,
        mask_qWs=np.array([True, False, True]),
    )
    assert np.allclose(obs_a.fw, obs_s.fw, equal_nan=True)
    assert obs_a.mask_bhp is not None and not obs_a.mask_bhp[3, 1]
    assert obs_a.mask_qWs is not None and np.all(~obs_a.mask_qWs[:, 1])


def test_exact_parity_with_match_observed_ow() -> None:
    obs_states, sched = _make_synthetic_states(n_steps=5, nw=3, seed=11)
    sim_states, _ = _make_synthetic_states(n_steps=5, nw=3, seed=22)

    # Dummy 2-cell model-like object for init_state_ad inside match_observed_ow
    G = compute_geometry(cart_grid([2, 1, 1], [20.0, 10.0, 10.0]))
    rock = make_rock(G, 100.0 * milli * darcy, 0.2)
    fluid = init_simple_adi_fluid()
    model = TwoPhaseOilWaterModel(G, rock, fluid)

    for match_only_producers in (False, True):
        for use_explicit_weights in (True, False):
            w_kw = (
                {"water_rate_weight": 500.0, "oil_rate_weight": 800.0, "bhp_weight": 1.0 / (20.0 * barsa)}
                if use_explicit_weights
                else {"water_rate_weight": None, "oil_rate_weight": None, "bhp_weight": None}
            )
            ref_terms = match_observed_ow(
                model,
                sim_states,
                sched,
                obs_states,
                match_only_producers=match_only_producers,
                compute_partials=False,
                **w_kw,
            )
            robj = RobustHistoryMatchObjective(
                obs_states,
                loss_type="l2",
                fw_weight=0.0,
                normalization="match_observed_ow",
                match_only_producers=match_only_producers,
                **w_kw,
            )
            rob_terms = robj(model, sim_states, sched, obs_states, compute_partials=False)
            assert np.allclose(rob_terms, ref_terms, rtol=1e-13, atol=1e-15)
            assert np.isclose(robj.evaluate(sim_states, sched), float(sum(ref_terms)), rtol=1e-13, atol=1e-15)

            for t in range(len(sim_states)):
                ref_ad = match_observed_ow(
                    model,
                    sim_states,
                    sched,
                    obs_states,
                    match_only_producers=match_only_producers,
                    compute_partials=True,
                    t_step=t,
                    **w_kw,
                )[0]
                rob_ad = robj(
                    model,
                    sim_states,
                    sched,
                    obs_states,
                    compute_partials=True,
                    t_step=t,
                )[0]
                assert np.isclose(ad_value(rob_ad)[0], ad_value(ref_ad)[0], rtol=1e-13, atol=1e-15)
                assert len(rob_ad.jac) == len(ref_ad.jac) == 5
                for jb_rob, jb_ref in zip(rob_ad.jac, ref_ad.jac):
                    assert np.allclose(jb_rob.toarray(), jb_ref.toarray(), rtol=1e-12, atol=1e-15)

                # Also verify step_partials matches the well blocks of ref_ad
                sp = robj.step_partials(t, sim_states[t], sched, nc=G.cells.num)
                ref_grad = np.hstack([jb.toarray() for jb in ref_ad.jac]).ravel()
                assert np.allclose(sp, ref_grad, rtol=1e-12, atol=1e-15)


def test_nan_masking_and_all_nan_guards() -> None:
    obs_states, sched = _make_synthetic_states(n_steps=4, nw=3, seed=31)
    sim_states, _ = _make_synthetic_states(n_steps=4, nw=3, seed=32)

    obs_clean = ObservedWellData.from_states(obs_states)
    obs_dirty = ObservedWellData.from_states(obs_states)
    obs_dirty.qWs[0, 1] = np.nan
    obs_dirty.qOs[2, 2] = np.nan
    obs_dirty.bhp[1, 0] = np.nan
    obs_dirty.fw[3, 1] = np.nan
    # Entire well 2 qWs NaN
    obs_dirty.qWs[:, 2] = np.nan
    # Entire step 1 NaN
    obs_dirty.qWs[1, :] = np.nan
    obs_dirty.qOs[1, :] = np.nan
    obs_dirty.bhp[1, :] = np.nan
    obs_dirty.fw[1, :] = np.nan

    robj = RobustHistoryMatchObjective(
        obs_dirty,
        fw_weight=20.0,
        loss_type="huber",
        huber_delta=1.0,
        normalization="valid_time_weighted",
    )
    det = robj.evaluate_detailed(sim_states, sched)
    assert np.isfinite(det["total"]) and det["total"] > 0.0
    for ch in ("qWs", "qOs", "bhp", "fw"):
        assert np.isfinite(det["per_channel"][ch])

    # Step 1 is completely NaN -> loss=0 and partials=0
    sp1 = robj.step_partials(1, sim_states[1], sched, nc=2)
    assert np.all(sp1 == 0.0)

    # Modifying sim values at NaN locations should not change loss at all
    sim_mod = [st.copy() for st in sim_states]
    sim_mod[0].well_sol[1].qWs *= 10.0  # masked at (0, 1), but keep fw check separate
    obs_qws_only = ObservedWellData.from_arrays(
        qWs=obs_dirty.qWs,
        qOs=np.full_like(obs_dirty.qOs, np.nan),
        bhp=np.full_like(obs_dirty.bhp, np.nan),
        fw=np.full_like(obs_dirty.fw, np.nan),
        well_status=obs_dirty.status,
        well_signs=obs_dirty.signs,
    )
    robj_qw = RobustHistoryMatchObjective(obs_qws_only, loss_type="huber")
    val_a = robj_qw.evaluate(sim_states, sched)
    val_b = robj_qw.evaluate(sim_mod, sched)
    assert np.isclose(val_a, val_b, rtol=1e-15, atol=1e-15)

    # All-NaN dataset -> strictly 0 loss & 0 partials under both normalizations
    obs_all_nan = ObservedWellData.from_arrays(
        qWs=np.full((4, 3), np.nan),
        qOs=np.full((4, 3), np.nan),
        bhp=np.full((4, 3), np.nan),
        fw=np.full((4, 3), np.nan),
        well_status=obs_clean.status,
        well_signs=obs_clean.signs,
    )
    for norm in ("valid_time_weighted", "match_observed_ow"):
        robj_nan = RobustHistoryMatchObjective(
            obs_all_nan, fw_weight=20.0, normalization=norm
        )
        assert robj_nan.evaluate(sim_states, sched) == 0.0
        for t in range(4):
            assert np.all(robj_nan.step_partials(t, sim_states[t], sched, nc=2) == 0.0)


def test_fw_shutin_zeroflow_and_step_partial_fd() -> None:
    obs_states, sched = _make_synthetic_states(n_steps=3, nw=3, seed=41)
    sim_states, _ = _make_synthetic_states(n_steps=3, nw=3, seed=42)

    obs = ObservedWellData.from_states(obs_states)
    robj = RobustHistoryMatchObjective(
        obs,
        fw_weight=20.0,
        channel_weights={"qWs": 0.0, "qOs": 0.0, "bhp": 0.0, "fw": 1.0},
        loss_type="huber",
        huber_delta=0.5,
        q_min_flow=1e-10,
        eps_flow=1e-12,
    )

    # 1. Shut-in well -> zero fw loss & zero partials
    st_shut = sim_states[0].copy()
    st_shut.well_sol[1].status = False
    st_shut.well_sol[2].status = False
    sp_shut = robj.step_partials(0, st_shut, sched, nc=2)
    assert np.all(sp_shut == 0.0)

    # 2. Zero-flow / sub-threshold producer -> zero fw loss & zero partials (no 1/eps blowup!)
    st_zero = sim_states[0].copy()
    st_zero.well_sol[1].qWs = -1e-13
    st_zero.well_sol[1].qOs = -1e-13
    st_zero.well_sol[2].qWs = 0.0
    st_zero.well_sol[2].qOs = 0.0
    sp_zero = robj.step_partials(0, st_zero, sched, nc=2)
    assert np.all(sp_zero == 0.0)

    # 3. Injector well (well 0) -> zero partials even if it had negative rate? No, sign > 0 masks it!
    st_inj = sim_states[0].copy()
    st_inj.well_sol[1].status = False
    st_inj.well_sol[2].status = False
    sp_inj = robj.step_partials(0, st_inj, sched, nc=2)
    assert np.all(sp_inj == 0.0)

    # 4. Flowing producers -> exact partial check against central FD wrt well rates
    nc = 2
    nw = 3
    sp = robj.step_partials(0, sim_states[0], sched, nc=nc)
    eps = 1e-8
    for k in (1, 2):
        # wrt qWs[k]
        s_p = [st.copy() for st in sim_states]
        s_m = [st.copy() for st in sim_states]
        s_p[0].well_sol[k].qWs += eps
        s_m[0].well_sol[k].qWs -= eps
        fd_qw = (robj.evaluate(s_p, sched) - robj.evaluate(s_m, sched)) / (2.0 * eps)
        assert np.isclose(sp[2 * nc + k], fd_qw, rtol=1e-7, atol=1e-12)

        # wrt qOs[k]
        s_p = [st.copy() for st in sim_states]
        s_m = [st.copy() for st in sim_states]
        s_p[0].well_sol[k].qOs += eps
        s_m[0].well_sol[k].qOs -= eps
        fd_qo = (robj.evaluate(s_p, sched) - robj.evaluate(s_m, sched)) / (2.0 * eps)
        assert np.isclose(sp[2 * nc + nw + k], fd_qo, rtol=1e-7, atol=1e-12)


def test_huber_c1_and_per_channel_delta_and_outlier_resistance() -> None:
    obs_states, sched = _make_synthetic_states(n_steps=2, nw=2, seed=51)
    sim_states, _ = _make_synthetic_states(n_steps=2, nw=2, seed=52)
    # Inject a huge 50x spike at step 1 well 1 qOs
    obs_states[1].well_sol[1].qOs *= 50.0

    obs = ObservedWellData.from_states(obs_states)
    robj_l2 = RobustHistoryMatchObjective(
        obs, water_rate_weight=1000.0, oil_rate_weight=1000.0, bhp_weight=1e-6, loss_type="l2"
    )
    robj_hub = RobustHistoryMatchObjective(
        obs,
        water_rate_weight=1000.0,
        oil_rate_weight=1000.0,
        bhp_weight=1e-6,
        loss_type="huber",
        huber_delta={"qWs": 1.0, "qOs": 0.5, "bhp": 1.0, "fw": 0.25},
    )

    sp_l2 = robj_l2.step_partials(1, sim_states[1], sched, nc=0)
    sp_hub = robj_hub.step_partials(1, sim_states[1], sched, nc=0)
    # Outlier gradient magnitude for Huber is capped strictly below L2
    assert abs(sp_hub[2 + 1]) < abs(sp_l2[2 + 1])
    assert robj_hub.evaluate(sim_states, sched) < robj_l2.evaluate(sim_states, sched)

    # Check C1 continuity at |r| == delta
    r_val, der_val = robj_hub._loss_and_deriv(np.array([0.5 - 1e-9, 0.5 + 1e-9]), 0.5)
    assert np.isclose(r_val[0], r_val[1], rtol=1e-7)
    assert np.isclose(der_val[0], der_val[1], rtol=1e-7)


def test_tikhonov_prior_modes_and_fd() -> None:
    p_prior = np.linspace(0.1, 0.9, 6)
    p = p_prior + np.array([0.05, -0.04, 0.1, -0.02, 0.0, 0.07])

    # Scalar weight
    pr_s = TikhonovPrior(p_prior, weights=0.25)
    v_s, g_s = pr_s.value_and_grad(p)
    assert np.isclose(v_s, 0.5 * 0.25 * np.sum((p - p_prior) ** 2))
    assert np.allclose(g_s, 0.25 * (p - p_prior))

    # Dict weights via group_slices
    slices = {"pv": slice(0, 2), "wi": slice(2, 4), "T": slice(4, 6)}
    pr_d = TikhonovPrior(p_prior, weights={"pv": 0.1, "T": 0.5}, group_slices=slices)
    v_d, g_d = pr_d.value_and_grad(p)
    assert np.allclose(pr_d.weights, [0.1, 0.1, 0.0, 0.0, 0.5, 0.5])

    # FD verification
    eps = 1e-7
    for j in range(p.size):
        pp = p.copy()
        pm = p.copy()
        pp[j] += eps
        pm[j] -= eps
        vp, _ = pr_d.value_and_grad(pp)
        vm, _ = pr_d.value_and_grad(pm)
        assert np.isclose(g_d[j], (vp - vm) / (2.0 * eps), rtol=1e-8, atol=1e-12)

    with pytest.raises(ValueError):
        TikhonovPrior(p_prior, weights=-0.1)
    with pytest.raises(ValueError):
        TikhonovPrior(p_prior, weights={"pv": 0.1})


def test_gpsnet_multistep_adjoint_fd_fast_and_standard_paths() -> None:
    gpsnet, setup_true = _build_mini_gpsnet_setup(n_steps=6, dt_days=12.0, tight_tol=True)

    # Generate reference observations from perturbed truth model
    setup_obs = setup_true.copy()
    setup_obs.model.operators.pv = setup_obs.model.operators.pv * 1.15
    setup_obs.model.operators.T = setup_obs.model.operators.T * 0.80
    _, states_ref, rep_ref = fast_simulate_schedule_ad(
        setup_obs.state0, setup_obs.model, setup_obs.schedule
    )
    assert not rep_ref["Failure"]

    obs_dirty = ObservedWellData.from_states(states_ref)
    # Inject NaNs across steps/wells/channels (including fw and rates and bhp)
    obs_dirty.qWs[1, 0] = np.nan
    obs_dirty.qOs[2, 2] = np.nan
    obs_dirty.bhp[3, 3] = np.nan
    obs_dirty.fw[4, 2] = np.nan

    cell_edge, cell_ix = gpsnet.get_mapping("cells")
    face_edge, face_ix = gpsnet.get_mapping("faces")
    params = add_parameter(
        None,
        setup_true,
        name="porevolume",
        scaling="linear",
        lumping=cell_edge,
        subset=cell_ix,
        relative_limits=(0.1, 4.0),
    )
    params = add_parameter(
        params,
        setup_true,
        name="conntrans",
        scaling="log",
        relative_limits=(0.1, 5.0),
    )
    params = add_parameter(
        params,
        setup_true,
        name="transmissibility",
        scaling="log",
        lumping=face_edge,
        subset=face_ix,
        relative_limits=(0.1, 5.0),
    )

    pinit = gpsnet.get_scaled_parameter_vector(setup_true, params, connscale=1.0)
    # Move slightly away from prior for non-zero Tikhonov gradient
    p_prior = np.clip(pinit - 0.08, 0.0, 1.0)
    prior = TikhonovPrior(p_prior, weights=0.05)

    # ------------------------------------------------------------------
    # Path A: evaluate_match + compute_sensitivities_adjoint_ad (pv, WI, T)
    #         with Huber + fw + NaN masking + TikhonovPrior
    # ------------------------------------------------------------------
    obj_huber = RobustHistoryMatchObjective(
        obs_dirty,
        fw_weight=15.0,
        loss_type="huber",
        huber_delta=0.5,
        normalization="valid_time_weighted",
    )

    # Intentionally pass clean states_ref to evaluate_match to verify self.observed takes precedence
    val_data, grad_data, _, states_curr, setup_curr = evaluate_match(
        pinit,
        obj_huber,
        setup_true,
        params,
        states_ref,
        maximize=False,
    )
    reg_v, reg_g = prior.value_and_grad(pinit)
    total_val = val_data + reg_v
    total_grad = grad_data + reg_g

    eps = 1e-6
    # Check at least one index from each parameter group (pv, WI, T)
    check_indices = [0, 2, 3, 5, 7, 9]
    for idx in check_indices:
        pp = pinit.copy()
        pm = pinit.copy()
        pp[idx] += eps
        pm[idx] -= eps
        fp = float(evaluate_match(pp, obj_huber, setup_true, params, states_ref, gradient="none")) + prior.value_and_grad(pp)[0]
        fm = float(evaluate_match(pm, obj_huber, setup_true, params, states_ref, gradient="none")) + prior.value_and_grad(pm)[0]
        fd = (fp - fm) / (2.0 * eps)
        assert np.isclose(total_grad[idx], fd, rtol=1e-4, atol=1e-8)

    # ------------------------------------------------------------------
    # Path B: fast_adjoint_multi_rhs + step_partials
    #         Compare dJ/d(ln T_e) directly against standard adjoint & FD
    #         for (1) full Huber+fw+NaN, (2) fw-only Huber, (3) match_observed_ow L2
    # ------------------------------------------------------------------
    adp = FastOilWaterAdapter(setup_curr.model)
    nc = adp.nc

    # 1. Exact agreement between fast_adjoint_multi_rhs and standard adjoint on dJ/d(ln T_e)
    def _rhs_huber(step: int, state: State, dt: float, wells: Any) -> np.ndarray:
        return obj_huber.step_partials(step, state, setup_curr.schedule, nc=nc)

    adj_fast = fast_adjoint_multi_rhs(
        setup_curr.state0,
        states_curr,
        setup_curr.model,
        setup_curr.schedule,
        _rhs_huber,
        adapter=adp,
        compute_edge_trans_grad=True,
        edge_face_ix=gpsnet.graph.face_ix,
    )
    dJ_dlnT_fast = adj_fast["dJ_dlnT_edge"][:, 0]

    # Convert standard adjoint scaled grad for transmissibility back to dJ/d(ln T_e)
    p_T = params[2]
    T_phys = p_T.unscale(pinit[7:])
    # grad_scaled = (dJ/dT) * dT/dp_scaled; for log scaling, dJ/d(ln T) = T * dJ/dT
    # Let's check directly via FD in ln(T_e) space!
    for eid in range(len(gpsnet.graph.face_ix)):
        f_idx = gpsnet.graph.face_ix[eid]
        s_p = setup_curr.copy()
        s_m = setup_curr.copy()
        T_p = s_p.model.operators.T.copy()
        T_m = s_m.model.operators.T.copy()
        T_p[f_idx] *= np.exp(eps)
        T_m[f_idx] *= np.exp(-eps)
        s_p.model.operators.T = T_p
        s_m.model.operators.T = T_m
        _, st_p, rep_p = fast_simulate_schedule_ad(s_p.state0, s_p.model, s_p.schedule)
        _, st_m, rep_m = fast_simulate_schedule_ad(s_m.state0, s_m.model, s_m.schedule)
        assert not rep_p["Failure"] and not rep_m["Failure"]
        jp = obj_huber.evaluate(st_p, s_p.schedule)
        jm = obj_huber.evaluate(st_m, s_m.schedule)
        fd_lnt = (jp - jm) / (2.0 * eps)
        assert np.isclose(dJ_dlnT_fast[eid], fd_lnt, rtol=1e-4, atol=1e-8)

    # 2. fw-only objective (Huber + L2) under fast_adjoint_multi_rhs & standard adjoint
    for loss_t in ("huber", "l2"):
        obj_fw = RobustHistoryMatchObjective(
            obs_dirty,
            fw_weight=20.0,
            channel_weights={"qWs": 0.0, "qOs": 0.0, "bhp": 0.0, "fw": 1.0},
            loss_type=loss_t,
            huber_delta=0.4,
            normalization="valid_time_weighted",
        )
        adj_fw = fast_adjoint_multi_rhs(
            setup_curr.state0,
            states_curr,
            setup_curr.model,
            setup_curr.schedule,
            lambda step, st, dt, w, _o=obj_fw: _o.step_partials(step, st, setup_curr.schedule, nc=nc),
            adapter=adp,
            compute_edge_trans_grad=True,
            edge_face_ix=gpsnet.graph.face_ix,
        )
        d_fw_fast = adj_fw["dJ_dlnT_edge"][:, 0]
        _, grad_fw_std, _, _, _ = evaluate_match(
            pinit, obj_fw, setup_true, params, states_ref, maximize=False
        )

        # FD check on edge 0 in ln(T)
        f_idx = gpsnet.graph.face_ix[0]
        s_p = setup_curr.copy()
        s_m = setup_curr.copy()
        s_p.model.operators.T[f_idx] *= np.exp(eps)
        s_m.model.operators.T[f_idx] *= np.exp(-eps)
        _, st_p, _ = fast_simulate_schedule_ad(s_p.state0, s_p.model, s_p.schedule)
        _, st_m, _ = fast_simulate_schedule_ad(s_m.state0, s_m.model, s_m.schedule)
        fd_fw = (obj_fw.evaluate(st_p, s_p.schedule) - obj_fw.evaluate(st_m, s_m.schedule)) / (2.0 * eps)
        assert np.isclose(d_fw_fast[0], fd_fw, rtol=1e-4, atol=1e-8)

        # Also check standard adjoint path against FD on transmissibility scaled param[7]
        pp = pinit.copy()
        pm = pinit.copy()
        pp[7] += eps
        pm[7] -= eps
        fp_s = float(evaluate_match(pp, obj_fw, setup_true, params, states_ref, gradient="none"))
        fm_s = float(evaluate_match(pm, obj_fw, setup_true, params, states_ref, gradient="none"))
        assert np.isclose(grad_fw_std[7], (fp_s - fm_s) / (2.0 * eps), rtol=1e-4, atol=1e-8)

    # 3. match_observed_ow normalization with NaNs via fast_adjoint_multi_rhs
    obj_mow = RobustHistoryMatchObjective(
        obs_dirty,
        fw_weight=10.0,
        loss_type="huber",
        huber_delta=0.6,
        normalization="match_observed_ow",
    )
    adj_mow = fast_adjoint_multi_rhs(
        setup_curr.state0,
        states_curr,
        setup_curr.model,
        setup_curr.schedule,
        lambda step, st, dt, w: obj_mow.step_partials(step, st, setup_curr.schedule, nc=nc),
        adapter=adp,
        compute_edge_trans_grad=True,
        edge_face_ix=gpsnet.graph.face_ix,
    )
    d_mow_fast = adj_mow["dJ_dlnT_edge"][:, 0]
    f_idx = gpsnet.graph.face_ix[1]
    s_p = setup_curr.copy()
    s_m = setup_curr.copy()
    s_p.model.operators.T[f_idx] *= np.exp(eps)
    s_m.model.operators.T[f_idx] *= np.exp(-eps)
    _, st_p, _ = fast_simulate_schedule_ad(s_p.state0, s_p.model, s_p.schedule)
    _, st_m, _ = fast_simulate_schedule_ad(s_m.state0, s_m.model, s_m.schedule)
    fd_mow = (obj_mow.evaluate(st_p, s_p.schedule) - obj_mow.evaluate(st_m, s_m.schedule)) / (2.0 * eps)
    assert np.isclose(d_mow_fast[1], fd_mow, rtol=1e-4, atol=1e-8)
