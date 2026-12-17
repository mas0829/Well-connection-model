"""Adversarial Gate 2 challenger regression probes for Phase 1 modules."""

from __future__ import annotations

import numpy as np
import pytest

from pymrst.ad import (
    ADIFluid,
    Control,
    Schedule,
    SimulationSetup,
    StepSpec,
    TwoPhaseOilWaterModel,
    init_simple_adi_fluid,
)
from pymrst.ad.adjoint import _copy_well
from pymrst.core import (
    State,
    WellSol,
    cart_grid,
    compute_geometry,
    init_res_sol,
    make_rock,
    pside,
    vertical_well,
)
from pymrst.network import GPSNet, Network, gpsnet_simulation_setup
from pymrst.opt import (
    FastOilWaterAdapter,
    GPSNetCalibrator,
    ObservedWellData,
    RelPermSpec,
    RobustHistoryMatchObjective,
    SWOFEndpointScaler,
    fast_simulate_schedule_ad,
)
from pymrst.units import barsa, centi, darcy, day, gravity_context, kilogram, meter, milli, poise


def _make_mini_gpsnet_setup(*, n_steps: int = 6) -> tuple:
    with gravity_context("reset", "off"):
        G3 = compute_geometry(cart_grid([4, 2, 1], [40.0, 20.0, 10.0]))
        kx = np.full(G3.cells.num, 150.0 * milli * darcy, dtype=np.float64)
        rock3 = make_rock(G3, np.column_stack([kx, kx, 0.2 * kx]), 0.25)

        swof_raw = np.array(
            [
                [0.10, 0.0000, 0.8000, 0.0],
                [0.20, 0.0000, 0.8000, 0.0],
                [0.35, 0.0074, 0.2801, 0.0],
                [0.55, 0.0937, 0.0363, 0.0],
                [0.75, 0.3635, 0.0005, 0.0],
                [0.90, 0.7494, 0.0000, 0.0],
            ],
            dtype=np.float64,
        )
        from pymrst.io import init_deck_adi_fluid

        fluid = init_deck_adi_fluid(
            {
                "RUNSPEC": {"WATER": True, "OIL": True},
                "PROPS": {
                    "DENSITY": np.array([[900.0, 1000.0, 1.0]], dtype=np.float64),
                    "PVCDO": np.array(
                        [[400.0 * barsa, 1.0, 1.0e-5 / barsa, 5.0e-3, 0.0]], dtype=np.float64
                    ),
                    "PVTW": np.array(
                        [[400.0 * barsa, 1.0, 1.0e-5 / barsa, 1.0e-3, 0.0]], dtype=np.float64
                    ),
                    "ROCK": np.array([[400.0 * barsa, 5.0e-9]], dtype=np.float64),
                    "SWOF": [swof_raw],
                },
            }
        )

        W = vertical_well(
            None,
            G3,
            rock3,
            0,
            0,
            well_type="rate",
            val=15.0 / day,
            comp_i=[1.0, 0.0],
            name="INJ1",
            sign=1,
            lims={"rate": 15.0 / day, "bhp": 450.0 * barsa},
        )
        W = vertical_well(
            W,
            G3,
            rock3,
            0,
            1,
            well_type="rate",
            val=12.0 / day,
            comp_i=[1.0, 0.0],
            name="INJ2",
            sign=1,
            lims={"rate": 12.0 / day, "bhp": 450.0 * barsa},
        )
        W = vertical_well(
            W,
            G3,
            rock3,
            3,
            0,
            well_type="bhp",
            val=380.0 * barsa,
            comp_i=[0.0, 1.0],
            name="PROD1",
            sign=-1,
        )

        model3 = TwoPhaseOilWaterModel(G3, rock3, fluid, grav_vec=np.zeros(3, dtype=np.float64))
        Wnw = []
        for w in W:
            wc = _copy_well(w)
            wc.cells = w.cells[-1:].copy()
            Wnw.append(wc)
        nt = Network(Wnw, G3, edges=np.array([[0, 2], [1, 2]], dtype=np.intp))
        gpsnet = GPSNet(
            model3,
            nt,
            W,
            4,
            p0=400.0 * barsa,
            s0=[0.1, 0.9],
            grav_vec=np.zeros(3, dtype=np.float64),
        )

        W_c0 = [_copy_well(w) for w in W]
        W_c1 = [_copy_well(w) for w in W]
        W_c1[1].status = False
        W_c2 = [_copy_well(w) for w in W]
        W_c2[0].lims = {"bhp": 398.0 * barsa}
        ctrl_ids = np.array(([0, 0, 1, 1, 2, 2] * ((n_steps + 5) // 6))[:n_steps], dtype=np.intp)
        sched = Schedule(
            control=[Control(W=W_c0), Control(W=W_c1), Control(W=W_c2)],
            step=StepSpec(val=np.full(n_steps, 10.0 * day, dtype=np.float64), control=ctrl_ids),
        )
        setup = gpsnet_simulation_setup(gpsnet, sched)
        setup.model.tol_cnv = 1e-10
        setup.model.tol_mb = 1e-12
        setup.model.tol_well = 1e-12
        return gpsnet, setup


def test_fast_simulate_schedule_ad_with_bc_does_not_raise_keyerror() -> None:
    """Reproduces KeyError: 'nw' in FastOilWaterAdapter.check_convergence when bc is active."""
    with gravity_context("reset", "off"):
        G = compute_geometry(cart_grid([3, 1, 1], [30.0, 10.0, 10.0]))
        rock = make_rock(G, 100.0 * milli * darcy, 0.25)
        fluid = init_simple_adi_fluid(
            phases="WO",
            mu=[1.0 * centi * poise, 3.0 * centi * poise],
            rho=[1000.0 * kilogram / (meter ** 3), 850.0 * kilogram / (meter ** 3)],
            n=[2.0, 2.0],
        )
        model = TwoPhaseOilWaterModel(G, rock, fluid, grav_vec=np.zeros(3, dtype=np.float64))
        state0 = init_res_sol(G, 300.0 * barsa, [0.2, 0.8])
        bc = pside(None, G, "xmin", 320.0 * barsa, sat=[1.0, 0.0])
        bc = pside(bc, G, "xmax", 280.0 * barsa, sat=[0.0, 1.0])
        sched = Schedule(
            control=[Control(W=None, bc=bc)],
            step=StepSpec(val=np.array([1.0 * day], dtype=np.float64), control=np.array([0], dtype=np.intp)),
        )
        adp = FastOilWaterAdapter(model)
        _, states, rep = fast_simulate_schedule_ad(state0, model, sched, adapter=adp)
        assert not rep["Failure"]
        assert len(states) == 1


def test_gpsnet_calibrator_rejects_negative_and_nan_prior_weights() -> None:
    """GPSNetCalibrator must reject negative or NaN prior_weights just like TikhonovPrior."""
    gpsnet, setup = _make_mini_gpsnet_setup(n_steps=2)
    _, st_obs, _ = fast_simulate_schedule_ad(setup.state0, setup.model, setup.schedule)
    obs = ObservedWellData.from_states(st_obs)
    obj = RobustHistoryMatchObjective(obs)

    for bad_w in (-1.0, {"relperm": -0.1}, float("nan"), [0.0] * 14 + [-0.5]):
        with pytest.raises(ValueError):
            GPSNetCalibrator(
                gpsnet,
                setup,
                obj,
                relperm_spec=SWOFEndpointScaler(setup.model.fluid),
                prior_weights=bad_w,
            )


def test_robust_objective_qmin_flow_boundary_and_crossflow_producer() -> None:
    """Verify exact q_min_flow cutoff, cross-flow qWs>0 on producer, and fw_weight=0 parity."""
    signs = np.array([1, -1, -1], dtype=np.intp)
    sched = Schedule(
        control=[Control(W=[])],
        step=StepSpec(val=np.array([10.0 * day], dtype=np.float64), control=np.array([0], dtype=np.intp)),
    )
    obs = ObservedWellData.from_arrays(
        qWs=np.array([[1e-3, -4e-4, -1e-4]]),
        qOs=np.array([[0.0, -4e-4, -1e-4]]),
        bhp=np.array([[420.0 * barsa, 380.0 * barsa, 385.0 * barsa]]),
        fw=np.array([[np.nan, 0.4, 0.5]]),
        well_signs=signs,
    )
    obj_fw = RobustHistoryMatchObjective(
        obs,
        water_rate_weight=0.0,
        oil_rate_weight=0.0,
        bhp_weight=0.0,
        fw_weight=20.0,
        loss_type="l2",
        q_min_flow=1e-10,
        eps_flow=1e-12,
    )

    def _state(qws, qos):
        sols = [
            WellSol(
                flux=np.zeros(1),
                pressure=400.0 * barsa,
                qWs=float(qws[k]),
                qOs=float(qos[k]),
                status=True,
                name=f"W{k}",
                type="bhp",
                val=400.0 * barsa,
                sign=int(signs[k]),
                cstatus=np.array([True]),
            )
            for k in range(3)
        ]
        return State(
            pressure=np.full(2, 400.0 * barsa),
            s=np.column_stack([np.full(2, 0.3), np.full(2, 0.7)]),
            flux=np.zeros(1),
            well_sol=sols,
        )

    # Well 1 exactly at q_min_flow (0.5e-10 + 0.5e-10 == 1e-10) -> inactive (0.0 partials)
    # Well 2 slightly above q_min_flow -> active
    st_bnd = _state([1e-3, -0.5e-10, -0.50001e-10], [0.0, -0.5e-10, -0.50001e-10])
    sp_bnd = obj_fw.step_partials(0, st_bnd, sched, nc=2)
    assert sp_bnd[4 + 1] == 0.0 and sp_bnd[4 + 3 + 1] == 0.0
    assert sp_bnd[4 + 2] != 0.0 and sp_bnd[4 + 3 + 2] != 0.0

    # Producer well 1 with water cross-flow qWs > 0 and oil production qOs < 0
    st_cross = _state([1e-3, 2e-4, -1e-4], [0.0, -5e-4, -3e-4])
    sp_cr = obj_fw.step_partials(0, st_cross, sched, nc=2)
    assert sp_cr[4 + 1] == 0.0 and sp_cr[4 + 3 + 1] == 0.0

    # fw_weight=0 vs channel_weights['fw']=0 equivalence
    o1 = RobustHistoryMatchObjective(obs, fw_weight=0.0, channel_weights={"fw": 1.0})
    o2 = RobustHistoryMatchObjective(obs, fw_weight=20.0, channel_weights={"fw": 0.0})
    assert np.isclose(o1.evaluate([st_cross], sched), o2.evaluate([st_cross], sched), rtol=1e-14)
    assert np.allclose(
        o1.step_partials(0, st_cross, sched, nc=2),
        o2.step_partials(0, st_cross, sched, nc=2),
        rtol=1e-14,
        atol=1e-15,
    )


def test_relperm_only_calibrator_and_swof_tight_window_rejection() -> None:
    """Verify SWOF narrow window < 0.05 raises ValueError and relperm-only calibrator runs."""
    gpsnet, setup = _make_mini_gpsnet_setup(n_steps=4)
    base_fluid = setup.model.fluid
    tight_fluid = ADIFluid(
        phases="WO",
        rhoWS=1000.0,
        rhoOS=900.0,
        bW=base_fluid.bW,
        bO=base_fluid.bO,
        muW=base_fluid.muW,
        muO=base_fluid.muO,
        krW=base_fluid.krW,
        krO=base_fluid.krOW,
        krOW=base_fluid.krOW,
        spec={
            "kind": "deck",
            "krW_tab": (np.array([0.1, 0.2, 0.5, 0.9]), np.array([0.0, 0.0, 0.4, 0.8])),
            "krO_tab": (np.array([0.0, 0.15, 0.4, 0.7, 0.9]), np.array([0.0, 0.0, 0.3, 0.8, 0.8])),
        },
    )
    with pytest.raises(ValueError):
        RelPermSpec(
            mode="swof",
            base_fluid=tight_fluid,
            active_params=("swcr", "sowcr"),
            box_lims={"swcr": (0.02, 0.44), "sowcr": (0.02, 0.44)},
        )

    rp_spec = SWOFEndpointScaler(base_fluid, active_params=("swcr", "sowcr", "krw", "kro"))
    setup_true = setup.copy()
    setup_true.model.fluid = rp_spec.build_fluid(
        base_fluid, {"swcr": 0.15, "sowcr": 0.10, "krw": 0.9, "kro": 0.7}
    )
    _, st_true, _ = fast_simulate_schedule_ad(setup_true.state0, setup_true.model, setup_true.schedule)
    obs = ObservedWellData.from_states(st_true)
    obj = RobustHistoryMatchObjective(obs, fw_weight=8.0, loss_type="huber")

    cal = GPSNetCalibrator(
        gpsnet,
        setup,
        obj,
        relperm_spec=rp_spec,
        include_pv=False,
        include_wi=False,
        include_trans=False,
        prior_weights={"relperm": 1e-4},
    )
    res = cal.run(maxiter=4, maxfun=6)
    assert res.n_params == 4
    assert res.misfit_opt <= res.misfit_init


def test_gpsnet_calibrator_shutin_and_control_switch_joint_fd() -> None:
    """FD check with shut-in well step + rate->bhp control switch + SWOF + NaN + fw + Huber + Tikhonov."""
    gpsnet, setup = _make_mini_gpsnet_setup(n_steps=6)
    base_fluid = setup.model.fluid
    rp_spec = SWOFEndpointScaler(base_fluid, active_params=("swcr", "sowcr", "krw", "kro"))

    setup_true = setup.copy()
    setup_true.model.operators.pv *= 1.15
    setup_true.model.operators.T *= 1.25
    setup_true.model.fluid = rp_spec.build_fluid(
        base_fluid, {"swcr": 0.16, "sowcr": 0.12, "krw": 0.85, "kro": 0.72}
    )
    _, st_true, rep_t = fast_simulate_schedule_ad(setup_true.state0, setup_true.model, setup_true.schedule)
    assert not rep_t["Failure"]
    assert st_true[2].well_sol[1].status is False
    assert st_true[5].well_sol[0].type == "bhp"

    obs = ObservedWellData.from_states(st_true)
    obs.qWs[0, 0] = np.nan
    obs.bhp[4, 2] = np.nan
    obj = RobustHistoryMatchObjective(
        obs,
        water_rate_weight=day / 100.0,
        oil_rate_weight=day / 100.0,
        bhp_weight=1.0 / (25.0 * barsa),
        fw_weight=8.0,
        loss_type="huber",
        huber_delta=1.0,
    )
    cal = GPSNetCalibrator(
        gpsnet,
        setup,
        obj,
        relperm_spec=rp_spec,
        base_fluid=base_fluid,
        prior_weights=1e-3,
    )
    p_probe = np.clip(cal.get_initial_pvec() + 0.05, 0.1, 0.9)
    _, g0 = cal.evaluate_objective_and_grad(p_probe)

    eps = 1e-6
    for i in range(p_probe.size):
        pp = p_probe.copy()
        pm = p_probe.copy()
        pp[i] += eps
        pm[i] -= eps
        fp, _ = cal.evaluate_objective_and_grad(pp)
        fm, _ = cal.evaluate_objective_and_grad(pm)
        fd = (fp - fm) / (2.0 * eps)
        rel = abs(fd - g0[i]) / max(abs(fd), abs(g0[i]), 1e-10)
        assert rel <= 1e-4 or (abs(fd) < 1e-9 and abs(g0[i]) < 1e-9)
