"""2D compressible oil-water five-spot demo using pymrst.ad (fully implicit AD)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pymrst import (  # noqa: E402
    TwoPhaseOilWaterModel,
    cart_grid,
    compute_geometry,
    init_simple_adi_fluid,
    init_state,
    make_rock,
    simple_schedule,
    simulate_schedule_ad,
    vertical_well,
)
from pymrst.units import barsa, centi, darcy, day, kilogram, meter, milli, poise  # noqa: E402


def main() -> None:
    nx, ny = 10, 10
    G = compute_geometry(cart_grid([nx, ny, 1], [100.0, 100.0, 10.0]))
    rock = make_rock(G, 100.0 * milli * darcy, 0.2)

    fluid = init_simple_adi_fluid(
        phases="WO",
        mu=[1.0 * centi * poise, 5.0 * centi * poise],
        rho=[1000.0 * kilogram / (meter ** 3), 800.0 * kilogram / (meter ** 3)],
        n=[2.0, 2.0],
        c=[1e-5 / barsa, 2e-5 / barsa],
        c_r=1e-6 / barsa,
        p_ref=100.0 * barsa,
    )

    W = vertical_well(
        None,
        G,
        rock,
        0,
        0,
        [0],
        well_type="rate",
        val=20.0 * (meter ** 3) / day,
        radius=0.1,
        comp_i=[1.0, 0.0],
        name="INJ",
    )
    W = vertical_well(
        W,
        G,
        rock,
        nx - 1,
        ny - 1,
        [0],
        well_type="bhp",
        val=100.0 * barsa,
        radius=0.1,
        comp_i=[0.0, 1.0],
        name="PROD",
    )

    state0 = init_state(G, W, 150.0 * barsa, [0.2, 0.8])
    model = TwoPhaseOilWaterModel(G, rock, fluid)
    timesteps = [10.0 * day] * 10
    schedule = simple_schedule(timesteps, W=W)

    well_sols, states, report = simulate_schedule_ad(state0, model, schedule)

    pv0 = model._pore_volume(state0.pressure)
    w0 = float(np.sum(pv0 * fluid.bW(state0.pressure) * state0.s[:, 0]))
    o0 = float(np.sum(pv0 * fluid.bO(state0.pressure) * state0.s[:, 1]))

    print("2D Compressible Oil-Water Five-Spot (Fully Implicit AD)")
    net_w = 0.0
    net_o = 0.0
    for idx, (dt, ws, st, step_rep) in enumerate(
        zip(timesteps, well_sols, states, report["ControlstepReports"]), start=1
    ):
        net_w += dt * (ws[0].qWs + ws[1].qWs)
        net_o += dt * (ws[0].qOs + ws[1].qOs)
        p_inj_bar = ws[0].pressure / barsa
        q_oil_day = -ws[1].qOs * day
        q_wat_day = -ws[1].qWs * day
        print(
            f"  Step {idx:2d} (t={idx * 10:3d} d, iters={step_rep['Iterations']:2d}): "
            f"BHP_inj={p_inj_bar:6.2f} bar, qO_prod={q_oil_day:6.2f} m3/d, qW_prod={q_wat_day:6.2f} m3/d"
        )

    st_end = states[-1]
    pv_end = model._pore_volume(st_end.pressure)
    w_end = float(np.sum(pv_end * fluid.bW(st_end.pressure) * st_end.s[:, 0]))
    o_end = float(np.sum(pv_end * fluid.bO(st_end.pressure) * st_end.s[:, 1]))
    err_w = abs((w_end - w0) - net_w) / max(abs(net_w), 1e-12)
    err_o = abs((o_end - o0) - net_o) / max(abs(net_o), 1e-12)
    print(f"  Global surface-volume mass balance errors: water={err_w:.3e}, oil={err_o:.3e}")


if __name__ == "__main__":
    main()
