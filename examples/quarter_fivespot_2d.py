"""2D Quarter Five-Spot sequential incompressible waterflooding demo."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pymrst import (  # noqa: E402
    cart_grid,
    compute_geometry,
    compute_trans,
    implicit_transport,
    incomp_tpfa,
    init_simple_fluid,
    init_state,
    make_rock,
    pore_volume,
    vertical_well,
)
from pymrst.incomp import get_incomp_props  # noqa: E402
from pymrst.units import barsa, centi, darcy, day, meter, milli, poise  # noqa: E402


def main() -> None:
    nx, ny = 15, 15
    G = compute_geometry(cart_grid([nx, ny, 1], [150.0, 150.0, 10.0]))
    rock = make_rock(G, 100.0 * milli * darcy, 0.2)
    T = compute_trans(G, rock)
    fluid = init_simple_fluid(
        mu=[1.0 * centi * poise, 5.0 * centi * poise],
        rho=[1000.0, 800.0],
        n=[2.0, 2.0],
    )

    pv = pore_volume(G, rock)
    total_pv = float(np.sum(pv))
    inj_rate = 0.01 * total_pv / day

    W = vertical_well(
        None, G, rock, 0, 0, well_type="rate", val=inj_rate, comp_i=[1.0, 0.0], name="INJ"
    )
    W = vertical_well(
        W, G, rock, nx - 1, ny - 1, well_type="bhp", val=100.0 * barsa, comp_i=[0.0, 1.0], name="PROD"
    )

    state = init_state(G, W, 100.0 * barsa, [0.0, 1.0])
    dt = 10.0 * day
    n_steps = 15
    cum_inj = 0.0
    cum_prod_w = 0.0

    print("2D Quarter Five-Spot Waterflooding")
    for step in range(1, n_steps + 1):
        state = incomp_tpfa(state, G, T, fluid, wells=W)
        state = implicit_transport(state, G, dt, rock, fluid, wells=W)

        _, kr, mu = get_incomp_props(state, fluid)
        mob = kr / mu
        fw_prod = float(mob[W[1].cells[0], 0] / np.sum(mob[W[1].cells[0]]))
        q_inj_w = float(np.sum(state.well_sol[0].flux))
        q_prod_tot = -float(np.sum(state.well_sol[1].flux))

        cum_inj += q_inj_w * dt
        cum_prod_w += q_prod_tot * fw_prod * dt
        p_inj_bar = state.well_sol[0].pressure / barsa
        print(
            f"  Step {step:2d} (t={step * 10:3d} d): P_inj={p_inj_bar:6.2f} bar, "
            f"water_cut={fw_prod:.4f}"
        )

    water_res = float(np.sum(pv * state.s[:, 0]))
    rel_err = abs(water_res - (cum_inj - cum_prod_w)) / max(cum_inj, 1e-12)
    print(f"  Mass balance relative error: {rel_err:.3e}")


if __name__ == "__main__":
    main()
