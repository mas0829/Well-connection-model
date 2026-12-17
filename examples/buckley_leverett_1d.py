"""1D Buckley-Leverett two-phase waterflooding example using pymrst.incomp."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pymrst import (  # noqa: E402
    cart_grid,
    compute_geometry,
    compute_trans,
    explicit_transport,
    fluxside,
    implicit_transport,
    incomp_tpfa,
    init_res_sol,
    init_simple_fluid,
    make_rock,
    pore_volume,
    pside,
)
from pymrst.units import barsa, centi, darcy, day, meter, milli, poise  # noqa: E402


def main() -> None:
    G = compute_geometry(cart_grid([50, 1, 1], [100.0, 10.0, 10.0]))
    rock = make_rock(G, 100.0 * milli * darcy, 0.2)
    T = compute_trans(G, rock)
    fluid = init_simple_fluid(
        mu=[1.0 * centi * poise, 4.0 * centi * poise],
        rho=[1000.0, 800.0],
        n=[2.0, 2.0],
    )

    q_inj = 2.0 * (meter ** 3) / day
    bc = fluxside(None, G, "West", q_inj, sat=[1.0, 0.0])
    bc = pside(bc, G, "East", 100.0 * barsa, sat=[0.0, 1.0])

    state = init_res_sol(G, 100.0 * barsa, [0.0, 1.0])
    state_p = incomp_tpfa(state, G, T, fluid, bc=bc)

    pv = pore_volume(G, rock)
    n_steps = 25
    t_end = 0.25 * float(np.sum(pv)) / q_inj
    dt = t_end / n_steps

    st_imp = state_p.copy()
    total_iters = 0
    for _ in range(n_steps):
        st_imp, report = implicit_transport(
            st_imp, G, dt, rock, fluid, bc=bc, return_report=True
        )
        total_iters += report.iterations
    st_exp = explicit_transport(state_p, G, t_end, rock, fluid, bc=bc)

    inj_vol = q_inj * t_end
    w_imp = float(np.sum(pv * st_imp.s[:, 0]))
    w_exp = float(np.sum(pv * st_exp.s[:, 0]))
    print(f"1D Buckley-Leverett (0.25 PVI, t = {t_end / day:.2f} days, {n_steps} steps)")
    print(f"  Newton report : success={report.success}, total_iters={total_iters}")
    print(f"  Injected water: {inj_vol:.4f} m^3")
    print(f"  Domain water  : implicit={w_imp:.4f} m^3, explicit={w_exp:.4f} m^3")
    print(f"  Sw range      : [{st_imp.s[:, 0].min():.4f}, {st_imp.s[:, 0].max():.4f}]")


if __name__ == "__main__":
    main()
