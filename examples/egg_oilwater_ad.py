"""Industrial Egg oil-water benchmark run via ``init_eclipse_problem_ad``.

Mirrors ``autodiff/ad-blackoil/examples/egg/eggExample.m`` on the local
``Egg_Model_ECL.DATA`` dataset (18,553 active cells, 8 water injectors,
4 oil/water producers).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pymrst.ad import NonLinearSolver, simulate_schedule_ad
from pymrst.io import init_eclipse_problem_ad
from pymrst.units import barsa, day, gravity_context, meter

DEFAULT_EGG_DECK = Path(
    r"D:\mrst\MRST-2026a\core\examples\data\Egg\MRST\Egg_Model_ECL.DATA"
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Egg oil-water AD simulation in pymrst.")
    parser.add_argument("--deck", type=Path, default=DEFAULT_EGG_DECK, help="Path to Egg_Model_ECL.DATA")
    parser.add_argument("--perm-inc", type=Path, default=None, help="Optional PERM*_ECL.INC realization")
    parser.add_argument("--steps", type=int, default=10, help="Number of schedule steps to run")
    args = parser.parse_args()

    with gravity_context("reset", "on"):
        t0 = time.time()
        state0, model, schedule = init_eclipse_problem_ad(
            args.deck, perm_inc_path=args.perm_inc, step_limit=args.steps
        )
        t_init = time.time() - t0

        print(
            f"Loaded Egg model in {t_init:.2f} s: "
            f"nc={model.G.cells.num}, nf={model.G.faces.num}, wells={len(schedule.control[0].W or [])}"
        )
        print(
            f"Initial pressure range: [{state0.pressure.min()/barsa:.2f}, "
            f"{state0.pressure.max()/barsa:.2f}] bar, Sw={state0.s[0, 0]:.3f}"
        )

        solver = NonLinearSolver()
        t_sim0 = time.time()
        well_sols, states, report = simulate_schedule_ad(
            state0, model, schedule, non_linear_solver=solver
        )
        t_sim = time.time() - t_sim0

        if report["Failure"]:
            raise RuntimeError("Egg simulation failed to converge.")

        print(f"Solved {len(states)} steps ({schedule.step.val.sum()/day:.1f} days) in {t_sim:.2f} s")

        # Summary metrics on final step
        ws_end = well_sols[-1]
        inj_bhps = [ws.pressure / barsa for ws in ws_end if ws.sign > 0]
        prod_qo = [-ws.qOs * day / (meter ** 3) for ws in ws_end if ws.sign < 0]
        prod_qw = [-ws.qWs * day / (meter ** 3) for ws in ws_end if ws.sign < 0]
        print(
            f"Final step injector BHPs [bar]: min={min(inj_bhps):.2f}, max={max(inj_bhps):.2f}"
        )
        print(
            f"Final step total oil prod={sum(prod_qo):.2f} m3/day, "
            f"water prod={sum(prod_qw):.2f} m3/day"
        )

        # Global mass balance check
        pv0 = model._pore_volume(state0.pressure)
        w0 = float(np.sum(pv0 * model.fluid.bW(state0.pressure) * state0.s[:, 0]))
        o0 = float(np.sum(pv0 * model.fluid.bO(state0.pressure) * state0.s[:, 1]))

        st_end = states[-1]
        pv_end = model._pore_volume(st_end.pressure)
        w_end = float(np.sum(pv_end * model.fluid.bW(st_end.pressure) * st_end.s[:, 0]))
        o_end = float(np.sum(pv_end * model.fluid.bO(st_end.pressure) * st_end.s[:, 1]))

        dt_arr = schedule.step.val
        cum_qw = sum(dt_arr[i] * sum(ws.qWs for ws in well_sols[i]) for i in range(len(states)))
        cum_qo = sum(dt_arr[i] * sum(ws.qOs for ws in well_sols[i]) for i in range(len(states)))

        err_w = abs((w_end - w0) - cum_qw) / max(w0, abs(cum_qw), 1.0)
        err_o = abs((o_end - o0) - cum_qo) / max(o0, abs(cum_qo), 1.0)
        print(f"Mass balance relative errors: water={err_w:.3e}, oil={err_o:.3e}")


if __name__ == "__main__":
    main()
