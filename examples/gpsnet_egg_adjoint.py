"""Egg GPSNet surrogate calibration using discrete adjoints and L-BFGS-B.

Mirrors ``modules/network-models/examples/eggGPSNetAdjoint.m`` using
``pymrst.network`` (``Network``, ``GPSNet``, ``gpsnet_simulation_setup``) and
``pymrst.ad.adjoint`` (``ModelParameter``, ``match_observed_ow``,
``evaluate_match``, ``make_scipy_objective``).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pymrst.ad import (
    ModelParameter,
    add_parameter,
    evaluate_match,
    make_scipy_objective,
    match_observed_ow,
    simulate_schedule_ad,
)
from pymrst.io import init_eclipse_problem_ad
from pymrst.network import GPSNet, Network, gpsnet_simulation_setup
from pymrst.units import barsa, day

DEFAULT_EGG_DECK = Path(
    r"D:\mrst\MRST-2026a\core\examples\data\Egg\MRST\Egg_Model_ECL.DATA"
)

EGG_15_EDGES = np.array(
    [
        [0, 8], [1, 8], [1, 9], [2, 8], [2, 10],
        [3, 8], [3, 9], [3, 10], [3, 11],
        [4, 9], [4, 11], [5, 10], [6, 10], [6, 11], [7, 11],
    ],
    dtype=np.intp,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate Egg GPSNet surrogate via adjoint AD + L-BFGS-B.")
    parser.add_argument("--deck", type=Path, default=DEFAULT_EGG_DECK, help="Path to Egg_Model_ECL.DATA")
    parser.add_argument("--steps", type=int, default=10, help="Number of schedule timesteps")
    parser.add_argument("--nc", type=int, default=10, help="Cells per network edge")
    parser.add_argument("--maxiter", type=int, default=8, help="L-BFGS-B iterations")
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Use a perturbed GPSNet reference instead of full 18,553-cell 3D Egg reference",
    )
    args = parser.parse_args()

    t0 = time.time()
    _, model_egg, sched_egg = init_eclipse_problem_ad(args.deck, step_limit=args.steps)
    W_egg = sched_egg.control[0].W or []

    # One node per well (bottom perforation, matching eggGPSNetAdjoint.m)
    Wnw = []
    from pymrst.ad.adjoint import _copy_well

    for w in W_egg:
        wc = _copy_well(w)
        wc.cells = w.cells[-1:].copy()
        Wnw.append(wc)

    ntwrk = Network(Wnw, model_egg.G, edges=EGG_15_EDGES)
    gpsnet = GPSNet(
        model_egg,
        ntwrk,
        W_egg,
        args.nc,
        p0=400.0 * barsa,
        s0=[0.1, 0.9],
        grav_vec=np.zeros(3, dtype=np.float64),
    )
    setup = gpsnet_simulation_setup(gpsnet, sched_egg)

    if args.fast:
        ref_setup = setup.copy()
        ref_setup.model.operators.pv = ref_setup.model.operators.pv * 1.25
        ref_setup.model.operators.T = ref_setup.model.operators.T * 1.40
        for w in ref_setup.schedule.control[0].W or []:
            w.WI = w.WI * 1.20
        _, states_ref, rep_ref = simulate_schedule_ad(
            ref_setup.state0, ref_setup.model, ref_setup.schedule
        )
    else:
        state0_fine, model_fine, sched_fine = init_eclipse_problem_ad(args.deck, step_limit=args.steps)
        _, states_ref, rep_ref = simulate_schedule_ad(state0_fine, model_fine, sched_fine)

    if rep_ref["Failure"]:
        raise RuntimeError("Reference simulation failed to converge.")

    cell_edge, cell_ix = gpsnet.get_mapping("cells")
    face_edge, face_ix = gpsnet.get_mapping("faces")

    params = add_parameter(
        None,
        setup,
        name="porevolume",
        scaling="linear",
        lumping=cell_edge,
        subset=cell_ix,
        relative_limits=(0.01, 5.0),
    )
    params = add_parameter(
        params,
        setup,
        name="conntrans",
        scaling="log",
        relative_limits=(0.001, 20.0),
    )
    params = add_parameter(
        params,
        setup,
        name="transmissibility",
        scaling="log",
        lumping=face_edge,
        subset=face_ix,
        relative_limits=(0.001, 100.0),
    )

    def mismatch_fn(
        model, states, schedule, observed, *, compute_partials=False, t_step=None, state=None, from_states=False
    ):
        return match_observed_ow(
            model,
            states,
            schedule,
            observed,
            water_rate_weight=day / 150.0,
            oil_rate_weight=day / 150.0,
            bhp_weight=1.0 / (40.0 * barsa),
            compute_partials=compute_partials,
            t_step=t_step,
            state=state,
            from_states=from_states,
        )

    pinit = gpsnet.get_scaled_parameter_vector(setup, params, connscale=1.0)
    misfit0 = float(evaluate_match(pinit, mismatch_fn, setup, params, states_ref, gradient="none"))
    print(f"Setup in {time.time() - t0:.2f} s | cells={gpsnet.model.G.cells.num}, edges={ntwrk.network.num_edges}, n_params={pinit.size}")
    print(f"Initial misfit = {misfit0:.6e}")

    obj_fn = make_scipy_objective(mismatch_fn, setup, params, states_ref)
    bounds = [(0.0, 1.0)] * pinit.size
    t_opt0 = time.time()
    res = minimize(
        obj_fn,
        pinit,
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
        options={"maxiter": args.maxiter, "ftol": 1e-12},
    )
    misfit_opt = float(res.fun)
    rel_drop = 100.0 * (misfit0 - misfit_opt) / max(misfit0, 1e-30)
    print(
        f"Calibrated misfit = {misfit_opt:.6e} (-{rel_drop:.2f}%) "
        f"in {res.nit} iters ({res.nfev} evals, {time.time() - t_opt0:.2f} s)"
    )


if __name__ == "__main__":
    main()
