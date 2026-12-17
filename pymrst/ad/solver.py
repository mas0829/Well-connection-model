"""Nonlinear Newton solver and schedule time-stepping for AD models.

Ports ``autodiff/ad-core/solvers/NonLinearSolver.m``,
``autodiff/ad-core/simulators/simulateScheduleAD.m``, and
``autodiff/ad-core/utils/simpleSchedule.m`` from MRST-2026a.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import spsolve

from pymrst.core.bc import BC, Source
from pymrst.core.state import State, WellSol
from pymrst.core.well import Well

ArrayLike = Any


@dataclass
class Control:
    """Driving forces for one schedule control period."""

    W: Optional[List[Well]] = None
    bc: Optional[BC] = None
    src: Optional[Source] = None

    def to_forces(self) -> Dict[str, Any]:
        return {"W": self.W, "bc": self.bc, "src": self.src}


@dataclass
class StepSpec:
    """Time step durations and control indices."""

    val: np.ndarray
    control: np.ndarray


@dataclass
class Schedule:
    """Simulation schedule containing controls and step specifications."""

    control: List[Control]
    step: StepSpec


def simple_schedule(
    timesteps: ArrayLike,
    *,
    W: Optional[Sequence[Well]] = None,
    bc: Optional[BC] = None,
    src: Optional[Source] = None,
) -> Schedule:
    """Create a schedule with a single constant control across all timesteps."""
    dt_arr = np.asarray(timesteps, dtype=np.float64).ravel()
    if dt_arr.size == 0 or np.any(dt_arr <= 0.0):
        raise ValueError("timesteps must be a non-empty array of positive durations.")
    ctrl = Control(W=None if W is None else list(W), bc=bc, src=src)
    return Schedule(
        control=[ctrl],
        step=StepSpec(val=dt_arr, control=np.zeros(dt_arr.size, dtype=np.intp)),
    )


class NonLinearSolver:
    """Damped Newton-Raphson solver with automatic timestep cutting."""

    def __init__(
        self,
        *,
        max_iterations: int = 25,
        min_iterations: int = 0,
        max_timestep_cuts: int = 6,
        lin_solve: Optional[Callable[[csc_matrix, np.ndarray], np.ndarray]] = None,
    ) -> None:
        self.max_iterations = int(max_iterations)
        self.min_iterations = int(min_iterations)
        self.max_timestep_cuts = int(max_timestep_cuts)
        self.lin_solve = spsolve if lin_solve is None else lin_solve

    def _solve_ministep(
        self,
        model: Any,
        init_guess: State,
        state0: State,
        dt: float,
        forces: Dict[str, Any],
    ) -> Tuple[State, bool, Dict[str, Any]]:
        state = init_guess.copy()
        it = 0
        converged = False
        failure = False
        res_history = []

        while it <= self.max_iterations:
            problem, state = model.get_equations(
                state0, state, dt, forces, iteration=it
            )
            conv, vals, labels = model.check_convergence(problem)
            res_history.append(vals)

            if conv and it >= self.min_iterations:
                converged = True
                break
            if it == self.max_iterations:
                break

            r, J = problem.assemble()
            try:
                dx = -np.asarray(self.lin_solve(J, r), dtype=np.float64).ravel()
            except Exception:
                failure = True
                break

            if not np.all(np.isfinite(dx)):
                failure = True
                break

            state = model.update_state(state, problem, dx, forces)
            it += 1

        report = {
            "Converged": converged,
            "Iterations": it,
            "Residuals": res_history,
            "Labels": labels if "labels" in locals() else [],
        }
        return state, failure, report

    def solve_timestep(
        self,
        state0: State,
        dt_total: float,
        model: Any,
        driving_forces: Optional[Dict[str, Any]] = None,
        *,
        initial_guess: Optional[State] = None,
    ) -> Tuple[State, Dict[str, Any]]:
        """Advance ``state0`` by ``dt_total`` [s] with adaptive timestep halving."""
        forces = {} if driving_forces is None else driving_forces
        if dt_total < 0.0:
            raise ValueError("Negative timestep detected.")

        t_local = 0.0
        dt = float(dt_total)
        dt_min = float(dt_total) * (2.0 ** (-self.max_timestep_cuts))
        cur_state0 = state0.copy()
        guess = cur_state0.copy() if initial_guess is None else initial_guess.copy()

        total_its = 0
        cuts = 0
        ministeps = 0
        ministep_reports = []

        while t_local < dt_total - 1e-12 * max(1.0, dt_total):
            dt_step = min(dt, dt_total - t_local)
            next_state, failure, rep = self._solve_ministep(
                model, guess, cur_state0, dt_step, forces
            )
            total_its += rep["Iterations"]
            ministep_reports.append(rep)

            if rep["Converged"]:
                t_local += dt_step
                cur_state0 = next_state
                guess = next_state.copy()
                ministeps += 1
                if t_local < dt_total and rep["Iterations"] <= 5 and dt < dt_total:
                    dt = min(1.5 * dt, dt_total - t_local)
            else:
                cuts += 1
                dt = 0.5 * dt_step
                guess = cur_state0.copy()
                if dt < dt_min or (failure and cuts > self.max_timestep_cuts):
                    return cur_state0, {
                        "Converged": False,
                        "Iterations": total_its,
                        "TimestepCuts": cuts,
                        "Ministeps": ministeps,
                        "StepReports": ministep_reports,
                    }

        return cur_state0, {
            "Converged": True,
            "Iterations": total_its,
            "TimestepCuts": cuts,
            "Ministeps": ministeps,
            "StepReports": ministep_reports,
        }


def simulate_schedule_ad(
    init_state: State,
    model: Any,
    schedule: Schedule,
    *,
    non_linear_solver: Optional[NonLinearSolver] = None,
) -> Tuple[List[List[WellSol]], List[State], Dict[str, Any]]:
    """Run an AD schedule simulation returning ``(well_sols, states, report)``."""
    solver = NonLinearSolver() if non_linear_solver is None else non_linear_solver
    n_steps = int(schedule.step.val.size)
    well_sols: List[List[WellSol]] = []
    states: List[State] = []
    step_reports: List[Dict[str, Any]] = []

    state = init_state.copy()
    failure = False

    for i in range(n_steps):
        ctrl_id = int(schedule.step.control[i])
        forces = schedule.control[ctrl_id].to_forces()
        dt = float(schedule.step.val[i])

        state, rep = solver.solve_timestep(state, dt, model, forces)
        step_reports.append(rep)
        if not rep["Converged"]:
            warnings.warn(
                f"Nonlinear solver aborted at step {i}; returning incomplete results.",
                UserWarning,
            )
            failure = True
            break

        states.append(state)
        well_sols.append([ws.copy() for ws in state.well_sol])

    return well_sols, states, {"Failure": failure, "ControlstepReports": step_reports}


__all__ = [
    "Control",
    "StepSpec",
    "Schedule",
    "simple_schedule",
    "NonLinearSolver",
    "simulate_schedule_ad",
]
