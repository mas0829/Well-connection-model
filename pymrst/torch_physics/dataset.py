"""Neural operator surrogate training dataset generator and ``.npz`` I/O."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np

from pymrst.ad.adi import value
from pymrst.ad.oilwater import TwoPhaseOilWaterModel
from pymrst.ad.solver import NonLinearSolver, Schedule, simulate_schedule_ad
from pymrst.core.state import State
from pymrst.torch_physics.projection import active_mask_3d, active_to_grid


def generate_surrogate_sample(
    state0: State,
    model: TwoPhaseOilWaterModel,
    schedule: Schedule,
    *,
    non_linear_solver: Optional[NonLinearSolver] = None,
    include_grid_fields: bool = True,
) -> Dict[str, np.ndarray]:
    """Simulate ``(state0, model, schedule)`` and pack fields for neural operator training."""
    ws_list, states, rep = simulate_schedule_ad(
        state0, model, schedule, non_linear_solver=non_linear_solver
    )
    if rep["Failure"]:
        raise RuntimeError("Simulation failed during surrogate dataset generation.")

    p0 = state0.pressure.astype(np.float64, copy=True)
    sw0 = state0.s[:, 0].astype(np.float64, copy=True)
    p_seq = np.stack([s.pressure.astype(np.float64) for s in states], axis=0)
    sw_seq = np.stack([s.s[:, 0].astype(np.float64) for s in states], axis=0)
    dts = schedule.step.val.astype(np.float64, copy=True)

    qws_seq = np.array(
        [[ws.qWs for ws in step_ws] for step_ws in ws_list], dtype=np.float64
    )
    qos_seq = np.array(
        [[ws.qOs for ws in step_ws] for step_ws in ws_list], dtype=np.float64
    )
    bhp_seq = np.array(
        [[ws.pressure for ws in step_ws] for step_ws in ws_list], dtype=np.float64
    )

    n_steps = int(dts.size)
    nw = int(qws_seq.shape[1]) if qws_seq.ndim == 2 else 0
    well_controls = np.zeros((n_steps, nw), dtype=np.float64)
    cdp_rows: List[np.ndarray] = []
    for t in range(n_steps):
        ctrl_id = int(schedule.step.control[t])
        wells_t = schedule.control[ctrl_id].W or []
        for k, w in enumerate(wells_t):
            well_controls[t, k] = float(w.val)
        cdp_t = (
            np.concatenate(
                [
                    np.zeros(w.cells.size, dtype=np.float64)
                    if ws.cdp is None
                    else ws.cdp.astype(np.float64)
                    for w, ws in zip(wells_t, ws_list[t])
                ]
            )
            if nw > 0
            else np.empty(0, dtype=np.float64)
        )
        cdp_rows.append(cdp_t)
    well_cdp = np.stack(cdp_rows, axis=0) if cdp_rows else np.empty((n_steps, 0), dtype=np.float64)

    sample: Dict[str, np.ndarray] = {
        "p0": p0,
        "sw0": sw0,
        "p_seq": p_seq,
        "sw_seq": sw_seq,
        "dts": dts,
        "qws_seq": qws_seq,
        "qos_seq": qos_seq,
        "bhp_seq": bhp_seq,
        "well_controls": well_controls,
        "well_cdp": well_cdp,
        "perm": model.rock.perm.astype(np.float64, copy=True),
        "poro": model.rock.poro.astype(np.float64, copy=True),
        "pv": value(model.operators.pv).astype(np.float64, copy=True),
        "T": value(model.operators.T).astype(np.float64, copy=True),
        "N": model.operators.N.astype(np.intp, copy=True),
    }

    if include_grid_fields and model.G.cart_dims:
        mask = active_mask_3d(model.G)
        nk = int(model.rock.perm.shape[1])
        perm_grids = [active_to_grid(model.rock.perm[:, d], model.G) for d in range(nk)]
        sample["active_mask"] = mask
        sample["perm_grid"] = np.stack(perm_grids, axis=0)
        sample["poro_grid"] = active_to_grid(model.rock.poro, model.G)
        sample["p0_grid"] = active_to_grid(p0, model.G)
        sample["sw0_grid"] = active_to_grid(sw0, model.G)
        sample["p_grid"] = active_to_grid(p_seq, model.G)
        sample["sw_grid"] = active_to_grid(sw_seq, model.G)

    return sample


def save_surrogate_dataset(
    path: Union[str, Path],
    samples: Sequence[Dict[str, np.ndarray]],
) -> Path:
    """Save one or more surrogate samples into a compressed ``.npz`` archive."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if len(samples) == 0:
        raise ValueError("Cannot save empty sample list.")
    if len(samples) == 1:
        np.savez_compressed(str(out_path), **samples[0])
        return out_path

    packed: Dict[str, np.ndarray] = {}
    keys = list(samples[0].keys())
    for k in keys:
        packed[k] = np.stack([s[k] for s in samples], axis=0)
    np.savez_compressed(str(out_path), **packed)
    return out_path


def load_surrogate_dataset(path: Union[str, Path]) -> Dict[str, np.ndarray]:
    """Load a compressed ``.npz`` surrogate dataset into a plain dictionary."""
    with np.load(str(path)) as data:
        return {k: data[k] for k in data.files}


__all__ = [
    "generate_surrogate_sample",
    "save_surrogate_dataset",
    "load_surrogate_dataset",
]
