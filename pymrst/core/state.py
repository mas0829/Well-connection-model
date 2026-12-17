"""Reservoir and well solution state containers with explicit value-semantics copy.

Ports ``core/solvers/{initResSol,initWellSol,initState}.m`` from MRST-2026a.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, List, Optional, Sequence

import numpy as np

from pymrst.core.grid import Grid
from pymrst.core.well import Well

ArrayLike = Any


@dataclass
class WellSol:
    """Solution state for a single well."""

    flux: np.ndarray
    pressure: float
    cdp: Optional[np.ndarray] = None
    qWs: float = 0.0
    qOs: float = 0.0
    qGs: float = 0.0
    status: bool = True
    name: str = ""
    type: str = ""
    val: float = 0.0
    sign: int = 0
    cstatus: Optional[np.ndarray] = None
    cqs: Optional[np.ndarray] = None

    def copy(self) -> "WellSol":
        """Return a deep copy of this well solution."""
        return WellSol(
            flux=self.flux.copy(),
            pressure=float(self.pressure),
            cdp=None if self.cdp is None else self.cdp.copy(),
            qWs=float(self.qWs),
            qOs=float(self.qOs),
            qGs=float(self.qGs),
            status=bool(self.status),
            name=str(self.name),
            type=str(self.type),
            val=float(self.val),
            sign=int(self.sign),
            cstatus=None if self.cstatus is None else self.cstatus.copy(),
            cqs=None if self.cqs is None else self.cqs.copy(),
        )


@dataclass
class State:
    """Reservoir pressure, flux, saturation, and coupled well solution state."""

    pressure: np.ndarray
    flux: np.ndarray
    s: np.ndarray
    face_pressure: Optional[np.ndarray] = None
    well_sol: List[WellSol] = field(default_factory=list)
    z: Optional[np.ndarray] = None
    A: Optional[Any] = None
    rhs: Optional[np.ndarray] = None

    def copy(self) -> "State":
        """Return a deep copy of all state arrays and well solutions."""
        return State(
            pressure=self.pressure.copy(),
            flux=self.flux.copy(),
            s=self.s.copy(),
            face_pressure=None if self.face_pressure is None else self.face_pressure.copy(),
            well_sol=[ws.copy() for ws in self.well_sol],
            z=None if self.z is None else self.z.copy(),
            A=self.A,
            rhs=None if self.rhs is None else self.rhs.copy(),
        )


def _expand_per_cell_array(vals: ArrayLike, nc: int, name: str) -> np.ndarray:
    """Expand scalar, 1D phase vector, or ``(nc, nph)`` array to shape ``(nc, nph)``."""
    arr = np.asarray(vals, dtype=np.float64)
    if arr.ndim == 0:
        return np.full((nc, 1), float(arr), dtype=np.float64)
    if arr.ndim == 1:
        # Treat 1D vector of length != nc (or length <= 3) carefully:
        # In MRST, s0 = [0.2, 0.8] is 1-by-np phase vector; only if user
        # supplies 2D (nc, nph) is it per-cell. Wait: if nc > 3 and arr.size == nc
        # vs 1-by-np? Use 1-by-np convention unless arr.ndim == 2.
        return np.tile(arr.reshape(1, -1), (nc, 1))
    if arr.ndim == 2:
        if arr.shape[0] == 1:
            return np.tile(arr, (nc, 1))
        if arr.shape[0] == nc:
            return arr.astype(np.float64, copy=True)
        raise ValueError(
            f"Initial {name} must have 1 or G.cells.num (={nc}) rows, got {arr.shape[0]}."
        )
    raise ValueError(f"Initial {name} must be at most 2D, got {arr.ndim}D.")


def init_res_sol(
    G: Grid,
    p0: ArrayLike,
    s0: ArrayLike = 1.0,
    z0: Optional[ArrayLike] = None,
) -> State:
    """Initialize reservoir solution state ``(pressure, flux, s)`` on grid ``G``."""
    nc = G.cells.num
    nf = G.faces.num

    p_arr = np.asarray(p0, dtype=np.float64).ravel()
    if p_arr.size == 1:
        pressure = np.full(nc, float(p_arr[0]), dtype=np.float64)
    elif p_arr.size == nc:
        pressure = p_arr.copy()
    else:
        raise ValueError(f"p0 must be scalar or length {nc}, got {p_arr.size}.")

    s_arr = _expand_per_cell_array(s0, nc, "saturation")
    flux = np.zeros(nf, dtype=np.float64)

    z_arr: Optional[np.ndarray] = None
    if z0 is not None:
        z_arr = _expand_per_cell_array(z0, nc, "surface volume")
        if z_arr.shape[1] != s_arr.shape[1]:
            raise ValueError(
                f"z0 columns ({z_arr.shape[1]}) must match s0 columns ({s_arr.shape[1]})."
            )

    return State(pressure=pressure, flux=flux, s=s_arr, z=z_arr)


def init_well_sol(W: Sequence[Well], p0: float) -> List[WellSol]:
    """Initialize well solution list with zero perforation fluxes and ``p0`` BHP."""
    p_val = float(np.asarray(p0, dtype=np.float64).ravel()[0])
    return [
        WellSol(
            flux=np.zeros(w.cells.size, dtype=np.float64),
            pressure=p_val,
        )
        for w in W
    ]


def init_state(
    G: Grid,
    W: Optional[Sequence[Well]],
    p0: ArrayLike,
    s0: Optional[ArrayLike] = None,
) -> State:
    """Initialize coupled reservoir and well state object."""
    state = init_res_sol(G, p0) if s0 is None else init_res_sol(G, p0, s0)

    if W:
        state.well_sol = init_well_sol(W, float(np.asarray(p0, dtype=np.float64).ravel()[0]))
        if s0 is not None:
            compi_lens = {w.compi.size for w in W}
            if len(compi_lens) != 1:
                raise ValueError("Well compositions are inconsistently specified.")
            n_compi = next(iter(compi_lens))
            if n_compi != state.s.shape[1]:
                raise ValueError(
                    f"Number of phases in well definition ({n_compi}) does not match "
                    f"number of phases in reservoir fluids ({state.s.shape[1]})."
                )
    return state


__all__ = [
    "WellSol",
    "State",
    "init_res_sol",
    "init_well_sol",
    "init_state",
]
