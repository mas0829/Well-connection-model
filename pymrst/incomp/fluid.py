"""Incompressible fluid models and property evaluation helpers.

Ports ``solvers/incomp/fluid/incompressible/{initSingleFluid,initSimpleFluid,initCoreyFluid}.m``
and ``solvers/incomp/fluid/utils/getIncompProps.m`` from MRST-2026a.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Optional, Tuple

import numpy as np

from pymrst.units import atm, centi, kilogram, meter, poise

ArrayLike = Any


@dataclass
class IncompFluid:
    """Incompressible 1-phase or 2-phase fluid model compatible with ``incomp`` and ``ad``."""

    mu: np.ndarray
    rho: np.ndarray
    n_phases: int
    relperm_fn: Callable[[np.ndarray, bool], Any]
    pc_fn: Optional[Callable[[Any], np.ndarray]] = None
    pc_deriv_fn: Optional[Callable[[Any], Tuple[np.ndarray, np.ndarray]]] = None
    phase_names: Tuple[str, ...] = ("W", "O")

    # AD-compatible attributes
    rhoWS: Optional[float] = None
    rhoOS: Optional[float] = None
    rhoGS: Optional[float] = None
    bW: Optional[Callable[[Any], Any]] = None
    bO: Optional[Callable[[Any], Any]] = None
    bG: Optional[Callable[[Any], Any]] = None
    krW: Optional[Callable[[Any], Any]] = None
    krO: Optional[Callable[[Any], Any]] = None
    krG: Optional[Callable[[Any], Any]] = None
    muW: Optional[Callable[[Any], Any]] = None
    muO: Optional[Callable[[Any], Any]] = None
    muG: Optional[Callable[[Any], Any]] = None

    def properties(self, state: Optional[Any] = None) -> Tuple[np.ndarray, np.ndarray]:
        """Return phase viscosities ``mu`` [Pa*s] and densities ``rho`` [kg/m^3]."""
        return self.mu.copy(), self.rho.copy()

    def saturation(self, state: Any) -> np.ndarray:
        """Extract saturation array from ``state``."""
        return np.asarray(state.s, dtype=np.float64)

    def relperm(
        self,
        s: ArrayLike,
        state: Optional[Any] = None,
        *,
        derivs: bool = False,
    ) -> Any:
        """Evaluate phase relative permeabilities (and optionally derivatives)."""
        s_arr = np.asarray(s, dtype=np.float64)
        if s_arr.ndim == 1:
            s_arr = s_arr.reshape(-1, 1)
        return self.relperm_fn(s_arr, derivs)


def init_single_fluid(
    *,
    mu: float = 1.0 * centi * poise,
    rho: float = 1000.0 * kilogram / (meter ** 3),
    phase: str = "W",
) -> IncompFluid:
    """Initialize an incompressible single-phase fluid model."""
    ph = phase.upper()[0]
    if ph not in ("W", "O", "G"):
        raise ValueError(f"Unsupported phase name {phase!r}; must be 'W', 'O', or 'G'.")

    mu_val = float(mu)
    rho_val = float(rho)

    def _relperm(s_arr: np.ndarray, derivs: bool) -> Any:
        kr = np.ones((s_arr.shape[0], 1), dtype=np.float64)
        if not derivs:
            return kr
        dkr = np.zeros((s_arr.shape[0], 1), dtype=np.float64)
        return kr, dkr

    fluid = IncompFluid(
        mu=np.array([mu_val], dtype=np.float64),
        rho=np.array([rho_val], dtype=np.float64),
        n_phases=1,
        relperm_fn=_relperm,
        phase_names=(ph,),
    )

    b_fn = lambda p: 1.0 + 0.0 * p
    kr_fn = lambda s: 1.0 + 0.0 * s
    mu_fn = lambda p: mu_val + 0.0 * p

    setattr(fluid, f"rho{ph}S", rho_val)
    setattr(fluid, f"b{ph}", b_fn)
    setattr(fluid, f"kr{ph}", kr_fn)
    setattr(fluid, f"mu{ph}", mu_fn)
    return fluid


def init_simple_fluid(
    *,
    mu: ArrayLike = (1.0 * centi * poise, 1.0 * centi * poise),
    rho: ArrayLike = (1.0 * kilogram / (meter ** 3), 1.0 * kilogram / (meter ** 3)),
    n: ArrayLike = (1.0, 1.0),
) -> IncompFluid:
    """Initialize an incompressible two-phase fluid with power-law ``kr = s^n``."""
    mu_arr = np.asarray(mu, dtype=np.float64).ravel()
    rho_arr = np.asarray(rho, dtype=np.float64).ravel()
    n_arr = np.asarray(n, dtype=np.float64).ravel()
    if mu_arr.size != 2 or rho_arr.size != 2 or n_arr.size != 2:
        raise ValueError("mu, rho, and n must each have exactly two entries.")

    n1, n2 = float(n_arr[0]), float(n_arr[1])

    def _relperm(s_arr: np.ndarray, derivs: bool) -> Any:
        s1 = s_arr[:, 0]
        s2 = 1.0 - s1
        kr = np.column_stack([np.power(s1, n1), np.power(s2, n2)])
        if not derivs:
            return kr
        zeros = np.zeros_like(s1)
        dkr = np.column_stack(
            [
                n1 * np.power(s1, n1 - 1.0) if n1 != 0.0 else zeros,
                zeros,
                zeros,
                n2 * np.power(s2, n2 - 1.0) if n2 != 0.0 else zeros,
            ]
        )
        return kr, dkr

    return IncompFluid(
        mu=mu_arr,
        rho=rho_arr,
        n_phases=2,
        relperm_fn=_relperm,
        phase_names=("W", "O"),
        rhoWS=float(rho_arr[0]),
        rhoOS=float(rho_arr[1]),
        bW=lambda p: 1.0 + 0.0 * p,
        bO=lambda p: 1.0 + 0.0 * p,
        krW=lambda s: np.power(s, n1),
        krO=lambda s: np.power(s, n2),
        muW=lambda p: float(mu_arr[0]) + 0.0 * p,
        muO=lambda p: float(mu_arr[1]) + 0.0 * p,
    )


def init_corey_fluid(
    *,
    mu: ArrayLike,
    rho: ArrayLike,
    n: ArrayLike,
    sr: ArrayLike,
    kwm: ArrayLike,
) -> IncompFluid:
    """Initialize an incompressible two-phase Corey relative-permeability fluid."""
    mu_arr = np.asarray(mu, dtype=np.float64).ravel()
    rho_arr = np.asarray(rho, dtype=np.float64).ravel()
    n_arr = np.asarray(n, dtype=np.float64).ravel()
    sr_arr = np.asarray(sr, dtype=np.float64).ravel()
    kwm_arr = np.asarray(kwm, dtype=np.float64).ravel()
    for name, arr in (
        ("mu", mu_arr),
        ("rho", rho_arr),
        ("n", n_arr),
        ("sr", sr_arr),
        ("kwm", kwm_arr),
    ):
        if arr.size != 2:
            raise ValueError(f"{name} must have exactly two entries.")

    den = 1.0 - float(sr_arr[0] + sr_arr[1])
    if den <= 0.0:
        raise ValueError("Sum of residual saturations must be < 1.")

    n1, n2 = float(n_arr[0]), float(n_arr[1])
    sr1, sr2 = float(sr_arr[0]), float(sr_arr[1])
    kw1, kw2 = float(kwm_arr[0]), float(kwm_arr[1])

    def _relperm(s_arr: np.ndarray, derivs: bool) -> Any:
        s1 = np.clip((s_arr[:, 0] - sr1) / den, 0.0, 1.0)
        s2 = np.clip((1.0 - s_arr[:, 0] - sr2) / den, 0.0, 1.0)
        kr = np.column_stack([kw1 * np.power(s1, n1), kw2 * np.power(s2, n2)])
        if not derivs:
            return kr
        zeros = np.zeros_like(s1)
        d1 = (kw1 * n1 * np.power(s1, n1 - 1.0) / den) if n1 != 0.0 else zeros
        d2 = (kw2 * n2 * np.power(s2, n2 - 1.0) / den) if n2 != 0.0 else zeros
        dkr = np.column_stack([d1, zeros, zeros, d2])
        return kr, dkr

    return IncompFluid(
        mu=mu_arr,
        rho=rho_arr,
        n_phases=2,
        relperm_fn=_relperm,
        phase_names=("W", "O"),
        rhoWS=float(rho_arr[0]),
        rhoOS=float(rho_arr[1]),
        bW=lambda p: 1.0 + 0.0 * p,
        bO=lambda p: 1.0 + 0.0 * p,
        krW=lambda sw: kw1 * np.power(np.clip((sw - sr1) / den, 0.0, 1.0), n1),
        krO=lambda so: kw2 * np.power(np.clip((so - sr2) / den, 0.0, 1.0), n2),
        muW=lambda p: float(mu_arr[0]) + 0.0 * p,
        muO=lambda p: float(mu_arr[1]) + 0.0 * p,
    )


def get_incomp_props(
    state: Any,
    fluid: Any,
    need_derivs: bool = False,
) -> Tuple[Any, ...]:
    """Evaluate ``(rho, kr, mu[, dkr])`` for ``IncompFluid`` or AD fluid objects."""
    if hasattr(fluid, "properties") and callable(fluid.properties):
        mu, rho = fluid.properties(state)
        s = fluid.saturation(state)
        if need_derivs:
            kr, dkr = fluid.relperm(s, state, derivs=True)
            return np.asarray(rho, dtype=np.float64), kr, np.asarray(mu, dtype=np.float64), dkr
        kr = fluid.relperm(s, state, derivs=False)
        return np.asarray(rho, dtype=np.float64), kr, np.asarray(mu, dtype=np.float64)

    # Fallback for AD-style fluids
    p_avg = float(np.mean(state.pressure)) if hasattr(state, "pressure") else atm
    rho = np.array([fluid.rhoWS * fluid.bW(p_avg), fluid.rhoOS * fluid.bO(p_avg)], dtype=np.float64)
    p = state.pressure if hasattr(state, "pressure") else np.full(state.s.shape[0], p_avg)
    mu = np.column_stack([fluid.muW(p), fluid.muO(p)])
    sw = state.s[:, 0]
    so = 1.0 - sw
    krw = fluid.krW(sw)
    kro = fluid.krO(so)
    kr = np.column_stack([krw, kro])
    if not need_derivs:
        return rho, kr, mu
    eps = 1e-8
    dkrw = (fluid.krW(np.minimum(1.0, sw + eps)) - fluid.krW(np.maximum(0.0, sw - eps))) / (
        np.minimum(1.0, sw + eps) - np.maximum(0.0, sw - eps)
    )
    dkro = (fluid.krO(np.minimum(1.0, so + eps)) - fluid.krO(np.maximum(0.0, so - eps))) / (
        np.minimum(1.0, so + eps) - np.maximum(0.0, so - eps)
    )
    dkr = np.column_stack([dkrw, np.zeros_like(sw), np.zeros_like(sw), dkro])
    return rho, kr, mu, dkr


__all__ = [
    "IncompFluid",
    "init_single_fluid",
    "init_simple_fluid",
    "init_corey_fluid",
    "get_incomp_props",
]
