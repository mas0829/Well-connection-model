"""AD-compatible fluid property constructors.

Ports ``autodiff/ad-props/initSimpleADIFluid.m`` from MRST-2026a.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional

import numpy as np

from pymrst.ad.adi import ad_clip, ad_exp

ArrayLike = Any


@dataclass
class ADIFluid:
    """Fluid container compatible with ``TwoPhaseOilWaterModel`` and ``incomp``."""

    phases: str
    rhoWS: Optional[float] = None
    rhoOS: Optional[float] = None
    rhoGS: Optional[float] = None
    bW: Optional[Callable[[Any], Any]] = None
    bO: Optional[Callable[[Any], Any]] = None
    bG: Optional[Callable[[Any], Any]] = None
    muW: Optional[Callable[[Any], Any]] = None
    muO: Optional[Callable[[Any], Any]] = None
    muG: Optional[Callable[[Any], Any]] = None
    krW: Optional[Callable[[Any], Any]] = None
    krO: Optional[Callable[[Any], Any]] = None
    krG: Optional[Callable[[Any], Any]] = None
    krOW: Optional[Callable[[Any], Any]] = None
    krOG: Optional[Callable[[Any], Any]] = None
    pcOW: Optional[Callable[[Any], Any]] = None
    krPts: Optional[Dict[str, np.ndarray]] = None
    cW: Optional[float] = None
    muWr: Optional[float] = None
    cR: Optional[float] = None
    pvMultR: Optional[Callable[[Any], Any]] = None
    pRef: float = 0.0
    spec: Optional[Dict[str, Any]] = None


def init_simple_adi_fluid(
    *,
    phases: str = "WOG",
    mu: Optional[ArrayLike] = None,
    rho: ArrayLike = (1.0, 1.0, 1.0),
    n: ArrayLike = (1.0, 1.0, 1.0),
    b: ArrayLike = (1.0, 1.0, 1.0),
    c: Optional[ArrayLike] = None,
    p_ref: float = 0.0,
    c_r: Optional[float] = None,
    s_min: Optional[ArrayLike] = None,
    blackoil: bool = True,
) -> ADIFluid:
    """Initialize compressible/incompressible fluid properties for AD models."""
    names = phases.upper()
    if any(ch not in "WOG" for ch in names) or len(set(names)) != len(names):
        raise ValueError("phases must be a unique combination of 'W', 'O', and 'G'.")
    n_ph = len(names)

    if mu is None and blackoil:
        mu_arr = np.ones(n_ph, dtype=np.float64)
        warnings.warn(
            "Defaulted viscosity to unit value (1 Pa*s = 1000 cP) for all phases.",
            UserWarning,
        )
    else:
        mu_arr = np.asarray(mu, dtype=np.float64).ravel() if mu is not None else np.ones(n_ph)

    rho_arr = np.asarray(rho, dtype=np.float64).ravel()
    n_arr = np.asarray(n, dtype=np.float64).ravel()
    b_arr = np.asarray(b, dtype=np.float64).ravel()
    c_arr = None if c is None else np.asarray(c, dtype=np.float64).ravel()
    smin_arr = (
        np.zeros(n_ph, dtype=np.float64)
        if s_min is None
        else np.asarray(s_min, dtype=np.float64).ravel()
    )

    if float(np.sum(smin_arr[:n_ph])) >= 0.99:
        raise ValueError("Sum of connate/critical saturations must be < 0.99.")

    fluid = ADIFluid(phases=names, pRef=float(p_ref))
    total_smin = float(np.sum(smin_arr[:n_ph]))
    p_ref_f = float(p_ref)

    for i, ph in enumerate(names):
        b_ref = float(b_arr[i])
        mu_val = float(mu_arr[i])
        n_exp = float(n_arr[i])
        rho_s = float(rho_arr[i])

        if c_arr is None or float(c_arr[i]) == 0.0:
            def _make_b_const(b_r: float) -> Callable[[Any], Any]:
                return lambda p: b_r * (p * 0.0 + 1.0)
            bf = _make_b_const(b_ref)
        else:
            comp = float(c_arr[i])
            if comp < 0.0:
                warnings.warn("Negative fluid compressibility detected.", UserWarning)
            def _make_b_exp(b_r: float, c_val: float, pr: float) -> Callable[[Any], Any]:
                return lambda p: b_r * ad_exp((p - pr) * c_val)
            bf = _make_b_exp(b_ref, comp, p_ref_f)

        if np.all(smin_arr[:n_ph] == 0.0):
            def _make_kr(exp_n: float) -> Callable[[Any], Any]:
                return lambda s: s ** exp_n
            kr_fn = _make_kr(n_exp)
        else:
            sl = float(smin_arr[i])
            su = 1.0 - total_smin + sl
            def _make_kr_scaled(exp_n: float, s_lo: float, s_hi: float) -> Callable[[Any], Any]:
                span = s_hi - s_lo
                return lambda s: ad_clip((s - s_lo) / span, 0.0, 1.0) ** exp_n
            kr_fn = _make_kr_scaled(n_exp, sl, su)

        def _make_mu(m_val: float) -> Callable[[Any], Any]:
            return lambda p: p * 0.0 + m_val

        setattr(fluid, f"rho{ph}S", rho_s)
        setattr(fluid, f"kr{ph}", kr_fn)
        if blackoil:
            setattr(fluid, f"b{ph}", bf)
            setattr(fluid, f"mu{ph}", _make_mu(mu_val))
        if ph == "O" and n_ph > 2:
            fluid.krOW = kr_fn
            fluid.krOG = kr_fn

    if c_r is not None:
        cr_val = float(c_r)
        if cr_val < 0.0:
            raise ValueError("Rock compressibility c_r must be non-negative.")
        fluid.cR = cr_val
        fluid.pvMultR = lambda p, cr=cr_val, pr=p_ref_f: 1.0 + cr * (p - pr)

    c_full = np.zeros(n_ph, dtype=np.float64) if c_arr is None else c_arr.copy()
    fluid.spec = {
        "kind": "simple",
        "phases": names,
        "rho": rho_arr.copy(),
        "mu": mu_arr.copy(),
        "n": n_arr.copy(),
        "b": b_arr.copy(),
        "c": c_full,
        "s_min": smin_arr[:n_ph].copy(),
        "pRef": p_ref_f,
        "cR": None if c_r is None else float(c_r),
        "blackoil": bool(blackoil),
    }

    return fluid


__all__ = [
    "ADIFluid",
    "init_simple_adi_fluid",
]
