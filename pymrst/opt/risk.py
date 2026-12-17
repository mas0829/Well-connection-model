"""Exact & smooth Conditional Value-at-Risk (CVaR), Mean-CVaR, and control feasibility projection."""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np
from scipy.optimize import minimize

from pymrst.opt.controls import InjectorRateControlSpec

ArrayLike = Any


def _validate_cvar_inputs(
    values: ArrayLike,
    alpha: float,
    weights: Optional[ArrayLike] = None,
) -> Tuple[np.ndarray, float, np.ndarray]:
    """Validate and normalize ``values``, ``alpha``, and probability ``weights``."""
    J = np.asarray(values, dtype=np.float64).ravel()
    if J.size < 1 or not np.all(np.isfinite(J)):
        raise ValueError("values must be a non-empty array of finite numbers.")

    a = float(alpha)
    if not np.isfinite(a) or a <= 0.0 or a > 1.0:
        raise ValueError(f"alpha must satisfy 0.0 < alpha <= 1.0, got {alpha!r}.")

    R = int(J.size)
    if weights is None:
        p = np.full(R, 1.0 / float(R), dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64).ravel()
        if w.shape != (R,):
            raise ValueError(f"weights shape {w.shape} does not match values length {R}.")
        if not np.all(np.isfinite(w)) or np.any(w < 0.0):
            raise ValueError("weights must be finite and non-negative.")
        w_sum = float(np.sum(w))
        if w_sum <= 0.0:
            raise ValueError("weights must have strictly positive sum.")
        p = w / w_sum

    return J, a, p


def _sigmoid(z: np.ndarray) -> np.ndarray:
    """Overflow-safe elementwise logistic sigmoid."""
    z_arr = np.asarray(z, dtype=np.float64)
    out = np.empty_like(z_arr, dtype=np.float64)
    pos = z_arr >= 0.0
    out[pos] = 1.0 / (1.0 + np.exp(-z_arr[pos]))
    ez = np.exp(z_arr[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def _softplus_tau(t: np.ndarray, tau: float) -> np.ndarray:
    """Overflow-safe smoothed hinge ``tau * log(1 + exp(t / tau))``."""
    t_arr = np.asarray(t, dtype=np.float64)
    return np.maximum(t_arr, 0.0) + tau * np.log1p(np.exp(-np.abs(t_arr) / tau))


def cvar_lower(
    values: ArrayLike,
    alpha: float = 0.15,
    *,
    weights: Optional[ArrayLike] = None,
) -> Tuple[float, np.ndarray, float]:
    """Exact lower-tail CVaR (expected value of worst ``alpha`` fraction) & subgradient weights.

    Returns ``(cvar_val, w_grad, var_nu)`` where ``w_grad >= 0``, ``sum(w_grad) == 1.0``,
    and ``cvar_val == sum(w_grad * values)``.
    """
    J, a, p = _validate_cvar_inputs(values, alpha, weights)
    R = int(J.size)
    if R == 1:
        return float(J[0]), np.array([1.0], dtype=np.float64), float(J[0])

    if a >= 1.0 - 1e-15:
        return float(np.sum(p * J)), p.copy(), float(np.max(J))

    order = np.argsort(J, kind="mergesort")
    cum_p = np.cumsum(p[order])
    k_var = int(np.searchsorted(cum_p, a - 1e-15, side="left"))
    k_var = min(max(k_var, 0), R - 1)
    nu = float(J[order[k_var]])

    below = J < nu
    ties = J == nu
    rem = max(0.0, a - float(np.sum(p[below])))
    p_ties = float(np.sum(p[ties]))

    w_grad = np.zeros(R, dtype=np.float64)
    w_grad[below] = p[below] / a
    if p_ties > 0.0:
        w_grad[ties] = (p[ties] / p_ties) * (rem / a)
    else:
        w_grad[ties] = 0.0
    w_grad[J > nu] = 0.0

    w_sum = float(np.sum(w_grad))
    if w_sum > 0.0 and abs(w_sum - 1.0) > 0.0:
        w_grad /= w_sum

    cvar_val = float(np.sum(w_grad * J))
    return cvar_val, w_grad, nu


def smooth_cvar_lower(
    values: ArrayLike,
    alpha: float = 0.15,
    *,
    tau: float = 1e-2,
    weights: Optional[ArrayLike] = None,
) -> Tuple[float, np.ndarray, float]:
    """C-infinity smooth lower-tail CVaR via softplus smoothing & safeguarded Newton-bisection.

    Returns ``(cvar_val, w_grad, var_nu)`` where ``w_grad`` are the exact
    Envelope Theorem derivatives ``d(smooth_cvar_lower)/d(values)``.
    """
    J, a, p = _validate_cvar_inputs(values, alpha, weights)
    tau_f = float(tau)
    if not np.isfinite(tau_f):
        raise ValueError(f"tau must be finite, got {tau!r}.")
    if tau_f <= 0.0:
        return cvar_lower(J, a, weights=p)

    R = int(J.size)
    if R == 1:
        return float(J[0]), np.array([1.0], dtype=np.float64), float(J[0])

    if a >= 1.0 - 1e-15:
        return float(np.sum(p * J)), p.copy(), float(np.max(J))

    shift = tau_f * float(np.log(a / (1.0 - a)))
    nu_lo = float(np.min(J)) + shift
    nu_hi = float(np.max(J)) + shift
    nu = 0.5 * (nu_lo + nu_hi)

    for _ in range(100):
        sig = _sigmoid((nu - J) / tau_f)
        h = float(np.sum(p * sig)) - a
        if abs(h) <= 1e-13 or (nu_hi - nu_lo) <= 1e-13 * max(1.0, abs(nu)):
            break
        if h < 0.0:
            nu_lo = nu
        else:
            nu_hi = nu

        dh = float(np.sum(p * sig * (1.0 - sig))) / tau_f
        if dh > 1e-30:
            nu_new = nu - h / dh
            if nu_lo < nu_new < nu_hi:
                nu = nu_new
            else:
                nu = 0.5 * (nu_lo + nu_hi)
        else:
            nu = 0.5 * (nu_lo + nu_hi)

    cvar_val = float(nu - (1.0 / a) * float(np.sum(p * _softplus_tau(nu - J, tau_f))))
    sig_final = _sigmoid((nu - J) / tau_f)
    w_grad = (p / a) * sig_final

    w_sum = float(np.sum(w_grad))
    if w_sum > 0.0:
        if abs(w_sum - 1.0) > 1e-12:
            w_grad /= w_sum
    else:
        _, w_grad, _ = cvar_lower(J, a, weights=p)

    return cvar_val, w_grad, float(nu)


def cvar_upper(
    values: ArrayLike,
    alpha: float = 0.15,
    *,
    weights: Optional[ArrayLike] = None,
) -> Tuple[float, np.ndarray, float]:
    """Exact upper-tail CVaR (expected value of largest/worst ``alpha`` losses)."""
    J, a, p = _validate_cvar_inputs(values, alpha, weights)
    c_low, w_grad, nu_low = cvar_lower(-J, a, weights=p)
    return float(-c_low), w_grad, float(-nu_low)


def smooth_cvar_upper(
    values: ArrayLike,
    alpha: float = 0.15,
    *,
    tau: float = 1e-2,
    weights: Optional[ArrayLike] = None,
) -> Tuple[float, np.ndarray, float]:
    """Smooth upper-tail CVaR via ``smooth_cvar_lower(-values, ...)``."""
    J, a, p = _validate_cvar_inputs(values, alpha, weights)
    c_low, w_grad, nu_low = smooth_cvar_lower(-J, a, tau=tau, weights=p)
    return float(-c_low), w_grad, float(-nu_low)


def mean_cvar_value_and_weights(
    values: ArrayLike,
    *,
    alpha: float = 0.15,
    risk_aversion: float = 0.5,
    tau: float = 0.0,
    weights: Optional[ArrayLike] = None,
    tail: str = "lower",
) -> Tuple[float, np.ndarray, Dict[str, float]]:
    """Evaluate convex Mean-CVaR composite ``(1 - lam) * Mean + lam * CVaR_alpha`` & weights."""
    J, a, p = _validate_cvar_inputs(values, alpha, weights)
    lam = float(risk_aversion)
    if not np.isfinite(lam) or lam < 0.0 or lam > 1.0:
        raise ValueError(f"risk_aversion must satisfy 0.0 <= risk_aversion <= 1.0, got {risk_aversion!r}.")

    t_low = str(tail).lower()
    if t_low not in ("lower", "upper"):
        raise ValueError(f"tail must be 'lower' or 'upper', got {tail!r}.")

    mean_val = float(np.sum(p * J))
    tau_f = float(tau)
    if tau_f > 0.0:
        if t_low == "lower":
            cvar_val, w_cvar, var_nu = smooth_cvar_lower(J, a, tau=tau_f, weights=p)
        else:
            cvar_val, w_cvar, var_nu = smooth_cvar_upper(J, a, tau=tau_f, weights=p)
    else:
        if t_low == "lower":
            cvar_val, w_cvar, var_nu = cvar_lower(J, a, weights=p)
        else:
            cvar_val, w_cvar, var_nu = cvar_upper(J, a, weights=p)

    comp_val = float((1.0 - lam) * mean_val + lam * cvar_val)
    comp_w = (1.0 - lam) * p + lam * w_cvar
    return comp_val, comp_w, {
        "mean": mean_val,
        "cvar": float(cvar_val),
        "var_nu": float(var_nu),
    }


def project_controls_feasible(
    u: ArrayLike,
    spec: InjectorRateControlSpec,
) -> np.ndarray:
    """Strictly project flat control vector ``u`` onto box and linear rate constraints."""
    u_c = np.clip(np.asarray(u, dtype=np.float64).ravel(), 0.0, 1.0)
    if u_c.size != spec.dim:
        raise ValueError(f"Expected control vector of size {spec.dim}, got {u_c.size}.")

    if spec.ramp_max is None and not spec.total_inj_eq:
        if spec.total_inj_max is None:
            return u_c
        q_cap = float(spec.total_inj_max)
        if float(np.sum(spec.q_lo)) > q_cap + 1e-15:
            raise ValueError("Infeasible control bounds: sum(q_lo) exceeds total_inj_max.")

        q_2d = spec.rates_from_u(u_c).copy()
        for k in range(spec.n_ctrl):
            row = q_2d[k]
            if float(np.sum(row)) <= q_cap:
                continue
            if float(np.sum(spec.q_lo)) >= q_cap:
                q_2d[k] = spec.q_lo.copy()
                continue
            lam_lo = 0.0
            lam_hi = float(np.max(row - spec.q_lo))
            if lam_hi <= 0.0:
                continue
            for _ in range(65):
                lam_mid = 0.5 * (lam_lo + lam_hi)
                s_mid = float(np.sum(np.clip(row - lam_mid, spec.q_lo, spec.q_hi)))
                if s_mid > q_cap:
                    lam_lo = lam_mid
                else:
                    lam_hi = lam_mid
            lam_star = 0.5 * (lam_lo + lam_hi)
            q_2d[k] = np.clip(row - lam_star, spec.q_lo, spec.q_hi)

        return spec.u_from_rates(q_2d)

    lin_eq, lin_ineq = spec.linear_constraints()
    constraints = []
    if lin_ineq is not None and len(lin_ineq.get("A", [])) > 0:
        Ai = np.asarray(lin_ineq["A"], dtype=np.float64)
        bi = np.asarray(lin_ineq["b"], dtype=np.float64).ravel()
        constraints.append(
            {
                "type": "ineq",
                "fun": lambda x, A=Ai, b=bi: b - A @ x,
                "jac": lambda x, A=Ai: -A,
            }
        )
    if lin_eq is not None and len(lin_eq.get("A", [])) > 0:
        Ae = np.asarray(lin_eq["A"], dtype=np.float64)
        be = np.asarray(lin_eq["b"], dtype=np.float64).ravel()
        constraints.append(
            {
                "type": "eq",
                "fun": lambda x, A=Ae, b=be: A @ x - b,
                "jac": lambda x, A=Ae: A,
            }
        )

    res = minimize(
        lambda x: 0.5 * float(np.sum((x - u_c) ** 2)),
        u_c.copy(),
        jac=lambda x: x - u_c,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * spec.dim,
        constraints=constraints,
        options={"ftol": 1e-12, "maxiter": 250, "disp": False},
    )
    x_proj = np.asarray(res.x, dtype=np.float64).ravel()
    if not np.all(np.isfinite(x_proj)):
        return u_c
    return np.clip(x_proj, 0.0, 1.0)


__all__ = [
    "cvar_lower",
    "smooth_cvar_lower",
    "cvar_upper",
    "smooth_cvar_upper",
    "mean_cvar_value_and_weights",
    "project_controls_feasible",
]
