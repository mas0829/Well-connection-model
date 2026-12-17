"""Gradient-free Ensemble Optimization (EnOpt) for risk-averse reservoir control.

Provides temporal-correlated Gaussian control covariance construction,
preconditioned and regularized EnOpt covariance gradient estimators, and a
monotonically backtracking, feasibility-projected penalized EnOpt solver
supporting both full-ensemble and 1-to-1 common-random-number (CRN) pairing.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from pymrst.opt.controls import InjectorRateControlSpec
from pymrst.opt.ensemble import GeologicalEnsemble, evaluate_ensemble
from pymrst.opt.objectives import ks_aggregate, ks_weights, temporal_smoothness_penalty
from pymrst.opt.risk import (
    cvar_upper,
    mean_cvar_value_and_weights,
    project_controls_feasible,
    smooth_cvar_upper,
)

ArrayLike = Any

_VALID_WCT_MODES = ("cvar", "mean", "ks_worst")
_VALID_PAIRINGS = ("full", "one_to_one")


def _softplus_tau(t: Any, tau: float) -> Any:
    """Overflow-safe smooth positive part ``softplus_tau(t)``."""
    t_arr = np.asarray(t, dtype=np.float64)
    tau_f = float(tau)
    if tau_f <= 0.0:
        return np.maximum(t_arr, 0.0)
    return np.maximum(t_arr, 0.0) + tau_f * np.log1p(
        np.exp(-np.abs(t_arr) / tau_f)
    )


def _cov_sqrt_factor(cov_u: np.ndarray) -> np.ndarray:
    """Compute factor ``L`` such that ``L @ L.T == cov_u`` (Cholesky with eigh fallback)."""
    cov_sym = 0.5 * (cov_u + cov_u.T)
    try:
        return np.linalg.cholesky(cov_sym)
    except np.linalg.LinAlgError:
        eigvals, eigvecs = np.linalg.eigh(cov_sym)
        eigvals_clipped = np.maximum(eigvals, 0.0)
        return eigvecs * np.sqrt(eigvals_clipped)[None, :]


def temporal_control_covariance(
    n_ctrl: int,
    n_inj: int,
    *,
    sigma: float = 0.15,
    corr_len_periods: float = 2.0,
    ridge: float = 1e-6,
) -> np.ndarray:
    """Build temporal-correlated control perturbation covariance ``C_u``.

    Constructs ``C_u = kron(C_time, eye(n_inj))`` of shape
    ``(n_ctrl * n_inj, n_ctrl * n_inj)`` where
    ``C_time[a, b] = sigma^2 * exp(-0.5 * ((a - b) / corr_len_periods)^2) + ridge * delta_{ab}``.
    """
    nc_int = int(n_ctrl)
    ni_int = int(n_inj)
    if nc_int < 1 or ni_int < 1:
        raise ValueError("n_ctrl and n_inj must both be >= 1.")
    sig = float(sigma)
    if not np.isfinite(sig) or sig < 0.0:
        raise ValueError("sigma must be finite and >= 0.")
    clen = float(corr_len_periods)
    if not np.isfinite(clen) or clen <= 0.0:
        raise ValueError("corr_len_periods must be finite and > 0.")
    rdg = float(ridge)
    if not np.isfinite(rdg) or rdg < 0.0:
        raise ValueError("ridge must be finite and >= 0.")

    idx = np.arange(nc_int, dtype=np.float64)
    diff = idx[:, None] - idx[None, :]
    c_time = (sig * sig) * np.exp(-0.5 * (diff / clen) ** 2)
    if rdg > 0.0:
        c_time = c_time + rdg * np.eye(nc_int, dtype=np.float64)
    c_u = np.kron(c_time, np.eye(ni_int, dtype=np.float64))
    return 0.5 * (c_u + c_u.T)


def enopt_covariance_gradient(
    u_curr: np.ndarray,
    u_perts: np.ndarray,
    f_perts: np.ndarray,
    f_curr: Optional[float] = None,
    *,
    cov_u: Optional[np.ndarray] = None,
    preconditioned: bool = True,
    ridge: float = 1e-2,
    valid_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Estimate EnOpt ascent/search gradient from control perturbations and objectives.

    Parameters
    ----------
    u_curr:
        Current control vector of shape ``(dim,)``.
    u_perts:
        Perturbed control matrix of shape ``(dim, M)``.
    f_perts:
        Perturbed objective values of shape ``(M,)``.
    f_curr:
        Optional baseline objective at ``u_curr``. If ``None``, sample mean of
        valid ``f_perts`` is used as reference.
    cov_u:
        Optional control covariance matrix of shape ``(dim, dim)``.
    preconditioned:
        If ``True``, returns sample cross-covariance ``(dU @ dF) / M_valid``
        estimating ``C_u @ grad F(u_curr)``. If ``False``, solves the
        ridge-regularized system ``(dU @ dU.T / M_valid + ridge * I) g = (dU @ dF) / M_valid``.
    ridge:
        Tikhonov diagonal regularization for ``preconditioned=False``.
    valid_mask:
        Optional boolean mask of length ``M``; ``False`` entries are excluded.
    """
    u_c = np.asarray(u_curr, dtype=np.float64).ravel()
    dim = int(u_c.size)
    if dim == 0:
        return np.empty(0, dtype=np.float64)

    u_p = np.asarray(u_perts, dtype=np.float64)
    if u_p.ndim != 2 or int(u_p.shape[0]) != dim:
        raise ValueError(
            f"u_perts must have shape ({dim}, M), got {u_p.shape}."
        )
    m_tot = int(u_p.shape[1])

    f_p = np.asarray(f_perts, dtype=np.float64).ravel()
    if int(f_p.size) != m_tot:
        raise ValueError(
            f"f_perts length ({f_p.size}) must match u_perts.shape[1] ({m_tot})."
        )

    mask = np.isfinite(f_p) & np.all(np.isfinite(u_p), axis=0)
    if valid_mask is not None:
        vm = np.asarray(valid_mask, dtype=bool).ravel()
        if int(vm.size) != m_tot:
            raise ValueError(
                f"valid_mask length ({vm.size}) must match M ({m_tot})."
            )
        mask = mask & vm

    m_valid = int(np.sum(mask))
    if m_valid < 1 or (f_curr is None and m_valid < 2):
        return np.zeros(dim, dtype=np.float64)

    if f_curr is not None and not np.isfinite(float(f_curr)):
        if m_valid < 2:
            return np.zeros(dim, dtype=np.float64)
        f_ref = float(np.mean(f_p[mask]))
    elif f_curr is not None:
        f_ref = float(f_curr)
    else:
        f_ref = float(np.mean(f_p[mask]))

    dU = u_p[:, mask] - u_c[:, None]
    dF = f_p[mask] - f_ref
    d_cov = (dU @ dF) / float(m_valid)

    if preconditioned:
        return d_cov

    rdg = float(ridge)
    if not np.isfinite(rdg) or rdg < 0.0:
        raise ValueError("ridge must be finite and >= 0.")

    c_uu = (dU @ dU.T) / float(m_valid)
    if cov_u is not None:
        cov_arr = np.asarray(cov_u, dtype=np.float64)
        if cov_arr.shape != (dim, dim):
            raise ValueError(
                f"cov_u must have shape ({dim}, {dim}), got {cov_arr.shape}."
            )
    mat = c_uu + rdg * np.eye(dim, dtype=np.float64)
    try:
        g = np.linalg.solve(mat, d_cov)
    except np.linalg.LinAlgError:
        g = np.linalg.lstsq(mat, d_cov, rcond=None)[0]
    if not np.all(np.isfinite(g)):
        return np.zeros(dim, dtype=np.float64)
    return g


def _normalize_weights(
    weights: Optional[np.ndarray], n_elem: int
) -> np.ndarray:
    if weights is None:
        return np.full(n_elem, 1.0 / float(n_elem), dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64).ravel()
    if w.size != n_elem:
        raise ValueError(f"Expected {n_elem} weights, got {w.size}.")
    if not np.all(np.isfinite(w)) or np.any(w < 0.0):
        raise ValueError("Ensemble weights must be finite and non-negative.")
    w_sum = float(np.sum(w))
    if w_sum <= 0.0:
        raise ValueError("Sum of ensemble weights must be strictly positive.")
    return w / w_sum


def solve_enopt(
    u0: ArrayLike,
    spec: Optional[InjectorRateControlSpec] = None,
    ensemble: Optional[GeologicalEnsemble] = None,
    *,
    eval_ensemble_fn: Optional[
        Callable[[np.ndarray, Optional[Sequence[int]]], Dict[str, Any]]
    ] = None,
    indices: Optional[Sequence[int]] = None,
    econ: Optional[Dict[str, float]] = None,
    alpha: float = 0.15,
    risk_aversion: float = 0.5,
    tau_npv: float = 1e5,
    wct_limit: float = 0.85,
    early_steps: Optional[Sequence[int]] = None,
    wct_risk_mode: str = "cvar",
    wct_alpha: float = 0.15,
    tau_wct: float = 5e-3,
    wct_penalty_weight: float = 50.0,
    penalty_ramp: bool = True,
    smooth_weight: float = 1e-3,
    obj_scale: float = 1e6,
    n_perturbations: int = 10,
    antithetic: bool = True,
    pairing: str = "full",
    sigma: float = 0.12,
    corr_len_periods: float = 2.0,
    cov_u: Optional[np.ndarray] = None,
    max_it: int = 18,
    step_size0: float = 0.20,
    backtrack_max: int = 5,
    step_decay: float = 0.5,
    viol_tol: float = 1e-3,
    seed: int = 123,
    workers: int = 1,
    verbose: bool = False,
) -> Dict[str, Any]:
    """Solve risk-averse constrained waterflood optimization via Ensemble Optimization (EnOpt)."""
    t0 = time.time()

    if eval_ensemble_fn is None and (ensemble is None or spec is None):
        raise ValueError(
            "Either eval_ensemble_fn or both (ensemble, spec) must be provided."
        )

    mode_raw = str(wct_risk_mode).lower().strip()
    if mode_raw == "worst":
        mode_raw = "ks_worst"
    if mode_raw not in _VALID_WCT_MODES:
        raise ValueError(
            f"Unsupported wct_risk_mode {wct_risk_mode!r}; expected one of {_VALID_WCT_MODES} (or 'worst')."
        )
    wct_mode = mode_raw

    pair_mode = str(pairing).lower().strip()
    if pair_mode not in _VALID_PAIRINGS:
        raise ValueError(
            f"Unsupported pairing {pairing!r}; expected one of {_VALID_PAIRINGS}."
        )

    m_perts = int(n_perturbations)
    if m_perts < 1:
        raise ValueError("n_perturbations must be >= 1.")
    max_iter = int(max_it)
    if max_iter < 0:
        raise ValueError("max_it must be >= 0.")
    bt_max = max(1, int(backtrack_max))
    s_decay = float(step_decay)
    if not (0.0 < s_decay < 1.0):
        raise ValueError("step_decay must be in (0, 1).")
    s0 = float(step_size0)
    if s0 <= 0.0 or not np.isfinite(s0):
        raise ValueError("step_size0 must be finite and > 0.")
    scale_obj = float(obj_scale)
    if scale_obj <= 0.0 or not np.isfinite(scale_obj):
        raise ValueError("obj_scale must be finite and > 0.")
    rho = float(wct_penalty_weight)
    if rho < 0.0 or not np.isfinite(rho):
        raise ValueError("wct_penalty_weight must be finite and >= 0.")
    v_tol = float(viol_tol)
    n_workers = max(1, int(workers))

    u_init = np.asarray(u0, dtype=np.float64).ravel().copy()
    dim = int(u_init.size)
    if dim < 1:
        raise ValueError("u0 must be non-empty.")
    if spec is not None and dim != spec.dim:
        raise ValueError(f"u0 length ({dim}) must match spec.dim ({spec.dim}).")

    def _project(u_vec: ArrayLike) -> np.ndarray:
        if spec is not None:
            return project_controls_feasible(u_vec, spec)
        return np.clip(np.asarray(u_vec, dtype=np.float64).ravel(), 0.0, 1.0)

    def _smooth_val(u_vec: np.ndarray) -> float:
        if float(smooth_weight) == 0.0:
            return 0.0
        if spec is not None:
            u_2d = u_vec.reshape(spec.n_ctrl, spec.n_inj)
        else:
            u_2d = u_vec.reshape(dim, 1)
        sm_v, _ = temporal_smoothness_penalty(u_2d, weight=smooth_weight)
        return float(sm_v)

    if cov_u is None:
        if spec is not None:
            cov_u_mat = temporal_control_covariance(
                spec.n_ctrl,
                spec.n_inj,
                sigma=sigma,
                corr_len_periods=corr_len_periods,
            )
        else:
            cov_u_mat = temporal_control_covariance(
                dim,
                1,
                sigma=sigma,
                corr_len_periods=corr_len_periods,
            )
    else:
        cov_u_mat = np.asarray(cov_u, dtype=np.float64)
        if cov_u_mat.shape != (dim, dim):
            raise ValueError(
                f"cov_u must have shape ({dim}, {dim}), got {cov_u_mat.shape}."
            )
    cov_u_sym = 0.5 * (cov_u_mat + cov_u_mat.T)
    l_cov = _cov_sqrt_factor(cov_u_sym)

    if ensemble is not None:
        if indices is None:
            use_indices: Optional[List[int]] = [int(i) for i in ensemble.train_indices]
        else:
            use_indices = [int(i) for i in indices]
        if len(use_indices) < 1:
            raise ValueError("Ensemble subset indices must be non-empty.")
    else:
        use_indices = None if indices is None else [int(i) for i in indices]

    n_evals = 0

    def _raw_eval(
        u_vec: np.ndarray, sub_idx: Optional[Sequence[int]], workers_override: Optional[int] = None
    ) -> Dict[str, Any]:
        if eval_ensemble_fn is not None:
            res = eval_ensemble_fn(u_vec, sub_idx)
            failed = bool(res.get("failed", res.get("any_failed", False)))
            vals_raw = res["values"] if "values" in res else res["npv_disc"]
            vals = np.asarray(vals_raw, dtype=np.float64).ravel()
            if "wct_viol" in res:
                wct_v = np.asarray(res["wct_viol"], dtype=np.float64).ravel()
            elif "max_fwct_early" in res:
                wct_v = np.asarray(res["max_fwct_early"], dtype=np.float64).ravel() - float(
                    wct_limit
                )
            else:
                wct_v = np.zeros_like(vals)
            w_raw = res.get("weights", None)
        else:
            assert ensemble is not None and spec is not None
            w_cnt = n_workers if workers_override is None else int(workers_override)
            res = evaluate_ensemble(
                ensemble,
                spec,
                u_vec,
                indices=sub_idx,
                econ=econ,
                wct_limit=wct_limit,
                early_steps=early_steps,
                compute_grad_npv=False,
                workers=w_cnt,
            )
            failed = bool(res.get("any_failed", res.get("failed", False)))
            vals = np.asarray(res["npv_disc"], dtype=np.float64).ravel()
            wct_v = np.asarray(res["wct_viol"], dtype=np.float64).ravel()
            w_raw = res.get("weights", None)

        if vals.size == 0 or wct_v.size != vals.size:
            return {
                "values": np.empty(0, dtype=np.float64),
                "wct_viol": np.empty(0, dtype=np.float64),
                "weights": np.empty(0, dtype=np.float64),
                "failed": True,
            }
        if not np.all(np.isfinite(vals)) or not np.all(np.isfinite(wct_v)):
            failed = True
        weights_norm = _normalize_weights(w_raw, int(vals.size))
        return {
            "values": vals,
            "wct_viol": wct_v,
            "weights": weights_norm,
            "failed": failed,
        }

    def _compute_metrics(
        u_vec: np.ndarray, ev: Dict[str, Any], rho_cur: float
    ) -> Dict[str, Any]:
        vals = ev["values"]
        wct_v = ev["wct_viol"]
        wts = ev["weights"]

        risk_npv, _, npv_info = mean_cvar_value_and_weights(
            vals,
            alpha=alpha,
            risk_aversion=risk_aversion,
            tau=tau_npv,
            weights=wts,
            tail="lower",
        )
        mean_npv = float(npv_info["mean"])
        cvar_npv = float(npv_info["cvar"])
        nu_npv = float(npv_info["var_nu"])

        cvar_wct_v = float(cvar_upper(wct_v, alpha=wct_alpha, weights=wts)[0])
        max_wct_v = float(np.max(wct_v))

        if wct_mode == "cvar":
            g_wct, _, nu_wct = smooth_cvar_upper(
                wct_v, alpha=wct_alpha, tau=tau_wct, weights=wts
            )
            mode_viol = cvar_wct_v
        elif wct_mode == "mean":
            g_wct = float(np.sum(wts * wct_v))
            nu_wct = 0.0
            mode_viol = g_wct
        else:
            g_wct = float(ks_aggregate(wct_v, beta=150.0))
            nu_wct = 0.0
            mode_viol = max_wct_v

        g_pos = max(0.0, float(g_wct))
        sm_v = _smooth_val(u_vec)
        obj_v = float(risk_npv) - sm_v * scale_obj
        f_risk = (
            float(risk_npv) / scale_obj
            - sm_v
            - float(rho_cur) * g_pos
            - 0.5 * float(rho_cur) * (g_pos ** 2)
        )
        return {
            "F_risk": float(f_risk),
            "obj": float(obj_v),
            "risk_npv": float(risk_npv),
            "mean_npv": mean_npv,
            "cvar_npv": cvar_npv,
            "nu_npv": nu_npv,
            "g_wct": float(g_wct),
            "g_pos": float(g_pos),
            "nu_wct": float(nu_wct),
            "mode_viol": float(mode_viol),
            "max_wct_viol": max_wct_v,
            "cvar_wct_viol": cvar_wct_v,
            "sm_val": float(sm_v),
        }

    def _eval_full(u_vec: np.ndarray, rho_cur: float) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
        nonlocal n_evals
        n_evals += 1
        ev = _raw_eval(u_vec, use_indices)
        if ev["failed"]:
            return ev, None
        met = _compute_metrics(u_vec, ev, rho_cur)
        return ev, met

    u_curr = _project(u_init)
    ev_curr, met_curr = _eval_full(u_curr, rho)
    if ev_curr["failed"] or met_curr is None:
        raise RuntimeError("Initial control vector u0 failed ensemble evaluation in solve_enopt.")

    r_count = int(ev_curr["values"].size)

    best_feas: Dict[str, Any] = {
        "u": None,
        "obj": -float("inf"),
        "met": None,
    }
    best_least: Dict[str, Any] = {
        "u": u_curr.copy(),
        "mode_viol": float(met_curr["mode_viol"]),
        "obj": float(met_curr["obj"]),
        "met": dict(met_curr),
    }

    def _update_bests(u_vec: np.ndarray, met: Dict[str, Any]) -> None:
        nonlocal best_feas, best_least
        mv = float(met["mode_viol"])
        ov = float(met["obj"])
        if mv <= v_tol and ov > float(best_feas["obj"]):
            best_feas = {
                "u": u_vec.copy(),
                "obj": ov,
                "met": dict(met),
            }
        if mv < float(best_least["mode_viol"]) or (
            abs(mv - float(best_least["mode_viol"])) <= 1e-6
            and ov > float(best_least["obj"])
        ):
            best_least = {
                "u": u_vec.copy(),
                "mode_viol": mv,
                "obj": ov,
                "met": dict(met),
            }

    _update_bests(u_curr, met_curr)

    phase = 0
    history: List[Dict[str, Any]] = [
        {
            "iter": 0,
            "phase": int(phase),
            "penalty_weight": float(rho),
            "F_risk": float(met_curr["F_risk"]),
            "obj": float(met_curr["obj"]),
            "mean_npv": float(met_curr["mean_npv"]),
            "cvar_npv": float(met_curr["cvar_npv"]),
            "wct_viol": float(met_curr["mode_viol"]),
            "max_wct_viol": float(met_curr["max_wct_viol"]),
            "cvar_wct_viol": float(met_curr["cvar_wct_viol"]),
            "accepted": True,
            "n_evals": int(n_evals),
        }
    ]

    rng = np.random.RandomState(int(seed))
    ramp_interval = max(4, max_iter // 3) if max_iter > 0 else 4
    n_iters_done = 0
    consec_stalls = 0

    def _single_realization_score(
        j_val: float,
        wct_val: float,
        sm_v: float,
        r_local: int,
        base_ev: Dict[str, Any],
        base_met: Dict[str, Any],
        w_ks_base: Optional[np.ndarray],
        rho_cur: float,
    ) -> float:
        lam = float(risk_aversion)
        alp = float(alpha)
        if alp >= 1.0 - 1e-15 or r_count == 1:
            phi_cvar = float(j_val)
        else:
            nu_k = float(base_met["nu_npv"])
            phi_cvar = nu_k - float(_softplus_tau(nu_k - float(j_val), tau_npv)) / alp
        risk_npv_r = (1.0 - lam) * float(j_val) + lam * phi_cvar

        if wct_mode == "cvar":
            w_alp = float(wct_alpha)
            if w_alp >= 1.0 - 1e-15 or r_count == 1:
                psi_wct = float(wct_val)
            else:
                nu_w = float(base_met["nu_wct"])
                psi_wct = nu_w + float(_softplus_tau(float(wct_val) - nu_w, tau_wct)) / w_alp
        elif wct_mode == "mean":
            psi_wct = float(wct_val)
        else:
            assert w_ks_base is not None
            wt_r = max(float(base_ev["weights"][r_local]), 1e-30)
            psi_wct = float(base_met["g_wct"]) + (
                float(w_ks_base[r_local]) / wt_r
            ) * (float(wct_val) - float(base_ev["wct_viol"][r_local]))

        g_pos_r = max(0.0, float(psi_wct))
        return (
            risk_npv_r / scale_obj
            - sm_v
            - float(rho_cur) * g_pos_r
            - 0.5 * float(rho_cur) * (g_pos_r ** 2)
        )

    for it in range(1, max_iter + 1):
        n_iters_done = it

        # Draw correlated perturbations (antithetic total count == m_perts)
        if antithetic:
            n_pairs = (m_perts + 1) // 2
            z_raw = l_cov @ rng.randn(dim, n_pairs)
            z_list: List[np.ndarray] = []
            for j in range(n_pairs):
                z_list.append(z_raw[:, j])
                if len(z_list) < m_perts:
                    z_list.append(-z_raw[:, j])
            z_mat = np.column_stack(z_list)
        else:
            z_mat = l_cov @ rng.randn(dim, m_perts)

        u_perts = np.empty((dim, m_perts), dtype=np.float64)
        for m in range(m_perts):
            u_perts[:, m] = _project(u_curr + z_mat[:, m])

        valid_mask = np.ones(m_perts, dtype=bool)
        f_perts = np.zeros(m_perts, dtype=np.float64)

        if pair_mode == "full":
            for m in range(m_perts):
                ev_m, met_m = _eval_full(u_perts[:, m], rho)
                if ev_m["failed"] or met_m is None:
                    valid_mask[m] = False
                    f_perts[m] = np.nan
                else:
                    f_perts[m] = float(met_m["F_risk"])
            d_enopt = enopt_covariance_gradient(
                u_curr,
                u_perts,
                f_perts,
                float(met_curr["F_risk"]),
                cov_u=cov_u_sym,
                preconditioned=True,
                valid_mask=valid_mask,
            )
        else:
            # 1-to-1 matched-realization CRN pairing
            perm = rng.permutation(r_count)
            r_assign = [int(perm[m % r_count]) for m in range(m_perts)]
            w_ks_base = (
                ks_weights(ev_curr["wct_viol"], beta=150.0)
                if wct_mode == "ks_worst"
                else None
            )

            def _eval_one_pair(m_idx: int) -> Tuple[bool, float]:
                r_loc = r_assign[m_idx]
                if use_indices is not None:
                    sub_idx = [int(use_indices[r_loc])]
                else:
                    sub_idx = [r_loc]
                ev_one = _raw_eval(u_perts[:, m_idx], sub_idx, workers_override=1)
                if ev_one["failed"]:
                    return False, 0.0
                if int(ev_one["values"].size) == 1:
                    j_p = float(ev_one["values"][0])
                    wct_p = float(ev_one["wct_viol"][0])
                else:
                    j_p = float(ev_one["values"][r_loc])
                    wct_p = float(ev_one["wct_viol"][r_loc])
                sm_p = _smooth_val(u_perts[:, m_idx])
                s_pert = _single_realization_score(
                    j_p, wct_p, sm_p, r_loc, ev_curr, met_curr, w_ks_base, rho
                )
                s_base = _single_realization_score(
                    float(ev_curr["values"][r_loc]),
                    float(ev_curr["wct_viol"][r_loc]),
                    float(met_curr["sm_val"]),
                    r_loc,
                    ev_curr,
                    met_curr,
                    w_ks_base,
                    rho,
                )
                wt_scale = float(r_count) * float(ev_curr["weights"][r_loc])
                return True, wt_scale * (s_pert - s_base)

            if ensemble is not None and n_workers > 1 and m_perts > 1:
                old_omp = os.environ.get("OMP_NUM_THREADS")
                old_mkl = os.environ.get("MKL_NUM_THREADS")
                old_ob = os.environ.get("OPENBLAS_NUM_THREADS")
                os.environ["OMP_NUM_THREADS"] = "1"
                os.environ["MKL_NUM_THREADS"] = "1"
                os.environ["OPENBLAS_NUM_THREADS"] = "1"
                try:
                    with ThreadPoolExecutor(
                        max_workers=min(n_workers, m_perts)
                    ) as pool:
                        pair_results = list(pool.map(_eval_one_pair, range(m_perts)))
                finally:
                    for key, old_v in (
                        ("OMP_NUM_THREADS", old_omp),
                        ("MKL_NUM_THREADS", old_mkl),
                        ("OPENBLAS_NUM_THREADS", old_ob),
                    ):
                        if old_v is None:
                            os.environ.pop(key, None)
                        else:
                            os.environ[key] = old_v
            else:
                pair_results = [_eval_one_pair(m_idx) for m_idx in range(m_perts)]

            n_evals += m_perts
            for m_idx, (ok, df_m) in enumerate(pair_results):
                if not ok or not np.isfinite(df_m):
                    valid_mask[m_idx] = False
                    f_perts[m_idx] = 0.0
                else:
                    f_perts[m_idx] = float(df_m)

            d_enopt = enopt_covariance_gradient(
                u_curr,
                u_perts,
                f_perts,
                0.0,
                cov_u=cov_u_sym,
                preconditioned=True,
                valid_mask=valid_mask,
            )

        d_inf = float(np.max(np.abs(d_enopt))) if d_enopt.size > 0 else 0.0
        accepted = False

        if d_inf > 1e-30 and np.all(np.isfinite(d_enopt)):
            d_dir = d_enopt / d_inf
            step = s0
            for _ in range(bt_max):
                u_cand = _project(u_curr + step * d_dir)
                if float(np.max(np.abs(u_cand - u_curr))) <= 1e-15:
                    step *= s_decay
                    continue
                ev_cand, met_cand = _eval_full(u_cand, rho)
                if not ev_cand["failed"] and met_cand is not None:
                    _update_bests(u_cand, met_cand)
                    if float(met_cand["F_risk"]) > float(met_curr["F_risk"]) + 1e-12:
                        u_curr = u_cand
                        ev_curr = ev_cand
                        met_curr = met_cand
                        accepted = True
                        break
                step *= s_decay

        history.append(
            {
                "iter": int(it),
                "phase": int(phase),
                "penalty_weight": float(rho),
                "F_risk": float(met_curr["F_risk"]),
                "obj": float(met_curr["obj"]),
                "mean_npv": float(met_curr["mean_npv"]),
                "cvar_npv": float(met_curr["cvar_npv"]),
                "wct_viol": float(met_curr["mode_viol"]),
                "max_wct_viol": float(met_curr["max_wct_viol"]),
                "cvar_wct_viol": float(met_curr["cvar_wct_viol"]),
                "accepted": bool(accepted),
                "n_evals": int(n_evals),
            }
        )

        if verbose:
            print(
                f"  [EnOpt] it={it:2d} ph={phase} | F={met_curr['F_risk']:.5f} | "
                f"obj={met_curr['obj']:.4e} | wct_viol={met_curr['mode_viol']:.4e} | "
                f"rho={rho:.1f} | acc={accepted}",
                flush=True,
            )

        if accepted:
            consec_stalls = 0
        else:
            consec_stalls += 1

        need_ramp = (
            bool(penalty_ramp)
            and float(met_curr["g_wct"]) > v_tol
            and rho < 1e5 - 1e-9
            and it < max_iter
            and ((not accepted) or (it % ramp_interval == 0))
        )
        if need_ramp:
            rho = min(rho * 3.0, 1e5)
            phase += 1
            consec_stalls = 0
            met_curr = _compute_metrics(u_curr, ev_curr, rho)
        elif not accepted and consec_stalls >= 3 and (
            float(met_curr["g_wct"]) <= v_tol or not penalty_ramp or rho >= 1e5 - 1e-9
        ):
            break

    if best_feas["u"] is not None:
        u_opt = best_feas["u"]
        met_opt = best_feas["met"]
        feasible = True
    else:
        u_opt = best_least["u"]
        met_opt = best_least["met"]
        feasible = bool(float(met_opt["mode_viol"]) <= v_tol)

    g_pos_opt = float(met_opt["g_pos"])
    risk_obj_opt = (
        float(met_opt["obj"]) / scale_obj
        - float(rho) * g_pos_opt
        - 0.5 * float(rho) * (g_pos_opt ** 2)
    )

    return {
        "u_opt": u_opt,
        "obj_opt": float(met_opt["obj"]),
        "risk_obj_opt": float(risk_obj_opt),
        "mean_npv": float(met_opt["mean_npv"]),
        "cvar_npv": float(met_opt["cvar_npv"]),
        "max_wct_viol": float(met_opt["max_wct_viol"]),
        "cvar_wct_viol": float(met_opt["cvar_wct_viol"]),
        "feasible": bool(feasible),
        "n_evals": int(n_evals),
        "n_iters": int(n_iters_done),
        "wall_time_s": float(time.time() - t0),
        "history": history,
    }


__all__ = [
    "temporal_control_covariance",
    "enopt_covariance_gradient",
    "solve_enopt",
]
