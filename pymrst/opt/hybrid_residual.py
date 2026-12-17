"""Differentiable Hybrid GPSNet + Residual MLP Ensemble & Adjoint Optimization.

Implements Phase 3 item (2) non-destructively inside ``pymrst/opt/``:
- ``WellTrajectoryData``: lightweight container for multi-step well trajectories
  extracted from ``State`` lists or cached ``.npz`` files.
- ``SmoothResidualMLP``: zero-dependency NumPy/SciPy 2-hidden-layer ``tanh`` MLP
  with exact weight backprop, L-BFGS-B training (Huber + L2 regularization +
  optional total-liquid consistency penalty), exact input Jacobian ``dY/dX``, and
  smooth physical feasibility projection (non-negative oil/water rates, shut-in
  zero masking, positive BHP).
- ``HybridResidualEnsemble`` & ``BlackBoxWellEnsemble``: multi-seed epistemic
  ensembles for uncertainty quantification, cross-schedule blind evaluation, and
  exact reverse-cumsum state partial chaining into ``fast_adjoint_multi_rhs``.
- ``make_hybrid_adjoint_ks_eval`` & ``optimize_hybrid_controls``: Multi-RHS
  ``KS-SLSQP`` waterflood optimizer driven by the differentiable Hybrid surrogate.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize

from pymrst.core.state import State
from pymrst.opt.controls import InjectorRateControlSpec
from pymrst.opt.fast_oilwater import (
    FastOilWaterAdapter,
    fast_adjoint_multi_rhs,
    fast_simulate_schedule_ad,
)
from pymrst.opt.objectives import ks_aggregate, ks_weights
from pymrst.opt.optimizers import solve_ks_slsqp
from pymrst.units import barsa, day

ArrayLike = Any
_DAYS_PER_YEAR = 365.0


def _softplus_beta(x: np.ndarray, beta: float = 5.0) -> Tuple[np.ndarray, np.ndarray]:
    """Numerically stable ``log(1 + exp(beta * x)) / beta`` and its exact derivative."""
    b = float(beta)
    z = b * np.asarray(x, dtype=np.float64)
    val = (np.maximum(z, 0.0) + np.log1p(np.exp(-np.abs(z)))) / b
    sig = np.where(z >= 0.0, 1.0 / (1.0 + np.exp(-np.abs(z))), np.exp(-np.abs(z)) / (1.0 + np.exp(-np.abs(z))))
    return val, sig


def _huber_vec_and_grad(err: np.ndarray, delta: float = 1.0) -> Tuple[float, np.ndarray]:
    """Huber loss ``0.5*sum(rho(err))`` (where rho(r)=r^2 for |r|<=d) and exact d/d(err)."""
    d = float(delta)
    abs_e = np.abs(err)
    quad = abs_e <= d
    loss = 0.5 * float(np.sum(np.where(quad, err * err, 2.0 * d * abs_e - d * d)))
    grad = np.where(quad, err, d * np.sign(err))
    return loss, grad


def _rev_cumsum(arr: np.ndarray) -> np.ndarray:
    """Reverse cumulative sum along axis 0: ``out[s] = sum_{t=s}^{T-1} arr[t]``."""
    return np.cumsum(arr[::-1], axis=0)[::-1]


@dataclass
class WellTrajectoryData:
    """Standardized SI trajectory arrays across ``T`` control timesteps."""

    dts: np.ndarray
    qWs: np.ndarray
    qOs: np.ndarray
    bhp: np.ndarray
    status: np.ndarray
    well_names: List[str]
    well_signs: np.ndarray
    inj_indices: np.ndarray
    prod_indices: np.ndarray

    @classmethod
    def from_states(
        cls, states: Sequence[State], schedule: Any
    ) -> "WellTrajectoryData":
        dts = np.asarray(schedule.step.val, dtype=np.float64).ravel().copy()
        n_steps = int(dts.size)
        if len(states) != n_steps or n_steps == 0:
            raise ValueError(f"Expected {n_steps} states, got {len(states)}.")

        nw = len(states[0].well_sol)
        well_names = [str(ws.name) for ws in states[0].well_sol]
        well_signs = np.array([int(ws.sign) for ws in states[0].well_sol], dtype=np.intp)
        inj_idx = np.flatnonzero(well_signs > 0).astype(np.intp)
        prod_idx = np.flatnonzero(well_signs < 0).astype(np.intp)

        qWs = np.zeros((n_steps, nw), dtype=np.float64)
        qOs = np.zeros((n_steps, nw), dtype=np.float64)
        bhp = np.zeros((n_steps, nw), dtype=np.float64)
        status = np.zeros((n_steps, nw), dtype=bool)
        for i, st in enumerate(states):
            for j, ws in enumerate(st.well_sol):
                qWs[i, j] = float(ws.qWs)
                qOs[i, j] = float(ws.qOs)
                bhp[i, j] = float(ws.pressure)
                status[i, j] = bool(ws.status)

        return cls(
            dts=dts,
            qWs=qWs,
            qOs=qOs,
            bhp=bhp,
            status=status,
            well_names=well_names,
            well_signs=well_signs,
            inj_indices=inj_idx,
            prod_indices=prod_idx,
        )

    @classmethod
    def from_npz(
        cls,
        npz_path: Any,
        *,
        dts: Optional[ArrayLike] = None,
        well_names: Optional[Sequence[str]] = None,
        well_signs: Optional[ArrayLike] = None,
        suffix: str = "",
    ) -> "WellTrajectoryData":
        with np.load(str(npz_path), allow_pickle=False) as d:
            k_qw = f"qWs{suffix}"
            k_qo = f"qOs{suffix}"
            k_bhp = f"bhp{suffix}"
            k_stat = f"well_status{suffix}"
            qWs = np.asarray(d[k_qw], dtype=np.float64).copy()
            qOs = np.asarray(d[k_qo], dtype=np.float64).copy()
            bhp = np.asarray(d[k_bhp], dtype=np.float64).copy()
            if k_stat in d:
                status = np.asarray(d[k_stat], dtype=bool).copy()
            else:
                status = np.ones_like(qWs, dtype=bool)

            if dts is None:
                if "dt" not in d:
                    raise ValueError(f"{npz_path} does not contain 'dt'; pass dts explicitly.")
                dts_arr = np.asarray(d["dt"], dtype=np.float64).ravel().copy()
            else:
                dts_arr = np.asarray(dts, dtype=np.float64).ravel().copy()

            if well_names is None:
                if "well_names" in d:
                    wnames = [str(x) for x in d["well_names"]]
                else:
                    wnames = [f"W{k}" for k in range(qWs.shape[1])]
            else:
                wnames = [str(x) for x in well_names]

            if well_signs is None:
                if "well_signs" in d:
                    wsigns = np.asarray(d["well_signs"], dtype=np.intp).ravel().copy()
                else:
                    raise ValueError(f"{npz_path} does not contain 'well_signs'; pass well_signs explicitly.")
            else:
                wsigns = np.asarray(well_signs, dtype=np.intp).ravel().copy()

        inj_idx = np.flatnonzero(wsigns > 0).astype(np.intp)
        prod_idx = np.flatnonzero(wsigns < 0).astype(np.intp)
        return cls(
            dts=dts_arr,
            qWs=qWs,
            qOs=qOs,
            bhp=bhp,
            status=status,
            well_names=wnames,
            well_signs=wsigns,
            inj_indices=inj_idx,
            prod_indices=prod_idx,
        )


def _extract_features_and_base(
    phys: WellTrajectoryData, *, include_physics_outputs: bool = True
) -> Dict[str, Any]:
    """Build ordered feature matrix ``X`` and reference physical outputs ``Y_phys``."""
    dts = np.asarray(phys.dts, dtype=np.float64).ravel()
    dt_days = dts / day
    t_days = np.cumsum(dt_days)
    t_tot = max(float(t_days[-1]), 1.0)
    t_norm = (t_days / t_tot)[:, None]

    inj = phys.inj_indices
    prod = phys.prod_indices
    n_inj = int(inj.size)
    n_prod = int(prod.size)

    p_stat = phys.status[:, prod].astype(np.float64)
    i_stat = phys.status[:, inj].astype(np.float64)

    qo_m3d = -phys.qOs[:, prod] * day * p_stat
    qw_m3d = -phys.qWs[:, prod] * day * p_stat
    bhp_bar = phys.bhp[:, inj] / barsa
    qinj_m3d = phys.qWs[:, inj] * day * i_stat

    cum_inj = np.cumsum(dt_days[:, None] * qinj_m3d, axis=0)
    cum_oil = np.cumsum(dt_days[:, None] * qo_m3d, axis=0)
    cum_wat = np.cumsum(dt_days[:, None] * qw_m3d, axis=0)

    if include_physics_outputs:
        X = np.hstack(
            [qo_m3d, qw_m3d, bhp_bar, qinj_m3d, p_stat, cum_inj, cum_oil, cum_wat, t_norm]
        )
        o0 = 0
        o1 = o0 + n_prod
        o2 = o1 + n_prod
        o3 = o2 + n_inj
        o4 = o3 + n_inj
        o5 = o4 + n_prod
        o6 = o5 + n_inj
        o7 = o6 + n_prod
        o8 = o7 + n_prod
        slices = {
            "qo": slice(o0, o1),
            "qw": slice(o1, o2),
            "bhp": slice(o2, o3),
            "qinj": slice(o3, o4),
            "pstat": slice(o4, o5),
            "cinj": slice(o5, o6),
            "coil": slice(o6, o7),
            "cwat": slice(o7, o8),
            "time": slice(o8, o8 + 1),
        }
    else:
        X = np.hstack([qinj_m3d, p_stat, cum_inj, t_norm])
        o0 = 0
        o1 = o0 + n_inj
        o2 = o1 + n_prod
        o3 = o2 + n_inj
        slices = {
            "qinj": slice(o0, o1),
            "pstat": slice(o1, o2),
            "cinj": slice(o2, o3),
            "time": slice(o3, o3 + 1),
        }

    Y_phys = np.hstack([qo_m3d, qw_m3d, bhp_bar])
    out_masks = np.hstack([p_stat, p_stat, i_stat])
    return {
        "X": X,
        "Y_phys": Y_phys,
        "out_masks": out_masks,
        "dt_days": dt_days,
        "t_days": t_days,
        "p_stat": p_stat,
        "i_stat": i_stat,
        "qinj_m3d": qinj_m3d,
        "slices": slices,
        "n_inj": n_inj,
        "n_prod": n_prod,
    }


class SmoothResidualMLP:
    """Two-hidden-layer ``tanh`` MLP with exact weight backprop & input Jacobian.

    Predicts ``Y_hat = proj(Y_phys + raw_scale * raw(X))`` when ``is_residual=True``,
    or ``Y_hat = proj(raw_scale * raw(X))`` when ``is_residual=False``.
    """

    def __init__(
        self,
        d_in: int,
        d_out: int,
        *,
        hidden_dims: Tuple[int, int] = (32, 16),
        n_prod: int,
        n_inj: int,
        is_residual: bool = True,
        beta_pos: float = 5.0,
        p_min_bar: float = 1.0,
        seed: int = 0,
    ) -> None:
        self.d_in = int(d_in)
        self.d_out = int(d_out)
        self.hidden_dims = (int(hidden_dims[0]), int(hidden_dims[1]))
        self.n_prod = int(n_prod)
        self.n_inj = int(n_inj)
        self.is_residual = bool(is_residual)
        self.beta_pos = float(beta_pos)
        self.p_min_bar = float(p_min_bar)
        self.seed = int(seed)

        self.x_mean = np.zeros(self.d_in, dtype=np.float64)
        self.x_std = np.ones(self.d_in, dtype=np.float64)
        self.y_scale = np.ones(self.d_out, dtype=np.float64)

        h1, h2 = self.hidden_dims
        rng = np.random.RandomState(self.seed)
        self.W1 = rng.randn(self.d_in, h1) * np.sqrt(1.0 / max(self.d_in, 1))
        self.b1 = np.zeros(h1, dtype=np.float64)
        self.W2 = rng.randn(h1, h2) * np.sqrt(1.0 / max(h1, 1))
        self.b2 = np.zeros(h2, dtype=np.float64)
        # Tiny initial output weights so residual starts near exact physics
        init_scale = 1e-3 if self.is_residual else np.sqrt(1.0 / max(h2, 1))
        self.W3 = rng.randn(h2, self.d_out) * init_scale
        self.b3 = np.zeros(self.d_out, dtype=np.float64)

        self._shapes = [
            self.W1.shape,
            self.b1.shape,
            self.W2.shape,
            self.b2.shape,
            self.W3.shape,
            self.b3.shape,
        ]
        self._sizes = [int(np.prod(sh)) for sh in self._shapes]
        self.n_weights = int(sum(self._sizes))
        self.train_history: Dict[str, Any] = {}

    def get_weights(self) -> np.ndarray:
        return np.concatenate(
            [arr.ravel() for arr in (self.W1, self.b1, self.W2, self.b2, self.W3, self.b3)]
        )

    def set_weights(self, theta: ArrayLike) -> None:
        vec = np.asarray(theta, dtype=np.float64).ravel()
        if vec.size != self.n_weights:
            raise ValueError(f"Expected {self.n_weights} weights, got {vec.size}.")
        arrays = []
        off = 0
        for sh, sz in zip(self._shapes, self._sizes):
            arrays.append(vec[off : off + sz].reshape(sh).copy())
            off += sz
        self.W1, self.b1, self.W2, self.b2, self.W3, self.b3 = arrays

    def _raw_forward_cache(
        self, X: np.ndarray, theta: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, Tuple[Any, ...]]:
        if theta is not None:
            self.set_weights(theta)
        Xn = (np.asarray(X, dtype=np.float64) - self.x_mean[None, :]) / self.x_std[None, :]
        z1 = Xn @ self.W1 + self.b1[None, :]
        a1 = np.tanh(z1)
        z2 = a1 @ self.W2 + self.b2[None, :]
        a2 = np.tanh(z2)
        raw_norm = a2 @ self.W3 + self.b3[None, :]
        raw = raw_norm * self.y_scale[None, :]
        return raw, (Xn, a1, a2)

    def project_with_partials(
        self,
        Y_phys: np.ndarray,
        raw: np.ndarray,
        p_stat: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Apply smooth physical projection & return ``(Y_hat, dYhat_dPreProj)``."""
        np_c = self.n_prod
        base = Y_phys if self.is_residual else np.zeros_like(Y_phys)
        pre = base + raw

        sp_qo, sig_qo = _softplus_beta(pre[:, :np_c], beta=self.beta_pos)
        sp_qw, sig_qw = _softplus_beta(pre[:, np_c : 2 * np_c], beta=self.beta_pos)
        sp_bhp, sig_bhp = _softplus_beta(
            pre[:, 2 * np_c :] - self.p_min_bar, beta=self.beta_pos
        )

        Y_hat = np.hstack([p_stat * sp_qo, p_stat * sp_qw, self.p_min_bar + sp_bhp])
        d_pre = np.hstack([p_stat * sig_qo, p_stat * sig_qw, sig_bhp])
        return Y_hat, d_pre

    def forward(
        self, X: np.ndarray, Y_phys: np.ndarray, p_stat: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Evaluate ``(Y_hat, raw_residual)`` without modifying state."""
        raw, _ = self._raw_forward_cache(X)
        Y_hat, _ = self.project_with_partials(Y_phys, raw, p_stat)
        return Y_hat, raw

    def forward_and_input_jacobian(
        self, X: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute unprojected ``raw`` `(T, d_out)` and exact ``d(raw)/dX`` `(T, d_out, d_in)`."""
        raw, (Xn, a1, a2) = self._raw_forward_cache(X)
        # Backpropagate exact Jacobian from output to X per sample:
        # J(t) = diag(y_scale) @ W3.T @ diag(1 - a2^2) @ W2.T @ diag(1 - a1^2) @ W1.T @ diag(1/x_std)
        da1 = 1.0 - a1 * a1  # (T, h1)
        da2 = 1.0 - a2 * a2  # (T, h2)
        w1_scaled = self.W1 / self.x_std[:, None]  # (d_in, h1)
        w3_scaled = self.W3 * self.y_scale[None, :]  # (h2, d_out)

        # (T, h1, h2) = da1[:,:,None] * W2[None,:,:] * da2[:,None,:]
        # First J_1: (T, d_in, h1) = w1_scaled[None, :, :] * da1[:, None, :]
        J_1 = w1_scaled[None, :, :] * da1[:, None, :]
        J_2 = np.einsum("tij,jk->tik", J_1, self.W2) * da2[:, None, :]
        J_xt = np.einsum("tik,ko->tio", J_2, w3_scaled)  # (T, d_in, d_out)
        dY_dX = np.transpose(J_xt, (0, 2, 1)).copy()  # (T, d_out, d_in)
        return raw, dY_dX

    def loss_and_grad_weights(
        self,
        theta: np.ndarray,
        X: np.ndarray,
        Y_phys: np.ndarray,
        Y_true: np.ndarray,
        p_stat: np.ndarray,
        out_masks: np.ndarray,
        *,
        l2_reg: float = 1e-3,
        huber_delta: float = 0.5,
        fluid_cons_weight: float = 0.0,
    ) -> Tuple[float, np.ndarray]:
        """Exact training loss & weight gradient for L-BFGS-B optimization."""
        self.set_weights(theta)
        n_samples = max(int(X.shape[0]), 1)
        raw, (Xn, a1, a2) = self._raw_forward_cache(X)
        Y_hat, d_pre = self.project_with_partials(Y_phys, raw, p_stat)

        # Normalized masked Huber loss across all output channels
        norm_err = ((Y_hat - Y_true) * out_masks) / self.y_scale[None, :]
        n_valid = max(float(np.sum(out_masks)), 1.0)
        h_loss, h_grad_norm = _huber_vec_and_grad(norm_err, delta=float(huber_delta))
        loss = h_loss / n_valid
        dL_dYhat = (h_grad_norm * out_masks) / (n_valid * self.y_scale[None, :])

        # Optional soft total liquid balance penalty vs GPSNet sum(qO + qW)
        w_fc = float(fluid_cons_weight)
        if w_fc > 0.0:
            np_c = self.n_prod
            liq_hat = np.sum(Y_hat[:, :np_c] + Y_hat[:, np_c : 2 * np_c], axis=1)
            liq_phys = np.sum(Y_phys[:, :np_c] + Y_phys[:, np_c : 2 * np_c], axis=1)
            liq_scale = max(float(np.mean(np.abs(liq_phys))), 10.0)
            diff_liq = (liq_hat - liq_phys) / liq_scale
            loss += 0.5 * w_fc * float(np.mean(diff_liq * diff_liq))
            d_liq = (w_fc / float(n_samples)) * (diff_liq / liq_scale)
            dL_dYhat[:, : 2 * np_c] += d_liq[:, None]

        # Backprop through projection & output scaling: dL/draw_norm
        dL_draw = dL_dYhat * d_pre
        dL_draw_norm = dL_draw * self.y_scale[None, :]

        dW3 = a2.T @ dL_draw_norm
        db3 = np.sum(dL_draw_norm, axis=0)

        da2 = dL_draw_norm @ self.W3.T
        dz2 = da2 * (1.0 - a2 * a2)
        dW2 = a1.T @ dz2
        db2 = np.sum(dz2, axis=0)

        da1 = dz2 @ self.W2.T
        dz1 = da1 * (1.0 - a1 * a1)
        dW1 = Xn.T @ dz1
        db1 = np.sum(dz1, axis=0)

        # L2 weight decay on weights (not biases)
        lam = float(l2_reg)
        if lam > 0.0:
            loss += 0.5 * lam * float(
                np.sum(self.W1 * self.W1)
                + np.sum(self.W2 * self.W2)
                + np.sum(self.W3 * self.W3)
            )
            dW1 = dW1 + lam * self.W1
            dW2 = dW2 + lam * self.W2
            dW3 = dW3 + lam * self.W3

        grad = np.concatenate([g.ravel() for g in (dW1, db1, dW2, db2, dW3, db3)])
        return float(loss), grad

    def fit(
        self,
        X: np.ndarray,
        Y_phys: np.ndarray,
        Y_true: np.ndarray,
        p_stat: np.ndarray,
        out_masks: np.ndarray,
        *,
        l2_reg: float = 1e-3,
        huber_delta: float = 0.5,
        fluid_cons_weight: float = 0.05,
        max_iter: int = 250,
    ) -> Dict[str, Any]:
        """Standardize features/scales and train MLP weights via L-BFGS-B."""
        self.x_mean = np.mean(X, axis=0)
        x_sd = np.std(X, axis=0)
        self.x_std = np.where(x_sd > 1e-8, x_sd, 1.0)

        np_c = self.n_prod
        scale = np.ones(self.d_out, dtype=np.float64)
        for c in range(self.d_out):
            mask_c = out_masks[:, c] > 0.5
            vals = Y_true[mask_c, c] if np.any(mask_c) else Y_true[:, c]
            s_c = float(np.std(vals)) if vals.size > 0 else 1.0
            m_c = float(np.mean(np.abs(vals))) if vals.size > 0 else 1.0
            floor_c = 5.0 if c < 2 * np_c else 2.0
            scale[c] = max(s_c, 0.25 * m_c, floor_c)
        self.y_scale = scale

        theta0 = self.get_weights()
        res = minimize(
            lambda th: self.loss_and_grad_weights(
                th,
                X,
                Y_phys,
                Y_true,
                p_stat,
                out_masks,
                l2_reg=l2_reg,
                huber_delta=huber_delta,
                fluid_cons_weight=fluid_cons_weight,
            ),
            theta0,
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": int(max_iter), "ftol": 1e-9, "gtol": 1e-6},
        )
        self.set_weights(res.x)
        self.train_history = {
            "loss_opt": float(res.fun),
            "n_iters": int(getattr(res, "nit", 0)),
            "n_evals": int(getattr(res, "nfev", 0)),
            "success": bool(res.success),
        }
        return self.train_history


class _BaseWellEnsemble:
    """Shared training/prediction ensemble over ``n_members`` SmoothResidualMLPs."""

    def __init__(
        self,
        *,
        is_residual: bool,
        include_physics_outputs: bool,
        hidden_dims: Tuple[int, int] = (32, 16),
        n_members: int = 5,
        beta_pos: float = 5.0,
        p_min_bar: float = 1.0,
        l2_reg: float = 2e-3,
        huber_delta: float = 0.5,
        fluid_cons_weight: float = 0.05,
        max_iter: int = 250,
        seed: int = 101,
    ) -> None:
        self.is_residual = bool(is_residual)
        self.include_physics_outputs = bool(include_physics_outputs)
        self.hidden_dims = (int(hidden_dims[0]), int(hidden_dims[1]))
        self.n_members = max(1, int(n_members))
        self.beta_pos = float(beta_pos)
        self.p_min_bar = float(p_min_bar)
        self.l2_reg = float(l2_reg)
        self.huber_delta = float(huber_delta)
        self.fluid_cons_weight = float(fluid_cons_weight)
        self.max_iter = int(max_iter)
        self.seed = int(seed)

        self.members: List[SmoothResidualMLP] = []
        self.well_names: List[str] = []
        self.inj_indices: np.ndarray = np.empty(0, dtype=np.intp)
        self.prod_indices: np.ndarray = np.empty(0, dtype=np.intp)
        self.feature_slices: Dict[str, slice] = {}
        self.d_in: int = 0
        self.d_out: int = 0
        self.train_stats: Dict[str, Any] = {}

    def fit(
        self,
        phys_trajectories: Sequence[WellTrajectoryData],
        true_trajectories: Sequence[WellTrajectoryData],
    ) -> Dict[str, Any]:
        if len(phys_trajectories) != len(true_trajectories) or len(phys_trajectories) == 0:
            raise ValueError("phys_trajectories and true_trajectories must have equal non-zero length.")

        X_parts: List[np.ndarray] = []
        Yp_parts: List[np.ndarray] = []
        Yt_parts: List[np.ndarray] = []
        ps_parts: List[np.ndarray] = []
        mask_parts: List[np.ndarray] = []

        ref0 = phys_trajectories[0]
        self.well_names = list(ref0.well_names)
        self.inj_indices = ref0.inj_indices.copy()
        self.prod_indices = ref0.prod_indices.copy()

        for phys, truth in zip(phys_trajectories, true_trajectories):
            fd_p = _extract_features_and_base(
                phys, include_physics_outputs=self.include_physics_outputs
            )
            fd_t = _extract_features_and_base(truth, include_physics_outputs=True)
            X_parts.append(fd_p["X"])
            Yp_parts.append(fd_p["Y_phys"])
            Yt_parts.append(fd_t["Y_phys"])
            ps_parts.append(fd_p["p_stat"])
            mask_parts.append(fd_t["out_masks"])
            self.feature_slices = fd_p["slices"]

        X_all = np.vstack(X_parts)
        Yp_all = np.vstack(Yp_parts)
        Yt_all = np.vstack(Yt_parts)
        ps_all = np.vstack(ps_parts)
        mask_all = np.vstack(mask_parts)

        self.d_in = int(X_all.shape[1])
        self.d_out = int(Yt_all.shape[1])
        n_prod = int(self.prod_indices.size)
        n_inj = int(self.inj_indices.size)

        self.members = []
        member_losses: List[float] = []
        for m in range(self.n_members):
            mlp = SmoothResidualMLP(
                self.d_in,
                self.d_out,
                hidden_dims=self.hidden_dims,
                n_prod=n_prod,
                n_inj=n_inj,
                is_residual=self.is_residual,
                beta_pos=self.beta_pos,
                p_min_bar=self.p_min_bar,
                seed=self.seed + 17 * m,
            )
            hist = mlp.fit(
                X_all,
                Yp_all,
                Yt_all,
                ps_all,
                mask_all,
                l2_reg=self.l2_reg,
                huber_delta=self.huber_delta,
                fluid_cons_weight=self.fluid_cons_weight,
                max_iter=self.max_iter,
            )
            self.members.append(mlp)
            member_losses.append(float(hist["loss_opt"]))

        self.train_stats = {
            "n_trajectories": len(phys_trajectories),
            "n_samples": int(X_all.shape[0]),
            "n_members": self.n_members,
            "mean_loss_opt": float(np.mean(member_losses)),
            "member_losses": member_losses,
        }
        return self.train_stats

    def predict_trajectory(
        self,
        phys: WellTrajectoryData,
        *,
        oil_price: float = 126.0,
        water_prod_cost: float = 19.0,
        water_inj_cost: float = 6.0,
        discount_factor: float = 0.10,
    ) -> Dict[str, Any]:
        """Predict ensemble mean, epistemic std, field totals, and discounted NPV."""
        if not self.members:
            raise RuntimeError("Ensemble must be fitted before calling predict_trajectory.")

        fd = _extract_features_and_base(
            phys, include_physics_outputs=self.include_physics_outputs
        )
        X = fd["X"]
        Yp = fd["Y_phys"]
        p_stat = fd["p_stat"]
        dt_days = fd["dt_days"]
        t_days = fd["t_days"]
        np_c = int(self.prod_indices.size)

        preds = np.stack([m.forward(X, Yp, p_stat)[0] for m in self.members], axis=0)
        raws = np.stack([m.forward(X, Yp, p_stat)[1] for m in self.members], axis=0)

        mean_pred = np.mean(preds, axis=0)
        std_pred = np.std(preds, axis=0)
        mean_raw = np.mean(raws, axis=0)

        qO_hat = mean_pred[:, :np_c]
        qW_hat = mean_pred[:, np_c : 2 * np_c]
        bhp_hat = mean_pred[:, 2 * np_c :]

        qO_std = std_pred[:, :np_c]
        qW_std = std_pred[:, np_c : 2 * np_c]
        bhp_std = std_pred[:, 2 * np_c :]

        fopr_all = np.sum(preds[:, :, :np_c], axis=2)
        fwpr_all = np.sum(preds[:, :, np_c : 2 * np_c], axis=2)
        fliq_all = np.maximum(fopr_all, 0.0) + np.maximum(fwpr_all, 0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            fwct_all = np.where(fliq_all > 1e-12, np.maximum(fwpr_all, 0.0) / fliq_all, 0.0)

        fopr = np.sum(qO_hat, axis=1)
        fwpr = np.sum(qW_hat, axis=1)
        fliq = np.maximum(fopr, 0.0) + np.maximum(fwpr, 0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            fwct = np.where(fliq > 1e-12, np.maximum(fwpr, 0.0) / fliq, 0.0)
        fwir = np.sum(fd["qinj_m3d"], axis=1)
        mean_inj_bhp = np.mean(bhp_hat, axis=1) if bhp_hat.shape[1] > 0 else np.zeros_like(fopr)

        disc = (
            (1.0 + float(discount_factor)) ** (-t_days / _DAYS_PER_YEAR)
            if discount_factor != 0.0
            else np.ones_like(t_days)
        )
        fac = dt_days * disc
        step_cf = fac * (
            float(oil_price) * fopr
            - float(water_prod_cost) * fwpr
            - float(water_inj_cost) * fwir
        )
        npv_disc = float(np.sum(step_cf))

        return {
            "t_days": t_days,
            "dt_days": dt_days,
            "qO_prod_m3d": qO_hat,
            "qW_prod_m3d": qW_hat,
            "bhp_inj_bar": bhp_hat,
            "qO_std": qO_std,
            "qW_std": qW_std,
            "bhp_std": bhp_std,
            "residuals_qO": mean_raw[:, :np_c],
            "residuals_qW": mean_raw[:, np_c : 2 * np_c],
            "residuals_bhp": mean_raw[:, 2 * np_c :],
            "FOPR": fopr,
            "FWPR": fwpr,
            "FWCT": fwct,
            "FWIR": fwir,
            "mean_inj_bhp_bar": mean_inj_bhp,
            "FOPR_std": np.std(fopr_all, axis=0),
            "FWPR_std": np.std(fwpr_all, axis=0),
            "FWCT_std": np.std(fwct_all, axis=0),
            "cum_oil_m3": float(np.sum(fopr * dt_days)),
            "cum_water_prod_m3": float(np.sum(fwpr * dt_days)),
            "cum_water_inj_m3": float(np.sum(fwir * dt_days)),
            "npv_disc": npv_disc,
            "step_cf_disc": step_cf,
        }


class BlackBoxWellEnsemble(_BaseWellEnsemble):
    """Pure black-box MLP ensemble predicting well curves strictly from controls & time."""

    def __init__(
        self,
        *,
        hidden_dims: Tuple[int, int] = (32, 16),
        n_members: int = 5,
        beta_pos: float = 5.0,
        p_min_bar: float = 1.0,
        l2_reg: float = 2e-3,
        huber_delta: float = 0.5,
        fluid_cons_weight: float = 0.0,
        max_iter: int = 250,
        seed: int = 202,
    ) -> None:
        super().__init__(
            is_residual=False,
            include_physics_outputs=False,
            hidden_dims=hidden_dims,
            n_members=n_members,
            beta_pos=beta_pos,
            p_min_bar=p_min_bar,
            l2_reg=l2_reg,
            huber_delta=huber_delta,
            fluid_cons_weight=fluid_cons_weight,
            max_iter=max_iter,
            seed=seed,
        )


class HybridResidualEnsemble(_BaseWellEnsemble):
    """Differentiable Hybrid GPSNet + Residual MLP ensemble with exact adjoint chaining."""

    def __init__(
        self,
        *,
        hidden_dims: Tuple[int, int] = (32, 16),
        n_members: int = 5,
        beta_pos: float = 5.0,
        p_min_bar: float = 1.0,
        l2_reg: float = 5e-3,
        huber_delta: float = 0.5,
        fluid_cons_weight: float = 0.05,
        max_iter: int = 250,
        seed: int = 101,
    ) -> None:
        super().__init__(
            is_residual=True,
            include_physics_outputs=True,
            hidden_dims=hidden_dims,
            n_members=n_members,
            beta_pos=beta_pos,
            p_min_bar=p_min_bar,
            l2_reg=l2_reg,
            huber_delta=huber_delta,
            fluid_cons_weight=fluid_cons_weight,
            max_iter=max_iter,
            seed=seed,
        )

    def predict_with_state_partials(
        self,
        states: Sequence[State],
        schedule: Any,
        *,
        nc: int,
        oil_price: float = 126.0,
        water_prod_cost: float = 19.0,
        water_inj_cost: float = 6.0,
        discount_factor: float = 0.10,
        wcut_max: float = 0.85,
        early_window_days: float = 1800.0,
        ks_rho: float = 50.0,
        n_wct_blocks: int = 6,
        eps_flow: float = 1e-12,
    ) -> Dict[str, Any]:
        """Evaluate Hybrid NPV, KS-FWCT constraints, & exact Multi-RHS state partials."""
        if not self.members:
            raise RuntimeError("HybridResidualEnsemble must be fitted before calling predict_with_state_partials.")

        phys = WellTrajectoryData.from_states(states, schedule)
        fd = _extract_features_and_base(phys, include_physics_outputs=True)
        X = fd["X"]
        Yp = fd["Y_phys"]
        p_stat = fd["p_stat"]
        i_stat = fd["i_stat"]
        dt_days = fd["dt_days"]
        t_days = fd["t_days"]
        sl = fd["slices"]
        n_steps = int(dt_days.size)
        np_c = int(self.prod_indices.size)
        ni_c = int(self.inj_indices.size)
        nw = len(phys.well_names)

        # Forward pass across all ensemble members
        raws: List[np.ndarray] = []
        d_raw_dXs: List[np.ndarray] = []
        Y_hats: List[np.ndarray] = []
        d_pres: List[np.ndarray] = []
        for mlp in self.members:
            raw_m, J_m = mlp.forward_and_input_jacobian(X)
            Yh_m, dp_m = mlp.project_with_partials(Yp, raw_m, p_stat)
            raws.append(raw_m)
            d_raw_dXs.append(J_m)
            Y_hats.append(Yh_m)
            d_pres.append(dp_m)

        Y_mean = np.mean(np.stack(Y_hats, axis=0), axis=0)
        qO_hat = Y_mean[:, :np_c]
        qW_hat = Y_mean[:, np_c : 2 * np_c]
        bhp_hat = Y_mean[:, 2 * np_c :]

        fopr = np.sum(qO_hat, axis=1)
        fwpr = np.sum(qW_hat, axis=1)
        fwir = np.sum(fd["qinj_m3d"], axis=1)
        fliq = fopr + fwpr + float(eps_flow)
        fwct = fwpr / fliq

        disc = (
            (1.0 + float(discount_factor)) ** (-t_days / _DAYS_PER_YEAR)
            if discount_factor != 0.0
            else np.ones(n_steps, dtype=np.float64)
        )
        fac = dt_days * disc
        step_cf = fac * (
            float(oil_price) * fopr
            - float(water_prod_cost) * fwpr
            - float(water_inj_cost) * fwir
        )
        hybrid_npv = float(np.sum(step_cf))

        # Early-window KS constraints
        early_idx = [int(i) for i in np.flatnonzero(t_days <= float(early_window_days) + 1e-6)]
        if int(n_wct_blocks) > 0 and early_idx:
            nb = max(1, min(int(n_wct_blocks), len(early_idx)))
            ks_blocks = [
                [int(x) for x in arr]
                for arr in np.array_split(early_idx, nb)
                if arr.size > 0
            ]
        else:
            ks_blocks = []
        n_ks = len(ks_blocks)
        c_early = fwct[early_idx] - float(wcut_max) if early_idx else np.empty(0, dtype=np.float64)
        max_true_viol = float(np.max(c_early)) if c_early.size > 0 else -float(wcut_max)

        g_ks = np.zeros(n_ks, dtype=np.float64)
        m_rhs = 1 + n_ks

        # Per-objective partials wrt Y_mean (T, d_out, m_rhs) and qinj_m3d (T, n_inj, m_rhs)
        dJ_dYmean = np.zeros((n_steps, self.d_out, m_rhs), dtype=np.float64)
        dJ_dqinj_direct = np.zeros((n_steps, ni_c, m_rhs), dtype=np.float64)

        # Column 0: Hybrid NPV
        dJ_dYmean[:, :np_c, 0] = (fac * float(oil_price))[:, None]
        dJ_dYmean[:, np_c : 2 * np_c, 0] = (-fac * float(water_prod_cost))[:, None]
        dJ_dqinj_direct[:, :, 0] = (-fac * float(water_inj_cost))[:, None]

        # Columns 1 .. n_ks: Hybrid KS-FWCT constraints
        for b_i, grp in enumerate(ks_blocks):
            c_sub = fwct[grp] - float(wcut_max)
            g_ks[b_i] = ks_aggregate(c_sub, beta=float(ks_rho))
            w_sub = ks_weights(c_sub, beta=float(ks_rho))
            inv_fliq2 = 1.0 / (fliq[grp] * fliq[grp])
            d_wct_dqw = (fopr[grp] + float(eps_flow)) * inv_fliq2
            d_wct_dqo = -fwpr[grp] * inv_fliq2
            col = 1 + b_i
            dJ_dYmean[grp, np_c : 2 * np_c, col] = (w_sub * d_wct_dqw)[:, None]
            dJ_dYmean[grp, :np_c, col] = (w_sub * d_wct_dqo)[:, None]

        # Exact backpropagation through ensemble mean -> physical state variables [qWs, qOs, bhp]
        inv_M = 1.0 / float(self.n_members)
        dJ_dqo_phys = np.zeros((n_steps, np_c, m_rhs), dtype=np.float64)
        dJ_dqw_phys = np.zeros((n_steps, np_c, m_rhs), dtype=np.float64)
        dJ_dbhp_phys = np.zeros((n_steps, ni_c, m_rhs), dtype=np.float64)
        dJ_dqinj_cum_inst = np.zeros((n_steps, ni_c, m_rhs), dtype=np.float64)
        dJ_dqo_cum_inst = np.zeros((n_steps, np_c, m_rhs), dtype=np.float64)
        dJ_dqw_cum_inst = np.zeros((n_steps, np_c, m_rhs), dtype=np.float64)

        for dp_m, J_m in zip(d_pres, d_raw_dXs):
            # dJ_dpre: (T, d_out, m_rhs)
            dJ_dpre = inv_M * dJ_dYmean * dp_m[:, :, None]
            dJ_dqo_phys += dJ_dpre[:, :np_c, :]
            dJ_dqw_phys += dJ_dpre[:, np_c : 2 * np_c, :]
            dJ_dbhp_phys += dJ_dpre[:, 2 * np_c :, :]

            # dJ_dX_m: (T, d_in, m_rhs) = einsum("tor,toi->tir", dJ_dpre, J_m)
            dJ_dX_m = np.einsum("tor,toi->tir", dJ_dpre, J_m)
            dJ_dqo_phys += dJ_dX_m[:, sl["qo"], :]
            dJ_dqw_phys += dJ_dX_m[:, sl["qw"], :]
            dJ_dbhp_phys += dJ_dX_m[:, sl["bhp"], :]
            dJ_dqinj_direct += dJ_dX_m[:, sl["qinj"], :]
            dJ_dqinj_cum_inst += dJ_dX_m[:, sl["cinj"], :]
            dJ_dqo_cum_inst += dJ_dX_m[:, sl["coil"], :]
            dJ_dqw_cum_inst += dJ_dX_m[:, sl["cwat"], :]

        # Reverse cumulative sum across timesteps for cumulative features
        dJ_dqo_phys += dt_days[:, None, None] * _rev_cumsum(dJ_dqo_cum_inst)
        dJ_dqw_phys += dt_days[:, None, None] * _rev_cumsum(dJ_dqw_cum_inst)
        dJ_dqinj_total = dJ_dqinj_direct + dt_days[:, None, None] * _rev_cumsum(dJ_dqinj_cum_inst)

        # Pack into step RHS matrices matching FastOilWaterAdapter state ordering [p, sW, qWs, qOs, bhp]
        rhs_per_step = np.zeros((n_steps, 2 * int(nc) + 3 * nw, m_rhs), dtype=np.float64)
        off_qw = 2 * int(nc)
        off_qo = 2 * int(nc) + nw
        off_bhp = 2 * int(nc) + 2 * nw

        for loc_p, w_idx in enumerate(self.prod_indices):
            act = p_stat[:, loc_p : loc_p + 1]
            rhs_per_step[:, off_qw + int(w_idx), :] = -day * act * dJ_dqw_phys[:, loc_p, :]
            rhs_per_step[:, off_qo + int(w_idx), :] = -day * act * dJ_dqo_phys[:, loc_p, :]

        for loc_i, w_idx in enumerate(self.inj_indices):
            act_i = i_stat[:, loc_i : loc_i + 1]
            rhs_per_step[:, off_qw + int(w_idx), :] = day * act_i * dJ_dqinj_total[:, loc_i, :]
            rhs_per_step[:, off_bhp + int(w_idx), :] = (1.0 / barsa) * dJ_dbhp_phys[:, loc_i, :]

        return {
            "hybrid_npv_disc": hybrid_npv,
            "step_cf_disc": step_cf,
            "g_ks": g_ks,
            "c_early": c_early,
            "max_true_viol": max_true_viol,
            "max_fwct_early": float(np.max(fwct[early_idx])) if early_idx else 0.0,
            "FOPR": fopr,
            "FWPR": fwpr,
            "FWCT": fwct,
            "FWIR": fwir,
            "qO_prod_m3d": qO_hat,
            "qW_prod_m3d": qW_hat,
            "bhp_inj_bar": bhp_hat,
            "cum_oil_m3": float(np.sum(fopr * dt_days)),
            "cum_water_prod_m3": float(np.sum(fwpr * dt_days)),
            "cum_water_inj_m3": float(np.sum(fwir * dt_days)),
            "rhs_per_step": rhs_per_step,
        }


def make_hybrid_adjoint_ks_eval(
    model: Any,
    state0: State,
    spec: InjectorRateControlSpec,
    hybrid_ensemble: HybridResidualEnsemble,
    *,
    oil_price: float = 126.0,
    water_prod_cost: float = 19.0,
    water_inj_cost: float = 6.0,
    discount_factor: float = 0.10,
    wcut_max: float = 0.85,
    early_window_days: float = 1800.0,
    ks_rho: float = 50.0,
    n_wct_blocks: int = 6,
    control_logic_factory: Optional[Callable[[], Any]] = None,
    adapter: Optional[FastOilWaterAdapter] = None,
) -> Callable[[np.ndarray], Dict[str, Any]]:
    """Build evaluation callback returning Hybrid NPV, Hybrid KS-FWCT, & exact adjoint grads."""
    adp = FastOilWaterAdapter(model) if adapter is None else adapter
    nc = adp.nc
    t_days = np.cumsum(spec.dts) / day
    early_idx = [int(i) for i in np.flatnonzero(t_days <= float(early_window_days) + 1e-6)]
    n_ks = (
        max(1, min(int(n_wct_blocks), len(early_idx)))
        if int(n_wct_blocks) > 0 and early_idx
        else 0
    )

    def _eval(u_vec: np.ndarray) -> Dict[str, Any]:
        u_c = np.clip(np.asarray(u_vec, dtype=np.float64).ravel(), 0.0, 1.0)
        sched = spec.schedule_from_u(u_c)
        c_logic = None if control_logic_factory is None else control_logic_factory()

        _, states, rep = fast_simulate_schedule_ad(
            state0, model, sched, adapter=adp, control_logic=c_logic
        )
        eff_sched = rep["EffectiveSchedule"]

        if bool(rep["Failure"]) or len(states) != spec.n_steps:
            return {
                "obj": -1e12,
                "grad_obj": np.zeros(spec.dim, dtype=np.float64),
                "g_ks": np.full(n_ks, 1.0, dtype=np.float64),
                "J_ks": np.zeros((n_ks, spec.dim), dtype=np.float64),
                "c_true": np.full(len(early_idx), 1.0, dtype=np.float64),
                "max_true_viol": 1.0,
                "failed": True,
            }

        hyb = hybrid_ensemble.predict_with_state_partials(
            states,
            eff_sched,
            nc=nc,
            oil_price=oil_price,
            water_prod_cost=water_prod_cost,
            water_inj_cost=water_inj_cost,
            discount_factor=discount_factor,
            wcut_max=wcut_max,
            early_window_days=early_window_days,
            ks_rho=ks_rho,
            n_wct_blocks=n_wct_blocks,
        )
        rhs_all = hyb["rhs_per_step"]
        adj = fast_adjoint_multi_rhs(
            state0,
            states,
            model,
            eff_sched,
            lambda step, _st, _dt, _w: rhs_all[int(step)],
            adapter=adp,
        )
        grad_u = spec.grad_u_from_per_step_rate(adj["per_step_rate"])
        return {
            "obj": float(hyb["hybrid_npv_disc"]),
            "grad_obj": grad_u[:, 0].copy(),
            "g_ks": hyb["g_ks"],
            "J_ks": grad_u[:, 1 : 1 + n_ks].T.copy(),
            "c_true": hyb["c_early"],
            "max_true_viol": float(hyb["max_true_viol"]),
            "failed": False,
            "hybrid": hyb,
            "states": states,
            "schedule": eff_sched,
        }

    return _eval


def optimize_hybrid_controls(
    model: Any,
    state0: State,
    spec: InjectorRateControlSpec,
    hybrid_ensemble: HybridResidualEnsemble,
    *,
    oil_price: float = 126.0,
    water_prod_cost: float = 19.0,
    water_inj_cost: float = 6.0,
    discount_factor: float = 0.10,
    wcut_max: float = 0.85,
    early_window_days: float = 1800.0,
    ks_rho: float = 50.0,
    n_wct_blocks: int = 6,
    max_iter: int = 35,
    ftol: float = 1e-5,
    obj_scale: float = 1e7,
    viol_tol: float = 1e-3,
    u0: Optional[ArrayLike] = None,
    control_logic_factory: Optional[Callable[[], Any]] = None,
    adapter: Optional[FastOilWaterAdapter] = None,
    verbose: bool = False,
) -> Dict[str, Any]:
    """Optimize injector rates under Hybrid GPSNet surrogate via Multi-RHS KS-SLSQP."""
    u_init = (
        spec.u_from_schedule(spec.template_schedule)
        if u0 is None
        else np.clip(np.asarray(u0, dtype=np.float64).ravel(), 0.0, 1.0)
    )
    _, lin_ineq = spec.linear_constraints()
    eval_fn = make_hybrid_adjoint_ks_eval(
        model,
        state0,
        spec,
        hybrid_ensemble,
        oil_price=oil_price,
        water_prod_cost=water_prod_cost,
        water_inj_cost=water_inj_cost,
        discount_factor=discount_factor,
        wcut_max=wcut_max,
        early_window_days=early_window_days,
        ks_rho=ks_rho,
        n_wct_blocks=n_wct_blocks,
        control_logic_factory=control_logic_factory,
        adapter=adapter,
    )
    slsqp_res = solve_ks_slsqp(
        u_init,
        eval_fn,
        lin_ineq=lin_ineq,
        max_it=int(max_iter),
        ftol=float(ftol),
        obj_scale=float(obj_scale),
        viol_tol=float(viol_tol),
        verbose=verbose,
    )
    u_opt = np.asarray(slsqp_res["u_opt"], dtype=np.float64).ravel()
    ev_opt = eval_fn(u_opt)
    return {
        "u_opt": u_opt,
        "rates_m3d": spec.rates_from_u(u_opt) * day,
        "hybrid_npv_disc": float(ev_opt["obj"]),
        "max_fwct_early": float(ev_opt["hybrid"]["max_fwct_early"]),
        "feasible": bool(slsqp_res["feasible"]),
        "n_evals": int(slsqp_res["n_evals"]),
        "n_iters": int(slsqp_res["n_iters"]),
        "wall_time_s": float(slsqp_res["wall_time_s"]),
        "hybrid": ev_opt["hybrid"],
        "states": ev_opt["states"],
        "schedule": ev_opt["schedule"],
        "slsqp_result": slsqp_res,
    }


__all__ = [
    "WellTrajectoryData",
    "SmoothResidualMLP",
    "BlackBoxWellEnsemble",
    "HybridResidualEnsemble",
    "make_hybrid_adjoint_ks_eval",
    "optimize_hybrid_controls",
]
