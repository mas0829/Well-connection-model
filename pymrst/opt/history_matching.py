"""Robust history-matching objectives, missing-data masking, water-cut matching, and Tikhonov priors.

Supports dirty field data with per-well / per-timestep / per-quantity ``NaN``
masking, direct water-cut (``fw``) matching with exact shut-in/zero-flow
protection, $C^1$ piecewise Huber robust loss, and quadratic Tikhonov prior
regularization in scaled optimization coordinates.

Fully compatible with both :func:`pymrst.opt.fast_oilwater.fast_adjoint_multi_rhs`
(via :meth:`RobustHistoryMatchObjective.step_partials`) and
:func:`pymrst.ad.adjoint.evaluate_match` / :func:`pymrst.ad.adjoint.compute_sensitivities_adjoint_ad`
(via :meth:`RobustHistoryMatchObjective.__call__`).
"""

from __future__ import annotations

from dataclasses import dataclass
import csv
import io as _io
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.sparse import csc_matrix

from pymrst.ad.adi import ADI
from pymrst.ad.solver import Schedule
from pymrst.core.state import State, WellSol
from pymrst.units import barsa, day, psia, stb

ArrayLike = Any
_CHANNELS = ("qWs", "qOs", "bhp", "fw")


def _extract_well_sols(item: Any) -> List[WellSol]:
    """Accept either a ``State`` or a sequence of ``WellSol`` entries."""
    if isinstance(item, State):
        return list(item.well_sol)
    return list(item)


def _derive_fw_array(
    qWs: np.ndarray,
    qOs: np.ndarray,
    status: np.ndarray,
    signs: np.ndarray,
    *,
    q_min_flow: float = 1e-10,
) -> np.ndarray:
    """Derive water-cut ``fw = qw+ / (qw+ + qo+)`` for flowing active producers."""
    n_steps, nw = qWs.shape
    fw = np.full((n_steps, nw), np.nan, dtype=np.float64)
    q_min = float(q_min_flow)
    prod = signs < 0
    if not np.any(prod):
        return fw

    valid = status & prod[None, :] & np.isfinite(qWs) & np.isfinite(qOs)
    qw_pos = np.where(valid & (qWs < 0.0), -qWs, 0.0)
    qo_pos = np.where(valid & (qOs < 0.0), -qOs, 0.0)
    q_liq = qw_pos + qo_pos
    active = valid & (q_liq > q_min)
    if np.any(active):
        fw[active] = qw_pos[active] / q_liq[active]
    return fw


def _normalize_optional_mask(
    mask: Optional[ArrayLike], n_steps: int, nw: int, name: str
) -> Optional[np.ndarray]:
    """Validate and convert an optional boolean mask to shape ``(n_steps, nw)``."""
    if mask is None:
        return None
    arr = np.asarray(mask, dtype=bool)
    if arr.ndim == 1 and arr.size == nw:
        return np.broadcast_to(arr.reshape(1, nw), (n_steps, nw)).copy()
    if arr.shape != (n_steps, nw):
        raise ValueError(
            f"{name} must have shape ({n_steps}, {nw}) or ({nw},), got {arr.shape}."
        )
    return arr.copy()


@dataclass
class ObservedWellData:
    """Container for observed dynamic well trajectories with explicit masking.

    All rate/pressure/water-cut arrays have shape ``(n_steps, nw)`` where
    ``np.nan`` denotes a missing measurement for that ``(step, well, channel)``.
    """

    qWs: np.ndarray
    qOs: np.ndarray
    bhp: np.ndarray
    fw: np.ndarray
    status: np.ndarray
    signs: np.ndarray
    well_names: List[str]
    mask_qWs: Optional[np.ndarray] = None
    mask_qOs: Optional[np.ndarray] = None
    mask_bhp: Optional[np.ndarray] = None
    mask_fw: Optional[np.ndarray] = None

    def __post_init__(self) -> None:
        self.qWs = np.asarray(self.qWs, dtype=np.float64)
        self.qOs = np.asarray(self.qOs, dtype=np.float64)
        self.bhp = np.asarray(self.bhp, dtype=np.float64)
        self.fw = np.asarray(self.fw, dtype=np.float64)
        self.status = np.asarray(self.status, dtype=bool)
        self.signs = np.asarray(self.signs, dtype=np.intp).ravel()
        self.well_names = [str(w) for w in self.well_names]

        if self.qWs.ndim != 2:
            raise ValueError(f"Expected 2D (n_steps, nw) arrays, got shape {self.qWs.shape}.")
        n_steps, nw = self.qWs.shape
        for name, arr in (
            ("qOs", self.qOs),
            ("bhp", self.bhp),
            ("fw", self.fw),
            ("status", self.status),
        ):
            if arr.shape != (n_steps, nw):
                raise ValueError(
                    f"{name} shape {arr.shape} must match qWs shape {(n_steps, nw)}."
                )
        if self.signs.shape != (nw,):
            raise ValueError(f"signs shape {self.signs.shape} must be ({nw},).")
        if len(self.well_names) != nw:
            raise ValueError(
                f"well_names length {len(self.well_names)} must equal nw={nw}."
            )

        self.mask_qWs = _normalize_optional_mask(self.mask_qWs, n_steps, nw, "mask_qWs")
        self.mask_qOs = _normalize_optional_mask(self.mask_qOs, n_steps, nw, "mask_qOs")
        self.mask_bhp = _normalize_optional_mask(self.mask_bhp, n_steps, nw, "mask_bhp")
        self.mask_fw = _normalize_optional_mask(self.mask_fw, n_steps, nw, "mask_fw")

    @property
    def n_steps(self) -> int:
        return int(self.qWs.shape[0])

    @property
    def nw(self) -> int:
        return int(self.qWs.shape[1])

    @classmethod
    def from_states(
        cls,
        observed: Sequence[Any],
        *,
        q_min_flow: float = 1e-10,
        derive_fw: bool = True,
    ) -> "ObservedWellData":
        """Construct ``ObservedWellData`` from ``Sequence[State]`` or ``Sequence[Sequence[WellSol]]``."""
        obs_list = list(observed)
        n_steps = len(obs_list)
        if n_steps == 0:
            raise ValueError("observed sequence must not be empty.")

        first_sols = _extract_well_sols(obs_list[0])
        nw = len(first_sols)
        qWs = np.zeros((n_steps, nw), dtype=np.float64)
        qOs = np.zeros((n_steps, nw), dtype=np.float64)
        bhp = np.zeros((n_steps, nw), dtype=np.float64)
        status = np.zeros((n_steps, nw), dtype=bool)
        signs = np.array([int(ws.sign) for ws in first_sols], dtype=np.intp)
        well_names = [str(ws.name) if ws.name else f"W{k}" for k, ws in enumerate(first_sols)]

        for t, item in enumerate(obs_list):
            sols = _extract_well_sols(item)
            if len(sols) != nw:
                raise ValueError(
                    f"Inconsistent well count at step {t}: expected {nw}, got {len(sols)}."
                )
            for k, ws in enumerate(sols):
                qWs[t, k] = float(ws.qWs)
                qOs[t, k] = float(ws.qOs)
                bhp[t, k] = float(ws.pressure)
                status[t, k] = bool(ws.status)
                if signs[k] == 0 and int(ws.sign) != 0:
                    signs[k] = int(ws.sign)

        if derive_fw:
            fw = _derive_fw_array(qWs, qOs, status, signs, q_min_flow=q_min_flow)
        else:
            fw = np.full((n_steps, nw), np.nan, dtype=np.float64)

        return cls(
            qWs=qWs,
            qOs=qOs,
            bhp=bhp,
            fw=fw,
            status=status,
            signs=signs,
            well_names=well_names,
        )

    @classmethod
    def from_arrays(
        cls,
        qWs: ArrayLike,
        qOs: ArrayLike,
        bhp: ArrayLike,
        fw: Optional[ArrayLike] = None,
        well_status: Optional[ArrayLike] = None,
        well_signs: Optional[ArrayLike] = None,
        well_names: Optional[Sequence[str]] = None,
        *,
        mask_qWs: Optional[ArrayLike] = None,
        mask_qOs: Optional[ArrayLike] = None,
        mask_bhp: Optional[ArrayLike] = None,
        mask_fw: Optional[ArrayLike] = None,
        q_min_flow: float = 1e-10,
        derive_fw: bool = True,
    ) -> "ObservedWellData":
        """Construct ``ObservedWellData`` directly from ``(n_steps, nw)`` arrays."""
        qws_arr = np.asarray(qWs, dtype=np.float64)
        qos_arr = np.asarray(qOs, dtype=np.float64)
        bhp_arr = np.asarray(bhp, dtype=np.float64)
        if qws_arr.ndim != 2:
            raise ValueError(f"Expected 2D arrays of shape (n_steps, nw), got {qws_arr.shape}.")
        n_steps, nw = qws_arr.shape

        if well_status is None:
            status_arr = np.ones((n_steps, nw), dtype=bool)
        else:
            st_raw = np.asarray(well_status, dtype=bool)
            if st_raw.ndim == 1 and st_raw.size == nw:
                status_arr = np.broadcast_to(st_raw.reshape(1, nw), (n_steps, nw)).copy()
            elif st_raw.shape == (n_steps, nw):
                status_arr = st_raw.copy()
            else:
                raise ValueError(
                    f"well_status must have shape ({n_steps}, {nw}) or ({nw},), got {st_raw.shape}."
                )

        if well_signs is None:
            signs_arr = np.full(nw, -1, dtype=np.intp)
            for k in range(nw):
                qw_col = qws_arr[:, k]
                qo_col = qos_arr[:, k]
                fin_w = qw_col[np.isfinite(qw_col)]
                fin_o = qo_col[np.isfinite(qo_col)]
                has_pos_w = bool(np.any(fin_w > 0.0))
                has_neg_w = bool(np.any(fin_w < -1e-15))
                has_neg_o = bool(np.any(fin_o < -1e-15))
                if has_pos_w and not has_neg_w and not has_neg_o:
                    signs_arr[k] = 1
        else:
            signs_arr = np.asarray(well_signs, dtype=np.intp).ravel()

        if well_names is None:
            names_list = [f"W{k}" for k in range(nw)]
        else:
            names_list = [str(n) for n in well_names]

        if fw is None:
            if derive_fw:
                fw_arr = _derive_fw_array(
                    qws_arr, qos_arr, status_arr, signs_arr, q_min_flow=q_min_flow
                )
            else:
                fw_arr = np.full((n_steps, nw), np.nan, dtype=np.float64)
        else:
            fw_arr = np.asarray(fw, dtype=np.float64)

        return cls(
            qWs=qws_arr.copy(),
            qOs=qos_arr.copy(),
            bhp=bhp_arr.copy(),
            fw=fw_arr.copy(),
            status=status_arr,
            signs=signs_arr,
            well_names=names_list,
            mask_qWs=mask_qWs,
            mask_qOs=mask_qOs,
            mask_bhp=mask_bhp,
            mask_fw=mask_fw,
        )


def _resolve_channel_weights(
    channel_weights: Optional[Dict[str, float]]
) -> Dict[str, float]:
    out = {ch: 1.0 for ch in _CHANNELS}
    if channel_weights is None:
        return out
    for k, v in channel_weights.items():
        if k not in out:
            raise ValueError(
                f"Unknown channel {k!r} in channel_weights; expected subset of {_CHANNELS}."
            )
        vf = float(v)
        if not np.isfinite(vf) or vf < 0.0:
            raise ValueError(f"channel_weights[{k!r}] must be finite and >= 0, got {v}.")
        out[k] = vf
    return out


def _resolve_huber_delta(
    huber_delta: Union[float, Dict[str, float]]
) -> Dict[str, float]:
    if isinstance(huber_delta, dict):
        out = {ch: 1.0 for ch in _CHANNELS}
        for k, v in huber_delta.items():
            if k not in out:
                raise ValueError(
                    f"Unknown channel {k!r} in huber_delta; expected subset of {_CHANNELS}."
                )
            vf = float(v)
            if not np.isfinite(vf) or vf <= 0.0:
                raise ValueError(f"huber_delta[{k!r}] must be finite and > 0, got {v}.")
            out[k] = vf
        return out
    df = float(huber_delta)
    if not np.isfinite(df) or df <= 0.0:
        raise ValueError(f"huber_delta must be finite and > 0, got {huber_delta}.")
    return {ch: df for ch in _CHANNELS}


class RobustHistoryMatchObjective:
    """Robust history-matching objective with ``NaN`` masking, ``fw``, and Huber loss.

    Supports exact discrete adjoint evaluation via both:
    - :meth:`step_partials` returning a 1D ``(2*nc + 3*nw,)`` vector for
      :func:`pymrst.opt.fast_oilwater.fast_adjoint_multi_rhs`.
    - :meth:`__call__` returning ``[floats]`` or ``[ADI]`` compatible with
      :func:`pymrst.ad.adjoint.evaluate_match` and
      :func:`pymrst.ad.adjoint.compute_sensitivities_adjoint_ad`.
    """

    def __init__(
        self,
        observed: Optional[Union[ObservedWellData, Sequence[Any]]] = None,
        water_rate_weight: Optional[float] = None,
        oil_rate_weight: Optional[float] = None,
        bhp_weight: Optional[float] = None,
        fw_weight: float = 0.0,
        channel_weights: Optional[Dict[str, float]] = None,
        loss_type: str = "huber",
        huber_delta: Union[float, Dict[str, float]] = 1.0,
        normalization: str = "valid_time_weighted",
        match_only_producers: bool = False,
        q_min_flow: float = 1e-10,
        eps_flow: float = 1e-12,
        require_open_for_rates: bool = False,
        fw_well_mask: Optional[ArrayLike] = None,
    ) -> None:
        self.loss_type = str(loss_type).lower()
        if self.loss_type not in ("huber", "l2"):
            raise ValueError(f"Unsupported loss_type {loss_type!r}; expected 'huber' or 'l2'.")

        self.normalization = str(normalization).lower()
        if self.normalization not in ("valid_time_weighted", "match_observed_ow"):
            raise ValueError(
                f"Unsupported normalization {normalization!r}; "
                "expected 'valid_time_weighted' or 'match_observed_ow'."
            )

        self.water_rate_weight = (
            None if water_rate_weight is None else float(water_rate_weight)
        )
        self.oil_rate_weight = (
            None if oil_rate_weight is None else float(oil_rate_weight)
        )
        self.bhp_weight = None if bhp_weight is None else float(bhp_weight)
        self.fw_weight = float(fw_weight)
        self.channel_weights = _resolve_channel_weights(channel_weights)
        self.huber_delta = _resolve_huber_delta(huber_delta)
        self.match_only_producers = bool(match_only_producers)
        self.q_min_flow = float(q_min_flow)
        self.eps_flow = float(eps_flow)
        self.require_open_for_rates = bool(require_open_for_rates)
        self.fw_well_mask = (
            None
            if fw_well_mask is None
            else np.asarray(fw_well_mask, dtype=bool).ravel().copy()
        )

        self.observed: Optional[ObservedWellData]
        if observed is None:
            self.observed = None
            self._cached_meta: Optional[Dict[str, Any]] = None
        else:
            if isinstance(observed, ObservedWellData):
                self.observed = observed
            else:
                self.observed = ObservedWellData.from_states(
                    observed, q_min_flow=self.q_min_flow, derive_fw=True
                )
            self._cached_meta = self._build_obs_meta(self.observed)

    def _build_obs_meta(self, obs: ObservedWellData) -> Dict[str, Any]:
        nw = obs.nw
        match_cases = (
            (obs.signs < 0)
            if self.match_only_producers
            else np.ones(nw, dtype=bool)
        )
        if self.fw_well_mask is not None:
            if self.fw_well_mask.shape != (nw,):
                raise ValueError(
                    f"fw_well_mask length {self.fw_well_mask.size} must equal nw={nw}."
                )
            fw_wells = self.fw_well_mask
        else:
            fw_wells = obs.signs < 0

        base_qw = obs.status & np.isfinite(obs.qWs)
        if obs.mask_qWs is not None:
            base_qw = base_qw & obs.mask_qWs

        base_qo = obs.status & np.isfinite(obs.qOs)
        if obs.mask_qOs is not None:
            base_qo = base_qo & obs.mask_qOs

        base_bhp = obs.status & np.isfinite(obs.bhp)
        if obs.mask_bhp is not None:
            base_bhp = base_bhp & obs.mask_bhp

        base_fw = obs.status & np.isfinite(obs.fw)
        if obs.mask_fw is not None:
            base_fw = base_fw & obs.mask_fw

        obs_valid_qw = base_qw & match_cases[None, :]
        obs_valid_qo = base_qo & match_cases[None, :]
        obs_valid_bhp = base_bhp & match_cases[None, :]
        obs_valid_fw = base_fw & match_cases[None, :] & fw_wells[None, :]

        # Global auto-weights for "valid_time_weighted"
        sum_qw = float(np.sum(np.abs(obs.qWs[obs_valid_qw]))) if np.any(obs_valid_qw) else 0.0
        sum_qo = float(np.sum(np.abs(obs.qOs[obs_valid_qo]))) if np.any(obs_valid_qo) else 0.0
        rw = sum_qw + sum_qo

        ww_global = (
            (0.0 if sum_qw == 0.0 else 1.0 / rw)
            if self.water_rate_weight is None
            else self.water_rate_weight
        )
        wo_global = (
            (0.0 if sum_qo == 0.0 else 1.0 / rw)
            if self.oil_rate_weight is None
            else self.oil_rate_weight
        )
        if self.bhp_weight is None:
            if np.any(obs_valid_bhp):
                p_vals = obs.bhp[obs_valid_bhp]
                dp = float(np.max(p_vals) - np.min(p_vals))
                wp_global = 0.0 if dp <= 0.0 else 1.0 / dp
            else:
                wp_global = 0.0
        else:
            wp_global = self.bhp_weight

        return {
            "match_cases": match_cases,
            "base_qw": base_qw,
            "base_qo": base_qo,
            "base_bhp": base_bhp,
            "obs_valid_qw": obs_valid_qw,
            "obs_valid_qo": obs_valid_qo,
            "obs_valid_bhp": obs_valid_bhp,
            "obs_valid_fw": obs_valid_fw,
            "ww_global": float(ww_global),
            "wo_global": float(wo_global),
            "wp_global": float(wp_global),
        }

    def _loss_and_deriv(
        self, r: np.ndarray, delta: float
    ) -> Tuple[np.ndarray, np.ndarray]:
        if self.loss_type == "l2":
            return r * r, 2.0 * r
        abs_r = np.abs(r)
        quad = abs_r <= delta
        val = np.where(quad, r * r, 2.0 * delta * abs_r - delta * delta)
        der = np.where(quad, 2.0 * r, 2.0 * delta * np.sign(r))
        return val, der

    def _step_scales_and_weights(
        self,
        obs: ObservedWellData,
        meta: Dict[str, Any],
        dts: np.ndarray,
        step: int,
        denom_cache: Optional[Dict[str, float]] = None,
    ) -> Tuple[float, float, float, float, float, float, float, float]:
        dt_s = float(dts[step])
        alpha_qw = self.channel_weights["qWs"]
        alpha_qo = self.channel_weights["qOs"]
        alpha_bhp = self.channel_weights["bhp"]
        alpha_fw = self.channel_weights["fw"]

        if self.normalization == "valid_time_weighted":
            if denom_cache is None:
                d_qw = float(np.sum(dts[:, None] * meta["obs_valid_qw"]))
                d_qo = float(np.sum(dts[:, None] * meta["obs_valid_qo"]))
                d_bhp = float(np.sum(dts[:, None] * meta["obs_valid_bhp"]))
                d_fw = float(np.sum(dts[:, None] * meta["obs_valid_fw"]))
            else:
                d_qw = denom_cache["qWs"]
                d_qo = denom_cache["qOs"]
                d_bhp = denom_cache["bhp"]
                d_fw = denom_cache["fw"]

            fac_qw = (alpha_qw * dt_s / d_qw) if d_qw > 0.0 else 0.0
            fac_qo = (alpha_qo * dt_s / d_qo) if d_qo > 0.0 else 0.0
            fac_bhp = (alpha_bhp * dt_s / d_bhp) if d_bhp > 0.0 else 0.0
            fac_fw = (alpha_fw * dt_s / d_fw) if d_fw > 0.0 else 0.0

            return (
                fac_qw,
                fac_qo,
                fac_bhp,
                fac_fw,
                meta["ww_global"],
                meta["wo_global"],
                meta["wp_global"],
                self.fw_weight,
            )

        # "match_observed_ow" normalization
        tot_time = float(np.sum(dts))
        n_match = max(int(np.count_nonzero(meta["match_cases"])), 1)
        base_fac = (dt_s / (tot_time * n_match)) if tot_time > 0.0 else 0.0

        fac_qw = alpha_qw * base_fac
        fac_qo = alpha_qo * base_fac
        fac_bhp = alpha_bhp * base_fac
        fac_fw = alpha_fw * base_fac

        # Match per-step _get_match_weights on finite active entries
        if (
            self.water_rate_weight is None
            or self.oil_rate_weight is None
            or self.bhp_weight is None
        ):
            m_qw_s = meta["base_qw"][step]
            m_qo_s = meta["base_qo"][step]
            m_bhp_s = meta["base_bhp"][step]
            sum_qw_s = float(np.sum(np.abs(obs.qWs[step, m_qw_s]))) if np.any(m_qw_s) else 0.0
            sum_qo_s = float(np.sum(np.abs(obs.qOs[step, m_qo_s]))) if np.any(m_qo_s) else 0.0
            rw_s = sum_qw_s + sum_qo_s

            ww = (
                (0.0 if sum_qw_s == 0.0 else 1.0 / rw_s)
                if self.water_rate_weight is None
                else self.water_rate_weight
            )
            wo = (
                (0.0 if sum_qo_s == 0.0 else 1.0 / rw_s)
                if self.oil_rate_weight is None
                else self.oil_rate_weight
            )
            if self.bhp_weight is None:
                if np.any(m_bhp_s):
                    p_s = obs.bhp[step, m_bhp_s]
                    dp_s = float(np.max(p_s) - np.min(p_s))
                    wp = 0.0 if dp_s == 0.0 else 1.0 / dp_s
                else:
                    wp = 0.0
            else:
                wp = self.bhp_weight
        else:
            ww = self.water_rate_weight
            wo = self.oil_rate_weight
            wp = self.bhp_weight

        return fac_qw, fac_qo, fac_bhp, fac_fw, ww, wo, wp, self.fw_weight

    def _compute_denom_cache(
        self, meta: Dict[str, Any], dts: np.ndarray
    ) -> Optional[Dict[str, float]]:
        if self.normalization != "valid_time_weighted":
            return None
        return {
            "qWs": float(np.sum(dts[:, None] * meta["obs_valid_qw"])),
            "qOs": float(np.sum(dts[:, None] * meta["obs_valid_qo"])),
            "bhp": float(np.sum(dts[:, None] * meta["obs_valid_bhp"])),
            "fw": float(np.sum(dts[:, None] * meta["obs_valid_fw"])),
        }

    def _eval_step(
        self,
        obs: ObservedWellData,
        meta: Dict[str, Any],
        step: int,
        cur_state: State,
        dts: np.ndarray,
        *,
        compute_partials: bool = False,
        denom_cache: Optional[Dict[str, float]] = None,
    ) -> Tuple[
        float,
        Tuple[float, float, float, float],
        Tuple[int, int, int, int],
        Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]],
    ]:
        nw = obs.nw
        if len(cur_state.well_sol) != nw:
            raise ValueError(
                f"Expected {nw} wells in state.well_sol at step {step}, "
                f"got {len(cur_state.well_sol)}."
            )

        sim_status = np.array([bool(ws.status) for ws in cur_state.well_sol], dtype=bool)
        qWs_sim = np.array([float(ws.qWs) for ws in cur_state.well_sol], dtype=np.float64)
        qOs_sim = np.array([float(ws.qOs) for ws in cur_state.well_sol], dtype=np.float64)
        bhp_sim = np.array([float(ws.pressure) for ws in cur_state.well_sol], dtype=np.float64)

        (
            fac_qw,
            fac_qo,
            fac_bhp,
            fac_fw,
            ww,
            wo,
            wp,
            w_fw,
        ) = self._step_scales_and_weights(obs, meta, dts, step, denom_cache=denom_cache)

        d_qw = np.zeros(nw, dtype=np.float64) if compute_partials else None
        d_qo = np.zeros(nw, dtype=np.float64) if compute_partials else None
        d_bhp = np.zeros(nw, dtype=np.float64) if compute_partials else None

        # 1. Water rate (qWs)
        active_qw = (
            (meta["obs_valid_qw"][step] & sim_status)
            if self.require_open_for_rates
            else meta["obs_valid_qw"][step]
        )
        cnt_qw = int(np.count_nonzero(active_qw))
        loss_qw = 0.0
        if cnt_qw > 0 and fac_qw != 0.0 and ww != 0.0:
            q_eff = np.where(sim_status, qWs_sim, 0.0)
            obs_eff = np.where(active_qw, obs.qWs[step], 0.0)
            r_qw = ww * (q_eff - obs_eff)
            l_val, l_der = self._loss_and_deriv(r_qw, self.huber_delta["qWs"])
            loss_qw = fac_qw * float(np.sum(np.where(active_qw, l_val, 0.0)))
            if compute_partials and d_qw is not None:
                d_qw += np.where(active_qw & sim_status, fac_qw * l_der * ww, 0.0)

        # 2. Oil rate (qOs)
        active_qo = (
            (meta["obs_valid_qo"][step] & sim_status)
            if self.require_open_for_rates
            else meta["obs_valid_qo"][step]
        )
        cnt_qo = int(np.count_nonzero(active_qo))
        loss_qo = 0.0
        if cnt_qo > 0 and fac_qo != 0.0 and wo != 0.0:
            q_eff = np.where(sim_status, qOs_sim, 0.0)
            obs_eff = np.where(active_qo, obs.qOs[step], 0.0)
            r_qo = wo * (q_eff - obs_eff)
            l_val, l_der = self._loss_and_deriv(r_qo, self.huber_delta["qOs"])
            loss_qo = fac_qo * float(np.sum(np.where(active_qo, l_val, 0.0)))
            if compute_partials and d_qo is not None:
                d_qo += np.where(active_qo & sim_status, fac_qo * l_der * wo, 0.0)

        # 3. Bottom-hole pressure (bhp) - shut-in dummy BHP values are never matched
        active_bhp = meta["obs_valid_bhp"][step] & sim_status
        cnt_bhp = int(np.count_nonzero(active_bhp))
        loss_bhp = 0.0
        if cnt_bhp > 0 and fac_bhp != 0.0 and wp != 0.0:
            obs_eff = np.where(active_bhp, obs.bhp[step], 0.0)
            r_bhp = wp * (bhp_sim - obs_eff)
            l_val, l_der = self._loss_and_deriv(r_bhp, self.huber_delta["bhp"])
            loss_bhp = fac_bhp * float(np.sum(np.where(active_bhp, l_val, 0.0)))
            if compute_partials and d_bhp is not None:
                d_bhp += np.where(active_bhp, fac_bhp * l_der * wp, 0.0)

        # 4. Direct water-cut (fw) with shut-in / zero-flow / non-producer guard
        qw_pos = np.where(qWs_sim < 0.0, -qWs_sim, 0.0)
        qo_pos = np.where(qOs_sim < 0.0, -qOs_sim, 0.0)
        q_liq = qw_pos + qo_pos
        active_fw = meta["obs_valid_fw"][step] & sim_status & (q_liq > self.q_min_flow)
        cnt_fw = int(np.count_nonzero(active_fw))
        loss_fw = 0.0
        if cnt_fw > 0 and fac_fw != 0.0 and w_fw != 0.0:
            q_denom = np.where(active_fw, q_liq + self.eps_flow, 1.0)
            fw_sim = qw_pos / q_denom
            obs_eff = np.where(active_fw, obs.fw[step], 0.0)
            r_fw = w_fw * (fw_sim - obs_eff)
            l_val, l_der = self._loss_and_deriv(r_fw, self.huber_delta["fw"])
            loss_fw = fac_fw * float(np.sum(np.where(active_fw, l_val, 0.0)))
            if compute_partials and d_qw is not None and d_qo is not None:
                inv_qd2 = 1.0 / (q_denom * q_denom)
                dfw_dqw = np.where(
                    qWs_sim < 0.0, -(qo_pos + self.eps_flow) * inv_qd2, 0.0
                )
                dfw_dqo = np.where(qOs_sim < 0.0, qw_pos * inv_qd2, 0.0)
                common = np.where(active_fw, fac_fw * l_der * w_fw, 0.0)
                d_qw += common * dfw_dqw
                d_qo += common * dfw_dqo

        step_total = loss_qw + loss_qo + loss_bhp + loss_fw
        partials = None if not compute_partials else (d_qw, d_qo, d_bhp)
        return (
            float(step_total),
            (loss_qw, loss_qo, loss_bhp, loss_fw),
            (cnt_qw, cnt_qo, cnt_bhp, cnt_fw),
            partials,
        )

    def _resolve_obs_and_meta(
        self, observed: Optional[Any]
    ) -> Tuple[ObservedWellData, Dict[str, Any]]:
        if self.observed is not None:
            assert self._cached_meta is not None
            return self.observed, self._cached_meta
        if observed is None:
            raise ValueError(
                "No observed data available: pass observed at __init__ or __call__."
            )
        obs = (
            observed
            if isinstance(observed, ObservedWellData)
            else ObservedWellData.from_states(
                observed, q_min_flow=self.q_min_flow, derive_fw=True
            )
        )
        return obs, self._build_obs_meta(obs)

    def evaluate_detailed(
        self, states: Sequence[State], schedule: Schedule
    ) -> Dict[str, Any]:
        """Evaluate total and per-channel losses and active valid observation counts."""
        obs, meta = self._resolve_obs_and_meta(None)
        dts = np.asarray(schedule.step.val, dtype=np.float64).ravel()
        n_steps = int(dts.size)
        if len(states) != n_steps or n_steps != obs.n_steps:
            raise ValueError(
                f"Step count mismatch: schedule={n_steps}, states={len(states)}, "
                f"observed={obs.n_steps}."
            )

        denom_cache = self._compute_denom_cache(meta, dts)
        tot_qw = tot_qo = tot_bhp = tot_fw = 0.0
        cnt_qw = cnt_qo = cnt_bhp = cnt_fw = 0
        for step in range(n_steps):
            _, losses, counts, _ = self._eval_step(
                obs,
                meta,
                step,
                states[step],
                dts,
                compute_partials=False,
                denom_cache=denom_cache,
            )
            tot_qw += losses[0]
            tot_qo += losses[1]
            tot_bhp += losses[2]
            tot_fw += losses[3]
            cnt_qw += counts[0]
            cnt_qo += counts[1]
            cnt_bhp += counts[2]
            cnt_fw += counts[3]

        total = tot_qw + tot_qo + tot_bhp + tot_fw
        return {
            "total": float(total),
            "per_channel": {
                "qWs": float(tot_qw),
                "qOs": float(tot_qo),
                "bhp": float(tot_bhp),
                "fw": float(tot_fw),
            },
            "valid_counts": {
                "qWs": int(cnt_qw),
                "qOs": int(cnt_qo),
                "bhp": int(cnt_bhp),
                "fw": int(cnt_fw),
            },
        }

    def evaluate(self, states: Sequence[State], schedule: Schedule) -> float:
        """Evaluate total scalar mismatch across all timesteps."""
        return float(self.evaluate_detailed(states, schedule)["total"])

    def step_partials(
        self,
        step: int,
        state: State,
        schedule: Schedule,
        *,
        nc: int = 0,
    ) -> np.ndarray:
        """Return 1D ``+dJ_step/dx_step`` of shape ``(2*nc + 3*nw,)`` for ``fast_adjoint_multi_rhs``."""
        obs, meta = self._resolve_obs_and_meta(None)
        dts = np.asarray(schedule.step.val, dtype=np.float64).ravel()
        n_steps = int(dts.size)
        if n_steps != obs.n_steps:
            raise ValueError(
                f"Step count mismatch: schedule={n_steps}, observed={obs.n_steps}."
            )
        step_idx = int(step)
        if step_idx < 0 or step_idx >= n_steps:
            raise IndexError(f"step={step_idx} out of range [0, {n_steps}).")

        nw = obs.nw
        n_nc = int(nc)
        grad_x = np.zeros(2 * n_nc + 3 * nw, dtype=np.float64)
        if nw == 0:
            return grad_x

        denom_cache = self._compute_denom_cache(meta, dts)
        _, _, _, partials = self._eval_step(
            obs,
            meta,
            step_idx,
            state,
            dts,
            compute_partials=True,
            denom_cache=denom_cache,
        )
        assert partials is not None
        d_qw, d_qo, d_bhp = partials
        grad_x[2 * n_nc : 2 * n_nc + nw] = d_qw
        grad_x[2 * n_nc + nw : 2 * n_nc + 2 * nw] = d_qo
        grad_x[2 * n_nc + 2 * nw : 2 * n_nc + 3 * nw] = d_bhp
        return grad_x

    def __call__(
        self,
        model: Any,
        states: Sequence[State],
        schedule: Schedule,
        observed: Optional[Any] = None,
        *,
        compute_partials: bool = False,
        t_step: Optional[int] = None,
        state: Optional[State] = None,
        from_states: bool = True,
    ) -> List[Any]:
        """MRST-compatible mismatch interface returning ``[floats]`` or ``[ADI]``."""
        obs, meta = self._resolve_obs_and_meta(observed)
        dts = np.asarray(schedule.step.val, dtype=np.float64).ravel()
        n_steps = int(dts.size)
        if n_steps != obs.n_steps:
            raise ValueError(
                f"Step count mismatch: schedule={n_steps}, observed={obs.n_steps}."
            )

        t_steps = list(range(n_steps)) if t_step is None else [int(t_step)]
        denom_cache = self._compute_denom_cache(meta, dts)
        nw = obs.nw
        out: List[Any] = []

        for step_idx in t_steps:
            cur_state = states[step_idx] if (from_states or state is None) else state
            step_val, _, _, partials = self._eval_step(
                obs,
                meta,
                step_idx,
                cur_state,
                dts,
                compute_partials=compute_partials,
                denom_cache=denom_cache,
            )
            if not compute_partials:
                out.append(float(step_val))
            else:
                assert partials is not None
                d_qw, d_qo, d_bhp = partials
                nc = (
                    int(model.G.cells.num)
                    if model is not None and hasattr(model, "G")
                    else int(cur_state.pressure.size)
                )
                val_arr = np.array([step_val], dtype=np.float64)
                if nw > 0:
                    jac = [
                        csc_matrix((1, nc), dtype=np.float64),
                        csc_matrix((1, nc), dtype=np.float64),
                        csc_matrix(d_qw.reshape(1, nw)),
                        csc_matrix(d_qo.reshape(1, nw)),
                        csc_matrix(d_bhp.reshape(1, nw)),
                    ]
                else:
                    jac = [
                        csc_matrix((1, nc), dtype=np.float64),
                        csc_matrix((1, nc), dtype=np.float64),
                    ]
                out.append(ADI(val_arr, jac))

        return out


class TikhonovPrior:
    """Quadratic prior regularization in scaled optimization space.

    Evaluates ``J_reg(p) = 0.5 * sum_j lambda_j * (p_j - p_prior_j)^2`` and its
    exact gradient ``lambda * (p - p_prior)``.
    """

    def __init__(
        self,
        prior_pvec: ArrayLike,
        weights: Union[float, Sequence[float], Dict[str, float]] = 0.0,
        group_slices: Optional[Dict[str, slice]] = None,
    ) -> None:
        self.prior_pvec = np.asarray(prior_pvec, dtype=np.float64).ravel().copy()
        n_param = int(self.prior_pvec.size)
        self.group_slices = None if group_slices is None else dict(group_slices)

        if isinstance(weights, dict):
            if self.group_slices is None:
                raise ValueError(
                    "group_slices must be provided when weights is a dict."
                )
            w_vec = np.zeros(n_param, dtype=np.float64)
            for k, v in weights.items():
                if k not in self.group_slices:
                    raise KeyError(
                        f"Weight group {k!r} not found in group_slices {list(self.group_slices)}."
                    )
                w_vec[self.group_slices[k]] = float(v)
        elif np.ndim(weights) == 0:
            w_vec = np.full(n_param, float(weights), dtype=np.float64)
        else:
            w_vec = np.asarray(weights, dtype=np.float64).ravel().copy()
            if w_vec.shape != (n_param,):
                raise ValueError(
                    f"weights shape {w_vec.shape} must match prior_pvec shape {(n_param,)}."
                )

        if np.any(~np.isfinite(w_vec)) or np.any(w_vec < 0.0):
            raise ValueError("Tikhonov prior weights must be finite and non-negative.")
        self.weights = w_vec

    def value_and_grad(self, pvec: ArrayLike) -> Tuple[float, np.ndarray]:
        """Return ``(J_reg, dJ_reg_dp)`` for scaled parameter vector ``pvec``."""
        p = np.asarray(pvec, dtype=np.float64).ravel()
        if p.shape != self.prior_pvec.shape:
            raise ValueError(
                f"pvec shape {p.shape} must match prior_pvec shape {self.prior_pvec.shape}."
            )
        diff = p - self.prior_pvec
        grad = self.weights * diff
        val = 0.5 * float(np.sum(grad * diff))
        return val, grad


def load_observed_well_data_from_csv(
    csv_source: Union[str, Path, _io.TextIOBase],
    schedule: Schedule,
    well_names: Sequence[str],
    well_signs: Sequence[int],
    *,
    column_map: Optional[Dict[str, str]] = None,
    rate_unit: str = "m3/d",
    bhp_unit: str = "bar",
    producer_sign_convention: str = "positive_surface",
    outlier_z_thresh: float = 4.0,
    derive_fw: bool = True,
) -> Tuple[ObservedWellData, Dict[str, Any]]:
    """Parse dirty field observation CSV into ``ObservedWellData`` + QC summary."""
    dts = np.asarray(schedule.step.val, dtype=np.float64).ravel()
    n_steps = int(dts.size)
    if n_steps <= 0:
        raise ValueError("schedule must contain at least one timestep.")
    t_days_end = np.cumsum(dts) / float(day)

    wnames = [str(w) for w in well_names]
    wsigns = np.asarray(well_signs, dtype=np.intp).ravel()
    nw = len(wnames)
    if wsigns.size != nw:
        raise ValueError("well_signs length must match well_names.")
    well_lookup = {name.upper(): idx for idx, name in enumerate(wnames)}

    r_u = str(rate_unit).strip().lower()
    if r_u in ("m3/d", "sm3/d"):
        rate_scale = 1.0 / float(day)
    elif r_u in ("m3/s", "sm3/s", "si"):
        rate_scale = 1.0
    elif r_u in ("stb/d", "bbl/d"):
        rate_scale = float(stb) / float(day)
    else:
        raise ValueError("Unsupported rate_unit {!r}.".format(rate_unit))

    b_u = str(bhp_unit).strip().lower()
    if b_u in ("bar", "barsa"):
        bhp_scale = float(barsa)
    elif b_u in ("psi", "psia"):
        bhp_scale = float(psia)
    elif b_u in ("pa", "si"):
        bhp_scale = 1.0
    else:
        raise ValueError("Unsupported bhp_unit {!r}.".format(bhp_unit))

    sign_conv = str(producer_sign_convention).strip().lower()
    if sign_conv not in ("positive_surface", "mrst_negative"):
        raise ValueError(
            "producer_sign_convention must be 'positive_surface' or 'mrst_negative'."
        )

    cmap = {
        "day": "day",
        "step": "step",
        "well_name": "well",
        "qWs": "qW",
        "qOs": "qO",
        "bhp": "bhp",
        "fw": "fw",
        "status": "status",
    }
    if column_map:
        for k, v in column_map.items():
            if v:
                cmap[str(k)] = str(v)

    if isinstance(csv_source, Path):
        text = csv_source.read_text(encoding="utf-8", errors="replace")
        stream = _io.StringIO(text)
    elif isinstance(csv_source, str):
        p = Path(csv_source)
        if "\n" not in csv_source and "\r" not in csv_source and p.is_file():
            stream = _io.StringIO(p.read_text(encoding="utf-8", errors="replace"))
        else:
            stream = _io.StringIO(csv_source)
    else:
        stream = csv_source

    reader = csv.DictReader(stream)
    if not reader.fieldnames:
        raise ValueError("CSV observation source has no header row.")
    field_lookup = {fn.strip(): fn for fn in reader.fieldnames if fn is not None}

    def _get_col(row: Dict[str, Any], logical_key: str) -> Optional[str]:
        col_name = cmap.get(logical_key, logical_key)
        actual_key = field_lookup.get(col_name, col_name)
        if actual_key in row:
            return row[actual_key]
        for k in row.keys():
            if k is not None and k.strip().lower() == col_name.strip().lower():
                return row[k]
        return None

    def _parse_opt_float(raw: Optional[str]) -> float:
        if raw is None:
            return float("nan")
        s = str(raw).strip()
        if not s or s.lower() in ("nan", "na", "null", "none", "-", "—"):
            return float("nan")
        try:
            fv = float(s)
            return fv if np.isfinite(fv) else float("nan")
        except ValueError:
            return float("nan")

    qWs = np.full((n_steps, nw), np.nan, dtype=np.float64)
    qOs = np.full((n_steps, nw), np.nan, dtype=np.float64)
    bhp = np.full((n_steps, nw), np.nan, dtype=np.float64)
    fw = np.full((n_steps, nw), np.nan, dtype=np.float64)
    status = np.ones((n_steps, nw), dtype=bool)
    shutin_conflicts: List[Dict[str, Any]] = []
    matched_rows = 0
    unknown_wells: set = set()
    has_fw_col = False

    for row in reader:
        w_raw = _get_col(row, "well_name")
        if w_raw is None or not str(w_raw).strip():
            continue
        w_key = str(w_raw).strip().upper()
        if w_key not in well_lookup:
            unknown_wells.add(str(w_raw).strip())
            continue
        w_idx = well_lookup[w_key]

        step_raw = _get_col(row, "step")
        day_raw = _get_col(row, "day")
        s_idx: Optional[int] = None
        if step_raw is not None and str(step_raw).strip():
            try:
                cand = int(round(float(str(step_raw).strip())))
                if 0 <= cand < n_steps:
                    s_idx = cand
            except ValueError:
                s_idx = None
        if s_idx is None and day_raw is not None and str(day_raw).strip():
            d_val = _parse_opt_float(day_raw)
            if np.isfinite(d_val):
                s_idx = int(np.argmin(np.abs(t_days_end - d_val)))
        if s_idx is None:
            continue

        matched_rows += 1
        st_raw = _get_col(row, "status")
        is_open = True
        if st_raw is not None and str(st_raw).strip():
            st_l = str(st_raw).strip().lower()
            is_open = st_l not in ("0", "false", "shut", "shutin", "closed", "off")
        status[s_idx, w_idx] = is_open

        qw_val = _parse_opt_float(_get_col(row, "qWs"))
        qo_val = _parse_opt_float(_get_col(row, "qOs"))
        p_val = _parse_opt_float(_get_col(row, "bhp"))
        fw_val = _parse_opt_float(_get_col(row, "fw"))
        if np.isfinite(fw_val):
            has_fw_col = True

        if np.isfinite(qw_val):
            qw_si = qw_val * rate_scale
            if wsigns[w_idx] < 0 and sign_conv == "positive_surface" and qw_si > 0.0:
                qw_si = -qw_si
            qWs[s_idx, w_idx] = qw_si
        if np.isfinite(qo_val):
            qo_si = qo_val * rate_scale
            if wsigns[w_idx] < 0 and sign_conv == "positive_surface" and qo_si > 0.0:
                qo_si = -qo_si
            qOs[s_idx, w_idx] = qo_si
        if np.isfinite(p_val):
            bhp[s_idx, w_idx] = p_val * bhp_scale
        if np.isfinite(fw_val):
            fw[s_idx, w_idx] = fw_val

        if not is_open:
            nz_q = (
                (np.isfinite(qWs[s_idx, w_idx]) and abs(qWs[s_idx, w_idx]) > 1e-10)
                or (np.isfinite(qOs[s_idx, w_idx]) and abs(qOs[s_idx, w_idx]) > 1e-10)
            )
            if nz_q:
                shutin_conflicts.append(
                    {"well": wnames[w_idx], "step": int(s_idx), "day": float(t_days_end[s_idx])}
                )

    if matched_rows == 0:
        raise ValueError(
            "No observation CSV rows matched deck well names/schedule timesteps."
        )

    if derive_fw and not has_fw_col:
        fw = _derive_fw_array(qWs, qOs, status, wsigns)

    # MAD outlier scan per well & channel
    z_thr = max(1.0, float(outlier_z_thresh))
    detected_outliers: List[Dict[str, Any]] = []
    for ch_name, arr, scale_out in (
        ("qWs", qWs, 1.0 / rate_scale),
        ("qOs", qOs, 1.0 / rate_scale),
        ("bhp", bhp, 1.0 / bhp_scale),
        ("fw", fw, 1.0),
    ):
        for w_idx in range(nw):
            col = arr[:, w_idx]
            fin = np.isfinite(col)
            if int(np.sum(fin)) < 4:
                continue
            vals = col[fin]
            med = float(np.median(vals))
            mad = float(np.median(np.abs(vals - med)))
            sigma = max(1.4826 * mad, 1e-6 * max(abs(med), 1.0))
            for s_idx in np.flatnonzero(fin):
                z_val = abs(float(col[s_idx]) - med) / sigma
                if z_val > z_thr or (ch_name == "fw" and (col[s_idx] < -1e-6 or col[s_idx] > 1.0 + 1e-6)):
                    detected_outliers.append(
                        {
                            "well": wnames[w_idx],
                            "step": int(s_idx),
                            "day": float(t_days_end[s_idx]),
                            "channel": ch_name,
                            "value": float(col[s_idx] * scale_out),
                            "z_score": float(z_val),
                        }
                    )

    total_slots = float(n_steps * nw)
    missing_pct = {
        ch_name: round(100.0 * float(np.sum(~np.isfinite(arr))) / max(total_slots, 1.0), 2)
        for ch_name, arr in (("qWs", qWs), ("qOs", qOs), ("bhp", bhp), ("fw", fw))
    }

    obs_obj = ObservedWellData(
        qWs=qWs,
        qOs=qOs,
        bhp=bhp,
        fw=fw,
        status=status,
        signs=wsigns,
        well_names=wnames,
    )
    qc_summary = {
        "matched_rows": int(matched_rows),
        "n_steps": int(n_steps),
        "n_wells": int(nw),
        "unknown_wells": sorted(unknown_wells),
        "missing_pct_by_channel": missing_pct,
        "shutin_count": int(np.sum(~status)),
        "shutin_conflicts": shutin_conflicts[:50],
        "detected_outliers": detected_outliers[:100],
        "n_outliers": len(detected_outliers),
    }
    return obs_obj, qc_summary


__all__ = [
    "ObservedWellData",
    "RobustHistoryMatchObjective",
    "TikhonovPrior",
    "load_observed_well_data_from_csv",
]
