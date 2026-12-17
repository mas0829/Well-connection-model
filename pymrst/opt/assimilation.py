"""Ensemble data assimilation (Subspace ES-MDA) with graph localization & RTPS."""

from __future__ import annotations

import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from pymrst.ad.adjoint import SimulationSetup, _copy_schedule
from pymrst.ad.solver import Schedule
from pymrst.core.state import State
from pymrst.opt.ensemble import (
    GeologicalEnsemble,
    RealizationMember,
    _apply_member_wi_to_schedule,
    _single_thread_blas,
)
from pymrst.opt.fast_oilwater import FastOilWaterAdapter, fast_simulate_schedule_ad
from pymrst.units import barsa, day

_SUPPORTED_CHANNELS = (
    "prod_qo",
    "prod_qw",
    "inj_bhp",
    "prod_bhp",
    "inj_qw",
    "fwct",
)


@dataclass
class WellObservationSpec:
    """Defines which dynamic well observations are extracted and their noise stds."""

    channels: Tuple[str, ...] = ("prod_qo", "prod_qw", "inj_bhp")
    sigma_qo_m3d: float = 2.5
    sigma_qw_m3d: float = 3.0
    sigma_bhp_bar: float = 1.0
    sigma_wct: float = 0.02
    rel_sigma_qo: float = 0.03
    rel_sigma_qw: float = 0.03
    rel_sigma_bhp: float = 0.0
    min_sigma_si: float = 1e-12
    step_stride: int = 1
    include_shut_wells: bool = False


def _normalize_subset(
    subset: Optional[np.ndarray],
    n_total: int,
    name: str,
) -> np.ndarray:
    if subset is None:
        return np.arange(n_total, dtype=np.intp)
    arr = np.asarray(subset)
    if arr.dtype == np.bool_:
        flat = arr.ravel()
        if flat.size != n_total:
            raise ValueError(
                f"{name} boolean mask length ({flat.size}) must match total size ({n_total})."
            )
        return np.flatnonzero(flat).astype(np.intp)
    idx = arr.astype(np.intp).ravel()
    if idx.size > 0 and (np.any(idx < 0) or np.any(idx >= n_total)):
        raise ValueError(f"{name} indices must lie in [0, {n_total - 1}].")
    return idx


def _normalize_lumping(
    lumping: Optional[np.ndarray],
    n_sub: int,
    name: str,
) -> Tuple[np.ndarray, int]:
    if lumping is None:
        if n_sub == 0:
            return np.empty(0, dtype=np.intp), 0
        return np.zeros(n_sub, dtype=np.intp), 1
    if np.ndim(lumping) == 0:
        if n_sub == 0:
            return np.empty(0, dtype=np.intp), 0
        return np.zeros(n_sub, dtype=np.intp), 1
    lump = np.asarray(lumping, dtype=np.intp).ravel()
    if lump.size != n_sub:
        raise ValueError(
            f"{name} length ({lump.size}) must match subset size ({n_sub})."
        )
    if lump.size == 0:
        return lump, 0
    if np.any(lump < 0):
        raise ValueError(f"{name} indices must be non-negative.")
    n_param = int(np.max(lump)) + 1
    counts = np.bincount(lump, minlength=n_param)
    if np.any(counts == 0):
        raise ValueError(f"{name} must assign at least one element to every index 0..{n_param - 1}.")
    return lump, n_param


def _lump_means(vals: np.ndarray, lumping: np.ndarray, n_param: int) -> np.ndarray:
    if n_param == 0:
        return np.empty(0, dtype=np.float64)
    counts = np.bincount(lumping, minlength=n_param).astype(np.float64)
    sums = np.bincount(lumping, weights=vals, minlength=n_param).astype(np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(counts > 0.0, sums / counts, 0.0)


class MemberParameterTransform:
    """Bidirectional log-space encoder/decoder between RealizationMember and 1D vector m."""

    def __init__(
        self,
        base_setup: SimulationSetup,
        *,
        gpsnet: Optional[Any] = None,
        pv_rel_limits: Tuple[float, float] = (0.01, 5.0),
        wi_rel_limits: Tuple[float, float] = (0.001, 20.0),
        t_rel_limits: Tuple[float, float] = (0.001, 100.0),
        cell_lumping: Optional[np.ndarray] = None,
        cell_subset: Optional[np.ndarray] = None,
        face_lumping: Optional[np.ndarray] = None,
        face_subset: Optional[np.ndarray] = None,
        uniform_wi_bounds: bool = True,
    ) -> None:
        pv_ref_full = np.asarray(base_setup.model.operators.pv, dtype=np.float64).ravel()
        t_ref_full = np.asarray(base_setup.model.operators.T, dtype=np.float64).ravel()
        nc = int(pv_ref_full.size)
        nf = int(t_ref_full.size)

        if gpsnet is not None and cell_lumping is None and cell_subset is None:
            ce, cix = gpsnet.get_mapping("cells")
            self._cell_subset = np.asarray(cix, dtype=np.intp).ravel()
            self._cell_lumping, self._n_pv = _normalize_lumping(
                ce, int(self._cell_subset.size), "cell_lumping"
            )
        else:
            self._cell_subset = _normalize_subset(cell_subset, nc, "cell_subset")
            self._cell_lumping, self._n_pv = _normalize_lumping(
                cell_lumping, int(self._cell_subset.size), "cell_lumping"
            )

        if gpsnet is not None and face_lumping is None and face_subset is None:
            fe, fix = gpsnet.get_mapping("faces")
            self._face_subset = np.asarray(fix, dtype=np.intp).ravel()
            self._face_lumping, self._n_t = _normalize_lumping(
                fe, int(self._face_subset.size), "face_lumping"
            )
        else:
            if face_subset is None and face_lumping is None:
                self._face_subset = np.flatnonzero(t_ref_full > 0.0).astype(np.intp)
            else:
                self._face_subset = _normalize_subset(face_subset, nf, "face_subset")
            self._face_lumping, self._n_t = _normalize_lumping(
                face_lumping, int(self._face_subset.size), "face_lumping"
            )

        wells_base = (
            list(base_setup.schedule.control[0].W or [])
            if base_setup.schedule.control
            else []
        )
        self._nw = len(wells_base)
        self._wi_sizes = [int(w.cells.size) for w in wells_base]
        self._base_wi: List[np.ndarray] = [
            np.asarray(w.WI, dtype=np.float64).ravel().copy() for w in wells_base
        ]
        self._wi_ref = np.array(
            [
                float(np.mean(wi_arr)) if wi_arr.size > 0 else 1.0
                for wi_arr in self._base_wi
            ],
            dtype=np.float64,
        )

        self._base_pv_sub = pv_ref_full[self._cell_subset].copy()
        self._base_t_sub = t_ref_full[self._face_subset].copy()
        self._pv_ref = np.maximum(
            _lump_means(self._base_pv_sub, self._cell_lumping, self._n_pv), 1e-30
        )
        self._t_ref = np.maximum(
            _lump_means(self._base_t_sub, self._face_lumping, self._n_t), 1e-30
        )

        # Check whether base values are uniform within each lump for exact lossless decode
        self._pv_uniform_per_lump = self._check_uniform_per_lump(
            self._base_pv_sub, self._cell_lumping, self._n_pv, self._pv_ref
        )
        self._t_uniform_per_lump = self._check_uniform_per_lump(
            self._base_t_sub, self._face_lumping, self._n_t, self._t_ref
        )
        self._wi_uniform_per_well = [
            bool(arr.size <= 1 or np.allclose(arr, self._wi_ref[k], rtol=1e-13, atol=0.0))
            for k, arr in enumerate(self._base_wi)
        ]

        pv_lo_f, pv_hi_f = float(pv_rel_limits[0]), float(pv_rel_limits[1])
        wi_lo_f, wi_hi_f = float(wi_rel_limits[0]), float(wi_rel_limits[1])
        t_lo_f, t_hi_f = float(t_rel_limits[0]), float(t_rel_limits[1])

        if not (0.0 < pv_lo_f <= pv_hi_f):
            raise ValueError(f"Invalid pv_rel_limits={pv_rel_limits}.")
        if not (0.0 < wi_lo_f <= wi_hi_f):
            raise ValueError(f"Invalid wi_rel_limits={wi_rel_limits}.")
        if not (0.0 < t_lo_f <= t_hi_f):
            raise ValueError(f"Invalid t_rel_limits={t_rel_limits}.")

        pv_lo = pv_lo_f * self._pv_ref
        pv_hi = pv_hi_f * self._pv_ref

        if self._nw == 0:
            wi_lo = np.empty(0, dtype=np.float64)
            wi_hi = np.empty(0, dtype=np.float64)
        elif uniform_wi_bounds:
            wi_lo = np.full(self._nw, wi_lo_f * float(np.min(self._wi_ref)), dtype=np.float64)
            wi_hi = np.full(self._nw, wi_hi_f * float(np.max(self._wi_ref)), dtype=np.float64)
        else:
            wi_lo = wi_lo_f * self._wi_ref
            wi_hi = wi_hi_f * self._wi_ref

        t_lo = t_lo_f * self._t_ref
        t_hi = t_hi_f * self._t_ref

        self._theta_lo = np.maximum(np.concatenate([pv_lo, wi_lo, t_lo]), 1e-30)
        self._theta_hi = np.maximum(np.concatenate([pv_hi, wi_hi, t_hi]), self._theta_lo)
        self._lo_log = np.log(self._theta_lo)
        self._hi_log = np.log(self._theta_hi)

        self._param_groups: List[str] = (
            ["pv"] * self._n_pv + ["wi"] * self._nw + ["T"] * self._n_t
        )
        self._entity_indices = np.concatenate(
            [
                np.arange(self._n_pv, dtype=np.intp),
                np.arange(self._nw, dtype=np.intp),
                np.arange(self._n_t, dtype=np.intp),
            ]
        )

    @staticmethod
    def _check_uniform_per_lump(
        vals: np.ndarray, lumping: np.ndarray, n_param: int, means: np.ndarray
    ) -> np.ndarray:
        if n_param == 0 or vals.size == 0:
            return np.ones(n_param, dtype=bool)
        ref_exp = means[lumping]
        diff = np.abs(vals - ref_exp) <= 1e-13 * np.maximum(np.abs(ref_exp), 1e-30)
        out = np.ones(n_param, dtype=bool)
        for k in range(n_param):
            mask = lumping == k
            if np.any(mask):
                out[k] = bool(np.all(diff[mask]))
        return out

    @property
    def n_param(self) -> int:
        return int(self._n_pv + self._nw + self._n_t)

    @property
    def log_bounds(self) -> Tuple[np.ndarray, np.ndarray]:
        return self._lo_log.copy(), self._hi_log.copy()

    @property
    def param_groups(self) -> List[str]:
        return list(self._param_groups)

    @property
    def param_entity_indices(self) -> np.ndarray:
        return self._entity_indices.copy()

    def encode(self, member: RealizationMember) -> np.ndarray:
        """Extract clamped log-parameter vector m of shape (n_param,)."""
        pv_arr = np.asarray(member.pv, dtype=np.float64).ravel()
        t_arr = np.asarray(member.T, dtype=np.float64).ravel()

        pv_theta = _lump_means(pv_arr[self._cell_subset], self._cell_lumping, self._n_pv)
        if self._nw > 0:
            if len(member.WI) != self._nw:
                raise ValueError(
                    f"Expected {self._nw} well WI arrays on member, got {len(member.WI)}."
                )
            wi_theta = np.array(
                [
                    float(np.mean(np.asarray(member.WI[k], dtype=np.float64).ravel()))
                    if np.asarray(member.WI[k]).size > 0
                    else self._wi_ref[k]
                    for k in range(self._nw)
                ],
                dtype=np.float64,
            )
        else:
            wi_theta = np.empty(0, dtype=np.float64)
        t_theta = _lump_means(t_arr[self._face_subset], self._face_lumping, self._n_t)

        theta_raw = np.concatenate([pv_theta, wi_theta, t_theta])
        theta = np.clip(theta_raw, self._theta_lo, self._theta_hi)
        return np.log(theta)

    def decode(self, m_vec: np.ndarray, template: RealizationMember) -> RealizationMember:
        """Return new RealizationMember with clamped log-parameters applied."""
        m_arr = np.asarray(m_vec, dtype=np.float64).ravel()
        if m_arr.size != self.n_param:
            raise ValueError(
                f"Expected parameter vector of length {self.n_param}, got {m_arr.size}."
            )
        m_clamped = np.clip(m_arr, self._lo_log, self._hi_log)
        theta = np.exp(m_clamped)

        off_wi = self._n_pv
        off_t = self._n_pv + self._nw
        pv_theta = theta[:off_wi]
        wi_theta = theta[off_wi:off_t]
        t_theta = theta[off_t:]

        pv_out = np.asarray(template.pv, dtype=np.float64).ravel().copy()
        if self._n_pv > 0:
            if np.all(self._pv_uniform_per_lump):
                pv_out[self._cell_subset] = pv_theta[self._cell_lumping]
            else:
                pv_scale = pv_theta / self._pv_ref
                pv_vals = np.where(
                    self._pv_uniform_per_lump[self._cell_lumping],
                    pv_theta[self._cell_lumping],
                    self._base_pv_sub * pv_scale[self._cell_lumping],
                )
                pv_out[self._cell_subset] = pv_vals

        t_out = np.asarray(template.T, dtype=np.float64).ravel().copy()
        if self._n_t > 0:
            if np.all(self._t_uniform_per_lump):
                t_out[self._face_subset] = t_theta[self._face_lumping]
            else:
                t_scale = t_theta / self._t_ref
                t_vals = np.where(
                    self._t_uniform_per_lump[self._face_lumping],
                    t_theta[self._face_lumping],
                    self._base_t_sub * t_scale[self._face_lumping],
                )
                t_out[self._face_subset] = t_vals

        wi_out: List[np.ndarray] = []
        for k in range(self._nw):
            n_perf = (
                int(np.asarray(template.WI[k]).size)
                if k < len(template.WI)
                else self._wi_sizes[k]
            )
            if self._wi_uniform_per_well[k] or self._base_wi[k].size != n_perf:
                wi_out.append(np.full(n_perf, float(wi_theta[k]), dtype=np.float64))
            else:
                wi_out.append(
                    self._base_wi[k] * (float(wi_theta[k]) / max(self._wi_ref[k], 1e-30))
                )

        return RealizationMember(
            realization_id=str(template.realization_id),
            index=int(template.index),
            weight=float(template.weight),
            pv=pv_out,
            T=t_out,
            WI=wi_out,
            perm_inc_path=template.perm_inc_path,
            metadata=dict(template.metadata),
        )

    def encode_ensemble(
        self, ensemble: GeologicalEnsemble, indices: Optional[Sequence[int]] = None
    ) -> np.ndarray:
        """Return parameter matrix M of shape (n_param, N_e)."""
        use_idx = (
            list(range(len(ensemble.members)))
            if indices is None
            else [int(i) for i in indices]
        )
        if not use_idx:
            return np.empty((self.n_param, 0), dtype=np.float64)
        cols = [self.encode(ensemble.members[pos]) for pos in use_idx]
        return np.column_stack(cols)

    def decode_ensemble(
        self,
        ensemble: GeologicalEnsemble,
        M_mat: np.ndarray,
        indices: Optional[Sequence[int]] = None,
    ) -> GeologicalEnsemble:
        """Return new GeologicalEnsemble with updated RealizationMembers (unmodified members cloned)."""
        use_idx = (
            list(range(len(ensemble.members)))
            if indices is None
            else [int(i) for i in indices]
        )
        M_arr = np.asarray(M_mat, dtype=np.float64)
        if M_arr.shape != (self.n_param, len(use_idx)):
            raise ValueError(
                f"Expected M_mat shape {(self.n_param, len(use_idx))}, got {M_arr.shape}."
            )

        replace_map: Dict[int, RealizationMember] = {}
        for col, pos in enumerate(use_idx):
            replace_map[pos] = self.decode(M_arr[:, col], ensemble.members[pos])

        new_members: List[RealizationMember] = []
        for pos, m in enumerate(ensemble.members):
            if pos in replace_map:
                new_members.append(replace_map[pos])
            else:
                new_members.append(
                    RealizationMember(
                        realization_id=str(m.realization_id),
                        index=int(m.index),
                        weight=float(m.weight),
                        pv=np.asarray(m.pv, dtype=np.float64).copy(),
                        T=np.asarray(m.T, dtype=np.float64).copy(),
                        WI=[np.asarray(w, dtype=np.float64).copy() for w in m.WI],
                        perm_inc_path=m.perm_inc_path,
                        metadata=dict(m.metadata),
                    )
                )

        return GeologicalEnsemble(
            base_setup=ensemble.base_setup.copy(),
            members=new_members,
            train_indices=np.asarray(ensemble.train_indices, dtype=np.intp).copy(),
            test_indices=np.asarray(ensemble.test_indices, dtype=np.intp).copy(),
            source=str(ensemble.source),
            metadata=dict(ensemble.metadata),
        )


def extract_well_observations(
    states: Sequence[State],
    obs_spec: WellObservationSpec,
    *,
    step_indices: Optional[Sequence[int]] = None,
    well_signs: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    """Flatten dynamic well observations into fixed-shape 1D vector d and metadata."""
    for ch in obs_spec.channels:
        if ch not in _SUPPORTED_CHANNELS:
            raise ValueError(
                f"Unsupported observation channel {ch!r}; expected one of {_SUPPORTED_CHANNELS}."
            )

    n_states = len(states)
    if step_indices is None:
        stride = max(int(obs_spec.step_stride), 1)
        sel_steps = list(range(0, n_states, stride))
    else:
        sel_steps = [int(s) for s in step_indices]

    if n_states == 0 or len(sel_steps) == 0:
        return {
            "values": np.empty(0, dtype=np.float64),
            "valid_mask": np.empty(0, dtype=bool),
            "channel_types": [],
            "well_indices": np.empty(0, dtype=np.intp),
            "step_indices": np.empty(0, dtype=np.intp),
        }

    for s in sel_steps:
        if s < 0 or s >= n_states:
            raise IndexError(f"step_index {s} out of range for {n_states} states.")

    if well_signs is None:
        signs = [int(ws.sign) for ws in states[sel_steps[0]].well_sol]
    else:
        signs = [int(sg) for sg in well_signs]

    prod_idx = [j for j, sg in enumerate(signs) if sg < 0]
    inj_idx = [j for j, sg in enumerate(signs) if sg > 0]
    inc_shut = bool(obs_spec.include_shut_wells)

    values: List[float] = []
    valid_mask: List[bool] = []
    channel_types: List[str] = []
    well_indices: List[int] = []
    out_steps: List[int] = []

    for s in sel_steps:
        wsols = states[s].well_sol
        for ch in obs_spec.channels:
            if ch == "prod_qo":
                for j in prod_idx:
                    ws = wsols[j]
                    is_open = bool(ws.status)
                    val = -float(ws.qOs) if is_open else 0.0
                    is_ok = (is_open or inc_shut) and bool(np.isfinite(val))
                    values.append(val)
                    valid_mask.append(is_ok)
                    channel_types.append(ch)
                    well_indices.append(j)
                    out_steps.append(s)
            elif ch == "prod_qw":
                for j in prod_idx:
                    ws = wsols[j]
                    is_open = bool(ws.status)
                    val = -float(ws.qWs) if is_open else 0.0
                    is_ok = (is_open or inc_shut) and bool(np.isfinite(val))
                    values.append(val)
                    valid_mask.append(is_ok)
                    channel_types.append(ch)
                    well_indices.append(j)
                    out_steps.append(s)
            elif ch == "inj_bhp":
                for j in inj_idx:
                    ws = wsols[j]
                    is_open = bool(ws.status)
                    val = float(ws.pressure)
                    is_ok = (is_open or inc_shut) and bool(np.isfinite(val))
                    values.append(val)
                    valid_mask.append(is_ok)
                    channel_types.append(ch)
                    well_indices.append(j)
                    out_steps.append(s)
            elif ch == "prod_bhp":
                for j in prod_idx:
                    ws = wsols[j]
                    is_open = bool(ws.status)
                    val = float(ws.pressure)
                    is_ok = (is_open or inc_shut) and bool(np.isfinite(val))
                    values.append(val)
                    valid_mask.append(is_ok)
                    channel_types.append(ch)
                    well_indices.append(j)
                    out_steps.append(s)
            elif ch == "inj_qw":
                for j in inj_idx:
                    ws = wsols[j]
                    is_open = bool(ws.status)
                    val = float(ws.qWs) if is_open else 0.0
                    is_ok = (is_open or inc_shut) and bool(np.isfinite(val))
                    values.append(val)
                    valid_mask.append(is_ok)
                    channel_types.append(ch)
                    well_indices.append(j)
                    out_steps.append(s)
            elif ch == "fwct":
                any_open_prod = any(bool(wsols[j].status) for j in prod_idx)
                qw_sum = sum(
                    max(-float(wsols[j].qWs), 0.0)
                    for j in prod_idx
                    if bool(wsols[j].status)
                )
                qo_sum = sum(
                    max(-float(wsols[j].qOs), 0.0)
                    for j in prod_idx
                    if bool(wsols[j].status)
                )
                qliq = qw_sum + qo_sum
                val = (qw_sum / qliq) if qliq > 1e-12 else 0.0
                is_ok = (any_open_prod or inc_shut) and bool(np.isfinite(val))
                values.append(val)
                valid_mask.append(is_ok)
                channel_types.append(ch)
                well_indices.append(-1)
                out_steps.append(s)

    return {
        "values": np.asarray(values, dtype=np.float64),
        "valid_mask": np.asarray(valid_mask, dtype=bool),
        "channel_types": channel_types,
        "well_indices": np.asarray(well_indices, dtype=np.intp),
        "step_indices": np.asarray(out_steps, dtype=np.intp),
    }


def compute_observation_std(
    obs_values: np.ndarray,
    channel_types: Sequence[str],
    obs_spec: WellObservationSpec,
) -> np.ndarray:
    """Return strictly positive observation noise standard deviations (n_d,) in SI units."""
    vals = np.asarray(obs_values, dtype=np.float64).ravel()
    if vals.size != len(channel_types):
        raise ValueError(
            f"obs_values length ({vals.size}) must match channel_types ({len(channel_types)})."
        )

    min_si = max(float(obs_spec.min_sigma_si), 1e-30)
    floor_map = {
        "prod_qo": float(obs_spec.sigma_qo_m3d) / day,
        "prod_qw": float(obs_spec.sigma_qw_m3d) / day,
        "inj_qw": float(obs_spec.sigma_qw_m3d) / day,
        "inj_bhp": float(obs_spec.sigma_bhp_bar) * barsa,
        "prod_bhp": float(obs_spec.sigma_bhp_bar) * barsa,
        "fwct": float(obs_spec.sigma_wct),
    }
    rel_map = {
        "prod_qo": float(obs_spec.rel_sigma_qo),
        "prod_qw": float(obs_spec.rel_sigma_qw),
        "inj_qw": float(obs_spec.rel_sigma_qw),
        "inj_bhp": float(obs_spec.rel_sigma_bhp),
        "prod_bhp": float(obs_spec.rel_sigma_bhp),
        "fwct": 0.0,
    }

    sigma = np.empty(vals.size, dtype=np.float64)
    for i, ch in enumerate(channel_types):
        if ch not in floor_map:
            raise ValueError(f"Unsupported channel type {ch!r}.")
        y_abs = abs(float(vals[i])) if np.isfinite(vals[i]) else 0.0
        sigma[i] = max(min_si, floor_map[ch], rel_map[ch] * y_abs)
    return sigma


def generate_synthetic_observations(
    states_true: Sequence[State],
    obs_spec: WellObservationSpec,
    *,
    seed: int = 123,
    step_indices: Optional[Sequence[int]] = None,
    add_noise: bool = True,
) -> Dict[str, Any]:
    """Generate noisy synthetic observations from true states using RandomState(seed)."""
    ext = extract_well_observations(states_true, obs_spec, step_indices=step_indices)
    d_true = ext["values"]
    sigma = compute_observation_std(d_true, ext["channel_types"], obs_spec)
    if add_noise and d_true.size > 0:
        rng = np.random.RandomState(int(seed))
        d_obs = d_true + sigma * rng.randn(d_true.size)
    else:
        d_obs = d_true.copy()

    return {
        "d_obs": d_obs,
        "d_true": d_true,
        "sigma": sigma,
        "valid_mask": ext["valid_mask"],
        "channel_types": ext["channel_types"],
        "well_indices": ext["well_indices"],
        "step_indices": ext["step_indices"],
    }


def compute_data_mismatch(
    d_sim: np.ndarray,
    d_obs: np.ndarray,
    sigma: np.ndarray,
    valid_mask: Optional[np.ndarray] = None,
) -> float:
    """Normalized dimensionless data mismatch (1/n_valid) * sum(((d_sim - d_obs)/sigma)^2)."""
    ds = np.asarray(d_sim, dtype=np.float64).ravel()
    do = np.asarray(d_obs, dtype=np.float64).ravel()
    sig = np.asarray(sigma, dtype=np.float64).ravel()
    if not (ds.size == do.size == sig.size):
        raise ValueError(
            f"Array lengths must match: d_sim={ds.size}, d_obs={do.size}, sigma={sig.size}."
        )
    if ds.size == 0:
        return 0.0

    mask = (
        np.ones(ds.size, dtype=bool)
        if valid_mask is None
        else np.asarray(valid_mask, dtype=bool).ravel()
    )
    if mask.size != ds.size:
        raise ValueError(
            f"valid_mask length ({mask.size}) must match data length ({ds.size})."
        )
    mask = mask & np.isfinite(do) & np.isfinite(sig) & (sig > 0.0)
    if not np.any(mask):
        return 0.0
    if not np.all(np.isfinite(ds[mask])):
        return float("inf")
    norm_res = (ds[mask] - do[mask]) / sig[mask]
    return float(np.mean(norm_res * norm_res))


def build_graph_localization(
    transform: MemberParameterTransform,
    gpsnet: Any,
    well_indices: Sequence[int],
    channel_types: Optional[Sequence[str]] = None,
    *,
    hop_scale: float = 1.5,
    floor_weight: float = 0.10,
) -> np.ndarray:
    """Build Schur localization matrix (n_param, n_d) from GPSNet interwell hop distances."""
    if hasattr(gpsnet, "graph"):
        g = gpsnet.graph
    elif hasattr(gpsnet, "network"):
        g = gpsnet.network
    else:
        g = gpsnet

    end_nodes = np.asarray(g.end_nodes, dtype=np.intp)
    node_to_well = np.asarray(g.well, dtype=np.intp) if hasattr(g, "well") else None

    w_obs = np.asarray(well_indices, dtype=np.intp).ravel()
    n_d = int(w_obs.size)
    n_p = transform.n_param

    if n_p == 0 or n_d == 0:
        return np.ones((n_p, n_d), dtype=np.float64)

    edge_wells: List[Tuple[int, int]] = []
    max_well = max(transform._nw - 1, int(np.max(w_obs)) if n_d > 0 else 0)
    for row in end_nodes:
        n_u = int(row[0])
        n_v = int(row[1])
        w_u = int(node_to_well[n_u]) if node_to_well is not None else n_u
        w_v = int(node_to_well[n_v]) if node_to_well is not None else n_v
        edge_wells.append((w_u, w_v))
        max_well = max(max_well, w_u, w_v)

    n_wells = max_well + 1
    adj: List[List[int]] = [[] for _ in range(n_wells)]
    for w_u, w_v in edge_wells:
        if w_u != w_v:
            adj[w_u].append(w_v)
            adj[w_v].append(w_u)

    hop_dist = np.full((n_wells, n_wells), np.inf, dtype=np.float64)
    for src in range(n_wells):
        hop_dist[src, src] = 0.0
        q: deque = deque([src])
        while q:
            cur = q.popleft()
            d_next = hop_dist[src, cur] + 1.0
            for nbr in adj[cur]:
                if np.isinf(hop_dist[src, nbr]):
                    hop_dist[src, nbr] = d_next
                    q.append(nbr)

    groups = transform.param_groups
    ent_idx = transform.param_entity_indices
    ch_list = list(channel_types) if channel_types is not None else [""] * n_d
    h_scale = float(hop_scale)
    floor_w = float(floor_weight)

    L = np.ones((n_p, n_d), dtype=np.float64)
    for j in range(n_d):
        wo = int(w_obs[j])
        if wo < 0 or ch_list[j] == "fwct":
            L[:, j] = 1.0
            continue
        for i in range(n_p):
            grp = groups[i]
            idx_e = int(ent_idx[i])
            if grp == "wi":
                d_ij = float(hop_dist[idx_e, wo])
            elif idx_e < len(edge_wells):
                wu, wv = edge_wells[idx_e]
                d_ij = float(min(hop_dist[wu, wo], hop_dist[wv, wo]))
            else:
                d_ij = 0.0

            if d_ij <= 0.0:
                L[i, j] = 1.0
            elif np.isinf(d_ij) or h_scale <= 0.0:
                L[i, j] = floor_w
            else:
                w = float(np.exp(-0.5 * (d_ij / h_scale) ** 2))
                L[i, j] = max(floor_w, w)

    return L


def _apply_rtps_and_floor(
    M_post_v: np.ndarray,
    M_ref_v: Optional[np.ndarray],
    rtps_alpha: float,
    min_std_floor: float,
) -> np.ndarray:
    """Apply RTPS spread inflation (Whitaker & Hamill, 2012) and optional std floor."""
    n_p, n_v = M_post_v.shape
    if n_v < 2:
        return M_post_v

    out = M_post_v.copy()
    rtps_a = float(rtps_alpha)
    floor_s = float(min_std_floor)

    if rtps_a > 0.0 and M_ref_v is not None:
        m_mean = np.mean(out, axis=1, keepdims=True)
        anom = out - m_mean
        std_post = np.std(out, axis=1, ddof=1)
        std_ref = np.std(M_ref_v, axis=1, ddof=1)
        need = (std_post < std_ref) & (std_post > 1e-14)
        if np.any(need):
            factors = np.ones(n_p, dtype=np.float64)
            factors[need] = 1.0 + rtps_a * (
                std_ref[need] - std_post[need]
            ) / np.maximum(std_post[need], 1e-12)
            out = m_mean + factors[:, None] * anom

    if floor_s > 0.0:
        m_mean = np.mean(out, axis=1, keepdims=True)
        anom = out - m_mean
        std_cur = np.std(out, axis=1, ddof=1)
        if M_ref_v is not None:
            std_ref = np.std(M_ref_v, axis=1, ddof=1)
            need_floor = (std_cur < floor_s) & (std_cur > 1e-14) & (std_ref > 1e-14)
        else:
            need_floor = (std_cur < floor_s) & (std_cur > 1e-14)
        if np.any(need_floor):
            scale = np.ones(n_p, dtype=np.float64)
            scale[need_floor] = floor_s / std_cur[need_floor]
            out = m_mean + scale[:, None] * anom

    return out


def esmda_parameter_update(
    M: np.ndarray,
    D: np.ndarray,
    d_obs: np.ndarray,
    sigma: np.ndarray,
    alpha_m: float,
    rng: np.random.RandomState,
    *,
    valid_members: Optional[np.ndarray] = None,
    valid_obs: Optional[np.ndarray] = None,
    sim_valid_masks: Optional[np.ndarray] = None,
    localization_matrix: Optional[np.ndarray] = None,
    svd_trunc: float = 0.9999,
    bounds: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    rtps_alpha: float = 0.0,
    M_prior_for_rtps: Optional[np.ndarray] = None,
    min_std_floor: float = 0.0,
) -> np.ndarray:
    """Single-step Subspace ES-MDA update with optional Woodbury localization & RTPS."""
    M_arr = np.asarray(M, dtype=np.float64)
    D_arr = np.asarray(D, dtype=np.float64)
    do_arr = np.asarray(d_obs, dtype=np.float64).ravel()
    sig_arr = np.asarray(sigma, dtype=np.float64).ravel()

    n_p, n_e = M_arr.shape
    n_d = int(do_arr.size)
    if D_arr.shape != (n_d, n_e):
        raise ValueError(f"Expected D shape {(n_d, n_e)}, got {D_arr.shape}.")
    if sig_arr.size != n_d:
        raise ValueError(f"Expected sigma length {n_d}, got {sig_arr.size}.")

    alpha_f = float(alpha_m)
    if alpha_f <= 0.0:
        raise ValueError(f"alpha_m must be > 0, got {alpha_m}.")

    if localization_matrix is not None:
        L_mat = np.asarray(localization_matrix, dtype=np.float64)
        if L_mat.shape != (n_p, n_d):
            raise ValueError(
                f"Expected localization_matrix shape {(n_p, n_d)}, got {L_mat.shape}."
            )
    else:
        L_mat = None

    if valid_members is None:
        v_mem = np.all(np.isfinite(M_arr), axis=0)
    else:
        v_mem = np.asarray(valid_members, dtype=bool).ravel()
        if v_mem.size != n_e:
            raise ValueError(f"valid_members length ({v_mem.size}) must match N_e ({n_e}).")

    n_v = int(np.count_nonzero(v_mem))
    M_out = M_arr.copy()

    if n_v >= 2 and n_d > 0:
        active_obs = (
            np.ones(n_d, dtype=bool)
            if valid_obs is None
            else np.asarray(valid_obs, dtype=bool).ravel().copy()
        )
        if active_obs.size != n_d:
            raise ValueError(f"valid_obs length ({active_obs.size}) must match n_d ({n_d}).")

        active_obs &= np.isfinite(do_arr) & np.isfinite(sig_arr) & (sig_arr > 0.0)
        active_obs &= np.all(np.isfinite(D_arr[:, v_mem]), axis=1)
        if sim_valid_masks is not None:
            svm = np.asarray(sim_valid_masks, dtype=bool)
            if svm.shape != (n_d, n_e):
                raise ValueError(f"Expected sim_valid_masks shape {(n_d, n_e)}, got {svm.shape}.")
            active_obs &= np.all(svm[:, v_mem], axis=1)

        if np.any(active_obs):
            M_v = M_arr[:, v_mem].copy()
            D_v = D_arr[active_obs][:, v_mem]
            d_o = do_arr[active_obs]
            sig = sig_arr[active_obs]
            n_obs = int(d_o.size)

            m_mean = np.mean(M_v, axis=1, keepdims=True)
            d_mean = np.mean(D_v, axis=1, keepdims=True)
            dM = M_v - m_mean
            dD = D_v - d_mean

            E = rng.randn(n_obs, n_v)
            D_tilde = d_o[:, None] + np.sqrt(alpha_f) * sig[:, None] * E
            r_tilde = (D_tilde - D_v) / sig[:, None]
            dD_tilde = dD / sig[:, None]

            U, s_vals, Vt = np.linalg.svd(dD_tilde, full_matrices=False)
            if s_vals.size > 0 and s_vals[0] > 0.0:
                valid_modes = s_vals > (1e-10 * s_vals[0])
                n_pos = int(np.count_nonzero(valid_modes))
                if n_pos > 0:
                    s_pos = s_vals[:n_pos]
                    s2 = s_pos * s_pos
                    tot_e = float(np.sum(s2))
                    trunc = float(svd_trunc)
                    if trunc >= 1.0 or tot_e <= 0.0:
                        r = n_pos
                    else:
                        cum = np.cumsum(s2) / tot_e
                        r = int(np.searchsorted(cum, trunc, side="left")) + 1
                        r = max(1, min(r, n_pos))

                    U_r = U[:, :r]
                    s_r = s_pos[:r]
                    Vt_r = Vt[:r, :]
                    Ut_r = U_r.T @ r_tilde  # (r, n_v)
                    denom = s_r * s_r + float(n_v - 1) * alpha_f

                    if L_mat is None:
                        coeff = (s_r / denom)[:, None] * Ut_r
                        delta_M = (dM @ Vt_r.T) @ coeff
                    else:
                        L_act = L_mat[:, active_obs]
                        # Use consistent rank-r dD_tilde_r = U_r diag(s_r) Vt_r so Woodbury
                        # matches unlocalized subspace ES-MDA to machine precision when L = ones.
                        C_MD_r = ((dM @ Vt_r.T) * s_r[None, :]) @ U_r.T / float(n_v - 1)
                        C_MD_loc = L_act * C_MD_r
                        w_sub = ((s_r * s_r) / denom)[:, None] * Ut_r
                        resid_corr = r_tilde - (U_r @ w_sub)
                        delta_M = (C_MD_loc @ resid_corr) / alpha_f

                    M_v = M_v + delta_M

            M_ref_v = (
                None if M_prior_for_rtps is None else np.asarray(M_prior_for_rtps, dtype=np.float64)[:, v_mem]
            )
            M_v = _apply_rtps_and_floor(M_v, M_ref_v, rtps_alpha, min_std_floor)
            M_out[:, v_mem] = M_v

    if bounds is not None:
        lo = np.asarray(bounds[0], dtype=np.float64).ravel()
        hi = np.asarray(bounds[1], dtype=np.float64).ravel()
        M_out = np.clip(M_out, lo[:, None], hi[:, None])

    return M_out


def _simulate_assimilation_member(
    member: RealizationMember,
    base_setup: SimulationSetup,
    obs_schedule: Schedule,
    obs_spec: WellObservationSpec,
    obs_step_indices: Optional[Sequence[int]],
    d_obs: np.ndarray,
    sigma: np.ndarray,
    valid_obs_mask: np.ndarray,
) -> Dict[str, Any]:
    """Run isolated forward simulation for one member over ``obs_schedule``."""
    model_m = base_setup.model.copy()
    model_m.operators.pv = np.asarray(member.pv, dtype=np.float64).ravel().copy()
    model_m.operators.T = np.asarray(member.T, dtype=np.float64).ravel().copy()

    sched_m = _copy_schedule(obs_schedule)
    _apply_member_wi_to_schedule(sched_m, member.WI)

    n_steps = int(sched_m.step.val.size)
    n_d = int(d_obs.size)
    adp = FastOilWaterAdapter(model_m)
    _, states, rep = fast_simulate_schedule_ad(
        base_setup.state0.copy(),
        model_m,
        sched_m,
        adapter=adp,
    )
    failed = bool(rep.get("Failure", False)) or (len(states) != n_steps)
    if failed:
        return {
            "failed": True,
            "d_sim": np.full(n_d, np.nan, dtype=np.float64),
            "sim_valid": np.zeros(n_d, dtype=bool),
            "state_end": None,
            "misfit": float("inf"),
        }

    ext = extract_well_observations(
        states, obs_spec, step_indices=obs_step_indices
    )
    d_sim = ext["values"]
    sim_valid = ext["valid_mask"]
    if d_sim.size != n_d:
        raise ValueError(
            f"Simulated observation length ({d_sim.size}) does not match d_obs ({n_d})."
        )
    misfit = compute_data_mismatch(d_sim, d_obs, sigma, valid_obs_mask & sim_valid)
    return {
        "failed": False,
        "d_sim": d_sim,
        "sim_valid": sim_valid,
        "state_end": states[-1] if states else base_setup.state0.copy(),
        "misfit": misfit,
    }


def _evaluate_assimilation_ensemble(
    members: Sequence[RealizationMember],
    base_setup: SimulationSetup,
    obs_schedule: Schedule,
    obs_spec: WellObservationSpec,
    obs_step_indices: Optional[Sequence[int]],
    d_obs: np.ndarray,
    sigma: np.ndarray,
    valid_obs_mask: np.ndarray,
    workers: int,
) -> List[Dict[str, Any]]:
    def _run_one(m: RealizationMember) -> Dict[str, Any]:
        return _simulate_assimilation_member(
            m,
            base_setup,
            obs_schedule,
            obs_spec,
            obs_step_indices,
            d_obs,
            sigma,
            valid_obs_mask,
        )

    if int(workers) > 1 and len(members) > 1:
        with _single_thread_blas():
            with ThreadPoolExecutor(max_workers=min(int(workers), len(members))) as ex:
                return list(ex.map(_run_one, members))
    return [_run_one(m) for m in members]


def assimilate_ensemble_esmda(
    ensemble: GeologicalEnsemble,
    obs_schedule: Schedule,
    d_obs: np.ndarray,
    sigma: np.ndarray,
    obs_spec: WellObservationSpec,
    transform: MemberParameterTransform,
    *,
    indices: Optional[Sequence[int]] = None,
    valid_obs_mask: Optional[np.ndarray] = None,
    obs_step_indices: Optional[Sequence[int]] = None,
    n_mda: int = 4,
    alphas: Optional[Sequence[float]] = None,
    rtps_alpha: float = 0.15,
    min_std_floor: float = 0.02,
    localization_matrix: Optional[np.ndarray] = None,
    svd_trunc: float = 0.9999,
    seed: int = 123,
    workers: int = 1,
    verbose: bool = False,
) -> Dict[str, Any]:
    """Run full Subspace ES-MDA assimilation over historical ``obs_schedule``."""
    t_start = time.perf_counter()

    use_idx = (
        list(range(len(ensemble.members)))
        if indices is None
        else [int(i) for i in indices]
    )
    if len(use_idx) < 1:
        raise ValueError("indices must select at least one ensemble member.")

    d_obs_arr = np.asarray(d_obs, dtype=np.float64).ravel()
    sigma_arr = np.asarray(sigma, dtype=np.float64).ravel()
    n_d = int(d_obs_arr.size)
    if sigma_arr.size != n_d:
        raise ValueError(f"Expected sigma length {n_d}, got {sigma_arr.size}.")
    v_obs = (
        np.ones(n_d, dtype=bool)
        if valid_obs_mask is None
        else np.asarray(valid_obs_mask, dtype=bool).ravel()
    )
    if v_obs.size != n_d:
        raise ValueError(f"Expected valid_obs_mask length {n_d}, got {v_obs.size}.")

    if alphas is None:
        n_a = max(int(n_mda), 1)
        alphas_arr = np.full(n_a, float(n_a), dtype=np.float64)
    else:
        alphas_arr = np.asarray(alphas, dtype=np.float64).ravel()
        n_a = int(alphas_arr.size)
        if n_a < 1 or np.any(alphas_arr <= 0.0):
            raise ValueError("alphas must be a non-empty sequence of positive floats.")

    n_e = len(use_idx)
    templates = [ensemble.members[pos] for pos in use_idx]
    M_prior = transform.encode_ensemble(ensemble, indices=use_idx)
    M_curr = M_prior.copy()
    bounds = transform.log_bounds

    last_good_M = M_prior.copy()
    last_good_state: List[Optional[State]] = [None] * n_e
    last_good_misfit = np.full(n_e, float("inf"), dtype=np.float64)

    rng = np.random.RandomState(int(seed))
    history: List[Dict[str, Any]] = []
    n_failed_per_iter: List[int] = []
    misfit_prior_per_member = np.full(n_e, float("inf"), dtype=np.float64)
    misfit_prior_mean = float("inf")

    for it in range(n_a):
        cand_members = [transform.decode(M_curr[:, j], templates[j]) for j in range(n_e)]
        eval_res = _evaluate_assimilation_ensemble(
            cand_members,
            ensemble.base_setup,
            obs_schedule,
            obs_spec,
            obs_step_indices,
            d_obs_arr,
            sigma_arr,
            v_obs,
            workers=workers,
        )

        D_curr = np.column_stack([r["d_sim"] for r in eval_res]) if n_d > 0 else np.empty((0, n_e), dtype=np.float64)
        sim_valid = (
            np.column_stack([r["sim_valid"] for r in eval_res])
            if n_d > 0
            else np.empty((0, n_e), dtype=bool)
        )
        valid_members = np.array([not r["failed"] for r in eval_res], dtype=bool)
        misfits = np.array([float(r["misfit"]) for r in eval_res], dtype=np.float64)

        for j in range(n_e):
            if valid_members[j]:
                last_good_M[:, j] = M_curr[:, j]
                last_good_state[j] = eval_res[j]["state_end"]
                last_good_misfit[j] = misfits[j]

        if it == 0:
            misfit_prior_per_member = misfits.copy()
            misfit_prior_mean = (
                float(np.mean(misfits[valid_members]))
                if np.any(valid_members)
                else float("inf")
            )

        n_fail = int(np.count_nonzero(~valid_members))
        n_failed_per_iter.append(n_fail)
        mean_mf = (
            float(np.mean(misfits[valid_members]))
            if np.any(valid_members)
            else float("inf")
        )
        spread = (
            float(np.mean(np.std(M_curr, axis=1, ddof=1)))
            if (n_e >= 2 and transform.n_param > 0)
            else 0.0
        )
        history.append(
            {
                "iter": int(it),
                "alpha": float(alphas_arr[it]),
                "n_failed": n_fail,
                "misfit_mean": mean_mf,
                "param_spread": spread,
            }
        )
        if verbose:
            print(
                f"[ES-MDA iter {it + 1}/{n_a}] alpha={alphas_arr[it]:.3f} "
                f"misfit={mean_mf:.4f} spread={spread:.4f} failed={n_fail}/{n_e}"
            )

        M_curr = esmda_parameter_update(
            M_curr,
            D_curr,
            d_obs_arr,
            sigma_arr,
            float(alphas_arr[it]),
            rng,
            valid_members=valid_members,
            valid_obs=v_obs,
            sim_valid_masks=sim_valid,
            localization_matrix=localization_matrix,
            svd_trunc=float(svd_trunc),
            bounds=bounds,
            rtps_alpha=0.0,
            M_prior_for_rtps=None,
            min_std_floor=0.0,
        )

    # Apply RTPS & min_std_floor ONCE post-MDA against M_prior
    if n_e >= 2 and (float(rtps_alpha) > 0.0 or float(min_std_floor) > 0.0):
        M_curr = _apply_rtps_and_floor(
            M_curr, M_prior, float(rtps_alpha), float(min_std_floor)
        )
        M_curr = np.clip(M_curr, bounds[0][:, None], bounds[1][:, None])

    # Final clean posterior evaluation with fallback to last converged iterate
    M_post = M_curr.copy()
    post_members = [transform.decode(M_post[:, j], templates[j]) for j in range(n_e)]
    final_res = _evaluate_assimilation_ensemble(
        post_members,
        ensemble.base_setup,
        obs_schedule,
        obs_spec,
        obs_step_indices,
        d_obs_arr,
        sigma_arr,
        v_obs,
        workers=workers,
    )

    states_end: Dict[int, State] = {}
    misfit_post_per_member = np.full(n_e, float("inf"), dtype=np.float64)
    n_reverted = 0

    for j, pos in enumerate(use_idx):
        if not final_res[j]["failed"]:
            states_end[pos] = final_res[j]["state_end"]
            misfit_post_per_member[j] = float(final_res[j]["misfit"])
        else:
            n_reverted += 1
            M_post[:, j] = last_good_M[:, j]
            if last_good_state[j] is not None:
                states_end[pos] = last_good_state[j]
                misfit_post_per_member[j] = float(last_good_misfit[j])

    ens_post = transform.decode_ensemble(ensemble, M_post, indices=use_idx)
    finite_post = np.isfinite(misfit_post_per_member)
    misfit_post_mean = (
        float(np.mean(misfit_post_per_member[finite_post]))
        if np.any(finite_post)
        else float("inf")
    )
    param_spread_prior = (
        float(np.mean(np.std(M_prior, axis=1, ddof=1)))
        if (n_e >= 2 and transform.n_param > 0)
        else 0.0
    )
    param_spread_post = (
        float(np.mean(np.std(M_post, axis=1, ddof=1)))
        if (n_e >= 2 and transform.n_param > 0)
        else 0.0
    )

    return {
        "ensemble": ens_post,
        "states_end": states_end,
        "M_prior": M_prior,
        "M_post": M_post,
        "misfit_prior_mean": misfit_prior_mean,
        "misfit_post_mean": misfit_post_mean,
        "misfit_prior_per_member": misfit_prior_per_member,
        "misfit_post_per_member": misfit_post_per_member,
        "param_spread_prior": param_spread_prior,
        "param_spread_post": param_spread_post,
        "n_failed_per_iter": n_failed_per_iter,
        "n_reverted": int(n_reverted),
        "alphas": alphas_arr.copy(),
        "history": history,
        "wall_time_s": float(time.perf_counter() - t_start),
    }


__all__ = [
    "WellObservationSpec",
    "MemberParameterTransform",
    "extract_well_observations",
    "compute_observation_std",
    "generate_synthetic_observations",
    "compute_data_mismatch",
    "build_graph_localization",
    "esmda_parameter_update",
    "assimilate_ensemble_esmda",
]
