"""Batched MRST-exact oil-water PDE and Peaceman well residual loss (NumPy + SciPy)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from pymrst.ad.adi import combine_equations, value
from pymrst.ad.oilwater import TwoPhaseOilWaterModel
from pymrst.core.state import State, WellSol
from pymrst.core.well import Well
from pymrst.torch_physics.fluid import CompiledFluidSpec, compile_fluid_spec
from pymrst.torch_physics.projection import grid_to_active
from pymrst.units import barsa

ArrayLike = Any
_CTRL_TYPE_TO_ID = {"bhp": 0, "rate": 1, "lrat": 1, "vrat": 1, "resv": 1, "wrat": 2, "orat": 3}


@dataclass
class WellLossSpec:
    """Flattened well topology, indices, controls, and frozen ``cdp`` for residual loss."""

    nw: int
    n_conn: int
    conn_cells: np.ndarray
    conn_well_idx: np.ndarray
    conn_wi: np.ndarray
    conn_cdp: np.ndarray
    conn_active: np.ndarray
    w_compi: np.ndarray  # (nw, 2)
    w_type: List[str]
    w_type_id: np.ndarray  # (nw,)
    w_val: np.ndarray
    w_status: np.ndarray  # bool (nw,)
    w_sign: np.ndarray  # int (nw,)


def extract_well_spec(
    wells: Sequence[Well],
    well_sols: Optional[Sequence[WellSol]] = None,
) -> WellLossSpec:
    """Build flat vectorized ``WellLossSpec`` from ``wells`` and optional ``well_sols``."""
    w_list = list(wells)
    nw = len(w_list)
    if nw == 0:
        return WellLossSpec(
            nw=0,
            n_conn=0,
            conn_cells=np.empty(0, dtype=np.intp),
            conn_well_idx=np.empty(0, dtype=np.intp),
            conn_wi=np.empty(0, dtype=np.float64),
            conn_cdp=np.empty(0, dtype=np.float64),
            conn_active=np.empty(0, dtype=bool),
            w_compi=np.empty((0, 2), dtype=np.float64),
            w_type=[],
            w_type_id=np.empty(0, dtype=np.intp),
            w_val=np.empty(0, dtype=np.float64),
            w_status=np.empty(0, dtype=bool),
            w_sign=np.empty(0, dtype=np.intp),
        )

    c_cells: List[np.ndarray] = []
    c_widx: List[np.ndarray] = []
    c_wi: List[np.ndarray] = []
    c_cdp: List[np.ndarray] = []
    c_act: List[np.ndarray] = []
    w_compi = np.zeros((nw, 2), dtype=np.float64)
    w_types: List[str] = []
    w_type_id = np.zeros(nw, dtype=np.intp)
    w_val = np.zeros(nw, dtype=np.float64)
    w_status = np.zeros(nw, dtype=bool)
    w_sign = np.zeros(nw, dtype=np.intp)

    for k, w in enumerate(w_list):
        ws = None if well_sols is None else well_sols[k]
        status = bool(ws.status) if ws is not None else bool(w.status)
        wt = (ws.type if (ws is not None and ws.type) else w.type).lower()
        val_k = float(ws.val) if (ws is not None and ws.type) else float(w.val)
        nperf = int(w.cells.size)

        c_cells.append(w.cells.astype(np.intp, copy=False))
        c_widx.append(np.full(nperf, k, dtype=np.intp))
        act_k = (w.cstatus & status).astype(bool)
        wi_k = np.asarray(value(w.WI), dtype=np.float64) * act_k.astype(np.float64)
        c_wi.append(wi_k)
        c_act.append(act_k)
        if ws is not None and ws.cdp is not None and ws.cdp.size == nperf:
            c_cdp.append(ws.cdp.astype(np.float64, copy=False))
        else:
            c_cdp.append(np.zeros(nperf, dtype=np.float64))

        w_compi[k] = np.asarray(w.compi[:2], dtype=np.float64)
        w_types.append(wt)
        w_type_id[k] = _CTRL_TYPE_TO_ID.get(wt, 0)
        w_val[k] = val_k
        w_status[k] = status
        w_sign[k] = int(w.sign)

    conn_cells = np.concatenate(c_cells)
    return WellLossSpec(
        nw=nw,
        n_conn=int(conn_cells.size),
        conn_cells=conn_cells,
        conn_well_idx=np.concatenate(c_widx),
        conn_wi=np.concatenate(c_wi),
        conn_cdp=np.concatenate(c_cdp),
        conn_active=np.concatenate(c_act),
        w_compi=w_compi,
        w_type=w_types,
        w_type_id=w_type_id,
        w_val=w_val,
        w_status=w_status,
        w_sign=w_sign,
    )


class OilWaterPhysicsResiduals:
    """Vectorized MRST-exact finite-volume PDE & Peaceman well residual engine."""

    def __init__(
        self,
        model: TwoPhaseOilWaterModel,
        fluid_spec: CompiledFluidSpec,
        well_spec: Optional[WellLossSpec] = None,
        *,
        wells: Optional[Sequence[Well]] = None,
    ) -> None:
        self.model = model
        self.G = model.G
        self.op = model.operators
        self.fluid = fluid_spec
        self.wells = None if wells is None else list(wells)
        self.well_spec = well_spec
        self.nc = int(self.op.nc)
        self.nf = int(self.op.nf)
        self.N = self.op.N
        self.T = value(self.op.T).astype(np.float64, copy=False)
        self.pv_base = value(self.op.pv).astype(np.float64, copy=False)
        self.gdz = np.asarray(model.gdz, dtype=np.float64).ravel()

    @classmethod
    def from_model(
        cls,
        model: TwoPhaseOilWaterModel,
        wells: Optional[Sequence[Well]] = None,
        well_sols: Optional[Sequence[WellSol]] = None,
    ) -> "OilWaterPhysicsResiduals":
        """Construct ``OilWaterPhysicsResiduals`` from a ``TwoPhaseOilWaterModel``."""
        f_spec = compile_fluid_spec(model.fluid)
        w_spec = None if wells is None else extract_well_spec(wells, well_sols)
        return cls(model, f_spec, w_spec, wells=wells)

    def _unpack_cell_field(self, arr: ArrayLike) -> Tuple[np.ndarray, Tuple[int, ...]]:
        """Normalize ``(nc,)``, ``(..., nc)``, or ``(..., *cart_dims)`` to ``(..., nc)``."""
        raw = np.asarray(arr, dtype=np.float64)
        if self.G.cart_dims and raw.ndim >= len(self.G.cart_dims):
            dims = tuple(int(d) for d in self.G.cart_dims)
            if raw.shape[-len(dims) :] == dims and raw.shape[-1] != self.nc:
                raw = grid_to_active(raw, self.G)
        if raw.shape[-1] != self.nc:
            raise ValueError(f"Expected trailing dimension {self.nc}, got shape {raw.shape}.")
        return raw, raw.shape[:-1]

    def _accumulate_flux_divergence(self, v: np.ndarray) -> np.ndarray:
        """Compute ``C.T @ v`` along trailing axis ``(..., nf) -> (..., nc)``."""
        batch_shape = v.shape[:-1]
        if self.nf == 0:
            return np.zeros(batch_shape + (self.nc,), dtype=np.float64)
        if not batch_shape:
            return np.asarray(self.op.C.T @ v, dtype=np.float64).ravel()
        flat_v = v.reshape(-1, self.nf)
        div_flat = flat_v @ self.op.C  # (B*, nf) @ (nf, nc) = (B*, nc)
        return np.asarray(div_flat, dtype=np.float64).reshape(batch_shape + (self.nc,))

    def _compute_well_terms_batched(
        self,
        p: np.ndarray,  # (B, nc)
        bW: np.ndarray,
        bO: np.ndarray,
        mobW: np.ndarray,
        mobO: np.ndarray,
        qws: np.ndarray,  # (B, nw)
        qos: np.ndarray,  # (B, nw)
        bhp: np.ndarray,  # (B, nw)
        wspec: WellLossSpec,
        dt: float,
        pv_total: float,
        p_shut_ref: np.ndarray,  # (B, nw)
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Compute cell source sinks and well residuals matching ``TwoPhaseOilWaterModel``."""
        B = p.shape[0]
        nw = wspec.nw
        sink_w = np.zeros((B, self.nc), dtype=np.float64)
        sink_o = np.zeros((B, self.nc), dtype=np.float64)
        if nw == 0:
            empty = np.empty((B, 0), dtype=np.float64)
            return sink_w, sink_o, empty, empty, empty, np.empty(0, dtype=np.float64)

        r_qw = np.zeros((B, nw), dtype=np.float64)
        r_qo = np.zeros((B, nw), dtype=np.float64)
        r_ctrl = np.zeros((B, nw), dtype=np.float64)
        ctrl_scales = np.ones(nw, dtype=np.float64)

        for k in range(nw):
            mask_c = wspec.conn_well_idx == k
            wc = wspec.conn_cells[mask_c]
            wi = wspec.conn_wi[mask_c][None, :]  # (1, nperf)
            cdp = wspec.conn_cdp[mask_c][None, :]  # (1, nperf)

            drawdown = p[:, wc] - (bhp[:, k : k + 1] + cdp)
            conn_inj = drawdown < 0.0

            bW_w = bW[:, wc]
            bO_w = bO[:, wc]
            mobW_w = mobW[:, wc]
            mobO_w = mobO[:, wc]

            con_prod = (~conn_inj).astype(np.float64) * wi
            cq_ps_w = -con_prod * bW_w * mobW_w * drawdown
            cq_ps_o = -con_prod * bO_w * mobO_w * drawdown

            if np.any(conn_inj):
                has_both = np.any(conn_inj, axis=1, keepdims=True) & np.any(~conn_inj, axis=1, keepdims=True)
                wb_w = qws[:, k : k + 1] * (qws[:, k : k + 1] > 0.0).astype(np.float64) - np.sum(cq_ps_w, axis=1, keepdims=True)
                wb_o = qos[:, k : k + 1] * (qos[:, k : k + 1] > 0.0).astype(np.float64) - np.sum(cq_ps_o, axis=1, keepdims=True)
                wb_tot = wb_w + wb_o
                tiny = np.abs(wb_tot) < 1e-20
                with np.errstate(divide="ignore", invalid="ignore"):
                    mix_w = np.where(has_both & (~tiny), wb_w / wb_tot, float(wspec.w_compi[k, 0]))
                    mix_o = np.where(has_both & (~tiny), wb_o / wb_tot, float(wspec.w_compi[k, 1]))

                con_inj = conn_inj.astype(np.float64) * wi
                cqt_i = -con_inj * (mobW_w + mobO_w) * drawdown
                vol_rat = mix_w / bW_w + mix_o / bO_w
                cqt_is = cqt_i / vol_rat
                cq_inj_w = mix_w * cqt_is
                cq_inj_o = mix_o * cqt_is
                cq_s_w = cq_ps_w + cq_inj_w
                cq_s_o = cq_ps_o + cq_inj_o
            else:
                cq_s_w = cq_ps_w
                cq_s_o = cq_ps_o

            if wspec.w_status[k]:
                # Add -cq_s_* into reservoir cells across batch
                for b_idx in range(B):
                    np.add.at(sink_w[b_idx], wc, -cq_s_w[b_idx])
                    np.add.at(sink_o[b_idx], wc, -cq_s_o[b_idx])

                r_qw[:, k] = qws[:, k] - np.sum(cq_s_w, axis=1)
                r_qo[:, k] = qos[:, k] - np.sum(cq_s_o, axis=1)

                w_type = wspec.w_type[k]
                w_val = float(wspec.w_val[k])
                if w_val == 0.0 and w_type != "bhp":
                    r_ctrl[:, k] = qws[:, k] + qos[:, k]
                    ctrl_scales[k] = max(pv_total / dt, 1.0)
                elif w_type == "bhp":
                    r_ctrl[:, k] = bhp[:, k] - w_val
                    ctrl_scales[k] = max(barsa, abs(w_val))
                elif w_type in ("rate", "lrat", "vrat", "resv"):
                    r_ctrl[:, k] = qws[:, k] + qos[:, k] - w_val
                    ctrl_scales[k] = max(pv_total / dt, abs(w_val))
                elif w_type == "wrat":
                    r_ctrl[:, k] = qws[:, k] - w_val
                    ctrl_scales[k] = max(pv_total / dt, abs(w_val))
                elif w_type == "orat":
                    r_ctrl[:, k] = qos[:, k] - w_val
                    ctrl_scales[k] = max(pv_total / dt, abs(w_val))
                else:
                    raise ValueError(f"Unsupported well control type {w_type!r}.")
            else:
                r_qw[:, k] = qws[:, k]
                r_qo[:, k] = qos[:, k]
                r_ctrl[:, k] = (bhp[:, k] - p_shut_ref[:, k]) / barsa
                ctrl_scales[k] = 1.0

        return sink_w, sink_o, r_qw, r_qo, r_ctrl, ctrl_scales

    def compute_step_residuals(
        self,
        p: ArrayLike,
        sw: ArrayLike,
        p0: ArrayLike,
        sw0: ArrayLike,
        dt: float,
        *,
        qws: Optional[ArrayLike] = None,
        qos: Optional[ArrayLike] = None,
        bhp: Optional[ArrayLike] = None,
        wells: Optional[Sequence[Well]] = None,
        well_sols: Optional[Sequence[WellSol]] = None,
        cdp_override: Optional[ArrayLike] = None,
    ) -> Dict[str, np.ndarray]:
        """Compute exact oil-water PDE and Peaceman well residuals for one timestep."""
        p_arr, batch_shape = self._unpack_cell_field(p)
        sw_arr, sw_shape = self._unpack_cell_field(sw)
        p0_arr, p0_shape = self._unpack_cell_field(p0)
        sw0_arr, sw0_shape = self._unpack_cell_field(sw0)
        if sw_shape != batch_shape:
            raise ValueError("p and sw batch shapes must match.")

        B = int(np.prod(batch_shape)) if batch_shape else 1
        p_b = p_arr.reshape(B, self.nc)
        sw_b = sw_arr.reshape(B, self.nc)
        p0_b = np.broadcast_to(p0_arr, batch_shape + (self.nc,)).reshape(B, self.nc) if p0_shape != batch_shape else p0_arr.reshape(B, self.nc)
        sw0_b = np.broadcast_to(sw0_arr, batch_shape + (self.nc,)).reshape(B, self.nc) if sw0_shape != batch_shape else sw0_arr.reshape(B, self.nc)

        so_b = 1.0 - sw_b
        so0_b = 1.0 - sw0_b

        pw_b = p_b - self.fluid.eval_pcow(sw_b)
        pw0_b = p0_b - self.fluid.eval_pcow(sw0_b)

        pv_b = self.pv_base[None, :] * self.fluid.eval_pv_mult(p_b)
        pv0_b = self.pv_base[None, :] * self.fluid.eval_pv_mult(p0_b)

        bW_b = self.fluid.eval_bw(pw_b)
        bO_b = self.fluid.eval_bo(p_b)
        bW0_b = self.fluid.eval_bw(pw0_b)
        bO0_b = self.fluid.eval_bo(p0_b)

        rhoW_b = float(self.fluid.rhoWS) * bW_b
        rhoO_b = float(self.fluid.rhoOS) * bO_b

        mobW_b = self.fluid.eval_krw(sw_b) / self.fluid.eval_muw(pw_b)
        mobO_b = self.fluid.eval_kro(so_b) / self.fluid.eval_muo(p_b)

        dt_f = float(dt)
        acc_w = (1.0 / dt_f) * (pv_b * bW_b * sw_b - pv0_b * bW0_b * sw0_b)
        acc_o = (1.0 / dt_f) * (pv_b * bO_b * so_b - pv0_b * bO0_b * so0_b)

        if self.nf > 0:
            c0 = self.N[:, 0]
            c1 = self.N[:, 1]
            dpW = (pw_b[:, c1] - pw_b[:, c0]) - 0.5 * (rhoW_b[:, c0] + rhoW_b[:, c1]) * self.gdz[None, :]
            dpO = (p_b[:, c1] - p_b[:, c0]) - 0.5 * (rhoO_b[:, c0] + rhoO_b[:, c1]) * self.gdz[None, :]

            upcw = dpW <= 0.0
            upco = dpO <= 0.0

            mobW_f = np.where(upcw, mobW_b[:, c0], mobW_b[:, c1])
            mobO_f = np.where(upco, mobO_b[:, c0], mobO_b[:, c1])
            bW_f = np.where(upcw, bW_b[:, c0], bW_b[:, c1])
            bO_f = np.where(upco, bO_b[:, c0], bO_b[:, c1])

            vW = -mobW_f * self.T[None, :] * dpW
            vO = -mobO_f * self.T[None, :] * dpO

            div_w = self._accumulate_flux_divergence(bW_f * vW)
            div_o = self._accumulate_flux_divergence(bO_f * vO)
        else:
            div_w = np.zeros_like(acc_w)
            div_o = np.zeros_like(acc_o)

        res_w = acc_w + div_w
        res_o = acc_o + div_o

        use_wells = wells if wells is not None else self.wells
        if use_wells is not None and (wells is not None or well_sols is not None):
            wspec = extract_well_spec(use_wells, well_sols)
        elif self.well_spec is not None:
            wspec = self.well_spec
        else:
            wspec = extract_well_spec([])
        if cdp_override is not None and wspec.n_conn > 0:
            wspec = WellLossSpec(
                nw=wspec.nw,
                n_conn=wspec.n_conn,
                conn_cells=wspec.conn_cells,
                conn_well_idx=wspec.conn_well_idx,
                conn_wi=wspec.conn_wi,
                conn_cdp=np.asarray(cdp_override, dtype=np.float64).ravel(),
                conn_active=wspec.conn_active,
                w_compi=wspec.w_compi,
                w_type=wspec.w_type,
                w_type_id=wspec.w_type_id,
                w_val=wspec.w_val,
                w_status=wspec.w_status,
                w_sign=wspec.w_sign,
            )
        nw = wspec.nw
        if nw > 0:
            if qws is None or qos is None or bhp is None:
                raise ValueError("qws, qos, and bhp must be supplied when wells are active.")
            qws_b = np.asarray(qws, dtype=np.float64).reshape(B, nw)
            qos_b = np.asarray(qos, dtype=np.float64).reshape(B, nw)
            bhp_b = np.asarray(bhp, dtype=np.float64).reshape(B, nw)
            p_shut_ref = (
                np.broadcast_to(
                    np.array([ws.pressure for ws in well_sols], dtype=np.float64), (B, nw)
                )
                if well_sols is not None
                else bhp_b
            )
            pv_tot = float(np.sum(self.pv_base * self.fluid.eval_pv_mult(p0_b[0])))
            sink_w, sink_o, r_qw, r_qo, r_ctrl, ctrl_scales = self._compute_well_terms_batched(
                p_b, bW_b, bO_b, mobW_b, mobO_b, qws_b, qos_b, bhp_b, wspec, dt_f, pv_tot, p_shut_ref
            )
            res_w = res_w + sink_w
            res_o = res_o + sink_o
            rate_scale = max(pv_tot / dt_f, 1e-30)
            s_qw = r_qw / rate_scale
            s_qo = r_qo / rate_scale
            s_ctrl = r_ctrl / ctrl_scales[None, :]
        else:
            r_qw = r_qo = r_ctrl = s_qw = s_qo = s_ctrl = np.empty((B, 0), dtype=np.float64)

        # Static reference CNV weights wrt (p0, sw0) for exact analytical VJP parity
        scale_w = dt_f / np.maximum(pv0_b * bW0_b, 1e-30)
        scale_o = dt_f / np.maximum(pv0_b * bO0_b, 1e-30)
        cnv_w = res_w * scale_w
        cnv_o = res_o * scale_o

        out = {
            "res_water": res_w.reshape(batch_shape + (self.nc,)),
            "res_oil": res_o.reshape(batch_shape + (self.nc,)),
            "cnv_water": cnv_w.reshape(batch_shape + (self.nc,)),
            "cnv_oil": cnv_o.reshape(batch_shape + (self.nc,)),
            "res_well_w": r_qw.reshape(batch_shape + (nw,)),
            "res_well_o": r_qo.reshape(batch_shape + (nw,)),
            "res_well_ctrl": r_ctrl.reshape(batch_shape + (nw,)),
            "scaled_well_w": s_qw.reshape(batch_shape + (nw,)),
            "scaled_well_o": s_qo.reshape(batch_shape + (nw,)),
            "scaled_well_ctrl": s_ctrl.reshape(batch_shape + (nw,)),
        }
        return out

    def compute_loss(
        self,
        p_seq: ArrayLike,
        sw_seq: ArrayLike,
        *,
        p0: ArrayLike,
        sw0: ArrayLike,
        dts: ArrayLike,
        qws_seq: Optional[ArrayLike] = None,
        qos_seq: Optional[ArrayLike] = None,
        bhp_seq: Optional[ArrayLike] = None,
        p_data: Optional[ArrayLike] = None,
        sw_data: Optional[ArrayLike] = None,
        p_ic: Optional[ArrayLike] = None,
        sw_ic: Optional[ArrayLike] = None,
        lambda_data: float = 1.0,
        lambda_pde: float = 1.0,
        lambda_well: float = 1.0,
        lambda_ic: float = 1.0,
        wells_per_step: Optional[Sequence[Sequence[Well]]] = None,
        well_sols_seq: Optional[Sequence[Sequence[WellSol]]] = None,
        well_cdp_seq: Optional[ArrayLike] = None,
    ) -> Dict[str, float]:
        """Evaluate composite physics-constrained surrogate loss over ``T`` steps."""
        p_arr, p_prefix = self._unpack_cell_field(p_seq)
        sw_arr, sw_prefix = self._unpack_cell_field(sw_seq)
        dt_arr = np.asarray(dts, dtype=np.float64).ravel()
        n_steps = int(dt_arr.size)

        if len(p_prefix) == 1:
            if p_prefix[0] != n_steps:
                raise ValueError(f"Expected {n_steps} timesteps, got {p_prefix[0]}.")
            p_bt = p_arr[None, :, :]
            sw_bt = sw_arr[None, :, :]
            has_batch = False
        elif len(p_prefix) == 2:
            if p_prefix[1] != n_steps:
                raise ValueError(f"Expected {n_steps} timesteps, got {p_prefix[1]}.")
            p_bt = p_arr
            sw_bt = sw_arr
            has_batch = True
        else:
            raise ValueError("p_seq must have shape (T, nc) or (B, T, nc) (or 3D grid equivalents).")

        B = p_bt.shape[0]
        p0_arr, _ = self._unpack_cell_field(p0)
        sw0_arr, _ = self._unpack_cell_field(sw0)
        p0_b = np.broadcast_to(p0_arr, (B, self.nc)).copy() if p0_arr.ndim == 1 else p0_arr.reshape(B, self.nc)
        sw0_b = np.broadcast_to(sw0_arr, (B, self.nc)).copy() if sw0_arr.ndim == 1 else sw0_arr.reshape(B, self.nc)

        loss_pde_terms: List[float] = []
        loss_well_terms: List[float] = []
        max_cnv = 0.0

        prev_p = p0_b
        prev_sw = sw0_b
        for t in range(n_steps):
            cur_p = p_bt[:, t, :]
            cur_sw = sw_bt[:, t, :]

            if qws_seq is not None:
                q_shape = (B, -1) if has_batch else (1, -1)
                qwt = np.asarray(qws_seq, dtype=np.float64)[..., t, :].reshape(q_shape)
                qot = np.asarray(qos_seq, dtype=np.float64)[..., t, :].reshape(q_shape)
                bhpt = np.asarray(bhp_seq, dtype=np.float64)[..., t, :].reshape(q_shape)
            else:
                qwt = qot = bhpt = None

            w_t = wells_per_step[t] if wells_per_step is not None else None
            ws_t = well_sols_seq[t] if well_sols_seq is not None else None
            cdp_t = None if well_cdp_seq is None else np.asarray(well_cdp_seq, dtype=np.float64)[t]

            res = self.compute_step_residuals(
                cur_p, cur_sw, prev_p, prev_sw, float(dt_arr[t]),
                qws=qwt, qos=qot, bhp=bhpt, wells=w_t, well_sols=ws_t, cdp_override=cdp_t,
            )
            l_pde_t = 0.5 * (
                float(np.mean(res["cnv_water"] ** 2)) + float(np.mean(res["cnv_oil"] ** 2))
            )
            loss_pde_terms.append(l_pde_t)
            max_cnv = max(
                max_cnv,
                float(np.max(np.abs(res["cnv_water"]))),
                float(np.max(np.abs(res["cnv_oil"]))),
            )

            if res["scaled_well_w"].size > 0:
                l_w_t = float(
                    np.mean(res["scaled_well_w"] ** 2)
                    + np.mean(res["scaled_well_o"] ** 2)
                    + np.mean(res["scaled_well_ctrl"] ** 2)
                )
                loss_well_terms.append(l_w_t)

            prev_p = cur_p
            prev_sw = cur_sw

        loss_pde = float(np.mean(loss_pde_terms)) if loss_pde_terms else 0.0
        loss_well = float(np.mean(loss_well_terms)) if loss_well_terms else 0.0

        loss_data = 0.0
        if p_data is not None and sw_data is not None:
            pd_arr, _ = self._unpack_cell_field(p_data)
            sd_arr, _ = self._unpack_cell_field(sw_data)
            pd_bt = pd_arr[None, :, :] if not has_batch else pd_arr
            sd_bt = sd_arr[None, :, :] if not has_batch else sd_arr
            p_scale = max(float(np.mean(np.abs(p0_b))), barsa)
            loss_data = float(
                np.mean(((p_bt - pd_bt) / p_scale) ** 2) + np.mean((sw_bt - sd_bt) ** 2)
            )

        loss_ic = 0.0
        if p_ic is not None and sw_ic is not None:
            pic_arr, _ = self._unpack_cell_field(p_ic)
            sic_arr, _ = self._unpack_cell_field(sw_ic)
            pic_b = np.broadcast_to(pic_arr, (B, self.nc)) if pic_arr.ndim == 1 else pic_arr.reshape(B, self.nc)
            sic_b = np.broadcast_to(sic_arr, (B, self.nc)) if sic_arr.ndim == 1 else sic_arr.reshape(B, self.nc)
            p_scale = max(float(np.mean(np.abs(p0_b))), barsa)
            loss_ic = float(
                np.mean(((p0_b - pic_b) / p_scale) ** 2) + np.mean((sw0_b - sic_b) ** 2)
            )

        total = (
            float(lambda_data) * loss_data
            + float(lambda_pde) * loss_pde
            + float(lambda_well) * loss_well
            + float(lambda_ic) * loss_ic
        )
        return {
            "total": float(total),
            "loss_data": loss_data,
            "loss_pde": loss_pde,
            "loss_well": loss_well,
            "loss_ic": loss_ic,
            "max_cnv": max_cnv,
        }

    def loss_and_grad(
        self,
        p_seq: ArrayLike,
        sw_seq: ArrayLike,
        *,
        p0: ArrayLike,
        sw0: ArrayLike,
        dts: ArrayLike,
        qws_seq: Optional[ArrayLike] = None,
        qos_seq: Optional[ArrayLike] = None,
        bhp_seq: Optional[ArrayLike] = None,
        wells_per_step: Optional[Sequence[Sequence[Well]]] = None,
        well_sols_seq: Optional[Sequence[Sequence[WellSol]]] = None,
        schedule: Optional[Any] = None,
        lambda_pde: float = 1.0,
        lambda_well: float = 1.0,
    ) -> Tuple[Dict[str, float], Dict[str, np.ndarray]]:
        """Compute exact analytical gradients of ``loss_pde + loss_well`` via sparse AD Jacobians."""
        p_arr, p_prefix = self._unpack_cell_field(p_seq)
        sw_arr, _ = self._unpack_cell_field(sw_seq)
        if len(p_prefix) != 1:
            raise ValueError("loss_and_grad expects a single trajectory (T, nc).")
        p0_arr, _ = self._unpack_cell_field(p0)
        sw0_arr, _ = self._unpack_cell_field(sw0)

        dt_arr = np.asarray(dts, dtype=np.float64).ravel()
        n_steps = int(dt_arr.size)
        if p_arr.shape[0] != n_steps:
            raise ValueError(f"Expected {n_steps} timesteps, got {p_arr.shape[0]}.")

        states_list: List[State] = []
        state_prev = State(
            pressure=p0_arr.copy(),
            flux=np.zeros(0, dtype=np.float64),
            s=np.column_stack([sw0_arr, 1.0 - sw0_arr]),
        )

        # Build State sequence and resolve wells per step
        step_wells: List[List[Well]] = []
        for t in range(n_steps):
            if schedule is not None:
                ctrl_id = int(schedule.step.control[t])
                wt_list = list(schedule.control[ctrl_id].W or [])
            elif wells_per_step is not None:
                wt_list = list(wells_per_step[t])
            else:
                wt_list = []

            if not wt_list and well_sols_seq is not None and len(well_sols_seq[t]) > 0:
                raise ValueError("Pass schedule or wells_per_step alongside well_sols_seq.")
            step_wells.append(wt_list)

        nw = len(step_wells[0]) if step_wells else 0
        for t in range(n_steps):
            ws_t: List[WellSol] = []
            for k in range(nw):
                w_k = step_wells[t][k]
                ws_ref = None if well_sols_seq is None else well_sols_seq[t][k]
                qwk = float(qws_seq[t, k]) if qws_seq is not None else 0.0
                qok = float(qos_seq[t, k]) if qos_seq is not None else 0.0
                bhpk = float(bhp_seq[t, k]) if bhp_seq is not None else float(w_k.val)
                cdp_k = (
                    np.zeros(w_k.cells.size, dtype=np.float64)
                    if (ws_ref is None or ws_ref.cdp is None)
                    else ws_ref.cdp.copy()
                )
                ws_t.append(
                    WellSol(
                        flux=np.zeros(w_k.cells.size, dtype=np.float64),
                        pressure=bhpk,
                        cdp=cdp_k,
                        qWs=qwk,
                        qOs=qok,
                        status=ws_ref.status if ws_ref is not None else w_k.status,
                        name=w_k.name,
                        type=(ws_ref.type if ws_ref is not None and ws_ref.type else w_k.type),
                        val=(ws_ref.val if ws_ref is not None and ws_ref.type else w_k.val),
                        sign=w_k.sign,
                        cstatus=w_k.cstatus.copy(),
                    )
                )
            states_list.append(
                State(
                    pressure=p_arr[t].copy(),
                    flux=np.zeros(0, dtype=np.float64),
                    s=np.column_stack([sw_arr[t], 1.0 - sw_arr[t]]),
                    well_sol=ws_t,
                )
            )

        grad_p = np.zeros_like(p_arr)
        grad_sw = np.zeros_like(sw_arr)
        grad_qws = np.zeros((n_steps, nw), dtype=np.float64)
        grad_qos = np.zeros((n_steps, nw), dtype=np.float64)
        grad_bhp = np.zeros((n_steps, nw), dtype=np.float64)

        loss_pde_acc = 0.0
        loss_well_acc = 0.0
        max_cnv = 0.0

        inv_n_steps = 1.0 / float(n_steps)
        inv_2nc = 1.0 / (2.0 * float(self.nc))
        for t in range(n_steps):
            prev_st = state_prev if t == 0 else states_list[t - 1]
            cur_st = states_list[t]
            dt_t = float(dt_arr[t])
            forces_t = {"W": step_wells[t]} if step_wells[t] else {}

            prob_f, _ = self.model.get_equations(
                prev_st, cur_st, dt_t, forces_t, res_only=False, iteration=1, freeze_controls=True
            )
            r_f, J_f = prob_f.assemble()

            # Static reference weights wrt prev_st matching compute_loss exactly
            pw0_t = prev_st.pressure - self.fluid.eval_pcow(prev_st.s[:, 0])
            pv0_t = self.pv_base * self.fluid.eval_pv_mult(prev_st.pressure)
            bW0_t = self.fluid.eval_bw(pw0_t)
            bO0_t = self.fluid.eval_bo(prev_st.pressure)
            w_scale = dt_t / np.maximum(pv0_t * bW0_t, 1e-30)
            o_scale = dt_t / np.maximum(pv0_t * bO0_t, 1e-30)

            res_w = r_f[: self.nc]
            res_o = r_f[self.nc : 2 * self.nc]
            cnv_w = res_w * w_scale
            cnv_o = res_o * o_scale
            loss_pde_acc += float(lambda_pde) * inv_n_steps * inv_2nc * float(
                np.sum(cnv_w * cnv_w) + np.sum(cnv_o * cnv_o)
            )
            max_cnv = max(max_cnv, float(np.max(np.abs(cnv_w))), float(np.max(np.abs(cnv_o))))

            dL_dr = np.zeros_like(r_f)
            pde_coef = float(lambda_pde) * inv_n_steps / float(self.nc)
            dL_dr[: self.nc] = pde_coef * cnv_w * w_scale
            dL_dr[self.nc : 2 * self.nc] = pde_coef * cnv_o * o_scale

            if nw > 0:
                pv_tot = float(np.sum(pv0_t))
                rate_scale = max(pv_tot / dt_t, 1e-30)
                w_spec_t = extract_well_spec(step_wells[t], cur_st.well_sol)
                ctrl_scales = np.ones(nw, dtype=np.float64)
                for k in range(nw):
                    if w_spec_t.w_status[k]:
                        wt_k = w_spec_t.w_type[k]
                        wv_k = float(w_spec_t.w_val[k])
                        if wt_k == "bhp":
                            ctrl_scales[k] = max(barsa, abs(wv_k))
                        else:
                            ctrl_scales[k] = max(pv_tot / dt_t, 1.0 if wv_k == 0.0 else abs(wv_k))

                r_qw = r_f[2 * self.nc : 2 * self.nc + nw]
                r_qo = r_f[2 * self.nc + nw : 2 * self.nc + 2 * nw]
                r_ctrl = r_f[2 * self.nc + 2 * nw :]
                s_qw = r_qw / rate_scale
                s_qo = r_qo / rate_scale
                s_ctrl = r_ctrl / ctrl_scales

                loss_well_acc += float(lambda_well) * inv_n_steps * float(
                    np.mean(s_qw * s_qw) + np.mean(s_qo * s_qo) + np.mean(s_ctrl * s_ctrl)
                )
                w_coef = 2.0 * float(lambda_well) * inv_n_steps / float(nw)
                dL_dr[2 * self.nc : 2 * self.nc + nw] = w_coef * s_qw / rate_scale
                dL_dr[2 * self.nc + nw : 2 * self.nc + 2 * nw] = w_coef * s_qo / rate_scale
                dL_dr[2 * self.nc + 2 * nw :] = w_coef * s_ctrl / ctrl_scales

            g_curr = np.asarray(J_f.T @ dL_dr, dtype=np.float64).ravel()
            grad_p[t] += g_curr[: self.nc]
            grad_sw[t] += g_curr[self.nc : 2 * self.nc]
            if nw > 0:
                grad_qws[t] += g_curr[2 * self.nc : 2 * self.nc + nw]
                grad_qos[t] += g_curr[2 * self.nc + nw : 2 * self.nc + 2 * nw]
                grad_bhp[t] += g_curr[2 * self.nc + 2 * nw :]

            if t > 0:
                # Reverse-mode contribution from step t residual wrt state_{t-1}
                prob_rev, _ = self.model.get_equations(
                    prev_st, cur_st, dt_t, forces_t, res_only=False, iteration=1, reverse_mode=True, freeze_controls=True
                )
                _, J_rev = prob_rev.assemble()
                g_prev = np.asarray(J_rev.T @ dL_dr, dtype=np.float64).ravel()
                grad_p[t - 1] += g_prev[: self.nc]
                grad_sw[t - 1] += g_prev[self.nc : 2 * self.nc]

        metrics = {
            "total": float(loss_pde_acc + loss_well_acc),
            "loss_pde": float(loss_pde_acc),
            "loss_well": float(loss_well_acc),
            "max_cnv": max_cnv,
        }
        grads = {
            "p_seq": grad_p,
            "sw_seq": grad_sw,
            "qws_seq": grad_qws,
            "qos_seq": grad_qos,
            "bhp_seq": grad_bhp,
        }
        return metrics, grads


__all__ = [
    "WellLossSpec",
    "extract_well_spec",
    "OilWaterPhysicsResiduals",
]
