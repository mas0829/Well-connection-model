"""GPU-ready PyTorch ``nn.Module`` physics loss and projection layers (optional ``torch``)."""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

from pymrst.ad.adi import value
from pymrst.ad.oilwater import TwoPhaseOilWaterModel
from pymrst.core.state import WellSol
from pymrst.core.well import Well
from pymrst.torch_physics.fluid import CompiledFluidSpec, compile_fluid_spec
from pymrst.torch_physics.residuals import WellLossSpec, extract_well_spec
from pymrst.units import barsa

try:
    import torch
    import torch.nn as nn

    TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover - verified when torch is absent
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    TORCH_AVAILABLE = False

_ModuleBase = nn.Module if TORCH_AVAILABLE else object


def _require_torch() -> None:
    if not TORCH_AVAILABLE:
        raise ImportError(
            "PyTorch is required for TorchADIFluid / PhysicalFeasibilityLayer / "
            "OilWaterPhysicsLoss. Install PyTorch (e.g. `pip install torch`) and retry."
        )


def torch_interp1d(xp: Any, fp: Any, x: Any) -> Any:
    """Vectorized 1D piecewise-linear interpolation with endpoint extrapolation in PyTorch."""
    _require_torch()
    orig_shape = x.shape
    x_flat = x.reshape(-1)
    idx = torch.searchsorted(xp, x_flat, right=True)
    seg = torch.clamp(idx - 1, min=0, max=xp.numel() - 2)
    dx = xp[1:] - xp[:-1]
    slopes = (fp[1:] - fp[:-1]) / dx
    out = fp[seg] + slopes[seg] * (x_flat - xp[seg])
    return out.reshape(orig_shape)


class TorchADIFluid(_ModuleBase):
    """Differentiable PyTorch PVT and relative permeability evaluator."""

    def __init__(
        self,
        fluid_spec: CompiledFluidSpec,
        *,
        dtype: Optional[Any] = None,
    ) -> None:
        _require_torch()
        super().__init__()
        self.spec = fluid_spec
        self._dtype = torch.float64 if dtype is None else dtype

        self.rhoWS = float(fluid_spec.rhoWS)
        self.rhoOS = float(fluid_spec.rhoOS)

        def _reg(name: str, arr: Optional[np.ndarray]) -> None:
            if arr is not None:
                self.register_buffer(name, torch.as_tensor(arr, dtype=self._dtype))

        for attr, name in (
            ("krW_tab", "krW"),
            ("krO_tab", "krO"),
            ("pcOW_tab", "pcOW"),
            ("bw_tab", "bW"),
            ("bo_tab", "bO"),
            ("muw_tab", "muW"),
            ("muo_tab", "muO"),
            ("pvm_tab", "pvM"),
        ):
            tab = getattr(fluid_spec, attr)
            if tab is not None:
                _reg(f"{name}_x", tab[0])
                _reg(f"{name}_y", tab[1])

        if fluid_spec.pvdo_tab is not None:
            _reg("pvdo_p", fluid_spec.pvdo_tab[0])
            _reg("pvdo_invb", fluid_spec.pvdo_tab[1])
            _reg("pvdo_mu", fluid_spec.pvdo_tab[2])

    def bW(self, pw: Any) -> Any:
        sp = self.spec.simple_params
        if sp is not None:
            return sp["bW"] * torch.exp((pw - sp["pRef"]) * sp["cW"])
        if self.spec.pvtw is not None:
            pwr, bwr, cw, _, _ = self.spec.pvtw
            dx = cw * (pw - pwr)
            return (1.0 + dx + 0.5 * (dx * dx)) / bwr
        if hasattr(self, "bW_x"):
            return torch_interp1d(self.bW_x, self.bW_y, pw)
        return torch.ones_like(pw)

    def bO(self, p: Any) -> Any:
        sp = self.spec.simple_params
        if sp is not None:
            return sp["bO"] * torch.exp((p - sp["pRef"]) * sp["cO"])
        if self.spec.pvcdo is not None:
            por, bor, co, _, _ = self.spec.pvcdo
            return torch.exp(co * (p - por)) / bor
        if hasattr(self, "pvdo_p"):
            return torch_interp1d(self.pvdo_p, self.pvdo_invb, p)
        if hasattr(self, "bO_x"):
            return torch_interp1d(self.bO_x, self.bO_y, p)
        return torch.ones_like(p)

    def muW(self, pw: Any) -> Any:
        sp = self.spec.simple_params
        if sp is not None:
            return torch.full_like(pw, float(sp["muW"]))
        if self.spec.pvtw is not None:
            pwr, _, _, muwr, vbw = self.spec.pvtw
            if vbw > 0.0:
                y = -vbw * (pw - pwr)
                return muwr / (1.0 + y + 0.5 * (y * y))
            return torch.full_like(pw, float(muwr))
        if hasattr(self, "muW_x"):
            return torch_interp1d(self.muW_x, self.muW_y, pw)
        return torch.ones_like(pw)

    def muO(self, p: Any) -> Any:
        sp = self.spec.simple_params
        if sp is not None:
            return torch.full_like(p, float(sp["muO"]))
        if self.spec.pvcdo is not None:
            por, _, _, muor, vbo = self.spec.pvcdo
            if vbo != 0.0:
                return muor * torch.exp(vbo * (p - por))
            return torch.full_like(p, float(muor))
        if hasattr(self, "pvdo_p"):
            return torch_interp1d(self.pvdo_p, self.pvdo_mu, p)
        if hasattr(self, "muO_x"):
            return torch_interp1d(self.muO_x, self.muO_y, p)
        return torch.ones_like(p)

    def krW(self, sw: Any) -> Any:
        sp = self.spec.simple_params
        if sp is not None:
            sl, su = sp["s_min_w"], sp["s_max_w"]
            if sl == 0.0 and su == 1.0:
                return torch.pow(torch.clamp(sw, min=0.0), sp["nW"])
            scaled = torch.clamp((sw - sl) / (su - sl), 0.0, 1.0)
            return torch.pow(scaled, sp["nW"])
        if hasattr(self, "krW_x"):
            return torch_interp1d(self.krW_x, self.krW_y, sw)
        return sw

    def krO(self, so: Any) -> Any:
        sp = self.spec.simple_params
        if sp is not None:
            sl, su = sp["s_min_o"], sp["s_max_o"]
            if sl == 0.0 and su == 1.0:
                return torch.pow(torch.clamp(so, min=0.0), sp["nO"])
            scaled = torch.clamp((so - sl) / (su - sl), 0.0, 1.0)
            return torch.pow(scaled, sp["nO"])
        if hasattr(self, "krO_x"):
            return torch_interp1d(self.krO_x, self.krO_y, so)
        return so

    def pcOW(self, sw: Any) -> Any:
        if hasattr(self, "pcOW_x"):
            return torch_interp1d(self.pcOW_x, self.pcOW_y, sw)
        return torch.zeros_like(sw)

    def pvMultR(self, p: Any) -> Any:
        sp = self.spec.simple_params
        if sp is not None:
            cr = sp.get("cR")
            if cr is None:
                return torch.ones_like(p)
            return 1.0 + float(cr) * (p - float(sp["pRef"]))
        if self.spec.rock_params is not None:
            pref, cr = self.spec.rock_params
            dx = cr * (p - pref)
            return 1.0 + dx + 0.5 * (dx * dx)
        if hasattr(self, "pvM_x"):
            return torch_interp1d(self.pvM_x, self.pvM_y, p)
        return torch.ones_like(p)


class PhysicalFeasibilityLayer(_ModuleBase):
    """Hard feasibility projection and active-cell <-> 3D grid packing in PyTorch."""

    def __init__(
        self,
        *,
        p_min: float = 1.0e5,
        p_max: Optional[float] = None,
        sw_min: float = 0.0,
        sw_max: float = 1.0,
        mode: str = "smooth",
        cart_dims: Optional[Tuple[int, ...]] = None,
        active_index_map: Optional[np.ndarray] = None,
    ) -> None:
        _require_torch()
        super().__init__()
        self.p_min = float(p_min)
        self.p_max = None if p_max is None else float(p_max)
        self.sw_min = float(sw_min)
        self.sw_max = float(sw_max)
        self.mode = str(mode).lower()
        self.cart_dims = cart_dims
        if active_index_map is not None:
            self.register_buffer(
                "active_index_map", torch.as_tensor(active_index_map, dtype=torch.long)
            )

    def forward(self, p_raw: Any, sw_raw: Any) -> Tuple[Any, Any]:
        if self.mode == "clip":
            p_out = torch.clamp(p_raw, min=self.p_min, max=self.p_max)
            sw_out = torch.clamp(sw_raw, min=self.sw_min, max=self.sw_max)
            return p_out, sw_out
        sw_out = self.sw_min + (self.sw_max - self.sw_min) * torch.sigmoid(sw_raw)
        if self.p_max is not None:
            p_out = self.p_min + (self.p_max - self.p_min) * torch.sigmoid(p_raw)
        else:
            p_out = self.p_min + torch.nn.functional.softplus(p_raw)
        return p_out, sw_out


class OilWaterPhysicsLoss(_ModuleBase):
    """GPU-ready PyTorch ``nn.Module`` computing ``L_data + L_mass+Darcy + L_Peaceman + L_IC``."""

    def __init__(
        self,
        model: TwoPhaseOilWaterModel,
        fluid_spec: CompiledFluidSpec,
        well_spec: Optional[WellLossSpec] = None,
        *,
        lambda_data: float = 1.0,
        lambda_pde: float = 1.0,
        lambda_well: float = 1.0,
        lambda_ic: float = 1.0,
        dtype: Optional[Any] = None,
    ) -> None:
        _require_torch()
        super().__init__()
        self._dtype = torch.float64 if dtype is None else dtype
        self.fluid = TorchADIFluid(fluid_spec, dtype=self._dtype)
        self.lambda_data = float(lambda_data)
        self.lambda_pde = float(lambda_pde)
        self.lambda_well = float(lambda_well)
        self.lambda_ic = float(lambda_ic)

        op = model.operators
        self.nc = int(op.nc)
        self.nf = int(op.nf)
        self.cart_dims = tuple(int(d) for d in model.G.cart_dims) if model.G.cart_dims else None

        self.register_buffer("N_left", torch.as_tensor(op.N[:, 0], dtype=torch.long))
        self.register_buffer("N_right", torch.as_tensor(op.N[:, 1], dtype=torch.long))
        self.register_buffer("T", torch.as_tensor(value(op.T), dtype=self._dtype))
        self.register_buffer("pv_base", torch.as_tensor(value(op.pv), dtype=self._dtype))
        self.register_buffer("gdz", torch.as_tensor(model.gdz, dtype=self._dtype))
        self.register_buffer(
            "active_index_map", torch.as_tensor(model.G.cells.index_map, dtype=torch.long)
        )

        wspec = extract_well_spec([]) if well_spec is None else well_spec
        self.nw = int(wspec.nw)
        self.n_conn = int(wspec.n_conn)
        self.register_buffer("conn_cells", torch.as_tensor(wspec.conn_cells, dtype=torch.long))
        self.register_buffer(
            "conn_well_idx", torch.as_tensor(wspec.conn_well_idx, dtype=torch.long)
        )
        self.register_buffer("conn_wi", torch.as_tensor(wspec.conn_wi, dtype=self._dtype))
        self.register_buffer("conn_cdp", torch.as_tensor(wspec.conn_cdp, dtype=self._dtype))
        self.register_buffer("w_compi", torch.as_tensor(wspec.w_compi, dtype=self._dtype))
        self.register_buffer("w_type_id", torch.as_tensor(wspec.w_type_id, dtype=torch.long))
        self.register_buffer("w_val", torch.as_tensor(wspec.w_val, dtype=self._dtype))
        self.register_buffer("w_status", torch.as_tensor(wspec.w_status, dtype=torch.bool))

    @classmethod
    def from_model(
        cls,
        model: TwoPhaseOilWaterModel,
        wells: Optional[Sequence[Well]] = None,
        well_sols: Optional[Sequence[WellSol]] = None,
        **kwargs: Any,
    ) -> "OilWaterPhysicsLoss":
        """Build an ``OilWaterPhysicsLoss`` module directly from a ``TwoPhaseOilWaterModel``."""
        f_spec = compile_fluid_spec(model.fluid)
        w_spec = None if wells is None else extract_well_spec(wells, well_sols)
        return cls(model, f_spec, w_spec, **kwargs)

    def unpack_active(self, tensor: Any) -> Any:
        """Accept ``(..., nc)`` or Fortran-ordered ``(..., Nx, Ny, Nz)`` grid tensors."""
        if self.cart_dims is not None and tensor.ndim >= len(self.cart_dims):
            nd = len(self.cart_dims)
            if tuple(tensor.shape[-nd:]) == self.cart_dims and tensor.shape[-1] != self.nc:
                prefix = tensor.shape[:-nd]
                n_cart = int(np.prod(self.cart_dims))
                # Permute trailing dims to flatten Fortran-order consistently
                perm = list(range(tensor.ndim - nd)) + list(range(tensor.ndim - 1, tensor.ndim - nd - 1, -1))
                flat = tensor.permute(*perm).contiguous().reshape(*prefix, n_cart)
                return flat.index_select(-1, self.active_index_map)
        return tensor

    def step_residuals(
        self,
        p: Any,
        sw: Any,
        p0: Any,
        sw0: Any,
        dt: float,
        *,
        qws: Optional[Any] = None,
        qos: Optional[Any] = None,
        bhp: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """Compute differentiable PDE and Peaceman well residuals for one timestep."""
        p = self.unpack_active(p)
        sw = self.unpack_active(sw)
        p0 = self.unpack_active(p0)
        sw0 = self.unpack_active(sw0)

        so = 1.0 - sw
        so0 = 1.0 - sw0
        pw = p - self.fluid.pcOW(sw)
        pw0 = p0 - self.fluid.pcOW(sw0)

        pv = self.pv_base * self.fluid.pvMultR(p)
        pv0 = self.pv_base * self.fluid.pvMultR(p0)

        bW = self.fluid.bW(pw)
        bO = self.fluid.bO(p)
        bW0 = self.fluid.bW(pw0)
        bO0 = self.fluid.bO(p0)

        rhoW = self.fluid.rhoWS * bW
        rhoO = self.fluid.rhoOS * bO
        mobW = self.fluid.krW(sw) / self.fluid.muW(pw)
        mobO = self.fluid.krO(so) / self.fluid.muO(p)

        dt_f = float(dt)
        acc_w = (1.0 / dt_f) * (pv * bW * sw - pv0 * bW0 * sw0)
        acc_o = (1.0 / dt_f) * (pv * bO * so - pv0 * bO0 * so0)

        res_w = acc_w
        res_o = acc_o
        if self.nf > 0:
            pw_l = pw.index_select(-1, self.N_left)
            pw_r = pw.index_select(-1, self.N_right)
            p_l = p.index_select(-1, self.N_left)
            p_r = p.index_select(-1, self.N_right)

            rhoW_avg = 0.5 * (rhoW.index_select(-1, self.N_left) + rhoW.index_select(-1, self.N_right))
            rhoO_avg = 0.5 * (rhoO.index_select(-1, self.N_left) + rhoO.index_select(-1, self.N_right))

            dpW = (pw_r - pw_l) - rhoW_avg * self.gdz
            dpO = (p_r - p_l) - rhoO_avg * self.gdz
            upcw = (dpW.detach() <= 0.0)
            upco = (dpO.detach() <= 0.0)

            mobW_f = torch.where(upcw, mobW.index_select(-1, self.N_left), mobW.index_select(-1, self.N_right))
            mobO_f = torch.where(upco, mobO.index_select(-1, self.N_left), mobO.index_select(-1, self.N_right))
            bW_f = torch.where(upcw, bW.index_select(-1, self.N_left), bW.index_select(-1, self.N_right))
            bO_f = torch.where(upco, bO.index_select(-1, self.N_left), bO.index_select(-1, self.N_right))

            flux_w = -bW_f * mobW_f * self.T * dpW
            flux_o = -bO_f * mobO_f * self.T * dpO

            div_w = torch.zeros_like(res_w)
            div_w = div_w.index_add(-1, self.N_left, flux_w).index_add(-1, self.N_right, -flux_w)
            div_o = torch.zeros_like(res_o)
            div_o = div_o.index_add(-1, self.N_left, flux_o).index_add(-1, self.N_right, -flux_o)
            res_w = res_w + div_w
            res_o = res_o + div_o

        s_qw = s_qo = s_ctrl = torch.empty(*p.shape[:-1], 0, dtype=p.dtype, device=p.device)
        if self.nw > 0 and qws is not None and qos is not None and bhp is not None:
            p_c = p.index_select(-1, self.conn_cells)
            bhp_c = bhp.index_select(-1, self.conn_well_idx)
            dd = p_c - (bhp_c + self.conn_cdp)
            conn_inj = dd.detach() < 0.0

            bW_c = bW.index_select(-1, self.conn_cells)
            bO_c = bO.index_select(-1, self.conn_cells)
            mobW_c = mobW.index_select(-1, self.conn_cells)
            mobO_c = mobO.index_select(-1, self.conn_cells)

            mix_w = self.w_compi[:, 0].index_select(0, self.conn_well_idx)
            mix_o = self.w_compi[:, 1].index_select(0, self.conn_well_idx)
            vol_rat = mix_w / bW_c + mix_o / bO_c

            cq_prod_w = -self.conn_wi * bW_c * mobW_c * dd
            cq_prod_o = -self.conn_wi * bO_c * mobO_c * dd
            cqt_i = -self.conn_wi * (mobW_c + mobO_c) * dd / vol_rat
            cq_inj_w = mix_w * cqt_i
            cq_inj_o = mix_o * cqt_i

            cq_s_w = torch.where(conn_inj, cq_inj_w, cq_prod_w)
            cq_s_o = torch.where(conn_inj, cq_inj_o, cq_prod_o)

            # Apply open well mask on cell sink
            st_c = self.w_status.index_select(0, self.conn_well_idx).to(p.dtype)
            res_w = res_w.index_add(-1, self.conn_cells, -cq_s_w * st_c)
            res_o = res_o.index_add(-1, self.conn_cells, -cq_s_o * st_c)

            sum_w = torch.zeros(*p.shape[:-1], self.nw, dtype=p.dtype, device=p.device)
            sum_w = sum_w.index_add(-1, self.conn_well_idx, cq_s_w)
            sum_o = torch.zeros(*p.shape[:-1], self.nw, dtype=p.dtype, device=p.device)
            sum_o = sum_o.index_add(-1, self.conn_well_idx, cq_s_o)

            r_qw = torch.where(self.w_status, qws - sum_w, qws)
            r_qo = torch.where(self.w_status, qos - sum_o, qos)

            pv_tot = torch.sum(pv0, dim=-1, keepdim=True)
            rate_scale = torch.clamp(pv_tot / dt_f, min=1e-30)

            r_bhp = bhp - self.w_val
            r_lrat = qws + qos - self.w_val
            r_wrat = qws - self.w_val
            r_orat = qos - self.w_val
            r_ctrl = torch.where(
                self.w_type_id == 0,
                r_bhp,
                torch.where(
                    self.w_type_id == 1,
                    r_lrat,
                    torch.where(self.w_type_id == 2, r_wrat, r_orat),
                ),
            )
            bhp_scale = torch.clamp(torch.abs(self.w_val), min=barsa)
            q_scale = torch.maximum(rate_scale, torch.abs(self.w_val))
            ctrl_scale = torch.where(self.w_type_id == 0, bhp_scale, q_scale)

            s_qw = r_qw / rate_scale
            s_qo = r_qo / rate_scale
            s_ctrl = (r_ctrl / ctrl_scale) * self.w_status.to(p.dtype)

        w_scale = dt_f / torch.clamp((pv0 * bW0).detach(), min=1e-30)
        o_scale = dt_f / torch.clamp((pv0 * bO0).detach(), min=1e-30)
        return {
            "cnv_water": res_w * w_scale,
            "cnv_oil": res_o * o_scale,
            "scaled_well_w": s_qw,
            "scaled_well_o": s_qo,
            "scaled_well_ctrl": s_ctrl,
        }

    def forward(
        self,
        p_seq: Any,
        sw_seq: Any,
        *,
        p0: Any,
        sw0: Any,
        dts: Sequence[float],
        qws_seq: Optional[Any] = None,
        qos_seq: Optional[Any] = None,
        bhp_seq: Optional[Any] = None,
        p_data: Optional[Any] = None,
        sw_data: Optional[Any] = None,
        p_ic: Optional[Any] = None,
        sw_ic: Optional[Any] = None,
    ) -> Tuple[Any, Dict[str, Any]]:
        """Evaluate weighted total physics-constrained loss across ``T`` timesteps."""
        p_act = self.unpack_active(p_seq)
        sw_act = self.unpack_active(sw_seq)
        p0_act = self.unpack_active(p0)
        sw0_act = self.unpack_active(sw0)

        n_steps = len(dts)
        loss_pde = p_act.new_zeros(())
        loss_well = p_act.new_zeros(())

        prev_p = p0_act
        prev_sw = sw0_act
        has_wells = self.nw > 0 and qws_seq is not None and qos_seq is not None and bhp_seq is not None

        for t in range(n_steps):
            cur_p = p_act[..., t, :]
            cur_sw = sw_act[..., t, :]
            qwt = qws_seq[..., t, :] if has_wells else None
            qot = qos_seq[..., t, :] if has_wells else None
            bhpt = bhp_seq[..., t, :] if has_wells else None

            res = self.step_residuals(
                cur_p, cur_sw, prev_p, prev_sw, float(dts[t]), qws=qwt, qos=qot, bhp=bhpt
            )
            loss_pde = loss_pde + 0.5 * (
                torch.mean(res["cnv_water"] ** 2) + torch.mean(res["cnv_oil"] ** 2)
            )
            if has_wells:
                loss_well = loss_well + (
                    torch.mean(res["scaled_well_w"] ** 2)
                    + torch.mean(res["scaled_well_o"] ** 2)
                    + torch.mean(res["scaled_well_ctrl"] ** 2)
                )
            prev_p = cur_p
            prev_sw = cur_sw

        loss_pde = loss_pde / float(max(n_steps, 1))
        loss_well = loss_well / float(max(n_steps, 1))

        loss_data = p_act.new_zeros(())
        if p_data is not None and sw_data is not None:
            pd_act = self.unpack_active(p_data)
            sd_act = self.unpack_active(sw_data)
            p_scale = torch.clamp(torch.mean(torch.abs(p0_act.detach())), min=barsa)
            loss_data = torch.mean(((p_act - pd_act) / p_scale) ** 2) + torch.mean((sw_act - sd_act) ** 2)

        loss_ic = p_act.new_zeros(())
        if p_ic is not None and sw_ic is not None:
            pic_act = self.unpack_active(p_ic)
            sic_act = self.unpack_active(sw_ic)
            p_scale = torch.clamp(torch.mean(torch.abs(p0_act.detach())), min=barsa)
            loss_ic = torch.mean(((p0_act - pic_act) / p_scale) ** 2) + torch.mean((sw0_act - sic_act) ** 2)

        total = (
            self.lambda_data * loss_data
            + self.lambda_pde * loss_pde
            + self.lambda_well * loss_well
            + self.lambda_ic * loss_ic
        )
        return total, {
            "total": total,
            "loss_data": loss_data,
            "loss_pde": loss_pde,
            "loss_well": loss_well,
            "loss_ic": loss_ic,
        }


__all__ = [
    "TORCH_AVAILABLE",
    "torch_interp1d",
    "TorchADIFluid",
    "PhysicalFeasibilityLayer",
    "OilWaterPhysicsLoss",
]
