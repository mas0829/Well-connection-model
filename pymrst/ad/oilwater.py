"""Fully implicit two-phase oil-water AD model and equation assembly.

Ports ``autodiff/ad-blackoil/models/TwoPhaseOilWaterModel.m``,
``autodiff/ad-blackoil/utils/equationsOilWater.m``, and
``autodiff/ad-core/models/facilities/{computeWellContributionsSingleWell,setupWellControlEquationsSingleWell}.m``
from MRST-2026a.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.sparse import csc_matrix

from pymrst.ad.adi import (
    ADI,
    ad_concatenate,
    combine_equations,
    double2adi,
    init_variables_adi,
    is_ad,
    value,
)
from pymrst.ad.operators import OperatorsTPFA, setup_operators_tpfa
from pymrst.core.bc import BC, Source
from pymrst.core.grid import Grid
from pymrst.core.rock import Rock
from pymrst.core.state import State, WellSol
from pymrst.core.well import Well
from pymrst.units import barsa, gravity

ArrayLike = Any


@dataclass
class LinearizedProblem:
    """Linearized residual equations and block AD Jacobians for one Newton step."""

    equations: List[Any]
    types: List[str]
    names: List[str]
    primary_vars: List[str]
    state: State
    dt: float
    meta: Dict[str, Any]

    def assemble(self) -> Tuple[np.ndarray, csc_matrix]:
        """Assemble monolithic residual vector ``r`` and CSC Jacobian ``J``."""
        return combine_equations(self.equations)


class TwoPhaseOilWaterModel:
    """Two-phase immiscible oil-water model using forward sparse AD."""

    def __init__(
        self,
        G: Grid,
        rock: Rock,
        fluid: Any,
        *,
        operators: Optional[OperatorsTPFA] = None,
        grav_vec: Optional[ArrayLike] = None,
        tol_cnv: float = 1e-3,
        tol_mb: float = 1e-7,
        tol_well: float = 1e-6,
        dp_max_rel: float = 0.2,
        dp_max_abs: float = float("inf"),
        ds_max_abs: float = 0.2,
        minimum_pressure: float = -float("inf"),
        maximum_pressure: float = float("inf"),
        use_cnv_convergence: bool = True,
        allow_control_switching: bool = True,
    ) -> None:
        if G.cells.centroids is None:
            raise ValueError("Grid must have computed centroids; call compute_geometry(G) first.")
        self.G = G
        self.rock = rock
        self.fluid = fluid
        self.operators = setup_operators_tpfa(G, rock) if operators is None else operators
        self.gravity_vec = (
            gravity().copy()
            if grav_vec is None
            else np.asarray(grav_vec, dtype=np.float64).ravel()
        )
        self.tol_cnv = float(tol_cnv)
        self.tol_mb = float(tol_mb)
        self.tol_well = float(tol_well)
        self.dp_max_rel = float(dp_max_rel)
        self.dp_max_abs = float(dp_max_abs)
        self.ds_max_abs = float(ds_max_abs)
        self.minimum_pressure = float(minimum_pressure)
        self.maximum_pressure = float(maximum_pressure)
        self.use_cnv_convergence = bool(use_cnv_convergence)
        self.allow_control_switching = bool(allow_control_switching)

        dims = G.griddim
        g_sub = self.gravity_vec[:dims]
        if float(np.linalg.norm(g_sub)) > 0.0 and self.operators.nf > 0:
            self.gdz = self.operators.Grad(G.cells.centroids @ g_sub)
        else:
            self.gdz = np.zeros(self.operators.nf, dtype=np.float64)

    def copy(
        self,
        *,
        operators: Optional[OperatorsTPFA] = None,
        rock: Optional[Rock] = None,
    ) -> "TwoPhaseOilWaterModel":
        """Return a shallow-grid clone with copied ``operators`` and ``rock``."""
        new_rock = rock
        if new_rock is None:
            new_rock = Rock(
                perm=self.rock.perm.copy(),
                poro=self.rock.poro.copy(),
                ntg=None if self.rock.ntg is None else self.rock.ntg.copy(),
                cr=None if self.rock.cr is None else self.rock.cr.copy(),
                pref=None if self.rock.pref is None else self.rock.pref.copy(),
                multipliers=(
                    None
                    if self.rock.multipliers is None
                    else {k: v.copy() for k, v in self.rock.multipliers.items()}
                ),
            )
        new_ops = self.operators.copy() if operators is None else operators
        return TwoPhaseOilWaterModel(
            self.G,
            new_rock,
            self.fluid,
            operators=new_ops,
            grav_vec=self.gravity_vec.copy(),
            tol_cnv=self.tol_cnv,
            tol_mb=self.tol_mb,
            tol_well=self.tol_well,
            dp_max_rel=self.dp_max_rel,
            dp_max_abs=self.dp_max_abs,
            ds_max_abs=self.ds_max_abs,
            minimum_pressure=self.minimum_pressure,
            maximum_pressure=self.maximum_pressure,
            use_cnv_convergence=self.use_cnv_convergence,
            allow_control_switching=self.allow_control_switching,
        )

    def _pore_volume(self, p: Any) -> Any:
        """Evaluate pressure-dependent pore volume ``pv * pvMultR(p)``."""
        pv = self.operators.pv
        pv_mult = getattr(self.fluid, "pvMultR", None)
        if pv_mult is not None:
            return pv * pv_mult(p)
        return pv

    def _kr_oil(self, sO: Any) -> Any:
        """Evaluate oil relative permeability (``krO`` or ``krOW``)."""
        if getattr(self.fluid, "krO", None) is not None:
            return self.fluid.krO(sO)
        return self.fluid.krOW(sO)

    def _apply_bc_and_src(
        self,
        water: Any,
        oil: Any,
        p: Any,
        pW: Any,
        bW: Any,
        bO: Any,
        mobW: Any,
        mobO: Any,
        driving_forces: Dict[str, Any],
    ) -> Tuple[Any, Any]:
        """Add boundary conditions and explicit sources to water/oil equations."""
        G = self.G
        N_all = G.faces.neighbors
        T_all = self.operators.T_all
        pcow_fn = getattr(self.fluid, "pcOW", None)

        bc: Optional[BC] = driving_forces.get("bc")
        if bc is not None and bc.face.size > 0:
            N_bc = N_all[bc.face]
            if not np.all(np.sum(N_bc == -1, axis=1) == 1):
                raise ValueError("Boundary condition applied to internal face.")
            bc_cells = np.max(N_bc, axis=1)
            types = np.asarray([t.lower() for t in bc.type])
            sat_bc = (
                bc.sat
                if bc.sat is not None
                else np.column_stack([np.ones(bc.face.size), np.zeros(bc.face.size)])
            )

            is_press = types == "pressure"
            if np.any(is_press):
                f_p = bc.face[is_press]
                c_p = bc_cells[is_press]
                p_bc = bc.value[is_press]
                t_bc = T_all[f_p]

                g_sub = self.gravity_vec[: G.griddim]
                if float(np.linalg.norm(g_sub)) > 0.0:
                    dz_g = (G.cells.centroids[c_p] - G.faces.centroids[f_p]) @ g_sub
                else:
                    dz_g = np.zeros(f_p.size, dtype=np.float64)

                bW_c = bW[c_p]
                bO_c = bO[c_p]
                rhoW_c = float(self.fluid.rhoWS) * bW_c
                rhoO_c = float(self.fluid.rhoOS) * bO_c
                mobW_c = mobW[c_p]
                mobO_c = mobO[c_p]
                tot_mob = mobW_c + mobO_c

                sw_bc = sat_bc[is_press, 0]
                so_bc = 1.0 - sw_bc
                pW_bc = p_bc - value(pcow_fn(sw_bc)) if pcow_fn is not None else p_bc

                # Positive dp => outflow from cell to boundary
                dpW = (pW[c_p] - pW_bc) - rhoW_c * dz_g
                dpO = (p[c_p] - p_bc) - rhoO_c * dz_g

                in_w = (value(dpW) < 0.0).astype(np.float64)
                out_w = 1.0 - in_w
                in_o = (value(dpO) < 0.0).astype(np.float64)
                out_o = 1.0 - in_o

                qW = t_bc * bW_c * (out_w * mobW_c + in_w * tot_mob * sw_bc) * dpW
                qO = t_bc * bO_c * (out_o * mobO_c + in_o * tot_mob * so_bc) * dpO

                water = _ad_or_vec_add_at(water, c_p, qW)
                oil = _ad_or_vec_add_at(oil, c_p, qO)

            is_flux = types == "flux"
            if np.any(is_flux):
                c_f = bc_cells[is_flux]
                v_f = bc.value[is_flux]  # positive => injection into cell
                sw_f = sat_bc[is_flux, 0]
                so_f = 1.0 - sw_f
                is_in = v_f > 0.0

                bW_c = bW[c_f]
                bO_c = bO[c_f]
                mobW_c = mobW[c_f]
                mobO_c = mobO[c_f]
                tot_mob = mobW_c + mobO_c
                fw_c = mobW_c / tot_mob
                fo_c = mobO_c / tot_mob

                qW_in = -bW_c * sw_f * v_f
                qO_in = -bO_c * so_f * v_f
                qW_out = -bW_c * fw_c * v_f
                qO_out = -bO_c * fo_c * v_f

                in_m = is_in.astype(np.float64)
                out_m = (~is_in).astype(np.float64)
                water = _ad_or_vec_add_at(water, c_f, in_m * qW_in + out_m * qW_out)
                oil = _ad_or_vec_add_at(oil, c_f, in_m * qO_in + out_m * qO_out)

        src: Optional[Source] = driving_forces.get("src")
        if src is not None and src.cell.size > 0:
            c_s = src.cell
            r_s = src.rate
            sat_s = (
                src.sat
                if src.sat is not None
                else np.column_stack([np.ones(c_s.size), np.zeros(c_s.size)])
            )
            sw_s = sat_s[:, 0]
            so_s = 1.0 - sw_s
            is_in = r_s > 0.0

            bW_c = bW[c_s]
            bO_c = bO[c_s]
            mobW_c = mobW[c_s]
            mobO_c = mobO[c_s]
            tot_mob = mobW_c + mobO_c
            fw_c = mobW_c / tot_mob
            fo_c = mobO_c / tot_mob

            qW_in = -bW_c * sw_s * r_s
            qO_in = -bO_c * so_s * r_s
            qW_out = -bW_c * fw_c * r_s
            qO_out = -bO_c * fo_c * r_s

            in_m = is_in.astype(np.float64)
            out_m = (~is_in).astype(np.float64)
            water = _ad_or_vec_add_at(water, c_s, in_m * qW_in + out_m * qW_out)
            oil = _ad_or_vec_add_at(oil, c_s, in_m * qO_in + out_m * qO_out)

        return water, oil

    def _well_cdp(
        self,
        w: Well,
        ws: WellSol,
        bW_c: np.ndarray,
        bO_c: np.ndarray,
        mobW_c: np.ndarray,
        mobO_c: np.ndarray,
    ) -> np.ndarray:
        """Compute segment-wise hydrostatic wellbore pressure drop ``cdp``."""
        g_norm = float(np.linalg.norm(self.gravity_vec[: self.G.griddim]))
        nperf = int(w.cells.size)
        if g_norm == 0.0 or nperf == 0 or not np.any(w.dZ != 0.0):
            return np.zeros(nperf, dtype=np.float64)

        rho_w = float(self.fluid.rhoWS) * bW_c
        rho_o = float(self.fluid.rhoOS) * bO_c
        rho_res = np.column_stack([rho_w, rho_o])

        if (
            w.sign < 0
            and ws.cqs is not None
            and ws.cqs.shape == (nperf, 2)
            and np.any(ws.cqs != 0.0)
            and np.any(ws.flux != 0.0)
        ):
            q_vol_c = ws.flux.copy()
            q_mass_c = ws.cqs[:, 0] * float(self.fluid.rhoWS) + ws.cqs[:, 1] * float(
                self.fluid.rhoOS
            )
            if w.sign != 0:
                xflow = (np.sign(q_mass_c) != w.sign) & (q_mass_c != 0.0)
                if np.any(xflow) and not np.all(xflow):
                    q_mass_c[xflow] = 0.0
                    q_vol_c[xflow] = 0.0
        else:
            wi_val = value(w.WI)
            if w.sign > 0 or (w.type.lower() == "rate" and w.val > 0.0):
                q_ph = np.outer(wi_val, w.compi[:2])
            else:
                q_ph = wi_val[:, None] * np.column_stack([mobW_c, mobO_c])
            q_mass_c = np.sum(q_ph * rho_res, axis=1)
            q_vol_c = np.sum(q_ph, axis=1)

        is_shut = abs(float(np.sum(q_mass_c))) < 1e-20 or not w.status
        if is_shut:
            t_eff = np.maximum(value(w.WI), 1e-16)
            q_approx = t_eff[:, None] * np.column_stack([mobW_c, mobO_c])
            q_sum = np.sum(q_approx, axis=1)
            with np.errstate(divide="ignore", invalid="ignore"):
                rho_mix = np.sum(q_approx * rho_res, axis=1) / q_sum
        else:
            wb_mass = np.abs(np.cumsum(q_mass_c[::-1])[::-1])
            wb_vol = np.abs(np.cumsum(q_vol_c[::-1])[::-1])
            with np.errstate(divide="ignore", invalid="ignore"):
                rho_mix = wb_mass / wb_vol
            rho_mix = np.where(np.isfinite(rho_mix), rho_mix, 0.0)
            for idx in range(nperf - 2, -1, -1):
                if rho_mix[idx] < 1e-8:
                    rho_mix[idx] = rho_mix[idx + 1]

        bad = (rho_mix <= 0.0) | (~np.isfinite(rho_mix))
        if np.all(bad):
            rho_mix = np.full(nperf, float(self.fluid.rhoOS), dtype=np.float64)
        elif np.any(bad):
            rho_mix[bad] = float(np.mean(rho_mix[~bad]))

        dz_seg = np.diff(np.concatenate(([0.0], w.dZ)))
        return np.cumsum(g_norm * rho_mix * dz_seg)

    def _check_well_limit_switch(
        self,
        w: Well,
        ws: WellSol,
        bhp_val: float,
        qws_val: float,
        qos_val: float,
    ) -> bool:
        """Check whether active well violated limits and switch ``ws.type/val``."""
        lims = w.lims
        if not lims or not ws.status:
            return False

        cur_type = ws.type.lower()
        switch_mode: Optional[str] = None
        if w.sign > 0:
            qt = qws_val + qos_val
            checks = (
                ("bhp", lims.get("bhp", float("inf")), bhp_val > lims.get("bhp", float("inf"))),
                ("rate", lims.get("rate", float("inf")), qt > lims.get("rate", float("inf"))),
                ("vrat", lims.get("vrat", -float("inf")), qt < lims.get("vrat", -float("inf"))),
            )
            for mode, lim_val, violated in checks:
                if mode != cur_type and np.isfinite(lim_val) and bool(violated):
                    switch_mode = mode
                    break
        else:
            qt = qws_val + qos_val
            checks = (
                ("bhp", lims.get("bhp", -float("inf")), bhp_val < lims.get("bhp", -float("inf"))),
                ("orat", lims.get("orat", -float("inf")), qos_val < lims.get("orat", -float("inf"))),
                ("lrat", lims.get("lrat", -float("inf")), qt < lims.get("lrat", -float("inf"))),
                ("wrat", lims.get("wrat", -float("inf")), qws_val < lims.get("wrat", -float("inf"))),
            )
            for mode, lim_val, violated in checks:
                if mode != cur_type and np.isfinite(lim_val) and bool(violated):
                    switch_mode = mode
                    break

        if switch_mode is None:
            return False

        ws.type = switch_mode
        ws.val = float(lims[switch_mode])
        return True

    def get_equations(
        self,
        state0: State,
        state: State,
        dt: float,
        driving_forces: Optional[Dict[str, Any]] = None,
        *,
        res_only: bool = False,
        iteration: int = 0,
        reverse_mode: bool = False,
        freeze_controls: bool = False,
    ) -> Tuple[LinearizedProblem, State]:
        """Assemble two-phase oil-water conservation and well control equations."""
        if reverse_mode and res_only:
            raise ValueError("reverse_mode=True requires res_only=False.")

        forces = {} if driving_forces is None else driving_forces
        wells: List[Well] = list(forces.get("W") or [])
        nw = len(wells)

        cur_state = state.copy()
        p_val_init = cur_state.pressure.astype(np.float64, copy=False)
        if len(cur_state.well_sol) != nw:
            new_sols: List[WellSol] = []
            for w in wells:
                wt = w.type.lower()
                p_init = (
                    float(w.val)
                    if wt == "bhp"
                    else float(np.mean(p_val_init[w.cells]))
                )
                qw_init = (
                    float(w.val * w.compi[0])
                    if wt in ("rate", "lrat", "vrat")
                    else (float(w.val) if wt == "wrat" else 0.0)
                )
                qo_init = (
                    float(w.val * w.compi[1])
                    if wt in ("rate", "lrat", "vrat")
                    else (float(w.val) if wt == "orat" else 0.0)
                )
                new_sols.append(
                    WellSol(
                        flux=np.zeros(w.cells.size, dtype=np.float64),
                        pressure=p_init,
                        qWs=qw_init,
                        qOs=qo_init,
                        status=bool(w.status),
                        name=w.name,
                        type=wt,
                        val=float(w.val),
                        sign=int(w.sign),
                        cstatus=w.cstatus.copy(),
                    )
                )
            cur_state.well_sol = new_sols
        elif iteration == 0 and not freeze_controls:
            for k, w in enumerate(wells):
                ws = cur_state.well_sol[k]
                ws.name = w.name
                ws.type = w.type.lower()
                ws.val = float(w.val)
                ws.sign = int(w.sign)
                ws.status = bool(w.status)
                ws.cstatus = w.cstatus.copy()

        p0_val = state0.pressure.astype(np.float64, copy=False)
        sW0_val = state0.s[:, 0].astype(np.float64, copy=False)

        p_val = cur_state.pressure.astype(np.float64, copy=False)
        sW_val = cur_state.s[:, 0].astype(np.float64, copy=False)

        if nw > 0:
            qWs_val = np.array([ws.qWs for ws in cur_state.well_sol], dtype=np.float64)
            qOs_val = np.array([ws.qOs for ws in cur_state.well_sol], dtype=np.float64)
            bhp_val = np.array([ws.pressure for ws in cur_state.well_sol], dtype=np.float64)
            control_switched = False
            if self.allow_control_switching and iteration > 0 and not freeze_controls:
                for k, w in enumerate(wells):
                    ws = cur_state.well_sol[k]
                    if self._check_well_limit_switch(
                        w, ws, float(bhp_val[k]), float(qWs_val[k]), float(qOs_val[k])
                    ):
                        control_switched = True
                        if ws.type == "bhp":
                            bhp_val[k] = ws.val
                            ws.pressure = ws.val
                        elif ws.type in ("rate", "lrat", "vrat"):
                            qWs_val[k] = ws.val * float(w.compi[0])
                            qOs_val[k] = ws.val * float(w.compi[1])
                            ws.qWs = float(qWs_val[k])
                            ws.qOs = float(qOs_val[k])
                        elif ws.type == "wrat":
                            qWs_val[k] = ws.val
                            ws.qWs = ws.val
                        elif ws.type == "orat":
                            qOs_val[k] = ws.val
                            ws.qOs = ws.val

            if reverse_mode:
                zeros_w = np.zeros(nw, dtype=np.float64)
                p0, sW0, _, _, _ = init_variables_adi(
                    p0_val, sW0_val, zeros_w, zeros_w, zeros_w
                )
                p, sW, qWs, qOs, bhp = p_val, sW_val, qWs_val, qOs_val, bhp_val
            elif not res_only:
                p0, sW0 = p0_val, sW0_val
                p, sW, qWs, qOs, bhp = init_variables_adi(
                    p_val, sW_val, qWs_val, qOs_val, bhp_val
                )
            else:
                p0, sW0 = p0_val, sW0_val
                p, sW, qWs, qOs, bhp = p_val, sW_val, qWs_val, qOs_val, bhp_val
            primary_vars = ["pressure", "sW", "qWs", "qOs", "bhp"]
        else:
            control_switched = False
            if reverse_mode:
                p0, sW0 = init_variables_adi(p0_val, sW0_val)
                p, sW = p_val, sW_val
            elif not res_only:
                p0, sW0 = p0_val, sW0_val
                p, sW = init_variables_adi(p_val, sW_val)
            else:
                p0, sW0 = p0_val, sW0_val
                p, sW = p_val, sW_val
            qWs = qOs = bhp = None
            primary_vars = ["pressure", "sW"]

        sO = 1.0 - sW
        sO0 = 1.0 - sW0
        op = self.operators
        pcow_fn = getattr(self.fluid, "pcOW", None)
        pW = p - pcow_fn(sW) if pcow_fn is not None else p
        pW0 = p0 - pcow_fn(sW0) if pcow_fn is not None else p0

        # Current and previous step PVT / pore volumes
        pv = self._pore_volume(p)
        pv0 = self._pore_volume(p0)

        bW = self.fluid.bW(pW)
        bO = self.fluid.bO(p)
        bW0 = self.fluid.bW(pW0)
        bO0 = self.fluid.bO(p0)

        rhoW = float(self.fluid.rhoWS) * bW
        rhoO = float(self.fluid.rhoOS) * bO

        mobW = self.fluid.krW(sW) / self.fluid.muW(pW)
        mobO = self._kr_oil(sO) / self.fluid.muO(p)

        # Face potential differences and single-point upwind fluxes
        dpW = op.Grad(pW) - op.faceAvg(rhoW) * self.gdz
        dpO = op.Grad(p) - op.faceAvg(rhoO) * self.gdz
        upcw = value(dpW) <= 0.0
        upco = value(dpO) <= 0.0

        vW = -op.faceUpstr(upcw, mobW) * op.T * dpW
        vO = -op.faceUpstr(upco, mobO) * op.T * dpO

        bWvW = op.faceUpstr(upcw, bW) * vW
        bOvO = op.faceUpstr(upco, bO) * vO

        water = (1.0 / dt) * (pv * bW * sW - pv0 * bW0 * sW0) + op.Div(bWvW)
        oil = (1.0 / dt) * (pv * bO * sO - pv0 * bO0 * sO0) + op.Div(bOvO)

        if forces.get("bc") is not None or forces.get("src") is not None:
            water, oil = self._apply_bc_and_src(
                water, oil, p, pW, bW, bO, mobW, mobO, forces
            )

        eqs: List[Any] = [water, oil]
        names = ["water", "oil"]
        types = ["cell", "cell"]
        well_ctrl_scales: List[float] = []

        if nw > 0:
            qW_eq_parts = []
            qO_eq_parts = []
            ctrl_eq_parts = []

            for k, w in enumerate(wells):
                wc = w.cells
                ws = cur_state.well_sol[k]
                active_c = (w.cstatus & ws.status).astype(np.float64)
                wi = w.WI * active_c
                if (not freeze_controls and iteration == 0) or ws.cdp is None:
                    cdp = self._well_cdp(
                        w, ws, value(bW[wc]), value(bO[wc]), value(mobW[wc]), value(mobO[wc])
                    )
                    ws.cdp = cdp
                else:
                    cdp = ws.cdp

                bhp_k = bhp[k] if is_ad(bhp) else float(bhp[k])
                qW_k = qWs[k] if is_ad(qWs) else float(qWs[k])
                qO_k = qOs[k] if is_ad(qOs) else float(qOs[k])

                drawdown = p[wc] - (bhp_k + cdp)
                dd_val = value(drawdown)
                conn_inj = dd_val < 0.0

                any_inj = bool(np.any(conn_inj))
                any_prod = bool(np.any(~conn_inj))

                bW_w = bW[wc]
                bO_w = bO[wc]
                mobW_w = mobW[wc]
                mobO_w = mobO[wc]

                cq_ps_w = None
                cq_ps_o = None
                if any_prod:
                    con_eff = (~conn_inj).astype(np.float64) * wi
                    cq_ps_w = -con_eff * bW_w * mobW_w * drawdown
                    cq_ps_o = -con_eff * bO_w * mobO_w * drawdown

                if any_inj:
                    if any_prod and cq_ps_w is not None and cq_ps_o is not None:
                        wb_w = qW_k * float(float(value(qW_k)[0]) > 0.0) - cq_ps_w.sum()
                        wb_o = qO_k * float(float(value(qO_k)[0]) > 0.0) - cq_ps_o.sum()
                        wb_tot = wb_w + wb_o
                        if abs(float(value(wb_tot)[0])) < 1e-20:
                            mix_w, mix_o = float(w.compi[0]), float(w.compi[1])
                        else:
                            mix_w = wb_w / wb_tot
                            mix_o = wb_o / wb_tot
                    else:
                        mix_w, mix_o = float(w.compi[0]), float(w.compi[1])

                    con_inj = conn_inj.astype(np.float64) * wi
                    cqt_i = -con_inj * (mobW_w + mobO_w) * drawdown
                    vol_rat = mix_w / bW_w + mix_o / bO_w
                    cqt_is = cqt_i / vol_rat
                    cq_inj_w = mix_w * cqt_is
                    cq_inj_o = mix_o * cqt_is

                if any_inj and any_prod:
                    cq_s_w = cq_ps_w + cq_inj_w
                    cq_s_o = cq_ps_o + cq_inj_o
                    cq_vol = (
                        -wi * (mobW_w + mobO_w) * drawdown * conn_inj.astype(np.float64)
                        - wi * (mobW_w + mobO_w) * drawdown * (~conn_inj).astype(np.float64)
                    )
                elif any_inj:
                    cq_s_w = cq_inj_w
                    cq_s_o = cq_inj_o
                    cq_vol = -wi * (mobW_w + mobO_w) * drawdown
                else:
                    cq_s_w = cq_ps_w
                    cq_s_o = cq_ps_o
                    cq_vol = -wi * (mobW_w + mobO_w) * drawdown

                ws.flux = value(cq_vol).copy()
                ws.cqs = np.column_stack([value(cq_s_w), value(cq_s_o)])

                if ws.status:
                    eqs[0] = _ad_or_vec_add_at(eqs[0], wc, -cq_s_w)
                    eqs[1] = _ad_or_vec_add_at(eqs[1], wc, -cq_s_o)

                    qW_eq_parts.append(qW_k - cq_s_w.sum())
                    qO_eq_parts.append(qO_k - cq_s_o.sum())

                    w_type = ws.type.lower() if ws.type else w.type.lower()
                    w_val = float(ws.val) if ws.type else float(w.val)
                    if w_val == 0.0 and w_type != "bhp":
                        ctrl_eq_parts.append(qW_k + qO_k)
                        well_ctrl_scales.append(max(float(np.sum(value(pv))) / dt, 1.0))
                    elif w_type == "bhp":
                        ctrl_eq_parts.append(bhp_k - w_val)
                        well_ctrl_scales.append(max(barsa, abs(w_val)))
                    elif w_type in ("rate", "lrat", "vrat", "resv"):
                        ctrl_eq_parts.append(qW_k + qO_k - w_val)
                        well_ctrl_scales.append(max(float(np.sum(value(pv))) / dt, abs(w_val)))
                    elif w_type == "wrat":
                        ctrl_eq_parts.append(qW_k - w_val)
                        well_ctrl_scales.append(max(float(np.sum(value(pv))) / dt, abs(w_val)))
                    elif w_type == "orat":
                        ctrl_eq_parts.append(qO_k - w_val)
                        well_ctrl_scales.append(max(float(np.sum(value(pv))) / dt, abs(w_val)))
                    else:
                        raise ValueError(f"Unsupported well control type {w_type!r}.")
                else:
                    qW_eq_parts.append(qW_k)
                    qO_eq_parts.append(qO_k)
                    ctrl_eq_parts.append((bhp_k - ws.pressure) / barsa)
                    well_ctrl_scales.append(1.0)

            eqs.extend(
                [
                    ad_concatenate(qW_eq_parts),
                    ad_concatenate(qO_eq_parts),
                    ad_concatenate(ctrl_eq_parts),
                ]
            )
            names.extend(["waterWells", "oilWells", "closureWells"])
            types.extend(["perf", "perf", "well"])

        n_flux = (
            self.G.faces.num
            if op.internal_conn.size == self.G.faces.num
            else op.internal_conn.size
        )
        cur_state.flux = np.zeros(n_flux, dtype=np.float64)
        cur_state.flux[op.internal_conn] = value(vW) + value(vO)

        meta = {
            "pv": value(pv),
            "bW": value(bW),
            "bO": value(bO),
            "well_ctrl_scales": np.asarray(well_ctrl_scales, dtype=np.float64),
            "control_switched": control_switched,
        }
        problem = LinearizedProblem(
            equations=eqs,
            types=types,
            names=names,
            primary_vars=primary_vars,
            state=cur_state,
            dt=float(dt),
            meta=meta,
        )
        return problem, cur_state

    def check_convergence(self, problem: LinearizedProblem) -> Tuple[bool, np.ndarray, List[str]]:
        """Evaluate CNV/MB and well residual convergence criteria."""
        dt = problem.dt
        pv = problem.meta["pv"]
        bW = problem.meta["bW"]
        bO = problem.meta["bO"]
        total_pv = float(np.sum(pv))

        res_w = value(problem.equations[0])
        res_o = value(problem.equations[1])

        if self.use_cnv_convergence:
            cnv_w = float(np.max(np.abs(res_w) * dt / (pv * bW)))
            cnv_o = float(np.max(np.abs(res_o) * dt / (pv * bO)))
            mb_w = float(dt * abs(np.sum(res_w)) / np.sum(pv * bW))
            mb_o = float(dt * abs(np.sum(res_o)) / np.sum(pv * bO))

            vals = [cnv_w, cnv_o, mb_w, mb_o]
            tols = [self.tol_cnv, self.tol_cnv, self.tol_mb, self.tol_mb]
            labels = ["CNV_W", "CNV_O", "MB_W", "MB_O"]
        else:
            vals = [
                float(np.max(np.abs(res_w) * dt / pv)),
                float(np.max(np.abs(res_o) * dt / pv)),
            ]
            tols = [self.tol_mb, self.tol_mb]
            labels = ["RES_W", "RES_O"]

        if len(problem.equations) > 2:
            r_qw = value(problem.equations[2])
            r_qo = value(problem.equations[3])
            r_ctrl = value(problem.equations[4])
            scales = problem.meta["well_ctrl_scales"]
            rate_scale = max(total_pv / dt, 1e-30)

            vals.extend(
                [
                    float(np.max(np.abs(r_qw)) / rate_scale),
                    float(np.max(np.abs(r_qo)) / rate_scale),
                    float(np.max(np.abs(r_ctrl) / scales)),
                ]
            )
            tols.extend([self.tol_well, self.tol_well, self.tol_well])
            labels.extend(["waterWells", "oilWells", "closureWells"])

        v_arr = np.asarray(vals, dtype=np.float64)
        t_arr = np.asarray(tols, dtype=np.float64)
        switched = bool(problem.meta.get("control_switched", False))
        return (not switched) and bool(np.all(v_arr < t_arr)), v_arr, labels

    def update_state(
        self,
        state: State,
        problem: LinearizedProblem,
        dx: np.ndarray,
        driving_forces: Optional[Dict[str, Any]] = None,
    ) -> State:
        """Apply damped Newton step ``dx`` to state variables and well solutions."""
        out = state.copy()
        nc = self.G.cells.num
        nw = len(out.well_sol)

        dp = dx[:nc]
        ds = dx[nc : 2 * nc]

        # Relative and absolute pressure step damping
        if np.isfinite(self.dp_max_rel):
            max_rel = self.dp_max_rel * np.maximum(np.abs(out.pressure), barsa)
            dp = np.clip(dp, -max_rel, max_rel)
        if np.isfinite(self.dp_max_abs):
            dp = np.clip(dp, -self.dp_max_abs, self.dp_max_abs)

        # Saturation increment damping
        if np.isfinite(self.ds_max_abs):
            max_ds = float(np.max(np.abs(ds))) if ds.size else 0.0
            if max_ds > self.ds_max_abs:
                ds = ds * (self.ds_max_abs / max_ds)

        out.pressure = np.clip(
            out.pressure + dp, self.minimum_pressure, self.maximum_pressure
        )
        sw_new = np.clip(out.s[:, 0] + ds, 0.0, 1.0)
        out.s[:, 0] = sw_new
        if out.s.shape[1] > 1:
            out.s[:, 1] = 1.0 - sw_new

        if nw > 0:
            offset = 2 * nc
            dqW = dx[offset : offset + nw]
            dqO = dx[offset + nw : offset + 2 * nw]
            dbhp = dx[offset + 2 * nw : offset + 3 * nw]

            for k in range(nw):
                ws = out.well_sol[k]
                ws.qWs = float(ws.qWs + dqW[k])
                ws.qOs = float(ws.qOs + dqO[k])
                d_b = float(dbhp[k])
                if np.isfinite(self.dp_max_rel):
                    max_b = self.dp_max_rel * max(abs(ws.pressure), barsa)
                    d_b = float(np.clip(d_b, -max_b, max_b))
                ws.pressure = float(ws.pressure + d_b)

        return out


def _vec_add_at(vec: np.ndarray, idx: np.ndarray, vals: Any) -> np.ndarray:
    """Out-of-place scatter-add for numeric residual vectors."""
    out = np.asarray(vec, dtype=np.float64).copy()
    np.add.at(out, idx, value(vals))
    return out


def _ad_or_vec_add_at(target: Any, idx: np.ndarray, vals: Any) -> Any:
    """Scatter-add ``vals`` into ``target`` preserving ``ADI`` Jacobians from either operand."""
    if is_ad(target):
        return target.add_at(idx, vals)
    if is_ad(vals):
        return double2adi(target, vals).add_at(idx, vals)
    return _vec_add_at(target, idx, vals)


__all__ = [
    "LinearizedProblem",
    "TwoPhaseOilWaterModel",
]
