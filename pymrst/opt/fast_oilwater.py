"""Non-destructive dense vectorized AD & Multi-RHS adjoint engine for small grids.

Designed specifically for interwell pipe-network surrogates (such as 150-cell
GPSNet models) and small 2D/3D test grids where sparse CSC slicing and
``scipy.sparse.vstack`` overhead dominates Newton iteration time.

Produces numerically equivalent residuals, Jacobians, forward trajectories,
and discrete adjoint gradients to :class:`pymrst.ad.oilwater.TwoPhaseOilWaterModel`
and :func:`pymrst.ad.adjoint.compute_gradient_adjoint_ad` without modifying any
core solver files.
"""

from __future__ import annotations

import copy
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.linalg import lu_factor, lu_solve
from scipy.sparse import csc_matrix

from pymrst.ad.adi import ADI, _prepare_table, value
from pymrst.ad.adjoint import _copy_schedule
from pymrst.core.state import State, WellSol
from pymrst.core.well import Well
from pymrst.units import barsa

ArrayLike = Any
FluidFn = Callable[[np.ndarray], Tuple[np.ndarray, np.ndarray]]


def _make_table_eval(xp: ArrayLike, fp: ArrayLike) -> FluidFn:
    """Precompile exact piecewise-linear table evaluator with ``ADI`` derivative parity."""
    x_arr, f_arr, slopes = _prepare_table(xp, fp)
    ext_slopes = np.concatenate((slopes[:1], slopes, slopes[-1:]))
    n_seg_max = int(x_arr.size) - 2

    def _eval(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        xi = np.asarray(x, dtype=np.float64).ravel()
        idx = np.searchsorted(x_arr, xi, side="right")
        seg = np.clip(idx - 1, 0, n_seg_max)
        val = f_arr[seg] + slopes[seg] * (xi - x_arr[seg])
        dy = ext_slopes[idx]
        return val, dy

    return _eval


def _make_ad_fallback(fn: Optional[Callable[[Any], Any]]) -> FluidFn:
    """Wrap any arbitrary callable supporting ``ADI`` into ``(val, der)``."""
    if fn is None:
        return lambda x: (
            np.zeros(x.size, dtype=np.float64),
            np.zeros(x.size, dtype=np.float64),
        )

    def _eval(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        xi = np.asarray(x, dtype=np.float64).ravel()
        n = int(xi.size)
        ad_x = ADI(xi, [csc_matrix((np.ones(n), (np.arange(n), np.arange(n))), shape=(n, n))])
        out = fn(ad_x)
        if isinstance(out, ADI):
            der = np.asarray(out.jac[0].diagonal(), dtype=np.float64).ravel()
            return out.val.astype(np.float64, copy=False), der
        v = value(out)
        if v.size == 1 and n > 1:
            v = np.full(n, float(v[0]), dtype=np.float64)
        return v, np.zeros(n, dtype=np.float64)

    return _eval


def _make_simple_kr(exp_n: float, s_lo: float, s_hi: float) -> FluidFn:
    """Exact NumPy equivalent of ``initSimpleADIFluid`` Corey/clipped Corey ``kr``."""
    if s_lo == 0.0 and s_hi == 1.0:
        if exp_n == 0.0:
            return lambda s: (
                np.ones(s.size, dtype=np.float64),
                np.zeros(s.size, dtype=np.float64),
            )

        def _kr_unclipped(s: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            val = np.power(s, exp_n)
            with np.errstate(divide="ignore", invalid="ignore"):
                der = exp_n * np.power(s, exp_n - 1.0)
            return val, der

        return _kr_unclipped

    span = s_hi - s_lo
    inv_span = 1.0 / span

    def _kr_clipped(s: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        u = (s - s_lo) * inv_span
        in_range = (u >= 0.0) & (u <= 1.0)
        uc = np.clip(u, 0.0, 1.0)
        val = np.power(uc, exp_n)
        if exp_n == 0.0:
            return val, np.zeros(s.size, dtype=np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            du = exp_n * np.power(uc, exp_n - 1.0)
        der = np.where(in_range, du * inv_span, 0.0)
        return val, der

    return _kr_clipped


def _compile_fluid_evaluators(fluid: Any) -> Dict[str, Any]:
    """Compile fast vectorized ``(val, der)`` functions matching ``fluid``."""
    spec = getattr(fluid, "spec", None)
    has_pcow = getattr(fluid, "pcOW", None) is not None
    has_pvmult = getattr(fluid, "pvMultR", None) is not None

    evals: Dict[str, Any] = {
        "has_pcow": has_pcow,
        "has_pvmult": has_pvmult,
        "rhoWS": float(fluid.rhoWS),
        "rhoOS": float(fluid.rhoOS),
    }

    if isinstance(spec, dict) and spec.get("kind") == "deck":
        # Water PVT (PVTW)
        if "pvtw" in spec:
            pwr, bwr, cw, muwr, vbw = spec["pvtw"]
            inv_bwr = 1.0 / bwr

            def _bw(pw: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
                x = cw * (pw - pwr)
                return (1.0 + x + 0.5 * x * x) * inv_bwr, cw * (1.0 + x) * inv_bwr

            if vbw > 0.0:

                def _muw(pw: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
                    y = -vbw * (pw - pwr)
                    denom = 1.0 + y + 0.5 * y * y
                    val = muwr / denom
                    der = muwr * vbw * (1.0 + y) / (denom * denom)
                    return val, der

            else:

                def _muw(pw: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
                    return (
                        np.full(pw.size, muwr, dtype=np.float64),
                        np.zeros(pw.size, dtype=np.float64),
                    )

            evals["bW"] = _bw
            evals["muW"] = _muw
        else:
            evals["bW"] = _make_ad_fallback(fluid.bW)
            evals["muW"] = _make_ad_fallback(fluid.muW)

        # Oil PVT (PVCDO or PVDO)
        if "pvcdo" in spec:
            por, bor, co, muor, vbo = spec["pvcdo"]
            inv_bor = 1.0 / bor

            def _bo(po: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
                val = np.exp(co * (po - por)) * inv_bor
                return val, co * val

            if vbo != 0.0:

                def _muo(po: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
                    val = muor * np.exp(vbo * (po - por))
                    return val, vbo * val

            else:

                def _muo(po: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
                    return (
                        np.full(po.size, muor, dtype=np.float64),
                        np.zeros(po.size, dtype=np.float64),
                    )

            evals["bO"] = _bo
            evals["muO"] = _muo
        elif "pvdo" in spec:
            px, by, my = spec["pvdo"]
            evals["bO"] = _make_table_eval(px, by)
            evals["muO"] = _make_table_eval(px, my)
        else:
            evals["bO"] = _make_ad_fallback(fluid.bO)
            evals["muO"] = _make_ad_fallback(fluid.muO)

        # Rock compressibility (ROCK)
        if "rock" in spec:
            pref, cr = spec["rock"]

            def _pvmult(p: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
                x = cr * (p - pref)
                return 1.0 + x + 0.5 * x * x, cr * (1.0 + x)

            evals["pvMultR"] = _pvmult
        else:
            evals["pvMultR"] = _make_ad_fallback(getattr(fluid, "pvMultR", None))

        # Relative permeability & capillary pressure tables
        if "krW_tab" in spec:
            evals["krW"] = _make_table_eval(*spec["krW_tab"])
        else:
            evals["krW"] = _make_ad_fallback(fluid.krW)

        if "krO_tab" in spec:
            evals["krO"] = _make_table_eval(*spec["krO_tab"])
        else:
            kro_fn = getattr(fluid, "krO", None) or getattr(fluid, "krOW", None)
            evals["krO"] = _make_ad_fallback(kro_fn)

        if "pcOW_tab" in spec and has_pcow:
            evals["pcOW"] = _make_table_eval(*spec["pcOW_tab"])
        else:
            evals["pcOW"] = _make_ad_fallback(getattr(fluid, "pcOW", None))
        return evals

    if isinstance(spec, dict) and spec.get("kind") == "simple":
        phases = str(spec["phases"])
        rho_arr = np.asarray(spec["rho"], dtype=np.float64)
        mu_arr = np.asarray(spec["mu"], dtype=np.float64)
        n_arr = np.asarray(spec["n"], dtype=np.float64)
        b_arr = np.asarray(spec["b"], dtype=np.float64)
        c_arr = np.asarray(spec["c"], dtype=np.float64)
        smin_arr = np.asarray(spec["s_min"], dtype=np.float64)
        p_ref = float(spec["pRef"])
        total_smin = float(np.sum(smin_arr))
        all_smin_zero = bool(np.all(smin_arr == 0.0))

        for ph_key, fluid_key in (("W", "W"), ("O", "O")):
            idx = phases.index(ph_key)
            b_ref = float(b_arr[idx])
            comp = float(c_arr[idx])
            mu_val = float(mu_arr[idx])
            n_exp = float(n_arr[idx])

            if comp == 0.0:

                def _b_const(p: np.ndarray, br: float = b_ref) -> Tuple[np.ndarray, np.ndarray]:
                    return np.full(p.size, br, dtype=np.float64), np.zeros(p.size, dtype=np.float64)

                evals[f"b{fluid_key}"] = _b_const
            else:

                def _b_exp(
                    p: np.ndarray, br: float = b_ref, c_v: float = comp, pr: float = p_ref
                ) -> Tuple[np.ndarray, np.ndarray]:
                    val = br * np.exp((p - pr) * c_v)
                    return val, c_v * val

                evals[f"b{fluid_key}"] = _b_exp

            def _mu_const(p: np.ndarray, mv: float = mu_val) -> Tuple[np.ndarray, np.ndarray]:
                return np.full(p.size, mv, dtype=np.float64), np.zeros(p.size, dtype=np.float64)

            evals[f"mu{fluid_key}"] = _mu_const

            if all_smin_zero:
                evals[f"kr{fluid_key}"] = _make_simple_kr(n_exp, 0.0, 1.0)
            else:
                sl = float(smin_arr[idx])
                su = 1.0 - total_smin + sl
                evals[f"kr{fluid_key}"] = _make_simple_kr(n_exp, sl, su)

        cr_val = spec.get("cR")
        if cr_val is not None:
            cr_f = float(cr_val)
            evals["pvMultR"] = lambda p, cr_s=cr_f, pr_s=p_ref: (
                1.0 + cr_s * (p - pr_s),
                np.full(p.size, cr_s, dtype=np.float64),
            )
        else:
            evals["pvMultR"] = _make_ad_fallback(None)
        evals["pcOW"] = _make_ad_fallback(getattr(fluid, "pcOW", None))
        return evals

    if isinstance(spec, dict) and spec.get("kind") == "relperm_param":
        base_spec = spec.get("base_spec")
        if isinstance(base_spec, dict):
            class _BaseFluidProxy:
                pass

            proxy = _BaseFluidProxy()
            proxy.spec = base_spec
            proxy.rhoWS = fluid.rhoWS
            proxy.rhoOS = fluid.rhoOS
            proxy.bW = fluid.bW
            proxy.bO = fluid.bO
            proxy.muW = fluid.muW
            proxy.muO = fluid.muO
            proxy.pcOW = getattr(fluid, "pcOW", None)
            proxy.pvMultR = getattr(fluid, "pvMultR", None)
            proxy.krW = fluid.krW
            proxy.krO = getattr(fluid, "krO", None)
            proxy.krOW = getattr(fluid, "krOW", None)
            evals = _compile_fluid_evaluators(proxy)
            evals["has_pcow"] = has_pcow
            evals["has_pvmult"] = has_pvmult
        else:
            evals["bW"] = _make_ad_fallback(fluid.bW)
            evals["bO"] = _make_ad_fallback(fluid.bO)
            evals["muW"] = _make_ad_fallback(fluid.muW)
            evals["muO"] = _make_ad_fallback(fluid.muO)
            evals["pcOW"] = _make_ad_fallback(getattr(fluid, "pcOW", None))
            evals["pvMultR"] = _make_ad_fallback(getattr(fluid, "pvMultR", None))

        rp_spec = spec["relperm_spec"]
        rp_vals = spec["relperm_vals"]
        krw_fn, kro_fn = rp_spec.make_kr_evaluators(rp_vals)
        evals["krW"] = krw_fn
        evals["krO"] = kro_fn
        return evals

    # Generic fallback for arbitrary ADIFluid instances
    evals["bW"] = _make_ad_fallback(fluid.bW)
    evals["bO"] = _make_ad_fallback(fluid.bO)
    evals["muW"] = _make_ad_fallback(fluid.muW)
    evals["muO"] = _make_ad_fallback(fluid.muO)
    evals["krW"] = _make_ad_fallback(fluid.krW)
    kro_fn = getattr(fluid, "krO", None) or getattr(fluid, "krOW", None)
    evals["krO"] = _make_ad_fallback(kro_fn)
    evals["pcOW"] = _make_ad_fallback(getattr(fluid, "pcOW", None))
    evals["pvMultR"] = _make_ad_fallback(getattr(fluid, "pvMultR", None))
    return evals


class FastOilWaterAdapter:
    """Dense NumPy vectorized forward + Multi-RHS LU adjoint adapter.

    Wraps an existing :class:`pymrst.ad.oilwater.TwoPhaseOilWaterModel`
    without modifying any core solver module. Dynamically reads
    ``model.operators.pv`` and ``model.operators.T`` so parameter updates
    on ``model`` take effect automatically.
    """

    def __init__(self, model: Any) -> None:
        self.model = model
        self.nc = int(model.G.cells.num)
        op = model.operators
        self.nf = int(op.nf)
        if self.nf > 0:
            self.c1 = np.asarray(op.N[:, 0], dtype=np.intp)
            self.c2 = np.asarray(op.N[:, 1], dtype=np.intp)
        else:
            self.c1 = np.empty(0, dtype=np.intp)
            self.c2 = np.empty(0, dtype=np.intp)
        self.gdz = np.asarray(model.gdz, dtype=np.float64).ravel()
        self.n_flux = (
            int(model.G.faces.num)
            if op.internal_conn.size == model.G.faces.num
            else int(op.internal_conn.size)
        )
        self.internal_conn = np.asarray(op.internal_conn, dtype=bool)
        self.fluid_eval = _compile_fluid_evaluators(model.fluid)
        self.rhoWS = float(self.fluid_eval["rhoWS"])
        self.rhoOS = float(self.fluid_eval["rhoOS"])

    def _eval_pv(self, p: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        pv_base = np.asarray(self.model.operators.pv, dtype=np.float64).ravel()
        if self.fluid_eval["has_pvmult"]:
            pm, dpm = self.fluid_eval["pvMultR"](p)
            return pv_base * pm, pv_base * dpm
        return pv_base, np.zeros(self.nc, dtype=np.float64)

    def _eval_state_props(self, p: np.ndarray, sW: np.ndarray) -> Dict[str, np.ndarray]:
        sO = 1.0 - sW
        if self.fluid_eval["has_pcow"]:
            pc, dpc_dsW = self.fluid_eval["pcOW"](sW)
            pW = p - pc
        else:
            dpc_dsW = np.zeros(self.nc, dtype=np.float64)
            pW = p

        pv, dpv_dp = self._eval_pv(p)
        bW, dbW_dpW = self.fluid_eval["bW"](pW)
        bO, dbO_dp = self.fluid_eval["bO"](p)
        muW, dmuW_dpW = self.fluid_eval["muW"](pW)
        muO, dmuO_dp = self.fluid_eval["muO"](p)
        krW, dkrW_dsW = self.fluid_eval["krW"](sW)
        krO, dkrO_dsO = self.fluid_eval["krO"](sO)

        dbW_dp = dbW_dpW
        dbW_dsW = -dbW_dpW * dpc_dsW

        inv_muW = 1.0 / muW
        inv_muO = 1.0 / muO
        mobW = krW * inv_muW
        mobO = krO * inv_muO

        dmuW_dsW = -dmuW_dpW * dpc_dsW
        dmobW_dp = -(krW * (inv_muW * inv_muW)) * dmuW_dpW
        dmobW_dsW = dkrW_dsW * inv_muW - (krW * (inv_muW * inv_muW)) * dmuW_dsW

        dmobO_dp = -(krO * (inv_muO * inv_muO)) * dmuO_dp
        dmobO_dsW = -dkrO_dsO * inv_muO

        return {
            "pW": pW,
            "dpc_dsW": dpc_dsW,
            "pv": pv,
            "dpv_dp": dpv_dp,
            "bW": bW,
            "dbW_dp": dbW_dp,
            "dbW_dsW": dbW_dsW,
            "bO": bO,
            "dbO_dp": dbO_dp,
            "muW": muW,
            "muO": muO,
            "krW": krW,
            "krO": krO,
            "mobW": mobW,
            "dmobW_dp": dmobW_dp,
            "dmobW_dsW": dmobW_dsW,
            "mobO": mobO,
            "dmobO_dp": dmobO_dp,
            "dmobO_dsW": dmobO_dsW,
            "rhoW": self.rhoWS * bW,
            "drhoW_dp": self.rhoWS * dbW_dp,
            "drhoW_dsW": self.rhoWS * dbW_dsW,
            "rhoO": self.rhoOS * bO,
            "drhoO_dp": self.rhoOS * dbO_dp,
        }

    def assemble_dense(
        self,
        state0: State,
        state: State,
        dt: float,
        forces: Optional[Dict[str, Any]] = None,
        *,
        iteration: int = 0,
        freeze_controls: bool = False,
        trans_override: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, State, Dict[str, Any]]:
        """Assemble residual vector ``r`` and dense Jacobian ``J`` matching ``TwoPhaseOilWaterModel``."""
        use_forces = {} if forces is None else forces
        if use_forces.get("bc") is not None or use_forces.get("src") is not None:
            orig_T = self.model.operators.T
            if trans_override is not None:
                t_ov = np.asarray(trans_override, dtype=np.float64).ravel()
                if t_ov.size != self.nf:
                    raise ValueError(f"trans_override size {t_ov.size} != nf {self.nf}.")
                self.model.operators.T = t_ov
            try:
                prob, cur_state = self.model.get_equations(
                    state0,
                    state,
                    dt,
                    use_forces,
                    res_only=False,
                    iteration=iteration,
                    freeze_controls=freeze_controls,
                )
                r, J_sp = prob.assemble()
            finally:
                if trans_override is not None:
                    self.model.operators.T = orig_T
            meta_out = dict(prob.meta)
            meta_out["nw"] = len(list(use_forces.get("W") or []))
            return r, J_sp.toarray(), cur_state, meta_out

        wells: List[Well] = list(use_forces.get("W") or [])
        nw = len(wells)
        nc = self.nc
        n_tot = 2 * nc + 3 * nw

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
                sign_flipped = (int(ws.sign) != 0) and (int(ws.sign) != int(w.sign))
                ws.name = w.name
                ws.type = w.type.lower()
                ws.val = float(w.val)
                ws.sign = int(w.sign)
                ws.status = bool(w.status)
                ws.cstatus = w.cstatus.copy()
                if sign_flipped:
                    p_cell_mean = float(np.mean(p_val_init[w.cells]))
                    ws.pressure = p_cell_mean + (5.0 * barsa if int(w.sign) > 0 else -5.0 * barsa)
                    if ws.type in ("rate", "lrat", "vrat"):
                        ws.qWs = float(w.val * w.compi[0])
                        ws.qOs = float(w.val * w.compi[1])
                    elif ws.type == "wrat":
                        ws.qWs = float(w.val)
                        ws.qOs = 0.0
                    elif ws.type == "orat":
                        ws.qWs = 0.0
                        ws.qOs = float(w.val)
                    elif ws.type == "bhp":
                        ws.pressure = float(w.val)
                        ws.qWs = 0.0
                        ws.qOs = 0.0

        p0 = state0.pressure.astype(np.float64, copy=False)
        sW0 = state0.s[:, 0].astype(np.float64, copy=False)
        sO0 = 1.0 - sW0

        p = cur_state.pressure.astype(np.float64, copy=False)
        sW = cur_state.s[:, 0].astype(np.float64, copy=False)
        sO = 1.0 - sW

        control_switched = False
        if nw > 0:
            qWs = np.array([ws.qWs for ws in cur_state.well_sol], dtype=np.float64)
            qOs = np.array([ws.qOs for ws in cur_state.well_sol], dtype=np.float64)
            bhp = np.array([ws.pressure for ws in cur_state.well_sol], dtype=np.float64)
            if self.model.allow_control_switching and iteration > 0 and not freeze_controls:
                for k, w in enumerate(wells):
                    ws = cur_state.well_sol[k]
                    if self.model._check_well_limit_switch(
                        w, ws, float(bhp[k]), float(qWs[k]), float(qOs[k])
                    ):
                        control_switched = True
                        if ws.type == "bhp":
                            bhp[k] = ws.val
                            ws.pressure = ws.val
                        elif ws.type in ("rate", "lrat", "vrat"):
                            qWs[k] = ws.val * float(w.compi[0])
                            qOs[k] = ws.val * float(w.compi[1])
                            ws.qWs = float(qWs[k])
                            ws.qOs = float(qOs[k])
                        elif ws.type == "wrat":
                            qWs[k] = ws.val
                            ws.qWs = ws.val
                        elif ws.type == "orat":
                            qOs[k] = ws.val
                            ws.qOs = ws.val
        else:
            qWs = qOs = bhp = np.empty(0, dtype=np.float64)

        # Previous step accumulation quantities
        if self.fluid_eval["has_pcow"]:
            pc0, _ = self.fluid_eval["pcOW"](sW0)
            pW0 = p0 - pc0
        else:
            pW0 = p0
        pv0, _ = self._eval_pv(p0)
        bW0, _ = self.fluid_eval["bW"](pW0)
        bO0, _ = self.fluid_eval["bO"](p0)

        # Current step properties & univariate derivatives
        pr = self._eval_state_props(p, sW)
        pv = pr["pv"]
        bW = pr["bW"]
        bO = pr["bO"]
        mobW = pr["mobW"]
        mobO = pr["mobO"]

        r = np.zeros(n_tot, dtype=np.float64)
        J = np.zeros((n_tot, n_tot), dtype=np.float64)
        inv_dt = 1.0 / float(dt)

        # Accumulation residual & diagonal Jacobian blocks
        r[:nc] = inv_dt * (pv * bW * sW - pv0 * bW0 * sW0)
        r[nc : 2 * nc] = inv_dt * (pv * bO * sO - pv0 * bO0 * sO0)

        diag_idx = np.arange(nc, dtype=np.intp)
        J[diag_idx, diag_idx] = inv_dt * (pr["dpv_dp"] * bW + pv * pr["dbW_dp"]) * sW
        J[diag_idx, nc + diag_idx] = inv_dt * pv * (pr["dbW_dsW"] * sW + bW)
        J[nc + diag_idx, diag_idx] = inv_dt * (pr["dpv_dp"] * bO + pv * pr["dbO_dp"]) * sO
        J[nc + diag_idx, nc + diag_idx] = -inv_dt * pv * bO

        # Internal face TPFA fluxes & Jacobians
        if self.nf > 0:
            c1 = self.c1
            c2 = self.c2
            if trans_override is not None:
                T = np.asarray(trans_override, dtype=np.float64).ravel()
                if T.size != self.nf:
                    raise ValueError(f"trans_override size {T.size} != nf {self.nf}.")
            else:
                T = np.asarray(self.model.operators.T, dtype=np.float64).ravel()
            gdz = self.gdz

            pW = pr["pW"]
            rhoW = pr["rhoW"]
            rhoO = pr["rhoO"]
            dpc = pr["dpc_dsW"]
            drW_dp = pr["drhoW_dp"]
            drW_ds = pr["drhoW_dsW"]
            drO_dp = pr["drhoO_dp"]

            dpW = (pW[c2] - pW[c1]) - 0.5 * (rhoW[c1] + rhoW[c2]) * gdz
            dpO = (p[c2] - p[c1]) - 0.5 * (rhoO[c1] + rhoO[c2]) * gdz
            upcw = dpW <= 0.0
            upco = dpO <= 0.0
            ucw = np.where(upcw, c1, c2)
            uco = np.where(upco, c1, c2)

            vW = -mobW[ucw] * T * dpW
            vO = -mobO[uco] * T * dpO
            bWvW = bW[ucw] * vW
            bOvO = bO[uco] * vO

            np.add.at(r[:nc], c1, bWvW)
            np.add.at(r[:nc], c2, -bWvW)
            np.add.at(r[nc : 2 * nc], c1, bOvO)
            np.add.at(r[nc : 2 * nc], c2, -bOvO)

            # Water flux derivatives wrt (p[c1], p[c2], sW[c1], sW[c2])
            bw_u = bW[ucw]
            mw_u = mobW[ucw]
            cw_f = bw_u * mw_u * T
            dcw_dp_u = (pr["dbW_dp"][ucw] * mw_u + bw_u * pr["dmobW_dp"][ucw]) * T
            dcw_ds_u = (pr["dbW_dsW"][ucw] * mw_u + bw_u * pr["dmobW_dsW"][ucw]) * T

            ddpW_dp1 = -1.0 - 0.5 * drW_dp[c1] * gdz
            ddpW_dp2 = 1.0 - 0.5 * drW_dp[c2] * gdz
            ddpW_ds1 = dpc[c1] - 0.5 * drW_ds[c1] * gdz
            ddpW_ds2 = -dpc[c2] - 0.5 * drW_ds[c2] * gdz

            dbw_dp1 = -cw_f * ddpW_dp1 - np.where(upcw, dcw_dp_u * dpW, 0.0)
            dbw_dp2 = -cw_f * ddpW_dp2 - np.where(~upcw, dcw_dp_u * dpW, 0.0)
            dbw_ds1 = -cw_f * ddpW_ds1 - np.where(upcw, dcw_ds_u * dpW, 0.0)
            dbw_ds2 = -cw_f * ddpW_ds2 - np.where(~upcw, dcw_ds_u * dpW, 0.0)

            np.add.at(J, (c1, c1), dbw_dp1)
            np.add.at(J, (c1, c2), dbw_dp2)
            np.add.at(J, (c2, c1), -dbw_dp1)
            np.add.at(J, (c2, c2), -dbw_dp2)

            np.add.at(J, (c1, nc + c1), dbw_ds1)
            np.add.at(J, (c1, nc + c2), dbw_ds2)
            np.add.at(J, (c2, nc + c1), -dbw_ds1)
            np.add.at(J, (c2, nc + c2), -dbw_ds2)

            # Oil flux derivatives wrt (p[c1], p[c2], sW[c1], sW[c2])
            bo_u = bO[uco]
            mo_u = mobO[uco]
            co_f = bo_u * mo_u * T
            dco_dp_u = (pr["dbO_dp"][uco] * mo_u + bo_u * pr["dmobO_dp"][uco]) * T
            dco_ds_u = (bo_u * pr["dmobO_dsW"][uco]) * T

            ddpO_dp1 = -1.0 - 0.5 * drO_dp[c1] * gdz
            ddpO_dp2 = 1.0 - 0.5 * drO_dp[c2] * gdz

            dbo_dp1 = -co_f * ddpO_dp1 - np.where(upco, dco_dp_u * dpO, 0.0)
            dbo_dp2 = -co_f * ddpO_dp2 - np.where(~upco, dco_dp_u * dpO, 0.0)
            dbo_ds1 = -np.where(upco, dco_ds_u * dpO, 0.0)
            dbo_ds2 = -np.where(~upco, dco_ds_u * dpO, 0.0)

            np.add.at(J, (nc + c1, c1), dbo_dp1)
            np.add.at(J, (nc + c1, c2), dbo_dp2)
            np.add.at(J, (nc + c2, c1), -dbo_dp1)
            np.add.at(J, (nc + c2, c2), -dbo_dp2)

            np.add.at(J, (nc + c1, nc + c1), dbo_ds1)
            np.add.at(J, (nc + c1, nc + c2), dbo_ds2)
            np.add.at(J, (nc + c2, nc + c1), -dbo_ds1)
            np.add.at(J, (nc + c2, nc + c2), -dbo_ds2)
        else:
            vW = np.empty(0, dtype=np.float64)
            vO = np.empty(0, dtype=np.float64)
            bWvW = np.empty(0, dtype=np.float64)
            bOvO = np.empty(0, dtype=np.float64)
            dpW = np.empty(0, dtype=np.float64)
            dpO = np.empty(0, dtype=np.float64)
            ucw = np.empty(0, dtype=np.intp)
            uco = np.empty(0, dtype=np.intp)

        well_ctrl_scales: List[float] = []
        total_pv = float(np.sum(pv))
        rate_scale_base = max(total_pv * inv_dt, 1.0)

        if nw > 0:
            off_qw = 2 * nc
            off_qo = 2 * nc + nw
            off_bhp = 2 * nc + 2 * nw

            for k, w in enumerate(wells):
                wc = w.cells
                ws = cur_state.well_sol[k]
                active_c = (w.cstatus & ws.status).astype(np.float64)
                wi = w.WI * active_c

                if (not freeze_controls and iteration == 0) or ws.cdp is None:
                    cdp = self.model._well_cdp(
                        w, ws, bW[wc], bO[wc], mobW[wc], mobO[wc]
                    )
                    ws.cdp = cdp
                else:
                    cdp = ws.cdp

                bhp_k = float(bhp[k])
                qW_k = float(qWs[k])
                qO_k = float(qOs[k])

                p_w = p[wc]
                bW_w = bW[wc]
                bO_w = bO[wc]
                mobW_w = mobW[wc]
                mobO_w = mobO[wc]

                dbW_dp_w = pr["dbW_dp"][wc]
                dbW_ds_w = pr["dbW_dsW"][wc]
                dbO_dp_w = pr["dbO_dp"][wc]
                dmW_dp_w = pr["dmobW_dp"][wc]
                dmW_ds_w = pr["dmobW_dsW"][wc]
                dmO_dp_w = pr["dmobO_dp"][wc]
                dmO_ds_w = pr["dmobO_dsW"][wc]

                drawdown = p_w - (bhp_k + cdp)
                conn_inj = drawdown < 0.0
                any_inj = bool(np.any(conn_inj))
                any_prod = bool(np.any(~conn_inj))
                nperf = int(wc.size)

                # Accumulate exact perforation derivatives wrt (p[wc], sW[wc], qW_k, qO_k, bhp_k)
                dcqw_dp = np.zeros(nperf, dtype=np.float64)
                dcqw_ds = np.zeros(nperf, dtype=np.float64)
                dcqo_dp = np.zeros(nperf, dtype=np.float64)
                dcqo_ds = np.zeros(nperf, dtype=np.float64)
                # Cross-perforation & well-variable derivatives only needed when any_inj and any_prod
                cross_mat_w = None
                cross_mat_o = None

                if any_prod and not any_inj:
                    con_eff = (~conn_inj).astype(np.float64) * wi
                    bw_mw = bW_w * mobW_w
                    bo_mo = bO_w * mobO_w
                    cq_s_w = -con_eff * bw_mw * drawdown
                    cq_s_o = -con_eff * bo_mo * drawdown
                    cq_vol = -wi * (mobW_w + mobO_w) * drawdown

                    dbwmw_dp = dbW_dp_w * mobW_w + bW_w * dmW_dp_w
                    dbwmw_ds = dbW_ds_w * mobW_w + bW_w * dmW_ds_w
                    dbomo_dp = dbO_dp_w * mobO_w + bO_w * dmO_dp_w
                    dbomo_ds = bO_w * dmO_ds_w

                    dcqw_dp = -con_eff * (dbwmw_dp * drawdown + bw_mw)
                    dcqw_ds = -con_eff * (dbwmw_ds * drawdown)
                    dcqw_dbhp = con_eff * bw_mw

                    dcqo_dp = -con_eff * (dbomo_dp * drawdown + bo_mo)
                    dcqo_ds = -con_eff * (dbomo_ds * drawdown)
                    dcqo_dbhp = con_eff * bo_mo

                    dcqw_dqwk = dcqw_dqok = np.zeros(nperf, dtype=np.float64)
                    dcqo_dqwk = dcqo_dqok = np.zeros(nperf, dtype=np.float64)

                elif any_inj and not any_prod:
                    mix_w, mix_o = float(w.compi[0]), float(w.compi[1])
                    con_inj = conn_inj.astype(np.float64) * wi
                    tot_m = mobW_w + mobO_w
                    dtotm_dp = dmW_dp_w + dmO_dp_w
                    dtotm_ds = dmW_ds_w + dmO_ds_w

                    cqt_i = -con_inj * tot_m * drawdown
                    dcqt_dp = -con_inj * (dtotm_dp * drawdown + tot_m)
                    dcqt_ds = -con_inj * (dtotm_ds * drawdown)
                    dcqt_dbhp = con_inj * tot_m

                    inv_bW = 1.0 / bW_w
                    inv_bO = 1.0 / bO_w
                    vol_rat = mix_w * inv_bW + mix_o * inv_bO
                    inv_vr = 1.0 / vol_rat
                    dvr_dp = -mix_w * (inv_bW * inv_bW) * dbW_dp_w - mix_o * (inv_bO * inv_bO) * dbO_dp_w
                    dvr_ds = -mix_w * (inv_bW * inv_bW) * dbW_ds_w

                    cqt_is = cqt_i * inv_vr
                    dcqtis_dp = dcqt_dp * inv_vr - cqt_i * (inv_vr * inv_vr) * dvr_dp
                    dcqtis_ds = dcqt_ds * inv_vr - cqt_i * (inv_vr * inv_vr) * dvr_ds
                    dcqtis_dbhp = dcqt_dbhp * inv_vr

                    cq_s_w = mix_w * cqt_is
                    cq_s_o = mix_o * cqt_is
                    cq_vol = -wi * tot_m * drawdown

                    dcqw_dp = mix_w * dcqtis_dp
                    dcqw_ds = mix_w * dcqtis_ds
                    dcqw_dbhp = mix_w * dcqtis_dbhp

                    dcqo_dp = mix_o * dcqtis_dp
                    dcqo_ds = mix_o * dcqtis_ds
                    dcqo_dbhp = mix_o * dcqtis_dbhp

                    dcqw_dqwk = dcqw_dqok = np.zeros(nperf, dtype=np.float64)
                    dcqo_dqwk = dcqo_dqok = np.zeros(nperf, dtype=np.float64)

                else:
                    # Mixed injecting + producing perforations: tiny AD over well perforations
                    ad_p, ad_s, ad_qw, ad_qo, ad_bhp = self._well_local_ad(
                        p_w, sW[wc], qW_k, qO_k, bhp_k
                    )
                    (
                        cq_s_w_ad,
                        cq_s_o_ad,
                        cq_vol_ad,
                    ) = self._mixed_well_perfs(
                        w,
                        wi,
                        conn_inj,
                        cdp,
                        ad_p,
                        ad_s,
                        ad_qw,
                        ad_qo,
                        ad_bhp,
                    )
                    cq_s_w = cq_s_w_ad.val
                    cq_s_o = cq_s_o_ad.val
                    cq_vol = cq_vol_ad.val
                    cross_mat_w = np.hstack([j.toarray() for j in cq_s_w_ad.jac])
                    cross_mat_o = np.hstack([j.toarray() for j in cq_s_o_ad.jac])

                ws.flux = cq_vol.copy()
                ws.cqs = np.column_stack([cq_s_w, cq_s_o])

                row_qw = off_qw + k
                row_qo = off_qo + k
                row_ctrl = off_bhp + k

                if ws.status:
                    np.add.at(r[:nc], wc, -cq_s_w)
                    np.add.at(r[nc : 2 * nc], wc, -cq_s_o)

                    r[row_qw] = qW_k - float(np.sum(cq_s_w))
                    r[row_qo] = qO_k - float(np.sum(cq_s_o))

                    if cross_mat_w is None:
                        np.add.at(J, (wc, wc), -dcqw_dp)
                        np.add.at(J, (wc, nc + wc), -dcqw_ds)
                        np.add.at(J, (wc, row_ctrl), -dcqw_dbhp)

                        np.add.at(J, (nc + wc, wc), -dcqo_dp)
                        np.add.at(J, (nc + wc, nc + wc), -dcqo_ds)
                        np.add.at(J, (nc + wc, row_ctrl), -dcqo_dbhp)

                        np.add.at(J, (row_qw, wc), -dcqw_dp)
                        np.add.at(J, (row_qw, nc + wc), -dcqw_ds)
                        J[row_qw, row_qw] += 1.0 - float(np.sum(dcqw_dqwk))
                        J[row_qw, row_qo] += -float(np.sum(dcqw_dqok))
                        J[row_qw, row_ctrl] += -float(np.sum(dcqw_dbhp))

                        np.add.at(J, (row_qo, wc), -dcqo_dp)
                        np.add.at(J, (row_qo, nc + wc), -dcqo_ds)
                        J[row_qo, row_qw] += -float(np.sum(dcqo_dqwk))
                        J[row_qo, row_qo] += 1.0 - float(np.sum(dcqo_dqok))
                        J[row_qo, row_ctrl] += -float(np.sum(dcqo_dbhp))
                    else:
                        cols_all = np.concatenate(
                            [wc, nc + wc, [row_qw, row_qo, row_ctrl]]
                        )
                        J[np.ix_(wc, cols_all)] -= cross_mat_w
                        J[np.ix_(nc + wc, cols_all)] -= cross_mat_o
                        sum_w = np.sum(cross_mat_w, axis=0)
                        sum_o = np.sum(cross_mat_o, axis=0)
                        J[row_qw, cols_all] -= sum_w
                        J[row_qw, row_qw] += 1.0
                        J[row_qo, cols_all] -= sum_o
                        J[row_qo, row_qo] += 1.0

                    w_type = ws.type.lower() if ws.type else w.type.lower()
                    w_val = float(ws.val) if ws.type else float(w.val)
                    if w_val == 0.0 and w_type != "bhp":
                        r[row_ctrl] = qW_k + qO_k
                        J[row_ctrl, row_qw] = 1.0
                        J[row_ctrl, row_qo] = 1.0
                        well_ctrl_scales.append(rate_scale_base)
                    elif w_type == "bhp":
                        r[row_ctrl] = bhp_k - w_val
                        J[row_ctrl, row_ctrl] = 1.0
                        well_ctrl_scales.append(max(barsa, abs(w_val)))
                    elif w_type in ("rate", "lrat", "vrat", "resv"):
                        r[row_ctrl] = qW_k + qO_k - w_val
                        J[row_ctrl, row_qw] = 1.0
                        J[row_ctrl, row_qo] = 1.0
                        well_ctrl_scales.append(max(rate_scale_base, abs(w_val)))
                    elif w_type == "wrat":
                        r[row_ctrl] = qW_k - w_val
                        J[row_ctrl, row_qw] = 1.0
                        well_ctrl_scales.append(max(rate_scale_base, abs(w_val)))
                    elif w_type == "orat":
                        r[row_ctrl] = qO_k - w_val
                        J[row_ctrl, row_qo] = 1.0
                        well_ctrl_scales.append(max(rate_scale_base, abs(w_val)))
                    else:
                        raise ValueError(f"Unsupported well control type {w_type!r}.")
                else:
                    r[row_qw] = qW_k
                    r[row_qo] = qO_k
                    r[row_ctrl] = (bhp_k - ws.pressure) / barsa
                    J[row_qw, row_qw] = 1.0
                    J[row_qo, row_qo] = 1.0
                    J[row_ctrl, row_ctrl] = 1.0 / barsa
                    well_ctrl_scales.append(1.0)

        cur_state.flux = np.zeros(self.n_flux, dtype=np.float64)
        cur_state.flux[self.internal_conn] = vW + vO

        meta = {
            "pv": pv,
            "bW": bW,
            "bO": bO,
            "muW": pr["muW"],
            "muO": pr["muO"],
            "krW": pr["krW"],
            "krO": pr["krO"],
            "vW": vW,
            "vO": vO,
            "bWvW": bWvW,
            "bOvO": bOvO,
            "dpW": dpW,
            "dpO": dpO,
            "ucw": ucw,
            "uco": uco,
            "nw": nw,
            "well_ctrl_scales": np.asarray(well_ctrl_scales, dtype=np.float64),
            "control_switched": control_switched,
        }
        return r, J, cur_state, meta

    @staticmethod
    def _well_local_ad(
        p_w: np.ndarray,
        s_w: np.ndarray,
        qw_k: float,
        qo_k: float,
        bhp_k: float,
    ) -> Tuple[ADI, ADI, ADI, ADI, ADI]:
        from pymrst.ad.adi import init_variables_adi

        return init_variables_adi(
            p_w,
            s_w,
            np.array([qw_k], dtype=np.float64),
            np.array([qo_k], dtype=np.float64),
            np.array([bhp_k], dtype=np.float64),
        )

    def _mixed_well_perfs(
        self,
        w: Well,
        wi: np.ndarray,
        conn_inj: np.ndarray,
        cdp: np.ndarray,
        ad_p: ADI,
        ad_s: ADI,
        ad_qw: ADI,
        ad_qo: ADI,
        ad_bhp: ADI,
    ) -> Tuple[ADI, ADI, ADI]:
        fl = self.model.fluid
        pcow_fn = getattr(fl, "pcOW", None)
        ad_pW = ad_p - pcow_fn(ad_s) if pcow_fn is not None else ad_p
        bW_w = fl.bW(ad_pW)
        bO_w = fl.bO(ad_p)
        mobW_w = fl.krW(ad_s) / fl.muW(ad_pW)
        kro_fn = getattr(fl, "krO", None) or getattr(fl, "krOW", None)
        mobO_w = kro_fn(1.0 - ad_s) / fl.muO(ad_p)

        drawdown = ad_p - (ad_bhp + cdp)
        con_prod = (~conn_inj).astype(np.float64) * wi
        cq_ps_w = -con_prod * bW_w * mobW_w * drawdown
        cq_ps_o = -con_prod * bO_w * mobO_w * drawdown

        wb_w = ad_qw * float(ad_qw.val[0] > 0.0) - cq_ps_w.sum()
        wb_o = ad_qo * float(ad_qo.val[0] > 0.0) - cq_ps_o.sum()
        wb_tot = wb_w + wb_o
        if abs(float(wb_tot.val[0])) < 1e-20:
            mix_w: Any = float(w.compi[0])
            mix_o: Any = float(w.compi[1])
        else:
            mix_w = wb_w / wb_tot
            mix_o = wb_o / wb_tot

        con_inj = conn_inj.astype(np.float64) * wi
        cqt_i = -con_inj * (mobW_w + mobO_w) * drawdown
        vol_rat = mix_w / bW_w + mix_o / bO_w
        cqt_is = cqt_i / vol_rat
        cq_inj_w = mix_w * cqt_is
        cq_inj_o = mix_o * cqt_is

        cq_s_w = cq_ps_w + cq_inj_w
        cq_s_o = cq_ps_o + cq_inj_o
        cq_vol = (
            -wi * (mobW_w + mobO_w) * drawdown * conn_inj.astype(np.float64)
            - wi * (mobW_w + mobO_w) * drawdown * (~conn_inj).astype(np.float64)
        )
        return cq_s_w, cq_s_o, cq_vol

    @staticmethod
    def _mixed_well_perfs_wi_ad(
        w: Well,
        active_c: np.ndarray,
        conn_inj: np.ndarray,
        cdp: np.ndarray,
        p_w: np.ndarray,
        bW_w: np.ndarray,
        bO_w: np.ndarray,
        mobW_w: np.ndarray,
        mobO_w: np.ndarray,
        qW_k: float,
        qO_k: float,
        bhp_k: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        from pymrst.ad.adi import init_variables_adi

        (ad_wi,) = init_variables_adi(w.WI)
        wi_ad = ad_wi * active_c
        drawdown = p_w - (bhp_k + cdp)
        con_prod = (~conn_inj).astype(np.float64) * wi_ad
        cq_ps_w = -con_prod * (bW_w * mobW_w * drawdown)
        cq_ps_o = -con_prod * (bO_w * mobO_w * drawdown)

        wb_w = (qW_k if qW_k > 0.0 else 0.0) - cq_ps_w.sum()
        wb_o = (qO_k if qO_k > 0.0 else 0.0) - cq_ps_o.sum()
        wb_tot = wb_w + wb_o
        if abs(float(wb_tot.val[0])) < 1e-20:
            mix_w: Any = float(w.compi[0])
            mix_o: Any = float(w.compi[1])
        else:
            mix_w = wb_w / wb_tot
            mix_o = wb_o / wb_tot

        con_inj = conn_inj.astype(np.float64) * wi_ad
        cqt_i = -con_inj * ((mobW_w + mobO_w) * drawdown)
        vol_rat = mix_w / bW_w + mix_o / bO_w
        cqt_is = cqt_i / vol_rat
        cq_s_w = cq_ps_w + mix_w * cqt_is
        cq_s_o = cq_ps_o + mix_o * cqt_is
        return cq_s_w.jac[0].toarray(), cq_s_o.jac[0].toarray()

    @staticmethod
    def _mixed_well_perfs_kr_ad(
        w: Well,
        wi: np.ndarray,
        conn_inj: np.ndarray,
        cdp: np.ndarray,
        p_w: np.ndarray,
        bW_w: np.ndarray,
        bO_w: np.ndarray,
        muW_w: np.ndarray,
        muO_w: np.ndarray,
        krW_w: np.ndarray,
        krO_w: np.ndarray,
        qW_k: float,
        qO_k: float,
        bhp_k: float,
    ) -> Tuple[ADI, ADI]:
        from pymrst.ad.adi import init_variables_adi

        ad_krw, ad_kro = init_variables_adi(krW_w, krO_w)
        mobW_w = ad_krw / muW_w
        mobO_w = ad_kro / muO_w

        drawdown = p_w - (bhp_k + cdp)
        con_prod = (~conn_inj).astype(np.float64) * wi
        cq_ps_w = -con_prod * bW_w * mobW_w * drawdown
        cq_ps_o = -con_prod * bO_w * mobO_w * drawdown

        wb_w = (qW_k if qW_k > 0.0 else 0.0) - cq_ps_w.sum()
        wb_o = (qO_k if qO_k > 0.0 else 0.0) - cq_ps_o.sum()
        wb_tot = wb_w + wb_o
        if abs(float(wb_tot.val[0])) < 1e-20:
            mix_w: Any = float(w.compi[0])
            mix_o: Any = float(w.compi[1])
        else:
            mix_w = wb_w / wb_tot
            mix_o = wb_o / wb_tot

        con_inj = conn_inj.astype(np.float64) * wi
        cqt_i = -con_inj * (mobW_w + mobO_w) * drawdown
        vol_rat = mix_w / bW_w + mix_o / bO_w
        cqt_is = cqt_i / vol_rat
        cq_s_w = cq_ps_w + mix_w * cqt_is
        cq_s_o = cq_ps_o + mix_o * cqt_is
        return cq_s_w, cq_s_o

    def apply_reverse_transpose(
        self, state0: State, dt_next: float, lam: np.ndarray
    ) -> np.ndarray:
        """Compute ``A_prev.T @ lam`` directly from accumulation derivatives wrt ``state0``."""
        nc = self.nc
        p0 = state0.pressure.astype(np.float64, copy=False)
        sW0 = state0.s[:, 0].astype(np.float64, copy=False)
        sO0 = 1.0 - sW0

        if self.fluid_eval["has_pcow"]:
            pc0, dpc0 = self.fluid_eval["pcOW"](sW0)
            pW0 = p0 - pc0
        else:
            dpc0 = np.zeros(nc, dtype=np.float64)
            pW0 = p0

        pv0, dpv0_dp = self._eval_pv(p0)
        bW0, dbW0_dpW = self.fluid_eval["bW"](pW0)
        bO0, dbO0_dp = self.fluid_eval["bO"](p0)

        dbW0_dp = dbW0_dpW
        dbW0_dsW = -dbW0_dpW * dpc0

        inv_dt = -1.0 / float(dt_next)
        dRw_dp0 = inv_dt * (dpv0_dp * bW0 + pv0 * dbW0_dp) * sW0
        dRw_ds0 = inv_dt * pv0 * (dbW0_dsW * sW0 + bW0)
        dRo_dp0 = inv_dt * (dpv0_dp * bO0 + pv0 * dbO0_dp) * sO0
        dRo_ds0 = -inv_dt * pv0 * bO0

        out = np.zeros_like(lam)
        lw = lam[:nc]
        lo = lam[nc : 2 * nc]
        if lam.ndim == 1:
            out[:nc] = dRw_dp0 * lw + dRo_dp0 * lo
            out[nc : 2 * nc] = dRw_ds0 * lw + dRo_ds0 * lo
        else:
            out[:nc, :] = dRw_dp0[:, None] * lw + dRo_dp0[:, None] * lo
            out[nc : 2 * nc, :] = dRw_ds0[:, None] * lw + dRo_ds0[:, None] * lo
        return out

    def check_convergence(
        self, r: np.ndarray, meta: Dict[str, Any], dt: float
    ) -> Tuple[bool, np.ndarray, List[str]]:
        """Evaluate CNV/MB and well residual convergence matching ``TwoPhaseOilWaterModel``."""
        nc = self.nc
        nw = (
            int(meta["nw"])
            if "nw" in meta
            else max(0, (int(r.size) - 2 * nc) // 3)
        )
        pv = meta["pv"]
        bW = meta["bW"]
        bO = meta["bO"]
        total_pv = float(np.sum(pv))

        res_w = r[:nc]
        res_o = r[nc : 2 * nc]

        if self.model.use_cnv_convergence:
            cnv_w = float(np.max(np.abs(res_w) * dt / (pv * bW)))
            cnv_o = float(np.max(np.abs(res_o) * dt / (pv * bO)))
            mb_w = float(dt * abs(float(np.sum(res_w))) / float(np.sum(pv * bW)))
            mb_o = float(dt * abs(float(np.sum(res_o))) / float(np.sum(pv * bO)))

            vals = [cnv_w, cnv_o, mb_w, mb_o]
            tols = [
                self.model.tol_cnv,
                self.model.tol_cnv,
                self.model.tol_mb,
                self.model.tol_mb,
            ]
            labels = ["CNV_W", "CNV_O", "MB_W", "MB_O"]
        else:
            vals = [
                float(np.max(np.abs(res_w) * dt / pv)),
                float(np.max(np.abs(res_o) * dt / pv)),
            ]
            tols = [self.model.tol_mb, self.model.tol_mb]
            labels = ["RES_W", "RES_O"]

        if nw > 0:
            off_qw = 2 * nc
            r_qw = r[off_qw : off_qw + nw]
            r_qo = r[off_qw + nw : off_qw + 2 * nw]
            r_ctrl = r[off_qw + 2 * nw : off_qw + 3 * nw]
            scales = meta["well_ctrl_scales"]
            rate_scale = max(total_pv / dt, 1e-30)

            vals.extend(
                [
                    float(np.max(np.abs(r_qw)) / rate_scale),
                    float(np.max(np.abs(r_qo)) / rate_scale),
                    float(np.max(np.abs(r_ctrl) / scales)),
                ]
            )
            tols.extend([self.model.tol_well, self.model.tol_well, self.model.tol_well])
            labels.extend(["waterWells", "oilWells", "closureWells"])

        v_arr = np.asarray(vals, dtype=np.float64)
        t_arr = np.asarray(tols, dtype=np.float64)
        switched = bool(meta.get("control_switched", False))
        return (not switched) and bool(np.all(v_arr < t_arr)), v_arr, labels

    def update_state(self, state: State, dx: np.ndarray) -> State:
        """Apply damped Newton update ``dx`` matching ``TwoPhaseOilWaterModel.update_state``."""
        out = state.copy()
        nc = self.nc
        nw = len(out.well_sol)

        dp = dx[:nc]
        ds = dx[nc : 2 * nc]

        dp_max_rel = self.model.dp_max_rel
        dp_max_abs = self.model.dp_max_abs
        ds_max_abs = self.model.ds_max_abs

        if np.isfinite(dp_max_rel):
            max_rel = dp_max_rel * np.maximum(np.abs(out.pressure), barsa)
            dp = np.clip(dp, -max_rel, max_rel)
        if np.isfinite(dp_max_abs):
            dp = np.clip(dp, -dp_max_abs, dp_max_abs)

        if np.isfinite(ds_max_abs):
            max_ds = float(np.max(np.abs(ds))) if ds.size else 0.0
            if max_ds > ds_max_abs:
                ds = ds * (ds_max_abs / max_ds)

        out.pressure = np.clip(
            out.pressure + dp, self.model.minimum_pressure, self.model.maximum_pressure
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
                if np.isfinite(dp_max_rel):
                    max_b = dp_max_rel * max(abs(ws.pressure), barsa)
                    d_b = float(np.clip(d_b, -max_b, max_b))
                ws.pressure = float(ws.pressure + d_b)

        return out

    def _solve_ministep(
        self,
        init_guess: State,
        state0: State,
        dt: float,
        forces: Dict[str, Any],
        *,
        max_iterations: int = 25,
        min_iterations: int = 0,
        trans_override: Optional[np.ndarray] = None,
    ) -> Tuple[State, bool, Dict[str, Any]]:
        state = init_guess.copy()
        it = 0
        converged = False
        failure = False
        res_history: List[np.ndarray] = []
        labels: List[str] = []

        while it <= max_iterations:
            r, J, state, meta = self.assemble_dense(
                state0,
                state,
                dt,
                forces,
                iteration=it,
                freeze_controls=False,
                trans_override=trans_override,
            )
            conv, vals, labels = self.check_convergence(r, meta, dt)
            res_history.append(vals)

            if conv and it >= min_iterations:
                converged = True
                break
            if it == max_iterations:
                break

            try:
                lu_piv = lu_factor(J, check_finite=False)
                dx = -lu_solve(lu_piv, r, check_finite=False)
            except Exception:
                failure = True
                break

            if not np.all(np.isfinite(dx)):
                failure = True
                break

            state = self.update_state(state, dx)
            it += 1

        report = {
            "Converged": converged,
            "Iterations": it,
            "Residuals": res_history,
            "Labels": labels,
        }
        return state, failure, report

    def solve_timestep(
        self,
        state0: State,
        dt_total: float,
        forces: Optional[Dict[str, Any]] = None,
        *,
        max_iterations: int = 25,
        min_iterations: int = 0,
        max_timestep_cuts: int = 6,
        initial_guess: Optional[State] = None,
        trans_override: Optional[np.ndarray] = None,
    ) -> Tuple[State, Dict[str, Any]]:
        """Advance ``state0`` by ``dt_total`` [s] with adaptive timestep halving."""
        use_forces = {} if forces is None else forces
        if dt_total < 0.0:
            raise ValueError("Negative timestep detected.")

        t_local = 0.0
        dt = float(dt_total)
        dt_min = float(dt_total) * (2.0 ** (-max_timestep_cuts))
        cur_state0 = state0.copy()
        guess = cur_state0.copy() if initial_guess is None else initial_guess.copy()

        total_its = 0
        cuts = 0
        ministeps = 0
        ministep_reports: List[Dict[str, Any]] = []

        while t_local < dt_total - 1e-12 * max(1.0, dt_total):
            dt_step = min(dt, dt_total - t_local)
            next_state, failure, rep = self._solve_ministep(
                guess,
                cur_state0,
                dt_step,
                use_forces,
                max_iterations=max_iterations,
                min_iterations=min_iterations,
                trans_override=trans_override,
            )
            total_its += rep["Iterations"]
            ministep_reports.append(rep)

            if rep["Converged"]:
                t_local += dt_step
                cur_state0 = next_state
                guess = next_state.copy()
                ministeps += 1
                if t_local < dt_total and rep["Iterations"] <= 5 and dt < dt_total:
                    dt = min(1.5 * dt, dt_total - t_local)
            else:
                cuts += 1
                dt = 0.5 * dt_step
                guess = cur_state0.copy()
                if dt < dt_min or (failure and cuts > max_timestep_cuts):
                    return cur_state0, {
                        "Converged": False,
                        "Iterations": total_its,
                        "TimestepCuts": cuts,
                        "Ministeps": ministeps,
                        "StepReports": ministep_reports,
                    }

        return cur_state0, {
            "Converged": True,
            "Iterations": total_its,
            "TimestepCuts": cuts,
            "Ministeps": ministeps,
            "StepReports": ministep_reports,
        }


def fast_simulate_schedule_ad(
    init_state: State,
    model: Any,
    schedule: Any,
    *,
    adapter: Optional[FastOilWaterAdapter] = None,
    max_iterations: int = 25,
    min_iterations: int = 0,
    max_timestep_cuts: int = 6,
    control_logic: Optional[Callable[[State, Any, int], Any]] = None,
    step_trans_mult: Optional[np.ndarray] = None,
) -> Tuple[List[List[WellSol]], List[State], Dict[str, Any]]:
    """Run an AD schedule simulation using :class:`FastOilWaterAdapter`.

    Supports optional MRST-style reactive ``control_logic(state, schedule, step_idx)``
    returning an updated ``Schedule``, and optional time-varying per-step face
    transmissibility multipliers ``step_trans_mult`` of shape ``(n_steps, nf)``.
    Always leaves the caller's input ``schedule`` unmodified (copying internally if
    ``control_logic`` is supplied).
    """
    adp = FastOilWaterAdapter(model) if adapter is None else adapter
    eff_schedule = _copy_schedule(schedule) if control_logic is not None else schedule
    n_steps = int(eff_schedule.step.val.size)

    mult_arr: Optional[np.ndarray] = None
    T_base: Optional[np.ndarray] = None
    if step_trans_mult is not None:
        mult_arr = np.asarray(step_trans_mult, dtype=np.float64)
        if mult_arr.shape != (n_steps, adp.nf):
            raise ValueError(
                f"step_trans_mult must have shape {(n_steps, adp.nf)}, got {mult_arr.shape}."
            )
        T_base = np.asarray(model.operators.T, dtype=np.float64).ravel()

    well_sols: List[List[WellSol]] = []
    states: List[State] = []
    step_reports: List[Dict[str, Any]] = []

    state = init_state.copy()
    failure = False
    total_iters = 0
    total_cuts = 0

    for i in range(n_steps):
        ctrl_id = int(eff_schedule.step.control[i])
        forces = eff_schedule.control[ctrl_id].to_forces()
        dt = float(eff_schedule.step.val[i])
        t_ov = None if mult_arr is None else (T_base * mult_arr[i])

        state, rep = adp.solve_timestep(
            state,
            dt,
            forces,
            max_iterations=max_iterations,
            min_iterations=min_iterations,
            max_timestep_cuts=max_timestep_cuts,
            trans_override=t_ov,
        )
        step_reports.append(rep)
        total_iters += int(rep["Iterations"])
        total_cuts += int(rep["TimestepCuts"])
        if not rep["Converged"]:
            failure = True
            break

        states.append(state)
        well_sols.append([ws.copy() for ws in state.well_sol])

        if control_logic is not None:
            eff_schedule = control_logic(state, eff_schedule, i)

    return (
        well_sols,
        states,
        {
            "Failure": failure,
            "ControlstepReports": step_reports,
            "EffectiveSchedule": eff_schedule,
            "TotalIterations": total_iters,
            "TotalCuts": total_cuts,
        },
    )


def fast_adjoint_multi_rhs(
    state0: State,
    states: Sequence[State],
    model: Any,
    schedule: Any,
    rhs_builder: Callable[[int, State, float, Sequence[Well]], np.ndarray],
    *,
    adapter: Optional[FastOilWaterAdapter] = None,
    compute_edge_trans_grad: bool = False,
    edge_face_ix: Optional[Sequence[np.ndarray]] = None,
    compute_pv_grad: bool = False,
    compute_wi_grad: bool = False,
    compute_kr_grad: bool = False,
    cell_ix_lumps: Optional[Sequence[np.ndarray]] = None,
    relperm_deriv_fn: Optional[Callable[[np.ndarray], Tuple[np.ndarray, np.ndarray]]] = None,
    step_trans_mult: Optional[np.ndarray] = None,
    return_per_step_trans_grad: bool = False,
    return_per_step_wi_grad: bool = False,
) -> Dict[str, Any]:
    """Compute Multi-RHS discrete adjoint gradients with one dense LU per timestep.

    Supports:
    - GRG control-mode masked well-control gradients split by converged active control
      mode (``"rate"`` vs ``"bhp"``), avoiding scale contamination when injectors switch
      to upper BHP limits.
    - Exact interwell transmissibility log-sensitivities ``dJ/d(ln T_e)`` (including
      time-varying ``step_trans_mult`` and per-step breakdowns).
    - Exact base pore-volume sensitivities ``dJ/dpv_cell`` (and optional lumped
      ``dJ/dpv_edge``) accounting for rock compressibility ``pvMultR`` at both
      current and previous states.
    - Exact well connection-factor sensitivities ``dJ/dWI_well`` and per-step
      ``dJ/d(ln WI_well)``.
    - Exact cell relative-permeability sensitivities ``dJ/dkrW_cell``,
      ``dJ/dkrO_cell``, and optional ``dJ/dtheta_kr`` via ``relperm_deriv_fn``.
    """
    adp = FastOilWaterAdapter(model) if adapter is None else adapter
    n_steps = int(schedule.step.val.size)
    if len(states) != n_steps:
        raise ValueError(f"Expected {n_steps} states, got {len(states)}.")

    nc = adp.nc
    nf = adp.nf
    nw = len(schedule.control[int(schedule.step.control[0])].W or []) if n_steps > 0 else 0

    mult_arr: Optional[np.ndarray] = None
    T_base: Optional[np.ndarray] = None
    if step_trans_mult is not None:
        mult_arr = np.asarray(step_trans_mult, dtype=np.float64)
        if mult_arr.shape != (n_steps, nf):
            raise ValueError(
                f"step_trans_mult must have shape {(n_steps, nf)}, got {mult_arr.shape}."
            )
        T_base = np.asarray(model.operators.T, dtype=np.float64).ravel()

    want_trans = bool(compute_edge_trans_grad or return_per_step_trans_grad)
    want_wi = bool(compute_wi_grad or return_per_step_wi_grad)

    def _get_state(idx: int) -> Optional[State]:
        if idx < 0:
            return state0
        if idx >= n_steps:
            return None
        return states[idx]

    lam_next: Optional[np.ndarray] = None
    n_rhs: Optional[int] = None

    per_step_rate: Optional[np.ndarray] = None
    per_step_bhp: Optional[np.ndarray] = None
    dJ_dlnT_face: Optional[np.ndarray] = None
    per_step_dJ_dlnT_face: Optional[np.ndarray] = None
    dJ_dpv_cell: Optional[np.ndarray] = None
    dJ_dwi_well: Optional[np.ndarray] = None
    per_step_dJ_dwi_well: Optional[np.ndarray] = None
    per_step_dJ_dlnwi_well: Optional[np.ndarray] = None
    dJ_dkrW_cell: Optional[np.ndarray] = None
    dJ_dkrO_cell: Optional[np.ndarray] = None
    dJ_dtheta_kr: Optional[np.ndarray] = None

    c1 = adp.c1
    c2 = adp.c2

    for step in range(n_steps - 1, -1, -1):
        before = _get_state(step - 1)
        current = _get_state(step)
        assert before is not None and current is not None

        dt = float(schedule.step.val[step])
        ctrl_id = int(schedule.step.control[step])
        forces = schedule.control[ctrl_id].to_forces()
        wells = list(forces.get("W") or [])
        T_step = None if mult_arr is None else (T_base * mult_arr[step])

        if compute_kr_grad and (forces.get("bc") is not None or forces.get("src") is not None):
            raise NotImplementedError(
                "compute_kr_grad=True does not support 'bc' or 'src' driving forces."
            )

        _, J_curr, cur_state_eval, meta = adp.assemble_dense(
            before,
            current,
            dt,
            forces,
            iteration=1,
            freeze_controls=True,
            trans_override=T_step,
        )

        rhs_raw = np.asarray(rhs_builder(step, current, dt, wells), dtype=np.float64)
        if rhs_raw.ndim == 1:
            rhs = rhs_raw[:, None]
        elif rhs_raw.ndim == 2:
            rhs = rhs_raw
        else:
            raise ValueError(f"rhs_builder must return 1D or 2D array, got shape {rhs_raw.shape}.")

        if n_rhs is None:
            n_rhs = int(rhs.shape[1])
            per_step_rate = np.zeros((n_steps, nw, n_rhs), dtype=np.float64)
            per_step_bhp = np.zeros((n_steps, nw, n_rhs), dtype=np.float64)
            if want_trans:
                dJ_dlnT_face = np.zeros((nf, n_rhs), dtype=np.float64)
                if return_per_step_trans_grad:
                    per_step_dJ_dlnT_face = np.zeros((n_steps, nf, n_rhs), dtype=np.float64)
            if compute_pv_grad:
                dJ_dpv_cell = np.zeros((nc, n_rhs), dtype=np.float64)
            if want_wi:
                dJ_dwi_well = np.zeros((nw, n_rhs), dtype=np.float64)
                if return_per_step_wi_grad:
                    per_step_dJ_dwi_well = np.zeros((n_steps, nw, n_rhs), dtype=np.float64)
                    per_step_dJ_dlnwi_well = np.zeros((n_steps, nw, n_rhs), dtype=np.float64)
            if compute_kr_grad:
                dJ_dkrW_cell = np.zeros((nc, n_rhs), dtype=np.float64)
                dJ_dkrO_cell = np.zeros((nc, n_rhs), dtype=np.float64)

        b = -rhs
        if lam_next is not None:
            dt_next = float(schedule.step.val[step + 1])
            b = b - adp.apply_reverse_transpose(current, dt_next, lam_next)

        lu_piv = lu_factor(J_curr.T, check_finite=False)
        lam_curr = lu_solve(lu_piv, b, check_finite=False)
        lam_next = lam_curr

        if nw > 0 and per_step_rate is not None and per_step_bhp is not None:
            lam_ctrl = lam_curr[2 * nc + 2 * nw : 2 * nc + 3 * nw, :]
            for k, w in enumerate(wells):
                ws = current.well_sol[k]
                if not ws.status:
                    continue
                w_type = ws.type.lower() if ws.type else w.type.lower()
                w_val = float(ws.val) if ws.type else float(w.val)
                if w_type == "bhp":
                    per_step_bhp[step, k, :] = -lam_ctrl[k, :]
                elif w_val == 0.0 or w_type in ("rate", "lrat", "vrat", "resv", "wrat", "orat"):
                    per_step_rate[step, k, :] = -lam_ctrl[k, :]

        if want_trans and dJ_dlnT_face is not None and nf > 0:
            lam_w = lam_curr[:nc, :]
            lam_o = lam_curr[nc : 2 * nc, :]
            if "bWvW" in meta and "bOvO" in meta:
                bWvW = meta["bWvW"]
                bOvO = meta["bOvO"]
            else:
                p_cur_t = current.pressure.astype(np.float64, copy=False)
                sW_cur_t = current.s[:, 0].astype(np.float64, copy=False)
                pr_t = adp._eval_state_props(p_cur_t, sW_cur_t)
                T_vec_t = (
                    T_step
                    if T_step is not None
                    else np.asarray(model.operators.T, dtype=np.float64).ravel()
                )
                dpW_t = (pr_t["pW"][c2] - pr_t["pW"][c1]) - 0.5 * (
                    pr_t["rhoW"][c1] + pr_t["rhoW"][c2]
                ) * adp.gdz
                dpO_t = (p_cur_t[c2] - p_cur_t[c1]) - 0.5 * (
                    pr_t["rhoO"][c1] + pr_t["rhoO"][c2]
                ) * adp.gdz
                ucw_t = np.where(dpW_t <= 0.0, c1, c2)
                uco_t = np.where(dpO_t <= 0.0, c1, c2)
                bWvW = -pr_t["bW"][ucw_t] * pr_t["mobW"][ucw_t] * T_vec_t * dpW_t
                bOvO = -pr_t["bO"][uco_t] * pr_t["mobO"][uco_t] * T_vec_t * dpO_t
            step_dlnT = (lam_w[c1, :] - lam_w[c2, :]) * bWvW[:, None] + (
                lam_o[c1, :] - lam_o[c2, :]
            ) * bOvO[:, None]
            dJ_dlnT_face += step_dlnT
            if per_step_dJ_dlnT_face is not None:
                per_step_dJ_dlnT_face[step] = step_dlnT

        if compute_pv_grad and dJ_dpv_cell is not None:
            p_cur = current.pressure.astype(np.float64, copy=False)
            p_prev = before.pressure.astype(np.float64, copy=False)
            sW_cur = current.s[:, 0].astype(np.float64, copy=False)
            sW_prev = before.s[:, 0].astype(np.float64, copy=False)
            sO_cur = 1.0 - sW_cur
            sO_prev = 1.0 - sW_prev

            if adp.fluid_eval["has_pvmult"]:
                pm_cur, _ = adp.fluid_eval["pvMultR"](p_cur)
                pm_prev, _ = adp.fluid_eval["pvMultR"](p_prev)
            else:
                pm_cur = np.ones(nc, dtype=np.float64)
                pm_prev = np.ones(nc, dtype=np.float64)

            if adp.fluid_eval["has_pcow"]:
                pc_prev, _ = adp.fluid_eval["pcOW"](sW_prev)
                pW_prev = p_prev - pc_prev
            else:
                pW_prev = p_prev
            bW_prev, _ = adp.fluid_eval["bW"](pW_prev)
            bO_prev, _ = adp.fluid_eval["bO"](p_prev)

            bW_cur = meta["bW"]
            bO_cur = meta["bO"]
            inv_dt = 1.0 / dt
            dRw_dpv = inv_dt * (pm_cur * bW_cur * sW_cur - pm_prev * bW_prev * sW_prev)
            dRo_dpv = inv_dt * (pm_cur * bO_cur * sO_cur - pm_prev * bO_prev * sO_prev)

            lam_w = lam_curr[:nc, :]
            lam_o = lam_curr[nc : 2 * nc, :]
            dJ_dpv_cell += dRw_dpv[:, None] * lam_w + dRo_dpv[:, None] * lam_o

        if want_wi or compute_kr_grad:
            assert n_rhs is not None
            lam_w = lam_curr[:nc, :]
            lam_o = lam_curr[nc : 2 * nc, :]

            if compute_kr_grad:
                dJ_dkrW_step = np.zeros((nc, n_rhs), dtype=np.float64)
                dJ_dkrO_step = np.zeros((nc, n_rhs), dtype=np.float64)
                if nf > 0:
                    T_vec = (
                        T_step
                        if T_step is not None
                        else np.asarray(model.operators.T, dtype=np.float64).ravel()
                    )
                    bW_f = meta["bW"]
                    bO_f = meta["bO"]
                    muW_f = meta["muW"]
                    muO_f = meta["muO"]
                    dpW = meta["dpW"]
                    dpO = meta["dpO"]
                    ucw = meta["ucw"]
                    uco = meta["uco"]

                    flux_coeff_w = -(bW_f[ucw] / muW_f[ucw]) * T_vec * dpW
                    flux_coeff_o = -(bO_f[uco] / muO_f[uco]) * T_vec * dpO
                    dw_face = (lam_w[c1, :] - lam_w[c2, :]) * flux_coeff_w[:, None]
                    do_face = (lam_o[c1, :] - lam_o[c2, :]) * flux_coeff_o[:, None]
                    for r_i in range(n_rhs):
                        np.add.at(dJ_dkrW_step[:, r_i], ucw, dw_face[:, r_i])
                        np.add.at(dJ_dkrO_step[:, r_i], uco, do_face[:, r_i])
            else:
                dJ_dkrW_step = None
                dJ_dkrO_step = None

            if nw > 0:
                p_cur = current.pressure.astype(np.float64, copy=False)
                bW_all = meta["bW"]
                bO_all = meta["bO"]
                if "muW" in meta and "muO" in meta and "krW" in meta and "krO" in meta:
                    muW_all = meta["muW"]
                    muO_all = meta["muO"]
                    krW_all = meta["krW"]
                    krO_all = meta["krO"]
                else:
                    pr_w = adp._eval_state_props(
                        p_cur, current.s[:, 0].astype(np.float64, copy=False)
                    )
                    muW_all = pr_w["muW"]
                    muO_all = pr_w["muO"]
                    krW_all = pr_w["krW"]
                    krO_all = pr_w["krO"]

                for k, w in enumerate(wells):
                    ws = cur_state_eval.well_sol[k]
                    if not ws.status:
                        continue
                    wc = w.cells
                    active_c = (w.cstatus & ws.status).astype(np.float64)
                    wi = w.WI * active_c
                    cdp = (
                        ws.cdp
                        if ws.cdp is not None
                        else np.zeros(wc.size, dtype=np.float64)
                    )
                    p_w = p_cur[wc]
                    bhp_k = float(ws.pressure)
                    qW_k = float(ws.qWs)
                    qO_k = float(ws.qOs)

                    drawdown = p_w - (bhp_k + cdp)
                    conn_inj = drawdown < 0.0
                    any_inj = bool(np.any(conn_inj))
                    any_prod = bool(np.any(~conn_inj))

                    bW_w = bW_all[wc]
                    bO_w = bO_all[wc]
                    muW_w = muW_all[wc]
                    muO_w = muO_all[wc]
                    krW_w = krW_all[wc]
                    krO_w = krO_all[wc]
                    mobW_w = krW_w / muW_w
                    mobO_w = krO_w / muO_w

                    lw_eff = lam_w[wc, :] + lam_curr[2 * nc + k : 2 * nc + k + 1, :]
                    lo_eff = lam_o[wc, :] + lam_curr[2 * nc + nw + k : 2 * nc + nw + k + 1, :]

                    if any_prod and not any_inj:
                        if want_wi and dJ_dwi_well is not None:
                            con_eff_a = (~conn_inj).astype(np.float64) * active_c
                            dcqw_dwi = -con_eff_a * bW_w * mobW_w * drawdown
                            dcqo_dwi = -con_eff_a * bO_w * mobO_w * drawdown
                            dJ_dwi_perf = -(lw_eff * dcqw_dwi[:, None] + lo_eff * dcqo_dwi[:, None])
                            step_dwi = np.sum(dJ_dwi_perf, axis=0)
                            dJ_dwi_well[k, :] += step_dwi
                            if per_step_dJ_dwi_well is not None and per_step_dJ_dlnwi_well is not None:
                                wi_vec = np.asarray(w.WI, dtype=np.float64).ravel()
                                per_step_dJ_dwi_well[step, k, :] += step_dwi
                                per_step_dJ_dlnwi_well[step, k, :] += np.sum(
                                    wi_vec[:, None] * dJ_dwi_perf, axis=0
                                )
                        if compute_kr_grad and dJ_dkrW_step is not None and dJ_dkrO_step is not None:
                            con_eff = (~conn_inj).astype(np.float64) * wi
                            dcqw_dkrw = -con_eff * (bW_w / muW_w) * drawdown
                            dcqo_dkro = -con_eff * (bO_w / muO_w) * drawdown
                            dw_perf = -lw_eff * dcqw_dkrw[:, None]
                            do_perf = -lo_eff * dcqo_dkro[:, None]
                            for r_i in range(n_rhs):
                                np.add.at(dJ_dkrW_step[:, r_i], wc, dw_perf[:, r_i])
                                np.add.at(dJ_dkrO_step[:, r_i], wc, do_perf[:, r_i])

                    elif any_inj and not any_prod:
                        mix_w, mix_o = float(w.compi[0]), float(w.compi[1])
                        vol_rat = mix_w / bW_w + mix_o / bO_w
                        inv_vr = 1.0 / vol_rat
                        if want_wi and dJ_dwi_well is not None:
                            con_inj_a = conn_inj.astype(np.float64) * active_c
                            dcqt_is_dwi = -con_inj_a * (mobW_w + mobO_w) * drawdown * inv_vr
                            dcqw_dwi = mix_w * dcqt_is_dwi
                            dcqo_dwi = mix_o * dcqt_is_dwi
                            dJ_dwi_perf = -(lw_eff * dcqw_dwi[:, None] + lo_eff * dcqo_dwi[:, None])
                            step_dwi = np.sum(dJ_dwi_perf, axis=0)
                            dJ_dwi_well[k, :] += step_dwi
                            if per_step_dJ_dwi_well is not None and per_step_dJ_dlnwi_well is not None:
                                wi_vec = np.asarray(w.WI, dtype=np.float64).ravel()
                                per_step_dJ_dwi_well[step, k, :] += step_dwi
                                per_step_dJ_dlnwi_well[step, k, :] += np.sum(
                                    wi_vec[:, None] * dJ_dwi_perf, axis=0
                                )
                        if compute_kr_grad and dJ_dkrW_step is not None and dJ_dkrO_step is not None:
                            con_inj = conn_inj.astype(np.float64) * wi
                            dcqt_is_dkrw = -con_inj * (drawdown / muW_w) * inv_vr
                            dcqt_is_dkro = -con_inj * (drawdown / muO_w) * inv_vr
                            l_mix = lw_eff * mix_w + lo_eff * mix_o
                            dw_perf = -l_mix * dcqt_is_dkrw[:, None]
                            do_perf = -l_mix * dcqt_is_dkro[:, None]
                            for r_i in range(n_rhs):
                                np.add.at(dJ_dkrW_step[:, r_i], wc, dw_perf[:, r_i])
                                np.add.at(dJ_dkrO_step[:, r_i], wc, do_perf[:, r_i])

                    else:
                        if want_wi and dJ_dwi_well is not None:
                            j_w_wi, j_o_wi = adp._mixed_well_perfs_wi_ad(
                                w,
                                active_c,
                                conn_inj,
                                cdp,
                                p_w,
                                bW_w,
                                bO_w,
                                mobW_w,
                                mobO_w,
                                qW_k,
                                qO_k,
                                bhp_k,
                            )
                            dJ_dwi_perf = -(j_w_wi.T @ lw_eff + j_o_wi.T @ lo_eff)
                            step_dwi = np.sum(dJ_dwi_perf, axis=0)
                            dJ_dwi_well[k, :] += step_dwi
                            if per_step_dJ_dwi_well is not None and per_step_dJ_dlnwi_well is not None:
                                wi_vec = np.asarray(w.WI, dtype=np.float64).ravel()
                                per_step_dJ_dwi_well[step, k, :] += step_dwi
                                per_step_dJ_dlnwi_well[step, k, :] += np.sum(
                                    wi_vec[:, None] * dJ_dwi_perf, axis=0
                                )
                        if compute_kr_grad and dJ_dkrW_step is not None and dJ_dkrO_step is not None:
                            cqw_ad, cqo_ad = adp._mixed_well_perfs_kr_ad(
                                w,
                                wi,
                                conn_inj,
                                cdp,
                                p_w,
                                bW_w,
                                bO_w,
                                muW_w,
                                muO_w,
                                krW_w,
                                krO_w,
                                qW_k,
                                qO_k,
                                bhp_k,
                            )
                            dw_perf = -(cqw_ad.jac[0].T @ lw_eff + cqo_ad.jac[0].T @ lo_eff)
                            do_perf = -(cqw_ad.jac[1].T @ lw_eff + cqo_ad.jac[1].T @ lo_eff)
                            for r_i in range(n_rhs):
                                np.add.at(dJ_dkrW_step[:, r_i], wc, dw_perf[:, r_i])
                                np.add.at(dJ_dkrO_step[:, r_i], wc, do_perf[:, r_i])

            if compute_kr_grad and dJ_dkrW_cell is not None and dJ_dkrO_cell is not None:
                assert dJ_dkrW_step is not None and dJ_dkrO_step is not None
                dJ_dkrW_cell += dJ_dkrW_step
                dJ_dkrO_cell += dJ_dkrO_step
                if relperm_deriv_fn is not None:
                    dkrW_dtheta, dkrO_dtheta = relperm_deriv_fn(
                        current.s[:, 0].astype(np.float64, copy=False)
                    )
                    step_theta = dkrW_dtheta.T @ dJ_dkrW_step + dkrO_dtheta.T @ dJ_dkrO_step
                    if dJ_dtheta_kr is None:
                        dJ_dtheta_kr = step_theta.copy()
                    else:
                        dJ_dtheta_kr += step_theta

    if per_step_rate is None:
        per_step_rate = np.zeros((n_steps, nw, 0), dtype=np.float64)
    if per_step_bhp is None:
        per_step_bhp = np.zeros((n_steps, nw, 0), dtype=np.float64)
    m_cols = int(per_step_rate.shape[2])

    n_ctrl = len(schedule.control)
    ctrl_rate = np.zeros((n_ctrl, nw, m_cols), dtype=np.float64)
    ctrl_bhp = np.zeros((n_ctrl, nw, m_cols), dtype=np.float64)
    for cid in range(n_ctrl):
        s_idx = np.flatnonzero(schedule.step.control == cid)
        if s_idx.size > 0:
            ctrl_rate[cid] = np.sum(per_step_rate[s_idx], axis=0)
            ctrl_bhp[cid] = np.sum(per_step_bhp[s_idx], axis=0)

    out: Dict[str, Any] = {
        "per_step_rate": per_step_rate,
        "per_step_bhp": per_step_bhp,
        "ctrl_rate": ctrl_rate,
        "ctrl_bhp": ctrl_bhp,
    }
    if want_trans and dJ_dlnT_face is not None:
        if compute_edge_trans_grad:
            out["dJ_dlnT_face"] = dJ_dlnT_face
            if edge_face_ix is not None:
                n_edges = len(edge_face_ix)
                d_edge = np.zeros((n_edges, m_cols), dtype=np.float64)
                for eid, fix in enumerate(edge_face_ix):
                    if np.asarray(fix).size > 0:
                        d_edge[eid] = np.sum(dJ_dlnT_face[fix, :], axis=0)
                out["dJ_dlnT_edge"] = d_edge
        if return_per_step_trans_grad and per_step_dJ_dlnT_face is not None:
            out["per_step_dJ_dlnT_face"] = per_step_dJ_dlnT_face
            if edge_face_ix is not None:
                n_edges = len(edge_face_ix)
                d_step_edge = np.zeros((n_steps, n_edges, m_cols), dtype=np.float64)
                for eid, fix in enumerate(edge_face_ix):
                    if np.asarray(fix).size > 0:
                        d_step_edge[:, eid, :] = np.sum(per_step_dJ_dlnT_face[:, fix, :], axis=1)
                out["per_step_dJ_dlnT_edge"] = d_step_edge
    if compute_pv_grad and dJ_dpv_cell is not None:
        out["dJ_dpv_cell"] = dJ_dpv_cell
        if cell_ix_lumps is not None:
            n_lumps = len(cell_ix_lumps)
            d_pv_edge = np.zeros((n_lumps, m_cols), dtype=np.float64)
            for eid, cix in enumerate(cell_ix_lumps):
                if np.asarray(cix).size > 0:
                    d_pv_edge[eid] = np.sum(dJ_dpv_cell[cix, :], axis=0)
            out["dJ_dpv_edge"] = d_pv_edge
    if want_wi and dJ_dwi_well is not None:
        if compute_wi_grad:
            out["dJ_dwi_well"] = dJ_dwi_well
        if (
            return_per_step_wi_grad
            and per_step_dJ_dwi_well is not None
            and per_step_dJ_dlnwi_well is not None
        ):
            out["per_step_dJ_dwi_well"] = per_step_dJ_dwi_well
            out["per_step_dJ_dlnwi_well"] = per_step_dJ_dlnwi_well
    if compute_kr_grad and dJ_dkrW_cell is not None and dJ_dkrO_cell is not None:
        out["dJ_dkrW_cell"] = dJ_dkrW_cell
        out["dJ_dkrO_cell"] = dJ_dkrO_cell
        if dJ_dtheta_kr is not None:
            out["dJ_dtheta_kr"] = dJ_dtheta_kr
    return out


__all__ = [
    "FastOilWaterAdapter",
    "fast_simulate_schedule_ad",
    "fast_adjoint_multi_rhs",
]
