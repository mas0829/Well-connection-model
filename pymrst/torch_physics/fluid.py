"""Serializable compiled oil-water PVT and relative permeability evaluators.

Allows physics residual computation in both vectorized NumPy and PyTorch without
re-parsing Eclipse tables or holding non-differentiable closures.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np

from pymrst.ad.adi import interp_table, value
from pymrst.ad.fluid import ADIFluid

ArrayLike = Any


@dataclass
class CompiledFluidSpec:
    """Self-contained PVT, relative permeability, and rock-compressibility spec."""

    kind: str  # "simple" | "deck" | "sampled"
    rhoWS: float
    rhoOS: float
    pRef: float
    cR: float
    sw_min: float
    sw_max: float
    simple_params: Optional[Dict[str, Any]] = None
    pvtw: Optional[Tuple[float, float, float, float, float]] = None
    pvcdo: Optional[Tuple[float, float, float, float, float]] = None
    pvdo_tab: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None
    rock_params: Optional[Tuple[float, float]] = None
    krW_tab: Optional[Tuple[np.ndarray, np.ndarray]] = None
    krO_tab: Optional[Tuple[np.ndarray, np.ndarray]] = None
    pcOW_tab: Optional[Tuple[np.ndarray, np.ndarray]] = None
    bw_tab: Optional[Tuple[np.ndarray, np.ndarray]] = None
    bo_tab: Optional[Tuple[np.ndarray, np.ndarray]] = None
    muw_tab: Optional[Tuple[np.ndarray, np.ndarray]] = None
    muo_tab: Optional[Tuple[np.ndarray, np.ndarray]] = None
    pvm_tab: Optional[Tuple[np.ndarray, np.ndarray]] = None
    pcow_callable: Optional[Callable[[Any], Any]] = None

    def eval_bw(self, pw: Any) -> np.ndarray:
        x = np.asarray(pw, dtype=np.float64)
        if self.simple_params is not None:
            sp = self.simple_params
            return sp["bW"] * np.exp((x - sp["pRef"]) * sp["cW"])
        if self.pvtw is not None:
            pwr, bwr, cw, _, _ = self.pvtw
            dx = cw * (x - pwr)
            return (1.0 + dx + 0.5 * (dx * dx)) / bwr
        if self.bw_tab is not None:
            return _eval_tab_nd(self.bw_tab[0], self.bw_tab[1], x)
        return np.ones_like(x, dtype=np.float64)

    def eval_bo(self, p: Any) -> np.ndarray:
        x = np.asarray(p, dtype=np.float64)
        if self.simple_params is not None:
            sp = self.simple_params
            return sp["bO"] * np.exp((x - sp["pRef"]) * sp["cO"])
        if self.pvcdo is not None:
            por, bor, co, _, _ = self.pvcdo
            return np.exp(co * (x - por)) / bor
        if self.pvdo_tab is not None:
            return _eval_tab_nd(self.pvdo_tab[0], self.pvdo_tab[1], x)
        if self.bo_tab is not None:
            return _eval_tab_nd(self.bo_tab[0], self.bo_tab[1], x)
        return np.ones_like(x, dtype=np.float64)

    def eval_muw(self, pw: Any) -> np.ndarray:
        x = np.asarray(pw, dtype=np.float64)
        if self.simple_params is not None:
            return np.full_like(x, float(self.simple_params["muW"]), dtype=np.float64)
        if self.pvtw is not None:
            pwr, _, _, muwr, vbw = self.pvtw
            if vbw > 0.0:
                y = -vbw * (x - pwr)
                return muwr / (1.0 + y + 0.5 * (y * y))
            return np.full_like(x, muwr, dtype=np.float64)
        if self.muw_tab is not None:
            return _eval_tab_nd(self.muw_tab[0], self.muw_tab[1], x)
        return np.ones_like(x, dtype=np.float64)

    def eval_muo(self, p: Any) -> np.ndarray:
        x = np.asarray(p, dtype=np.float64)
        if self.simple_params is not None:
            return np.full_like(x, float(self.simple_params["muO"]), dtype=np.float64)
        if self.pvcdo is not None:
            por, _, _, muor, vbo = self.pvcdo
            if vbo != 0.0:
                return muor * np.exp(vbo * (x - por))
            return np.full_like(x, muor, dtype=np.float64)
        if self.pvdo_tab is not None:
            return _eval_tab_nd(self.pvdo_tab[0], self.pvdo_tab[2], x)
        if self.muo_tab is not None:
            return _eval_tab_nd(self.muo_tab[0], self.muo_tab[1], x)
        return np.ones_like(x, dtype=np.float64)

    def eval_krw(self, sw: Any) -> np.ndarray:
        x = np.asarray(sw, dtype=np.float64)
        if self.simple_params is not None:
            sp = self.simple_params
            sl, su = sp["s_min_w"], sp["s_max_w"]
            if sl == 0.0 and su == 1.0:
                return np.power(x, sp["nW"])
            scaled = np.clip((x - sl) / (su - sl), 0.0, 1.0)
            return np.power(scaled, sp["nW"])
        if self.krW_tab is not None:
            return _eval_tab_nd(self.krW_tab[0], self.krW_tab[1], x)
        return x.copy()

    def eval_kro(self, so: Any) -> np.ndarray:
        x = np.asarray(so, dtype=np.float64)
        if self.simple_params is not None:
            sp = self.simple_params
            sl, su = sp["s_min_o"], sp["s_max_o"]
            if sl == 0.0 and su == 1.0:
                return np.power(x, sp["nO"])
            scaled = np.clip((x - sl) / (su - sl), 0.0, 1.0)
            return np.power(scaled, sp["nO"])
        if self.krO_tab is not None:
            return _eval_tab_nd(self.krO_tab[0], self.krO_tab[1], x)
        return x.copy()

    def eval_pcow(self, sw: Any) -> np.ndarray:
        x = np.asarray(sw, dtype=np.float64)
        if self.pcow_callable is not None:
            flat = np.asarray(value(self.pcow_callable(x.ravel())), dtype=np.float64)
            return flat.reshape(x.shape)
        if self.pcOW_tab is not None:
            return _eval_tab_nd(self.pcOW_tab[0], self.pcOW_tab[1], x)
        return np.zeros_like(x, dtype=np.float64)

    def eval_pv_mult(self, p: Any) -> np.ndarray:
        x = np.asarray(p, dtype=np.float64)
        if self.simple_params is not None:
            cr = self.simple_params.get("cR")
            if cr is None:
                return np.ones_like(x, dtype=np.float64)
            return 1.0 + float(cr) * (x - float(self.simple_params["pRef"]))
        if self.rock_params is not None:
            pref, cr = self.rock_params
            dx = cr * (x - pref)
            return 1.0 + dx + 0.5 * (dx * dx)
        if self.pvm_tab is not None:
            return _eval_tab_nd(self.pvm_tab[0], self.pvm_tab[1], x)
        return np.ones_like(x, dtype=np.float64)


def _eval_tab_nd(xp: np.ndarray, fp: np.ndarray, x: np.ndarray) -> np.ndarray:
    out = interp_table(xp, fp, x.ravel())
    return np.asarray(out, dtype=np.float64).reshape(x.shape)


def _infer_sat_bounds_from_fluid(fluid: ADIFluid) -> Tuple[float, float]:
    """Extract feasible water saturation bounds ``(sw_min, sw_max)``."""
    pts = getattr(fluid, "krPts", None)
    if isinstance(pts, dict) and "w" in pts:
        w_pts = np.asarray(pts["w"], dtype=np.float64).ravel()
        sw_min = float(w_pts[0])
        if "ow" in pts:
            ow_pts = np.asarray(pts["ow"], dtype=np.float64).ravel()
            sw_max = float(min(w_pts[2], 1.0 - ow_pts[1]))
        else:
            sw_max = float(w_pts[2])
        if sw_max > sw_min:
            return sw_min, sw_max

    spec = getattr(fluid, "spec", None)
    if isinstance(spec, dict) and spec.get("kind") == "simple":
        s_min = np.asarray(spec.get("s_min", [0.0, 0.0]), dtype=np.float64).ravel()
        sw_min = float(s_min[0]) if s_min.size > 0 else 0.0
        so_min = float(s_min[1]) if s_min.size > 1 else 0.0
        sw_max = 1.0 - so_min
        if sw_max > sw_min:
            return sw_min, sw_max
    return 0.0, 1.0


def compile_fluid_spec(
    fluid: ADIFluid,
    *,
    p_range: Tuple[float, float] = (1.0e5, 8.0e7),
    n_samples: int = 256,
) -> CompiledFluidSpec:
    """Compile an ``ADIFluid`` into a batched NumPy/PyTorch-ready specification."""
    sw_min, sw_max = _infer_sat_bounds_from_fluid(fluid)
    rhoWS = 1000.0 if fluid.rhoWS is None else float(fluid.rhoWS)
    rhoOS = 800.0 if fluid.rhoOS is None else float(fluid.rhoOS)
    pRef = float(getattr(fluid, "pRef", 0.0))
    cR = 0.0 if fluid.cR is None else float(fluid.cR)

    spec = getattr(fluid, "spec", None)
    pcow_fn = getattr(fluid, "pcOW", None)
    pcow_tab: Optional[Tuple[np.ndarray, np.ndarray]] = None
    if isinstance(spec, dict) and "pcOW_tab" in spec:
        pcow_tab = (spec["pcOW_tab"][0].copy(), spec["pcOW_tab"][1].copy())
        pcow_fn = None
    elif pcow_fn is not None:
        sw_grid = np.linspace(-0.2, 1.2, int(n_samples), dtype=np.float64)
        pc_vals = np.asarray(value(pcow_fn(sw_grid)), dtype=np.float64).ravel()
        pcow_tab = (sw_grid, pc_vals)

    if isinstance(spec, dict) and spec.get("kind") == "simple":
        phases = str(spec["phases"]).upper()
        w_ix = phases.index("W")
        o_ix = phases.index("O")
        s_min_arr = np.asarray(spec["s_min"], dtype=np.float64).ravel()
        total_smin = float(np.sum(s_min_arr))
        s_lo_w = float(s_min_arr[w_ix]) if np.any(s_min_arr > 0.0) else 0.0
        s_hi_w = (1.0 - total_smin + s_lo_w) if np.any(s_min_arr > 0.0) else 1.0
        s_lo_o = float(s_min_arr[o_ix]) if np.any(s_min_arr > 0.0) else 0.0
        s_hi_o = (1.0 - total_smin + s_lo_o) if np.any(s_min_arr > 0.0) else 1.0
        c_arr = np.asarray(spec["c"], dtype=np.float64).ravel()

        return CompiledFluidSpec(
            kind="simple",
            rhoWS=float(spec["rho"][w_ix]),
            rhoOS=float(spec["rho"][o_ix]),
            pRef=float(spec["pRef"]),
            cR=0.0 if spec["cR"] is None else float(spec["cR"]),
            sw_min=sw_min,
            sw_max=sw_max,
            simple_params={
                "pRef": float(spec["pRef"]),
                "cR": spec["cR"],
                "bW": float(spec["b"][w_ix]),
                "bO": float(spec["b"][o_ix]),
                "cW": float(c_arr[w_ix]),
                "cO": float(c_arr[o_ix]),
                "muW": float(spec["mu"][w_ix]),
                "muO": float(spec["mu"][o_ix]),
                "nW": float(spec["n"][w_ix]),
                "nO": float(spec["n"][o_ix]),
                "s_min_w": s_lo_w,
                "s_max_w": s_hi_w,
                "s_min_o": s_lo_o,
                "s_max_o": s_hi_o,
            },
            pcOW_tab=pcow_tab,
            pcow_callable=pcow_fn,
        )

    if isinstance(spec, dict) and spec.get("kind") == "deck":
        pvdo = spec.get("pvdo")
        krW_t = spec.get("krW_tab")
        krO_t = spec.get("krO_tab")
        return CompiledFluidSpec(
            kind="deck",
            rhoWS=float(spec["rhoWS"]),
            rhoOS=float(spec["rhoOS"]),
            pRef=pRef,
            cR=cR,
            sw_min=sw_min,
            sw_max=sw_max,
            pvtw=spec.get("pvtw"),
            pvcdo=spec.get("pvcdo"),
            pvdo_tab=None if pvdo is None else (pvdo[0].copy(), pvdo[1].copy(), pvdo[2].copy()),
            rock_params=spec.get("rock"),
            krW_tab=None if krW_t is None else (krW_t[0].copy(), krW_t[1].copy()),
            krO_tab=None if krO_t is None else (krO_t[0].copy(), krO_t[1].copy()),
            pcOW_tab=pcow_tab,
            pcow_callable=pcow_fn,
        )

    # Generic sampled fallback for custom ADIFluid callables
    p_grid = np.linspace(float(p_range[0]), float(p_range[1]), int(n_samples), dtype=np.float64)
    s_grid = np.linspace(-0.2, 1.2, int(n_samples), dtype=np.float64)
    kr_o_fn = fluid.krO if getattr(fluid, "krO", None) is not None else fluid.krOW
    pvm_tab = None
    if getattr(fluid, "pvMultR", None) is not None:
        pvm_tab = (p_grid, np.asarray(value(fluid.pvMultR(p_grid)), dtype=np.float64).ravel())
    return CompiledFluidSpec(
        kind="sampled",
        rhoWS=rhoWS,
        rhoOS=rhoOS,
        pRef=pRef,
        cR=cR,
        sw_min=sw_min,
        sw_max=sw_max,
        bw_tab=(p_grid, np.asarray(value(fluid.bW(p_grid)), dtype=np.float64).ravel()),
        bo_tab=(p_grid, np.asarray(value(fluid.bO(p_grid)), dtype=np.float64).ravel()),
        muw_tab=(p_grid, np.asarray(value(fluid.muW(p_grid)), dtype=np.float64).ravel()),
        muo_tab=(p_grid, np.asarray(value(fluid.muO(p_grid)), dtype=np.float64).ravel()),
        krW_tab=(s_grid, np.asarray(value(fluid.krW(s_grid)), dtype=np.float64).ravel()),
        krO_tab=(s_grid, np.asarray(value(kr_o_fn(s_grid)), dtype=np.float64).ravel()),
        pcOW_tab=pcow_tab,
        pvm_tab=pvm_tab,
        pcow_callable=pcow_fn,
    )


__all__ = ["CompiledFluidSpec", "compile_fluid_spec"]
