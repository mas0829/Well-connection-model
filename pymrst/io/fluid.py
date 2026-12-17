"""AD fluid constructors from parsed Eclipse ``PROPS`` tables and PVT keywords.

Ports ``autodiff/ad-props/props/{initDeckADIFluid,assignDENSITY,assignPVCDO,assignPVTW,assignPVDO,assignROCK,assignSWOF,assignSWFN,assignSOF2}.m``
and ``autodiff/ad-props/utils/extendTab.m`` from MRST-2026a.
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np

from pymrst.ad.adi import ad_exp, ad_interp1d
from pymrst.ad.fluid import ADIFluid
from pymrst.units import kilogram, meter

ArrayLike = Any


def extend_tab(table: ArrayLike, pm: float = 1.0) -> np.ndarray:
    """Extend a 1D lookup table at both ends by ``pm`` holding endpoint values constant.

    Ports ``autodiff/ad-props/utils/extendTab.m``.
    """
    arr = np.asarray(table, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 1:
        raise ValueError("Table must be a non-empty 2D array.")
    top = arr[0:1, :].copy()
    top[0, 0] -= float(pm)
    bot = arr[-1:, :].copy()
    bot[0, 0] += float(pm)
    return np.vstack([top, arr, bot])


def _swof_points(swof: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute endpoint metrics matching ``assignSWOF.m:getPoints``."""
    pts_w = np.zeros(4, dtype=np.float64)
    pts_w[0] = swof[0, 0]
    zero_w = np.flatnonzero(swof[:, 1] == 0.0)
    pts_w[1] = swof[zero_w[-1], 0] if zero_w.size > 0 else swof[0, 0]
    pts_w[2] = swof[-1, 0]
    pts_w[3] = swof[-1, 1]

    pts_ow = np.zeros(4, dtype=np.float64)
    pts_ow[2] = 1.0
    zero_o = np.flatnonzero(swof[:, 2] <= np.finfo(np.float64).eps)
    pts_ow[1] = 1.0 - swof[zero_o[0], 0] if zero_o.size > 0 else 0.0
    pts_ow[3] = swof[0, 2]
    return pts_w, pts_ow


def init_deck_adi_fluid(deck: Dict[str, Any]) -> ADIFluid:
    """Create an ``ADIFluid`` from a unit-converted (SI) Eclipse deck.

    Ports ``autodiff/ad-props/props/initDeckADIFluid.m`` for single-region
    oil-water / water-oil-gas property tables.
    """
    rspec = deck.get("RUNSPEC", {})
    props = deck.get("PROPS", {})

    phases = ""
    if rspec.get("WATER"):
        phases += "W"
    if rspec.get("OIL"):
        phases += "O"
    if rspec.get("GAS"):
        phases += "G"
    if not phases:
        phases = "WO"

    if "DENSITY" in props:
        dens = np.asarray(props["DENSITY"], dtype=np.float64)
        rho_o, rho_w, rho_g = float(dens[0, 0]), float(dens[0, 1]), float(dens[0, 2])
    else:
        rho_o, rho_w, rho_g = [
            v * kilogram / (meter ** 3) for v in (600.0, 999.014, 1.0)
        ]
    if "OIL" in rspec and rho_o == 0.0:
        rho_o = 1.0
    if "GAS" in rspec and rho_g == 0.0:
        rho_g = 1.0

    fluid = ADIFluid(
        phases=phases,
        rhoWS=rho_w,
        rhoOS=rho_o,
        rhoGS=rho_g,
    )
    spec: Dict[str, Any] = {
        "kind": "deck",
        "phases": phases,
        "rhoWS": rho_w,
        "rhoOS": rho_o,
        "rhoGS": rho_g,
    }

    if "PVTW" in props:
        pvtw = np.asarray(props["PVTW"], dtype=np.float64)
        pwr, bwr, cw, muwr, vbw = [float(x) for x in pvtw[0, :5]]
        fluid.cW = cw
        fluid.muWr = muwr

        def _bw(pw: Any, c_val: float = cw, br: float = bwr, pr: float = pwr) -> Any:
            x = c_val * (pw - pr)
            return (1.0 + x + 0.5 * (x ** 2)) / br

        if vbw > 0.0:
            def _muw(pw: Any, pr: float = pwr, mr: float = muwr, v_val: float = vbw) -> Any:
                y = -v_val * (pw - pr)
                return mr / (1.0 + y + 0.5 * (y ** 2))
        else:
            def _muw(pw: Any, mr: float = muwr) -> Any:
                return pw * 0.0 + mr

        fluid.bW = _bw
        fluid.muW = _muw
        spec["pvtw"] = (pwr, bwr, cw, muwr, vbw)

    if "PVCDO" in props:
        pvcdo = np.asarray(props["PVCDO"], dtype=np.float64)
        por, bor, co, muor, vbo = [float(x) for x in pvcdo[0, :5]]

        def _bo(po: Any, c_val: float = co, br: float = bor, pr: float = por) -> Any:
            return ad_exp(c_val * (po - pr)) / br

        if vbo != 0.0:
            def _muo(po: Any, pr: float = por, mr: float = muor, v_val: float = vbo) -> Any:
                return mr * ad_exp(v_val * (po - pr))
        else:
            def _muo(po: Any, mr: float = muor) -> Any:
                return po * 0.0 + mr

        fluid.bO = _bo
        fluid.muO = _muo
        spec["pvcdo"] = (por, bor, co, muor, vbo)
    elif "PVDO" in props:
        pvdo = np.asarray(props["PVDO"][0], dtype=np.float64)
        p_col = pvdo[:, 0].copy()
        inv_bo_col = (1.0 / pvdo[:, 1]).copy()
        muo_col = pvdo[:, 2].copy()
        fluid.bO = lambda po, px=p_col, by=inv_bo_col: ad_interp1d(px, by, po)
        fluid.muO = lambda po, px=p_col, my=muo_col: ad_interp1d(px, my, po)
        spec["pvdo"] = (p_col, inv_bo_col, muo_col)

    if "ROCK" in props:
        rk = np.asarray(props["ROCK"], dtype=np.float64)
        pref = float(rk[0, 0])
        cr = 0.0 if np.isnan(rk[0, 1]) else float(rk[0, 1])
        fluid.pRef = pref
        fluid.cR = cr

        def _pv_mult(p: Any, c_val: float = cr, pr: float = pref) -> Any:
            x = c_val * (p - pr)
            return 1.0 + x + 0.5 * (x ** 2)

        fluid.pvMultR = _pv_mult
        spec["rock"] = (pref, cr)

    if "SWOF" in props:
        raw_swof = np.asarray(props["SWOF"][0], dtype=np.float64)
        pts_w, pts_ow = _swof_points(raw_swof)
        ext = extend_tab(raw_swof, pm=1.0)

        sw_tab = ext[:, 0].copy()
        krw_tab = ext[:, 1].copy()
        krow_tab = ext[::-1, 2].copy()
        so_tab = (1.0 - sw_tab[::-1]).copy()
        pc_tab = ext[:, 3].copy()

        fluid.krW = lambda sw, sx=sw_tab, ky=krw_tab: ad_interp1d(sx, ky, sw)
        fluid.krOW = lambda so, sx=so_tab, ky=krow_tab: ad_interp1d(sx, ky, so)
        spec["krW_tab"] = (sw_tab, krw_tab)
        spec["krO_tab"] = (so_tab, krow_tab)
        if np.any(pc_tab != 0.0):
            fluid.pcOW = lambda sw, sx=sw_tab, py=pc_tab: ad_interp1d(sx, py, sw)
            spec["pcOW_tab"] = (sw_tab, pc_tab)
        fluid.krPts = {"w": pts_w, "ow": pts_ow}
    else:
        kr_pts: Dict[str, np.ndarray] = {}
        if "SWFN" in props:
            raw_swfn = np.asarray(props["SWFN"][0], dtype=np.float64)
            ext = extend_tab(raw_swfn, pm=1.0)
            sw_tab = ext[:, 0].copy()
            krw_tab = ext[:, 1].copy()
            pc_tab = ext[:, 2].copy()
            fluid.krW = lambda sw, sx=sw_tab, ky=krw_tab: ad_interp1d(sx, ky, sw)
            spec["krW_tab"] = (sw_tab, krw_tab)
            if np.any(pc_tab != 0.0):
                fluid.pcOW = lambda sw, sx=sw_tab, py=pc_tab: ad_interp1d(sx, py, sw)
                spec["pcOW_tab"] = (sw_tab, pc_tab)
            zero_w = np.flatnonzero(raw_swfn[:, 1] == 0.0)
            kr_pts["w"] = np.array(
                [
                    raw_swfn[0, 0],
                    raw_swfn[zero_w[-1], 0] if zero_w.size > 0 else raw_swfn[0, 0],
                    raw_swfn[-1, 0],
                    raw_swfn[-1, 1],
                ],
                dtype=np.float64,
            )
        if "SOF2" in props:
            raw_sof2 = np.asarray(props["SOF2"][0], dtype=np.float64)
            ext = extend_tab(raw_sof2, pm=1.0)
            so_tab = ext[:, 0].copy()
            kro_tab = ext[:, 1].copy()
            fluid.krO = lambda so, sx=so_tab, ky=kro_tab: ad_interp1d(sx, ky, so)
            spec["krO_tab"] = (so_tab, kro_tab)
            zero_o = np.flatnonzero(raw_sof2[:, 1] <= np.finfo(np.float64).eps)
            kr_pts["ow"] = np.array(
                [
                    0.0,
                    raw_sof2[zero_o[-1], 0] if zero_o.size > 0 else raw_sof2[0, 0],
                    raw_sof2[-1, 0],
                    raw_sof2[-1, 1],
                ],
                dtype=np.float64,
            )
        if kr_pts:
            fluid.krPts = kr_pts

    spec["krPts"] = fluid.krPts
    fluid.spec = spec
    return fluid


__all__ = [
    "extend_tab",
    "init_deck_adi_fluid",
]
