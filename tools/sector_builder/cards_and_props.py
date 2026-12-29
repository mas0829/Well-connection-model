#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Parse INTERSECT BlackOil PVT, Rock, and Corey RelPerm IXF cards into ECLIPSE/OPM .DATA format.

Strictly Python 3.7.0 compatible. Reads directly from:
- DEMO_CASE_HM_IX.ixf (RockCompressibility, BlackOilFluidModel "PVTNUM_1")
- DEMO_COREY_DRAINAGE.ixf (SATNUM_1..SATNUM_50 Corey params)
"""

import math
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np


def parse_blackoil_pvt_from_ixf(ixf_path: Union[str, Path]) -> Dict[str, Any]:
    """Extract ROCK, DENSITY, PVTW, PVDG, and PVTO directly from HM_V2_ECL2IX_IX.ixf."""
    p = Path(ixf_path)
    if not p.is_file():
        raise FileNotFoundError("IXF file not found: {}".format(p))

    # Only read first ~600 lines where RockCompressibility & BlackOilFluidModel live
    lines: List[str] = []
    with p.open("r", encoding="utf-8", errors="replace") as f:
        for i, ln in enumerate(f):
            lines.append(ln)
            if i > 1200 and "Equilibrium" in ln:
                break
    text = "".join(lines)

    # 1. RockCompressibility
    rock_ref_p = 4000.0
    rock_cr = 3.9e-6
    m_rock = re.search(r'RockCompressibility\s+"[^"]+"\s*\{([^}]+)\}', text, re.S)
    if m_rock:
        mrp = re.search(r"RefPressure\s*=\s*([0-9.eE+-]+)", m_rock.group(1))
        mcr = re.search(r"PoreVolCompressibility\s*=\s*([0-9.eE+-]+)", m_rock.group(1))
        if mrp:
            rock_ref_p = float(mrp.group(1))
        if mcr:
            rock_cr = float(mcr.group(1))

    # 2. Surface densities
    oil_rho = 50.97
    gas_rho = 0.06747
    wat_rho = 69.89
    m_orho = re.search(r"OilSurfaceDensity\s*=\s*([0-9.eE+-]+)", text)
    m_grho = re.search(r"GasSurfaceDensity\s*=\s*([0-9.eE+-]+)", text)
    if m_orho:
        oil_rho = float(m_orho.group(1))
    if m_grho:
        gas_rho = float(m_grho.group(1))

    # 3. WaterCompressibilities -> PVTW
    pvtw = {
        "ref_p": 2514.4,
        "bw": 1.0453,
        "cw": 2.2828e-6,
        "mu_w": 0.35985,
        "c_mu": 7.7655e-6,
    }
    m_wc = re.search(r"WaterCompressibilities\s*\{([^}]+)\}", text, re.S)
    if m_wc:
        blk = m_wc.group(1)
        for key, pat in (
            ("wat_rho", r"SurfaceDensity\s*=\s*([0-9.eE+-]+)"),
            ("ref_p", r"RefPressure\s*=\s*([0-9.eE+-]+)"),
            ("bw", r"FormationVolumeFactor\s*=\s*([0-9.eE+-]+)"),
            ("mu_w", r"Viscosity\s*=\s*([0-9.eE+-]+)"),
            ("cw", r"Compressibility\s*=\s*([0-9.eE+-]+)"),
            ("c_mu", r"ViscosityCompressibility\s*=\s*([0-9.eE+-]+)"),
        ):
            mm = re.search(pat, blk)
            if mm:
                if key == "wat_rho":
                    wat_rho = float(mm.group(1))
                else:
                    pvtw[key] = float(mm.group(1))

    # 4. UndersaturatedGasTable -> PVDG (Pressure, Bg [RB/Mscf], Viscosity [cP])
    pvdg_rows: List[Tuple[float, float, float]] = []
    m_gas = re.search(r'UndersaturatedGasTable\s+"[^"]+"\s*\[(.*?)\]', text, re.S)
    if not m_gas:
        raise ValueError("Could not find UndersaturatedGasTable in {}".format(p))
    for ln in m_gas.group(1).splitlines():
        toks = ln.split()
        if len(toks) == 3:
            try:
                pvdg_rows.append((float(toks[0]), float(toks[1]), float(toks[2])))
            except ValueError:
                continue

    # 5. OilTable -> PVTO grouped by SubTableIndex
    # Columns: SubTableIndex, SolutionGOR, Pressure, FormationVolumeFactor, Viscosity
    m_oil = re.search(r'OilTable\s+"[^"]+"\s*\[(.*?)\]', text, re.S)
    if not m_oil:
        raise ValueError("Could not find OilTable in {}".format(p))
    subtables: Dict[int, List[Tuple[float, float, float, float]]] = {}
    for ln in m_oil.group(1).splitlines():
        toks = ln.split()
        if len(toks) == 5:
            try:
                sub_idx = int(toks[0])
                rs = float(toks[1])
                pres = float(toks[2])
                bo = float(toks[3])
                mu_o = float(toks[4])
                subtables.setdefault(sub_idx, []).append((rs, pres, bo, mu_o))
            except ValueError:
                continue

    pvto_groups: List[Dict[str, Any]] = []
    for sidx in sorted(subtables.keys()):
        rows = sorted(subtables[sidx], key=lambda x: x[1])
        rs_val = rows[0][0]
        pvto_groups.append(
            {
                "sub_index": sidx,
                "rs": rs_val,
                "p_bub": rows[0][1],
                "rows": [(r[1], r[2], r[3]) for r in rows],  # (P, Bo, mu_o)
            }
        )

    # Ensure strictly increasing bubble-point pressure & Rs for OPM Flow PVTO validator
    pvto_groups.sort(key=lambda g: g["rs"])

    return {
        "source": str(p),
        "density": {"oil": oil_rho, "water": wat_rho, "gas": gas_rho},
        "rock": {"ref_p": rock_ref_p, "cr": rock_cr},
        "pvtw": pvtw,
        "pvdg": sorted(pvdg_rows, key=lambda x: x[0]),
        "pvto": pvto_groups,
    }


def pvto_rs_at_pressure(pvt: Dict[str, Any], pressure_arr: np.ndarray) -> np.ndarray:
    """Interpolate saturated solution GOR Rs_sat(P) [Mscf/STB] from PVTO bubble-point curve."""
    groups = pvt["pvto"]
    p_bub = np.array([g["p_bub"] for g in groups], dtype=np.float64)
    rs_bub = np.array([g["rs"] for g in groups], dtype=np.float64)
    p_in = np.asarray(pressure_arr, dtype=np.float64)
    return np.interp(p_in, p_bub, rs_bub)


def parse_corey_drainage_ixf(ixf_path: Union[str, Path]) -> Dict[int, Dict[str, float]]:
    """Parse SATNUM_1..SATNUM_50 Corey relperm exponents and endpoints (merging split IXF blocks)."""
    p = Path(ixf_path)
    if not p.is_file():
        raise FileNotFoundError("Corey IXF not found: {}".format(p))
    text = p.read_text(encoding="utf-8", errors="replace")

    # INTERSECT IXF often splits each SATNUM into two SaturationFunction blocks:
    # block 1 sets Exponent & EndPointRelPerm; block 2 sets Connate/Residual/MaximumSaturation.
    # Merge non-null fields incrementally instead of overwriting with defaults!
    defaults = {
        "nw": 2.6,
        "krw_max": 0.55,
        "no": 2.5,
        "krow_max": 0.97,
        "nog": 4.5,
        "krog_max": 0.97,
        "ng": 1.5,
        "krg_max": 1.0,
        "swl": 0.08,
        "sw_max": 0.88,
        "sowcr": 0.12,
    }
    raw_merged: Dict[int, Dict[str, float]] = {}
    pos = 0
    pat = re.compile(r"SaturationFunction\s+((?:\"SATNUM_\d+\"\s*)+)\{")
    while True:
        m = pat.search(text, pos)
        if not m:
            break
        sat_ids = [int(x) for x in re.findall(r"SATNUM_(\d+)", m.group(1))]
        depth = 1
        i = m.end()
        n = len(text)
        while i < n and depth > 0:
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
            i += 1
        body = text[m.end() : i - 1]
        pos = i

        def _parse_block(name: str) -> Dict[str, float]:
            mm = re.search(r'CoreyRelPerm\s+"' + re.escape(name) + r'"\s*\{([^}]+)\}', body, re.S)
            if not mm:
                return {}
            blk = mm.group(1)
            out: Dict[str, float] = {}
            for field in ("Exponent", "EndPointRelPerm", "ConnateSaturation", "ResidualSaturation", "MaximumSaturation"):
                mf = re.search(field + r"\s*=\s*([0-9.eE+-]+)", blk)
                if mf:
                    out[field] = float(mf.group(1))
            return out

        bw = _parse_block("KRW_V_SW_COREY")
        bo = _parse_block("KROW_V_SO_COREY")
        bog = _parse_block("KROG_V_SO_COREY")
        bg = _parse_block("KRG_V_SG_COREY")

        for sid in sat_ids:
            rec = raw_merged.setdefault(sid, {})
            if "Exponent" in bw:
                rec["nw"] = bw["Exponent"]
            if "EndPointRelPerm" in bw:
                rec["krw_max"] = bw["EndPointRelPerm"]
            if "ConnateSaturation" in bw:
                rec["swl"] = bw["ConnateSaturation"]
            if "MaximumSaturation" in bw:
                rec["sw_max"] = bw["MaximumSaturation"]
            if "Exponent" in bo:
                rec["no"] = bo["Exponent"]
            if "EndPointRelPerm" in bo:
                rec["krow_max"] = bo["EndPointRelPerm"]
            if "ResidualSaturation" in bo:
                rec["sowcr"] = bo["ResidualSaturation"]
            if "Exponent" in bog:
                rec["nog"] = bog["Exponent"]
            if "EndPointRelPerm" in bog:
                rec["krog_max"] = bog["EndPointRelPerm"]
            if "Exponent" in bg:
                rec["ng"] = bg["Exponent"]
            if "EndPointRelPerm" in bg:
                rec["krg_max"] = bg["EndPointRelPerm"]

    result: Dict[int, Dict[str, float]] = {}
    for sid, rec in raw_merged.items():
        merged = dict(defaults)
        merged.update(rec)
        result[sid] = merged
    return result


def build_swof_table(
    corey: Dict[str, float],
    swl: float = 0.05,
    sowcr: float = 0.05,
    n_pts: int = 21,
) -> List[Tuple[float, float, float, float]]:
    """Build strictly monotonic ECLIPSE SWOF rows (Sw, krw, krow, Pcow=0)."""
    sw_max = max(swl + 0.05, min(0.995, 1.0 - sowcr))
    nw = float(corey["nw"])
    no = float(corey["no"])
    krw_m = float(corey["krw_max"])
    kro_m = float(corey["krow_max"])

    sws = np.linspace(swl, sw_max, n_pts)
    rows: List[Tuple[float, float, float, float]] = []
    for idx, sw in enumerate(sws):
        se = max(0.0, min(1.0, (float(sw) - swl) / max(sw_max - swl, 1e-9)))
        krw = 0.0 if idx == 0 else krw_m * (se ** nw)
        kro = kro_m if idx == 0 else (0.0 if idx == len(sws) - 1 else kro_m * ((1.0 - se) ** no))
        rows.append((float(sw), float(krw), float(kro), 0.0))
    if sw_max < 1.0 - 1e-6:
        rows.append((1.0, krw_m, 0.0, 0.0))
    return rows


def build_sgof_table(
    corey: Dict[str, float],
    swl: float = 0.05,
    sgcr: float = 0.05,
    sogcr: float = 0.15,
    n_pts: int = 21,
) -> List[Tuple[float, float, float, float]]:
    """Build strictly monotonic ECLIPSE SGOF rows (Sg, krg, krog, Pcog=0).

    Note: ECLIPSE requires Sg_max <= 1.0 - Swl (connate water in SWOF).
    """
    sg_max = max(0.20, 1.0 - swl)
    sg_eff_max = max(sgcr + 0.05, min(sg_max - 0.01, sg_max - sogcr))
    ng = float(corey["ng"])
    nog = float(corey["nog"])
    krg_m = float(corey["krg_max"])
    krog_m = float(corey["krog_max"])

    rows: List[Tuple[float, float, float, float]] = [(0.0, 0.0, krog_m, 0.0)]
    if sgcr > 1e-5:
        rows.append((float(sgcr), 0.0, krog_m * ((1.0 - sgcr / max(sg_eff_max, 1e-6)) ** nog) if sgcr < sg_eff_max else 0.0, 0.0))

    sgs = np.linspace(max(sgcr, 0.0), sg_eff_max, n_pts)[1:]
    for idx, sg in enumerate(sgs):
        se_g = max(0.0, min(1.0, (float(sg) - sgcr) / max(sg_eff_max - sgcr, 1e-9)))
        se_o = max(0.0, min(1.0, (sg_eff_max - float(sg)) / max(sg_eff_max, 1e-9)))
        krg = krg_m * (se_g ** ng)
        krog = 0.0 if idx == len(sgs) - 1 else krog_m * (se_o ** nog)
        rows.append((float(sg), float(krg), float(krog), 0.0))

    if sg_eff_max < sg_max - 1e-6:
        rows.append((float(sg_max), krg_m, 0.0, 0.0))

    # Guarantee strictly non-decreasing krg and non-increasing krog
    clean: List[Tuple[float, float, float, float]] = []
    prev_sg = -1.0
    for sg, krg, krog, pc in rows:
        if sg <= prev_sg + 1e-6:
            continue
        if clean:
            krg = max(krg, clean[-1][1])
            krog = min(krog, clean[-1][2])
        clean.append((sg, krg, krog, pc))
        prev_sg = sg
    return clean


def render_props_pvt_relperm_inc(
    pvt: Dict[str, Any],
    corey_map: Dict[int, Dict[str, float]],
    used_satnums: Sequence[int],
    ref_swl: float = 0.05,
    ref_sowcr: float = 0.05,
    ref_sgcr: float = 0.05,
    ref_sogcr: float = 0.15,
) -> str:
    """Render standard ECLIPSE/OPM PROPS_PVT_RELPERM.INC text for remapped SATNUMs 1..N."""
    lines: List[str] = []
    lines.append("-- Auto-translated from INTERSECT HM_V2_ECL2IX_IX.ixf & BC_IX_Corey_Drainage*.ixf")
    lines.append("-- Unit system: ECLIPSE_FIELD (psia, RB, STB, Mscf, cP, lb/ft3)")
    lines.append("")

    # DENSITY
    d = pvt["density"]
    lines.append("DENSITY")
    lines.append("  {:.5f}  {:.5f}  {:.5f} /".format(d["oil"], d["water"], d["gas"]))
    lines.append("")

    # ROCK
    rk = pvt["rock"]
    lines.append("ROCK")
    lines.append("  {:.3f}  {:.6e} /".format(rk["ref_p"], rk["cr"]))
    lines.append("")

    # PVTW
    pw = pvt["pvtw"]
    lines.append("PVTW")
    lines.append(
        "  {:.3f}  {:.6f}  {:.6e}  {:.6f}  {:.6e} /".format(
            pw["ref_p"], pw["bw"], pw["cw"], pw["mu_w"], pw["c_mu"]
        )
    )
    lines.append("")

    # PVDG
    lines.append("PVDG")
    for pres, bg, mu_g in pvt["pvdg"]:
        lines.append("  {:10.3f}  {:12.6f}  {:10.6f}".format(pres, bg, mu_g))
    lines.append("/")
    lines.append("")

    # PVTO
    lines.append("PVTO")
    for grp in pvt["pvto"]:
        rs = grp["rs"]
        rows = grp["rows"]
        for r_idx, (pres, bo, mu_o) in enumerate(rows):
            if r_idx == 0:
                lines.append("  {:10.5f}  {:10.3f}  {:10.6f}  {:10.6f}".format(rs, pres, bo, mu_o))
            else:
                lines.append("              {:10.3f}  {:10.6f}  {:10.6f}".format(pres, bo, mu_o))
        lines[-1] = lines[-1] + " /"
    lines.append("/")
    lines.append("")

    # SWOF (one table per remapped SATNUM in exact order of used_satnums)
    default_corey = corey_map.get(1) or next(iter(corey_map.values()))
    lines.append("-- SWOF tables remapped from original SATNUMs: {}".format(list(used_satnums)))
    lines.append("SWOF")
    for orig_sid in used_satnums:
        c = corey_map.get(int(orig_sid), default_corey)
        rows = build_swof_table(c, swl=ref_swl, sowcr=ref_sowcr)
        lines.append("-- Original SATNUM_{}".format(orig_sid))
        for sw, krw, kro, pc in rows:
            lines.append("  {:.6f}  {:.6f}  {:.6f}  {:.4f}".format(sw, krw, kro, pc))
        lines.append("/")
    lines.append("")

    # SGOF
    lines.append("SGOF")
    for orig_sid in used_satnums:
        c = corey_map.get(int(orig_sid), default_corey)
        rows = build_sgof_table(c, swl=ref_swl, sgcr=ref_sgcr, sogcr=ref_sogcr)
        lines.append("-- Original SATNUM_{}".format(orig_sid))
        for sg, krg, krog, pc in rows:
            lines.append("  {:.6f}  {:.6f}  {:.6f}  {:.4f}".format(sg, krg, krog, pc))
        lines.append("/")
    lines.append("")

    return "\n".join(lines)
