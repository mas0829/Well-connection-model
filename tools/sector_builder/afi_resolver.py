#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generic INTERSECT .afi Asset Resolver, Well Cataloger & 3D ROI Selector (P2).

Strictly Python 3.7+ compatible (usable from both Py3.7 sector_builder and Py3.11 sim_mcp).
Parses ANY INTERSECT `.afi` file (including parent restart `.afi` inheritance), discovers:
  - `.gsg` corner-point geometry file
  - `.ixf` files classified by role (PVT, Corey Drainage, Corey Imbibition, Well Connections)
  - `.INIT`, `.SMSPEC`, `.UNSMRY`, `.h5`, and sorted `.X####` restart snapshots
  - Available wells with `(i_mean, j_mean, k_min, k_max, n_conns, role)`
And computes 3D slicing ROIs via 3 modes:
  1) `wells`   : explicit target well list
  2) `nearest` : center well + N nearest active neighbors in (I, J)
  3) `box`     : explicit global `[i_min, i_max, j_min, j_max, k_min, k_max]`
"""

import datetime as dt
import json
import math
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

SECTOR_DIR = Path(__file__).resolve().parent
TOOLS_DIR = SECTOR_DIR.parent
INTERSECT_PARSER_DIR = TOOLS_DIR / "intersect_parser"
for _p in (str(INTERSECT_PARSER_DIR), str(SECTOR_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


_RE_SIM_IX = re.compile(r'SIMULATION\s+ix\s+"([^"]+)"', re.IGNORECASE)
_RE_INCLUDE = re.compile(
    r'INCLUDE\s+["\']([^"\']+)["\'](?:\s*\{([^}]*)\})?',
    re.IGNORECASE,
)
_RE_XFILE = re.compile(r"\.X(\d{4})$", re.IGNORECASE)


def parse_afi_text(afi_path: Union[str, Path]) -> Dict[str, Any]:
    """Parse SIMULATION ix name, INCLUDE entries, and restart declaration from an .afi file."""
    p = Path(afi_path).resolve()
    if not p.is_file():
        raise FileNotFoundError("AFI file not found: {}".format(p))
    text = p.read_text(encoding="utf-8", errors="ignore")
    m_ix = _RE_SIM_IX.search(text)
    sim_ix_name = m_ix.group(1).strip() if m_ix else p.stem

    gsg_refs: List[str] = []
    ixf_refs: List[str] = []
    restart_refs: List[Dict[str, str]] = []
    other_refs: List[str] = []

    for raw_ln in text.splitlines():
        ln = raw_ln.strip()
        if not ln or ln.startswith("#"):
            continue
        m = _RE_INCLUDE.search(ln)
        if not m:
            continue
        fname = m.group(1).strip()
        meta_s = (m.group(2) or "").lower()
        low_f = fname.lower()
        if 'type="gsg"' in meta_s or low_f.endswith(".gsg"):
            if fname not in gsg_refs:
                gsg_refs.append(fname)
        elif 'type="restart"' in meta_s or "_restart." in low_f:
            m_t = re.search(r'time\s*=\s*["\']([^"\']+)["\']', meta_s)
            restart_refs.append({"file": fname, "time": m_t.group(1) if m_t else ""})
        elif 'type="ixf"' in meta_s or low_f.endswith(".ixf"):
            if fname not in ixf_refs:
                ixf_refs.append(fname)
        else:
            other_refs.append(fname)

    return {
        "afi_path": str(p),
        "afi_name": p.name,
        "afi_stem": p.stem,
        "case_dir": str(p.parent),
        "sim_ix_name": sim_ix_name,
        "gsg_refs": gsg_refs,
        "ixf_refs": ixf_refs,
        "restart_refs": restart_refs,
        "other_refs": other_refs,
    }


def _sniff_ixf_capabilities(ixf_path: Path, max_bytes: int = 2_500_000) -> Dict[str, bool]:
    """Quickly classify an .ixf file by scanning keywords without loading multi-GB files."""
    caps = {
        "has_pvt": False,
        "has_corey_drainage": False,
        "has_corey_imbibition": False,
        "has_well_conns": False,
    }
    if not ixf_path.is_file():
        return caps
    low = ixf_path.name.lower()
    if "corey" in low and "imbib" in low:
        caps["has_corey_imbibition"] = True
    if "corey" in low and "drain" in low:
        caps["has_corey_drainage"] = True

    try:
        sz = ixf_path.stat().st_size
        with ixf_path.open("rb") as f:
            head = f.read(min(sz, max_bytes)).decode("latin-1", errors="ignore")
            tail = ""
            if sz > max_bytes:
                f.seek(max(0, sz - 512_000))
                tail = f.read(512_000).decode("latin-1", errors="ignore")
        sample = head + "\n" + tail
        if "BlackOilFluid" in sample or "PVTO" in sample or "PVDG" in sample or "LiveOil" in sample:
            caps["has_pvt"] = True
        if "SaturationFunction" in sample or "Corey" in sample or "RelativePermeability" in sample:
            if "Imbibition" in sample or "imbib" in low:
                caps["has_corey_imbibition"] = True
            else:
                caps["has_corey_drainage"] = True
        if "WellToCellConnections" in sample or "Completion" in sample:
            caps["has_well_conns"] = True
    except Exception:
        pass
    return caps


def _find_parent_restart_afi(case_dir: Path, restart_refs: List[Dict[str, str]]) -> Optional[Path]:
    """Given INCLUDE '<HM_STEM>_Restart.1234', locate sibling '<HM_STEM>.afi' if present."""
    for rr in restart_refs:
        rf = rr.get("file") or ""
        base = re.sub(r"_Restart\.[^.]+$", "", rf, flags=re.IGNORECASE)
        base = re.sub(r"\.[^.]+$", "", base)
        for cand in (case_dir / "{}.afi".format(base), case_dir / "{}.AFI".format(base)):
            if cand.is_file():
                return cand
    return None


def _pick_first_existing(case_dir: Path, stems: Sequence[str], suffix: str) -> Optional[Path]:
    for st in stems:
        if not st:
            continue
        p = case_dir / "{}{}".format(st, suffix)
        if p.is_file():
            return p
    # Fallback: single matching file in directory
    cands = sorted(case_dir.glob("*{}".format(suffix)))
    return cands[0] if cands else None


def resolve_afi_assets(afi_path: Union[str, Path]) -> Dict[str, Any]:
    """Resolve all INTERSECT assets required for generic 3D sector slicing from ANY .afi."""
    parsed = parse_afi_text(afi_path)
    cdir = Path(parsed["case_dir"])
    stem = parsed["afi_stem"]
    sim_ix = parsed["sim_ix_name"]

    parent_afi = _find_parent_restart_afi(cdir, parsed["restart_refs"])
    parent_parsed = parse_afi_text(parent_afi) if parent_afi else None

    # Candidate stems in priority order: exact afi stem -> sim_ix -> parent restart stem
    cand_stems: List[str] = [stem, sim_ix]
    if parent_parsed:
        cand_stems.append(parent_parsed["afi_stem"])
        cand_stems.append(parent_parsed["sim_ix_name"])

    # 1. GSG geometry
    gsg_p: Optional[Path] = None
    for ref in parsed["gsg_refs"] + (parent_parsed["gsg_refs"] if parent_parsed else []):
        cand = cdir / ref
        if cand.is_file():
            gsg_p = cand
            break
    if gsg_p is None:
        gsg_p = _pick_first_existing(cdir, cand_stems, ".gsg")

    # 2. INIT / SMSPEC / UNSMRY / H5
    init_p = _pick_first_existing(cdir, cand_stems, ".INIT")
    smspec_p = _pick_first_existing(cdir, cand_stems, ".SMSPEC")
    unsmry_p = _pick_first_existing(cdir, cand_stems, ".UNSMRY")
    h5_p = _pick_first_existing(cdir, cand_stems, ".h5")

    # 3. Collect .ixf files (target .afi + inherited parent restart .afi)
    ordered_ixf_names: List[str] = []
    for ref in (parent_parsed["ixf_refs"] if parent_parsed else []) + parsed["ixf_refs"]:
        if ref not in ordered_ixf_names:
            ordered_ixf_names.append(ref)

    ixf_files: List[Path] = [cdir / fn for fn in ordered_ixf_names if (cdir / fn).is_file()]
    # Fallback: if no IXF listed in .afi, scan directory
    if not ixf_files:
        ixf_files = sorted(cdir.glob("*.ixf"))

    pvt_ixf: Optional[Path] = None
    corey_drain_ixf: Optional[Path] = None
    corey_imb_ixf: Optional[Path] = None
    conn_ixf_files: List[Path] = []

    for fp in ixf_files:
        caps = _sniff_ixf_capabilities(fp)
        if caps["has_pvt"] and pvt_ixf is None:
            pvt_ixf = fp
        if caps["has_corey_drainage"] and corey_drain_ixf is None:
            corey_drain_ixf = fp
        if caps["has_corey_imbibition"] and corey_imb_ixf is None:
            corey_imb_ixf = fp
        if caps["has_well_conns"]:
            conn_ixf_files.append(fp)

    # Secondary directory scan if PVT/Corey live in sibling HM .ixf files not explicitly chained
    if pvt_ixf is None or (corey_drain_ixf is None and corey_imb_ixf is None):
        for fp in sorted(cdir.glob("*.ixf")):
            if fp in ixf_files:
                continue
            caps = _sniff_ixf_capabilities(fp)
            if pvt_ixf is None and caps["has_pvt"]:
                pvt_ixf = fp
            if corey_drain_ixf is None and caps["has_corey_drainage"]:
                corey_drain_ixf = fp
            if corey_imb_ixf is None and caps["has_corey_imbibition"]:
                corey_imb_ixf = fp

    # 4. Discover sorted .X#### restart steps matching exact stem first, then fallback stems
    x_by_step: Dict[int, Path] = {}
    x_stem_used = stem
    for st in cand_stems:
        found: Dict[int, Path] = {}
        for fp in cdir.glob("{}.X*".format(st)):
            m = _RE_XFILE.search(fp.name)
            if m:
                found[int(m.group(1))] = fp
        if found:
            x_by_step = found
            x_stem_used = st
            break
    if not x_by_step:
        for fp in cdir.glob("*.X*"):
            m = _RE_XFILE.search(fp.name)
            if m:
                x_by_step.setdefault(int(m.group(1)), fp)
                x_stem_used = fp.stem

    restart_steps = [
        {"step": st_n, "filename": x_by_step[st_n].name, "path": str(x_by_step[st_n])}
        for st_n in sorted(x_by_step.keys())
    ]

    # 5. Compatibility & warnings
    missing: List[str] = []
    warnings: List[str] = []
    if gsg_p is None:
        missing.append(".gsg 三维网格")
    if init_p is None:
        missing.append(".INIT 静态物性")
    if smspec_p is None:
        missing.append(".SMSPEC 动态索引")
    if h5_p is None:
        missing.append(".h5 生产动态")
    if not restart_steps:
        missing.append(".X#### 重启初始场")
    if pvt_ixf is None:
        missing.append("PVT 流体 .ixf")
    if corey_drain_ixf is None and corey_imb_ixf is None:
        missing.append("Corey 相渗 .ixf")
    if not conn_ixf_files:
        warnings.append("未在 .ixf 头部检出 WellToCellConnections，切片时将全量扫描已挂载 .ixf")
    if parent_afi is not None:
        warnings.append("已自动继承重启父算例 {} 的流体/相渗/基础射孔定义".format(parent_afi.name))

    return {
        "afi_path": parsed["afi_path"],
        "afi_name": parsed["afi_name"],
        "afi_stem": stem,
        "sim_ix_name": sim_ix,
        "case_dir": str(cdir),
        "parent_restart_afi": str(parent_afi) if parent_afi else None,
        "gsg_path": str(gsg_p) if gsg_p else None,
        "init_path": str(init_p) if init_p else None,
        "smspec_path": str(smspec_p) if smspec_p else None,
        "unsmry_path": str(unsmry_p) if unsmry_p else None,
        "h5_path": str(h5_p) if h5_p else None,
        "pvt_ixf": str(pvt_ixf) if pvt_ixf else None,
        "corey_drain_ixf": str(corey_drain_ixf) if corey_drain_ixf else None,
        "corey_imb_ixf": str(corey_imb_ixf) if corey_imb_ixf else None,
        "conn_ixf_files": [str(p) for p in conn_ixf_files],
        "all_ixf_files": [str(p) for p in ixf_files],
        "x_stem": x_stem_used,
        "restart_steps": restart_steps,
        "default_restart_step": restart_steps[0]["step"] if restart_steps else None,
        "slice_ready": len(missing) == 0,
        "missing": missing,
        "warnings": warnings,
    }


def _grid_dimens_from_gsg_or_init(assets: Dict[str, Any]) -> Tuple[int, int, int]:
    """Quickly read full-field (nx, ny, nz) from .gsg or cached grid_index without heavy I/O."""
    gsg_s = assets.get("gsg_path")
    if gsg_s and Path(gsg_s).is_file():
        try:
            from gsg_parser import GsgFile
            with GsgFile(Path(gsg_s)) as gsg:
                g = gsg.read_grid()
                return int(g["nx"]), int(g["ny"]), int(g["nz"])
        except Exception:
            pass
    default_gi = INTERSECT_PARSER_DIR / "outputs" / "grid_index.npz"
    if default_gi.is_file():
        try:
            import numpy as np
            d = np.load(str(default_gi))
            return int(d["nx"]), int(d["ny"]), int(d["nz"])
        except Exception:
            pass
    return 400, 400, 120


def ensure_grid_index_for_init(init_path: Union[str, Path], gsg_path: Optional[Union[str, Path]] = None) -> Path:
    """Return cached grid_index.npz for `init_path`, reusing default cache or building on demand."""
    ip = Path(init_path).resolve()
    default_gi = INTERSECT_PARSER_DIR / "outputs" / "grid_index.npz"
    # Fast reuse of prebuilt HN/WM grid_index.npz when INIT shares the same full-field grid
    if default_gi.is_file() and ip.parent.name.lower() == "demo_case":
        return default_gi

    cache_dir = ip.parent / ".sim_mcp_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cached_gi = cache_dir / "{}_grid_index.npz".format(ip.stem)
    if cached_gi.is_file() and cached_gi.stat().st_mtime >= ip.stat().st_mtime:
        return cached_gi

    import extract_grid_index as egi
    nx, ny, nz = _grid_dimens_from_gsg_or_init({"gsg_path": str(gsg_path) if gsg_path else None})
    egi.extract_grid_index(ip, cached_gi, nx=nx, ny=ny, nz=nz)
    return cached_gi


def load_or_build_well_catalog(
    assets: Dict[str, Any],
    end_date_iso: str = "2031-12-01",
    force_refresh: bool = False,
) -> Dict[str, Any]:
    """Discover all wells and their global (I, J, K) spans for an .afi, cached to JSON for instant UI."""
    cdir = Path(assets["case_dir"])
    cache_dir = cdir / ".sim_mcp_cache"
    cache_p = cache_dir / "{}_well_catalog.json".format(assets["afi_stem"])

    if not force_refresh and cache_p.is_file():
        try:
            cached = json.loads(cache_p.read_text(encoding="utf-8"))
            if cached.get("afi_stem") == assets["afi_stem"] and cached.get("wells"):
                return cached
        except Exception:
            pass

    ixf_list = [Path(p) for p in (assets.get("conn_ixf_files") or assets.get("all_ixf_files") or []) if Path(p).is_file()]
    if not ixf_list:
        return {
            "afi_stem": assets["afi_stem"],
            "full_dimens": list(_grid_dimens_from_gsg_or_init(assets)),
            "n_wells": 0,
            "wells": [],
            "source": "empty",
        }

    # Optional SMSPEC filter to identify wells with actual dynamic summary vectors
    sm_wells: Set[str] = set()
    inj_hint: Set[str] = set()
    smspec_s = assets.get("smspec_path")
    if smspec_s and Path(smspec_s).is_file():
        try:
            import ecl_common
            sm = ecl_common.parse_smspec(Path(smspec_s))
            for (kw, w, _num) in sm.get("index_map", {}).keys():
                if kw in ("WOPR", "WLPR", "WWIR"):
                    sm_wells.add(str(w))
                if kw == "WWIR":
                    inj_hint.add(str(w))
        except Exception:
            pass

    # Try full extract_well_perfs first; fall back to pure-Python IXF parser if h5py is absent in Py3.11
    by_w: Dict[str, List[Dict[str, Any]]] = {}
    try:
        import extract_well_perfs as ewp
        events = ewp.parse_ixf_events(ixf_list, target_wells=None)
        end_d = dt.datetime.strptime(end_date_iso[:10], "%Y-%m-%d").date()
        conn_state, _ = ewp.resolve_ixf_connections_at_date(events, step_date=end_d)
        for c in conn_state.values():
            w = str(c["well"])
            if sm_wells and w not in sm_wells:
                continue
            by_w.setdefault(w, []).append(c)
    except Exception:
        # Lightweight zero-dependency IXF WellToCellConnections parser (works in any Python env)
        re_wconn = re.compile(r'WellToCellConnections\s+"([^"]+)"', re.IGNORECASE)
        re_row = re.compile(r'"([^"]+)"\s+(\d+)\s+(\d+)\s+(\d+)')
        for fp in ixf_list:
            try:
                cur_well: Optional[str] = None
                in_block = False
                with fp.open("r", encoding="latin-1", errors="ignore") as fh:
                    for raw_ln in fh:
                        if "WellToCellConnections" in raw_ln:
                            m = re_wconn.search(raw_ln)
                            cur_well = m.group(1).strip() if m else None
                            in_block = True
                            continue
                        if not in_block:
                            continue
                        if raw_ln.strip().startswith("}"):
                            in_block = False
                            cur_well = None
                            continue
                        m_r = re_row.search(raw_ln)
                        if m_r:
                            w = m_r.group(1).strip() if not cur_well else cur_well
                            if sm_wells and w not in sm_wells:
                                continue
                            by_w.setdefault(w, []).append({
                                "well": w,
                                "i": int(m_r.group(2)),
                                "j": int(m_r.group(3)),
                                "k": int(m_r.group(4)),
                            })
                        elif cur_well:
                            # Table rows without repeated well name: I J K ...
                            toks = raw_ln.replace("[", " ").replace("]", " ").split()
                            if len(toks) >= 3 and toks[0].isdigit() and toks[1].isdigit() and toks[2].isdigit():
                                if sm_wells and cur_well not in sm_wells:
                                    continue
                                by_w.setdefault(cur_well, []).append({
                                    "well": cur_well,
                                    "i": int(toks[0]),
                                    "j": int(toks[1]),
                                    "k": int(toks[2]),
                                })
            except Exception:
                continue

    wells_out: List[Dict[str, Any]] = []
    for w, conns in sorted(by_w.items()):
        is_ = [int(c["i"]) for c in conns]
        js_ = [int(c["j"]) for c in conns]
        ks_ = [int(c["k"]) for c in conns]
        role = "INJ" if (w.upper().startswith("W") or (w in inj_hint and not w.upper().startswith("P"))) else "PRD"
        wells_out.append({
            "well": w,
            "role": role,
            "n_conns": len(conns),
            "i_mean": round(sum(is_) / float(len(is_)), 1),
            "j_mean": round(sum(js_) / float(len(js_)), 1),
            "i_min": min(is_),
            "i_max": max(is_),
            "j_min": min(js_),
            "j_max": max(js_),
            "k_min": min(ks_),
            "k_max": max(ks_),
        })

    catalog = {
        "afi_stem": assets["afi_stem"],
        "updated_at": dt.datetime.now().isoformat(timespec="seconds"),
        "full_dimens": list(_grid_dimens_from_gsg_or_init(assets)),
        "n_wells": len(wells_out),
        "wells": wells_out,
        "source": "ixf_parsed",
    }
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_p.write_text(json.dumps(catalog, indent=2, ensure_ascii=False), encoding="utf-8")
    except Exception:
        pass
    return catalog


def resolve_roi_and_wells(
    catalog: Dict[str, Any],
    roi_mode: str = "wells",
    core_wells: Optional[Sequence[str]] = None,
    center_well: Optional[str] = None,
    n_neighbors: int = 12,
    box_ijk: Optional[Sequence[int]] = None,
    pad_ij: int = 4,
    k_range: Optional[Tuple[int, int]] = None,
) -> Dict[str, Any]:
    """Compute target core_wells and global 3D (i_min..i_max, j_min..j_max, k_min..k_max) box."""
    nx, ny, nz = [int(x) for x in (catalog.get("full_dimens") or [400, 400, 120])]
    all_wells = list(catalog.get("wells") or [])
    by_name = {w["well"].upper(): w for w in all_wells}

    mode = str(roi_mode or "wells").strip().lower()
    if mode not in ("wells", "nearest", "box"):
        raise ValueError("Unsupported roi_mode {!r} (use wells | nearest | box)".format(roi_mode))

    selected: List[Dict[str, Any]] = []
    if mode == "wells":
        req = [str(w).strip().upper() for w in (core_wells or []) if str(w).strip()]
        if not req:
            raise ValueError("roi_mode='wells' 至少需要指定 1 口目标井")
        missing_w = [w for w in req if w not in by_name]
        if missing_w:
            raise ValueError("以下井号未在该 .afi 射孔目录中检出：{}".format(", ".join(missing_w[:8])))
        selected = [by_name[w] for w in req]
    elif mode == "nearest":
        cw = str(center_well or "").strip().upper()
        if not cw or cw not in by_name:
            raise ValueError("中心井 {!r} 未在该 .afi 射孔目录中检出".format(center_well))
        c_rec = by_name[cw]
        k_n = max(1, min(len(all_wells), int(n_neighbors) + 1))
        ranked = sorted(
            all_wells,
            key=lambda w: math.hypot(float(w["i_mean"]) - float(c_rec["i_mean"]), float(w["j_mean"]) - float(c_rec["j_mean"])),
        )
        selected = ranked[:k_n]
    else:  # box
        if not box_ijk or len(box_ijk) != 6:
            raise ValueError("roi_mode='box' 需要 6 个整数 [i_min, i_max, j_min, j_max, k_min, k_max]")
        bi0, bi1, bj0, bj1, bk0, bk1 = [int(x) for x in box_ijk]
        if bi1 < bi0 or bj1 < bj0 or bk1 < bk0:
            raise ValueError("box_ijk 上下界非法: {}".format(box_ijk))
        i_min = max(1, bi0)
        i_max = min(nx, bi1)
        j_min = max(1, bj0)
        j_max = min(ny, bj1)
        k_min = max(1, bk0)
        k_max = min(nz, bk1)
        selected = [
            w for w in all_wells
            if not (w["i_max"] < i_min or w["i_min"] > i_max or w["j_max"] < j_min or w["j_min"] > j_max or w["k_max"] < k_min or w["k_min"] > k_max)
        ]
        if not selected:
            raise ValueError("指定 I/J/K 框内未检出任何有效射孔井")
        return {
            "roi_mode": mode,
            "core_wells": [w["well"] for w in selected],
            "core_injectors": [w["well"] for w in selected if w["role"] == "INJ"],
            "core_producers": [w["well"] for w in selected if w["role"] != "INJ"],
            "global_box": {"i_min": i_min, "i_max": i_max, "j_min": j_min, "j_max": j_max, "k_min": k_min, "k_max": k_max},
            "full_dimens": [nx, ny, nz],
        }

    pad = max(0, min(30, int(pad_ij)))
    i_min = max(1, min(int(w["i_min"]) for w in selected) - pad)
    i_max = min(nx, max(int(w["i_max"]) for w in selected) + pad)
    j_min = max(1, min(int(w["j_min"]) for w in selected) - pad)
    j_max = min(ny, max(int(w["j_max"]) for w in selected) + pad)
    if k_range is not None:
        k_min, k_max = max(1, int(k_range[0])), min(nz, int(k_range[1]))
    else:
        k_min = max(1, min(int(w["k_min"]) for w in selected) - 3)
        k_max = min(nz, max(int(w["k_max"]) for w in selected) + 5)

    return {
        "roi_mode": mode,
        "core_wells": [w["well"] for w in selected],
        "core_injectors": [w["well"] for w in selected if w["role"] == "INJ"],
        "core_producers": [w["well"] for w in selected if w["role"] != "INJ"],
        "global_box": {"i_min": i_min, "i_max": i_max, "j_min": j_min, "j_max": j_max, "k_min": k_min, "k_max": k_max},
        "full_dimens": [nx, ny, nz],
    }
