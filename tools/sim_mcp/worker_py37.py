#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Strictly Python 3.7.0 compatible resident cache engine and JSON-RPC worker.

Freezes and reuses existing modules in ./tools\\intersect_parser
without modifying them, while keeping lightweight indexes & handles resident in RAM:
- .SMSPEC vector index & well/group/keyword sets
- Open h5py handle + /general/time + LRU cache of queried 1D summary vectors
- grid_index.npz (NX, NY, NZ, NACT, cellid, porv)
- Parsed *_IX.ixf WellToCellConnections events indexed by well name
- .INIT / .X#### Eclipse binary record byte-offset catalogs (header-only scan)
- .UNALN byte-offset index by (pattern_set, date_iso) for millisecond seek queries
- .afi dependency manifest & CSVControl discovery
- Layer-slice LRU cache (capped at 4 slices to bound memory)
"""

from collections import OrderedDict
import contextlib
import csv
import datetime as dt
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import struct
import sys
import time
import traceback
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

# Ensure tools/intersect_parser is importable and Conda DLLs are bootstrapped FIRST.
SIM_MCP_DIR = Path(__file__).resolve().parent
TOOLS_DIR = SIM_MCP_DIR.parent
INTERSECT_PARSER_DIR = TOOLS_DIR / "intersect_parser"
if str(INTERSECT_PARSER_DIR) not in sys.path:
    sys.path.insert(0, str(INTERSECT_PARSER_DIR))

import ecl_common  # noqa: E402  (runs setup_conda_env())
import h5py  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import extract_grid_index as egi  # noqa: E402
import extract_layer_slice as els  # noqa: E402
import extract_summary as esum  # noqa: E402
import extract_well_perfs as ewp  # noqa: E402
import parse_allocation as palloc  # noqa: E402
import probe_intersect as pinspect  # noqa: E402
import query_well_cells as qwc  # noqa: E402
import verify_outputs as vout  # noqa: E402


DEFAULT_RUNTIME_DIR = SIM_MCP_DIR / "runtime"
DEFAULT_MAX_CASES = 4
DEFAULT_MAX_H5_VECTORS = 8000
DEFAULT_MAX_LAYER_SLICES = 4
DEFAULT_MAX_WELL_CELL_QUERIES = 64


def _file_sig(path: Optional[Path]) -> Optional[Tuple[str, int, int]]:
    if path is None or not path.is_file():
        return None
    st = path.stat()
    return (str(path.resolve()), int(st.st_mtime_ns), int(st.st_size))


def _sanitize_slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", text).strip("_") or "case"


def _aggregate_summary_df(
    df: pd.DataFrame,
    group_cols: List[str],
    start_col_name: str,
    end_col_name: str,
) -> pd.DataFrame:
    """Pandas 0.23.4 compatible grouped aggregation producing flat column names."""
    agg_df = (
        df.groupby(group_cols, as_index=True)
        .agg({"value": ["mean", "min", "max", "count"], "date": ["min", "max"]})
        .reset_index()
    )
    rename_map = {
        ("value", "mean"): "mean_value",
        ("value", "min"): "min_value",
        ("value", "max"): "max_value",
        ("value", "count"): "steps",
        ("date", "min"): start_col_name,
        ("date", "max"): end_col_name,
    }
    flat_cols: List[str] = []
    for col in agg_df.columns:
        if isinstance(col, tuple):
            flat_cols.append(rename_map.get(col, str(col[0])))
        else:
            flat_cols.append(str(col))
    agg_df.columns = flat_cols
    return agg_df


def _parse_iso_date(text: str) -> dt.date:
    return dt.datetime.strptime(text[:10], "%Y-%m-%d").date()


def _json_safe(obj: Any) -> Any:
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        if math.isfinite(obj):
            return obj
        return None
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.generic):
        return _json_safe(obj.item())
    if isinstance(obj, np.ndarray):
        return [_json_safe(x) for x in obj.tolist()]
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(x) for x in obj]
    return str(obj)


def scan_eclipse_record_catalog(path: Path) -> Dict[str, List[Dict[str, Any]]]:
    """Scan only 24B headers of an Eclipse binary file (.INIT/.X####), seeking past payloads."""
    catalog: Dict[str, List[Dict[str, Any]]] = {}
    with path.open("rb") as f:
        while True:
            hdr_offset = f.tell()
            b = f.read(4)
            if not b or len(b) < 4:
                break
            hl = struct.unpack(">I", b)[0]
            if hl != 16:
                raise ValueError("Expected Eclipse 16B header in {}, got {}".format(path, hl))
            hdr = f.read(16)
            if len(hdr) < 16:
                raise EOFError("Truncated Eclipse header in {}".format(path))
            hend = struct.unpack(">I", f.read(4))[0]
            if hend != 16:
                raise ValueError("Header trailer mismatch in {}: {}".format(path, hend))

            kw = hdr[0:8].decode("ascii", errors="replace").strip()
            cnt = struct.unpack(">i", hdr[8:12])[0]
            dtype = hdr[12:16].decode("ascii", errors="replace").strip()
            esz = ecl_common.resolve_eclipse_elem_size(dtype)
            need = cnt * esz
            got = 0
            while got < need:
                bl_b = f.read(4)
                if len(bl_b) < 4:
                    raise EOFError("Truncated data block length for {} in {}".format(kw, path))
                bl = struct.unpack(">I", bl_b)[0]
                f.seek(bl + 4, 1)
                got += bl

            catalog.setdefault(kw, []).append(
                {
                    "keyword": kw,
                    "dtype": dtype,
                    "count": int(cnt),
                    "header_offset": int(hdr_offset),
                }
            )
    return catalog


def _read_single_eclipse_record_at(f: Any, header_offset: int) -> Tuple[str, str, int, bytes]:
    f.seek(header_offset)
    b = f.read(4)
    if len(b) < 4:
        raise EOFError("Truncated record header at {}".format(header_offset))
    hl = struct.unpack(">I", b)[0]
    if hl != 16:
        raise ValueError("Invalid record header len {} at {}".format(hl, header_offset))
    hdr = f.read(16)
    hend = struct.unpack(">I", f.read(4))[0]
    if hend != 16:
        raise ValueError("Invalid record trailer len {} at {}".format(hend, header_offset))
    kw = hdr[0:8].decode("ascii", errors="replace").strip()
    count = struct.unpack(">i", hdr[8:12])[0]
    dtype = hdr[12:16].decode("ascii", errors="replace").strip()
    esz = ecl_common.resolve_eclipse_elem_size(dtype)
    need = count * esz
    chunks: List[bytes] = []
    got = 0
    while got < need:
        bl = struct.unpack(">I", f.read(4))[0]
        payload = f.read(bl)
        bend = struct.unpack(">I", f.read(4))[0]
        if bend != bl:
            raise ValueError("Block trailer mismatch for {}: {} != {}".format(kw, bl, bend))
        chunks.append(payload)
        got += len(payload)
    return kw, dtype, count, b"".join(chunks)


def read_eclipse_wanted_fast(
    path: Path,
    catalog: Dict[str, List[Dict[str, Any]]],
    wanted: Sequence[str],
) -> Dict[str, Union[np.ndarray, List[str]]]:
    """Read only wanted records by seeking directly to cached header offsets."""
    targets: List[int] = []
    for kw in wanted:
        for entry in catalog.get(kw, ()):
            targets.append(int(entry["header_offset"]))
    targets.sort()
    out: Dict[str, Union[np.ndarray, List[str]]] = {}
    with path.open("rb") as f:
        for off in targets:
            kw, dtype, count, raw = _read_single_eclipse_record_at(f, off)
            out[kw] = ecl_common.decode_eclipse_array(dtype, count, raw)
    return out


class CaseSession:
    """Resident in-memory index and handle cache for one simulation case."""

    def __init__(
        self,
        case_id: str,
        case_dir: Path,
        stem: Optional[str] = None,
        runtime_dir: Optional[Path] = None,
        grid_index_path: Optional[Path] = None,
    ) -> None:
        self.case_id = case_id
        self.case_dir = case_dir.resolve()
        self.runtime_dir = (runtime_dir or DEFAULT_RUNTIME_DIR) / _sanitize_slug(case_id)
        self.exports_dir = self.runtime_dir / "exports"
        self.exports_dir.mkdir(parents=True, exist_ok=True)

        self.created_at = time.time()
        self.last_used_at = self.created_at
        self.hits = 0
        self.misses = 0

        self.inventory = self._discover_case_files(stem, grid_index_path)
        self.stem = self.inventory["stem"]

        # Resident caches (all paired with file signature for auto-invalidation)
        self._smspec_sig: Optional[Tuple[str, int, int]] = None
        self._smspec: Optional[Dict[str, Any]] = None
        self._smspec_meta: Optional[Dict[str, Any]] = None

        self._h5_sig: Optional[Tuple[str, int, int]] = None
        self._h5_handle: Optional[Any] = None
        self._h5_time: Optional[np.ndarray] = None
        self._h5_start_date: Optional[Tuple[int, ...]] = None
        self._h5_dates: Optional[List[str]] = None
        self._h5_kw_subkeys: Optional[Dict[str, Set[str]]] = None
        self._h5_vec_lru: "OrderedDict[Tuple[str, int], np.ndarray]" = OrderedDict()

        self._grid_sig: Optional[Tuple[str, int, int]] = None
        self._grid_index: Optional[Dict[str, Any]] = None

        self._ixf_sigs: Optional[Tuple[Tuple[str, int, int], ...]] = None
        self._ixf_events_by_well: Optional[Dict[str, List[Dict[str, Any]]]] = None
        self._ixf_wells_sorted: Optional[List[str]] = None

        self._eclipse_catalogs: Dict[str, Tuple[Tuple[str, int, int], Dict[str, List[Dict[str, Any]]]]] = {}

        self._unaln_sig: Optional[Tuple[str, int, int]] = None
        self._unaln_index: Optional[Dict[str, Any]] = None

        self._afi_cache: Dict[str, Tuple[Tuple[str, int, int], Dict[str, Any]]] = {}

        self._layer_lru: "OrderedDict[Tuple[Any, ...], Dict[str, Any]]" = OrderedDict()
        self._well_cells_lru: "OrderedDict[Tuple[Any, ...], Dict[str, Any]]" = OrderedDict()

    def close(self) -> None:
        if self._h5_handle is not None:
            try:
                self._h5_handle.close()
            except Exception:
                pass
            self._h5_handle = None

    def _discover_case_files(
        self,
        stem: Optional[str],
        explicit_grid_index: Optional[Path],
    ) -> Dict[str, Any]:
        if not self.case_dir.is_dir():
            raise FileNotFoundError("Case directory not found: {}".format(self.case_dir))

        smspec_files = sorted(p for p in self.case_dir.glob("*.SMSPEC") if p.is_file() and p.stat().st_size > 0)
        h5_files = sorted(p for p in self.case_dir.glob("*.h5") if p.is_file() and p.stat().st_size > 0)
        init_files = sorted(p for p in self.case_dir.glob("*.INIT") if p.is_file() and p.stat().st_size > 0)
        gsg_files = sorted(p for p in self.case_dir.glob("*.gsg") if p.is_file() and p.stat().st_size > 0)
        afi_files = sorted(p for p in self.case_dir.glob("*.afi") if p.is_file())
        unaln_files = sorted(p for p in self.case_dir.glob("*.UNALN") if p.is_file() and p.stat().st_size > 0)
        alloc_files = sorted(p for p in self.case_dir.glob("*.ALLOC") if p.is_file() and p.stat().st_size > 0)
        unsmry_files = sorted(p for p in self.case_dir.glob("*.UNSMRY") if p.is_file() and p.stat().st_size > 0)
        restart_gsg_files = sorted(self.case_dir.glob("*Restart*/reservoir1/reservoir.gsg"))

        available_stems = sorted(
            {p.stem for p in smspec_files}
            | {p.stem for p in h5_files}
            | {p.stem for p in init_files}
        )

        chosen_stem = stem
        if not chosen_stem:
            # Prefer a stem that has both .SMSPEC and .h5, choosing the largest .h5
            both = [p for p in h5_files if (self.case_dir / "{}.SMSPEC".format(p.stem)).is_file()]
            if both:
                chosen_stem = max(both, key=lambda p: p.stat().st_size).stem
            elif smspec_files:
                chosen_stem = smspec_files[0].stem
            elif init_files:
                chosen_stem = init_files[0].stem
            elif gsg_files:
                chosen_stem = gsg_files[0].stem
            else:
                chosen_stem = self.case_dir.name

        def _pick_by_stem(files: List[Path], suffix: str) -> Optional[Path]:
            exact = self.case_dir / "{}{}".format(chosen_stem, suffix)
            if exact.is_file() and exact.stat().st_size > 0:
                return exact
            # Prefix match (e.g. DEMO_CASE_BASE -> DEMO_CASE.gsg / DEMO_CASE_BASE.INIT -> DEMO_CASE_HM.INIT)
            for p in files:
                if chosen_stem.startswith(p.stem) or p.stem in chosen_stem:
                    return p
            return files[0] if files else None

        ixf_ecl2ix = sorted(self.case_dir.glob("*_ECL2IX_IX.ixf"))
        if not ixf_ecl2ix:
            ixf_ecl2ix = sorted(self.case_dir.glob("*_IX.ixf"))
        if not ixf_ecl2ix:
            ixf_ecl2ix = sorted(self.case_dir.glob("*.ixf"))

        # Discover existing grid_index.npz without clobbering anything
        grid_npz: Optional[Path] = explicit_grid_index
        if grid_npz is None:
            cand_paths = [
                self.runtime_dir / "grid_index.npz",
                self.case_dir / "grid_index.npz",
                INTERSECT_PARSER_DIR / "outputs" / "grid_index.npz",
            ]
            for cp in cand_paths:
                if cp.is_file() and cp.stat().st_size > 0:
                    grid_npz = cp
                    break

        return {
            "stem": chosen_stem,
            "available_stems": available_stems,
            "smspec": _pick_by_stem(smspec_files, ".SMSPEC"),
            "h5": _pick_by_stem(h5_files, ".h5"),
            "unsmry": _pick_by_stem(unsmry_files, ".UNSMRY"),
            "init": _pick_by_stem(init_files, ".INIT"),
            "gsg": _pick_by_stem(gsg_files, ".gsg"),
            "unaln": _pick_by_stem(unaln_files, ".UNALN"),
            "alloc": _pick_by_stem(alloc_files, ".ALLOC"),
            "restart_gsg": restart_gsg_files[0] if restart_gsg_files else None,
            "ixfs": [p for p in ixf_ecl2ix if p.is_file()],
            "afis": afi_files,
            "grid_index_npz": grid_npz,
            "all_unalns": [str(p) for p in unaln_files],
            "all_afis": [str(p) for p in afi_files],
        }

    # ------------------------------------------------------------------
    # Resident index loaders (auto-invalidate on file mtime/size change)
    # ------------------------------------------------------------------
    def ensure_smspec(self) -> Tuple[Dict[str, Any], Dict[str, Any], bool]:
        p = self.inventory.get("smspec")
        if p is None or not p.is_file():
            raise FileNotFoundError("No .SMSPEC file found for stem {!r} in {}".format(self.stem, self.case_dir))
        sig = _file_sig(p)
        if self._smspec is not None and self._smspec_sig == sig:
            self.hits += 1
            return self._smspec, self._smspec_meta, True

        self.misses += 1
        sm = ecl_common.parse_smspec(p)
        wells: Set[str] = set()
        groups: Set[str] = set()
        kw_counts: Dict[str, int] = {}
        kw_units: Dict[str, str] = {}
        keywords = sm["keywords"]
        names = sm["names"]
        units = sm["units"]

        for i, kw in enumerate(keywords):
            if not kw:
                continue
            kw_counts[kw] = kw_counts.get(kw, 0) + 1
            if kw not in kw_units and i < len(units):
                kw_units[kw] = units[i]
            nm = names[i] if i < len(names) else ""
            if nm and nm not in (":+:+:+:+", "FIELD"):
                if kw[0] in ("W", "C"):
                    wells.add(nm)
                elif kw[0] == "G":
                    groups.add(nm)

        meta = {
            "dimens": sm["dimens"],
            "n_vectors": len(keywords),
            "start_date": list(sm["start_date"]),
            "wells": sorted(wells),
            "groups": sorted(groups),
            "keywords": sorted(kw_counts.keys()),
            "keyword_counts": kw_counts,
            "keyword_units": kw_units,
        }
        self._smspec = sm
        self._smspec_meta = meta
        self._smspec_sig = sig
        return sm, meta, False

    def ensure_h5(self) -> Tuple[Any, Dict[str, Any], bool]:
        p = self.inventory.get("h5")
        if p is None or not p.is_file():
            raise FileNotFoundError("No .h5 file found for stem {!r} in {}".format(self.stem, self.case_dir))
        sig = _file_sig(p)
        if self._h5_handle is not None and self._h5_sig == sig:
            self.hits += 1
            return self._h5_handle, {
                "time": self._h5_time,
                "start_date": self._h5_start_date,
                "dates": self._h5_dates,
                "kw_subkeys": self._h5_kw_subkeys,
            }, True

        self.misses += 1
        self.close()
        self._h5_vec_lru.clear()
        h5f = h5py.File(str(p), "r")
        h5_time = h5f["/general/time"][:].astype(np.float32, copy=True)
        h5_start = tuple(int(x) for x in h5f["/general/start_date"][:])
        dates = [ecl_common.ecl_date_from_days(h5_start, float(t)) for t in h5_time]
        kw_subkeys: Dict[str, Set[str]] = {}
        if "/summary_vectors" in h5f:
            sv = h5f["/summary_vectors"]
            for kw in sv.keys():
                kw_subkeys[str(kw)] = set(str(k) for k in sv[kw].keys())

        self._h5_handle = h5f
        self._h5_time = h5_time
        self._h5_start_date = h5_start
        self._h5_dates = dates
        self._h5_kw_subkeys = kw_subkeys
        self._h5_sig = sig
        return h5f, {
            "time": h5_time,
            "start_date": h5_start,
            "dates": dates,
            "kw_subkeys": kw_subkeys,
        }, False

    def _get_h5_vector(self, kw: str, sidx: int) -> Optional[Tuple[np.ndarray, bool]]:
        h5f, h5meta, _ = self.ensure_h5()
        key = (kw, int(sidx))
        if key in self._h5_vec_lru:
            self._h5_vec_lru.move_to_end(key)
            self.hits += 1
            return self._h5_vec_lru[key], True

        subkeys = h5meta["kw_subkeys"].get(kw)
        if not subkeys or str(sidx) not in subkeys:
            return None

        self.misses += 1
        arr = h5f["/summary_vectors/{}/{}/values".format(kw, sidx)][:].astype(np.float32, copy=True)
        self._h5_vec_lru[key] = arr
        while len(self._h5_vec_lru) > DEFAULT_MAX_H5_VECTORS:
            self._h5_vec_lru.popitem(last=False)
        return arr, False

    def ensure_grid_index(self, build_if_missing: bool = False) -> Tuple[Optional[Dict[str, Any]], bool]:
        npz_p = self.inventory.get("grid_index_npz")
        if npz_p is not None and npz_p.is_file():
            sig = _file_sig(npz_p)
            if self._grid_index is not None and self._grid_sig == sig:
                self.hits += 1
                return self._grid_index, True

            # Verify grid dimensions match SMSPEC if SMSPEC exists
            gi = egi.load_grid_index(npz_p)
            if self.inventory.get("smspec") is not None:
                _, sm_meta, _ = self.ensure_smspec()
                dim = sm_meta.get("dimens") or []
                if len(dim) >= 4 and (int(dim[1]), int(dim[2]), int(dim[3])) != (gi["nx"], gi["ny"], gi["nz"]):
                    gi = None
            if gi is not None:
                self.misses += 1
                self._grid_index = gi
                self._grid_sig = sig
                return gi, False

        if not build_if_missing:
            return None, False

        init_p = self.inventory.get("init")
        if init_p is None or not init_p.is_file():
            raise FileNotFoundError("Cannot build grid_index: no .INIT file in {}".format(self.case_dir))
        self.misses += 1
        out_npz = self.runtime_dir / "grid_index.npz"
        gi = egi.build_grid_index(init_path=init_p, gsg_path=self.inventory.get("gsg"), out_path=out_npz)
        self.inventory["grid_index_npz"] = out_npz
        self._grid_index = gi
        self._grid_sig = _file_sig(out_npz)
        return gi, False

    def ensure_ixf_events(self, ixf_paths: Optional[Sequence[Path]] = None) -> Tuple[Dict[str, List[Dict[str, Any]]], bool]:
        paths = [Path(p) for p in (ixf_paths or self.inventory.get("ixfs") or [])]
        if not paths:
            raise FileNotFoundError("No *_IX.ixf files found in {}".format(self.case_dir))
        sigs = tuple(_file_sig(p) for p in paths)
        if self._ixf_events_by_well is not None and self._ixf_sigs == sigs:
            self.hits += 1
            return self._ixf_events_by_well, True

        self.misses += 1
        events = ewp.parse_ixf_events(paths, target_wells=None)
        by_well: Dict[str, List[Dict[str, Any]]] = {}
        for ev in events:
            w = ev["well"]
            by_well.setdefault(w, []).append(ev)
        self._ixf_events_by_well = by_well
        self._ixf_wells_sorted = sorted(by_well.keys())
        self._ixf_sigs = sigs
        return by_well, False

    def ensure_eclipse_catalog(self, path: Path) -> Tuple[Dict[str, List[Dict[str, Any]]], bool]:
        key = str(path.resolve())
        sig = _file_sig(path)
        if sig is None:
            raise FileNotFoundError("Eclipse binary file not found: {}".format(path))
        cached = self._eclipse_catalogs.get(key)
        if cached is not None and cached[0] == sig:
            self.hits += 1
            return cached[1], True
        self.misses += 1
        cat = scan_eclipse_record_catalog(path)
        self._eclipse_catalogs[key] = (sig, cat)
        return cat, False

    def ensure_unaln_index(self, unaln_path: Optional[Path] = None) -> Tuple[Dict[str, Any], bool]:
        p = unaln_path or self.inventory.get("unaln")
        if p is None or not p.is_file():
            raise FileNotFoundError("No .UNALN file found in {}".format(self.case_dir))
        sig = _file_sig(p)
        if self._unaln_index is not None and self._unaln_sig == sig:
            self.hits += 1
            return self._unaln_index, True

        # Check disk cache in runtime_dir so even fresh restarts load in ~5ms
        disk_idx_path = self.runtime_dir / "{}.unaln_idx.json".format(_sanitize_slug(p.stem))
        if disk_idx_path.is_file():
            try:
                disk_obj = json.loads(disk_idx_path.read_text(encoding="utf-8"))
                if tuple(disk_obj.get("sig", ())) == tuple(sig):
                    self.hits += 1
                    self._unaln_index = disk_obj
                    self._unaln_sig = sig
                    return disk_obj, True
            except Exception:
                pass

        self.misses += 1
        spans: Dict[str, List[List[int]]] = {}
        dates_seen: Set[str] = set()
        psets_seen: Set[str] = set()
        line_count = 0

        with p.open("rb") as f:
            _h1 = f.readline()
            _h2 = f.readline()
            cur_key: Optional[str] = None
            cur_start = f.tell()
            while True:
                pos = f.tell()
                raw = f.readline()
                if not raw:
                    if cur_key is not None and pos > cur_start:
                        spans.setdefault(cur_key, []).append([cur_start, pos])
                    break
                if not raw.strip():
                    continue
                line_count += 1
                parts = raw.split(b"\t", 4)
                if len(parts) < 4:
                    continue
                pset = parts[0].decode("utf-8", errors="replace").strip()
                d_iso = palloc._parse_date_any(parts[3].decode("utf-8", errors="replace"))
                psets_seen.add(pset)
                dates_seen.add(d_iso)
                k = "{}|{}".format(pset, d_iso)
                if cur_key is None:
                    cur_key = k
                    cur_start = pos
                elif k != cur_key:
                    spans.setdefault(cur_key, []).append([cur_start, pos])
                    cur_key = k
                    cur_start = pos

        idx_obj = {
            "sig": list(sig),
            "path": str(p.resolve()),
            "line_count": line_count,
            "pattern_sets": sorted(psets_seen),
            "dates": sorted(dates_seen),
            "spans": spans,
        }
        try:
            disk_idx_path.write_text(json.dumps(idx_obj, ensure_ascii=False), encoding="utf-8")
        except Exception:
            pass
        self._unaln_index = idx_obj
        self._unaln_sig = sig
        return idx_obj, False

    def inspect_afi(self, afi_path: Optional[Path] = None) -> Tuple[Dict[str, Any], bool]:
        afis = self.inventory.get("afis") or []
        target = afi_path or (afis[0] if afis else None)
        if target is None or not target.is_file():
            raise FileNotFoundError("No .afi file found in {}".format(self.case_dir))
        key = str(target.resolve())
        sig = _file_sig(target)
        cached = self._afi_cache.get(key)
        if cached is not None and cached[0] == sig:
            self.hits += 1
            return cached[1], True

        self.misses += 1
        text = target.read_text(encoding="utf-8", errors="replace")
        sim_blocks: List[Dict[str, Any]] = []
        top_includes: List[Dict[str, Any]] = []
        cur_sim: Optional[Dict[str, Any]] = None
        depth = 0
        inc_re = re.compile(r'INCLUDE\s+"([^"]+)"(?:\s*\{(.*)\})?', re.IGNORECASE)
        sim_re = re.compile(r'SIMULATION\s+([A-Za-z0-9_]+)(?:\s+"([^"]+)")?\s*\{', re.IGNORECASE)
        csv_re = re.compile(r'FileName\s*=\s*"([^"]+)"', re.IGNORECASE)

        for lineno, raw_line in enumerate(text.splitlines(), 1):
            s = raw_line.strip()
            if not s or s.startswith("#"):
                continue
            m_sim = sim_re.match(s)
            if m_sim and depth == 0:
                cur_sim = {
                    "engine": m_sim.group(1),
                    "name": m_sim.group(2) or "",
                    "includes": [],
                    "extensions": [],
                }
                sim_blocks.append(cur_sim)
            m_inc = inc_re.search(s)
            if m_inc:
                rel_ref = m_inc.group(1)
                attrs = (m_inc.group(2) or "").strip()
                ref_p = (target.parent / rel_ref)
                entry: Dict[str, Any] = {
                    "line": lineno,
                    "file": rel_ref,
                    "attrs": attrs,
                    "exists": ref_p.exists(),
                    "size_bytes": ref_p.stat().st_size if ref_p.is_file() else None,
                    "csv_controls": [],
                }
                if ref_p.is_file() and ref_p.suffix.lower() == ".ixf" and ref_p.stat().st_size < 2 * 1024 * 1024:
                    try:
                        ixf_txt = ref_p.read_text(encoding="utf-8", errors="replace")
                        entry["csv_controls"] = csv_re.findall(ixf_txt)
                    except Exception:
                        pass
                if cur_sim is not None and depth >= 1:
                    cur_sim["includes"].append(entry)
                else:
                    top_includes.append(entry)
            if cur_sim is not None and s.upper().startswith("EXTENSION"):
                cur_sim["extensions"].append(s)

            depth += s.count("{") - s.count("}")
            if depth <= 0:
                depth = 0
                cur_sim = None

        manifest = {
            "afi_path": str(target.resolve()),
            "simulations": sim_blocks,
            "top_includes": top_includes,
            "all_afi_files": [str(p.name) for p in afis],
        }
        self._afi_cache[key] = (sig, manifest)
        return manifest, False

    # ------------------------------------------------------------------
    # Query operations
    # ------------------------------------------------------------------
    def query_summary(
        self,
        entities: Optional[Sequence[str]] = None,
        keywords: Optional[Sequence[str]] = None,
        date_range: Optional[Sequence[str]] = None,
        aggregate: str = "raw",
        start_date_for_window: Optional[str] = None,
        export_csv: bool = True,
        preview_limit: int = 40,
    ) -> Dict[str, Any]:
        t0 = time.time()
        self.last_used_at = t0
        sm, sm_meta, sm_hit = self.ensure_smspec()
        _, h5meta, h5_hit = self.ensure_h5()
        h5_time = h5meta["time"]
        dates = h5meta["dates"]

        ent_set = {e.strip() for e in entities if e and e.strip()} if entities else None
        kw_list = [k.strip() for k in keywords if k and k.strip()] if keywords else list(esum.DEFAULT_KEYWORDS)
        use_all_kw = len(kw_list) == 1 and kw_list[0].upper() == "ALL"
        kw_set = None if use_all_kw else set(kw_list)

        selected: List[Dict[str, Any]] = []
        seen_idx: Set[int] = set()
        sm_kws = sm["keywords"]
        sm_names = sm["names"]
        sm_nums = sm["nums"]
        sm_units = sm["units"]

        for idx, kw in enumerate(sm_kws):
            if not kw:
                continue
            if kw_set is not None and kw not in kw_set:
                continue
            nm = sm_names[idx] if idx < len(sm_names) else ""
            if kw[0] in ("W", "G", "C") and nm in ("", ":+:+:+:+"):
                continue
            etype = esum.classify_entity_type(kw)
            if etype == "FIELD" and not nm:
                nm = "FIELD"
            if ent_set is not None and nm not in ent_set:
                continue
            if idx not in seen_idx:
                seen_idx.add(idx)
                selected.append(
                    {
                        "smspec_index": idx,
                        "entity_type": etype,
                        "entity_name": nm,
                        "keyword": kw,
                        "num": int(sm_nums[idx]) if idx < len(sm_nums) else 0,
                        "unit": sm_units[idx] if idx < len(sm_units) else "",
                    }
                )

        # Filter dates if requested
        step_mask = np.ones(len(dates), dtype=bool)
        if date_range and len(date_range) == 2:
            d0, d1 = str(date_range[0])[:10], str(date_range[1])[:10]
            step_mask = np.array([(d >= d0 and d <= d1) for d in dates], dtype=bool)

        vec_hits = 0
        vec_misses = 0
        raw_rows: List[Dict[str, Any]] = []
        step_indices = np.where(step_mask)[0]

        for vec in selected:
            res = self._get_h5_vector(vec["keyword"], vec["smspec_index"])
            if res is None:
                continue
            vals, was_hit = res
            if was_hit:
                vec_hits += 1
            else:
                vec_misses += 1
            for si in step_indices:
                raw_rows.append(
                    {
                        "stem": self.stem,
                        "entity_type": vec["entity_type"],
                        "entity_name": vec["entity_name"],
                        "keyword": vec["keyword"],
                        "num": vec["num"],
                        "unit": vec["unit"],
                        "unit_system": ecl_common.UNIT_SYSTEM,
                        "date": dates[int(si)],
                        "time_days": float(h5_time[int(si)]),
                        "value": float(vals[int(si)]),
                        "smspec_index": vec["smspec_index"],
                    }
                )

        df = pd.DataFrame(raw_rows)
        agg_mode = (aggregate or "raw").lower()
        out_df = df

        if not df.empty and agg_mode == "monthly_calendar":
            df = df.copy()
            df["target_month"] = df["date"].str.slice(0, 7)
            grouped = _aggregate_summary_df(
                df,
                ["stem", "entity_type", "entity_name", "keyword", "num", "unit", "unit_system", "target_month"],
                "first_date",
                "last_date",
            )
            # Calendar days in each month for rate->volume reference
            def _cal_days(ym: str) -> int:
                y, m = int(ym[:4]), int(ym[5:7])
                if m == 12:
                    return 31
                return (dt.date(y, m + 1, 1) - dt.date(y, m, 1)).days

            grouped["calendar_days"] = grouped["target_month"].map(_cal_days)
            grouped["est_month_bbl_if_rate"] = np.where(
                grouped["unit"].str.contains("STB/DAY", case=False, na=False),
                grouped["mean_value"] * grouped["calendar_days"],
                np.nan,
            )
            out_df = grouped
        elif not df.empty and agg_mode in ("first_30d", "day_31_90"):
            anchor_str = start_date_for_window or dates[0]
            anchor_d = _parse_iso_date(anchor_str)
            day_offsets = df["date"].map(lambda s: (_parse_iso_date(s) - anchor_d).days)
            df = df.copy()
            df["day_offset"] = day_offsets
            if agg_mode == "first_30d":
                sub = df[(df["day_offset"] >= 0) & (df["day_offset"] < 30)]
            else:
                sub = df[(df["day_offset"] >= 30) & (df["day_offset"] < 90)]
            if sub.empty:
                out_df = sub
            else:
                out_df = _aggregate_summary_df(
                    sub,
                    ["stem", "entity_type", "entity_name", "keyword", "num", "unit", "unit_system"],
                    "window_start",
                    "window_end",
                )
                out_df["window_mode"] = agg_mode
                out_df["anchor_date"] = anchor_str

        csv_path_str: Optional[str] = None
        if export_csv:
            tag = _sanitize_slug("{}_{}_{}".format(self.stem, agg_mode, int(time.time() * 1000) % 1000000))
            csv_p = self.exports_dir / "summary_{}.csv".format(tag)
            with csv_p.open("w", encoding="utf-8", newline="") as cf:
                out_df.to_csv(cf, index=False, na_rep="")
            csv_path_str = str(csv_p)

        elapsed_ms = round((time.time() - t0) * 1000.0, 2)
        preview = out_df.head(max(0, int(preview_limit))).to_dict(orient="records") if not out_df.empty else []

        return _json_safe(
            {
                "case_id": self.case_id,
                "stem": self.stem,
                "unit_system": ecl_common.UNIT_SYSTEM,
                "aggregate": agg_mode,
                "matched_vectors": len(selected),
                "rows_count": int(len(out_df)),
                "cache_hit": bool(sm_hit and h5_hit and vec_misses == 0),
                "cache_detail": {
                    "smspec_hit": sm_hit,
                    "h5_handle_hit": h5_hit,
                    "vector_hits": vec_hits,
                    "vector_misses": vec_misses,
                },
                "elapsed_ms": elapsed_ms,
                "exported_csv": csv_path_str,
                "preview": preview,
            }
        )

    def query_well_cells(
        self,
        wells: Sequence[str],
        steps: Optional[Sequence[str]] = None,
        source_mode: str = "init_plus_x",
        cutoff_date: Optional[str] = None,
        export_csv: bool = True,
        preview_limit: int = 40,
    ) -> Dict[str, Any]:
        t0 = time.time()
        self.last_used_at = t0
        wells_clean = tuple(sorted({w.strip() for w in wells if w and w.strip()}))
        if not wells_clean:
            raise ValueError("At least one well name must be specified")

        steps_clean = tuple("{:04d}".format(int(s)) for s in steps) if steps else ()
        mode_clean = (source_mode or "init_plus_x").lower()
        if mode_clean not in ("init_plus_x", "gsg_direct"):
            raise ValueError("source_mode must be 'init_plus_x' or 'gsg_direct', got {!r}".format(source_mode))

        cache_key = (wells_clean, steps_clean, mode_clean, cutoff_date or "")
        if cache_key in self._well_cells_lru:
            self._well_cells_lru.move_to_end(cache_key)
            self.hits += 1
            cached = dict(self._well_cells_lru[cache_key])
            cached["cache_hit"] = True
            cached["elapsed_ms"] = round((time.time() - t0) * 1000.0, 2)
            return cached

        by_well, ixf_hit = self.ensure_ixf_events()
        missing_wells = [w for w in wells_clean if w not in by_well]
        if missing_wells:
            raise ValueError("Wells {} not found in cached IXF WellToCellConnections".format(missing_wells))

        # Flatten only events for target wells -> <1ms!
        target_events: List[Dict[str, Any]] = []
        for w in wells_clean:
            target_events.extend(by_well[w])
        target_events.sort(key=lambda e: (e["sort_date"], e["file_idx"], e["order"]))

        eff_date = _parse_iso_date(cutoff_date) if cutoff_date else dt.date(9999, 12, 31)
        conn_state, _ = ewp.resolve_ixf_connections_at_date(target_events, step_date=eff_date)
        conns = list(conn_state.values())
        conns.sort(key=lambda r: (r["well"], int(r["k"]), int(r["i"]), int(r["j"]), str(r["completion"])))
        if not conns:
            raise ValueError("No connections resolved for wells {} at {}".format(wells_clean, eff_date))

        unique_ijks = sorted({(int(c["i"]), int(c["j"]), int(c["k"])) for c in conns})
        use_gsg_direct = mode_clean == "gsg_direct" or (self.inventory.get("init") is None)

        rows: List[Dict[str, Any]] = []
        gsg_p = self.inventory.get("gsg")

        if use_gsg_direct:
            # Delegate exact geometry/property read via existing query_well_cells helpers
            if gsg_p is None:
                raise FileNotFoundError("gsg_direct mode requires a .gsg file in {}".format(self.case_dir))
            out_csv_path = self.exports_dir / "well_cells_{}_{}.csv".format(
                _sanitize_slug("_".join(wells_clean[:3])), int(time.time() * 1000) % 1000000
            )
            res = qwc.query_well_cells(
                wells=list(wells_clean),
                case_dir=self.case_dir,
                stem=self.stem,
                ixf_paths=self.inventory["ixfs"],
                gsg_path=gsg_p,
                restart_gsg_path=self.inventory.get("restart_gsg"),
                gsg_only=True,
                out_csv=out_csv_path if export_csv else None,
            )
            if export_csv and out_csv_path.is_file():
                with out_csv_path.open("r", encoding="utf-8-sig", newline="") as cf:
                    df = pd.read_csv(cf)
            else:
                df = pd.DataFrame()
            result = _json_safe(
                {
                    "case_id": self.case_id,
                    "stem": self.stem,
                    "mode": "gsg_direct",
                    "wells_queried": list(wells_clean),
                    "unique_cells": len(unique_ijks),
                    "rows_returned": res["rows_returned"],
                    "cache_hit": False,
                    "ixf_cache_hit": ixf_hit,
                    "elapsed_ms": round((time.time() - t0) * 1000.0, 2),
                    "exported_csv": res.get("out_csv"),
                    "preview": df.head(max(0, int(preview_limit))).to_dict(orient="records") if not df.empty else [],
                    "unit_system": ecl_common.UNIT_SYSTEM,
                }
            )
        else:
            init_p = self.inventory["init"]
            assert init_p is not None
            xy_map = qwc._enrich_xy_from_gsg(gsg_p, unique_ijks) if gsg_p is not None else {}

            # Fast path using cached grid_index + Eclipse header-offset catalog!
            gi, gi_hit = self.ensure_grid_index(build_if_missing=True)
            assert gi is not None
            nx, ny, nz = int(gi["nx"]), int(gi["ny"]), int(gi["nz"])
            cellid = gi["cellid"]
            porv_active = gi["porv"]

            # Compute active_idx using vectorized egi.ijk_to_active (<0.1ms!)
            i_vec = np.array([ijk[0] for ijk in unique_ijks], dtype=np.int64)
            j_vec = np.array([ijk[1] for ijk in unique_ijks], dtype=np.int64)
            k_vec = np.array([ijk[2] for ijk in unique_ijks], dtype=np.int64)
            target_aidx = np.asarray(
                egi.ijk_to_active(cellid, nx, ny, nz, i_vec, j_vec, k_vec),
                dtype=np.int32,
            )
            porv_vals = np.array(
                [float(porv_active[a]) if a >= 0 else 0.0 for a in target_aidx],
                dtype=np.float64,
            )

            init_cat, init_cat_hit = self.ensure_eclipse_catalog(init_p)
            wanted_init = (
                "PORO", "PERMX", "PERMY", "PERMZ", "NTG", "FIPNUM",
                "DEPTH", "TOPS", "BOTTOMS", "DX", "DY", "DZ",
            )
            init_raw = read_eclipse_wanted_fast(init_p, init_cat, wanted_init)
            init_sliced: Dict[str, np.ndarray] = {"PORV": porv_vals}
            v_mask = target_aidx >= 0
            for kw, arr in init_raw.items():
                a = np.asarray(arr, dtype=np.float64)
                out_a = np.full(len(unique_ijks), np.nan, dtype=np.float64)
                if a.size == int(gi["nact"]):
                    out_a[v_mask] = a[target_aidx[v_mask]]
                elif a.size == nx * ny * nz:
                    flat_idx = np.array(
                        [(i1 - 1) + nx * (j1 - 1) + nx * ny * (k1 - 1) for (i1, j1, k1) in unique_ijks],
                        dtype=np.int64,
                    )
                    out_a = a[flat_idx]
                init_sliced[kw] = out_a
                del a

            step_files: List[Tuple[str, Optional[Path]]] = []
            if steps_clean:
                for st_tag in steps_clean:
                    xp = self.case_dir / "{}.X{}".format(self.stem, st_tag)
                    if not xp.is_file():
                        raise FileNotFoundError("Restart file not found: {}".format(xp))
                    step_files.append((st_tag, xp))
            else:
                step_files.append(("STATIC_ONLY", None))

            ijk_to_idx = {ijk: idx for idx, ijk in enumerate(unique_ijks)}
            for st_tag, x_path in step_files:
                step_date_iso = ""
                dyn_sliced: Dict[str, np.ndarray] = {}
                if x_path is not None:
                    x_cat, _ = self.ensure_eclipse_catalog(x_path)
                    x_raw = read_eclipse_wanted_fast(
                        x_path, x_cat, ("INTEHEAD", "PRESSURE", "SOIL", "SWAT", "SGAS")
                    )
                    if "INTEHEAD" in x_raw:
                        ih = np.asarray(x_raw["INTEHEAD"], dtype=np.int32)
                        if len(ih) >= 67 and ih[66] > 0:
                            step_date_iso = "{:04d}-{:02d}-{:02d}".format(int(ih[66]), int(ih[65]), int(ih[64]))
                    for kw in ("PRESSURE", "SOIL", "SWAT", "SGAS"):
                        if kw in x_raw:
                            a = np.asarray(x_raw[kw], dtype=np.float64)
                            out_a = np.full(len(unique_ijks), np.nan, dtype=np.float64)
                            out_a[v_mask] = a[target_aidx[v_mask]]
                            dyn_sliced[kw] = out_a
                            del a

                for c in conns:
                    ijk = (int(c["i"]), int(c["j"]), int(c["k"]))
                    u = ijk_to_idx[ijk]
                    xy = xy_map.get(ijk, {})
                    fip_v = init_sliced.get("FIPNUM", np.full(len(unique_ijks), np.nan))[u]
                    rows.append(
                        {
                            "mode": "init_plus_x",
                            "well": c["well"],
                            "completion": c["completion"],
                            "step_tag": st_tag,
                            "date": step_date_iso,
                            "i": ijk[0],
                            "j": ijk[1],
                            "k": ijk[2],
                            "is_active": 1 if target_aidx[u] >= 0 else 0,
                            "ixf_status": c.get("ixf_status", ""),
                            "transmissibility": c["transmissibility"],
                            "kh": c["kh"],
                            "skin": c["skin"],
                            "x_world_ft": xy.get("x_world_ft", float("nan")),
                            "y_world_ft": xy.get("y_world_ft", float("nan")),
                            "tops_ft": float(init_sliced["TOPS"][u]) if "TOPS" in init_sliced else xy.get("tops_ft", float("nan")),
                            "bottoms_ft": float(init_sliced["BOTTOMS"][u]) if "BOTTOMS" in init_sliced else xy.get("bottoms_ft", float("nan")),
                            "depth_ft": float(init_sliced["DEPTH"][u]) if "DEPTH" in init_sliced else xy.get("depth_ft", float("nan")),
                            "dx_ft": float(init_sliced["DX"][u]) if "DX" in init_sliced else xy.get("dx_ft", float("nan")),
                            "dy_ft": float(init_sliced["DY"][u]) if "DY" in init_sliced else xy.get("dy_ft", float("nan")),
                            "dz_ft": float(init_sliced["DZ"][u]) if "DZ" in init_sliced else xy.get("dz_ft", float("nan")),
                            "poro": float(init_sliced["PORO"][u]) if "PORO" in init_sliced else float("nan"),
                            "permx_md": float(init_sliced["PERMX"][u]) if "PERMX" in init_sliced else float("nan"),
                            "permy_md": float(init_sliced["PERMY"][u]) if "PERMY" in init_sliced else float("nan"),
                            "permz_md": float(init_sliced["PERMZ"][u]) if "PERMZ" in init_sliced else float("nan"),
                            "ntg": float(init_sliced["NTG"][u]) if "NTG" in init_sliced else float("nan"),
                            "porv_rb": float(init_sliced["PORV"][u]) if "PORV" in init_sliced else float("nan"),
                            "fipnum": int(fip_v) if not math.isnan(fip_v) else "",
                            "pressure_psi": float(dyn_sliced["PRESSURE"][u]) if "PRESSURE" in dyn_sliced else float("nan"),
                            "soil_frac": float(dyn_sliced["SOIL"][u]) if "SOIL" in dyn_sliced else float("nan"),
                            "swat_frac": float(dyn_sliced["SWAT"][u]) if "SWAT" in dyn_sliced else float("nan"),
                            "sgas_frac": float(dyn_sliced["SGAS"][u]) if "SGAS" in dyn_sliced else float("nan"),
                            "unit_system": ecl_common.UNIT_SYSTEM,
                        }
                    )

            df = pd.DataFrame(rows, columns=qwc.QUERY_COLUMNS)
            out_csv_str: Optional[str] = None
            if export_csv:
                out_csv_p = self.exports_dir / "well_cells_{}_{}.csv".format(
                    _sanitize_slug("_".join(wells_clean[:3])), int(time.time() * 1000) % 1000000
                )
                with out_csv_p.open("w", encoding="utf-8", newline="") as cf:
                    df.to_csv(cf, index=False, na_rep="")
                out_csv_str = str(out_csv_p)

            # Compute kh-weighted pressure per (well, step_tag)
            open_p_kh: Dict[str, float] = {}
            if not df.empty and steps_clean:
                for (w, st), grp in df.groupby(["well", "step_tag"]):
                    op = grp[
                        (grp["is_active"] == 1)
                        & (grp["ixf_status"].astype(str).str.upper() == "OPEN")
                        & np.isfinite(grp["pressure_psi"])
                    ]
                    if not op.empty:
                        w_kh = np.where(np.isfinite(op["kh"]) & (op["kh"] > 0), op["kh"], 1.0)
                        open_p_kh["{}@{}".format(w, st)] = float(np.sum(op["pressure_psi"] * w_kh) / np.sum(w_kh))

            result = _json_safe(
                {
                    "case_id": self.case_id,
                    "stem": self.stem,
                    "mode": "init_plus_x",
                    "wells_queried": list(wells_clean),
                    "unique_cells": len(unique_ijks),
                    "rows_returned": int(len(df)),
                    "open_p_kh_psi": open_p_kh,
                    "cache_hit": False,
                    "cache_detail": {
                        "ixf_hit": ixf_hit,
                        "grid_index_hit": gi_hit,
                        "init_catalog_hit": init_cat_hit,
                    },
                    "elapsed_ms": round((time.time() - t0) * 1000.0, 2),
                    "exported_csv": out_csv_str,
                    "preview": df.head(max(0, int(preview_limit))).to_dict(orient="records") if not df.empty else [],
                    "unit_system": ecl_common.UNIT_SYSTEM,
                }
            )

        self._well_cells_lru[cache_key] = result
        while len(self._well_cells_lru) > DEFAULT_MAX_WELL_CELL_QUERIES:
            self._well_cells_lru.popitem(last=False)
        return result

    def extract_layer_slice(
        self,
        k_layers: Sequence[int],
        step_id: Optional[str] = None,
        mode: str = "init_plus_x",
    ) -> Dict[str, Any]:
        t0 = time.time()
        self.last_used_at = t0
        ks = tuple(sorted({int(k) for k in k_layers}))
        if not ks:
            raise ValueError("k_layers must not be empty")
        mode_clean = (mode or "init_plus_x").lower()
        step_clean = "{:04d}".format(int(step_id)) if step_id else ""

        cache_key = (ks, step_clean, mode_clean)
        if cache_key in self._layer_lru:
            self._layer_lru.move_to_end(cache_key)
            self.hits += 1
            cached = dict(self._layer_lru[cache_key])
            cached["cache_hit"] = True
            cached["elapsed_ms"] = round((time.time() - t0) * 1000.0, 2)
            return cached

        self.misses += 1
        slice_dir = self.exports_dir / "layer_slices"
        slice_dir.mkdir(parents=True, exist_ok=True)
        gsg_p = self.inventory.get("gsg")

        if mode_clean == "gsg_direct":
            if gsg_p is None:
                raise FileNotFoundError("gsg_direct slice requires .gsg in {}".format(self.case_dir))
            tag = "{}_gsg_direct".format(gsg_p.stem)
            res = els.extract_layer_slices(
                k_list=list(ks),
                out_dir=slice_dir,
                tag=tag,
                gsg_path=gsg_p,
                restart_gsg_path=self.inventory.get("restart_gsg"),
            )
        else:
            gi, _ = self.ensure_grid_index(build_if_missing=True)
            assert gi is not None
            grid_npz = self.inventory.get("grid_index_npz")
            restart_p = (self.case_dir / "{}.X{}".format(self.stem, step_clean)) if step_clean else None
            if restart_p is not None and not restart_p.is_file():
                raise FileNotFoundError("Restart file not found: {}".format(restart_p))
            tag = "{}_{}".format(self.stem, step_clean) if step_clean else self.stem
            res = els.extract_layer_slices(
                k_list=list(ks),
                out_dir=slice_dir,
                tag=tag,
                gsg_path=gsg_p,
                init_path=self.inventory.get("init"),
                restart_path=restart_p,
                grid_index_path=grid_npz,
            )

        # Compute lightweight saturation conservation guardrail from emitted .npz
        guardrails: List[Dict[str, Any]] = []
        for linfo in res["layers"]:
            with np.load(linfo["npz_path"]) as z:
                act = np.asarray(z["is_active"], dtype=np.int32) == 1
                so = np.asarray(z["soil_frac"], dtype=np.float64)[act]
                sw = np.asarray(z["swat_frac"], dtype=np.float64)[act]
                sg = np.asarray(z["sgas_frac"], dtype=np.float64)[act]
                fin = np.isfinite(so) & np.isfinite(sw) & np.isfinite(sg)
                max_err = float(np.max(np.abs((so[fin] + sw[fin] + sg[fin]) - 1.0))) if np.any(fin) else None
                guardrails.append(
                    {
                        "k": linfo["k"],
                        "max_sat_err": max_err,
                        "passed": (max_err <= 1e-3) if max_err is not None else True,
                    }
                )

        out = _json_safe(
            {
                "case_id": self.case_id,
                "stem": self.stem,
                "mode": res["mode"],
                "unit_system": res["unit_system"],
                "layers": res["layers"],
                "conservation_checks": guardrails,
                "cache_hit": False,
                "elapsed_ms": round((time.time() - t0) * 1000.0, 2),
            }
        )
        self._layer_lru[cache_key] = out
        while len(self._layer_lru) > DEFAULT_MAX_LAYER_SLICES:
            self._layer_lru.popitem(last=False)
        return out

    def query_unaln_split(
        self,
        date_iso: Optional[str] = None,
        pattern_set: Optional[str] = None,
        injectors: Optional[Sequence[str]] = None,
        producers: Optional[Sequence[str]] = None,
        min_flow: float = 0.0,
        export_matrix: bool = False,
        unaln_path: Optional[Path] = None,
        preview_limit: int = 30,
    ) -> Dict[str, Any]:
        t0 = time.time()
        self.last_used_at = t0
        idx_obj, idx_hit = self.ensure_unaln_index(unaln_path)
        src_p = Path(idx_obj["path"])

        pset_target = pattern_set
        if pset_target is None:
            psets = idx_obj["pattern_sets"]
            pset_target = "FS_INJECTOR_BASED" if "FS_INJECTOR_BASED" in psets else (psets[0] if psets else None)

        dates_all = idx_obj["dates"]
        date_target = palloc._parse_date_any(date_iso) if date_iso else (dates_all[0] if dates_all else None)
        if date_target is None:
            raise ValueError("No dates available in .UNALN index")

        span_key = "{}|{}".format(pset_target, date_target)
        byte_spans = idx_obj["spans"].get(span_key, [])
        if not byte_spans:
            raise ValueError(
                "No data for pattern_set={!r}, date={!r}. Available sample dates: {}".format(
                    pset_target, date_target, dates_all[:10]
                )
            )

        inj_set = {w.strip() for w in injectors if w and w.strip()} if injectors else None
        prod_set = {w.strip() for w in producers if w and w.strip()} if producers else None

        rows: List[Dict[str, Any]] = []
        with src_p.open("rb") as f:
            for start_b, end_b in byte_spans:
                f.seek(start_b)
                chunk = f.read(end_b - start_b)
                for raw_line in chunk.decode("utf-8", errors="replace").splitlines():
                    if not raw_line.strip():
                        continue
                    parts = raw_line.split("\t")
                    if len(parts) < 10:
                        continue
                    inj = parts[1].strip()
                    prod = parts[2].strip()
                    if inj_set is not None and inj not in inj_set:
                        continue
                    if prod_set is not None and prod not in prod_set:
                        continue
                    oil_r = palloc._parse_float(parts[4])
                    wat_r = palloc._parse_float(parts[5])
                    winj_r = palloc._parse_float(parts[6])
                    pres = palloc._parse_float(parts[7])
                    eff = palloc._parse_float(parts[8])
                    pv = palloc._parse_float(parts[9])
                    if min_flow > 0.0:
                        mf = max(
                            0.0 if math.isnan(oil_r) else abs(oil_r),
                            0.0 if math.isnan(wat_r) else abs(wat_r),
                            0.0 if math.isnan(winj_r) else abs(winj_r),
                        )
                        if mf < min_flow:
                            continue
                    rows.append(
                        {
                            "pattern_set": parts[0].strip(),
                            "date": date_target,
                            "injector": inj,
                            "producer": prod,
                            "oil_prod_stbd": oil_r,
                            "water_prod_stbd": wat_r,
                            "water_inj_stbd": winj_r,
                            "pressure_psia": pres,
                            "efficiency_frac": eff,
                            "pore_volume_rb": pv,
                            "inj_alloc_frac": np.nan,
                            "prod_oil_alloc_frac": np.nan,
                            "unit_system": ecl_common.UNIT_SYSTEM,
                        }
                    )

        df = pd.DataFrame(rows, columns=palloc.UNALN_PAIR_COLUMNS)
        if not df.empty:
            inj_tot = df.groupby(["pattern_set", "date", "injector"])["water_inj_stbd"].transform("sum")
            df["inj_alloc_frac"] = np.where(inj_tot > 0.0, df["water_inj_stbd"] / inj_tot, np.nan)
            prod_tot = df.groupby(["pattern_set", "date", "producer"])["oil_prod_stbd"].transform("sum")
            df["prod_oil_alloc_frac"] = np.where(prod_tot > 0.0, df["oil_prod_stbd"] / prod_tot, np.nan)

        tag = _sanitize_slug("{}_{}_{}".format(src_p.stem, date_target, int(time.time() * 1000) % 100000))
        pairs_csv = self.exports_dir / "unaln_pairs_{}.csv".format(tag)
        with pairs_csv.open("w", encoding="utf-8", newline="") as cf:
            df.to_csv(cf, index=False, na_rep="")

        matrix_csv: Optional[str] = None
        if export_matrix and not df.empty:
            piv = df.pivot_table(
                index="injector",
                columns="producer",
                values="inj_alloc_frac",
                aggfunc="sum",
                fill_value=0.0,
            )
            m_p = self.exports_dir / "unaln_matrix_{}.csv".format(tag)
            with m_p.open("w", encoding="utf-8", newline="") as mf:
                piv.to_csv(mf)
            matrix_csv = str(m_p)

        top_df = df.sort_values("inj_alloc_frac", ascending=False).head(max(0, int(preview_limit))) if not df.empty else df

        return _json_safe(
            {
                "case_id": self.case_id,
                "source": str(src_p),
                "pattern_set": pset_target,
                "date": date_target,
                "available_dates_count": len(dates_all),
                "available_dates_sample": dates_all[:10],
                "pairs_count": int(len(df)),
                "index_cache_hit": idx_hit,
                "elapsed_ms": round((time.time() - t0) * 1000.0, 2),
                "pairs_csv": str(pairs_csv),
                "matrix_csv": matrix_csv,
                "top_pairs": top_df.to_dict(orient="records") if not top_df.empty else [],
                "unit_system": ecl_common.UNIT_SYSTEM,
            }
        )

    def status_summary(self) -> Dict[str, Any]:
        smspec_loaded = self._smspec is not None
        h5_loaded = self._h5_handle is not None
        grid_loaded = self._grid_index is not None
        ixf_loaded = self._ixf_events_by_well is not None
        unaln_loaded = self._unaln_index is not None

        est_ram_mb = 0.0
        if smspec_loaded and self._smspec_meta:
            est_ram_mb += self._smspec_meta["n_vectors"] * 0.00025
        if grid_loaded and self._grid_index:
            est_ram_mb += self._grid_index["nact"] * 8.0 / (1024.0 * 1024.0)
        if h5_loaded:
            est_ram_mb += len(self._h5_vec_lru) * 0.01
        if ixf_loaded and self._ixf_events_by_well:
            est_ram_mb += sum(len(v) for v in self._ixf_events_by_well.values()) * 0.005

        return _json_safe(
            {
                "case_id": self.case_id,
                "case_dir": str(self.case_dir),
                "stem": self.stem,
                "available_stems": self.inventory["available_stems"],
                "hits": self.hits,
                "misses": self.misses,
                "est_cache_ram_mb": round(est_ram_mb, 2),
                "cached_indexes": {
                    "smspec": smspec_loaded,
                    "h5_handle": h5_loaded,
                    "h5_vectors_cached": len(self._h5_vec_lru),
                    "grid_index": grid_loaded,
                    "ixf_events": ixf_loaded,
                    "ixf_wells_count": len(self._ixf_wells_sorted or ()),
                    "eclipse_catalogs": list(self._eclipse_catalogs.keys()),
                    "unaln_byte_index": unaln_loaded,
                    "layer_slices_cached": len(self._layer_lru),
                    "well_cell_queries_cached": len(self._well_cells_lru),
                },
                "files": {
                    k: (str(v) if isinstance(v, Path) else [str(x) for x in v] if isinstance(v, list) else v)
                    for k, v in self.inventory.items()
                    if k not in ("available_stems", "stem")
                },
                "smspec_summary": {
                    "dimens": self._smspec_meta["dimens"],
                    "n_vectors": self._smspec_meta["n_vectors"],
                    "wells_count": len(self._smspec_meta["wells"]),
                    "groups_count": len(self._smspec_meta["groups"]),
                    "wells_sample": self._smspec_meta["wells"][:25],
                    "groups_sample": self._smspec_meta["groups"][:25],
                }
                if smspec_loaded and self._smspec_meta
                else None,
            }
        )


class CaseSessionManager:
    """LRU-bounded manager of resident simulation CaseSessions."""

    def __init__(self, runtime_dir: Optional[Path] = None, max_cases: int = DEFAULT_MAX_CASES) -> None:
        self.runtime_dir = Path(runtime_dir) if runtime_dir else DEFAULT_RUNTIME_DIR
        self.runtime_dir.mkdir(parents=True, exist_ok=True)
        self.max_cases = max(1, int(max_cases))
        self.sessions: "OrderedDict[str, CaseSession]" = OrderedDict()

    def close_all(self) -> None:
        for sess in self.sessions.values():
            sess.close()
        self.sessions.clear()

    def _make_case_id(self, case_dir: Path, stem: Optional[str]) -> str:
        resolved = case_dir.resolve()
        stem_part = stem or "default"
        h = hashlib.sha1("{}::{}".format(resolved, stem_part).encode("utf-8")).hexdigest()[:8]
        return "{}_{}".format(_sanitize_slug(resolved.name)[:24], h)

    def load_case(
        self,
        case_dir: Union[str, Path],
        stem: Optional[str] = None,
        case_id: Optional[str] = None,
        preload_indexes: Optional[Sequence[str]] = None,
        grid_index_path: Optional[Union[str, Path]] = None,
    ) -> Dict[str, Any]:
        t0 = time.time()
        cdir = Path(case_dir).resolve()
        cid = case_id or self._make_case_id(cdir, stem)

        if cid in self.sessions:
            sess = self.sessions[cid]
            self.sessions.move_to_end(cid)
            sess.hits += 1
            reused = True
        else:
            sess = CaseSession(
                case_id=cid,
                case_dir=cdir,
                stem=stem,
                runtime_dir=self.runtime_dir,
                grid_index_path=Path(grid_index_path) if grid_index_path else None,
            )
            self.sessions[cid] = sess
            while len(self.sessions) > self.max_cases:
                _, old_sess = self.sessions.popitem(last=False)
                old_sess.close()
            reused = False

        to_preload = [x.lower() for x in (preload_indexes if preload_indexes is not None else ["summary", "afi"])]
        preloaded: Dict[str, Any] = {}
        if "summary" in to_preload:
            if sess.inventory.get("smspec") is not None:
                _, _, hit_sm = sess.ensure_smspec()
                preloaded["smspec_hit"] = hit_sm
            if sess.inventory.get("h5") is not None:
                _, _, hit_h5 = sess.ensure_h5()
                preloaded["h5_hit"] = hit_h5
        if "grid" in to_preload:
            gi, hit_gi = sess.ensure_grid_index(build_if_missing=True)
            preloaded["grid_index_hit"] = hit_gi
            preloaded["n_active"] = gi["nact"] if gi else None
        else:
            gi, hit_gi = sess.ensure_grid_index(build_if_missing=False)
            if gi is not None:
                preloaded["grid_index_hit"] = hit_gi
                preloaded["n_active"] = gi["nact"]
        if "ixf" in to_preload and sess.inventory.get("ixfs"):
            _, hit_ixf = sess.ensure_ixf_events()
            preloaded["ixf_hit"] = hit_ixf
        if "unaln" in to_preload and sess.inventory.get("unaln"):
            _, hit_un = sess.ensure_unaln_index()
            preloaded["unaln_hit"] = hit_un
        if "afi" in to_preload and sess.inventory.get("afis"):
            _, hit_afi = sess.inspect_afi()
            preloaded["afi_hit"] = hit_afi

        st = sess.status_summary()
        st["session_reused"] = reused
        st["preloaded"] = preloaded
        st["elapsed_ms"] = round((time.time() - t0) * 1000.0, 2)
        return st

    def get_session(self, case_id: Optional[str] = None) -> CaseSession:
        if case_id:
            if case_id not in self.sessions:
                raise KeyError("Unknown case_id {!r}. Call case_load first. Loaded: {}".format(
                    case_id, list(self.sessions.keys())
                ))
            sess = self.sessions[case_id]
            self.sessions.move_to_end(case_id)
            return sess
        if not self.sessions:
            raise RuntimeError("No case loaded yet. Call case_load first.")
        # Most recently used session
        last_key = next(reversed(self.sessions))
        return self.sessions[last_key]

    def cache_status(self, case_id: Optional[str] = None) -> Dict[str, Any]:
        if case_id:
            return self.get_session(case_id).status_summary()
        return {
            "loaded_cases_count": len(self.sessions),
            "max_cases": self.max_cases,
            "cases": [s.status_summary() for s in self.sessions.values()],
        }

    def cache_evict(self, case_id: Optional[str] = None) -> Dict[str, Any]:
        if case_id:
            sess = self.sessions.pop(case_id, None)
            if sess is None:
                return {"evicted": False, "case_id": case_id}
            sess.close()
            return {"evicted": True, "case_id": case_id}
        n = len(self.sessions)
        self.close_all()
        return {"evicted_count": n}

    def verify_4fold(
        self,
        outputs_dir: Optional[Union[str, Path]] = None,
        case_id: Optional[str] = None,
        case_dir: Optional[Union[str, Path]] = None,
        small_dir: Optional[Union[str, Path]] = None,
        stem: Optional[str] = None,
        write_report_dir: Optional[Union[str, Path]] = None,
    ) -> Dict[str, Any]:
        t0 = time.time()
        out_p = Path(outputs_dir) if outputs_dir else (INTERSECT_PARSER_DIR / "outputs")
        if case_id and case_id in self.sessions:
            sess = self.sessions[case_id]
            c_dir = Path(case_dir) if case_dir else sess.case_dir
            st = stem or sess.stem
        else:
            c_dir = Path(case_dir) if case_dir else vout.DEFAULT_CASE_DIR
            st = stem or vout.DEFAULT_STEM
        s_dir = Path(small_dir) if small_dir else vout.DEFAULT_SMALL_DIR

        c1 = vout.run_check1_physical(out_p, st)
        c2 = vout.run_check2_crosscheck(out_p, st)
        c3 = vout.run_check3_gsg_reconciliation(out_p, c_dir, s_dir)
        c4 = vout.run_check4_schema_and_workover(out_p, st)
        all_passed = bool(c1["passed"] and c2["passed"] and c3["passed"] and c4["passed"])

        report = {
            "timestamp": dt.datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
            "unit_system": ecl_common.UNIT_SYSTEM,
            "outputs_dir": str(out_p),
            "case_dir": str(c_dir),
            "small_dir": str(s_dir),
            "stem": st,
            "all_passed": all_passed,
            "checks": {"check_1": c1, "check_2": c2, "check_3": c3, "check_4": c4},
        }
        rep_dir = Path(write_report_dir) if write_report_dir else (self.runtime_dir / "verification")
        rep_dir.mkdir(parents=True, exist_ok=True)
        json_p = rep_dir / "verification_report.json"
        md_p = rep_dir / "verification_report.md"
        json_p.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        vout.write_markdown_report(report, md_p)

        return _json_safe(
            {
                "overall_status": "PASS" if all_passed else "FAIL",
                "all_passed": all_passed,
                "stem": st,
                "outputs_dir": str(out_p),
                "report_json": str(json_p),
                "report_md": str(md_p),
                "elapsed_ms": round((time.time() - t0) * 1000.0, 2),
                "checks_summary": [
                    {"name": c1["name"], "passed": c1["passed"]},
                    {"name": c2["name"], "passed": c2["passed"]},
                    {"name": c3["name"], "passed": c3["passed"]},
                    {"name": c4["name"], "passed": c4["passed"]},
                ],
                "pilot_unmodified": c4.get("workover_pilot_unmodified", {}),
            }
        )

    def dispatch(self, method: str, params: Dict[str, Any]) -> Dict[str, Any]:
        """Dispatch a JSON-RPC method cleanly against resident sessions."""
        if method == "ping":
            return {"status": "ok", "python": sys.version.split()[0], "pid": os.getpid()}
        if method == "case_load":
            return self.load_case(
                case_dir=params["case_dir"],
                stem=params.get("stem"),
                case_id=params.get("case_id"),
                preload_indexes=params.get("preload_indexes"),
                grid_index_path=params.get("grid_index_path"),
            )
        if method == "cache_status":
            return self.cache_status(case_id=params.get("case_id"))
        if method == "cache_evict":
            return self.cache_evict(case_id=params.get("case_id"))
        if method == "summary_query":
            sess = self.get_session(params.get("case_id"))
            return sess.query_summary(
                entities=params.get("entities"),
                keywords=params.get("keywords"),
                date_range=params.get("date_range"),
                aggregate=params.get("aggregate", "raw"),
                start_date_for_window=params.get("start_date_for_window"),
                export_csv=bool(params.get("export_csv", True)),
                preview_limit=int(params.get("preview_limit", 40)),
            )
        if method == "well_cells_query":
            sess = self.get_session(params.get("case_id"))
            return sess.query_well_cells(
                wells=params["wells"],
                steps=params.get("steps"),
                source_mode=params.get("source_mode", "init_plus_x"),
                cutoff_date=params.get("cutoff_date"),
                export_csv=bool(params.get("export_csv", True)),
                preview_limit=int(params.get("preview_limit", 40)),
            )
        if method == "layer_slice_extract":
            sess = self.get_session(params.get("case_id"))
            return sess.extract_layer_slice(
                k_layers=params["k_layers"],
                step_id=params.get("step_id"),
                mode=params.get("mode", "init_plus_x"),
            )
        if method == "unaln_split_query":
            sess = self.get_session(params.get("case_id"))
            return sess.query_unaln_split(
                date_iso=params.get("date_iso"),
                pattern_set=params.get("pattern_set"),
                injectors=params.get("injectors"),
                producers=params.get("producers"),
                min_flow=float(params.get("min_flow", 0.0)),
                export_matrix=bool(params.get("export_matrix", False)),
                unaln_path=Path(params["unaln_path"]) if params.get("unaln_path") else None,
                preview_limit=int(params.get("preview_limit", 30)),
            )
        if method == "afi_manifest_inspect":
            sess = self.get_session(params.get("case_id"))
            afi_p = Path(params["afi_path"]) if params.get("afi_path") else None
            manifest, hit = sess.inspect_afi(afi_p)
            manifest["cache_hit"] = hit
            return manifest
        if method == "verify_4fold_run":
            return self.verify_4fold(
                outputs_dir=params.get("outputs_dir"),
                case_id=params.get("case_id"),
                case_dir=params.get("case_dir"),
                small_dir=params.get("small_dir"),
                stem=params.get("stem"),
                write_report_dir=params.get("write_report_dir"),
            )
        if method == "list_known_wells":
            sess = self.get_session(params.get("case_id"))
            _, meta, hit = sess.ensure_smspec()
            prefix = (params.get("prefix") or "").upper()
            wells = [w for w in meta["wells"] if not prefix or w.upper().startswith(prefix)]
            limit = int(params.get("limit", 100))
            return {
                "case_id": sess.case_id,
                "total_wells": len(meta["wells"]),
                "matched_count": len(wells),
                "wells": wells[:limit],
                "cache_hit": hit,
            }
        raise ValueError("Unknown worker method: {!r}".format(method))


def run_stdio_worker(runtime_dir: Optional[Path] = None, max_cases: int = DEFAULT_MAX_CASES) -> int:
    """Run line-delimited JSON-RPC over stdin/stdout (keeping stdout strictly reserved for JSON)."""
    manager = CaseSessionManager(runtime_dir=runtime_dir, max_cases=max_cases)
    proto_in = io.TextIOWrapper(sys.stdin.buffer, encoding="utf-8", errors="replace") if hasattr(sys.stdin, "buffer") else sys.stdin
    proto_out = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True) if hasattr(sys.stdout, "buffer") else sys.stdout
    try:
        for raw_line in proto_in:
            line = raw_line.strip()
            if not line:
                continue
            req_id = None
            try:
                req = json.loads(line)
                req_id = req.get("id")
                method = req["method"]
                if method == "shutdown":
                    resp = {"id": req_id, "ok": True, "result": {"status": "shutting_down"}}
                    proto_out.write(json.dumps(resp, ensure_ascii=True) + "\n")
                    proto_out.flush()
                    break
                params = req.get("params") or {}
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    res = manager.dispatch(method, params)
                resp = {"id": req_id, "ok": True, "result": _json_safe(res)}
            except Exception as exc:
                resp = {
                    "id": req_id,
                    "ok": False,
                    "error": "{}: {}".format(type(exc).__name__, exc),
                    "traceback": traceback.format_exc(),
                }
            proto_out.write(json.dumps(resp, ensure_ascii=True) + "\n")
            proto_out.flush()
    finally:
        manager.close_all()
    return 0


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Persistent Python 3.7 resident cache worker")
    parser.add_argument("--runtime-dir", default=str(DEFAULT_RUNTIME_DIR), help="Runtime cache/exports directory")
    parser.add_argument("--max-cases", type=int, default=DEFAULT_MAX_CASES, help="Max resident cached cases")
    args = parser.parse_args()
    raise SystemExit(run_stdio_worker(runtime_dir=Path(args.runtime_dir), max_cases=args.max_cases))
