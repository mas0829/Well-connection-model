#!/usr/bin/env python3
"""Phase 1 read-only structural probe for SLB INTERSECT case folders.

Strictly read-only and memory-safe for 200+ GB .h5 and 1-2 GB .gsg files:
- Never loads large HDF5 datasets into memory (reads metadata + tiny 1D samples only).
- Inspects .gsg magic bytes, container type (HDF5/ZIP/Fortran/proprietary), and head/tail strings.
- Parses .epc (RESQML XML metadata) if present.
- Streams .afi and .ixf text files for references, units, dates, and well/completion patterns.
- Parses .SMSPEC and peeks .UNSMRY using a pure-Python Fortran unformatted record reader.
"""

from __future__ import annotations

import argparse
import collections
import datetime as dt
import io
import json
import os
import re
import struct
import sys
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any

# Ensure Conda Library\bin DLLs (HDF5/MKL) are discoverable even without `conda activate`
_conda_base = Path(sys.executable).resolve().parent
_conda_bins = [
    str(_conda_base),
    str(_conda_base / "Library" / "mingw-w64" / "bin"),
    str(_conda_base / "Library" / "usr" / "bin"),
    str(_conda_base / "Library" / "bin"),
    str(_conda_base / "Scripts"),
]
_existing_path = os.environ.get("PATH", "")
_prepend = [p for p in _conda_bins if os.path.isdir(p) and p.lower() not in _existing_path.lower()]
if _prepend:
    os.environ["PATH"] = os.pathsep.join(_prepend) + os.pathsep + _existing_path

try:
    import h5py  # type: ignore
except ImportError:
    h5py = None

try:
    import numpy as np  # type: ignore
except ImportError:
    np = None


HDF5_MAGIC = b"\x89HDF\r\n\x1a\n"
ZIP_MAGIC = b"PK\x03\x04"
GZIP_MAGIC = b"\x1f\x8b"
ZSTD_MAGIC = b"\x28\xb5\x2f\xfd"
SQLITE_MAGIC = b"SQLite format 3\x00"


def human_size(num_bytes: int) -> str:
    value = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024.0 or unit == "TB":
            return f"{value:.2f} {unit}"
        value /= 1024.0
    return f"{num_bytes} B"


def safe_json_value(val: Any, max_len: int = 200) -> Any:
    if val is None or isinstance(val, (bool, int, float)):
        return val
    if isinstance(val, (bytes, bytearray)):
        try:
            text = val.decode("utf-8", errors="replace").strip("\x00")
            return text[:max_len]
        except Exception:
            return repr(val[:64])
    if isinstance(val, str):
        return val[:max_len]
    if np is not None:
        if isinstance(val, np.generic):
            return safe_json_value(val.item(), max_len=max_len)
        if isinstance(val, np.ndarray):
            if val.size <= 32:
                return [safe_json_value(x, max_len=max_len) for x in val.flatten().tolist()]
            head = [safe_json_value(x, max_len=max_len) for x in val.flatten()[:10].tolist()]
            tail = [safe_json_value(x, max_len=max_len) for x in val.flatten()[-3:].tolist()]
            return {"shape": list(val.shape), "dtype": str(val.dtype), "head": head, "tail": tail}
    if isinstance(val, (list, tuple)):
        if len(val) <= 32:
            return [safe_json_value(x, max_len=max_len) for x in val]
        return {
            "len": len(val),
            "head": [safe_json_value(x, max_len=max_len) for x in val[:10]],
            "tail": [safe_json_value(x, max_len=max_len) for x in val[-3:]],
        }
    return str(val)[:max_len]


def hex_ascii_preview(data: bytes, max_bytes: int = 128) -> dict[str, str]:
    chunk = data[:max_bytes]
    hex_str = " ".join(f"{b:02x}" for b in chunk)
    ascii_str = "".join(chr(b) if 32 <= b < 127 else "." for b in chunk)
    return {"hex": hex_str, "ascii": ascii_str}


def extract_printable_strings(data: bytes, min_len: int = 6, max_items: int = 120) -> list[dict[str, Any]]:
    pattern = re.compile(rb"[ -~]{" + str(min_len).encode() + rb",}")
    seen: dict[str, dict[str, Any]] = {}
    for m in pattern.finditer(data):
        s = m.group(0).decode("ascii", errors="ignore").strip()
        if len(s) < min_len:
            continue
        # Skip low-entropy noise like repeated single chars
        if len(set(s)) <= 2:
            continue
        key = s[:120]
        if key not in seen:
            seen[key] = {"text": key, "first_offset": m.start(), "count": 1}
        else:
            seen[key]["count"] += 1
        if len(seen) >= max_items * 4:
            break
    # Prioritize strings that look like identifiers/keywords/paths/headers
    def score(item: dict[str, Any]) -> tuple[int, int]:
        t = item["text"]
        has_alpha = sum(c.isalpha() for c in t)
        ratio_ok = 1 if has_alpha >= max(3, len(t) // 3) else 0
        keyword_hit = 1 if re.search(
            r"(GSG|HDF|RESQML|GRID|CELL|PILLAR|COORD|ZCORN|PORO|PERM|NTG|ACTNUM|PRESS|SWAT|SOIL|SGAS|WELL|SLB|INTERSECT|PETREL|ECLIPSE|UNIT|DATE|TIME|PROPERTY|FAULT|LAYER|REGION|PVT)",
            t,
            re.IGNORECASE,
        ) else 0
        return (keyword_hit, ratio_ok, item["count"], len(t))

    ranked = sorted(seen.values(), key=score, reverse=True)
    return ranked[:max_items]


def detect_magic(path: Path) -> dict[str, Any]:
    size = path.stat().st_size
    with path.open("rb") as f:
        head = f.read(min(size, 8192))
        tail = b""
        if size > 256:
            f.seek(max(0, size - 256))
            tail = f.read(256)

    signatures: list[str] = []
    hdf5_offsets: list[int] = []
    for off in (0, 512, 1024, 2048, 4096):
        if len(head) >= off + len(HDF5_MAGIC) and head[off : off + len(HDF5_MAGIC)] == HDF5_MAGIC:
            hdf5_offsets.append(off)
    if hdf5_offsets:
        signatures.append(f"HDF5(offsets={hdf5_offsets})")
    if head.startswith(ZIP_MAGIC):
        signatures.append("ZIP")
    if head.startswith(GZIP_MAGIC):
        signatures.append("GZIP")
    if head.startswith(ZSTD_MAGIC):
        signatures.append("ZSTD")
    if head.startswith(SQLITE_MAGIC):
        signatures.append("SQLite")

    # Check Fortran unformatted record (big-endian or little-endian)
    if len(head) >= 16:
        for endian, label in ((">I", "Fortran-BE"), ("<I", "Fortran-LE")):
            rec_len = struct.unpack(endian, head[:4])[0]
            if 4 <= rec_len <= 4096 and len(head) >= 8 + rec_len:
                trailer = struct.unpack(endian, head[4 + rec_len : 8 + rec_len])[0]
                if trailer == rec_len:
                    signatures.append(f"{label}(first_rec_len={rec_len})")

    # Check ASCII text ratio
    sample = head[:1024]
    if sample:
        printable = sum(1 for b in sample if b in (9, 10, 13) or 32 <= b < 127)
        if printable / len(sample) > 0.95:
            signatures.append("ASCII/UTF8-text")

    if not signatures:
        signatures.append("Unknown/Proprietary-Binary")

    return {
        "size_bytes": size,
        "size_human": human_size(size),
        "detected_signatures": signatures,
        "hdf5_offsets": hdf5_offsets,
        "head_preview_128b": hex_ascii_preview(head, 128),
        "tail_preview_128b": hex_ascii_preview(tail[-128:] if len(tail) >= 128 else tail, 128),
    }


def inspect_hdf5(
    path: Path,
    max_depth: int = 8,
    max_children_detail: int = 25,
    max_total_nodes_visited: int = 25000,
) -> dict[str, Any]:
    """Safely inspect HDF5 tree metadata without loading large arrays."""
    result: dict[str, Any] = {
        "path": str(path),
        "h5py_available": h5py is not None,
    }
    if h5py is None:
        result["error"] = "h5py is not installed in the current Python environment."
        return result

    try:
        is_h5 = bool(h5py.is_hdf5(str(path)))
    except Exception as exc:
        result["error"] = f"h5py.is_hdf5 check failed: {exc}"
        return result

    result["is_hdf5"] = is_h5
    if not is_h5:
        return result

    node_counter = {"visited": 0, "groups": 0, "datasets": 0, "truncated_groups": 0}
    dataset_patterns: collections.Counter[str] = collections.Counter()
    dataset_name_stats: dict[str, dict[str, Any]] = {}
    small_samples: list[dict[str, Any]] = []

    def dump_attrs(obj: Any) -> dict[str, Any]:
        attrs: dict[str, Any] = {}
        try:
            for k in list(obj.attrs.keys())[:40]:
                try:
                    attrs[str(k)] = safe_json_value(obj.attrs[k])
                except Exception as exc:
                    attrs[str(k)] = f"<unreadable: {exc}>"
        except Exception as exc:
            attrs["_attrs_error"] = str(exc)
        return attrs

    def inspect_dataset(ds: Any, full_path: str) -> dict[str, Any]:
        node_counter["datasets"] += 1
        shape = list(ds.shape)
        dtype = str(ds.dtype)
        chunks = list(ds.chunks) if ds.chunks is not None else None
        compression = ds.compression
        compression_opts = ds.compression_opts
        nbytes = int(ds.size * ds.dtype.itemsize) if ds.dtype.itemsize else 0
        storage_size = None
        try:
            storage_size = int(ds.id.get_storage_size())
        except Exception:
            pass

        info: dict[str, Any] = {
            "type": "dataset",
            "path": full_path,
            "shape": shape,
            "dtype": dtype,
            "size": int(ds.size),
            "logical_bytes": nbytes,
            "logical_human": human_size(nbytes),
            "storage_bytes": storage_size,
            "storage_human": human_size(storage_size) if storage_size is not None else None,
            "chunks": chunks,
            "compression": compression,
            "compression_opts": safe_json_value(compression_opts),
        }
        attrs = dump_attrs(ds)
        if attrs:
            info["attrs"] = attrs

        # Track summary stats by leaf dataset name
        leaf = full_path.rsplit("/", 1)[-1]
        sig = f"{leaf} | shape={tuple(shape)} | dtype={dtype} | chunks={chunks} | comp={compression}"
        dataset_patterns[sig] += 1
        if leaf not in dataset_name_stats:
            dataset_name_stats[leaf] = {
                "count": 0,
                "example_paths": [],
                "shapes": set(),
                "dtypes": set(),
                "total_storage_bytes": 0,
            }
        st = dataset_name_stats[leaf]
        st["count"] += 1
        if len(st["example_paths"]) < 3:
            st["example_paths"].append(full_path)
        if len(st["shapes"]) < 8:
            st["shapes"].add(str(tuple(shape)))
        if len(st["dtypes"]) < 4:
            st["dtypes"].add(dtype)
        if storage_size is not None:
            st["total_storage_bytes"] += storage_size

        # Safely read tiny metadata datasets only (<= 2000 elements and <= 128 KB)
        if 0 < ds.size <= 2000 and nbytes <= 131072 and len(small_samples) < 80:
            try:
                raw = ds[()]
                sample = safe_json_value(raw)
                info["sample_value"] = sample
                small_samples.append({"path": full_path, "shape": shape, "dtype": dtype, "sample": sample})
            except Exception as exc:
                info["sample_error"] = str(exc)

        return info

    def walk_group(grp: Any, full_path: str, depth: int) -> dict[str, Any]:
        node_counter["groups"] += 1
        keys = list(grp.keys())
        node: dict[str, Any] = {
            "type": "group",
            "path": full_path,
            "num_children": len(keys),
        }
        attrs = dump_attrs(grp)
        if attrs:
            node["attrs"] = attrs

        if depth >= max_depth:
            node["note"] = f"max_depth={max_depth} reached"
            node["sample_child_names"] = keys[:20]
            return node

        if node_counter["visited"] >= max_total_nodes_visited:
            node["note"] = f"max_total_nodes_visited={max_total_nodes_visited} reached"
            node["sample_child_names"] = keys[:20]
            return node

        if len(keys) > max_children_detail:
            node_counter["truncated_groups"] += 1
            head_n = max(10, max_children_detail - 5)
            tail_n = 5
            selected_keys = keys[:head_n] + keys[-tail_n:]
            # Deduplicate while preserving order
            selected_keys = list(dict.fromkeys(selected_keys))
            node["sampled_children_only"] = True
            node["all_children_count"] = len(keys)
            node["first_20_keys"] = keys[:20]
            node["last_5_keys"] = keys[-5:]
        else:
            selected_keys = keys

        children: dict[str, Any] = {}
        for k in selected_keys:
            node_counter["visited"] += 1
            child_path = f"{full_path.rstrip('/')}/{k}" if full_path != "/" else f"/{k}"
            try:
                child = grp[k]
                if isinstance(child, h5py.Group):
                    children[k] = walk_group(child, child_path, depth + 1)
                elif isinstance(child, h5py.Dataset):
                    children[k] = inspect_dataset(child, child_path)
                else:
                    children[k] = {"type": type(child).__name__, "path": child_path}
            except Exception as exc:
                children[k] = {"type": "error", "path": child_path, "error": str(exc)}
        node["children"] = children
        return node

    try:
        with h5py.File(str(path), "r") as f:
            result["driver"] = getattr(f, "driver", None)
            result["libver"] = safe_json_value(getattr(f, "libver", None))
            result["tree"] = walk_group(f, "/", 0)
    except Exception as exc:
        result["error"] = f"Failed opening/reading HDF5: {exc}"
        return result

    # Convert sets to sorted lists for JSON serialization
    leaf_summary = {}
    for leaf, st in sorted(
        dataset_name_stats.items(),
        key=lambda kv: (kv[1]["total_storage_bytes"], kv[1]["count"]),
        reverse=True,
    )[:80]:
        leaf_summary[leaf] = {
            "count": st["count"],
            "shapes": sorted(st["shapes"]),
            "dtypes": sorted(st["dtypes"]),
            "total_storage_human": human_size(st["total_storage_bytes"]),
            "example_paths": st["example_paths"],
        }

    result["counts"] = node_counter
    result["top_dataset_patterns"] = [
        {"pattern": pat, "count": cnt} for pat, cnt in dataset_patterns.most_common(60)
    ]
    result["leaf_dataset_summary"] = leaf_summary
    result["small_dataset_samples"] = small_samples[:50]
    return result


def inspect_gsg(path: Path) -> dict[str, Any]:
    info: dict[str, Any] = {"path": str(path)}
    magic = detect_magic(path)
    info["magic"] = magic

    # If HDF5, inspect full HDF5 metadata!
    if magic["hdf5_offsets"] or (h5py is not None and h5py.is_hdf5(str(path))):
        info["hdf5_inspection"] = inspect_hdf5(path, max_depth=8, max_children_detail=30)

    # If ZIP, list entries
    if "ZIP" in magic["detected_signatures"]:
        try:
            with zipfile.ZipFile(path, "r") as zf:
                entries = zf.infolist()
                info["zip_entries_count"] = len(entries)
                info["zip_entries_sample"] = [
                    {
                        "filename": e.filename,
                        "file_size": e.file_size,
                        "compress_size": e.compress_size,
                    }
                    for e in entries[:50]
                ]
        except Exception as exc:
            info["zip_error"] = str(exc)

    # Extract informative ASCII strings from first 1 MB and last 1 MB (fast & safe for 1-2 GB)
    size = path.stat().st_size
    scan_bytes = min(size, 1024 * 1024)
    try:
        with path.open("rb") as f:
            head_buf = f.read(scan_bytes)
            info["head_1mb_strings"] = extract_printable_strings(head_buf, min_len=5, max_items=80)
            if size > scan_bytes:
                tail_start = max(scan_bytes, size - scan_bytes)
                f.seek(tail_start)
                tail_buf = f.read(size - tail_start)
                info["tail_1mb_strings"] = extract_printable_strings(tail_buf, min_len=5, max_items=80)
    except Exception as exc:
        info["string_scan_error"] = str(exc)

    return info


def _local_tag(tag: str) -> str:
    return tag.rsplit("}", 1)[-1] if "}" in tag else tag


def inspect_epc(path: Path) -> dict[str, Any]:
    info: dict[str, Any] = {
        "path": str(path),
        "size_bytes": path.stat().st_size,
        "size_human": human_size(path.stat().st_size),
    }
    try:
        with zipfile.ZipFile(path, "r") as zf:
            names = zf.namelist()
            info["total_zip_entries"] = len(names)
            type_counts: collections.Counter[str] = collections.Counter()
            external_parts: list[dict[str, Any]] = []
            grids: list[dict[str, Any]] = []
            time_series: list[dict[str, Any]] = []
            prop_summary: dict[str, dict[str, Any]] = {}
            well_objects: list[dict[str, Any]] = []

            for name in names:
                if not name.lower().endswith(".xml") or name.startswith("_rels/") or name.startswith("docProps/"):
                    continue
                if "_rels/" in name:
                    continue
                try:
                    xml_bytes = zf.read(name)
                    root = ET.fromstring(xml_bytes)
                except Exception:
                    type_counts["<xml_parse_error>"] += 1
                    continue

                root_type = _local_tag(root.tag)
                type_counts[root_type] += 1

                def find_text(elem: ET.Element, target: str) -> str | None:
                    for sub in elem.iter():
                        if _local_tag(sub.tag) == target and sub.text:
                            return sub.text.strip()
                    return None

                def find_all_text(elem: ET.Element, target: str, limit: int = 2000) -> list[str]:
                    out: list[str] = []
                    for sub in elem.iter():
                        if _local_tag(sub.tag) == target and sub.text:
                            out.append(sub.text.strip())
                            if len(out) >= limit:
                                break
                    return out

                title = find_text(root, "Title")
                uuid = root.attrib.get("uuid")

                if "EpcExternalPartReference" in root_type:
                    # Also look at .rels for the actual relative filename
                    rel_path = f"_rels/{name}.rels"
                    targets: list[str] = []
                    if rel_path in names:
                        try:
                            rel_root = ET.fromstring(zf.read(rel_path))
                            for rel in rel_root.iter():
                                if _local_tag(rel.tag) == "Relationship" and "Target" in rel.attrib:
                                    targets.append(rel.attrib["Target"])
                        except Exception:
                            pass
                    external_parts.append({"xml": name, "uuid": uuid, "title": title, "targets": targets})

                elif "GridRepresentation" in root_type:
                    hdf_paths = find_all_text(root, "PathInHdfFile", limit=30)
                    grids.append(
                        {
                            "xml": name,
                            "type": root_type,
                            "uuid": uuid,
                            "title": title,
                            "Ni": find_text(root, "Ni"),
                            "Nj": find_text(root, "Nj"),
                            "Nk": find_text(root, "Nk"),
                            "KDirection": find_text(root, "KDirection"),
                            "PillarShape": find_text(root, "PillarShape"),
                            "hdf_paths_sample": hdf_paths[:20],
                        }
                    )

                elif "TimeSeries" in root_type:
                    times = find_all_text(root, "DateTime", limit=5000)
                    time_series.append(
                        {
                            "xml": name,
                            "uuid": uuid,
                            "title": title,
                            "count": len(times),
                            "first_10": times[:10],
                            "last_5": times[-5:],
                        }
                    )

                elif "Property" in root_type:
                    prop_title = title or root_type
                    uom = find_text(root, "UOM")
                    indexable = find_text(root, "IndexableElement")
                    prop_kind = find_text(root, "Kind") or find_text(root, "Title")
                    time_idx = find_text(root, "Index")
                    hdf_paths = find_all_text(root, "PathInHdfFile", limit=5)

                    entry = prop_summary.setdefault(
                        prop_title,
                        {
                            "xml_type": root_type,
                            "count": 0,
                            "uoms": set(),
                            "indexable_elements": set(),
                            "time_indices_sample": [],
                            "hdf_paths_sample": [],
                        },
                    )
                    entry["count"] += 1
                    if uom:
                        entry["uoms"].add(uom)
                    if indexable:
                        entry["indexable_elements"].add(indexable)
                    if time_idx is not None and len(entry["time_indices_sample"]) < 10:
                        entry["time_indices_sample"].append(time_idx)
                    for hp in hdf_paths:
                        if len(entry["hdf_paths_sample"]) < 4 and hp not in entry["hdf_paths_sample"]:
                            entry["hdf_paths_sample"].append(hp)

                elif "Well" in root_type or "Trajectory" in root_type or "Completion" in root_type:
                    if len(well_objects) < 40:
                        well_objects.append(
                            {
                                "xml": name,
                                "type": root_type,
                                "uuid": uuid,
                                "title": title,
                                "hdf_paths_sample": find_all_text(root, "PathInHdfFile", limit=5),
                            }
                        )

            info["object_type_counts"] = dict(type_counts.most_common())
            info["external_parts"] = external_parts
            info["grids"] = grids
            info["time_series"] = time_series
            info["properties_count_distinct"] = len(prop_summary)
            info["properties"] = {
                k: {
                    "xml_type": v["xml_type"],
                    "count": v["count"],
                    "uoms": sorted(v["uoms"]),
                    "indexable_elements": sorted(v["indexable_elements"]),
                    "time_indices_sample": v["time_indices_sample"],
                    "hdf_paths_sample": v["hdf_paths_sample"],
                }
                for k, v in sorted(prop_summary.items(), key=lambda kv: (-kv[1]["count"], kv[0]))[:100]
            }
            info["well_objects_sample"] = well_objects
    except Exception as exc:
        info["error"] = f"Failed inspecting EPC: {exc}"
    return info


def inspect_afi(path: Path) -> dict[str, Any]:
    info: dict[str, Any] = {
        "path": str(path),
        "size_bytes": path.stat().st_size,
    }
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
        lines = text.splitlines()
        info["line_count"] = len(lines)
        info["content_preview"] = lines[:150]
    except Exception as exc:
        info["error"] = str(exc)
    return info


def inspect_ixf(path: Path, max_lines_scan: int = 300000) -> dict[str, Any]:
    info: dict[str, Any] = {
        "path": str(path),
        "size_bytes": path.stat().st_size,
        "size_human": human_size(path.stat().st_size),
    }
    keywords: collections.Counter[str] = collections.Counter()
    dates: list[str] = []
    file_refs: list[str] = []
    well_names: list[str] = []
    well_seen: set[str] = set()
    snippets: dict[str, list[str]] = {}
    start_date_lines: list[str] = []
    unit_lines: list[str] = []

    ref_re = re.compile(r'["\']?([^\s"\']+\.(?:gsg|h5|hdf5|epc|ixf|inc|egrid|init|unrst|unsmry|smspec|grdecl|csv|txt))["\']?', re.IGNORECASE)
    date_re = re.compile(r'^\s*DATE\s+"?([^"\s]+)"?', re.IGNORECASE)
    well_def_re = re.compile(r'^\s*(WellDef|Well|WellToCellConnections|Completion|Perforation)\s+"([^"]+)"', re.IGNORECASE)
    block_head_re = re.compile(r'^\s*([A-Za-z][A-Za-z0-9_]*)\b')

    snippet_targets = ("WellToCellConnections", "WellDef", "Completion", "Perforation", "Grid", "ModelDefinition", "START_DATE", "Report", "Output")
    capture_key: str | None = None
    capture_remaining = 0

    line_count = 0
    truncated = False
    try:
        with path.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                line_count += 1
                if line_count > max_lines_scan:
                    truncated = True
                    break
                stripped = line.strip()
                if not stripped or stripped.startswith("#") or stripped.startswith("--"):
                    continue

                if capture_key is not None and capture_remaining > 0:
                    snippets[capture_key].append(line.rstrip()[:200])
                    capture_remaining -= 1
                    if capture_remaining == 0:
                        capture_key = None

                m_head = block_head_re.match(stripped)
                if m_head:
                    kw = m_head.group(1)
                    if kw not in ("TRUE", "FALSE", "NONE") and not kw.isdigit():
                        keywords[kw] += 1
                    for tgt in snippet_targets:
                        if kw.lower() == tgt.lower() and tgt not in snippets:
                            snippets[tgt] = [line.rstrip()[:200]]
                            capture_key = tgt
                            capture_remaining = 18
                            break

                if "START_DATE" in stripped.upper() and len(start_date_lines) < 5:
                    start_date_lines.append(stripped[:200])
                if "UNIT" in stripped.upper() and len(unit_lines) < 10:
                    unit_lines.append(stripped[:200])

                m_date = date_re.match(stripped)
                if m_date:
                    dates.append(m_date.group(1))

                m_well = well_def_re.match(stripped)
                if m_well:
                    wname = m_well.group(2)
                    if wname not in well_seen:
                        well_seen.add(wname)
                        well_names.append(wname)

                for m_ref in ref_re.finditer(stripped):
                    r = m_ref.group(1)
                    if r not in file_refs and len(file_refs) < 50:
                        file_refs.append(r)
    except Exception as exc:
        info["error"] = str(exc)
        return info

    info["lines_scanned"] = line_count
    info["scan_truncated"] = truncated
    info["start_date_lines"] = start_date_lines
    info["unit_lines"] = unit_lines
    info["referenced_files"] = file_refs
    info["dates_count"] = len(dates)
    info["dates_first_10"] = dates[:10]
    info["dates_last_5"] = dates[-5:]
    info["wells_count_found"] = len(well_names)
    info["wells_sample_30"] = well_names[:30]
    info["top_keywords"] = dict(keywords.most_common(40))
    info["block_snippets"] = snippets
    return info


# --- Pure-Python Eclipse Binary Reader (Big-Endian Fortran Unformatted) ---

ECL_TYPE_SIZES = {
    "INTE": (4, ">i"),
    "REAL": (4, ">f"),
    "DOUB": (8, ">d"),
    "LOGI": (4, ">i"),
    "CHAR": (8, "8s"),
    "C008": (8, "8s"),
    "MESS": (0, ""),
}


def iter_eclipse_records(path: Path, max_records: int | None = None):
    """Yield (keyword, dtype, count, raw_chunks) from big-endian Eclipse binary file."""
    rec_num = 0
    with path.open("rb") as f:
        while True:
            hdr_len_bytes = f.read(4)
            if not hdr_len_bytes or len(hdr_len_bytes) < 4:
                break
            hdr_len = struct.unpack(">I", hdr_len_bytes)[0]
            if hdr_len != 16:
                raise ValueError(f"Unexpected Eclipse header length {hdr_len} at offset {f.tell() - 4}")
            hdr = f.read(16)
            hdr_end = struct.unpack(">I", f.read(4))[0]
            if hdr_end != 16:
                raise ValueError(f"Header trailer mismatch {hdr_end}")
            kw = hdr[0:8].decode("ascii", errors="replace").strip()
            count = struct.unpack(">i", hdr[8:12])[0]
            dtype = hdr[12:16].decode("ascii", errors="replace").strip()

            # Resolve element byte size (CHAR/C0xx)
            if dtype.startswith("C") and dtype[1:].isdigit():
                elem_size = int(dtype[1:])
            else:
                elem_size = ECL_TYPE_SIZES.get(dtype, (4, ">i"))[0]

            total_bytes_needed = count * elem_size
            chunks: list[bytes] = []
            bytes_read = 0
            while bytes_read < total_bytes_needed:
                blen_b = f.read(4)
                if len(blen_b) < 4:
                    break
                blen = struct.unpack(">I", blen_b)[0]
                payload = f.read(blen)
                bend = struct.unpack(">I", f.read(4))[0]
                if bend != blen:
                    raise ValueError(f"Data block trailer mismatch for {kw}: {blen} != {bend}")
                chunks.append(payload)
                bytes_read += len(payload)

            yield kw, dtype, count, b"".join(chunks)
            rec_num += 1
            if max_records is not None and rec_num >= max_records:
                break


def decode_eclipse_array(dtype: str, count: int, raw: bytes) -> list[Any]:
    if count <= 0:
        return []
    if dtype == "CHAR" or (dtype.startswith("C") and dtype[1:].isdigit()):
        width = 8 if dtype == "CHAR" else int(dtype[1:])
        return [raw[i * width : (i + 1) * width].decode("ascii", errors="replace").strip() for i in range(count)]
    if dtype == "INTE":
        return list(struct.unpack(f">{count}i", raw[: count * 4]))
    if dtype == "REAL":
        return list(struct.unpack(f">{count}f", raw[: count * 4]))
    if dtype == "DOUB":
        return list(struct.unpack(f">{count}d", raw[: count * 8]))
    return []


def inspect_smspec(path: Path) -> dict[str, Any]:
    info: dict[str, Any] = {
        "path": str(path),
        "size_bytes": path.stat().st_size,
        "size_human": human_size(path.stat().st_size),
    }
    parsed: dict[str, Any] = {}
    try:
        for kw, dtype, count, raw in iter_eclipse_records(path):
            if kw in ("DIMENS", "STARTDAT", "KEYWORDS", "WGNAMES", "NAMES", "NUMS", "UNITS", "LGRS"):
                parsed[kw] = decode_eclipse_array(dtype, count, raw)
    except Exception as exc:
        info["error"] = f"Failed parsing SMSPEC: {exc}"
        return info

    dimens = parsed.get("DIMENS", [])
    startdat = parsed.get("STARTDAT", [])
    keywords = parsed.get("KEYWORDS", [])
    wgnames = parsed.get("WGNAMES") or parsed.get("NAMES") or []
    units = parsed.get("UNITS", [])
    nums = parsed.get("NUMS", [])

    kw_units: dict[str, str] = {}
    kw_counts: collections.Counter[str] = collections.Counter()
    wells: set[str] = set()
    groups: set[str] = set()
    for i, k in enumerate(keywords):
        kw_counts[k] += 1
        if k not in kw_units and i < len(units):
            kw_units[k] = units[i]
        wg = wgnames[i] if i < len(wgnames) else ""
        if wg and wg not in (":+:+:+:+", "FIELD"):
            if k.startswith("W") or k.startswith("C"):
                wells.add(wg)
            elif k.startswith("G"):
                groups.add(wg)

    # Check specifically for key WORKOVER-relevant summary vectors
    highlight_prefixes = ("WOPR", "WWPR", "WGPR", "WLPR", "WWCT", "WBHP", "WBP", "WOPT", "FOPR", "FWPR", "FWCT", "GOPR", "BPR", "BSWAT", "BSOIL", "CPR", "CSO", "COPR")
    matched_keywords = {
        k: {"count": kw_counts[k], "unit": kw_units.get(k, "")}
        for k in sorted(kw_counts)
        if any(k.startswith(p) for p in highlight_prefixes)
    }

    info["dimens"] = dimens
    info["grid_nx_ny_nz_from_dimens"] = dimens[1:4] if len(dimens) >= 4 else None
    info["num_vectors"] = dimens[0] if dimens else len(keywords)
    info["start_date_raw"] = startdat
    info["distinct_keywords_count"] = len(kw_counts)
    info["distinct_keywords_sample"] = [
        {"keyword": k, "count": cnt, "unit": kw_units.get(k, "")}
        for k, cnt in kw_counts.most_common(60)
    ]
    info["workover_relevant_keywords"] = matched_keywords
    info["wells_count"] = len(wells)
    info["wells_sample_30"] = sorted(wells)[:30]
    info["groups_count"] = len(groups)
    info["groups_sample_20"] = sorted(groups)[:20]
    info["has_nums"] = bool(nums)
    return info


def inspect_spec_file(path: Path) -> dict[str, Any]:
    """Inspect .INSPEC or .RSSPEC (Eclipse index files listing all INIT / Restart keywords)."""
    info: dict[str, Any] = {
        "path": str(path),
        "size_bytes": path.stat().st_size,
        "size_human": human_size(path.stat().st_size),
    }
    names: list[str] = []
    types: list[str] = []
    numbers: list[int] = []
    times: list[float] = []
    dates_y: list[int] = []
    dates_m: list[int] = []
    dates_d: list[int] = []
    itime_entries: list[list[int]] = []
    try:
        for kw, dtype, count, raw in iter_eclipse_records(path, max_records=2000):
            vals = decode_eclipse_array(dtype, count, raw)
            if kw == "NAME":
                names.extend(vals)
            elif kw == "TYPE":
                types.extend(vals)
            elif kw == "NUMBER":
                numbers.extend(vals)
            elif kw == "TIME":
                times.extend(vals)
            elif kw == "ITIME" and vals:
                itime_entries.append(vals)
    except Exception as exc:
        info["error"] = str(exc)
        return info

    kw_summary: dict[str, dict[str, Any]] = {}
    for i, nm in enumerate(names):
        tp = types[i] if i < len(types) else ""
        num = numbers[i] if i < len(numbers) else None
        st = kw_summary.setdefault(nm, {"count": 0, "types": set(), "sizes": set()})
        st["count"] += 1
        if tp:
            st["types"].add(tp)
        if num is not None and len(st["sizes"]) < 6:
            st["sizes"].add(num)

    info["total_keyword_entries"] = len(names)
    info["distinct_keywords_count"] = len(kw_summary)
    info["keywords"] = {
        k: {"count": v["count"], "types": sorted(v["types"]), "sizes": sorted(v["sizes"])}
        for k, v in sorted(kw_summary.items())
    }
    info["itime_count"] = len(itime_entries)
    info["itime_first_5"] = itime_entries[:5]
    info["itime_last_3"] = itime_entries[-3:]
    info["times_first_5"] = times[:5]
    info["times_last_3"] = times[-3:]
    return info


def inspect_restart_xml(path: Path) -> dict[str, Any]:
    info: dict[str, Any] = {
        "path": str(path),
        "size_bytes": path.stat().st_size,
        "size_human": human_size(path.stat().st_size),
    }
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
        lines = text.splitlines()
        info["line_count"] = len(lines)
        info["preview_lines"] = lines[:80]
    except Exception as exc:
        info["error"] = str(exc)
    return info


def inspect_unsmry_peek(path: Path) -> dict[str, Any]:
    info: dict[str, Any] = {
        "path": str(path),
        "size_bytes": path.stat().st_size,
        "size_human": human_size(path.stat().st_size),
    }
    try:
        records = []
        params_len = None
        for kw, dtype, count, raw in iter_eclipse_records(path, max_records=10):
            rec = {"keyword": kw, "dtype": dtype, "count": count}
            if kw == "PARAMS":
                params_len = count
                vals = decode_eclipse_array(dtype, min(count, 10), raw[: min(count, 10) * 4])
                rec["first_10_values"] = vals
            elif count <= 10:
                rec["values"] = decode_eclipse_array(dtype, count, raw)
            records.append(rec)
        info["first_10_records"] = records
        if params_len:
            est_step_bytes = params_len * 4 + 64
            info["estimated_ministeps"] = int(info["size_bytes"] // max(1, est_step_bytes))
    except Exception as exc:
        info["error"] = f"Failed peeking UNSMRY: {exc}"
    return info


def write_markdown_summary(report: dict[str, Any], md_path: Path) -> None:
    lines: list[str] = []
    lines.append(f"# INTERSECT 探针结构报告：{report['target_dir']}")
    lines.append("")
    lines.append(f"- 扫描时间：{report['timestamp']}")
    lines.append(f"- Python：`{report['python_executable']}` (`{report['python_version']}`)")
    lines.append(f"- 关键库：`h5py={report['packages']['h5py']}`, `numpy={report['packages']['numpy']}`, `pandas={report['packages']['pandas']}`, `pyarrow={report['packages']['pyarrow']}`")
    lines.append(f"- 目录文件总数：{report['inventory']['total_files']}（总大小 {report['inventory']['total_size_human']}）")
    lines.append("")

    lines.append("## 1. 文件清单（按大小降序前 40 项）")
    lines.append("| 相对路径 | 扩展名 | 大小 |")
    lines.append("| :--- | :--- | ---: |")
    for item in report["inventory"]["files_by_size"][:40]:
        lines.append(f"| `{item['rel_path']}` | `{item['ext']}` | {item['size_human']} |")
    lines.append("")

    lines.append("## 2. `.gsg` 文件探针结果")
    if not report["gsg_files"]:
        lines.append("- 目录中未发现 `.gsg` 文件。")
    for g in report["gsg_files"]:
        m = g["magic"]
        lines.append(f"### `{Path(g['path']).name}` ({m['size_human']})")
        lines.append(f"- 识别容器签名：`{', '.join(m['detected_signatures'])}`")
        lines.append(f"- 头部 ASCII 预览：`{m['head_preview_128b']['ascii']}`")
        lines.append(f"- 头部 HEX（前 32B）：`{' '.join(m['head_preview_128b']['hex'].split()[:32])}`")
        if "hdf5_inspection" in g:
            h = g["hdf5_inspection"]
            if h.get("is_hdf5"):
                lines.append(f"- **确认是标准 HDF5！** 顶层 Group 键：`{list(h.get('tree', {}).get('children', {}).keys())}`")
                lines.append(f"- 访问节点统计：`{h.get('counts')}`")
                if h.get("leaf_dataset_summary"):
                    lines.append("- 代表性 Dataset（前 20）：")
                    for k, st in list(h["leaf_dataset_summary"].items())[:20]:
                        lines.append(f"  - `{k}`: count={st['count']}, shapes={st['shapes']}, dtypes={st['dtypes']}, storage={st['total_storage_human']}")
            else:
                lines.append(f"- HDF5 检查结果：`{h.get('error', 'not hdf5')}`")
        if g.get("head_1mb_strings"):
            top_s = [x["text"] for x in g["head_1mb_strings"][:20]]
            lines.append(f"- 头部 1MB 关键可读字符串：`{top_s}`")
        if g.get("tail_1mb_strings"):
            top_t = [x["text"] for x in g["tail_1mb_strings"][:20]]
            lines.append(f"- 尾部 1MB 关键可读字符串：`{top_t}`")
        lines.append("")

    lines.append("## 3. `.h5` 文件探针结果")
    if not report["h5_files"]:
        lines.append("- 目录中未发现 `.h5` 文件。")
    for h in report["h5_files"]:
        lines.append(f"### `{Path(h['path']).name}` ({h['magic']['size_human']})")
        h5i = h.get("hdf5_inspection", {})
        if h5i.get("error"):
            lines.append(f"- 错误/提示：{h5i['error']}")
        elif h5i.get("is_hdf5"):
            top_keys = list(h5i.get("tree", {}).get("children", {}).keys())
            lines.append(f"- 顶层键（共 {h5i.get('tree', {}).get('num_children')} 个）：`{top_keys[:25]}`")
            lines.append(f"- 节点计数：`{h5i.get('counts')}`")
            if h5i.get("top_dataset_patterns"):
                lines.append("- 高频 Dataset 模式（前 25）：")
                for p in h5i["top_dataset_patterns"][:25]:
                    lines.append(f"  - `{p['pattern']}` × {p['count']}")
            if h5i.get("small_dataset_samples"):
                lines.append("- 小型元数据数组样例（前 15）：")
                for s in h5i["small_dataset_samples"][:15]:
                    lines.append(f"  - `{s['path']}` (`{s['shape']}`, `{s['dtype']}`): `{str(s['sample'])[:160]}`")
        lines.append("")

    lines.append("## 4. `.epc`（RESQML 元数据）探针结果")
    if not report["epc_files"]:
        lines.append("- 目录中未发现 `.epc` 文件。")
    for e in report["epc_files"]:
        lines.append(f"### `{Path(e['path']).name}` ({e['size_human']})")
        if e.get("error"):
            lines.append(f"- 错误：{e['error']}")
            continue
        lines.append(f"- XML 对象统计：`{e.get('object_type_counts')}`")
        lines.append(f"- 关联外部文件：`{e.get('external_parts')}`")
        lines.append(f"- 网格定义：`{e.get('grids')}`")
        lines.append(f"- 时间序列：`{e.get('time_series')}`")
        lines.append(f"- 不同属性总数：{e.get('properties_count_distinct')}")
        for pname, pmeta in list(e.get("properties", {}).items())[:30]:
            lines.append(f"  - `{pname}`: count={pmeta['count']}, uoms={pmeta['uoms']}, elem={pmeta['indexable_elements']}, sample_h5={pmeta['hdf_paths_sample'][:2]}")
        lines.append("")

    lines.append("## 5. `.SMSPEC` / `.UNSMRY` 汇总探针结果")
    if not report["smspec_files"]:
        lines.append("- 未发现 `.SMSPEC` 文件。")
    for s in report["smspec_files"]:
        lines.append(f"### `{Path(s['path']).name}` ({s['size_human']})")
        if s.get("error"):
            lines.append(f"- 错误：{s['error']}")
            continue
        lines.append(f"- 向量总数：{s.get('num_vectors')} | 网格维度（DIMENS）：`{s.get('grid_nx_ny_nz_from_dimens')}` | 起始日期：`{s.get('start_date_raw')}`")
        lines.append(f"- 井数量：{s.get('wells_count')}（样例：`{s.get('wells_sample_30', [])[:15]}`）")
        lines.append(f"- 组数量：{s.get('groups_count')}（样例：`{s.get('groups_sample_20', [])[:10]}`）")
        lines.append(f"- WORKOVER 相关关键字：`{s.get('workover_relevant_keywords')}`")
        lines.append("")
    for u in report["unsmry_files"]:
        lines.append(f"- UNSMRY `{Path(u['path']).name}` ({u['size_human']}): 估算时间步数 `{u.get('estimated_ministeps')}`")

    lines.append("")
    lines.append("## 6. `.afi` / `.ixf` 文本控制文件探针结果")
    for a in report["afi_files"]:
        lines.append(f"### AFI `{Path(a['path']).name}` ({a.get('line_count')} 行)")
        lines.append("```text")
        lines.extend(a.get("content_preview", [])[:60])
        lines.append("```")
    for x in report["ixf_files"]:
        lines.append(f"### IXF `{Path(x['path']).name}` ({x['size_human']})")
        lines.append(f"- 引用文件：`{x.get('referenced_files')}`")
        lines.append(f"- 起始日期行：`{x.get('start_date_lines')}` | 单位行：`{x.get('unit_lines')}`")
        lines.append(f"- 日期数：{x.get('dates_count')}（前5：`{x.get('dates_first_10', [])[:5]}`，后3：`{x.get('dates_last_5', [])[-3:]}`）")
        lines.append(f"- 井名数：{x.get('wells_count_found')}（样例：`{x.get('wells_sample_30', [])[:15]}`）")
        lines.append(f"- Top 关键字：`{list(x.get('top_keywords', {}).items())[:20]}`")
        lines.append("")

    lines.append("")
    lines.append("## 7. `.INSPEC` / `.RSSPEC`（INIT 与 Restart 3D 关键字索引）")
    for sp in report.get("spec_files", []):
        lines.append(f"### `{Path(sp['path']).name}` ({sp['size_human']})")
        if sp.get("error"):
            lines.append(f"- 错误：{sp['error']}")
            continue
        lines.append(f"- 不同关键字数：{sp.get('distinct_keywords_count')} | 总条目：{sp.get('total_keyword_entries')} | 时间步数（ITIME）：{sp.get('itime_count')}")
        if sp.get("itime_first_5"):
            lines.append(f"- ITIME 前 5：`{sp['itime_first_5']}` | 后 3：`{sp['itime_last_3']}`")
        kws = sp.get("keywords", {})
        lines.append("- 关键字清单（名称: 次数 / 类型 / 元素数）：")
        for k, meta in list(kws.items())[:120]:
            lines.append(f"  - `{k}`: count={meta['count']}, types={meta['types']}, sizes={meta['sizes']}")
        lines.append("")

    if report.get("restart_xml_files"):
        lines.append("## 8. Restart 目录 XML 摘要（`grid.xml` / `wells.xml` / `reservoir.xml` 等）")
        for rx in report["restart_xml_files"]:
            lines.append(f"### `{rx['path']}` ({rx['size_human']}, {rx.get('line_count')} 行)")
            lines.append("```xml")
            lines.extend(rx.get("preview_lines", [])[:45])
            lines.append("```")
            lines.append("")

    md_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Read-only Phase 1 probe for SLB INTERSECT case folders.")
    parser.add_argument("target_dir", help="Path to INTERSECT case folder")
    parser.add_argument(
        "--out-dir",
        default=str(Path(__file__).resolve().parent / "reports"),
        help="Output directory for JSON and Markdown reports",
    )
    parser.add_argument("--max-depth", type=int, default=8, help="Max HDF5 recursion depth")
    parser.add_argument("--max-children", type=int, default=25, help="Max HDF5 children inspected per group")
    args = parser.parse_args()

    target = Path(args.target_dir)
    if not target.exists() or not target.is_dir():
        print(f"ERROR: target_dir does not exist or is not a directory: {target}", file=sys.stderr)
        return 2

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    case_slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", target.name).strip("_") or "case"

    def pkg_ver(name: str) -> str | None:
        try:
            mod = __import__(name)
            return getattr(mod, "__version__", "installed")
        except ImportError:
            return None

    # 1. Directory inventory
    all_files: list[dict[str, Any]] = []
    ext_counts: collections.Counter[str] = collections.Counter()
    total_bytes = 0
    for root, _dirs, files in os.walk(target):
        for fname in files:
            fpath = Path(root) / fname
            try:
                st = fpath.stat()
                sz = st.st_size
                mtime = dt.datetime.fromtimestamp(st.st_mtime).isoformat(timespec="seconds")
            except OSError:
                sz = 0
                mtime = ""
            ext = fpath.suffix.lower()
            ext_counts[ext or "<none>"] += 1
            total_bytes += sz
            all_files.append(
                {
                    "path": str(fpath),
                    "rel_path": str(fpath.relative_to(target)),
                    "name": fname,
                    "ext": ext,
                    "size_bytes": sz,
                    "size_human": human_size(sz),
                    "mtime": mtime,
                }
            )

    files_by_size = sorted(all_files, key=lambda x: x["size_bytes"], reverse=True)

    gsg_paths = [Path(f["path"]) for f in files_by_size if f["ext"] == ".gsg"]
    h5_paths = [Path(f["path"]) for f in files_by_size if f["ext"] in (".h5", ".hdf5")]
    epc_paths = [Path(f["path"]) for f in files_by_size if f["ext"] == ".epc"]
    afi_paths = [Path(f["path"]) for f in files_by_size if f["ext"] == ".afi"]
    ixf_paths = [Path(f["path"]) for f in files_by_size if f["ext"] == ".ixf"]
    smspec_paths = [Path(f["path"]) for f in files_by_size if f["ext"] == ".smspec"]
    unsmry_paths = [Path(f["path"]) for f in files_by_size if f["ext"] == ".unsmry"]
    spec_paths = [Path(f["path"]) for f in files_by_size if f["ext"] in (".inspec", ".rsspec")]
    restart_xml_paths = [
        Path(f["path"])
        for f in files_by_size
        if f["ext"] == ".xml" and any(k in f["name"].lower() for k in ("grid", "reservoir", "well", "index", "version"))
    ]

    print(f"[Probe] Scanning {target} ({len(all_files)} files, {human_size(total_bytes)})")
    print(
        f"[Probe] Found: .gsg={len(gsg_paths)}, .h5={len(h5_paths)}, .epc={len(epc_paths)}, "
        f".afi={len(afi_paths)}, .ixf={len(ixf_paths)}, .smspec={len(smspec_paths)}, "
        f".unsmry={len(unsmry_paths)}, .inspec/.rsspec={len(spec_paths)}, xml={len(restart_xml_paths)}"
    )

    gsg_results = []
    for p in gsg_paths:
        print(f"[Probe] Inspecting GSG: {p.name} ({human_size(p.stat().st_size)}) ...")
        gsg_results.append(inspect_gsg(p))

    h5_results = []
    for p in h5_paths:
        print(f"[Probe] Inspecting H5:  {p.name} ({human_size(p.stat().st_size)}) ...")
        h5_results.append(
            {
                "path": str(p),
                "magic": detect_magic(p),
                "hdf5_inspection": inspect_hdf5(p, max_depth=args.max_depth, max_children_detail=args.max_children),
            }
        )

    epc_results = []
    for p in epc_paths:
        print(f"[Probe] Inspecting EPC: {p.name} ...")
        epc_results.append(inspect_epc(p))

    afi_results = [inspect_afi(p) for p in afi_paths[:10]]
    ixf_results = []
    for p in ixf_paths[:15]:
        print(f"[Probe] Inspecting IXF: {p.name} ({human_size(p.stat().st_size)}) ...")
        ixf_results.append(inspect_ixf(p))

    smspec_results = [inspect_smspec(p) for p in smspec_paths[:5]]
    unsmry_results = [inspect_unsmry_peek(p) for p in unsmry_paths[:5]]
    spec_results = [inspect_spec_file(p) for p in spec_paths[:10]]
    restart_xml_results = [inspect_restart_xml(p) for p in restart_xml_paths[:10]]

    report = {
        "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
        "target_dir": str(target),
        "python_executable": sys.executable,
        "python_version": sys.version.split()[0],
        "packages": {
            "h5py": pkg_ver("h5py"),
            "numpy": pkg_ver("numpy"),
            "pandas": pkg_ver("pandas"),
            "pyarrow": pkg_ver("pyarrow"),
            "resqpy": pkg_ver("resqpy"),
            "xtgeo": pkg_ver("xtgeo"),
            "resdata": pkg_ver("resdata"),
        },
        "inventory": {
            "total_files": len(all_files),
            "total_size_bytes": total_bytes,
            "total_size_human": human_size(total_bytes),
            "extension_counts": dict(ext_counts.most_common()),
            "files_by_size": files_by_size[:200],
        },
        "gsg_files": gsg_results,
        "h5_files": h5_results,
        "epc_files": epc_results,
        "smspec_files": smspec_results,
        "unsmry_files": unsmry_results,
        "spec_files": spec_results,
        "restart_xml_files": restart_xml_results,
        "afi_files": afi_results,
        "ixf_files": ixf_results,
    }

    json_path = out_dir / f"{case_slug}_probe.json"
    md_path = out_dir / f"{case_slug}_probe.md"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_markdown_summary(report, md_path)

    print(f"[Probe] Done!\n  JSON: {json_path}\n  MD:   {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
