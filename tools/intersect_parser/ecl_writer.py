#!/usr/bin/env python3
"""Strict SLB ECLIPSE big-endian Fortran unformatted binary writer.

Strictly Python 3.7.0 compatible and memory-safe:
- Bootstraps Conda DLLs via ecl_common.setup_conda_env() before numpy import.
- Follows official SLB ECLIPSE block chunking conventions for commercial software
  compatibility (Petrel / tNavigator / OFM / ResInsight / ECLIPSE Office):
    * Header: >I(16) + kw(8 ASCII) + >i(count) + dtype(4 ASCII) + >I(16)
    * INTE / REAL / LOGI: 1000 elements per Fortran block (4000 bytes)
    * DOUB: 1000 elements per Fortran block (8000 bytes)
    * CHAR (8B): 105 elements per Fortran block (840 bytes)
    * C0xx (W B): max(1, 840 // W) elements per Fortran block
    * MESS: 0 data blocks
- Provides EclipseStreamRecordWriter for streaming multi-GB arrays (e.g. ZCORN)
  without accumulating the full array in RAM.
- Provides copy_eclipse_records_streaming for bit-exact .X#### <-> .UNRST copying.
"""

import struct
from pathlib import Path
from typing import Any, BinaryIO, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

from ecl_common import resolve_eclipse_elem_size, setup_conda_env

setup_conda_env()

import numpy as np  # noqa: E402


def block_elements_for_dtype(dtype: str) -> int:
    """Return SLB standard Fortran record block length (in elements) for dtype."""
    dt_clean = dtype.strip().upper()
    if dt_clean == "MESS":
        return 0
    if dt_clean in ("INTE", "REAL", "LOGI", "DOUB"):
        return 1000
    if dt_clean == "CHAR":
        return 105
    if dt_clean.startswith("C") and len(dt_clean) > 1 and dt_clean[1:].isdigit():
        width = int(dt_clean[1:])
        return max(1, 840 // max(1, width))
    return 1000


def _format_kw8(keyword: str) -> bytes:
    kw = keyword.strip().upper()
    if len(kw) > 8:
        raise ValueError("Eclipse keyword exceeds 8 characters: {!r}".format(keyword))
    return kw.ljust(8).encode("ascii")


def _format_dtype4(dtype: str) -> bytes:
    dt_clean = dtype.strip().upper()
    if len(dt_clean) > 4:
        raise ValueError("Eclipse dtype exceeds 4 characters: {!r}".format(dtype))
    return dt_clean.ljust(4).encode("ascii")


def write_record_header(f: BinaryIO, keyword: str, dtype: str, count: int) -> None:
    """Write a 24-byte big-endian Eclipse record header."""
    if count < 0:
        raise ValueError("Negative Eclipse record count {} for {}".format(count, keyword))
    hdr = _format_kw8(keyword) + struct.pack(">i", int(count)) + _format_dtype4(dtype)
    f.write(struct.pack(">I", 16) + hdr + struct.pack(">I", 16))


def encode_eclipse_payload(dtype: str, data: Any) -> Tuple[int, bytes]:
    """Encode a numpy array or list of strings into big-endian Eclipse payload bytes."""
    dt_clean = dtype.strip().upper()
    if dt_clean == "MESS":
        return 0, b""

    if dt_clean == "CHAR" or (dt_clean.startswith("C") and len(dt_clean) > 1 and dt_clean[1:].isdigit()):
        width = 8 if dt_clean == "CHAR" else int(dt_clean[1:])
        items: List[str] = list(data) if data is not None else []
        parts: List[bytes] = []
        for s in items:
            raw = str(s).encode("ascii", errors="replace")[:width]
            parts.append(raw.ljust(width, b" "))
        return len(items), b"".join(parts)

    if dt_clean in ("INTE", "LOGI"):
        arr = np.asarray(data, dtype=">i4").ravel()
        return int(arr.size), arr.tobytes()

    if dt_clean == "REAL":
        arr = np.asarray(data, dtype=">f4").ravel()
        return int(arr.size), arr.tobytes()

    if dt_clean == "DOUB":
        arr = np.asarray(data, dtype=">f8").ravel()
        return int(arr.size), arr.tobytes()

    raise ValueError("Unsupported Eclipse dtype for writing: {!r}".format(dtype))


def write_eclipse_record(
    f: BinaryIO,
    keyword: str,
    dtype: str,
    data: Any = None,
) -> int:
    """Write a complete big-endian Eclipse record with standard Fortran block chunking.

    Returns total elements written.
    """
    dt_clean = dtype.strip().upper()
    count, raw = encode_eclipse_payload(dt_clean, data)
    write_record_header(f, keyword, dt_clean, count)
    if count == 0 or dt_clean == "MESS":
        return 0

    elem_size = resolve_eclipse_elem_size(dt_clean)
    blk_elems = block_elements_for_dtype(dt_clean)
    blk_bytes = blk_elems * elem_size
    total_bytes = len(raw)

    mv = memoryview(raw)
    pos = 0
    while pos < total_bytes:
        end = min(total_bytes, pos + blk_bytes)
        n = end - pos
        f.write(struct.pack(">I", n))
        f.write(mv[pos:end])
        f.write(struct.pack(">I", n))
        pos = end

    return count


class EclipseStreamRecordWriter:
    """Stream a large Eclipse array (e.g., ZCORN or ACTNUM) in exact Fortran blocks."""

    def __init__(self, f: BinaryIO, keyword: str, dtype: str, total_count: int) -> None:
        self._f = f
        self._keyword = keyword
        self._dtype = dtype.strip().upper()
        self._total_count = int(total_count)
        self._elem_size = resolve_eclipse_elem_size(self._dtype)
        self._blk_elems = block_elements_for_dtype(self._dtype)
        self._blk_bytes = self._blk_elems * self._elem_size
        self._buf = bytearray()
        self._written_elems = 0
        self._opened = False

    def __enter__(self) -> "EclipseStreamRecordWriter":
        write_record_header(self._f, self._keyword, self._dtype, self._total_count)
        self._opened = True
        return self

    def write_array(self, data: Any) -> None:
        if not self._opened:
            raise RuntimeError("EclipseStreamRecordWriter must be used as a context manager")
        n, raw = encode_eclipse_payload(self._dtype, data)
        if n == 0:
            return
        self._written_elems += n
        if self._written_elems > self._total_count:
            raise ValueError(
                "Stream write overflow for {}: {} > {}".format(
                    self._keyword, self._written_elems, self._total_count
                )
            )

        # Fast path when buffer is empty and chunk is large
        if not self._buf and len(raw) >= self._blk_bytes:
            mv = memoryview(raw)
            full_end = (len(raw) // self._blk_bytes) * self._blk_bytes
            pos = 0
            while pos < full_end:
                end = pos + self._blk_bytes
                self._f.write(struct.pack(">I", self._blk_bytes))
                self._f.write(mv[pos:end])
                self._f.write(struct.pack(">I", self._blk_bytes))
                pos = end
            if full_end < len(raw):
                self._buf.extend(mv[full_end:])
            return

        self._buf.extend(raw)
        if len(self._buf) >= self._blk_bytes:
            mv = memoryview(self._buf)
            full_end = (len(self._buf) // self._blk_bytes) * self._blk_bytes
            pos = 0
            while pos < full_end:
                end = pos + self._blk_bytes
                self._f.write(struct.pack(">I", self._blk_bytes))
                self._f.write(mv[pos:end])
                self._f.write(struct.pack(">I", self._blk_bytes))
                pos = end
            del mv
            del self._buf[:full_end]

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if exc_type is not None:
            return
        if self._buf:
            n = len(self._buf)
            self._f.write(struct.pack(">I", n))
            self._f.write(self._buf)
            self._f.write(struct.pack(">I", n))
            self._buf.clear()
        if self._written_elems != self._total_count:
            raise ValueError(
                "Incomplete stream write for {}: wrote {} of {} elements".format(
                    self._keyword, self._written_elems, self._total_count
                )
            )


def copy_eclipse_records_streaming(
    src_path: Union[str, Path],
    dst_file: BinaryIO,
    skip_keywords: Optional[Iterable[str]] = None,
    io_chunk_bytes: int = 4 * 1024 * 1024,
) -> List[Tuple[str, str, int]]:
    """Copy Eclipse binary records bit-for-bit from src_path into dst_file.

    Returns list of (keyword, dtype, count) copied.
    """
    skip_set: Set[str] = set(k.strip().upper() for k in skip_keywords) if skip_keywords else set()
    copied: List[Tuple[str, str, int]] = []
    spath = Path(src_path)

    with spath.open("rb") as sf:
        while True:
            hdr_full = sf.read(24)
            if not hdr_full:
                break
            if len(hdr_full) < 24:
                raise EOFError("Truncated Eclipse record header in {}".format(spath))
            hlen1 = struct.unpack(">I", hdr_full[0:4])[0]
            hlen2 = struct.unpack(">I", hdr_full[20:24])[0]
            if hlen1 != 16 or hlen2 != 16:
                raise ValueError(
                    "Invalid Eclipse header markers ({}, {}) in {}".format(hlen1, hlen2, spath)
                )

            kw = hdr_full[4:12].decode("ascii", errors="replace").strip()
            count = struct.unpack(">i", hdr_full[12:16])[0]
            dtype = hdr_full[16:20].decode("ascii", errors="replace").strip()
            elem_size = resolve_eclipse_elem_size(dtype)
            total_bytes_needed = max(0, count) * elem_size

            do_skip = kw in skip_set
            if not do_skip:
                dst_file.write(hdr_full)
                copied.append((kw, dtype, count))

            bytes_done = 0
            while bytes_done < total_bytes_needed:
                blen_b = sf.read(4)
                if len(blen_b) < 4:
                    raise EOFError("Truncated block length for {} in {}".format(kw, spath))
                blen = struct.unpack(">I", blen_b)[0]
                if do_skip:
                    sf.seek(blen + 4, 1)
                else:
                    dst_file.write(blen_b)
                    rem = blen
                    while rem > 0:
                        chunk = sf.read(min(rem, io_chunk_bytes))
                        if not chunk:
                            raise EOFError("Truncated block payload for {} in {}".format(kw, spath))
                        dst_file.write(chunk)
                        rem -= len(chunk)
                    bend_b = sf.read(4)
                    if len(bend_b) < 4 or struct.unpack(">I", bend_b)[0] != blen:
                        raise ValueError("Block trailer mismatch for {} in {}".format(kw, spath))
                    dst_file.write(bend_b)
                bytes_done += blen

    return copied


def gsg_prop_catalog(gsg: Any) -> Dict[str, str]:
    """Return mapping {prop_name: section_type ('PROP' or 'PARTIALPROP')} for a GsgFile."""
    cat: Dict[str, str] = {}
    for sec in gsg.list_sections():
        sn = sec.get("name")
        pn = sec.get("prop_name")
        if sn in ("PROP", "PARTIALPROP") and pn:
            # Prefer PARTIALPROP over PROP only if not already set; keep exact section type
            if pn not in cat or sn == "PARTIALPROP":
                cat[pn] = sn
    return cat


def gsg_read_property(gsg: Any, name: str) -> np.ndarray:
    """Read a property from either PROP or PARTIALPROP in a GsgFile (1D Fortran order)."""
    cat = gsg_prop_catalog(gsg)
    sec_type = cat.get(name)
    if sec_type == "PROP":
        return np.asarray(gsg.read_prop(name))
    if sec_type == "PARTIALPROP":
        return np.asarray(gsg.read_partialprop(name))
    # Case-insensitive fallback
    upper_map = {k.upper(): (k, v) for k, v in cat.items()}
    hit = upper_map.get(name.upper())
    if hit is not None:
        real_name, stype = hit
        return np.asarray(gsg.read_prop(real_name) if stype == "PROP" else gsg.read_partialprop(real_name))
    raise KeyError("Property {!r} not found in {} (available: {})".format(name, gsg.path, sorted(cat.keys())[:25]))

