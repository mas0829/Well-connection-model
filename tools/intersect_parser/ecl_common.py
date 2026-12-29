#!/usr/bin/env python3
"""Shared Python 3.7.0 utilities for SLB INTERSECT / Eclipse binary files.

Strictly Python 3.7.0 compatible:
- Bootstraps Conda DLL directories via setup_conda_env() before importing numpy.
- Streams big-endian Fortran unformatted Eclipse records (.EGRID, .INIT, .INSPEC,
  .SMSPEC, .UNSMRY, .RSSPEC, .X####) using f.seek(..., 1) to skip unwanted arrays
  so multi-GB files stay memory-safe.
- Handles INTE, REAL, DOUB, LOGI, MESS, CHAR (8B), and C0xx (width=int(dtype[1:])).
"""

import datetime as dt
import os
import struct
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Set, Tuple, Union


UNIT_SYSTEM = "ECLIPSE_FIELD"

_CONDA_BOOTSTRAPPED = False


def setup_conda_env() -> None:
    """Ensure Conda Library\\bin DLLs (HDF5/MKL) are on PATH before numpy/h5py import."""
    global _CONDA_BOOTSTRAPPED
    if _CONDA_BOOTSTRAPPED:
        return

    candidates = [Path(sys.executable).resolve().parent]
    env_conda = os.environ.get("CONDA_PREFIX")
    if env_conda:
        cp = Path(env_conda)
        if cp.is_dir() and cp not in candidates:
            candidates.append(cp)

    conda_bins: List[str] = []
    for base in candidates:
        for rel in (
            (),
            ("Library", "mingw-w64", "bin"),
            ("Library", "usr", "bin"),
            ("Library", "bin"),
            ("Scripts",),
        ):
            p = base.joinpath(*rel) if rel else base
            if p.is_dir():
                conda_bins.append(str(p))

    existing_path = os.environ.get("PATH", "")
    existing_lower = existing_path.lower()
    prepend = [p for p in conda_bins if p.lower() not in existing_lower]
    if prepend:
        os.environ["PATH"] = os.pathsep.join(prepend) + os.pathsep + existing_path
    _CONDA_BOOTSTRAPPED = True


setup_conda_env()

import numpy as np  # noqa: E402


ECL_TYPE_SIZES: Dict[str, Tuple[int, str]] = {
    "INTE": (4, ">i4"),
    "REAL": (4, ">f4"),
    "DOUB": (8, ">f8"),
    "LOGI": (4, ">i4"),
    "CHAR": (8, "8s"),
    "MESS": (0, ""),
}


def resolve_eclipse_elem_size(dtype: str) -> int:
    """Return byte width of a single element for an Eclipse record dtype."""
    if dtype.startswith("C") and len(dtype) > 1 and dtype[1:].isdigit():
        return int(dtype[1:])
    info = ECL_TYPE_SIZES.get(dtype)
    if info is not None:
        return info[0]
    return 4


def iter_eclipse_records(
    path: Union[str, Path],
    wanted: Optional[Iterable[str]] = None,
    max_records: Optional[int] = None,
) -> Iterator[Tuple[str, str, int, bytes]]:
    """Stream big-endian Eclipse binary records, seeking past unwanted records.

    Yields:
        (keyword, dtype, count, raw_bytes)
    """
    fpath = Path(path)
    wanted_set: Optional[Set[str]] = set(wanted) if wanted is not None else None
    rec_num = 0

    with fpath.open("rb") as f:
        while True:
            hdr_len_bytes = f.read(4)
            if not hdr_len_bytes or len(hdr_len_bytes) < 4:
                break
            hdr_len = struct.unpack(">I", hdr_len_bytes)[0]
            if hdr_len != 16:
                raise ValueError(
                    "Unexpected Eclipse header length {} at offset {} in {}".format(
                        hdr_len, f.tell() - 4, fpath
                    )
                )
            hdr = f.read(16)
            if len(hdr) < 16:
                raise EOFError("Truncated Eclipse record header in {}".format(fpath))
            hdr_end_bytes = f.read(4)
            if len(hdr_end_bytes) < 4:
                raise EOFError("Truncated Eclipse header trailer in {}".format(fpath))
            hdr_end = struct.unpack(">I", hdr_end_bytes)[0]
            if hdr_end != 16:
                raise ValueError(
                    "Eclipse header trailer mismatch {} != 16 in {}".format(hdr_end, fpath)
                )

            kw = hdr[0:8].decode("ascii", errors="replace").strip()
            count = struct.unpack(">i", hdr[8:12])[0]
            dtype = hdr[12:16].decode("ascii", errors="replace").strip()

            elem_size = resolve_eclipse_elem_size(dtype)
            total_bytes_needed = max(0, count) * elem_size

            skip = wanted_set is not None and kw not in wanted_set
            if skip:
                bytes_skipped = 0
                while bytes_skipped < total_bytes_needed:
                    blen_b = f.read(4)
                    if len(blen_b) < 4:
                        raise EOFError("Truncated Eclipse block length in {}".format(fpath))
                    blen = struct.unpack(">I", blen_b)[0]
                    f.seek(blen + 4, 1)
                    bytes_skipped += blen
                continue

            chunks: List[bytes] = []
            bytes_read = 0
            while bytes_read < total_bytes_needed:
                blen_b = f.read(4)
                if len(blen_b) < 4:
                    raise EOFError("Truncated Eclipse data block length in {}".format(fpath))
                blen = struct.unpack(">I", blen_b)[0]
                payload = f.read(blen)
                if len(payload) < blen:
                    raise EOFError(
                        "Truncated Eclipse data block for {} in {}".format(kw, fpath)
                    )
                bend_b = f.read(4)
                if len(bend_b) < 4:
                    raise EOFError("Truncated Eclipse data trailer in {}".format(fpath))
                bend = struct.unpack(">I", bend_b)[0]
                if bend != blen:
                    raise ValueError(
                        "Data block trailer mismatch for {} in {}: {} != {}".format(
                            kw, fpath, blen, bend
                        )
                    )
                chunks.append(payload)
                bytes_read += len(payload)

            raw = b"".join(chunks) if len(chunks) != 1 else chunks[0]
            yield kw, dtype, count, raw
            rec_num += 1
            if max_records is not None and rec_num >= max_records:
                break


def decode_eclipse_array(
    dtype: str, count: int, raw: bytes
) -> Union[np.ndarray, List[str]]:
    """Decode raw big-endian Eclipse record bytes into native numpy ndarray or List[str]."""
    if dtype == "CHAR" or (dtype.startswith("C") and len(dtype) > 1 and dtype[1:].isdigit()):
        if count <= 0:
            return []
        width = 8 if dtype == "CHAR" else int(dtype[1:])
        return [
            raw[i * width : (i + 1) * width].decode("ascii", errors="replace").strip()
            for i in range(count)
        ]

    if dtype in ("INTE", "LOGI"):
        if count <= 0:
            return np.empty(0, dtype=np.int32)
        return np.frombuffer(raw[: count * 4], dtype=">i4").astype(np.int32, copy=True)

    if dtype == "REAL":
        if count <= 0:
            return np.empty(0, dtype=np.float32)
        return np.frombuffer(raw[: count * 4], dtype=">f4").astype(np.float32, copy=True)

    if dtype == "DOUB":
        if count <= 0:
            return np.empty(0, dtype=np.float64)
        return np.frombuffer(raw[: count * 8], dtype=">f8").astype(np.float64, copy=True)

    if dtype == "MESS":
        return np.empty(0, dtype=np.int32)

    raise ValueError("Unsupported Eclipse array dtype: {!r}".format(dtype))


def read_eclipse_dict(
    path: Union[str, Path], wanted: Optional[Iterable[str]] = None
) -> Dict[str, Union[np.ndarray, List[str]]]:
    """Read selected (or all) records from an Eclipse binary file into a dict."""
    out: Dict[str, Union[np.ndarray, List[str]]] = {}
    for kw, dtype, count, raw in iter_eclipse_records(path, wanted=wanted):
        out[kw] = decode_eclipse_array(dtype, count, raw)
    return out


def parse_smspec(path: Union[str, Path]) -> Dict[str, Any]:
    """Parse an Eclipse/INTERSECT .SMSPEC file.

    Supports both WGNAMES (standard Eclipse) and NAMES (INTERSECT, including
    CHAR/C009/C031 widths), retains NUMS to disambiguate non-well/region/block
    vectors, and builds an index_map omitting placeholder ':+:+:+:+' W/G/C entries
    while preserving exact 0-based indices in keywords/names/nums/units.
    """
    wanted = {
        "DIMENS",
        "STARTDAT",
        "KEYWORDS",
        "WGNAMES",
        "NAMES",
        "NUMS",
        "UNITS",
        "LGRS",
    }
    raw_dict = read_eclipse_dict(path, wanted=wanted)

    dimens_arr = raw_dict.get("DIMENS")
    dimens = [int(x) for x in dimens_arr] if dimens_arr is not None else []

    startdat_arr = raw_dict.get("STARTDAT")
    if startdat_arr is not None and len(startdat_arr) >= 3:
        start_date = tuple(int(x) for x in startdat_arr)
    else:
        start_date = ()

    keywords_raw = raw_dict.get("KEYWORDS", [])
    keywords = [str(k) for k in keywords_raw]
    nvec = len(keywords)

    names_raw = raw_dict.get("WGNAMES")
    if names_raw is None:
        names_raw = raw_dict.get("NAMES")
    if names_raw is None:
        names = [""] * nvec
    else:
        names = [str(n) for n in names_raw]

    nums_raw = raw_dict.get("NUMS")
    if nums_raw is not None:
        nums = np.asarray(nums_raw, dtype=np.int32)
    else:
        nums = np.zeros(nvec, dtype=np.int32)

    units_raw = raw_dict.get("UNITS")
    if units_raw is None:
        units = [""] * nvec
    else:
        units = [str(u) for u in units_raw]

    index_map: Dict[Tuple[str, str, int], int] = {}
    for idx in range(nvec):
        kw = keywords[idx]
        nm = names[idx] if idx < len(names) else ""
        num = int(nums[idx]) if idx < len(nums) else 0
        if kw and kw[0] in ("W", "G", "C") and nm in ("", ":+:+:+:+"):
            continue
        key = (kw, nm, num)
        if key not in index_map:
            index_map[key] = idx

    return {
        "dimens": dimens,
        "start_date": start_date,
        "keywords": keywords,
        "names": names,
        "nums": nums,
        "units": units,
        "index_map": index_map,
    }


def ecl_date_from_days(start_date_tuple: Sequence[int], days: float) -> str:
    """Convert Eclipse start_date (day, month, year, [hh, mm, ss, ...]) + days to ISO YYYY-MM-DD."""
    if len(start_date_tuple) < 3:
        raise ValueError("start_date_tuple must have at least (day, month, year)")
    day = int(start_date_tuple[0])
    month = int(start_date_tuple[1])
    year = int(start_date_tuple[2])
    hh = int(start_date_tuple[3]) if len(start_date_tuple) > 3 else 0
    mm = int(start_date_tuple[4]) if len(start_date_tuple) > 4 else 0
    ss = int(start_date_tuple[5]) if len(start_date_tuple) > 5 else 0
    base = dt.datetime(year, month, day, hh, mm, ss)
    target = base + dt.timedelta(days=float(days))
    return target.strftime("%Y-%m-%d")


def read_egrid(path: Union[str, Path]) -> Dict[str, Any]:
    """Read key geometry records from a big-endian Eclipse .EGRID file."""
    wanted = {"FILEHEAD", "MAPAXES", "GRIDHEAD", "COORD", "ZCORN", "ACTNUM"}
    data = read_eclipse_dict(path, wanted=wanted)
    gridhead = np.asarray(data["GRIDHEAD"], dtype=np.int32)
    nx, ny, nz = int(gridhead[1]), int(gridhead[2]), int(gridhead[3])
    coord = np.asarray(data["COORD"], dtype=np.float64).reshape(((ny + 1) * (nx + 1), 6))
    zcorn = np.asarray(data["ZCORN"], dtype=np.float64).reshape((2 * nz, 2 * ny, 2 * nx))
    if "ACTNUM" in data:
        actnum = np.asarray(data["ACTNUM"], dtype=np.int32)
    else:
        actnum = np.ones(nx * ny * nz, dtype=np.int32)
    mapaxes = (
        np.asarray(data["MAPAXES"], dtype=np.float64)
        if "MAPAXES" in data
        else np.zeros(6, dtype=np.float64)
    )
    return {
        "filehead": np.asarray(data.get("FILEHEAD", []), dtype=np.int32),
        "gridhead": gridhead,
        "nx": nx,
        "ny": ny,
        "nz": nz,
        "coord": coord,
        "zcorn": zcorn,
        "actnum": actnum,
        "mapaxes": mapaxes,
        "unit_system": UNIT_SYSTEM,
    }


def compute_egrid_layer_geometry(
    egrid: Dict[str, Any], k_1based: int
) -> Dict[str, np.ndarray]:
    """Compute (nx, ny) cell geometry arrays for layer k_1based from a parsed EGRID dict."""
    nx = int(egrid["nx"])
    ny = int(egrid["ny"])
    nz = int(egrid["nz"])
    if k_1based < 1 or k_1based > nz:
        raise ValueError("k_1based {} out of range [1, {}]".format(k_1based, nz))
    k0 = k_1based - 1

    coord = egrid["coord"]  # ((ny+1)*(nx+1), 6)
    zcorn = egrid["zcorn"]  # (2*nz, 2*ny, 2*nx)

    ii = np.arange(nx, dtype=np.int64)[:, None]
    jj = np.arange(ny, dtype=np.int64)[None, :]
    stride = nx + 1
    p00 = ii + stride * jj
    p10 = (ii + 1) + stride * jj
    p01 = ii + stride * (jj + 1)
    p11 = (ii + 1) + stride * (jj + 1)

    # ZCORN corner order per cell (i0, j0): (-i,-j)=p00, (+i,-j)=p10, (-i,+j)=p01, (+i,+j)=p11
    # Note zcorn axes are (2*nz, 2*ny, 2*nx) -> transpose (2*j, 2*i) to (i, j)
    zt_00 = zcorn[2 * k0, 0::2, 0::2].T
    zt_10 = zcorn[2 * k0, 0::2, 1::2].T
    zt_01 = zcorn[2 * k0, 1::2, 0::2].T
    zt_11 = zcorn[2 * k0, 1::2, 1::2].T

    zb_00 = zcorn[2 * k0 + 1, 0::2, 0::2].T
    zb_10 = zcorn[2 * k0 + 1, 0::2, 1::2].T
    zb_01 = zcorn[2 * k0 + 1, 1::2, 0::2].T
    zb_11 = zcorn[2 * k0 + 1, 1::2, 1::2].T

    def interp_xy(pil_idx: np.ndarray, z_mid: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        c = coord[pil_idx]  # (nx, ny, 6)
        x_top = c[:, :, 0]
        y_top = c[:, :, 1]
        z_top = c[:, :, 2]
        x_bot = c[:, :, 3]
        y_bot = c[:, :, 4]
        z_bot = c[:, :, 5]
        dz_pil = z_bot - z_top
        t = np.where(np.abs(dz_pil) > 1e-12, (z_mid - z_top) / np.where(np.abs(dz_pil) > 1e-12, dz_pil, 1.0), 0.0)
        return x_top + t * (x_bot - x_top), y_top + t * (y_bot - y_top)

    x00, y00 = interp_xy(p00, 0.5 * (zt_00 + zb_00))
    x10, y10 = interp_xy(p10, 0.5 * (zt_10 + zb_10))
    x01, y01 = interp_xy(p01, 0.5 * (zt_01 + zb_01))
    x11, y11 = interp_xy(p11, 0.5 * (zt_11 + zb_11))

    x_local = 0.25 * (x00 + x10 + x01 + x11)
    y_local = 0.25 * (y00 + y10 + y01 + y11)

    z_top_stack = np.stack([zt_01, zt_00, zt_10, zt_11], axis=-1)
    z_bot_stack = np.stack([zb_01, zb_00, zb_10, zb_11], axis=-1)

    tops = np.min(z_top_stack, axis=-1)
    bottoms = np.max(z_bot_stack, axis=-1)
    depth = 0.5 * (np.mean(z_top_stack, axis=-1) + np.mean(z_bot_stack, axis=-1))
    dz = np.mean(z_bot_stack, axis=-1) - np.mean(z_top_stack, axis=-1)

    xm_w = 0.5 * (x00 + x01)
    ym_w = 0.5 * (y00 + y01)
    xm_e = 0.5 * (x10 + x11)
    ym_e = 0.5 * (y10 + y11)
    dx = np.hypot(xm_e - xm_w, ym_e - ym_w)

    xm_s = 0.5 * (x00 + x10)
    ym_s = 0.5 * (y00 + y10)
    xm_n = 0.5 * (x01 + x11)
    ym_n = 0.5 * (y01 + y11)
    dy = np.hypot(xm_n - xm_s, ym_n - ym_s)

    act_layer = egrid["actnum"][k0 * nx * ny : (k0 + 1) * nx * ny].reshape((nx, ny), order="F")

    return {
        "x_local": x_local,
        "y_local": y_local,
        "tops": tops,
        "bottoms": bottoms,
        "depth": depth,
        "dx": dx,
        "dy": dy,
        "dz": dz,
        "z_top_corners": z_top_stack,
        "z_bot_corners": z_bot_stack,
        "actnum": act_layer,
    }
