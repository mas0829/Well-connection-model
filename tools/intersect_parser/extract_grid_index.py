#!/usr/bin/env python3
"""Module 2a: Build and query active-cell grid index (.INIT -> grid_index.npz).

Strictly Python 3.7.0 compatible and memory-safe:
- Imports ecl_common first so Conda DLLs are on PATH before numpy import.
- Streams .INIT (INTEHEAD, CELLID, PORV) with iter_eclipse_records.
- Handles PORV of length NX*NY*NZ (full grid) or NACT (active cells only),
  immediately slicing porv_active = porv[cellid - 1] and freeing the full array.
- Exports load_grid_index(), ijk_to_active(), and active_to_ijk().
"""

import argparse
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import ecl_common  # noqa: E402  (also runs setup_conda_env())
import numpy as np  # noqa: E402

from gsg_parser import GsgFile  # noqa: E402


def build_grid_index(
    init_path: Union[str, Path],
    gsg_path: Optional[Union[str, Path]] = None,
    out_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Stream .INIT (INTEHEAD, CELLID, PORV), validate optional .gsg, and save .npz."""
    init_p = Path(init_path)
    if not init_p.is_file():
        raise FileNotFoundError("INIT file not found: {}".format(init_p))

    nx: Optional[int] = None
    ny: Optional[int] = None
    nz: Optional[int] = None
    nact: Optional[int] = None
    cellid: Optional[np.ndarray] = None
    porv_raw: Optional[np.ndarray] = None
    porv_active: Optional[np.ndarray] = None

    wanted = {"INTEHEAD", "CELLID", "PORV"}
    for kw, dtype, count, raw in ecl_common.iter_eclipse_records(init_p, wanted=wanted):
        arr = ecl_common.decode_eclipse_array(dtype, count, raw)
        if kw == "INTEHEAD":
            ih = np.asarray(arr, dtype=np.int32)
            if len(ih) < 12:
                raise ValueError("INTEHEAD length {} < 12 in {}".format(len(ih), init_p))
            nx = int(ih[8])
            ny = int(ih[9])
            nz = int(ih[10])
            nact = int(ih[11])
        elif kw == "CELLID":
            cellid = np.asarray(arr, dtype=np.int32)
        elif kw == "PORV":
            porv_raw = np.asarray(arr, dtype=np.float32)

        # Free full-grid PORV immediately once CELLID & INTEHEAD are available
        if porv_raw is not None and cellid is not None and nx is not None and nact is not None:
            ntotal = nx * ny * nz
            if len(porv_raw) == nact:
                porv_active = porv_raw.astype(np.float32, copy=True)
            elif len(porv_raw) == ntotal:
                porv_active = porv_raw[cellid.astype(np.int64) - 1].astype(np.float32, copy=True)
            else:
                raise ValueError(
                    "Unexpected PORV length {} (expected NACT={} or NX*NY*NZ={})".format(
                        len(porv_raw), nact, ntotal
                    )
                )
            del porv_raw
            porv_raw = None

    if nx is None or ny is None or nz is None or nact is None:
        raise ValueError("Missing INTEHEAD in {}".format(init_p))
    if cellid is None:
        raise ValueError("Missing CELLID in {}".format(init_p))
    if len(cellid) != nact:
        raise ValueError("CELLID length {} != NACT {}".format(len(cellid), nact))
    if len(cellid) > 1 and not bool(np.all(cellid[:-1] < cellid[1:])):
        raise ValueError("CELLID is not strictly sorted ascending in {}".format(init_p))

    if porv_active is None:
        if porv_raw is not None:
            ntotal = nx * ny * nz
            if len(porv_raw) == nact:
                porv_active = porv_raw.astype(np.float32, copy=True)
            elif len(porv_raw) == ntotal:
                porv_active = porv_raw[cellid.astype(np.int64) - 1].astype(np.float32, copy=True)
            else:
                raise ValueError(
                    "Unexpected PORV length {} (expected NACT={} or NX*NY*NZ={})".format(
                        len(porv_raw), nact, ntotal
                    )
                )
            del porv_raw
            porv_raw = None
        else:
            raise ValueError("Missing PORV in {}".format(init_p))

    if gsg_path is not None:
        gsg_p = Path(gsg_path)
        if not gsg_p.is_file():
            raise FileNotFoundError("GSG file not found: {}".format(gsg_p))
        with GsgFile(gsg_p) as gf:
            grid = gf.read_grid()
            if (int(grid["nx"]), int(grid["ny"]), int(grid["nz"])) != (nx, ny, nz):
                raise ValueError(
                    "GSG grid dims {} != INIT dims {}".format(
                        (grid["nx"], grid["ny"], grid["nz"]), (nx, ny, nz)
                    )
                )

    result: Dict[str, Any] = {
        "nx": int(nx),
        "ny": int(ny),
        "nz": int(nz),
        "nact": int(nact),
        "cellid": cellid,
        "porv": porv_active,
        "unit_system": ecl_common.UNIT_SYSTEM,
    }

    if out_path is not None:
        out_p = Path(out_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            str(out_p),
            nx=np.int32(nx),
            ny=np.int32(ny),
            nz=np.int32(nz),
            nact=np.int32(nact),
            cellid=cellid,
            porv=porv_active,
            unit_system=np.array(ecl_common.UNIT_SYSTEM),
        )

    return result


def load_grid_index(npz_path: Union[str, Path]) -> Dict[str, Any]:
    """Load cached grid_index.npz into a dictionary."""
    p = Path(npz_path)
    if not p.is_file():
        raise FileNotFoundError("grid_index.npz not found: {}".format(p))
    with np.load(str(p)) as data:
        unit_sys = str(data["unit_system"].item()) if "unit_system" in data else ecl_common.UNIT_SYSTEM
        return {
            "nx": int(data["nx"]),
            "ny": int(data["ny"]),
            "nz": int(data["nz"]),
            "nact": int(data["nact"]),
            "cellid": np.asarray(data["cellid"], dtype=np.int32),
            "porv": np.asarray(data["porv"], dtype=np.float32),
            "unit_system": unit_sys,
        }


def ijk_to_active(
    cellid: np.ndarray,
    nx: int,
    ny: int,
    nz: int,
    i: Union[int, np.ndarray],
    j: Union[int, np.ndarray],
    k: Union[int, np.ndarray],
) -> Union[int, np.ndarray]:
    """Map 1-based (i, j, k) to 0-based active index using sorted CELLID.

    Returns -1 sentinel for out-of-bounds or inactive cells (never an adjacent cell).
    Supports both scalar ints and broadcastable numpy arrays.
    """
    nx_i = int(nx)
    ny_i = int(ny)
    nz_i = int(nz)
    nact = len(cellid)

    if np.ndim(i) == 0 and np.ndim(j) == 0 and np.ndim(k) == 0:
        ii = int(i)
        jj = int(j)
        kk = int(k)
        if ii < 1 or ii > nx_i or jj < 1 or jj > ny_i or kk < 1 or kk > nz_i or nact == 0:
            return -1
        lin = ii + nx_i * (jj - 1) + nx_i * ny_i * (kk - 1)
        pos = int(np.searchsorted(cellid, lin))
        if pos < nact and int(cellid[pos]) == lin:
            return pos
        return -1

    i_arr, j_arr, k_arr = np.broadcast_arrays(
        np.asarray(i, dtype=np.int64),
        np.asarray(j, dtype=np.int64),
        np.asarray(k, dtype=np.int64),
    )
    valid = (
        (i_arr >= 1)
        & (i_arr <= nx_i)
        & (j_arr >= 1)
        & (j_arr <= ny_i)
        & (k_arr >= 1)
        & (k_arr <= nz_i)
    )
    if nact == 0:
        return np.full(i_arr.shape, -1, dtype=np.int64)

    lin = np.where(valid, i_arr + nx_i * (j_arr - 1) + nx_i * ny_i * (k_arr - 1), 0)
    pos = np.searchsorted(cellid, lin)
    pos_safe = np.minimum(pos, nact - 1)
    hit = valid & (pos < nact) & (cellid[pos_safe] == lin)
    return np.where(hit, pos, -1).astype(np.int64)


def active_to_ijk(
    cellid: np.ndarray,
    active_idx: Union[int, np.ndarray],
    nx: int,
    ny: int,
) -> Union[Tuple[int, int, int], Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Map 0-based active index to 1-based (i, j, k) via CELLID."""
    nx_i = int(nx)
    ny_i = int(ny)
    nxy = nx_i * ny_i

    if np.ndim(active_idx) == 0:
        idx = int(active_idx)
        if idx < 0 or idx >= len(cellid):
            return (-1, -1, -1)
        lin0 = int(cellid[idx]) - 1
        k = (lin0 // nxy) + 1
        rem = lin0 % nxy
        j = (rem // nx_i) + 1
        i = (rem % nx_i) + 1
        return (int(i), int(j), int(k))

    idx_arr = np.asarray(active_idx, dtype=np.int64)
    valid = (idx_arr >= 0) & (idx_arr < len(cellid))
    safe_idx = np.where(valid, idx_arr, 0)
    lin0 = cellid[safe_idx].astype(np.int64) - 1
    k_arr = np.where(valid, (lin0 // nxy) + 1, -1)
    rem = lin0 % nxy
    j_arr = np.where(valid, (rem // nx_i) + 1, -1)
    i_arr = np.where(valid, (rem % nx_i) + 1, -1)
    return (i_arr, j_arr, k_arr)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build and cache active-cell grid index (.INIT -> grid_index.npz)."
    )
    parser.add_argument("--init", required=True, help="Path to Eclipse/INTERSECT .INIT file")
    parser.add_argument("--gsg", default=None, help="Optional .gsg file to verify grid dimensions")
    parser.add_argument("--out", required=True, help="Output .npz path (e.g. outputs/grid_index.npz)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    idx = build_grid_index(args.init, gsg_path=args.gsg, out_path=args.out)
    print(
        "Built grid index: dims=({nx}, {ny}, {nz}), NACT={nact}, "
        "PORV min={pmin:.2f} max={pmax:.2f} rb, saved to {out}".format(
            nx=idx["nx"],
            ny=idx["ny"],
            nz=idx["nz"],
            nact=idx["nact"],
            pmin=float(np.min(idx["porv"])) if idx["nact"] > 0 else 0.0,
            pmax=float(np.max(idx["porv"])) if idx["nact"] > 0 else 0.0,
            out=args.out,
        )
    )


if __name__ == "__main__":
    main()
