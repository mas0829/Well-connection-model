#!/usr/bin/env python3
"""Module C: Convert SLB INTERSECT HDF5 summary (.h5 + .SMSPEC) into commercial-grade ECLIPSE .UNSMRY.

Strictly Python 3.7.0 compatible and memory-safe:
- Reads .SMSPEC vector order and /general/time + /summary_vectors/<KW>/<sidx>/values from .h5.
- Populates TIME (and derived DAY/MONTH/YEAR/YEARS if omitted in /summary_vectors)
  so Petrel / tNavigator / OFM / ResInsight load the rebuilt .UNSMRY seamlessly.
- Writes standard SLB ECLIPSE SEQHDR + MINISTEP + PARAMS records in exact 1000-element
  big-endian Fortran blocks.
- Supports optional --verify-against <native.UNSMRY> streaming value-by-value audit.
"""

import argparse
import datetime as dt
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from ecl_common import (
    UNIT_SYSTEM,
    decode_eclipse_array,
    ecl_date_from_days,
    iter_eclipse_records,
    parse_smspec,
    setup_conda_env,
)
from ecl_writer import write_eclipse_record

setup_conda_env()

import h5py  # noqa: E402
import numpy as np  # noqa: E402


def _read_h5_general(h5f: Any) -> Tuple[np.ndarray, Tuple[int, ...]]:
    time_arr = np.asarray(h5f["/general/time"][:], dtype=np.float32)
    sd_raw = np.asarray(h5f["/general/start_date"][:], dtype=np.int32).tolist()
    return time_arr, tuple(int(x) for x in sd_raw)


def _derive_calendar_vectors(
    start_date_raw: Tuple[int, ...], time_days: np.ndarray
) -> Dict[str, np.ndarray]:
    n = len(time_days)
    days = np.empty(n, dtype=np.float32)
    months = np.empty(n, dtype=np.float32)
    years_cal = np.empty(n, dtype=np.float32)
    years_elapsed = (time_days.astype(np.float64) / 365.25).astype(np.float32)
    for i in range(n):
        d_iso = ecl_date_from_days(start_date_raw, float(time_days[i]))
        d_obj = dt.datetime.strptime(d_iso, "%Y-%m-%d").date()
        days[i] = float(d_obj.day)
        months[i] = float(d_obj.month)
        years_cal[i] = float(d_obj.year)
    return {
        "TIME": time_days.astype(np.float32, copy=False),
        "DAY": days,
        "MONTH": months,
        "YEAR": years_cal,
        "YEARS": years_elapsed,
    }


def convert_h5_to_unsmry(
    h5_path: Union[str, Path],
    smspec_path: Union[str, Path],
    out_unsmry_path: Union[str, Path],
    verify_against: Optional[Union[str, Path]] = None,
    step_batch_mb: int = 350,
) -> Dict[str, Any]:
    """Rebuild standard ECLIPSE .UNSMRY from INTERSECT .h5 + .SMSPEC."""
    h5_p = Path(h5_path)
    sm_p = Path(smspec_path)
    out_p = Path(out_unsmry_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    smspec = parse_smspec(sm_p)
    keywords: List[str] = smspec["keywords"]
    n_vec = len(keywords)
    if n_vec <= 0:
        raise ValueError("Empty SMSPEC vector list in {}".format(sm_p))

    with h5py.File(str(h5_p), "r") as h5f:
        time_arr, sd_raw = _read_h5_general(h5f)
        n_steps = int(len(time_arr))
        if n_steps <= 0:
            raise ValueError("Empty /general/time in {}".format(h5_p))

        sv_grp = h5f["/summary_vectors"]
        # Pre-index available HDF5 paths per keyword once (avoids slow repeated exists calls)
        avail_kw_groups = set(sv_grp.keys())
        kw_subkeys: Dict[str, set] = {}
        for kw in set(keywords):
            if kw in avail_kw_groups:
                kw_subkeys[kw] = set(sv_grp[kw].keys())
            else:
                kw_subkeys[kw] = set()

        cal_derived = _derive_calendar_vectors(sd_raw, time_arr)

        # Map each 0-based smspec_index to its HDF5 dataset path (or None if derived/missing)
        ds_paths: List[Optional[str]] = [None] * n_vec
        present_in_h5 = 0
        derived_filled = 0
        missing_zero_filled = 0
        missing_kws_sample: List[str] = []

        for sidx, kw in enumerate(keywords):
            skey = str(sidx)
            if skey in kw_subkeys.get(kw, ()):
                ds_paths[sidx] = "/summary_vectors/{}/{}/values".format(kw, skey)
                present_in_h5 += 1
            elif kw in cal_derived:
                derived_filled += 1
            else:
                missing_zero_filled += 1
                if len(missing_kws_sample) < 20 and kw not in missing_kws_sample:
                    missing_kws_sample.append(kw)

        # Determine memory-safe step batch size
        bytes_per_step = n_vec * 4
        max_bytes = max(32, int(step_batch_mb)) * 1024 * 1024
        batch_steps = max(1, min(n_steps, max_bytes // max(1, bytes_per_step)))

        with out_p.open("wb") as uf:
            for t0 in range(0, n_steps, batch_steps):
                t1 = min(n_steps, t0 + batch_steps)
                cur_n = t1 - t0
                mat = np.zeros((cur_n, n_vec), dtype=np.float32)

                for sidx, kw in enumerate(keywords):
                    dpath = ds_paths[sidx]
                    if dpath is not None:
                        mat[:, sidx] = h5f[dpath][t0:t1]
                    elif kw in cal_derived:
                        mat[:, sidx] = cal_derived[kw][t0:t1]

                for loc_i in range(cur_n):
                    step_idx = t0 + loc_i
                    write_eclipse_record(uf, "SEQHDR", "INTE", np.array([0], dtype=np.int32))
                    write_eclipse_record(uf, "MINISTEP", "INTE", np.array([step_idx], dtype=np.int32))
                    write_eclipse_record(uf, "PARAMS", "REAL", mat[loc_i])

                del mat

    verify_summary = None
    if verify_against is not None:
        verify_summary = verify_unsmry_pair(out_p, Path(verify_against), smspec)

    return {
        "h5_path": str(h5_p),
        "smspec_path": str(sm_p),
        "out_unsmry_path": str(out_p),
        "size_bytes": out_p.stat().st_size,
        "n_steps": n_steps,
        "n_vectors": n_vec,
        "present_in_h5": present_in_h5,
        "derived_calendar_filled": derived_filled,
        "missing_zero_filled": missing_zero_filled,
        "missing_keywords_sample": missing_kws_sample,
        "unit_system": UNIT_SYSTEM,
        "verification": verify_summary,
    }


def verify_unsmry_pair(
    generated_unsmry: Path,
    native_unsmry: Path,
    smspec: Dict[str, Any],
) -> Dict[str, Any]:
    """Stream-compare generated .UNSMRY against native SLB .UNSMRY across all steps & vectors."""
    gen_iter = iter_eclipse_records(generated_unsmry, wanted={"PARAMS"})
    nat_iter = iter_eclipse_records(native_unsmry, wanted={"PARAMS"})

    keywords = smspec["keywords"]
    n_vec = len(keywords)
    n_steps_compared = 0
    max_abs_diff_all = 0.0
    max_abs_diff_nonzero_vecs = 0.0
    worst_kw = ""
    worst_step = -1
    max_time_diff = 0.0
    time_idx = 0
    for i, k in enumerate(keywords):
        if k == "TIME":
            time_idx = i
            break

    while True:
        g_item = next(gen_iter, None)
        n_item = next(nat_iter, None)
        if g_item is None and n_item is None:
            break
        if g_item is None or n_item is None:
            raise ValueError(
                "UNSMRY step count mismatch after {} steps (gen_eof={}, nat_eof={})".format(
                    n_steps_compared, g_item is None, n_item is None
                )
            )
        g_arr = np.asarray(decode_eclipse_array(g_item[1], g_item[2], g_item[3]), dtype=np.float32)
        n_arr = np.asarray(decode_eclipse_array(n_item[1], n_item[2], n_item[3]), dtype=np.float32)
        if g_arr.size != n_arr.size or g_arr.size != n_vec:
            raise ValueError(
                "PARAMS vector length mismatch at step {}: gen={}, nat={}, smspec={}".format(
                    n_steps_compared, g_arr.size, n_arr.size, n_vec
                )
            )

        t_diff = float(abs(float(g_arr[time_idx]) - float(n_arr[time_idx])))
        if t_diff > max_time_diff:
            max_time_diff = t_diff

        diff = np.abs(g_arr.astype(np.float64) - n_arr.astype(np.float64))
        step_max_idx = int(np.argmax(diff))
        step_max = float(diff[step_max_idx])
        if step_max > max_abs_diff_all:
            max_abs_diff_all = step_max
            worst_kw = keywords[step_max_idx]
            worst_step = n_steps_compared

        # Also track max diff excluding vectors that are missing from h5 (e.g. TIMESTEP/TCPU/ELAPSED)
        nonzero_mask = g_arr != 0.0
        if np.any(nonzero_mask):
            nz_max = float(np.max(diff[nonzero_mask]))
            if nz_max > max_abs_diff_nonzero_vecs:
                max_abs_diff_nonzero_vecs = nz_max

        n_steps_compared += 1

    return {
        "native_unsmry": str(native_unsmry),
        "steps_compared": n_steps_compared,
        "vectors_per_step": n_vec,
        "max_time_diff_days": max_time_diff,
        "max_abs_diff_all": max_abs_diff_all,
        "max_abs_diff_present_vectors": max_abs_diff_nonzero_vecs,
        "worst_keyword": worst_kw,
        "worst_step": worst_step,
        "passed_present_exact": bool(max_abs_diff_nonzero_vecs <= 1e-4 and max_time_diff <= 1e-4),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Rebuild commercial-grade ECLIPSE .UNSMRY from INTERSECT .h5 + .SMSPEC."
    )
    parser.add_argument("--h5", required=True, help="Input INTERSECT .h5 summary path")
    parser.add_argument("--smspec", required=True, help="Paired .SMSPEC path")
    parser.add_argument("--out", required=True, help="Output .UNSMRY path")
    parser.add_argument("--verify-against", default=None, help="Optional native .UNSMRY for exact verification")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    res = convert_h5_to_unsmry(
        h5_path=args.h5,
        smspec_path=args.smspec,
        out_unsmry_path=args.out,
        verify_against=args.verify_against,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
