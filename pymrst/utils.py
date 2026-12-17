"""Core array, run-length, range-expansion, and index-conversion helpers.

Ports ``core/utils/{rldecode,rlencode,mcolon}.m`` along with vectorized
``accumarray`` and 0-based <-> 1-based oracle index conversions.
"""

from __future__ import annotations

from typing import Any, Optional, Tuple, Union

import numpy as np

ArrayLike = Any


def rldecode(a: ArrayLike, n: Union[int, ArrayLike], axis: int = 0) -> np.ndarray:
    """Decompress run-length encoded array ``a`` along ``axis``.

    Parameters
    ----------
    a:
        Input array (scalars are promoted to 1D).
    n:
        Scalar repeat count or 1D sequence of non-negative repeat counts with
        length ``a.shape[axis]``.
    axis:
        Axis along which entries are repeated (0-based, default 0).
    """
    arr = np.asarray(a)
    if arr.ndim == 0:
        arr = arr.reshape(1)

    norm_axis = axis if axis >= 0 else axis + arr.ndim
    if norm_axis < 0 or norm_axis >= arr.ndim:
        raise ValueError(f"axis {axis} out of bounds for array with {arr.ndim} dims")

    counts = np.asarray(n)
    if counts.size == 1:
        val = int(counts.item())
        if val < 0:
            raise ValueError("All repeat counts should be non-negative.")
        counts_1d = np.full(arr.shape[norm_axis], val, dtype=np.intp)
    else:
        counts_1d = counts.ravel()
        if counts_1d.size != arr.shape[norm_axis]:
            raise ValueError(
                f"Expected {arr.shape[norm_axis]} repeat counts along axis "
                f"{axis}, got {counts_1d.size}."
            )
        if np.any(counts_1d < 0):
            raise ValueError("All repeat counts should be non-negative.")
        counts_1d = counts_1d.astype(np.intp, copy=False)

    return np.repeat(arr, counts_1d, axis=norm_axis)


def rlencode(a: ArrayLike, axis: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    """Compute run-length encoding of ``a`` along ``axis``.

    Consecutive ``NaN`` values in floating-point arrays are treated as equal,
    matching ``rlencode.m``.
    """
    arr = np.asarray(a)
    if arr.ndim == 0:
        arr = arr.reshape(1)

    norm_axis = axis if axis >= 0 else axis + arr.ndim
    if norm_axis < 0 or norm_axis >= arr.ndim:
        raise ValueError(f"axis {axis} out of bounds for array with {arr.ndim} dims")

    m = arr.shape[norm_axis]
    if m == 0:
        return arr.copy(), np.zeros(0, dtype=np.intp)

    moved = np.moveaxis(arr, norm_axis, 0)
    flat = moved.reshape(m, -1)

    if m == 1:
        return arr.copy(), np.array([1], dtype=np.intp)

    top = flat[:-1]
    bot = flat[1:]
    if np.issubdtype(flat.dtype, np.floating):
        diff_mask = (top != bot) & ~(np.isnan(top) & np.isnan(bot))
    else:
        diff_mask = top != bot

    change_idx = np.flatnonzero(np.any(diff_mask, axis=1))
    end_idx = np.concatenate((change_idx, np.array([m - 1], dtype=np.intp)))
    counts = np.diff(np.concatenate((np.array([-1], dtype=np.intp), end_idx)))

    encoded_moved = moved[end_idx]
    encoded = np.moveaxis(encoded_moved, 0, norm_axis)
    return encoded, counts.astype(np.intp, copy=False)


def _is_integer_like(arr: np.ndarray) -> bool:
    """Return True if ``arr`` has an integer (non-boolean) dtype."""
    return np.issubdtype(arr.dtype, np.integer)


def mcolon(
    lo: ArrayLike,
    hi: ArrayLike,
    s: Optional[ArrayLike] = None,
) -> np.ndarray:
    """Construct concatenated consecutive ranges ``[lo[0]:hi[0], lo[1]:hi[1], ...]``.

    Unlike MATLAB's ``colon`` where upper bounds are inclusive and arrays are
    always ``double``, ``mcolon`` here also keeps endpoints **inclusive** to
    match MRST's ``mcolon(lo, hi)``, while returning ``np.intp`` when all
    inputs have integer dtype (so the result can directly index NumPy arrays)
    and ``np.float64`` otherwise.
    """
    lo_arr = np.asarray(lo).ravel()
    hi_arr = np.asarray(hi).ravel()
    s_arr = None if s is None else np.asarray(s).ravel()

    int_mode = _is_integer_like(lo_arr) and _is_integer_like(hi_arr) and (
        s_arr is None or _is_integer_like(s_arr)
    )
    out_dtype = np.intp if int_mode else np.float64

    if lo_arr.size == 1 and hi_arr.size != 1:
        lo_arr = np.broadcast_to(lo_arr, hi_arr.shape)
    elif hi_arr.size == 1 and lo_arr.size != 1:
        hi_arr = np.broadcast_to(hi_arr, lo_arr.shape)

    if lo_arr.size != hi_arr.size:
        raise ValueError("lo and hi must have the same number of elements.")
    if lo_arr.size == 0:
        return np.empty(0, dtype=out_dtype)

    lo_f = lo_arr.astype(np.float64, copy=False)
    hi_f = hi_arr.astype(np.float64, copy=False)

    if s_arr is None:
        mask = hi_f >= lo_f
        if not np.any(mask):
            return np.empty(0, dtype=out_dtype)

        lo_v = lo_f[mask]
        hi_v = hi_f[mask]
        d = np.floor(hi_v - lo_v).astype(np.intp) + 1
        n = int(np.sum(d))

        x = np.ones(n, dtype=np.float64)
        x[0] = lo_v[0]
        if lo_v.size > 1:
            starts = np.cumsum(d[:-1])
            ends = lo_v[:-1] + (d[:-1] - 1)
            x[starts] = lo_v[1:] - ends
        res = np.cumsum(x)
        return res.astype(np.intp) if int_mode else res

    if s_arr.size == 1 and lo_f.size != 1:
        s_arr = np.broadcast_to(s_arr, lo_f.shape)
    elif s_arr.size != lo_f.size:
        raise ValueError("s must be scalar or have the same length as lo and hi.")

    s_f = s_arr.astype(np.float64, copy=False)
    mask = ((hi_f >= lo_f) & (s_f > 0)) | ((hi_f <= lo_f) & (s_f < 0))
    if not np.any(mask):
        return np.empty(0, dtype=out_dtype)

    lo_v = lo_f[mask]
    hi_v = hi_f[mask]
    s_v = s_f[mask]

    eps = np.finfo(np.float64).eps
    e = (1.0 - 2.0 * (hi_v < lo_v)) * eps
    steps = np.trunc((e + hi_v - lo_v) / s_v).astype(np.intp)
    d = steps + 1
    n = int(np.sum(d))

    m = lo_v.size
    ind = np.cumsum(d[:-1]) if m > 1 else np.empty(0, dtype=np.intp)

    lo_exp = np.zeros(n, dtype=np.float64)
    lo_exp[0] = lo_v[0]
    if m > 1:
        lo_exp[ind] = lo_v[1:] - lo_v[:-1]
    lo_exp = np.cumsum(lo_exp)

    s_exp = np.zeros(n, dtype=np.float64)
    s_exp[0] = s_v[0]
    if m > 1:
        s_exp[ind] = s_v[1:] - s_v[:-1]
    s_exp = np.cumsum(s_exp)

    offsets = np.ones(n, dtype=np.float64)
    offsets[0] = 0.0
    if m > 1:
        offsets[ind] = -steps[:-1]
    res = np.cumsum(offsets) * s_exp + lo_exp
    return res.astype(np.intp) if int_mode else res


def accumarray(
    indices: ArrayLike,
    values: Union[float, int, ArrayLike] = 1.0,
    size: Optional[int] = None,
) -> np.ndarray:
    """Vectorized 1D sum accumulation over 0-based ``indices``.

    Parameters
    ----------
    indices:
        1D non-negative integer bin indices (0-based).
    values:
        Scalar or 1D array of weights matching ``len(indices)``.
    size:
        Optional fixed output length. Defaults to ``max(indices) + 1`` (or 0
        when ``indices`` is empty).
    """
    idx = np.asarray(indices, dtype=np.intp).ravel()
    if idx.size > 0 and np.any(idx < 0):
        raise ValueError("accumarray indices must be non-negative (0-based).")

    out_len = int(size) if size is not None else (int(idx.max()) + 1 if idx.size else 0)
    if out_len < 0:
        raise ValueError("size must be non-negative.")

    if idx.size == 0:
        val_arr = np.asarray(values)
        dtype = np.float64 if val_arr.ndim == 0 else np.result_type(val_arr.dtype, np.float64)
        return np.zeros(out_len, dtype=dtype)

    if np.ndim(values) == 0:
        weights = np.full(idx.size, float(values), dtype=np.float64)
    else:
        weights = np.asarray(values, dtype=np.float64).ravel()
        if weights.size != idx.size:
            raise ValueError(
                f"values length ({weights.size}) must match indices length ({idx.size})."
            )

    out = np.bincount(idx, weights=weights, minlength=out_len)
    if size is not None and out.size > out_len:
        raise ValueError("indices contain values >= size.")
    return out


def matlab_to_py_index(idx: ArrayLike, sentinel_zero: bool = False) -> np.ndarray:
    """Convert 1-based MATLAB indices to 0-based Python indices.

    When ``sentinel_zero=True``, entries equal to ``0`` (e.g., MRST exterior
    boundary neighbors) map to ``-1`` (same as subtracting 1 across the array).
    When ``sentinel_zero=False``, any non-positive entry raises ``ValueError``.
    """
    arr = np.asarray(idx, dtype=np.intp)
    if not sentinel_zero and np.any(arr <= 0):
        raise ValueError("1-based MATLAB indices must be >= 1 when sentinel_zero=False.")
    if sentinel_zero and np.any(arr < 0):
        raise ValueError("MATLAB indices with zero boundary sentinel must be >= 0.")
    return arr - 1


def py_to_matlab_index(idx: ArrayLike, sentinel_neg_one: bool = False) -> np.ndarray:
    """Convert 0-based Python indices to 1-based MATLAB indices.

    When ``sentinel_neg_one=True``, entries equal to ``-1`` (exterior boundary)
    map back to ``0``. When ``sentinel_neg_one=False``, negative entries raise
    ``ValueError``.
    """
    arr = np.asarray(idx, dtype=np.intp)
    if not sentinel_neg_one and np.any(arr < 0):
        raise ValueError("0-based Python indices must be >= 0 when sentinel_neg_one=False.")
    if sentinel_neg_one and np.any(arr < -1):
        raise ValueError("Python indices with -1 boundary sentinel must be >= -1.")
    return arr + 1


__all__ = [
    "rldecode",
    "rlencode",
    "mcolon",
    "accumarray",
    "matlab_to_py_index",
    "py_to_matlab_index",
]
