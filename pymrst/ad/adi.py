"""Forward-mode sparse Automatic Differentiation (ADI) engine.

Ports ``core/utils/ADI.m`` and ``core/utils/initVariablesADI.m`` from MRST-2026a
using NumPy 1D value arrays and SciPy CSC sparse Jacobian block lists.
"""

from __future__ import annotations

from typing import Any, List, Sequence, Tuple, Union

import numpy as np
from scipy.sparse import bmat, coo_matrix, csc_matrix, diags, eye, issparse, vstack

ArrayLike = Any


def is_ad(x: Any) -> bool:
    """Return True if ``x`` is an ``ADI`` instance."""
    return isinstance(x, ADI)


def value(x: Any) -> np.ndarray:
    """Extract numeric 1D float64 values from an ``ADI`` or array-like object."""
    if isinstance(x, ADI):
        return x.val
    arr = np.asarray(x, dtype=np.float64)
    return arr.ravel() if arr.ndim > 0 else arr.reshape(1)


def _to_1d_float(x: Any) -> np.ndarray:
    """Convert scalar or array-like to a 1D float64 vector."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim == 0:
        return arr.reshape(1)
    return arr.ravel()


def _lmult_diag(diag_vec: np.ndarray, jac_list: Sequence[csc_matrix]) -> List[csc_matrix]:
    """Left-multiply each Jacobian block by ``diag(diag_vec)``."""
    d = _to_1d_float(diag_vec)
    if d.size == 1:
        scale = float(d[0])
        if scale == 0.0:
            return [csc_matrix(J.shape, dtype=np.float64) for J in jac_list]
        return [(scale * J).tocsc() for J in jac_list]
    D = diags(d, offsets=0, shape=(d.size, d.size), format="csc", dtype=np.float64)
    return [(D @ J).tocsc() for J in jac_list]


def _broadcast_ad(a: "ADI", n: int) -> "ADI":
    """Broadcast a length-1 ``ADI`` to length ``n``."""
    if a.val.size == n:
        return a
    if a.val.size != 1:
        raise ValueError(f"Cannot broadcast ADI of length {a.val.size} to {n}.")
    new_val = np.full(n, float(a.val[0]), dtype=np.float64)
    idx = np.zeros(n, dtype=np.intp)
    new_jac = [J.tocsr()[idx, :].tocsc() for J in a.jac]
    return ADI(new_val, new_jac)


def _broadcast_pair(a: "ADI", b: Any) -> Tuple["ADI", Any]:
    """Align lengths between an ``ADI`` and another ``ADI`` or numeric array."""
    if isinstance(b, ADI):
        na, nb = a.val.size, b.val.size
        if na == nb:
            return a, b
        if na == 1:
            return _broadcast_ad(a, nb), b
        if nb == 1:
            return a, _broadcast_ad(b, na)
        raise ValueError(f"Incompatible ADI lengths {na} and {nb}.")

    b_arr = _to_1d_float(b)
    na, nb = a.val.size, b_arr.size
    if na == nb:
        return a, b_arr
    if nb == 1:
        return a, np.full(na, float(b_arr[0]), dtype=np.float64)
    if na == 1:
        return _broadcast_ad(a, nb), b_arr
    raise ValueError(f"Incompatible lengths {na} (ADI) and {nb} (numeric).")


class ADI:
    """Automatic differentiation scalar/vector variable with block sparse Jacobians."""

    # Ensure ``ndarray <op> ADI`` always delegates to ``ADI.__r*__``.
    __array_ufunc__ = None

    def __init__(self, val: ArrayLike, jac: Sequence[Any]) -> None:
        self.val: np.ndarray = _to_1d_float(val).copy()
        n = int(self.val.size)
        self.jac: List[csc_matrix] = []
        for J in jac:
            if issparse(J):
                Jm = J.tocsc().astype(np.float64, copy=False)
            else:
                Jm = csc_matrix(np.asarray(J, dtype=np.float64))
            if Jm.shape[0] != n:
                raise ValueError(
                    f"Jacobian row count ({Jm.shape[0]}) must match val length ({n})."
                )
            self.jac.append(Jm)

    def __len__(self) -> int:
        return int(self.val.size)

    @property
    def shape(self) -> Tuple[int, ...]:
        return self.val.shape

    @property
    def num_blocks(self) -> int:
        return len(self.jac)

    def copy(self) -> "ADI":
        """Return a deep copy of value and Jacobian blocks."""
        return ADI(self.val.copy(), [J.copy() for J in self.jac])

    def __pos__(self) -> "ADI":
        return self.copy()

    def __neg__(self) -> "ADI":
        return ADI(-self.val, [(-J).tocsc() for J in self.jac])

    def __add__(self, other: Any) -> "ADI":
        a, b = _broadcast_pair(self, other)
        if isinstance(b, ADI):
            if a.num_blocks != b.num_blocks:
                raise ValueError("ADI operands have different Jacobian block counts.")
            return ADI(a.val + b.val, [(Ja + Jb).tocsc() for Ja, Jb in zip(a.jac, b.jac)])
        return ADI(a.val + b, [J.copy() for J in a.jac])

    def __radd__(self, other: Any) -> "ADI":
        return self.__add__(other)

    def __sub__(self, other: Any) -> "ADI":
        a, b = _broadcast_pair(self, other)
        if isinstance(b, ADI):
            if a.num_blocks != b.num_blocks:
                raise ValueError("ADI operands have different Jacobian block counts.")
            return ADI(a.val - b.val, [(Ja - Jb).tocsc() for Ja, Jb in zip(a.jac, b.jac)])
        return ADI(a.val - b, [J.copy() for J in a.jac])

    def __rsub__(self, other: Any) -> "ADI":
        a, b = _broadcast_pair(self, other)
        return ADI(b - a.val, [(-J).tocsc() for J in a.jac])

    def __mul__(self, other: Any) -> "ADI":
        a, b = _broadcast_pair(self, other)
        if isinstance(b, ADI):
            if a.num_blocks != b.num_blocks:
                raise ValueError("ADI operands have different Jacobian block counts.")
            ja = _lmult_diag(b.val, a.jac)
            jb = _lmult_diag(a.val, b.jac)
            return ADI(a.val * b.val, [(x + y).tocsc() for x, y in zip(ja, jb)])
        return ADI(a.val * b, _lmult_diag(b, a.jac))

    def __rmul__(self, other: Any) -> "ADI":
        return self.__mul__(other)

    def __truediv__(self, other: Any) -> "ADI":
        a, b = _broadcast_pair(self, other)
        if isinstance(b, ADI):
            if a.num_blocks != b.num_blocks:
                raise ValueError("ADI operands have different Jacobian block counts.")
            inv_b = 1.0 / b.val
            ja = _lmult_diag(inv_b, a.jac)
            jb = _lmult_diag(-a.val * (inv_b ** 2), b.jac)
            return ADI(a.val * inv_b, [(x + y).tocsc() for x, y in zip(ja, jb)])
        inv_b = 1.0 / b
        return ADI(a.val * inv_b, _lmult_diag(inv_b, a.jac))

    def __rtruediv__(self, other: Any) -> "ADI":
        a, b = _broadcast_pair(self, other)
        inv_a = 1.0 / a.val
        return ADI(b * inv_a, _lmult_diag(-b * (inv_a ** 2), a.jac))

    def __pow__(self, other: Any) -> "ADI":
        a, b = _broadcast_pair(self, other)
        if isinstance(b, ADI):
            val = np.power(a.val, b.val)
            d_da = b.val * np.power(a.val, b.val - 1.0)
            d_db = val * np.log(np.maximum(a.val, 1e-300))
            ja = _lmult_diag(d_da, a.jac)
            jb = _lmult_diag(d_db, b.jac)
            return ADI(val, [(x + y).tocsc() for x, y in zip(ja, jb)])

        val = np.power(a.val, b)
        with np.errstate(divide="ignore", invalid="ignore"):
            d_da = np.where(b == 0.0, 0.0, b * np.power(a.val, b - 1.0))
        return ADI(val, _lmult_diag(d_da, a.jac))

    def __rpow__(self, other: Any) -> "ADI":
        a, b = _broadcast_pair(self, other)
        val = np.power(b, a.val)
        d_da = val * np.log(np.maximum(b, 1e-300))
        return ADI(val, _lmult_diag(d_da, a.jac))

    def _resolve_index(self, idx: Any) -> np.ndarray:
        """Convert slice/int/bool/int-array index into 1D 0-based ``np.intp`` array."""
        n = int(self.val.size)
        if isinstance(idx, (int, np.integer)):
            pos = int(idx)
            if pos < 0:
                pos += n
            return np.array([pos], dtype=np.intp)
        if isinstance(idx, slice):
            return np.arange(*idx.indices(n), dtype=np.intp)
        arr = np.asarray(idx)
        if arr.dtype == np.bool_:
            return np.flatnonzero(arr.ravel())
        return arr.astype(np.intp).ravel()

    def __getitem__(self, idx: Any) -> "ADI":
        idx_arr = self._resolve_index(idx)
        new_val = self.val[idx_arr]
        new_jac = [J.tocsr()[idx_arr, :].tocsc() for J in self.jac]
        return ADI(new_val, new_jac)

    def set_subset(self, idx: Any, other: Any) -> "ADI":
        """Return a new ``ADI`` with entries at ``idx`` replaced by ``other``."""
        idx_arr = self._resolve_index(idx)
        n = int(self.val.size)
        m = int(idx_arr.size)

        keep = np.ones(n, dtype=np.float64)
        keep[idx_arr] = 0.0
        D_keep = diags(keep, offsets=0, shape=(n, n), format="csc", dtype=np.float64)

        new_val = self.val.copy()
        if isinstance(other, ADI):
            other_b = _broadcast_ad(other, m) if (other.val.size == 1 and m != 1) else other
            new_val[idx_arr] = other_b.val
            S_put = coo_matrix(
                (np.ones(m, dtype=np.float64), (idx_arr, np.arange(m, dtype=np.intp))),
                shape=(n, m),
                dtype=np.float64,
            ).tocsc()
            new_jac = [
                (D_keep @ Ja + S_put @ Jb).tocsc()
                for Ja, Jb in zip(self.jac, other_b.jac)
            ]
            return ADI(new_val, new_jac)

        o_arr = _to_1d_float(other)
        new_val[idx_arr] = o_arr[0] if o_arr.size == 1 else o_arr
        new_jac = [(D_keep @ Ja).tocsc() for Ja in self.jac]
        return ADI(new_val, new_jac)

    def add_at(self, idx: Any, other: Any) -> "ADI":
        """Return a new ``ADI`` with ``other`` scatter-added at positions ``idx``."""
        idx_arr = self._resolve_index(idx)
        n = int(self.val.size)
        m = int(idx_arr.size)
        if m == 0:
            return self.copy()

        new_val = self.val.copy()
        if isinstance(other, ADI):
            other_b = _broadcast_ad(other, m) if (other.val.size == 1 and m != 1) else other
            np.add.at(new_val, idx_arr, other_b.val)
            S_put = coo_matrix(
                (np.ones(m, dtype=np.float64), (idx_arr, np.arange(m, dtype=np.intp))),
                shape=(n, m),
                dtype=np.float64,
            ).tocsc()
            new_jac = [
                (Ja + S_put @ Jb).tocsc() for Ja, Jb in zip(self.jac, other_b.jac)
            ]
            return ADI(new_val, new_jac)

        o_arr = _to_1d_float(other)
        np.add.at(new_val, idx_arr, o_arr[0] if o_arr.size == 1 else o_arr)
        return ADI(new_val, [J.copy() for J in self.jac])

    def sum(self) -> "ADI":
        """Sum all elements into a length-1 ``ADI``."""
        n = int(self.val.size)
        ones_row = csc_matrix(np.ones((1, n), dtype=np.float64))
        return ADI(
            np.array([float(np.sum(self.val))], dtype=np.float64),
            [(ones_row @ J).tocsc() for J in self.jac],
        )


def init_variables_adi(*variables: ArrayLike) -> Tuple[ADI, ...]:
    """Instantiate independent primary variables as ``ADI`` objects."""
    vecs = [_to_1d_float(v) for v in variables]
    sizes = [int(v.size) for v in vecs]
    n_vars = len(vecs)
    out: List[ADI] = []
    for i in range(n_vars):
        nrows = sizes[i]
        jac: List[csc_matrix] = []
        for j in range(n_vars):
            if i == j:
                jac.append(eye(nrows, format="csc", dtype=np.float64))
            else:
                jac.append(csc_matrix((nrows, sizes[j]), dtype=np.float64))
        out.append(ADI(vecs[i], jac))
    return tuple(out)


def double2adi(val: ArrayLike, sample: ADI) -> ADI:
    """Wrap numeric values as a constant ``ADI`` matching ``sample``'s Jacobian blocks."""
    v = _to_1d_float(val)
    nrows = int(v.size)
    jac = [csc_matrix((nrows, J.shape[1]), dtype=np.float64) for J in sample.jac]
    return ADI(v, jac)


def mat_mul_ad(mat: Any, x: Any) -> Any:
    """Left-multiply numeric vector or ``ADI`` ``x`` by sparse/dense matrix ``mat``."""
    if isinstance(x, ADI):
        return ADI(mat @ x.val, [(mat @ J).tocsc() for J in x.jac])
    return mat @ _to_1d_float(x)


def ad_exp(x: Any) -> Any:
    """Elementwise exponential supporting ``ADI`` and numeric arrays."""
    if isinstance(x, ADI):
        val = np.exp(x.val)
        return ADI(val, _lmult_diag(val, x.jac))
    return np.exp(x)


def ad_log(x: Any) -> Any:
    """Elementwise natural logarithm supporting ``ADI`` and numeric arrays."""
    if isinstance(x, ADI):
        return ADI(np.log(x.val), _lmult_diag(1.0 / x.val, x.jac))
    return np.log(x)


def ad_sqrt(x: Any) -> Any:
    """Elementwise square root supporting ``ADI`` and numeric arrays."""
    if isinstance(x, ADI):
        val = np.sqrt(x.val)
        return ADI(val, _lmult_diag(0.5 / val, x.jac))
    return np.sqrt(x)


def ad_maximum(a: Any, b: Any) -> Any:
    """Elementwise differentiable maximum of ``a`` and ``b``."""
    if not isinstance(a, ADI) and not isinstance(b, ADI):
        return np.maximum(a, b)
    if isinstance(a, ADI):
        a_b, b_b = _broadcast_pair(a, b)
        b_ad = b_b if isinstance(b_b, ADI) else double2adi(b_b, a_b)
        a_ad = a_b
    else:
        b_ad, a_b = _broadcast_pair(b, a)
        a_ad = double2adi(a_b, b_ad)

    mask = a_ad.val >= b_ad.val
    val = np.where(mask, a_ad.val, b_ad.val)
    n = int(val.size)
    Da = diags(mask.astype(np.float64), offsets=0, shape=(n, n), format="csc")
    Db = diags((~mask).astype(np.float64), offsets=0, shape=(n, n), format="csc")
    jac = [(Da @ Ja + Db @ Jb).tocsc() for Ja, Jb in zip(a_ad.jac, b_ad.jac)]
    return ADI(val, jac)


def ad_minimum(a: Any, b: Any) -> Any:
    """Elementwise differentiable minimum of ``a`` and ``b``."""
    if not isinstance(a, ADI) and not isinstance(b, ADI):
        return np.minimum(a, b)
    return -ad_maximum(-a, -b)


def ad_clip(x: Any, lo: float, hi: float) -> Any:
    """Elementwise differentiable clipping to ``[lo, hi]``."""
    if isinstance(x, ADI):
        in_range = (x.val >= lo) & (x.val <= hi)
        val = np.clip(x.val, lo, hi)
        return ADI(val, _lmult_diag(in_range.astype(np.float64), x.jac))
    return np.clip(x, lo, hi)


def ad_concatenate(items: Sequence[Any]) -> Any:
    """Vertically concatenate a sequence of ``ADI`` and/or numeric 1D arrays."""
    ad_items = [it for it in items if isinstance(it, ADI)]
    if not ad_items:
        return np.concatenate([_to_1d_float(it) for it in items])

    sample = ad_items[0]
    norm_items = [it if isinstance(it, ADI) else double2adi(it, sample) for it in items]
    val = np.concatenate([it.val for it in norm_items])
    n_blocks = sample.num_blocks
    jac = [
        vstack([it.jac[k] for it in norm_items], format="csc")
        for k in range(n_blocks)
    ]
    return ADI(val, jac)


def combine_equations(eqs: Sequence[Any]) -> Tuple[np.ndarray, csc_matrix]:
    """Assemble residual vector ``r`` and full sparse CSC Jacobian ``J``."""
    vals = [value(eq) for eq in eqs]
    r = np.concatenate(vals) if vals else np.empty(0, dtype=np.float64)

    ad_eqs = [eq for eq in eqs if isinstance(eq, ADI)]
    if not ad_eqs:
        return r, csc_matrix((r.size, r.size), dtype=np.float64)

    sample = ad_eqs[0]
    col_sizes = [J.shape[1] for J in sample.jac]
    grid = []
    for eq, v in zip(eqs, vals):
        if isinstance(eq, ADI):
            grid.append(eq.jac)
        else:
            nrows = int(v.size)
            grid.append([csc_matrix((nrows, nc), dtype=np.float64) for nc in col_sizes])

    J = bmat(grid, format="csc", dtype=np.float64)
    return r, J


def _prepare_table(xp: ArrayLike, fp: ArrayLike) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Validate and sort 1D lookup table ``(xp, fp)`` in ascending ``xp`` order."""
    x_arr = np.asarray(xp, dtype=np.float64).ravel()
    f_arr = np.asarray(fp, dtype=np.float64).ravel()
    if x_arr.size < 2 or x_arr.size != f_arr.size:
        raise ValueError("Lookup table requires xp and fp of equal length >= 2.")
    dx = np.diff(x_arr)
    if np.all(dx < 0.0):
        x_arr = x_arr[::-1]
        f_arr = f_arr[::-1]
        dx = np.diff(x_arr)
    if not np.all(dx > 0.0):
        raise ValueError("Table abscissa xp must be strictly monotonic.")
    slopes = np.diff(f_arr) / dx
    return x_arr, f_arr, slopes


def interp_table(xp: ArrayLike, fp: ArrayLike, x: Any) -> Any:
    """Piecewise-linear table interpolation with linear endpoint extrapolation."""
    x_arr, f_arr, slopes = _prepare_table(xp, fp)
    raw = value(x)
    xi = np.asarray(raw, dtype=np.float64).ravel()
    idx = np.searchsorted(x_arr, xi, side="right")
    seg = np.clip(idx - 1, 0, x_arr.size - 2)
    out = f_arr[seg] + slopes[seg] * (xi - x_arr[seg])
    if np.ndim(x) == 0 and not isinstance(x, ADI):
        return float(out[0])
    return out


def dinterp_table(xp: ArrayLike, fp: ArrayLike, x: Any) -> Any:
    """Piecewise-constant derivative matching MRST ``dinterpq1``."""
    x_arr, _, slopes = _prepare_table(xp, fp)
    ext_slopes = np.concatenate((slopes[:1], slopes, slopes[-1:]))
    xi = np.asarray(value(x), dtype=np.float64).ravel()
    idx = np.searchsorted(x_arr, xi, side="right")
    out = ext_slopes[idx]
    if np.ndim(x) == 0 and not isinstance(x, ADI):
        return float(out[0])
    return out


def ad_interp1d(xp: ArrayLike, fp: ArrayLike, x: Any) -> Any:
    """Differentiable 1D piecewise-linear table interpolation supporting ``ADI``."""
    if isinstance(x, ADI):
        val = interp_table(xp, fp, x.val)
        dy = dinterp_table(xp, fp, x.val)
        return ADI(val, _lmult_diag(dy, x.jac))
    return interp_table(xp, fp, x)


__all__ = [
    "ADI",
    "is_ad",
    "value",
    "init_variables_adi",
    "double2adi",
    "mat_mul_ad",
    "ad_exp",
    "ad_log",
    "ad_sqrt",
    "ad_maximum",
    "ad_minimum",
    "ad_clip",
    "ad_concatenate",
    "combine_equations",
    "interp_table",
    "dinterp_table",
    "ad_interp1d",
]
