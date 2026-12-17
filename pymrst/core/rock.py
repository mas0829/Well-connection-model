"""Rock property containers, permeability tensor expansion, and pore volumes.

Ports ``core/params/rock/{makeRock,permTensor,poreVolume}.m`` from MRST-2026a.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np

from pymrst.core.grid import Grid

ArrayLike = Any


@dataclass
class Rock:
    """Rock properties for each active grid cell.

    Attributes
    ----------
    perm:
        Permeability array of shape ``(nc, nk)`` in SI units [m^2], where
        ``nk`` is ``1`` in 1D, ``1/2/3`` in 2D, and ``1/3/6`` in 3D.
    poro:
        Porosity vector of shape ``(nc,)``.
    ntg:
        Optional net-to-gross ratio vector of shape ``(nc,)``.
    cr:
        Optional rock compressibility from ``PROPS.ROCK``.
    pref:
        Optional reference pressure from ``PROPS.ROCK``.
    multipliers:
        Optional dictionary of directional transmissibility multipliers.
    """

    perm: np.ndarray
    poro: np.ndarray
    ntg: Optional[np.ndarray] = None
    cr: Optional[np.ndarray] = None
    pref: Optional[np.ndarray] = None
    multipliers: Optional[Dict[str, np.ndarray]] = None


def _expand_scalar_field(vals: ArrayLike, nc: int, name: str) -> np.ndarray:
    """Expand a scalar or per-cell 1-column field into shape ``(nc,)``."""
    arr = np.asarray(vals, dtype=np.float64)
    if arr.ndim == 0:
        return np.full(nc, float(arr), dtype=np.float64)
    if arr.ndim == 1:
        if arr.size == 1:
            return np.full(nc, float(arr[0]), dtype=np.float64)
        if arr.size == nc:
            return arr.astype(np.float64, copy=True)
        raise ValueError(
            f"Supplied values for {name} must be either one value per active cell "
            f"({nc}) or one value for all cells, got length {arr.size}."
        )
    if arr.ndim == 2:
        if arr.shape[1] != 1:
            raise ValueError(f"{name} must be single column, got shape {arr.shape}.")
        if arr.shape[0] == 1:
            return np.full(nc, float(arr[0, 0]), dtype=np.float64)
        if arr.shape[0] == nc:
            return arr[:, 0].astype(np.float64, copy=True)
        raise ValueError(
            f"Supplied values for {name} must have 1 or {nc} rows, got {arr.shape[0]}."
        )
    raise ValueError(f"{name} must be scalar, 1D, or 2D single-column, got {arr.ndim}D.")


def _expand_perm(perm: ArrayLike, nc: int, griddim: int) -> np.ndarray:
    """Expand permeability input into a validated ``(nc, nk)`` float64 array."""
    if griddim == 1:
        valid_nk = (1,)
    elif griddim == 2:
        valid_nk = (1, 2, 3)
    elif griddim == 3:
        valid_nk = (1, 3, 6)
    else:
        raise ValueError(f"Unsupported grid dimension {griddim}.")

    arr = np.asarray(perm, dtype=np.float64)
    if arr.ndim > 2:
        raise ValueError(
            f"Permeability array has {arr.ndim} dimensions; flatten with order='F' "
            "to shape (nc, nk) before calling make_rock."
        )

    if arr.ndim == 0:
        return np.full((nc, 1), float(arr), dtype=np.float64)

    if arr.ndim == 2:
        rows, nk = arr.shape
        if nk not in valid_nk:
            raise ValueError(
                f"Permeability must have {valid_nk} columns in {griddim}D, got {nk}."
            )
        if rows == 1:
            return np.tile(arr, (nc, 1))
        if rows == nc:
            return arr.astype(np.float64, copy=True)
        raise ValueError(
            f"Permeability must have 1 or {nc} rows, got {rows}."
        )

    # 1D input: scalar, uniform anisotropic tensor [k1, ...], or heterogeneous isotropic
    length = arr.size
    if length == 1:
        return np.full((nc, 1), float(arr[0]), dtype=np.float64)
    if length in valid_nk:
        # Matches MATLAB row-vector convention; pass shape (nc, 1) for heterogeneous
        # isotropic permeability when nc happens to equal 2, 3, or 6.
        return np.tile(arr.reshape(1, length), (nc, 1))
    if length == nc:
        return arr.reshape(nc, 1).astype(np.float64, copy=True)

    raise ValueError(
        f"1D permeability of length {length} does not match valid tensor components "
        f"{valid_nk} or cell count {nc}."
    )


def make_rock(
    G: Grid,
    perm: ArrayLike,
    poro: ArrayLike,
    *,
    ntg: Optional[ArrayLike] = None,
) -> Rock:
    """Create a ``Rock`` property container for grid ``G``.

    Parameters
    ----------
    G:
        Grid structure.
    perm:
        Permeability in SI units [m^2]. Accepts scalar, 1D tensor components
        ``[kx, ky[, kz]]`` (or full symmetric ``[kxx, kxy, kyy]`` /
        ``[kxx, kxy, kxz, kyy, kyz, kzz]``), 1D per-cell isotropic vector of
        length ``nc`` (pass shape ``(nc, 1)`` if ``nc`` coincides with ``2/3/6``),
        or 2D array of shape ``(nc, nk)``.
    poro:
        Porosity (scalar or length-``nc`` vector). Non-positive values emit a
        ``UserWarning``, matching MRST's ``makeRock.m``.
    ntg:
        Optional net-to-gross factor (scalar or length-``nc`` vector).
    """
    nc = G.cells.num
    perm_arr = _expand_perm(perm, nc, G.griddim)
    poro_arr = _expand_scalar_field(poro, nc, "porosity")

    low_poro = poro_arr <= 0.0
    if np.any(low_poro):
        bad_idx = np.flatnonzero(low_poro)
        warnings.warn(
            f"Zero or negative porosity found in cells: {bad_idx.tolist()}",
            UserWarning,
        )

    ntg_arr = _expand_scalar_field(ntg, nc, "net-to-gross") if ntg is not None else None
    return Rock(perm=perm_arr, poro=poro_arr, ntg=ntg_arr)


def perm_tensor(rock: Rock, dim: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Expand ``rock.perm`` to full ``(nc, dim**2)`` format with 0-based ``(r, c)``.

    Returns ``(K, r, c)`` such that the bilinear form ``(x, K y)`` on each cell
    equals ``np.sum(x[:, r] * K * y[:, c], axis=1)``.
    """
    if rock is None or rock.perm is None:
        raise ValueError("'rock' structure must contain valid field 'perm'.")

    perm = np.asarray(rock.perm, dtype=np.float64)
    if perm.ndim != 2:
        raise ValueError(f"rock.perm must be 2D (nc, nk), got shape {perm.shape}.")

    nc, nk = perm.shape
    if dim == 1:
        if nk != 1:
            raise ValueError(
                "A one dimensional domain does not support multi-component tensors."
            )
        return perm.copy(), np.array([0], dtype=np.intp), np.array([0], dtype=np.intp)

    if dim == 2:
        if nk == 1:
            sym = perm * np.array([1.0, 0.0, 1.0], dtype=np.float64)
        elif nk == 2:
            sym = np.column_stack([perm[:, 0], np.zeros(nc, dtype=np.float64), perm[:, 1]])
        elif nk == 3:
            sym = perm
        else:
            raise ValueError(
                f"{nk}-component permeability value is not supported in two space dimensions."
            )
        K = sym[:, [0, 1, 1, 2]]
        r = np.array([0, 0, 1, 1], dtype=np.intp)
        c = np.array([0, 1, 0, 1], dtype=np.intp)
        return K, r, c

    if dim == 3:
        if nk == 1:
            sym = perm * np.array([1.0, 0.0, 0.0, 1.0, 0.0, 1.0], dtype=np.float64)
        elif nk == 3:
            sym = np.column_stack(
                [
                    perm[:, 0],
                    np.zeros((nc, 2), dtype=np.float64),
                    perm[:, 1],
                    np.zeros(nc, dtype=np.float64),
                    perm[:, 2],
                ]
            )
        elif nk == 6:
            sym = perm
        else:
            raise ValueError(
                f"{nk}-component permeability value is not supported in three space dimensions."
            )
        K = sym[:, [0, 1, 2, 1, 3, 4, 2, 4, 5]]
        r = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2], dtype=np.intp)
        c = np.array([0, 1, 2, 0, 1, 2, 0, 1, 2], dtype=np.intp)
        return K, r, c

    raise ValueError(f"{dim} space dimensions are unsupported at this time.")


def pore_volume(G: Grid, rock: Rock) -> np.ndarray:
    """Compute effective cell pore volumes ``rock.poro * G.cells.volumes [* rock.ntg]``."""
    if G.cells.volumes is None:
        raise ValueError(
            "Grid must have computed cell volumes; call compute_geometry(G) first."
        )
    if rock.poro.size != G.cells.num:
        raise ValueError(
            f"rock.poro length ({rock.poro.size}) does not match G.cells.num ({G.cells.num})."
        )
    pv = rock.poro * G.cells.volumes
    if rock.ntg is not None:
        if rock.ntg.size != G.cells.num:
            raise ValueError(
                f"rock.ntg length ({rock.ntg.size}) does not match G.cells.num ({G.cells.num})."
            )
        pv = pv * rock.ntg
    return pv


def compress_rock(rock: Rock, active: ArrayLike) -> Rock:
    """Restrict rock fields to active cell subset (ports ``compressRock.m``)."""
    act_raw = np.asarray(active)
    if act_raw.dtype == np.bool_:
        idx = np.flatnonzero(act_raw.ravel())
    else:
        idx = act_raw.astype(np.intp).ravel()

    nc = int(rock.poro.size)
    new_perm = rock.perm[idx].copy()
    new_poro = rock.poro[idx].copy()
    new_ntg = (
        rock.ntg[idx].copy()
        if (rock.ntg is not None and rock.ntg.size == nc)
        else (None if rock.ntg is None else rock.ntg.copy())
    )

    new_mult: Optional[Dict[str, np.ndarray]] = None
    if rock.multipliers is not None:
        new_mult = {}
        for k, v in rock.multipliers.items():
            arr = np.asarray(v, dtype=np.float64)
            new_mult[k] = arr[idx].copy() if arr.shape[0] == nc else arr.copy()

    return Rock(
        perm=new_perm,
        poro=new_poro,
        ntg=new_ntg,
        cr=None if rock.cr is None else rock.cr.copy(),
        pref=None if rock.pref is None else rock.pref.copy(),
        multipliers=new_mult,
    )


__all__ = [
    "Rock",
    "make_rock",
    "perm_tensor",
    "pore_volume",
    "compress_rock",
]
