"""Boundary conditions and explicit cell source/sink definitions.

Ports ``core/params/wells_and_bc/{addBC,pside,fluxside,addSource}.m`` and
``core/utils/gridtools/boundaryFaceIndices.m`` from MRST-2026a.

All face and cell indices are **0-based**; exterior neighbors use ``-1``.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any, List, Optional, Tuple

import numpy as np

from pymrst.core.grid import (
    FACE_BOTTOM,
    FACE_EAST,
    FACE_NORTH,
    FACE_SOUTH,
    FACE_TOP,
    FACE_WEST,
    Grid,
)
from pymrst.utils import mcolon

ArrayLike = Any


@dataclass
class BC:
    """Boundary condition container (0-based face indices)."""

    face: np.ndarray
    type: List[str]
    value: np.ndarray
    sat: Optional[np.ndarray] = None


@dataclass
class Source:
    """Explicit cell source/sink container (0-based cell indices)."""

    cell: np.ndarray
    rate: np.ndarray
    sat: Optional[np.ndarray] = None


_SIDE_MAP: dict = {
    "left": (1, 2, 0, FACE_WEST),
    "west": (1, 2, 0, FACE_WEST),
    "xmin": (1, 2, 0, FACE_WEST),
    "right": (1, 2, 0, FACE_EAST),
    "east": (1, 2, 0, FACE_EAST),
    "xmax": (1, 2, 0, FACE_EAST),
    "back": (0, 2, 1, FACE_SOUTH),
    "south": (0, 2, 1, FACE_SOUTH),
    "ymin": (0, 2, 1, FACE_SOUTH),
    "front": (0, 2, 1, FACE_NORTH),
    "north": (0, 2, 1, FACE_NORTH),
    "ymax": (0, 2, 1, FACE_NORTH),
    "top": (0, 1, 2, FACE_TOP),
    "upper": (0, 1, 2, FACE_TOP),
    "zmin": (0, 1, 2, FACE_TOP),
    "bottom": (0, 1, 2, FACE_BOTTOM),
    "lower": (0, 1, 2, FACE_BOTTOM),
    "zmax": (0, 1, 2, FACE_BOTTOM),
}


def _normalize_sat(sat: Optional[ArrayLike], n_items: int, default_scalar: Optional[float]) -> Optional[np.ndarray]:
    """Normalize saturation array: 1D ``[s_w, s_o]`` is a 1-row composition repeated ``n_items`` times."""
    if sat is None:
        if default_scalar is None:
            return None
        return np.full((n_items, 1), float(default_scalar), dtype=np.float64)

    arr = np.asarray(sat, dtype=np.float64)
    if arr.size == 0:
        return np.empty((0, 0), dtype=np.float64)
    if arr.ndim == 0:
        return np.full((n_items, 1), float(arr), dtype=np.float64)
    if arr.ndim == 1:
        return np.tile(arr.reshape(1, -1), (n_items, 1))
    if arr.ndim == 2:
        if arr.shape[0] == 1:
            return np.tile(arr, (n_items, 1))
        if arr.shape[0] == n_items:
            return arr.astype(np.float64, copy=True)
        raise ValueError(
            f"sat must have 1 or {n_items} rows, got shape {arr.shape}."
        )
    raise ValueError(f"sat must be 0D, 1D, or 2D, got {arr.ndim}D.")


def boundary_face_indices(
    G: Grid,
    side: str,
    i1: Optional[ArrayLike] = None,
    i2: Optional[ArrayLike] = None,
    i3: Optional[ArrayLike] = None,
) -> np.ndarray:
    """Retrieve 0-based global face indices on a named Cartesian boundary side."""
    if not G.cart_dims:
        raise NotImplementedError("boundary_face_indices requires G.cart_dims.")

    key = side.lower()
    if key not in _SIDE_MAP:
        raise ValueError(f"Boundary side {side!r} is not supported.")
    d1, d2, d3, face_tag = _SIDE_MAP[key]

    dims = list(G.cart_dims)
    if G.griddim == 1:
        dims = [dims[0], 1, 1]
        if face_tag > 2:
            raise ValueError(f"Boundary side {side!r} is not defined for 1D grids.")
    elif G.griddim == 2:
        dims = [dims[0], dims[1], 1]
        if face_tag > 4:
            raise ValueError(f"Boundary side {side!r} is not defined for 2D grids.")

    i1_arr = None if i1 is None else np.asarray(i1, dtype=np.intp).ravel()
    i2_arr = None if i2 is None else np.asarray(i2, dtype=np.intp).ravel()
    i3_arr = None if i3 is None else np.asarray(i3, dtype=np.intp).ravel()

    if G.griddim == 2:
        if i2_arr is not None and i2_arr.size > 1:
            raise ValueError("I2 must contain at most a single index for 2D grids.")
        if i3_arr is not None and i3_arr.size > 0 and np.any(i3_arr > 0):
            raise ValueError("I3 must be empty or [0] for 2D grids.")

    if i1_arr is None or i1_arr.size == 0:
        i1_arr = np.arange(dims[d1], dtype=np.intp)
    if i2_arr is None or i2_arr.size == 0:
        i2_arr = np.arange(dims[d2], dtype=np.intp)

    if np.any(i1_arr < 0) or np.any(i1_arr >= dims[d1]):
        raise ValueError(f"Cell range I1 outside [0, {dims[d1] - 1}].")
    if np.any(i2_arr < 0) or np.any(i2_arr >= dims[d2]):
        raise ValueError(f"Cell range I2 outside [0, {dims[d2] - 1}].")
    if i3_arr is not None and i3_arr.size > 0 and (
        np.any(i3_arr < 0) or np.any(i3_arr >= dims[d3])
    ):
        raise ValueError(f"Cell range I3 outside [0, {dims[d3] - 1}].")

    is_out = np.any(G.faces.neighbors == -1, axis=1)
    if not np.any(is_out):
        return np.empty(0, dtype=np.intp)

    bnd_cells = np.unique(np.max(G.faces.neighbors[is_out], axis=1))
    ijk = np.unravel_index(G.cells.index_map[bnd_cells], tuple(dims), order="F")

    in_subset = np.isin(ijk[d1], i1_arr) & np.isin(ijk[d2], i2_arr)
    if i3_arr is not None and i3_arr.size > 0:
        in_subset = in_subset & np.isin(ijk[d3], i3_arr)

    sel_cells = bnd_cells[in_subset]
    if sel_cells.size == 0:
        return np.empty(0, dtype=np.intp)

    hf_idx = mcolon(G.cells.face_pos[sel_cells], G.cells.face_pos[sel_cells + 1] - 1)
    faces = G.cells.faces[hf_idx, 0]
    tags = G.cells.faces[hf_idx, 1]
    return faces[is_out[faces] & (tags == face_tag)]


def add_bc(
    bc: Optional[BC],
    faces: ArrayLike,
    bc_type: Any,
    values: ArrayLike,
    *,
    sat: Optional[ArrayLike] = 1.0,
) -> BC:
    """Add pressure (Dirichlet) or flux (Neumann) boundary conditions to ``bc``."""
    f_arr = np.asarray(faces, dtype=np.intp).ravel()
    if f_arr.size == 0:
        warnings.warn("Empty list of boundary faces.", UserWarning)
        return bc if bc is not None else BC(
            face=np.empty(0, dtype=np.intp),
            type=[],
            value=np.empty(0, dtype=np.float64),
            sat=None,
        )
    if np.any(f_arr < 0):
        raise ValueError("Boundary face indices must be non-negative (0-based).")
    if np.unique(f_arr).size != f_arr.size:
        raise ValueError("Duplicate faces passed to add_bc.")

    nf = int(f_arr.size)
    if isinstance(bc_type, str):
        t_list = [bc_type.lower()] * nf
    else:
        t_list = [str(item).lower() for item in bc_type]
        if len(t_list) != nf:
            raise ValueError("bc_type length must match number of faces.")

    for t in t_list:
        if t not in ("pressure", "flux"):
            raise ValueError("Boundary condition type must be 'pressure' or 'flux'.")

    v_arr = np.asarray(values, dtype=np.float64).ravel()
    if v_arr.size == 1:
        v_arr = np.full(nf, float(v_arr[0]), dtype=np.float64)
    elif v_arr.size != nf:
        raise ValueError(f"values length ({v_arr.size}) must be 1 or match faces ({nf}).")

    s_arr = _normalize_sat(sat, nf, default_scalar=None)

    if bc is None:
        return BC(face=f_arr.copy(), type=t_list, value=v_arr.copy(), sat=s_arr)

    if bc.face.size > 0 and np.any(np.isin(f_arr, bc.face)):
        raise ValueError("New boundary condition overlaps with existing faces in bc.")

    if bc.sat is not None and s_arr is not None and s_arr.size > 0:
        if bc.sat.shape[1] != s_arr.shape[1]:
            raise ValueError(
                "Number of columns in sat does not match existing sat field in bc."
            )
        new_sat: Optional[np.ndarray] = np.vstack([bc.sat, s_arr])
    elif bc.sat is None and (s_arr is None or s_arr.size == 0):
        new_sat = None
    elif bc.sat is None:
        new_sat = s_arr
    else:
        raise ValueError("Cannot mix empty and non-empty sat across add_bc calls.")

    return BC(
        face=np.concatenate([bc.face, f_arr]),
        type=bc.type + t_list,
        value=np.concatenate([bc.value, v_arr]),
        sat=new_sat,
    )


def pside(
    bc: Optional[BC],
    G: Grid,
    side: str,
    pressure: ArrayLike,
    i1: Optional[ArrayLike] = None,
    i2: Optional[ArrayLike] = None,
    *,
    sat: Optional[ArrayLike] = 1.0,
    range_idx: Optional[ArrayLike] = None,
) -> BC:
    """Impose a pressure (Dirichlet) boundary condition on a global grid side."""
    ix = boundary_face_indices(G, side, i1, i2, range_idx)
    return add_bc(bc, ix, "pressure", pressure, sat=sat)


def fluxside(
    bc: Optional[BC],
    G: Grid,
    side: str,
    flux: ArrayLike,
    i1: Optional[ArrayLike] = None,
    i2: Optional[ArrayLike] = None,
    *,
    sat: Optional[ArrayLike] = 1.0,
    range_idx: Optional[ArrayLike] = None,
) -> BC:
    """Impose a total flux (Neumann) boundary condition distributed by face area."""
    if G.faces.areas is None:
        raise ValueError("fluxside requires G.faces.areas; call compute_geometry(G) first.")
    ix = boundary_face_indices(G, side, i1, i2, range_idx)
    if ix.size == 0:
        return add_bc(bc, ix, "flux", np.empty(0, dtype=np.float64), sat=sat)

    f_arr = np.asarray(flux, dtype=np.float64).ravel()
    if f_arr.size == 1:
        areas = G.faces.areas[ix]
        vals = (float(f_arr[0]) / float(np.sum(areas))) * areas
    elif f_arr.size == ix.size:
        vals = f_arr
    else:
        raise ValueError(f"flux must be scalar or length {ix.size}, got {f_arr.size}.")
    return add_bc(bc, ix, "flux", vals, sat=sat)


def add_source(
    src: Optional[Source],
    cells: ArrayLike,
    values: ArrayLike,
    *,
    sat: Optional[ArrayLike] = None,
) -> Source:
    """Add explicit volumetric cell source/sink rates [m^3/s]."""
    c_arr = np.asarray(cells, dtype=np.intp).ravel()
    if np.any(c_arr < 0):
        raise ValueError("Source cell indices must be non-negative (0-based).")
    if np.unique(c_arr).size != c_arr.size:
        raise ValueError("Duplicate cells passed to add_source.")

    nc = int(c_arr.size)
    r_arr = np.asarray(values, dtype=np.float64).ravel()
    if r_arr.size == 1:
        r_arr = np.full(nc, float(r_arr[0]), dtype=np.float64)
    elif r_arr.size != nc:
        raise ValueError(f"values length ({r_arr.size}) must be 1 or match cells ({nc}).")

    s_arr = _normalize_sat(sat, nc, default_scalar=None)

    if src is None:
        return Source(cell=c_arr.copy(), rate=r_arr.copy(), sat=s_arr)

    if src.cell.size > 0 and np.any(np.isin(c_arr, src.cell)):
        raise ValueError("New source terms overlap with cells already in src.")

    if src.sat is not None and s_arr is not None and s_arr.size > 0:
        if src.sat.shape[1] != s_arr.shape[1]:
            raise ValueError("sat column count mismatch with existing src.sat.")
        new_sat: Optional[np.ndarray] = np.vstack([src.sat, s_arr])
    elif src.sat is None and (s_arr is None or s_arr.size == 0):
        new_sat = None
    elif src.sat is None:
        new_sat = s_arr
    else:
        raise ValueError("Cannot mix empty and non-empty sat across add_source calls.")

    return Source(
        cell=np.concatenate([src.cell, c_arr]),
        rate=np.concatenate([src.rate, r_arr]),
        sat=new_sat,
    )


__all__ = [
    "BC",
    "Source",
    "boundary_face_indices",
    "add_bc",
    "pside",
    "fluxside",
    "add_source",
]
