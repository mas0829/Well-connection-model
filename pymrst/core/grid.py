"""Unstructured grid data model and Cartesian / tensor-product grid constructors.

Ports ``core/gridprocessing/{grid_structure,tensorGrid,cartGrid}.m`` and
``core/utils/gridtools/{gridCellNo,gridLogicalIndices,gridCellFaces,gridFaceNodes}.m``
from MRST-2026a.

Conventions
-----------
* All indices (cell, face, node, CSR offsets) are **0-based**.
* Exterior boundary neighbors in ``G.faces.neighbors`` use **-1** (MRST uses 0).
* Cartesian logical flattening/unraveling uses Fortran column-major order
  (``order="F"``: I fastest, J middle, K slowest).
* Cell-face direction tags in ``G.cells.faces[:, 1]`` retain MRST's semantic
  constants ``1..6`` (W, E, S, N, T, B).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, List, Optional, Sequence, Tuple, Union

import numpy as np

from pymrst.utils import mcolon, rldecode

ArrayLike = Any

# Semantic cell-face direction tags (G.cells.faces[:, 1])
FACE_WEST: int = 1
FACE_EAST: int = 2
FACE_SOUTH: int = 3
FACE_NORTH: int = 4
FACE_TOP: int = 5
FACE_BOTTOM: int = 6


@dataclass
class Cells:
    """Cell topology and optional computed geometry."""

    num: int
    face_pos: np.ndarray
    faces: np.ndarray
    index_map: np.ndarray
    volumes: Optional[np.ndarray] = None
    centroids: Optional[np.ndarray] = None


@dataclass
class Faces:
    """Face topology, neighbor adjacency, and optional computed geometry."""

    num: int
    node_pos: np.ndarray
    nodes: np.ndarray
    neighbors: np.ndarray
    tag: np.ndarray
    areas: Optional[np.ndarray] = None
    normals: Optional[np.ndarray] = None
    centroids: Optional[np.ndarray] = None


@dataclass
class Nodes:
    """Grid vertex coordinates."""

    num: int
    coords: np.ndarray


@dataclass
class Grid:
    """MRST-compatible unstructured grid container."""

    cells: Cells
    faces: Faces
    nodes: Nodes
    cart_dims: Tuple[int, ...]
    griddim: int
    type: List[str] = field(default_factory=list)
    cell_nodes: Optional[np.ndarray] = None

    @property
    def has_geometry(self) -> bool:
        """Return True if cell and face geometry fields have been populated."""
        return (
            self.cells.volumes is not None
            and self.cells.centroids is not None
            and self.faces.areas is not None
            and self.faces.normals is not None
            and self.faces.centroids is not None
        )


def _sanitize_axis(values: ArrayLike, axis_name: str) -> np.ndarray:
    """Validate and enforce strictly increasing 1D coordinate axis values."""
    arr = np.asarray(values, dtype=np.float64).ravel()
    if arr.size < 2:
        raise ValueError(f"{axis_name}-axis must have at least 2 coordinate points.")

    dx = np.diff(arr)
    if not np.all(dx > 0.0):
        warnings.warn(f"Nonmonotone {axis_name}-data, truncating..", UserWarning)
        while arr.size >= 2 and not np.all(dx > 0.0):
            idx = np.flatnonzero(dx > 0.0)
            arr = np.concatenate((arr[:1], arr[idx + 1]))
            dx = np.diff(arr)

    if arr.size < 2:
        raise ValueError(
            f"{axis_name}-axis must retain at least 2 strictly increasing points."
        )
    return arr


def _tensor_grid_1d(x: np.ndarray, cellnodes: bool = False) -> Grid:
    """Construct a 1D tensor-product grid from strictly increasing ``x``."""
    x = _sanitize_axis(x, "x")
    sx = int(x.size - 1)
    num_c = sx
    num_n = sx + 1
    num_f = num_n

    coords = x.reshape(-1, 1)
    v = np.arange(-1, num_c, dtype=np.intp)
    neighbors = np.column_stack([v, np.roll(v, -1)])

    cells = Cells(
        num=num_c,
        face_pos=np.arange(0, 2 * num_c + 1, 2, dtype=np.intp),
        faces=np.empty((0, 2), dtype=np.intp),
        index_map=np.arange(num_c, dtype=np.intp),
    )

    if num_c > 1:
        mid = np.repeat(np.arange(1, num_c, dtype=np.intp), 2)
        cf_col = np.concatenate(([0], mid, [num_c]))
    else:
        cf_col = np.array([0, 1], dtype=np.intp)
    tag_col = np.tile(np.array([FACE_WEST, FACE_EAST], dtype=np.intp), num_c)
    cells.faces = np.column_stack([cf_col, tag_col])

    faces = Faces(
        num=num_f,
        node_pos=np.arange(0, num_f + 1, dtype=np.intp),
        nodes=np.arange(num_f, dtype=np.intp),
        neighbors=neighbors,
        tag=np.zeros(num_f, dtype=np.intp),
    )
    nodes = Nodes(num=num_n, coords=coords)
    c_nodes = np.arange(num_c, dtype=np.intp).reshape(-1, 1) if cellnodes else None

    return Grid(
        cells=cells,
        faces=faces,
        nodes=nodes,
        cart_dims=(sx,),
        griddim=1,
        type=["tensorGrid"],
        cell_nodes=c_nodes,
    )


def _tensor_grid_2d(
    x: np.ndarray,
    y: np.ndarray,
    cellnodes: bool = False,
) -> Grid:
    """Construct a 2D tensor-product grid from strictly increasing ``x, y``."""
    x = _sanitize_axis(x, "x")
    y = _sanitize_axis(y, "y")
    sx = int(x.size - 1)
    sy = int(y.size - 1)

    num_c = sx * sy
    num_n = (sx + 1) * (sy + 1)
    num_fx = (sx + 1) * sy
    num_fy = sx * (sy + 1)
    num_f = num_fx + num_fy

    xg, yg = np.meshgrid(x, y, indexing="ij")
    coords = np.column_stack([xg.ravel(order="F"), yg.ravel(order="F")])

    N = np.arange(num_n, dtype=np.intp).reshape((sx + 1, sy + 1), order="F")

    # X-faces: nodes ordered along +y
    nfx1 = N[:, :-1].ravel(order="F")
    nfx2 = N[:, 1:].ravel(order="F")
    face_nodes_x = np.column_stack([nfx1, nfx2]).ravel(order="C")

    # Y-faces: reversed node order [nf2, nf1] so [dy, -dx] points along +y
    nfy1 = N[:-1, :].ravel(order="F")
    nfy2 = N[1:, :].ravel(order="F")
    face_nodes_y = np.column_stack([nfy2, nfy1]).ravel(order="C")

    face_nodes = np.concatenate([face_nodes_x, face_nodes_y])

    FX = np.arange(num_fx, dtype=np.intp).reshape((sx + 1, sy), order="F")
    FY = (num_fx + np.arange(num_fy, dtype=np.intp)).reshape((sx, sy + 1), order="F")

    f1 = FX[:-1, :].ravel(order="F")  # W == 1
    f2 = FX[1:, :].ravel(order="F")   # E == 2
    f3 = FY[:, :-1].ravel(order="F")  # S == 3
    f4 = FY[:, 1:].ravel(order="F")   # N == 4

    # 2D cell-face order matches tensorGrid.m: [W, S, E, N] ([1, 3, 2, 4])
    cell_faces = np.column_stack(
        [
            np.column_stack([f1, f3, f2, f4]).ravel(order="C"),
            np.tile(
                np.array(
                    [FACE_WEST, FACE_SOUTH, FACE_EAST, FACE_NORTH], dtype=np.intp
                ),
                num_c,
            ),
        ]
    )

    C = np.full((sx + 2, sy + 2), -1, dtype=np.intp)
    C[1:-1, 1:-1] = np.arange(num_c, dtype=np.intp).reshape((sx, sy), order="F")
    nx1 = C[:-1, 1:-1].ravel(order="F")
    nx2 = C[1:, 1:-1].ravel(order="F")
    ny1 = C[1:-1, :-1].ravel(order="F")
    ny2 = C[1:-1, 1:].ravel(order="F")
    neighbors = np.vstack([np.column_stack([nx1, nx2]), np.column_stack([ny1, ny2])])

    c_nodes = None
    if cellnodes:
        k = N[:-1, :-1].ravel(order="F")
        di = 1
        dj = sx + 1
        c_nodes = np.column_stack([k, k + di, k + dj, k + di + dj])

    cells = Cells(
        num=num_c,
        face_pos=np.arange(0, 4 * num_c + 1, 4, dtype=np.intp),
        faces=cell_faces,
        index_map=np.arange(num_c, dtype=np.intp),
    )
    faces = Faces(
        num=num_f,
        node_pos=np.arange(0, 2 * num_f + 1, 2, dtype=np.intp),
        nodes=face_nodes,
        neighbors=neighbors,
        tag=np.zeros(num_f, dtype=np.intp),
    )
    nodes = Nodes(num=num_n, coords=coords)

    return Grid(
        cells=cells,
        faces=faces,
        nodes=nodes,
        cart_dims=(sx, sy),
        griddim=2,
        type=["tensorGrid"],
        cell_nodes=c_nodes,
    )


def _tensor_grid_3d(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    depthz: Optional[ArrayLike] = None,
    cellnodes: bool = False,
) -> Grid:
    """Construct a 3D tensor-product grid with optional top-surface ``depthz``."""
    x = _sanitize_axis(x, "x")
    y = _sanitize_axis(y, "y")
    z = _sanitize_axis(z, "z")
    sx = int(x.size - 1)
    sy = int(y.size - 1)
    sz = int(z.size - 1)

    num_c = sx * sy * sz
    num_n = (sx + 1) * (sy + 1) * (sz + 1)
    num_fx = (sx + 1) * sy * sz
    num_fy = sx * (sy + 1) * sz
    num_fz = sx * sy * (sz + 1)
    num_f = num_fx + num_fy + num_fz

    xg, yg, zg = np.meshgrid(x, y, z, indexing="ij")
    if depthz is not None:
        dz = np.asarray(depthz, dtype=np.float64)
        if dz.size != (sx + 1) * (sy + 1):
            raise ValueError(
                f"depthz must have {(sx + 1) * (sy + 1)} entries, got {dz.size}."
            )
        dz_2d = dz.reshape((sx + 1, sy + 1), order="F")
        zg = zg + dz_2d[:, :, None]

    coords = np.column_stack(
        [
            xg.ravel(order="F"),
            yg.ravel(order="F"),
            zg.ravel(order="F"),
        ]
    )

    N = np.arange(num_n, dtype=np.intp).reshape((sx + 1, sy + 1, sz + 1), order="F")

    # X-faces (normals point in +x)
    nfx1 = N[:, :-1, :-1].ravel(order="F")
    nfx2 = N[:, 1:, :-1].ravel(order="F")
    nfx3 = N[:, 1:, 1:].ravel(order="F")
    nfx4 = N[:, :-1, 1:].ravel(order="F")
    face_nodes_x = np.column_stack([nfx1, nfx2, nfx3, nfx4]).ravel(order="C")

    # Y-faces (normals point in +y)
    nfy1 = N[:-1, :, :-1].ravel(order="F")
    nfy2 = N[:-1, :, 1:].ravel(order="F")
    nfy3 = N[1:, :, 1:].ravel(order="F")
    nfy4 = N[1:, :, :-1].ravel(order="F")
    face_nodes_y = np.column_stack([nfy1, nfy2, nfy3, nfy4]).ravel(order="C")

    # Z-faces (normals point in +z)
    nfz1 = N[:-1, :-1, :].ravel(order="F")
    nfz2 = N[1:, :-1, :].ravel(order="F")
    nfz3 = N[1:, 1:, :].ravel(order="F")
    nfz4 = N[:-1, 1:, :].ravel(order="F")
    face_nodes_z = np.column_stack([nfz1, nfz2, nfz3, nfz4]).ravel(order="C")

    face_nodes = np.concatenate([face_nodes_x, face_nodes_y, face_nodes_z])

    foffset = 0
    FX = (foffset + np.arange(num_fx, dtype=np.intp)).reshape((sx + 1, sy, sz), order="F")
    foffset += num_fx
    FY = (foffset + np.arange(num_fy, dtype=np.intp)).reshape((sx, sy + 1, sz), order="F")
    foffset += num_fy
    FZ = (foffset + np.arange(num_fz, dtype=np.intp)).reshape((sx, sy, sz + 1), order="F")

    f1 = FX[:-1, :, :].ravel(order="F")  # W == 1
    f2 = FX[1:, :, :].ravel(order="F")   # E == 2
    f3 = FY[:, :-1, :].ravel(order="F")  # S == 3
    f4 = FY[:, 1:, :].ravel(order="F")   # N == 4
    f5 = FZ[:, :, :-1].ravel(order="F")  # T == 5
    f6 = FZ[:, :, 1:].ravel(order="F")   # B == 6

    cell_faces = np.column_stack(
        [
            np.column_stack([f1, f2, f3, f4, f5, f6]).ravel(order="C"),
            np.tile(
                np.array(
                    [
                        FACE_WEST,
                        FACE_EAST,
                        FACE_SOUTH,
                        FACE_NORTH,
                        FACE_TOP,
                        FACE_BOTTOM,
                    ],
                    dtype=np.intp,
                ),
                num_c,
            ),
        ]
    )

    C = np.full((sx + 2, sy + 2, sz + 2), -1, dtype=np.intp)
    C[1:-1, 1:-1, 1:-1] = np.arange(num_c, dtype=np.intp).reshape((sx, sy, sz), order="F")
    nx1 = C[:-1, 1:-1, 1:-1].ravel(order="F")
    nx2 = C[1:, 1:-1, 1:-1].ravel(order="F")
    ny1 = C[1:-1, :-1, 1:-1].ravel(order="F")
    ny2 = C[1:-1, 1:, 1:-1].ravel(order="F")
    nz1 = C[1:-1, 1:-1, :-1].ravel(order="F")
    nz2 = C[1:-1, 1:-1, 1:].ravel(order="F")
    neighbors = np.vstack(
        [
            np.column_stack([nx1, nx2]),
            np.column_stack([ny1, ny2]),
            np.column_stack([nz1, nz2]),
        ]
    )

    c_nodes = None
    if cellnodes:
        k = N[:-1, :-1, :-1].ravel(order="F")
        di = 1
        dj = sx + 1
        dk = (sx + 1) * (sy + 1)
        c_nodes = np.column_stack(
            [k, k + di, k + dj, k + di + dj, k + dk, k + di + dk, k + dj + dk, k + di + dj + dk]
        )

    cells = Cells(
        num=num_c,
        face_pos=np.arange(0, 6 * num_c + 1, 6, dtype=np.intp),
        faces=cell_faces,
        index_map=np.arange(num_c, dtype=np.intp),
    )
    faces = Faces(
        num=num_f,
        node_pos=np.arange(0, 4 * num_f + 1, 4, dtype=np.intp),
        nodes=face_nodes,
        neighbors=neighbors,
        tag=np.zeros(num_f, dtype=np.intp),
    )
    nodes = Nodes(num=num_n, coords=coords)

    return Grid(
        cells=cells,
        faces=faces,
        nodes=nodes,
        cart_dims=(sx, sy, sz),
        griddim=3,
        type=["tensorGrid"],
        cell_nodes=c_nodes,
    )


def tensor_grid(
    x: ArrayLike,
    y: Optional[ArrayLike] = None,
    z: Optional[ArrayLike] = None,
    *,
    depthz: Optional[ArrayLike] = None,
    cellnodes: bool = False,
) -> Grid:
    """Construct a 1D, 2D, or 3D Cartesian grid with variable cell sizes."""
    if y is None and z is not None:
        raise ValueError("Cannot specify z without y.")
    if y is None:
        if depthz is not None:
            raise ValueError("depthz is only supported for 3D tensor grids.")
        return _tensor_grid_1d(x, cellnodes=cellnodes)
    if z is None:
        if depthz is not None:
            raise ValueError("depthz is only supported for 3D tensor grids.")
        return _tensor_grid_2d(x, y, cellnodes=cellnodes)
    return _tensor_grid_3d(x, y, z, depthz=depthz, cellnodes=cellnodes)


def cart_grid(
    celldim: Sequence[int],
    physdim: Optional[Sequence[float]] = None,
    *,
    cellnodes: bool = False,
) -> Grid:
    """Construct a 1D, 2D, or 3D uniform Cartesian grid in physical space."""
    cdim_arr = np.asarray(celldim)
    if cdim_arr.ndim != 1 or cdim_arr.size < 1 or cdim_arr.size > 3:
        raise ValueError(
            f"Cannot create grid with {cdim_arr.size} dimensions: Only 1, 2 or 3 is valid."
        )
    if not np.issubdtype(cdim_arr.dtype, np.integer) and not np.all(
        np.equal(np.mod(cdim_arr, 1), 0)
    ):
        raise ValueError("celldim entries must be integers.")
    cdim = tuple(int(v) for v in cdim_arr)
    if any(v <= 0 for v in cdim):
        raise ValueError("celldim entries must be positive.")

    if physdim is None:
        pdim = tuple(float(v) for v in cdim)
    else:
        pdim_arr = np.asarray(physdim, dtype=np.float64).ravel()
        if pdim_arr.size != len(cdim):
            raise ValueError(
                f"physdim length ({pdim_arr.size}) must match celldim length ({len(cdim)})."
            )
        if np.any(pdim_arr <= 0.0):
            raise ValueError("physdim entries must be positive.")
        pdim = tuple(float(v) for v in pdim_arr)

    axes = [np.linspace(0.0, pdim[d], cdim[d] + 1) for d in range(len(cdim))]
    G = tensor_grid(*axes, cellnodes=cellnodes)
    G.type.append("cartGrid")
    return G


def _validate_subset(indices: Optional[ArrayLike], max_num: int, name: str) -> np.ndarray:
    """Validate optional 0-based index array against ``[0, max_num)``."""
    if indices is None:
        return np.arange(max_num, dtype=np.intp)
    idx = np.asarray(indices, dtype=np.intp).ravel()
    if idx.size > 0 and (np.any(idx < 0) or np.any(idx >= max_num)):
        raise ValueError(f"{name} indices must be in [0, {max_num - 1}].")
    return idx


def grid_cell_no(G: Grid, cells: Optional[ArrayLike] = None) -> np.ndarray:
    """Construct map from half-faces to 0-based cell (or subset position) indices."""
    if cells is None:
        nf = np.diff(G.cells.face_pos)
        return rldecode(np.arange(G.cells.num, dtype=np.intp), nf)

    c = _validate_subset(cells, G.cells.num, "cells")
    if c.size == 0:
        raise ValueError("Cell subset 'cells' must be non-empty.")
    nf = G.cells.face_pos[c + 1] - G.cells.face_pos[c]
    return rldecode(np.arange(c.size, dtype=np.intp), nf)


def grid_logical_indices(
    G: Grid,
    cells: Optional[ArrayLike] = None,
) -> Tuple[np.ndarray, ...]:
    """Return 0-based logical ``(i, [j, [k]])`` indices along ``G.cart_dims``."""
    if not G.cart_dims:
        raise ValueError("Logical indices require a non-empty G.cart_dims.")
    if cells is None:
        gcell = G.cells.index_map.ravel()
    else:
        c = _validate_subset(cells, G.cells.num, "cells")
        gcell = G.cells.index_map[c].ravel()

    coords = np.unravel_index(gcell, G.cart_dims, order="F")
    return tuple(np.asarray(arr, dtype=np.intp) for arr in coords)


def grid_cell_faces(
    G: Grid,
    cells: Optional[ArrayLike] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return ``(cf, pos)`` mapping each queried cell to its global face indices."""
    c = _validate_subset(cells, G.cells.num, "cells")
    if c.size == 0:
        return np.empty(0, dtype=np.intp), np.zeros(1, dtype=np.intp)
    nf = G.cells.face_pos[c + 1] - G.cells.face_pos[c]
    idx = mcolon(G.cells.face_pos[c], G.cells.face_pos[c + 1] - 1)
    cf = G.cells.faces[idx, 0]
    pos = np.concatenate((np.zeros(1, dtype=np.intp), np.cumsum(nf, dtype=np.intp)))
    return cf, pos


def grid_face_nodes(
    G: Grid,
    faces: Optional[ArrayLike] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return ``(nodes, pos)`` mapping each queried face to its global node indices."""
    f = _validate_subset(faces, G.faces.num, "faces")
    if f.size == 0:
        return np.empty(0, dtype=np.intp), np.zeros(1, dtype=np.intp)
    nn = G.faces.node_pos[f + 1] - G.faces.node_pos[f]
    idx = mcolon(G.faces.node_pos[f], G.faces.node_pos[f + 1] - 1)
    nodes = G.faces.nodes[idx]
    pos = np.concatenate((np.zeros(1, dtype=np.intp), np.cumsum(nn, dtype=np.intp)))
    return nodes, pos


def cart_to_active(
    G: Grid,
    cart_cells: ArrayLike,
    *,
    drop_inactive: bool = True,
) -> np.ndarray:
    """Map 0-based Cartesian indices (Fortran order) to 0-based active cell indices."""
    if not G.cart_dims:
        raise ValueError("cart_to_active requires a non-empty G.cart_dims.")
    total = int(np.prod(G.cart_dims))
    c2a = np.full(total, -1, dtype=np.intp)
    c2a[G.cells.index_map] = np.arange(G.cells.num, dtype=np.intp)

    idx = np.asarray(cart_cells, dtype=np.intp).ravel()
    if idx.size > 0 and (np.any(idx < 0) or np.any(idx >= total)):
        raise ValueError(f"Cartesian cell indices must be in [0, {total - 1}].")
    mapped = c2a[idx]
    return mapped[mapped >= 0] if drop_inactive else mapped


def extract_subgrid(
    G: Grid,
    cells: ArrayLike,
    *,
    return_maps: bool = False,
) -> Any:
    """Extract a valid subgrid from a subset of existing cells.

    Ports ``core/gridprocessing/extractSubgrid.m``. Accepts a boolean mask of
    length ``G.cells.num`` or 0-based cell indices. Retained cells are ordered
    strictly ascending.
    """
    c_raw = np.asarray(cells)
    if c_raw.dtype == np.bool_:
        if c_raw.size != G.cells.num:
            raise ValueError(
                f"Logical mask length ({c_raw.size}) must match G.cells.num ({G.cells.num})."
            )
        gc = np.flatnonzero(c_raw.ravel())
    else:
        c_idx = c_raw.astype(np.intp).ravel()
        if c_idx.size > 0 and (np.any(c_idx < 0) or np.any(c_idx >= G.cells.num)):
            raise ValueError(f"Cell indices must be in [0, {G.cells.num - 1}].")
        gc = np.unique(c_idx)

    if gc.size == 0:
        empty_cells = Cells(
            num=0,
            face_pos=np.zeros(1, dtype=np.intp),
            faces=np.empty((0, 2), dtype=np.intp),
            index_map=np.empty(0, dtype=np.intp),
            volumes=None if G.cells.volumes is None else np.empty(0, dtype=np.float64),
            centroids=None
            if G.cells.centroids is None
            else np.empty((0, G.cells.centroids.shape[1]), dtype=np.float64),
        )
        empty_faces = Faces(
            num=0,
            node_pos=np.zeros(1, dtype=np.intp),
            nodes=np.empty(0, dtype=np.intp),
            neighbors=np.empty((0, 2), dtype=np.intp),
            tag=np.empty(0, dtype=np.intp),
            areas=None if G.faces.areas is None else np.empty(0, dtype=np.float64),
            normals=None
            if G.faces.normals is None
            else np.empty((0, G.faces.normals.shape[1]), dtype=np.float64),
            centroids=None
            if G.faces.centroids is None
            else np.empty((0, G.faces.centroids.shape[1]), dtype=np.float64),
        )
        H = Grid(
            cells=empty_cells,
            faces=empty_faces,
            nodes=Nodes(
                num=0,
                coords=np.empty((0, G.nodes.coords.shape[1]), dtype=np.float64),
            ),
            cart_dims=G.cart_dims,
            griddim=G.griddim,
            type=list(G.type) + ["extractSubgrid"],
            cell_nodes=None if G.cell_nodes is None else np.empty((0, G.cell_nodes.shape[1]), dtype=np.intp),
        )
        empty = np.empty(0, dtype=np.intp)
        return (H, empty, empty, empty) if return_maps else H

    cf_idx = mcolon(G.cells.face_pos[gc], G.cells.face_pos[gc + 1] - 1)
    cf_raw = G.cells.faces[cf_idx]

    faces_mask = np.zeros(G.faces.num, dtype=bool)
    faces_mask[cf_raw[:, 0]] = True
    gf = np.flatnonzero(faces_mask)

    fn_idx = mcolon(G.faces.node_pos[gf], G.faces.node_pos[gf + 1] - 1)
    fn_raw = G.faces.nodes[fn_idx]

    nodes_mask = np.zeros(G.nodes.num, dtype=bool)
    nodes_mask[fn_raw] = True
    gn = np.flatnonzero(nodes_mask)

    mc = np.full(G.cells.num + 1, -1, dtype=np.intp)
    mc[gc + 1] = np.arange(gc.size, dtype=np.intp)
    fc = np.full(G.faces.num, -1, dtype=np.intp)
    fc[gf] = np.arange(gf.size, dtype=np.intp)
    nc_map = np.full(G.nodes.num, -1, dtype=np.intp)
    nc_map[gn] = np.arange(gn.size, dtype=np.intp)

    new_neighbors = mc[G.faces.neighbors[gf] + 1]
    new_cell_faces = cf_raw.copy()
    new_cell_faces[:, 0] = fc[new_cell_faces[:, 0]]
    new_face_nodes = nc_map[fn_raw]

    nf_per_cell = G.cells.face_pos[gc + 1] - G.cells.face_pos[gc]
    new_face_pos = np.concatenate(
        (np.zeros(1, dtype=np.intp), np.cumsum(nf_per_cell, dtype=np.intp))
    )
    nn_per_face = G.faces.node_pos[gf + 1] - G.faces.node_pos[gf]
    new_node_pos = np.concatenate(
        (np.zeros(1, dtype=np.intp), np.cumsum(nn_per_face, dtype=np.intp))
    )

    new_cells = Cells(
        num=int(gc.size),
        face_pos=new_face_pos,
        faces=new_cell_faces,
        index_map=G.cells.index_map[gc].copy(),
        volumes=None if G.cells.volumes is None else G.cells.volumes[gc].copy(),
        centroids=None if G.cells.centroids is None else G.cells.centroids[gc].copy(),
    )
    new_faces = Faces(
        num=int(gf.size),
        node_pos=new_node_pos,
        nodes=new_face_nodes,
        neighbors=new_neighbors,
        tag=G.faces.tag[gf].copy(),
        areas=None if G.faces.areas is None else G.faces.areas[gf].copy(),
        normals=None if G.faces.normals is None else G.faces.normals[gf].copy(),
        centroids=None if G.faces.centroids is None else G.faces.centroids[gf].copy(),
    )
    new_nodes = Nodes(
        num=int(gn.size),
        coords=G.nodes.coords[gn].copy(),
    )
    new_cell_nodes = None if G.cell_nodes is None else nc_map[G.cell_nodes[gc]]

    H = Grid(
        cells=new_cells,
        faces=new_faces,
        nodes=new_nodes,
        cart_dims=G.cart_dims,
        griddim=G.griddim,
        type=list(G.type) + ["extractSubgrid"],
        cell_nodes=new_cell_nodes,
    )
    return (H, gc, gf, gn) if return_maps else H


def remove_cells(
    G: Grid,
    cells: ArrayLike,
    *,
    return_maps: bool = False,
) -> Any:
    """Remove specified cells and unreferenced faces/nodes from ``G``.

    Ports ``core/gridprocessing/removeCells.m``. Accepts a boolean mask of
    length ``G.cells.num`` or 0-based cell indices to remove.
    """
    c_raw = np.asarray(cells)
    if c_raw.dtype == np.bool_:
        if c_raw.size != G.cells.num:
            raise ValueError(
                f"Logical mask length ({c_raw.size}) must match G.cells.num ({G.cells.num})."
            )
        remove_mask = c_raw.ravel()
    else:
        c_idx = c_raw.astype(np.intp).ravel()
        if c_idx.size > 0 and (np.any(c_idx < 0) or np.any(c_idx >= G.cells.num)):
            raise ValueError(f"Cell indices must be in [0, {G.cells.num - 1}].")
        remove_mask = np.zeros(G.cells.num, dtype=bool)
        remove_mask[c_idx] = True

    res = extract_subgrid(G, ~remove_mask, return_maps=return_maps)
    if return_maps:
        H, gc, gf, gn = res
        H.type[-1] = "removeCells"
        return H, gc, gf, gn
    res.type[-1] = "removeCells"
    return res


__all__ = [
    "FACE_WEST",
    "FACE_EAST",
    "FACE_SOUTH",
    "FACE_NORTH",
    "FACE_TOP",
    "FACE_BOTTOM",
    "Cells",
    "Faces",
    "Nodes",
    "Grid",
    "tensor_grid",
    "cart_grid",
    "grid_cell_no",
    "grid_logical_indices",
    "grid_cell_faces",
    "grid_face_nodes",
    "cart_to_active",
    "extract_subgrid",
    "remove_cells",
]
