"""Grid geometry computation (volumes, centroids, face areas, and normals).

Ports ``core/gridprocessing/computeGeometry.m`` from MRST-2026a for 1D, 2D
(planar and 3D-embedded surfaces), and 3D polyhedral grids, including
``hingenodes`` support and neighbor/normal-direction reconstruction.
"""

from __future__ import annotations

import warnings
from typing import Any, List, Optional, Tuple

import numpy as np
from scipy.sparse import coo_matrix

from pymrst.core.grid import Grid, grid_cell_no
from pymrst.utils import accumarray, mcolon, rldecode

ArrayLike = Any


def _average_coordinates(
    counts: np.ndarray,
    coords: np.ndarray,
    weights: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Any]:
    """Compute (weighted) coordinate averages over variable-length groups.

    Mirrors ``averageCoordinates`` in ``computeGeometry.m``.
    """
    m = int(counts.size)
    no = rldecode(np.arange(m, dtype=np.intp), counts)
    n_items = int(no.size)

    if weights is None:
        w_arr = np.ones(n_items, dtype=np.float64)
    else:
        w_arr = np.asarray(weights, dtype=np.float64).ravel()

    accum = coo_matrix(
        (w_arr, (no, np.arange(n_items, dtype=np.intp))),
        shape=(m, n_items),
        dtype=np.float64,
    ).tocsr()

    w_sum = accum @ np.ones(n_items, dtype=np.float64)
    weighted = accum @ np.asarray(coords, dtype=np.float64)

    out = np.full_like(weighted, np.nan, dtype=np.float64)
    nz = w_sum != 0.0
    out[nz] = weighted[nz] / w_sum[nz, None]
    return out, no, w_sum, accum


def _geom_1d(G: Grid) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute geometry for monotonically increasing 1D grids."""
    dn = np.diff(G.faces.neighbors, axis=0)
    if dn.size > 0:
        dn[-1, 1] = 1
    dx = np.diff(G.nodes.coords[:, 0])
    if not (np.all(dn == 1) and np.all(dx > 0.0)):
        raise ValueError("1D grids require that cells are monotonically increasing with coordinates.")

    face_areas = np.ones(G.faces.num, dtype=np.float64)
    face_normals = np.ones((G.faces.num, 1), dtype=np.float64)
    face_centroids = G.nodes.coords.astype(np.float64, copy=True)
    cell_volumes = dx.astype(np.float64, copy=True)

    cell_no = grid_cell_no(G)
    cell_centroids = (
        accumarray(cell_no, G.nodes.coords[G.cells.faces[:, 0], 0], size=G.cells.num) / 2.0
    ).reshape(-1, 1)
    return face_areas, face_normals, face_centroids, cell_volumes, cell_centroids


def _geom_2d(G: Grid) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute geometry for 2D grids in 2D or embedded in 3D space."""
    coords = np.asarray(G.nodes.coords, dtype=np.float64)
    sdim = coords.shape[1]
    if sdim == 2:
        def quad_area(a: np.ndarray, b: np.ndarray) -> np.ndarray:
            return np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])
    elif sdim == 3:
        def quad_area(a: np.ndarray, b: np.ndarray) -> np.ndarray:
            return np.linalg.norm(np.cross(a, b), axis=1)
    else:
        raise ValueError(
            "2D grid must be in two space dimensions or embedded in three space dimensions."
        )

    edges = G.faces.nodes.reshape(-1, 2)
    n1 = coords[edges[:, 0]]
    n2 = coords[edges[:, 1]]
    edge_vec = n2 - n1

    face_areas = np.linalg.norm(edge_vec, axis=1)
    face_centroids = 0.5 * (n1 + n2)
    face_normals = np.column_stack([edge_vec[:, 1], -edge_vec[:, 0]])

    num_faces = np.diff(G.cells.face_pos)
    cf = G.cells.faces[:, 0]
    c_center, cell_no, _, _ = _average_coordinates(num_faces, face_centroids[cf])

    cell_edges = edges[cf].copy()
    rev = G.faces.neighbors[cf, 1] == cell_no
    cell_edges[rev] = cell_edges[rev][:, [1, 0]]

    a = coords[cell_edges[:, 0]] - c_center[cell_no]
    b = coords[cell_edges[:, 1]] - c_center[cell_no]
    sub_area = 0.5 * quad_area(a, b)
    sub_centroid = (c_center[cell_no] + 2.0 * face_centroids[cf]) / 3.0

    cell_centroids, _, cell_volumes, _ = _average_coordinates(
        num_faces, sub_centroid, sub_area
    )
    return face_areas, face_normals, face_centroids, cell_volumes, cell_centroids


def _partition_cells(num_cells: int, max_block_size: Optional[int]) -> List[Tuple[int, int]]:
    """Partition ``[0, num_cells)`` into balanced contiguous cell blocks."""
    if num_cells == 0:
        return []
    if max_block_size is None or max_block_size <= 0 or max_block_size >= num_cells:
        return [(0, num_cells)]
    n_blocks = int(np.ceil(num_cells / float(max_block_size)))
    base, rem = divmod(num_cells, n_blocks)
    blocks: List[Tuple[int, int]] = []
    start = 0
    for idx in range(n_blocks):
        size = base + (1 if idx < rem else 0)
        blocks.append((start, start + size))
        start += size
    return blocks


def _index_subset(pos: np.ndarray, items: np.ndarray, sel: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Slice CSR positions and entries for a 0-based index subset ``sel``."""
    p1 = pos[sel]
    p2 = pos[sel + 1]
    sub_pos = np.concatenate((np.zeros(1, dtype=np.intp), np.cumsum(p2 - p1, dtype=np.intp)))
    sub_items = items[mcolon(p1, p2 - 1)]
    return sub_pos, sub_items


def _insert_hinge_nodes(
    p_centers: np.ndarray,
    num_faces: int,
    faces: np.ndarray,
    hingenodes: Any,
) -> np.ndarray:
    """Override polygonal face centers with user-supplied hinge node coordinates."""
    if isinstance(hingenodes, dict):
        h_faces = np.asarray(hingenodes["faces"], dtype=np.intp).ravel()
        h_nodes = np.asarray(hingenodes["nodes"], dtype=np.float64)
    elif hasattr(hingenodes, "faces") and hasattr(hingenodes, "nodes"):
        h_faces = np.asarray(hingenodes.faces, dtype=np.intp).ravel()
        h_nodes = np.asarray(hingenodes.nodes, dtype=np.float64)
    else:
        raise TypeError("hingenodes must have 'faces' and 'nodes' keys or attributes.")

    if h_faces.size == 0:
        return p_centers
    if np.any(h_faces < 0) or np.any(h_faces >= num_faces):
        raise ValueError(f"hingenodes.faces must be in [0, {num_faces - 1}].")

    inv = np.full(num_faces, -1, dtype=np.intp)
    inv[faces] = np.arange(faces.size, dtype=np.intp)
    ix = inv[h_faces]
    mask = ix >= 0
    p_centers = p_centers.copy()
    p_centers[ix[mask]] = h_nodes[mask]
    return p_centers


def _face_geom_3d(
    G: Grid,
    faces: np.ndarray,
    hingenodes: Optional[Any],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Triangulate 3D polygonal faces around center nodes to get areas, normals, centroids."""
    coords = np.asarray(G.nodes.coords, dtype=np.float64)
    node_pos, face_nodes = _index_subset(G.faces.node_pos, G.faces.nodes, faces)
    num_nodes = np.diff(node_pos)

    p_centers, face_no, _, accum = _average_coordinates(num_nodes, coords[face_nodes])

    if hingenodes is not None:
        p_centers = _insert_hinge_nodes(p_centers, G.faces.num, faces, hingenodes)

    nxt = np.arange(1, face_nodes.size + 1, dtype=np.intp)
    nxt[node_pos[1:] - 1] = node_pos[:-1]

    a = coords[face_nodes]
    b = coords[face_nodes[nxt]]
    pc = p_centers[face_no]

    sub_normals = 0.5 * np.cross(b - a, pc - a)
    sub_areas = np.linalg.norm(sub_normals, axis=1)
    sub_centroids = (a + b + pc) / 3.0

    f_normals = accum @ sub_normals
    sub_signs = np.sign(np.sum(sub_normals * f_normals[face_no], axis=1))

    f_centroids, _, f_areas, _ = _average_coordinates(num_nodes, sub_centroids, sub_areas)

    bad = ~(f_areas > 0.0)
    if np.any(bad):
        warnings.warn(
            f"{int(np.sum(bad))} faces with non-positive area detected.",
            UserWarning,
        )
        f_centroids[bad] = p_centers[bad]

    return f_areas, f_normals, f_centroids, sub_centroids, sub_normals, sub_signs


def _geom_3d(
    G: Grid,
    max_block_size: Optional[int] = 20000,
    hingenodes: Optional[Any] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute 3D cell volumes/centroids and face areas/normals/centroids."""
    coords = np.asarray(G.nodes.coords, dtype=np.float64)
    if coords.shape[1] != 3:
        raise ValueError("3D geometry requires 3D node coordinates.")

    num_c = G.cells.num
    num_f = G.faces.num
    num_fn = int(G.faces.nodes.size)

    cell_volumes = np.full(num_c, np.nan, dtype=np.float64)
    cell_centroids = np.full((num_c, 3), np.nan, dtype=np.float64)

    face_areas = np.full(num_f, np.nan, dtype=np.float64)
    face_normals = np.full((num_f, 3), np.nan, dtype=np.float64)
    face_centroids = np.full((num_f, 3), np.nan, dtype=np.float64)
    face_valid = np.zeros(num_f, dtype=bool)

    sub_centroids = np.full((num_fn, 3), np.nan, dtype=np.float64)
    sub_normals = np.full((num_fn, 3), np.nan, dtype=np.float64)
    sub_normal_signs = np.full(num_fn, np.nan, dtype=np.float64)

    for start, end in _partition_cells(num_c, max_block_size):
        cells = np.arange(start, end, dtype=np.intp)
        n_block = int(cells.size)

        fp1 = G.cells.face_pos[cells]
        fp2 = G.cells.face_pos[cells + 1]
        cf_lc = rldecode(np.arange(n_block, dtype=np.intp), fp2 - fp1)
        cf_f = G.cells.faces[mcolon(fp1, fp2 - 1), 0]

        np1 = G.faces.node_pos[cf_f]
        np2 = G.faces.node_pos[cf_f + 1]
        rep_tri = np2 - np1
        cft_lc = rldecode(cf_lc, rep_tri)
        cft_f = rldecode(cf_f, rep_tri)
        cft_sub = mcolon(np1, np2 - 1)

        # Ensure face geometry for all faces touched by this cell block
        present = np.zeros(num_f, dtype=bool)
        present[cf_f] = True
        ufaces = np.flatnonzero(present)
        ifaces = ufaces[~face_valid[ufaces]]
        if ifaces.size > 0:
            fa, fn, fc, sc, sn, s_signs = _face_geom_3d(G, ifaces, hingenodes)
            face_areas[ifaces] = fa
            face_normals[ifaces] = fn
            face_centroids[ifaces] = fc
            six = mcolon(G.faces.node_pos[ifaces], G.faces.node_pos[ifaces + 1] - 1)
            sub_centroids[six] = sc
            sub_normals[six] = sn
            sub_normal_signs[six] = s_signs
            face_valid[ifaces] = True

        # Cell center = unweighted mean of its face centroids
        accum_cf = coo_matrix(
            (np.ones(cf_lc.size, dtype=np.float64), (cf_lc, np.arange(cf_lc.size, dtype=np.intp))),
            shape=(n_block, cf_lc.size),
        ).tocsr()
        fc_counts = accum_cf @ np.ones(cf_lc.size, dtype=np.float64)
        c_center = (accum_cf @ face_centroids[cf_f]) / fc_counts[:, None]

        # Sub-tetrahedra formed between c_center and each face sub-triangle
        rel_sub_c = sub_centroids[cft_sub] - c_center[cft_lc]
        cfsign = 2.0 * (G.faces.neighbors[cft_f, 0] == cells[cft_lc]).astype(np.float64) - 1.0
        out_normals = sub_normals[cft_sub] * (sub_normal_signs[cft_sub] * cfsign)[:, None]

        t_volumes = (1.0 / 3.0) * np.sum(rel_sub_c * out_normals, axis=1)
        t_centroids = 0.75 * rel_sub_c

        accum_t = coo_matrix(
            (t_volumes, (cft_lc, np.arange(cft_lc.size, dtype=np.intp))),
            shape=(n_block, cft_lc.size),
        ).tocsr()
        vol = accum_t @ np.ones(cft_lc.size, dtype=np.float64)
        rel_c = (accum_t @ t_centroids) / vol[:, None]

        cell_volumes[cells] = vol
        cell_centroids[cells] = rel_c + c_center

    return face_areas, face_normals, face_centroids, cell_volumes, cell_centroids


def find_neighbors(G: Grid) -> np.ndarray:
    """Reconstruct ``faces.neighbors`` (0-based, ``-1`` exterior) from ``cells.faces``."""
    cell_no = grid_cell_no(G)
    order = np.argsort(G.cells.faces[:, 0], kind="mergesort")
    cf_sorted = G.cells.faces[order, 0]
    cno_sorted = cell_no[order]

    hf = np.flatnonzero(cf_sorted[:-1] == cf_sorted[1:])
    neighbors = np.full((G.faces.num, 2), -1, dtype=np.intp)
    neighbors[cf_sorted[hf], 0] = cno_sorted[hf]
    neighbors[cf_sorted[hf + 1], 1] = cno_sorted[hf + 1]

    is_bnd = np.ones(cno_sorted.size, dtype=bool)
    is_bnd[hf] = False
    is_bnd[hf + 1] = False
    neighbors[cf_sorted[is_bnd], 0] = cno_sorted[is_bnd]
    return neighbors


def find_normal_directions(G: Grid) -> Grid:
    """Orient ``G.faces.neighbors`` so face normals point from col 0 to col 1."""
    coords = np.asarray(G.nodes.coords, dtype=np.float64)
    if G.griddim < 2 or coords.shape[1] < 2:
        raise ValueError(
            "Detecting neighbourship based on normal directions requires 2D or 3D grids."
        )

    fcenters, _, _, _ = _average_coordinates(
        np.diff(G.faces.node_pos), coords[G.faces.nodes]
    )
    cf = G.cells.faces[:, 0]
    ccenters, cell_no, _, _ = _average_coordinates(
        np.diff(G.cells.face_pos), fcenters[cf]
    )

    if G.griddim == 2:
        edges = G.faces.nodes.reshape(-1, 2)
        edge_vec = coords[edges[:, 1]] - coords[edges[:, 0]]
        normals = np.column_stack([edge_vec[:, 1], -edge_vec[:, 0]])
        v1 = fcenters[cf] - ccenters[cell_no]
        a = np.sum(v1 * normals[cf], axis=1)
    else:
        p0 = G.faces.node_pos[:-1]
        n1 = coords[G.faces.nodes[p0]]
        n2 = coords[G.faces.nodes[p0 + 1]]
        v1 = fcenters[cf] - ccenters[cell_no]
        v2 = n1[cf] - fcenters[cf]
        v3 = n2[cf] - n1[cf]
        a = np.sum(np.cross(v1, v2) * v3, axis=1)

    sgn = 2.0 * (G.faces.neighbors[cf, 0] == cell_no).astype(np.float64) - 1.0
    flip = accumarray(cf, a * sgn, size=G.faces.num) < 0.0
    G.faces.neighbors[flip] = G.faces.neighbors[flip][:, [1, 0]]
    return G


def compute_geometry(
    G: Grid,
    *,
    find_neighbors: bool = False,
    hingenodes: Optional[Any] = None,
    max_block_size: Optional[int] = 20000,
) -> Grid:
    """Populate cell volumes/centroids and face areas/normals/centroids on ``G``.

    Parameters
    ----------
    G:
        Grid instance constructed by ``cart_grid`` or ``tensor_grid``.
    find_neighbors:
        If True (or if ``G.faces.neighbors`` is missing), reconstruct neighbor
        connectivity and orient normal directions before computing geometry.
    hingenodes:
        Optional mapping/object with ``faces`` (0-based) and ``nodes`` (N x 3)
        for 3D polygonal face triangulation centers.
    max_block_size:
        Cell block size for 3D geometry computation (``None`` or ``<= 0``
        processes all cells in a single pass).
    """
    if G.faces.nodes.ndim != 1:
        raise ValueError("G.faces.nodes must be a 1D array.")
    if hingenodes is not None and G.griddim != 3:
        raise ValueError("Hinge nodes are only supported for 3D grids.")

    if find_neighbors or G.faces.neighbors is None:
        G.faces.neighbors = globals()["find_neighbors"](G)
        G = find_normal_directions(G)

    if G.griddim == 1:
        fa, fn, fc, cv, cc = _geom_1d(G)
    elif G.griddim == 2:
        fa, fn, fc, cv, cc = _geom_2d(G)
    elif G.griddim == 3:
        fa, fn, fc, cv, cc = _geom_3d(
            G, max_block_size=max_block_size, hingenodes=hingenodes
        )
    else:
        raise ValueError(f"Unable to compute geometry for {G.griddim} dimensions.")

    G.faces.areas = fa
    G.faces.normals = fn
    G.faces.centroids = fc
    G.cells.volumes = cv
    G.cells.centroids = cc

    if "computeGeometry" not in G.type:
        G.type.append("computeGeometry")
    return G


__all__ = [
    "compute_geometry",
    "find_neighbors",
    "find_normal_directions",
]
