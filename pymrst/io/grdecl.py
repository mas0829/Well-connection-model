"""Corner-point (GRDECL) and Eclipse grid/rock constructors.

Ports ``core/gridprocessing/{buildCornerPtNodes,checkAndRepairZCORN,processGRDECL}.m``,
``model-io/deckformat/grid/initEclipseGrid.m``, and
``model-io/deckformat/params/rock/initEclipseRock.m`` from MRST-2026a.
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from pymrst.core.grid import (
    FACE_BOTTOM,
    FACE_EAST,
    FACE_NORTH,
    FACE_SOUTH,
    FACE_TOP,
    FACE_WEST,
    Cells,
    Faces,
    Grid,
    Nodes,
    extract_subgrid,
    remove_cells,
    tensor_grid,
)
from pymrst.core.rock import Rock, make_rock
from pymrst.utils import mcolon, rldecode, rlencode

ArrayLike = Any


def check_and_repair_zcorn(
    zcorn: ArrayLike,
    cart_dims: Sequence[int],
    *,
    active: Optional[ArrayLike] = None,
) -> np.ndarray:
    """Detect and repair inverted cell/neighbor pillar depths in ``ZCORN``.

    Ports ``core/gridprocessing/checkAndRepairZCORN.m``.
    """
    dims = tuple(int(v) for v in cart_dims)
    if len(dims) != 3:
        raise ValueError("check_and_repair_zcorn requires 3D cart_dims.")
    expected = int(np.prod(2 * np.asarray(dims)))
    z_in = np.asarray(zcorn, dtype=np.float64).ravel()
    if z_in.size != expected:
        raise ValueError(f"Expected {expected} ZCORN values, got {z_in.size}.")

    if active is None:
        act = np.ones(dims, dtype=bool)
    else:
        act = (np.asarray(active).ravel() != 0).reshape(dims, order="F")
    act = np.repeat(np.repeat(act, 2, axis=0), 2, axis=1)

    Z = z_in.reshape((2 * dims[0], 2 * dims[1], 2 * dims[2]), order="F").copy()

    # 1. Top corner below bottom corner of the same cell -> set top = bottom
    tbb = (Z[:, :, 0::2] > Z[:, :, 1::2]) & act
    if np.any(tbb):
        Z[:, :, 0::2] = np.where(tbb, Z[:, :, 1::2], Z[:, :, 0::2])

    # 2. Cell bottom below lower neighbor's top -> set lower top = upper bottom
    if dims[2] > 1:
        bblt = (Z[:, :, 1:-1:2] > Z[:, :, 2::2]) & act[:, :, :-1] & act[:, :, 1:]
        if np.any(bblt):
            Z[:, :, 2::2] = np.where(bblt, Z[:, :, 1:-1:2], Z[:, :, 2::2])

    return Z.ravel(order="F")


def build_corner_pt_nodes(
    grdecl: Dict[str, Any],
    *,
    coincidence_tol: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Construct physical nodal coordinate arrays ``(X, Y, Z)`` of shape ``2*cartDims``.

    Ports ``core/gridprocessing/buildCornerPtNodes.m``.
    """
    tol = 100.0 * np.finfo(np.float64).eps if coincidence_tol is None else abs(float(coincidence_tol))
    nx, ny, nz = [int(v) for v in grdecl["cartDims"]]

    pillar_ix = np.arange((nx + 1) * (ny + 1), dtype=np.intp).reshape(
        (nx + 1, ny + 1), order="F"
    )
    p1 = pillar_ix[:nx, :ny]
    p2 = pillar_ix[1:, :ny]
    p3 = pillar_ix[:nx, 1:]
    p4 = pillar_ix[1:, 1:]

    shape = (2 * nx, 2 * ny, 2 * nz)
    line_ix = np.zeros(shape, dtype=np.intp)
    line_ix[0::2, 0::2, :] = p1[:, :, None]
    line_ix[1::2, 0::2, :] = p2[:, :, None]
    line_ix[0::2, 1::2, :] = p3[:, :, None]
    line_ix[1::2, 1::2, :] = p4[:, :, None]

    lines = np.asarray(grdecl["COORD"], dtype=np.float64).reshape((-1, 6))
    lines = lines[line_ix.ravel(order="F"), :]
    zcorn = np.asarray(grdecl["ZCORN"], dtype=np.float64).ravel()

    collapsed = np.abs(lines[:, 5] - lines[:, 2]) < tol
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (zcorn - lines[:, 2]) / (lines[:, 5] - lines[:, 2])
    t[collapsed] = 0.0

    x_coords = lines[:, 0] + t * (lines[:, 3] - lines[:, 0])
    y_coords = lines[:, 1] + t * (lines[:, 4] - lines[:, 1])

    X = x_coords.reshape(shape, order="F")
    Y = y_coords.reshape(shape, order="F")
    Z = zcorn.reshape(shape, order="F")
    return X, Y, Z


def _is_lefthanded(X: np.ndarray, Y: np.ndarray, Z: np.ndarray) -> bool:
    v1 = np.array([X[-1, 0, 0] - X[0, 0, 0], Y[-1, 0, 0] - Y[0, 0, 0], 0.0], dtype=np.float64)
    v2 = np.array([X[0, -1, 0] - X[0, 0, 0], Y[0, -1, 0] - Y[0, 0, 0], 0.0], dtype=np.float64)
    v3 = np.array([0.0, 0.0, Z[0, 0, -1] - Z[0, 0, 0]], dtype=np.float64)
    return bool(np.dot(np.cross(v1, v2), v3) < 0.0)


def _append_faces(
    acc: Dict[str, List[np.ndarray]],
    neighbors_1: np.ndarray,
    nodes: np.ndarray,
    node_counts: np.ndarray,
    cell_tags: np.ndarray,
) -> None:
    if neighbors_1.shape[0] == 0:
        return
    acc["neighbors"].append(neighbors_1.astype(np.intp, copy=False))
    acc["nodes"].append(nodes.astype(np.intp, copy=False))
    acc["node_counts"].append(node_counts.astype(np.intp, copy=False))
    acc["cell_tags"].append(cell_tags.astype(np.intp, copy=False))


def _find_regular_faces(
    P: np.ndarray,
    B: np.ndarray,
    actnum: np.ndarray,
    tags: Tuple[int, int],
    acc: Dict[str, List[np.ndarray]],
) -> None:
    """Process regular matching i-faces and outer boundaries on i-min / i-max."""
    sx, sy, sz = P.shape
    nx, ny, nz = B.shape

    # Internal matching faces between cell i and i+1
    if nx > 1:
        f_mat = np.column_stack(
            [
                P[1:-1:2, 0::2, 0::2].ravel(order="F"),
                P[1:-1:2, 1::2, 0::2].ravel(order="F"),
                P[1:-1:2, 1::2, 1::2].ravel(order="F"),
                P[1:-1:2, 0::2, 1::2].ravel(order="F"),
            ]
        )
        g_mat = np.column_stack(
            [
                P[2::2, 0::2, 0::2].ravel(order="F"),
                P[2::2, 1::2, 0::2].ravel(order="F"),
                P[2::2, 1::2, 1::2].ravel(order="F"),
                P[2::2, 0::2, 1::2].ravel(order="F"),
            ]
        )
        match_stack = np.all(
            np.all(f_mat == g_mat, axis=1).reshape((nx - 1, ny, nz), order="F"),
            axis=2,
        )
        h = np.repeat(match_stack[:, :, None], nz, axis=2).ravel(order="F")
        c1_int = B[:-1, :, :].ravel(order="F")[h]
        c2_int = B[1:, :, :].ravel(order="F")[h]
        f_int = f_mat[h]
    else:
        c1_int = np.empty(0, dtype=np.intp)
        c2_int = np.empty(0, dtype=np.intp)
        f_int = np.empty((0, 4), dtype=np.intp)

    # Outer boundary faces at i=0 and i=nx-1 (flattened order matches [0, nx-1])
    pi_b = np.array([0, sx - 1], dtype=np.intp)
    f_bnd = np.column_stack(
        [
            P[pi_b][:, 0::2, 0::2].ravel(order="F"),
            P[pi_b][:, 1::2, 0::2].ravel(order="F"),
            P[pi_b][:, 1::2, 1::2].ravel(order="F"),
            P[pi_b][:, 0::2, 1::2].ravel(order="F"),
        ]
    )
    bi_b = np.array([0, nx - 1], dtype=np.intp)
    c_bnd = B[bi_b, :, :].ravel(order="F")
    tag_bnd = np.tile(np.array([tags[0], tags[1]], dtype=np.intp), c_bnd.size // 2)

    f = np.vstack([f_int, f_bnd])
    c1 = np.concatenate([c1_int, np.where(tag_bnd == tags[1], c_bnd, 0)])
    c2 = np.concatenate([c2_int, np.where(tag_bnd == tags[0], c_bnd, 0)])

    act_flat = actnum.ravel(order="F")
    m1 = c1 > 0
    c1[m1] = np.where(act_flat[c1[m1] - 1], c1[m1], 0)
    m2 = c2 > 0
    c2[m2] = np.where(act_flat[c2[m2] - 1], c2[m2], 0)

    keep = ((c1 != 0) | (c2 != 0)) & ~((f[:, 0] == f[:, 3]) & (f[:, 1] == f[:, 2]))
    f = f[keep]
    c1 = c1[keep]
    c2 = c2[keep]
    if c1.size == 0:
        return

    # Drop repeated nodes arising from pinched horizontal edges
    f_drop = f.copy()
    f_drop[f_drop[:, 0] == f_drop[:, 3], 0] = -1
    f_drop[f_drop[:, 1] == f_drop[:, 2], 1] = -1

    valid = f_drop >= 0
    node_counts = np.sum(valid, axis=1)
    nodes_flat = f_drop[valid]

    _append_faces(
        acc,
        np.column_stack([c1, c2]),
        nodes_flat,
        node_counts,
        np.tile(np.array(tags, dtype=np.intp), (c1.size, 1)),
    )


def _overlap(a1: np.ndarray, a2: np.ndarray, b1: np.ndarray, b2: np.ndarray) -> np.ndarray:
    return np.maximum(a1, b1) < np.minimum(a2, b2)


def _do_intersect(za1: np.ndarray, za2: np.ndarray, zb1: np.ndarray, zb2: np.ndarray) -> bool:
    if np.all(za1 == za2) or np.all(zb1 == zb2):
        return False
    return bool(
        max(za1[0], zb1[0]) < min(za2[0], zb2[0])
        or max(za1[1], zb1[1]) < min(za2[1], zb2[1])
        or (za1[0] - zb1[0]) * (za1[1] - zb1[1]) < 0.0
        or (za2[0] - zb2[0]) * (za2[1] - zb2[1]) < 0.0
    )


def _find_connections(za: np.ndarray, zb: np.ndarray) -> np.ndarray:
    """Walk down faulted pillar pair stacks and return overlapping interval pairs ``(ia, jb)``."""
    conns: List[Tuple[int, int]] = []
    n_a = za.shape[0] - 1
    n_b = zb.shape[0] - 1
    j1 = 0
    j2 = 0
    for i in range(n_a):
        j = min(j1, j2)
        while j < n_b and np.any(zb[j] < za[i + 1]):
            if _do_intersect(za[i], za[i + 1], zb[j], zb[j + 1]):
                conns.append((i, j))
            if zb[j, 0] < za[i + 1, 0]:
                j1 = j
            if zb[j, 1] < za[i + 1, 1]:
                j2 = j
            j += 1
    if not conns:
        return np.empty((0, 2), dtype=np.intp)
    return np.asarray(conns, dtype=np.intp)


def _line_intersections(La: np.ndarray, Lb: np.ndarray, coords: np.ndarray) -> np.ndarray:
    z = coords[:, 2]
    za = z[La]
    zb = z[Lb]
    t = (zb[:, 0] - za[:, 0]) / ((za[:, 1] - za[:, 0]) - (zb[:, 1] - zb[:, 0]))
    xa = coords[:, 0][La]
    ya = coords[:, 1][La]
    return np.column_stack(
        [
            (xa[:, 1] - xa[:, 0]) * t + xa[:, 0],
            (ya[:, 1] - ya[:, 0]) * t + ya[:, 0],
            (za[:, 1] - za[:, 0]) * t + za[:, 0],
        ]
    )


def _compute_fault_face_geometry(
    a: np.ndarray,
    b: np.ndarray,
    C: np.ndarray,
    coords: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute clipped polygon corners for intersecting fault faces (ports ``computeFaceGeometry``)."""
    pa = np.column_stack([a[C[:, 0]], a[C[:, 0] + 1]])
    pb = np.column_stack([b[C[:, 1]], b[C[:, 1] + 1]])
    n = pa.shape[0]
    if n == 0:
        return coords, np.empty(0, dtype=np.intp), np.empty(0, dtype=np.intp)

    if np.all(pa == pb):
        return coords, np.full(n, 4, dtype=np.intp), pa.ravel(order="C")

    z = coords[:, 2]
    az = z[pa]
    bz = z[pb]

    choose_b = np.column_stack([az[:, :2] < bz[:, :2], az[:, 2:4] > bz[:, 2:4]])
    I = np.where(choose_b, pb, pa)

    PP = np.vstack([pa[:, :2], pa[:, 2:4], pa[:, :2], pa[:, 2:4]])
    QQ = np.vstack([pb[:, :2], pb[:, 2:4], pb[:, 2:4], pb[:, :2]])
    cross_mask = ((z[PP[:, 0]] - z[QQ[:, 0]]) * (z[PP[:, 1]] - z[QQ[:, 1]])) < 0.0

    f_pts = np.full((n * 4,), -1, dtype=np.intp)
    if np.any(cross_mask):
        Q = _line_intersections(PP[cross_mask], QQ[cross_mask], coords)
        u_pts, inv = np.unique(Q, axis=0, return_inverse=True)
        base = coords.shape[0]
        coords = np.vstack([coords, u_pts])
        f_pts[cross_mask] = inv + base
    f_col = f_pts.reshape((n, 4), order="F")

    J = np.full((n, 8), -1, dtype=np.intp)
    I_clean = I.copy()
    I_clean[I_clean[:, 0] == I_clean[:, 2], 0] = -1
    I_clean[I_clean[:, 1] == I_clean[:, 3], 1] = -1
    J[:, [0, 2, 4, 6]] = I_clean[:, [0, 1, 3, 2]]
    J[:, 1] = f_col[:, 0]
    J[:, 5] = f_col[:, 1]

    has_botA_topB = f_col[:, 2] >= 0
    has_topA_botB = f_col[:, 3] >= 0

    left1 = az[:, 0] > bz[:, 2]
    m1 = has_botA_topB & left1
    J[m1, 0] = -1
    J[m1, 6] = -1
    J[m1, 7] = f_col[m1, 2]

    m2 = has_botA_topB & (~left1)
    J[m2, 2] = -1
    J[m2, 4] = -1
    J[m2, 3] = f_col[m2, 2]

    left2 = bz[:, 0] > az[:, 2]
    m4 = has_topA_botB & left2
    J[m4, 0] = -1
    J[m4, 6] = -1
    J[m4, 7] = f_col[m4, 3]

    m3 = has_topA_botB & (~left2)
    J[m3, 2] = -1
    J[m3, 4] = -1
    J[m3, 3] = f_col[m3, 3]

    # Compress out -1 placeholders and consecutive duplicate nodes per row
    node_counts = np.zeros(n, dtype=np.intp)
    corner_chunks: List[np.ndarray] = []
    for row_idx in range(n):
        row = J[row_idx]
        row = row[row >= 0]
        if row.size > 1:
            row, _ = rlencode(row)
        node_counts[row_idx] = row.size
        corner_chunks.append(row)

    corners = np.concatenate(corner_chunks) if corner_chunks else np.empty(0, dtype=np.intp)
    return coords, node_counts, corners


def _find_fault_faces(
    P: np.ndarray,
    B: np.ndarray,
    actnum: np.ndarray,
    tags: Tuple[int, int],
    coords: np.ndarray,
    acc: Dict[str, List[np.ndarray]],
) -> np.ndarray:
    """Process faulted (non-matching) pillar-pair stacks in i-direction."""
    if P.shape[0] < 4:
        return coords

    # Permute to (k, i, j) so k runs fastest inside each pillar pair stack
    Pk = P.transpose(2, 0, 1)
    Bk = B.transpose(2, 0, 1)
    sk, si, sj = Pk.shape
    _, bi, bj = Bk.shape

    a_all = np.column_stack(
        [
            Pk[:, 1:-1:2, 0::2].ravel(order="F"),
            Pk[:, 1:-1:2, 1::2].ravel(order="F"),
        ]
    )
    b_all = np.column_stack(
        [
            Pk[:, 2::2, 0::2].ravel(order="F"),
            Pk[:, 2::2, 1::2].ravel(order="F"),
        ]
    )
    cA_all = Bk[:, : bi - 1, :].ravel(order="F")
    cB_all = Bk[:, 1:bi, :].ravel(order="F")

    sz2 = (sk, si // 2 - 1, sj // 2)
    stack_match = np.all(
        np.all(a_all == b_all, axis=1).reshape(sz2, order="F"),
        axis=0,
    )
    if np.all(stack_match):
        return coords

    h = np.repeat(stack_match[None, :, :], sk, axis=0).ravel(order="F")
    h_cells = np.repeat(stack_match[None, :, :], sk // 2, axis=0).ravel(order="F")

    a = a_all[~h]
    b = b_all[~h]
    cA = cA_all[~h_cells]
    cB = cB_all[~h_cells]

    dz = float(np.max(coords[:, 2]) - np.min(coords[:, 2]) + 1.0)
    aux_z = np.arange(1, sz2[1] * sz2[2] + 1, dtype=np.float64).reshape(sz2[1:], order="F") * dz
    dZ_stack = np.repeat(aux_z[None, :, :], sk, axis=0).ravel(order="F")[~h]

    act_flat = actnum.ravel(order="F")
    act_a = act_flat[cA - 1] != 0
    act_b = act_flat[cB - 1] != 0
    ind_a = np.repeat(act_a, 2)
    ind_b = np.repeat(act_b, 2)

    a = a[ind_a]
    b = b[ind_b]
    cA = cA[act_a]
    cB = cB[act_b]
    if cA.size == 0 and cB.size == 0:
        return coords

    dZa = np.column_stack([dZ_stack[ind_a], dZ_stack[ind_a]])
    dZb = np.column_stack([dZ_stack[ind_b], dZ_stack[ind_b]])

    z = coords[:, 2]
    za = z[a] + dZa
    zb = z[b] + dZb
    C = _find_connections(za, zb)
    if C.shape[0] == 0:
        return coords

    ka = np.zeros(max(a.shape[0] - 1, 0), dtype=np.intp)
    ka[0::2] = cA
    kb = np.zeros(max(b.shape[0] - 1, 0), dtype=np.intp)
    kb[0::2] = cB

    new_neigh = np.column_stack([ka[C[:, 0]], kb[C[:, 1]]])
    keep = np.any(new_neigh != 0, axis=1)
    new_neigh = new_neigh[keep]
    C = C[keep]
    if new_neigh.shape[0] == 0:
        return coords

    coords, node_counts, corners = _compute_fault_face_geometry(a, b, C, coords)
    _append_faces(
        acc,
        new_neigh,
        corners,
        node_counts,
        np.tile(np.array(tags, dtype=np.intp), (new_neigh.shape[0], 1)),
    )
    return coords


def _find_vertical_faces(
    P: np.ndarray,
    B: np.ndarray,
    actnum: np.ndarray,
    tags: Tuple[int, int],
    acc: Dict[str, List[np.ndarray]],
) -> None:
    """Process k-faces with automatic merging across pinched layers."""
    Pk = P.transpose(2, 0, 1)
    f_all = np.column_stack(
        [
            Pk[:, 0::2, 0::2].ravel(order="F"),
            Pk[:, 1::2, 0::2].ravel(order="F"),
            Pk[:, 1::2, 1::2].ravel(order="F"),
            Pk[:, 0::2, 1::2].ravel(order="F"),
        ]
    )
    faces, counts = rlencode(f_all)

    b_act = np.where(actnum, B, 0).transpose(2, 0, 1).ravel(order="F")
    c = np.zeros(2 * b_act.size + 1, dtype=np.intp)
    c[1::2] = b_act

    pos = np.concatenate((np.zeros(1, dtype=np.intp), np.cumsum(counts, dtype=np.intp)))
    p = c[pos]
    new_neigh = np.column_stack([p[:-1], p[1:]])
    keep = np.any(new_neigh != 0, axis=1)
    new_neigh = new_neigh[keep]
    faces = faces[keep]
    if new_neigh.shape[0] == 0:
        return

    _append_faces(
        acc,
        new_neigh,
        faces.ravel(order="C"),
        np.full(new_neigh.shape[0], 4, dtype=np.intp),
        np.tile(np.array(tags, dtype=np.intp), (new_neigh.shape[0], 1)),
    )


def process_grdecl(
    grdecl: Dict[str, Any],
    *,
    check_grid: bool = True,
    repair_zcorn: bool = False,
) -> Grid:
    """Construct an unstructured 3D ``Grid`` from a corner-point ``COORD/ZCORN`` deck.

    Ports ``core/gridprocessing/processGRDECL.m``.
    """
    nx, ny, nz = [int(v) for v in grdecl["cartDims"]]
    n_cart = nx * ny * nz

    act_in = grdecl.get("ACTNUM")
    zcorn = np.asarray(grdecl["ZCORN"], dtype=np.float64).ravel()
    if repair_zcorn:
        zcorn = check_and_repair_zcorn(zcorn, (nx, ny, nz), active=act_in)

    tmp_grdecl = {
        "cartDims": (nx, ny, nz),
        "COORD": grdecl["COORD"],
        "ZCORN": zcorn,
    }
    X, Y, Z = build_corner_pt_nodes(tmp_grdecl)

    if act_in is None:
        act_3d = np.ones((nx, ny, nz), dtype=bool)
    else:
        act_3d = (np.asarray(act_in).ravel() != 0).reshape((nx, ny, nz), order="F")

    reverse_axis = np.zeros(3, dtype=bool)
    a2 = np.repeat(np.repeat(np.repeat(act_3d, 2, axis=0), 2, axis=1), 2, axis=2)
    z_masked = np.where(a2, Z, np.nan)
    with np.errstate(invalid="ignore"):
        dz = np.diff(z_masked, axis=2)
        if not np.any(dz > 0.0):
            Z = -Z
            z_masked = np.where(a2, Z, np.nan)
            dz = np.diff(z_masked, axis=2)
            reverse_axis[2] = True

        if np.any(dz < 0.0):
            raise ValueError(
                "Non-monotonous corner-point depths detected; pass repair_zcorn=True."
            )

    if _is_lefthanded(X, Y, Z):
        Y = -Y
        reverse_axis[1] = True

    # Auxiliary top and bottom buffer layers for fault boundary handling
    minz = float(np.nanmin(Z))
    maxz = float(np.nanmax(Z))
    e = np.zeros_like(Z[:, :, 0])
    top = np.stack([minz - 2.0 + e, minz - 1.0 + e], axis=2)
    bottom = np.stack([maxz + 1.0 + e, maxz + 2.0 + e], axis=2)
    Z_pad = np.concatenate([top, Z, bottom], axis=2)
    z_idx = [0, 0] + list(range(Z.shape[2])) + [Z.shape[2] - 1, Z.shape[2] - 1]
    X_pad = X[:, :, z_idx]
    Y_pad = Y[:, :, z_idx]

    X_pad = np.where(np.isnan(X_pad), np.inf, X_pad)
    Y_pad = np.where(np.isnan(Y_pad), np.inf, Y_pad)

    ext_layer = np.ones((nx, ny, 1), dtype=bool)
    act_pad = np.concatenate([ext_layer, act_3d, ext_layer], axis=2)

    zyx = np.column_stack(
        [
            Z_pad.ravel(order="F"),
            Y_pad.ravel(order="F"),
            X_pad.ravel(order="F"),
        ]
    )
    coords_zyx, inv = np.unique(zyx, axis=0, return_inverse=True)
    coords = coords_zyx[:, ::-1].copy()

    P = inv.reshape(Z_pad.shape, order="F")
    nz_pad = nz + 2
    B = np.arange(1, nx * ny * nz_pad + 1, dtype=np.intp).reshape((nx, ny, nz_pad), order="F")

    acc: Dict[str, List[np.ndarray]] = {
        "neighbors": [],
        "nodes": [],
        "node_counts": [],
        "cell_tags": [],
    }

    # I-faces
    _find_regular_faces(P, B, act_pad, (FACE_WEST, FACE_EAST), acc)
    coords = _find_fault_faces(P, B, act_pad, (FACE_WEST, FACE_EAST), coords, acc)

    # J-faces via axis permutation on P and B (keep act_pad unpermuted so c1/c2 match!)
    P_t = P.transpose(1, 0, 2)
    B_t = B.transpose(1, 0, 2)
    _find_regular_faces(P_t, B_t, act_pad, (FACE_SOUTH, FACE_NORTH), acc)
    coords = _find_fault_faces(P_t, B_t, act_pad, (FACE_SOUTH, FACE_NORTH), coords, acc)

    # K-faces
    _find_vertical_faces(P, B, act_pad, (FACE_TOP, FACE_BOTTOM), acc)

    neighbors_1 = np.vstack(acc["neighbors"])
    node_counts = np.concatenate(acc["node_counts"])
    face_nodes = np.concatenate(acc["nodes"])
    cell_tags = np.vstack(acc["cell_tags"])
    node_pos = np.concatenate(
        (np.zeros(1, dtype=np.intp), np.cumsum(node_counts, dtype=np.intp))
    )

    # Fix J-face node order caused by (i, j) transpose
    j_mask = np.any((cell_tags == FACE_SOUTH) | (cell_tags == FACE_NORTH), axis=1)
    for f_idx in np.flatnonzero(j_mask):
        s0, s1 = int(node_pos[f_idx]), int(node_pos[f_idx + 1])
        face_nodes[s0:s1] = face_nodes[s0:s1][::-1]

    # Deactivate auxiliary layers and construct Cells CSR
    act_pad[:, :, 0] = False
    act_pad[:, :, -1] = False

    nc_pad = nx * ny * nz_pad
    nf_all = neighbors_1.shape[0]

    # Build cells.faces matching buildCellFaces in processGRDECL.m
    n_flat = neighbors_1.ravel(order="F")
    tags_flat = cell_tags[:, ::-1].ravel(order="F")
    hf = np.flatnonzero(n_flat > 0)
    f_rep = np.tile(np.arange(nf_all, dtype=np.intp), 2)[hf]
    c_rep = n_flat[hf] - 1
    sort_key = c_rep * nf_all + f_rep
    order = np.argsort(sort_key, kind="mergesort")

    cell_faces = np.column_stack([f_rep[order], tags_flat[hf[order]]])
    num_faces = np.bincount(c_rep, minlength=nc_pad).astype(np.intp)
    cell_face_pos = np.concatenate(
        (np.zeros(1, dtype=np.intp), np.cumsum(num_faces, dtype=np.intp))
    )

    G_full = Grid(
        cells=Cells(
            num=nc_pad,
            face_pos=cell_face_pos,
            faces=cell_faces,
            index_map=np.arange(nc_pad, dtype=np.intp),
        ),
        faces=Faces(
            num=nf_all,
            node_pos=node_pos,
            nodes=face_nodes,
            neighbors=neighbors_1 - 1,
            tag=np.zeros(nf_all, dtype=np.intp),
        ),
        nodes=Nodes(num=coords.shape[0], coords=coords),
        cart_dims=(nx, ny, nz_pad),
        griddim=3,
        type=["processGRDECL"],
    )

    to_remove = (~act_pad.ravel(order="F")) | (num_faces == 0)
    G = remove_cells(G_full, to_remove)
    G.cells.index_map = G.cells.index_map - nx * ny
    G.cart_dims = (nx, ny, nz)
    G.type = ["processGRDECL"]

    if check_grid and G.cells.num > 0:
        if not np.all(np.diff(G.cells.face_pos) > 3):
            raise ValueError("Degenerate corner-point cell with <= 3 faces detected.")
        if not np.all(np.diff(G.faces.node_pos) > 2):
            raise ValueError("Degenerate corner-point face with <= 2 nodes detected.")
        if not np.all(np.isfinite(G.nodes.coords)):
            raise ValueError("Non-finite coordinates remain in processed corner-point grid.")

    G.nodes.coords[:, reverse_axis] = -G.nodes.coords[:, reverse_axis]
    if int(np.sum(reverse_axis)) % 2 == 1:
        for f_idx in range(G.faces.num):
            s0, s1 = int(G.faces.node_pos[f_idx]), int(G.faces.node_pos[f_idx + 1])
            G.faces.nodes[s0:s1] = G.faces.nodes[s0:s1][::-1]

    return G


def _extract_tensor_deltas(grd: Dict[str, Any], dims: Tuple[int, int, int]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract 1D ``(dxv, dyv, dzv)`` vectors from ``DX/DY/DZ`` or ``DXV/DYV/DZV``."""
    nx, ny, nz = dims
    out: List[np.ndarray] = []
    for axis, name in enumerate(("X", "Y", "Z")):
        duv = f"D{name}V"
        du = f"D{name}"
        if duv in grd:
            out.append(np.asarray(grd[duv], dtype=np.float64).ravel())
            continue

        arr = np.asarray(grd[du], dtype=np.float64).reshape(dims, order="F")
        if axis == 0:
            v = arr[:, 0, 0]
            if not np.allclose(arr, v[:, None, None], rtol=1e-12, atol=1e-12):
                raise ValueError("DX varies across Y/Z; only tensor-product grids are supported for block-centered decks.")
        elif axis == 1:
            v = arr[0, :, 0]
            if not np.allclose(arr, v[None, :, None], rtol=1e-12, atol=1e-12):
                raise ValueError("DY varies across X/Z; only tensor-product grids are supported for block-centered decks.")
        else:
            v = arr[0, 0, :]
            if not np.allclose(arr, v[None, None, :], rtol=1e-12, atol=1e-12):
                raise ValueError("DZ varies across X/Y; only tensor-product grids are supported for block-centered decks.")
        out.append(v.copy())
    return out[0], out[1], out[2]


def init_eclipse_grid(
    deck: Dict[str, Any],
    *,
    remove_zero_pv: bool = False,
) -> Grid:
    """Construct a 3D simulation grid from an Eclipse deck ``GRID`` section.

    Ports ``model-io/deckformat/grid/initEclipseGrid.m``.
    """
    grd = deck["GRID"]
    dims = tuple(int(v) for v in deck["RUNSPEC"]["cartDims"])
    nx, ny, nz = dims

    if "COORD" in grd and "ZCORN" in grd:
        G = process_grdecl(
            {"cartDims": dims, **{k: v for k, v in grd.items() if k != "cartDims"}},
            repair_zcorn=True,
        )
    elif all(k in grd for k in ("DXV", "DYV", "DZV")):
        dxv = np.asarray(grd["DXV"], dtype=np.float64).ravel()
        dyv = np.asarray(grd["DYV"], dtype=np.float64).ravel()
        dzv = np.asarray(grd["DZV"], dtype=np.float64).ravel()
        depthz = (
            np.asarray(grd["DEPTHZ"], dtype=np.float64).ravel()
            if "DEPTHZ" in grd
            else np.zeros((nx + 1) * (ny + 1), dtype=np.float64)
        )
        G = tensor_grid(
            np.concatenate(([0.0], np.cumsum(dxv))),
            np.concatenate(([0.0], np.cumsum(dyv))),
            np.concatenate(([0.0], np.cumsum(dzv))),
            depthz=depthz,
        )
        if "ACTNUM" in grd:
            G = extract_subgrid(G, np.asarray(grd["ACTNUM"]).ravel() > 0)
    elif all(k in grd for k in ("DX", "DY", "DZ")):
        dxv, dyv, dzv = _extract_tensor_deltas(grd, dims)
        if "TOPS" in grd:
            tops = np.asarray(grd["TOPS"], dtype=np.float64).ravel()
            top_layer = tops[: nx * ny]
            if not np.allclose(top_layer, top_layer[0], rtol=1e-12, atol=1e-12):
                raise ValueError("Block-centered grids only support constant TOPS.")
            depthz = np.full((nx + 1) * (ny + 1), float(top_layer[0]), dtype=np.float64)
        else:
            depthz = np.zeros((nx + 1) * (ny + 1), dtype=np.float64)
        G = tensor_grid(
            np.concatenate(([0.0], np.cumsum(dxv))),
            np.concatenate(([0.0], np.cumsum(dyv))),
            np.concatenate(([0.0], np.cumsum(dzv))),
            depthz=depthz,
        )
        if "ACTNUM" in grd:
            G = extract_subgrid(G, np.asarray(grd["ACTNUM"]).ravel() > 0)
    else:
        raise ValueError("Unsupported grid definition in Eclipse GRID section.")

    if remove_zero_pv:
        mask = np.ones(nx * ny * nz, dtype=bool)
        for key in ("PORO", "PORV", "NTG", "MULTPV"):
            if key in grd:
                mask &= np.asarray(grd[key], dtype=np.float64).ravel() > 0.0
        G = extract_subgrid(G, mask[G.cells.index_map])

    return G


def init_eclipse_rock(deck: Dict[str, Any]) -> Rock:
    """Extract un-compressed global ``Rock`` properties from an Eclipse deck.

    Ports ``model-io/deckformat/params/rock/initEclipseRock.m``.
    """
    grd = deck["GRID"]
    dims = tuple(int(v) for v in deck["RUNSPEC"]["cartDims"])
    nc = int(np.prod(dims))

    kx = grd.get("PERMX", grd.get("PERMXX"))
    ky = grd.get("PERMY", grd.get("PERMYY"))
    kz = grd.get("PERMZ", grd.get("PERMZZ"))

    if kx is None and ky is None and kz is None:
        raise ValueError("Eclipse GRID section does not contain permeability data.")

    base = kx if kx is not None else (ky if ky is not None else kz)
    kx_arr = np.asarray(base if kx is None else kx, dtype=np.float64).ravel()
    ky_arr = np.asarray(kx_arr if ky is None else ky, dtype=np.float64).ravel()
    kz_arr = np.asarray(kx_arr if kz is None else kz, dtype=np.float64).ravel()

    kxy = grd.get("PERMXY", grd.get("PERMYX"))
    kxz = grd.get("PERMXZ", grd.get("PERMZX"))
    kyz = grd.get("PERMYZ", grd.get("PERMZY"))

    if kxy is not None or kxz is not None or kyz is not None:
        zeros = np.zeros(nc, dtype=np.float64)
        perm = np.column_stack(
            [
                kx_arr,
                zeros if kxy is None else np.asarray(kxy, dtype=np.float64).ravel(),
                zeros if kxz is None else np.asarray(kxz, dtype=np.float64).ravel(),
                ky_arr,
                zeros if kyz is None else np.asarray(kyz, dtype=np.float64).ravel(),
                kz_arr,
            ]
        )
    elif np.array_equal(kx_arr, ky_arr) and np.array_equal(kx_arr, kz_arr):
        perm = kx_arr.reshape(-1, 1)
    else:
        perm = np.column_stack([kx_arr, ky_arr, kz_arr])

    poro = np.asarray(grd.get("PORO", np.ones(nc, dtype=np.float64)), dtype=np.float64).ravel()
    ntg = (
        np.asarray(grd["NTG"], dtype=np.float64).ravel()
        if "NTG" in grd
        else None
    )

    mults: Dict[str, np.ndarray] = {}
    for axis in ("x", "y", "z"):
        for suffix in ("", "_"):
            key = f"MULT{axis.upper()}{suffix}"
            if key in grd:
                mults[f"{axis}{suffix}"] = np.asarray(grd[key], dtype=np.float64).ravel()

    cr = None
    pref = None
    if "ROCK" in deck.get("PROPS", {}):
        rk = np.asarray(deck["PROPS"]["ROCK"], dtype=np.float64)
        pref = rk[:, 0].copy()
        cr = np.where(np.isnan(rk[:, 1]), 0.0, rk[:, 1])

    # Build Rock directly without triggering warnings on inactive zero-poro cells
    return Rock(
        perm=perm.copy(),
        poro=poro.copy(),
        ntg=None if ntg is None else ntg.copy(),
        cr=cr,
        pref=pref,
        multipliers=mults if mults else None,
    )


__all__ = [
    "check_and_repair_zcorn",
    "build_corner_pt_nodes",
    "process_grdecl",
    "init_eclipse_grid",
    "init_eclipse_rock",
]
