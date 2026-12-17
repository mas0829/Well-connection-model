"""TPFA half-transmissibility computation.

Ports ``core/solvers/computeTrans.m`` from MRST-2026a.
"""

from __future__ import annotations

from typing import Any, Mapping, Optional

import numpy as np

from pymrst.core.grid import Grid, grid_cell_no
from pymrst.core.rock import Rock, perm_tensor
from pymrst.utils import rldecode

ArrayLike = Any


def _cell_geometry(
    G: Grid,
    cell_centers: Optional[ArrayLike],
    cell_face_centers: Optional[ArrayLike],
) -> tuple:
    """Compute centroid-to-face vectors ``C``, outward normals ``N``, and ``cell_no``."""
    if G.faces.normals is None:
        raise ValueError("Grid must have face normals; call compute_geometry(G) first.")
    if cell_centers is None and G.cells.centroids is None:
        raise ValueError("Grid must have cell centroids; call compute_geometry(G) first.")
    if cell_face_centers is None and G.faces.centroids is None:
        raise ValueError("Grid must have face centroids; call compute_geometry(G) first.")

    cell_no = grid_cell_no(G)
    cf = G.cells.faces[:, 0]

    cc = G.cells.centroids if cell_centers is None else np.asarray(cell_centers, dtype=np.float64)
    fc = (
        G.faces.centroids[cf]
        if cell_face_centers is None
        else np.asarray(cell_face_centers, dtype=np.float64)
    )
    C = fc - cc[cell_no]

    sgn = 2.0 * (cell_no == G.faces.neighbors[cf, 0]).astype(np.float64) - 1.0
    N = sgn[:, None] * G.faces.normals[cf]
    return C, N, cell_no


def _htrans_xyz(
    G: Grid,
    rock: Rock,
    cell_centers: Optional[ArrayLike],
    cell_face_centers: Optional[ArrayLike],
) -> np.ndarray:
    """Compute half-transmissibilities in global ``xyz`` permeability coordinates."""
    C, N, cell_no = _cell_geometry(G, cell_centers, cell_face_centers)
    K, r_idx, c_idx = perm_tensor(rock, G.griddim)
    if K.shape[0] != G.cells.num:
        raise ValueError(
            f"Permeability must be defined in active cells only: got {K.shape[0]}, "
            f"expected {G.cells.num}."
        )

    T = np.zeros(cell_no.size, dtype=np.float64)
    for k in range(r_idx.size):
        T += C[:, r_idx[k]] * K[cell_no, k] * N[:, c_idx[k]]
    T /= np.sum(C * C, axis=1)
    return T


def _htrans_local(
    G: Grid,
    rock: Rock,
    cell_centers: Optional[ArrayLike],
    cell_face_centers: Optional[ArrayLike],
) -> np.ndarray:
    """Compute half-transmissibilities in grid-local ``loc_xyz`` coordinates."""
    perm = np.asarray(rock.perm, dtype=np.float64)
    if perm.shape[1] == 1:
        perm = np.tile(perm, (1, G.griddim))
    if perm.shape[1] != len(G.cart_dims):
        raise ValueError(
            "Permeability coordinate system 'loc_xyz' is only valid for diagonal tensors."
        )
    if perm.shape[0] != G.cells.num:
        raise ValueError(
            f"Permeability must be defined in active cells only: got {perm.shape[0]}, "
            f"expected {G.cells.num}."
        )

    C, N, cell_no = _cell_geometry(G, cell_centers, cell_face_centers)
    dim = (G.cells.faces[:, 1] - 1) // 2
    T = perm[cell_no, dim] * np.sum(C * N, axis=1) / np.sum(C * C, axis=1)
    return T


def _handle_ntg(T: np.ndarray, rock: Rock, G: Grid) -> np.ndarray:
    """Scale horizontal half-transmissibilities by ``rock.ntg`` when present."""
    if rock.ntg is not None and G.cells.faces.shape[1] == 2:
        cell_no = grid_cell_no(G)
        dim = (G.cells.faces[:, 1] - 1) // 2
        mult = rock.ntg[cell_no].copy()
        mult[dim == 2] = 1.0  # Keep vertical (Z: tags 5, 6 -> dim=2) unscaled
        T = mult * T
    return T


def _get_multipliers(G: Grid, grdecl: Mapping[str, Any]) -> np.ndarray:
    """Extract directional half-face multipliers from ``grdecl.MULT{X,Y,Z}``."""
    multipliers = np.ones(G.cells.faces.shape[0], dtype=np.float64)
    vecs = []
    dirs = []

    cart_dims = tuple(int(d) for d in G.cart_dims)
    for key, pos_tag, neg_tag, axis in (
        ("MULTX", 2, 1, 0),
        ("MULTY", 4, 3, 1),
        ("MULTZ", 6, 5, 2),
    ):
        if key in grdecl and grdecl[key] is not None and axis < len(cart_dims):
            raw = np.asarray(grdecl[key], dtype=np.float64).ravel(order="F")
            vecs.append(raw)
            dirs.append(pos_tag)

            mult = np.ones(cart_dims, dtype=np.float64)
            mx = raw.reshape(cart_dims, order="F")
            sl_dst = [slice(None)] * len(cart_dims)
            sl_src = [slice(None)] * len(cart_dims)
            sl_dst[axis] = slice(1, None)
            sl_src[axis] = slice(0, -1)
            mult[tuple(sl_dst)] = mx[tuple(sl_src)]
            vecs.append(mult.ravel(order="F"))
            dirs.append(neg_tag)

    if vecs:
        nf_per_cell = np.diff(G.cells.face_pos)
        cfind = np.cumsum(nf_per_cell)
        for vec, dtag in zip(vecs, dirs):
            mask = G.cells.faces[:, 1] == dtag
            b = np.cumsum(mask.astype(np.intp))
            prev = np.concatenate((np.zeros(1, dtype=np.intp), b[cfind[:-1] - 1]))
            numf = b[cfind - 1] - prev
            multipliers[mask] = rldecode(vec[G.cells.index_map], numf)

    return multipliers


def compute_trans(
    G: Grid,
    rock: Rock,
    *,
    k_system: str = "xyz",
    cell_centers: Optional[ArrayLike] = None,
    cell_face_centers: Optional[ArrayLike] = None,
    fix_negative: bool = True,
    grdecl: Optional[Mapping[str, Any]] = None,
) -> np.ndarray:
    """Compute one-sided TPFA half-transmissibilities for every half-face of ``G``."""
    key = k_system.lower()
    if key == "xyz":
        T = _htrans_xyz(G, rock, cell_centers, cell_face_centers)
    elif key == "loc_xyz":
        T = _htrans_local(G, rock, cell_centers, cell_face_centers)
    else:
        raise ValueError(f"Unknown permeability coordinate system {k_system!r}.")

    if fix_negative:
        neg = T < 0.0
        if np.any(neg):
            T = T.copy()
            T[neg] = -T[neg]

    T = _handle_ntg(T, rock, G)

    if grdecl is not None:
        T = T * _get_multipliers(G, grdecl)

    return T


__all__ = ["compute_trans"]
