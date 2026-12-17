"""Well definitions and Peaceman well index computation.

Ports ``core/utils/cellDims.m``, ``core/utils/computeWellIndex.m``,
``core/params/wells_and_bc/addWell.m``, and
``core/params/wells_and_bc/verticalWell.m`` from MRST-2026a.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any, List, Optional, Tuple

import numpy as np

from pymrst.core.grid import Grid
from pymrst.core.rock import Rock
from pymrst.units import gravity
from pymrst.utils import mcolon

ArrayLike = Any

_MIXED_WELL_TABLE_RATIO = np.array(
    [1, 2, 3, 4, 5, 8, 9, 16, 17, 32, 33, 64, 65], dtype=np.float64
)
_MIXED_WELL_TABLE_CONST = np.array(
    [0.292, 0.278, 0.262, 0.252, 0.244, 0.231, 0.229, 0.220, 0.219, 0.213, 0.213, 0.210, 0.210],
    dtype=np.float64,
)


@dataclass
class Well:
    """Perforated well definition matching MRST's well struct fields."""

    cells: np.ndarray
    type: str
    val: float
    r: np.ndarray
    dir: List[str]
    rR: Optional[np.ndarray]
    WI: np.ndarray
    dZ: np.ndarray
    name: str
    compi: np.ndarray
    ref_depth: float
    sign: int
    status: bool
    cstatus: np.ndarray
    lims: Optional[dict] = None
    heel: Optional[Any] = None


def cell_dims(G: Grid, cells: ArrayLike) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute bounding-box physical cell extents ``(dx, dy, dz)``."""
    ix = np.asarray(cells, dtype=np.intp).ravel()
    n = int(ix.size)
    dx = np.zeros(n, dtype=np.float64)
    dy = np.zeros(n, dtype=np.float64)
    dz = np.zeros(n, dtype=np.float64)

    ixc = G.cells.face_pos
    ixf = G.faces.node_pos
    sdim = G.nodes.coords.shape[1]
    if sdim > 2 and G.cells.volumes is None:
        raise ValueError("cell_dims in 3D requires G.cells.volumes; call compute_geometry(G).")

    for k in range(n):
        c = int(ix[k])
        f = G.cells.faces[ixc[c] : ixc[c + 1], 0]
        e = mcolon(ixf[f], ixf[f + 1] - 1)
        nodes = np.unique(G.faces.nodes[e])
        coords = G.nodes.coords[nodes]

        mins = np.min(coords, axis=0)
        maxs = np.max(coords, axis=0)
        dx[k] = maxs[0] - mins[0]
        dy[k] = (maxs[1] - mins[1]) if sdim > 1 else 1.0
        dz[k] = (G.cells.volumes[c] / (dx[k] * dy[k])) if sdim > 2 else 1.0

    return dx, dy, dz


def _well_constant(d1: np.ndarray, d2: np.ndarray, inner_product: str) -> Any:
    """Return Peaceman well constant ``w_c`` for TPFA or mimetic inner products."""
    ip = inner_product.lower()
    if ip in ("ip_tpf", "ip_quasitpf"):
        return 0.14
    if ip in ("ip_rt", "ip_simple", "ip_quasirt"):
        ratio = np.maximum(np.round(d1 / d2), np.round(d2 / d1))
        # Linear extrapolation beyond endpoints matching MATLAB interp1(...,'linear','extrap')
        wc = np.interp(ratio, _MIXED_WELL_TABLE_RATIO, _MIXED_WELL_TABLE_CONST)
        return wc
    raise ValueError(f"Unknown inner product {inner_product!r}.")


def _extract_diag_perm(G: Grid, rock: Rock, cells: np.ndarray) -> np.ndarray:
    """Extract 3-component diagonal permeability ``[kx, ky, kz]`` for well cells."""
    if rock is None or rock.perm is None:
        raise ValueError("rock must include permeability data.")
    perm = rock.perm
    nk = perm.shape[1]

    if G.griddim == 1:
        return np.tile(perm[cells, 0:1], (1, 3))
    if G.griddim == 2:
        if nk == 1:
            p = np.tile(perm[cells, 0:1], (1, 2))
        elif nk == 2:
            p = perm[cells, :]
        else:
            p = perm[cells][:, [0, 2]]
        with np.errstate(divide="ignore", invalid="ignore"):
            pz = 1.0 / (1.0 / p[:, 0] + 1.0 / p[:, 1])
        return np.column_stack([p, pz])
    if G.griddim == 3:
        if nk == 1:
            return np.tile(perm[cells, 0:1], (1, 3))
        if nk == 3:
            return perm[cells, :]
        return perm[cells][:, [0, 3, 5]]
    raise ValueError(f"Unable to compute well index for {G.griddim}D grid.")


def _normalize_dir(direction: Any, n: int) -> List[str]:
    """Normalize well direction specification into a length-``n`` list of ``'x'/'y'/'z'``."""
    if isinstance(direction, str):
        s = direction.lower()
        if len(s) == 1:
            if s not in ("x", "y", "z"):
                raise ValueError(f"Unsupported well direction {s!r}.")
            return [s] * n
        if len(s) == n:
            chars = list(s)
        else:
            raise ValueError(f"Well direction string length ({len(s)}) must be 1 or {n}.")
    else:
        chars = [str(d).lower() for d in direction]
        if len(chars) == 1:
            chars = chars * n
        elif len(chars) != n:
            raise ValueError(f"Well direction length ({len(chars)}) must be 1 or {n}.")

    for ch in chars:
        if ch not in ("x", "y", "z"):
            raise ValueError(f"Unsupported well direction {ch!r}.")
    return chars


def compute_well_index(
    G: Grid,
    rock: Rock,
    radius: ArrayLike,
    cells: ArrayLike,
    *,
    direction: Any = "z",
    subset: Optional[ArrayLike] = None,
    cell_dims_arr: Optional[ArrayLike] = None,
    inner_product: str = "ip_tpf",
    skin: ArrayLike = 0.0,
    kh: ArrayLike = -1.0,
) -> np.ndarray:
    """Compute Peaceman connection transmissibility factors (well indices)."""
    c_arr = np.asarray(cells, dtype=np.intp).ravel()
    nc = int(c_arr.size)

    r_arr = np.asarray(radius, dtype=np.float64).ravel()
    if r_arr.size == 1:
        r_arr = np.full(nc, float(r_arr[0]), dtype=np.float64)
    elif r_arr.size != nc:
        raise ValueError(f"radius length ({r_arr.size}) must be 1 or {nc}.")

    skin_arr = np.asarray(skin, dtype=np.float64).ravel()
    if skin_arr.size == 1:
        skin_arr = np.full(nc, float(skin_arr[0]), dtype=np.float64)
    elif skin_arr.size != nc:
        raise ValueError(f"skin length ({skin_arr.size}) must be 1 or {nc}.")

    kh_arr = np.asarray(kh, dtype=np.float64).ravel()
    if kh_arr.size == 1:
        kh_arr = np.full(nc, float(kh_arr[0]), dtype=np.float64)
    elif kh_arr.size != nc:
        raise ValueError(f"kh length ({kh_arr.size}) must be 1 or {nc}.")

    if cell_dims_arr is not None:
        cd = np.asarray(cell_dims_arr, dtype=np.float64)
        if cd.shape[0] == G.cells.num:
            dx, dy, dz = cd[c_arr, 0], cd[c_arr, 1], cd[c_arr, 2]
        elif cd.shape[0] == nc:
            dx, dy, dz = cd[:, 0], cd[:, 1], cd[:, 2]
        else:
            raise ValueError("cell_dims_arr rows must match G.cells.num or len(cells).")
    else:
        dx, dy, dz = cell_dims(G, c_arr)

    if np.any(dx <= 0.0) or np.any(dy <= 0.0) or np.any(dz <= 0.0):
        raise ValueError("All cell extents must be positive.")

    k = _extract_diag_perm(G, rock, c_arr)
    wdir = np.asarray(_normalize_dir(direction, nc))

    d1 = np.zeros(nc, dtype=np.float64)
    d2 = np.zeros(nc, dtype=np.float64)
    ell = np.zeros(nc, dtype=np.float64)
    k1 = np.zeros(nc, dtype=np.float64)
    k2 = np.zeros(nc, dtype=np.float64)

    for axis, (a1, a2, al, p1, p2) in (
        ("x", (dy, dz, dx, k[:, 1], k[:, 2])),
        ("y", (dx, dz, dy, k[:, 0], k[:, 2])),
        ("z", (dx, dy, dz, k[:, 0], k[:, 1])),
    ):
        mask = wdir == axis
        d1[mask] = a1[mask]
        d2[mask] = a2[mask]
        ell[mask] = al[mask]
        k1[mask] = p1[mask]
        k2[mask] = p2[mask]

    with np.errstate(divide="ignore", invalid="ignore"):
        k21 = np.where(np.isfinite(k2 / k1), k2 / k1, 0.0)
        k12 = np.where(np.isfinite(k1 / k2), k1 / k2, 0.0)

        wc = _well_constant(d1, d2, inner_product)
        re1 = 2.0 * wc * np.sqrt((d1 ** 2) * np.sqrt(k21) + (d2 ** 2) * np.sqrt(k12))
        re2 = np.power(k21, 0.25) + np.power(k12, 0.25)
        re = re1 / re2
        re = np.where(np.isfinite(re), re, 0.0)

    ke = np.sqrt(k1 * k2)
    Kh = kh_arr.copy()
    need_kh = Kh < 0.0
    Kh[need_kh] = (ell[need_kh] * ke[need_kh]) if G.griddim > 2 else ke[need_kh]

    with np.errstate(divide="ignore", invalid="ignore"):
        WI = 2.0 * np.pi * Kh / (np.log(re / r_arr) + skin_arr)

    if np.any(WI < 0.0):
        if np.any(re < r_arr):
            raise ValueError(
                "Equivalent radius in well model smaller than well radius causing negative WI."
            )
        raise ValueError("Large negative skin factor causing negative well index.")

    if subset is not None:
        sub = np.asarray(subset)
        WI = WI[sub]
    return WI


def _get_delta_z(G: Grid, cells: np.ndarray, ref_depth: float, well_name: str) -> np.ndarray:
    """Compute elevation differences ``z_cell - ref_depth`` along gravity direction."""
    if G.cells.centroids is None:
        raise ValueError("Grid must have cell centroids; call compute_geometry(G) first.")
    dims = G.griddim
    direction = gravity()[:dims].astype(np.float64, copy=True)
    dnorm = float(np.linalg.norm(direction))
    if dnorm > 0.0:
        direction /= dnorm
    else:
        direction = np.zeros(dims, dtype=np.float64)
        if dims > 2:
            direction[-1] = 1.0

    xyz = G.cells.centroids[cells]
    Z = xyz @ direction
    dZ = Z - float(ref_depth)
    tol = np.maximum(np.finfo(np.float64).eps * np.abs(Z), np.finfo(np.float64).eps * abs(ref_depth))
    if np.any(dZ < -tol):
        warnings.warn(
            f"Reference depth for well BHP in well '{well_name}' is below top connection.",
            UserWarning,
        )
    return dZ


def _radius_rep(G: Grid, radius: np.ndarray, direction: List[str], cells: np.ndarray) -> np.ndarray:
    """Compute representative well-block radius ``sqrt(re * rw)``."""
    dx, dy, dz = cell_dims(G, cells)
    wdir = np.asarray(direction)
    re = np.zeros(cells.size, dtype=np.float64)
    re[wdir == "x"] = np.sqrt(dy[wdir == "x"] * dz[wdir == "x"] / np.pi)
    re[wdir == "y"] = np.sqrt(dx[wdir == "y"] * dz[wdir == "y"] / np.pi)
    re[wdir == "z"] = np.sqrt(dy[wdir == "z"] * dx[wdir == "z"] / np.pi)
    return np.sqrt(re * radius)


def add_well(
    W: Optional[List[Well]],
    G: Grid,
    rock: Rock,
    cell_inx: ArrayLike,
    *,
    inner_product: str = "ip_tpf",
    direction: Any = "z",
    name: Optional[str] = None,
    radius: ArrayLike = 0.1,
    well_type: str = "bhp",
    val: float = 0.0,
    comp_i: Optional[ArrayLike] = None,
    wi: ArrayLike = -1.0,
    kh: ArrayLike = -1.0,
    skin: ArrayLike = 0.0,
    ref_depth: Optional[float] = None,
    sign: int = 0,
    status: bool = True,
    calc_repr_rad: bool = True,
    cell_dims_arr: Optional[ArrayLike] = None,
    line_segments: Optional[ArrayLike] = None,
    lims: Optional[dict] = None,
    heel: Optional[Any] = None,
    cstatus: Optional[ArrayLike] = None,
) -> List[Well]:
    """Append a perforated well to well list ``W`` (or create a new list)."""
    w_list: List[Well] = [] if W is None else list(W)
    w_name = name if name is not None else f"W{len(w_list) + 1}"

    c_raw = np.asarray(cell_inx)
    if c_raw.dtype == np.bool_:
        cells = np.flatnonzero(c_raw.ravel())
    else:
        cells = c_raw.astype(np.intp).ravel()

    if cells.size == 0:
        warnings.warn(f"Empty cell selection in well '{w_name}'. Well ignored.", UserWarning)
        return w_list
    if np.any(cells < 0) or np.any(cells >= G.cells.num):
        raise ValueError(f"Well cell indices must be in [0, {G.cells.num - 1}].")

    num_c = int(cells.size)
    w_type = well_type.lower()
    if w_type not in ("bhp", "rate", "orat", "wrat", "lrat", "vrat", "resv"):
        raise ValueError(f"Unsupported well type {well_type!r}.")

    compi = (
        np.array([1.0, 0.0, 0.0], dtype=np.float64)
        if comp_i is None
        else np.asarray(comp_i, dtype=np.float64).ravel()
    )

    r_arr = np.asarray(radius, dtype=np.float64).ravel()
    if r_arr.size == 1:
        r_arr = np.full(num_c, float(r_arr[0]), dtype=np.float64)
    elif r_arr.size != num_c:
        raise ValueError("radius must be scalar or one entry per perforated cell.")

    wi_arr = np.asarray(wi, dtype=np.float64).ravel()
    if wi_arr.size == 1:
        wi_arr = np.full(num_c, float(wi_arr[0]), dtype=np.float64)
    elif wi_arr.size != num_c:
        raise ValueError("Provided WI must be scalar or one entry per perforated cell.")

    skin_arr = np.asarray(skin, dtype=np.float64).ravel()
    if skin_arr.size == 1:
        skin_arr = np.full(num_c, float(skin_arr[0]), dtype=np.float64)
    elif skin_arr.size != num_c:
        raise ValueError("Provided skin must be scalar or one entry per perforated cell.")

    kh_arr = np.asarray(kh, dtype=np.float64).ravel()
    if kh_arr.size == 1:
        kh_arr = np.full(num_c, float(kh_arr[0]), dtype=np.float64)
    elif kh_arr.size != num_c:
        raise ValueError("Provided kh must be scalar or one entry per perforated cell.")

    if ref_depth is None:
        g_vec = gravity()
        dims = G.griddim
        gn = float(np.linalg.norm(g_vec[:dims]))
        if gn > 0.0:
            g_unit = g_vec[:dims] / np.linalg.norm(g_vec)
            ref_d = float(np.min(G.nodes.coords @ g_unit))
        else:
            ref_d = 0.0
    else:
        ref_d = float(ref_depth)

    dir_list = _normalize_dir(direction, num_c)
    rR = _radius_rep(G, r_arr, dir_list, cells) if calc_repr_rad else None

    comp_wi = wi_arr < 0.0
    if np.any(comp_wi):
        if line_segments is None:
            wi_arr[comp_wi] = compute_well_index(
                G,
                rock,
                r_arr,
                cells,
                direction=dir_list,
                skin=skin_arr,
                cell_dims_arr=cell_dims_arr,
                kh=kh_arr,
                inner_product=inner_product,
                subset=comp_wi,
            )
        else:
            segs = np.asarray(line_segments, dtype=np.float64)
            if segs.shape != (num_c, 3):
                raise ValueError(f"Expected line_segments shape ({num_c}, 3), got {segs.shape}.")
            if cell_dims_arr is None:
                dx, dy, dz = cell_dims(G, cells)
                cd = np.column_stack([dx, dy, dz])
            else:
                cd = np.asarray(cell_dims_arr, dtype=np.float64)
            tmp = np.zeros(int(np.sum(comp_wi)), dtype=np.float64)
            for k_ax, ax_name in enumerate(("x", "y", "z")):
                wi_d = compute_well_index(
                    G,
                    rock,
                    r_arr,
                    cells,
                    direction=ax_name,
                    skin=skin_arr,
                    cell_dims_arr=cd,
                    kh=kh_arr,
                    inner_product=inner_product,
                    subset=comp_wi,
                )
                tmp += ((segs[comp_wi, k_ax] / cd[comp_wi, k_ax]) * wi_d) ** 2
            wi_arr[comp_wi] = np.sqrt(tmp)

    w_sign = int(sign)
    w_val = float(val)
    if w_sign != 0:
        if w_sign not in (-1, 1):
            raise ValueError("sign must be -1, 0, or 1.")
        if w_type != "bhp" and w_val != 0.0 and w_sign != int(np.sign(w_val)):
            warnings.warn(
                "Given sign does not match sign of rate val; setting sign = sign(val).",
                UserWarning,
            )
            w_sign = int(np.sign(w_val))
    elif w_type != "bhp":
        if w_val == 0.0:
            warnings.warn("Rate well has val == 0 and sign == 0.", UserWarning)
        else:
            w_sign = int(np.sign(w_val))

    if cstatus is None:
        cstatus_arr = np.ones(num_c, dtype=bool)
    else:
        cs_arr = np.asarray(cstatus, dtype=bool).ravel()
        if cs_arr.size == 1:
            cstatus_arr = np.full(num_c, bool(cs_arr[0]), dtype=bool)
        elif cs_arr.size == num_c:
            cstatus_arr = cs_arr.copy()
        else:
            raise ValueError(f"cstatus length ({cs_arr.size}) must be 1 or {num_c}.")

    dZ = _get_delta_z(G, cells, ref_d, w_name)
    well = Well(
        cells=cells,
        type=w_type,
        val=w_val,
        r=r_arr,
        dir=dir_list,
        rR=rR,
        WI=wi_arr,
        dZ=dZ,
        name=w_name,
        compi=compi,
        ref_depth=ref_d,
        sign=w_sign,
        status=bool(status) and bool(np.any(cstatus_arr)),
        cstatus=cstatus_arr,
        lims=lims,
        heel=heel,
    )
    w_list.append(well)
    return w_list


def vertical_well(
    W: Optional[List[Well]],
    G: Grid,
    rock: Rock,
    i: int,
    j: Optional[int] = None,
    k: Optional[ArrayLike] = None,
    **kwargs: Any,
) -> List[Well]:
    """Insert a vertical well using 0-based Cartesian ``(i, j, k)`` or column ``(i, k)``."""
    if not G.cart_dims:
        raise ValueError("vertical_well requires G.cart_dims.")

    layer_size = int(np.prod(G.cart_dims[:2])) if G.griddim >= 2 else int(G.cart_dims[0])
    num_layers = int(G.cart_dims[2]) if G.griddim == 3 else 1

    if j is not None:
        if G.griddim < 2:
            raise ValueError("j index is not valid for 1D grids.")
        if not (0 <= i < G.cart_dims[0]):
            raise ValueError(f"i={i} out of bounds [0, {G.cart_dims[0] - 1}].")
        if not (0 <= j < G.cart_dims[1]):
            raise ValueError(f"j={j} out of bounds [0, {G.cart_dims[1] - 1}].")
        top_idx = int(i) + int(j) * int(G.cart_dims[0])
    else:
        if not (0 <= i < layer_size):
            raise ValueError(f"Column index i={i} out of bounds [0, {layer_size - 1}].")
        top_idx = int(i)

    if k is None:
        k_arr = np.arange(num_layers, dtype=np.intp)
    else:
        k_arr = np.asarray(k, dtype=np.intp).ravel()
        if k_arr.size == 0:
            k_arr = np.arange(num_layers, dtype=np.intp)
        elif np.any(k_arr < 0) or np.any(k_arr >= num_layers):
            raise ValueError(f"Layer indices k must be in [0, {num_layers - 1}].")

    act = np.full(num_layers * layer_size, -1, dtype=np.intp)
    act[G.cells.index_map] = np.arange(G.cells.num, dtype=np.intp)
    wc = act[top_idx + k_arr * layer_size]
    wc = wc[wc >= 0]

    kwargs["direction"] = "z"
    return add_well(W, G, rock, wc, **kwargs)


__all__ = [
    "Well",
    "cell_dims",
    "compute_well_index",
    "add_well",
    "vertical_well",
]
