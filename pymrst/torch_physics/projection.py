"""Physical feasibility domain projection and 3D structured grid packing utilities."""

from __future__ import annotations

from typing import Any, Optional, Tuple

import numpy as np

from pymrst.ad.fluid import ADIFluid
from pymrst.core.grid import Grid

ArrayLike = Any


def infer_saturation_bounds(fluid: ADIFluid) -> Tuple[float, float]:
    """Infer feasible water saturation range ``[sw_min, sw_max]`` from ``fluid``."""
    pts = getattr(fluid, "krPts", None)
    if isinstance(pts, dict) and "w" in pts:
        w_pts = np.asarray(pts["w"], dtype=np.float64).ravel()
        sw_min = float(w_pts[0])
        if "ow" in pts:
            ow_pts = np.asarray(pts["ow"], dtype=np.float64).ravel()
            sw_max = float(min(w_pts[2], 1.0 - ow_pts[1]))
        else:
            sw_max = float(w_pts[2])
        if sw_max > sw_min:
            return sw_min, sw_max

    spec = getattr(fluid, "spec", None)
    if isinstance(spec, dict) and spec.get("kind") == "simple":
        s_min = np.asarray(spec.get("s_min", [0.0, 0.0]), dtype=np.float64).ravel()
        sw_min = float(s_min[0]) if s_min.size > 0 else 0.0
        so_min = float(s_min[1]) if s_min.size > 1 else 0.0
        sw_max = 1.0 - so_min
        if sw_max > sw_min:
            return sw_min, sw_max

    return 0.0, 1.0


def project_physical_bounds(
    p_raw: ArrayLike,
    sw_raw: ArrayLike,
    *,
    p_min: float = 1.0e5,
    p_max: Optional[float] = None,
    sw_min: float = 0.0,
    sw_max: float = 1.0,
    mode: str = "smooth",
) -> Tuple[np.ndarray, np.ndarray]:
    """Project raw neural outputs onto physical pressure and saturation bounds.

    Parameters
    ----------
    mode:
        ``"smooth"`` applies sigmoid/softplus maps; ``"clip"`` applies hard clamping.
    """
    p_arr = np.asarray(p_raw, dtype=np.float64)
    sw_arr = np.asarray(sw_raw, dtype=np.float64)
    key = str(mode).lower()

    if key == "clip":
        hi_p = float("inf") if p_max is None else float(p_max)
        p_out = np.clip(p_arr, float(p_min), hi_p)
        sw_out = np.clip(sw_arr, float(sw_min), float(sw_max))
        return p_out, sw_out

    if key == "smooth":
        sig_sw = 1.0 / (1.0 + np.exp(-np.clip(sw_arr, -60.0, 60.0)))
        sw_out = float(sw_min) + (float(sw_max) - float(sw_min)) * sig_sw
        if p_max is not None:
            sig_p = 1.0 / (1.0 + np.exp(-np.clip(p_arr, -60.0, 60.0)))
            p_out = float(p_min) + (float(p_max) - float(p_min)) * sig_p
        else:
            # Numerically stable softplus: log(1 + exp(x))
            p_clipped = np.clip(p_arr, -60.0, 500.0)
            softplus = np.where(p_clipped > 30.0, p_clipped, np.log1p(np.exp(p_clipped)))
            p_out = float(p_min) + softplus
        return p_out, sw_out

    raise ValueError(f"Unsupported projection mode {mode!r}; expected 'smooth' or 'clip'.")


def _padded_cart_dims(G: Grid) -> Tuple[int, ...]:
    if not G.cart_dims:
        raise ValueError("Grid must define cart_dims for structured 3D packing.")
    return tuple(int(d) for d in G.cart_dims)


def active_mask_3d(G: Grid) -> np.ndarray:
    """Return boolean active-cell mask shaped ``G.cart_dims``."""
    dims = _padded_cart_dims(G)
    total = int(np.prod(dims))
    mask_flat = np.zeros(total, dtype=bool)
    mask_flat[G.cells.index_map] = True
    return mask_flat.reshape(dims, order="F")


def active_to_grid(
    active_vals: ArrayLike,
    G: Grid,
    *,
    fill_value: float = 0.0,
) -> np.ndarray:
    """Scatter active-cell values ``(..., nc)`` into structured grid ``(..., *cart_dims)``."""
    arr = np.asarray(active_vals, dtype=np.float64)
    nc = int(G.cells.num)
    if arr.shape[-1] != nc:
        raise ValueError(f"Last dimension ({arr.shape[-1]}) must match G.cells.num ({nc}).")

    dims = _padded_cart_dims(G)
    n_cart = int(np.prod(dims))
    prefix = arr.shape[:-1]
    out_flat = np.full(prefix + (n_cart,), float(fill_value), dtype=np.float64)
    out_flat[..., G.cells.index_map] = arr
    return out_flat.reshape(prefix + dims, order="F")


def grid_to_active(grid_vals: ArrayLike, G: Grid) -> np.ndarray:
    """Gather active-cell values ``(..., nc)`` from structured grid ``(..., *cart_dims)``."""
    arr = np.asarray(grid_vals, dtype=np.float64)
    dims = _padded_cart_dims(G)
    ndim_grid = len(dims)
    if arr.ndim < ndim_grid or arr.shape[-ndim_grid:] != dims:
        raise ValueError(
            f"Trailing dimensions {arr.shape[-ndim_grid:] if arr.ndim >= ndim_grid else arr.shape} "
            f"must match G.cart_dims {dims}."
        )
    prefix = arr.shape[:-ndim_grid]
    flat = arr.reshape(prefix + (int(np.prod(dims)),), order="F")
    return flat[..., G.cells.index_map].copy()


__all__ = [
    "infer_saturation_bounds",
    "project_physical_bounds",
    "active_mask_3d",
    "active_to_grid",
    "grid_to_active",
]
