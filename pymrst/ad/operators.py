"""Discrete TPFA finite-volume operators (Grad, Div, faceAvg, faceUpstr).

Ports ``autodiff/ad-core/utils/{getFaceTransmissibility,setupOperatorsTPFA,faceUpstr}.m``
from MRST-2026a.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
from scipy.sparse import coo_matrix, csc_matrix

from pymrst.ad.adi import is_ad, mat_mul_ad
from pymrst.core.grid import Grid, grid_cell_no
from pymrst.core.rock import Rock, pore_volume
from pymrst.core.trans import compute_trans
from pymrst.utils import accumarray

ArrayLike = Any


def get_face_transmissibility(
    G: Grid,
    rock: Rock,
    *,
    trans: Optional[ArrayLike] = None,
) -> np.ndarray:
    """Compute per-face transmissibilities via harmonic reduction of half-transmissibilities."""
    t_half = compute_trans(G, rock) if trans is None else np.asarray(trans, dtype=np.float64).ravel()
    cf = G.cells.faces[:, 0]
    if t_half.size != cf.size:
        raise ValueError(
            f"Expected {cf.size} half-face transmissibilities, got {t_half.size}."
        )
    with np.errstate(divide="ignore", invalid="ignore"):
        inv_sum = accumarray(cf, 1.0 / t_half, size=G.faces.num)
        t_face = np.where(inv_sum != 0.0, 1.0 / inv_sum, 0.0)
        t_face = np.nan_to_num(t_face)
    return t_face


def face_upstr(flag: ArrayLike, x: Any, N: np.ndarray, nc: int) -> Any:
    """Single-point upstream weighting from cells to internal faces.

    Takes cell ``N[f, 0]`` when ``flag[f]`` is True, else ``N[f, 1]``.
    """
    nf = int(N.shape[0])
    flag_arr = np.asarray(flag, dtype=bool).ravel()
    if flag_arr.size == 1:
        flag_arr = np.full(nf, bool(flag_arr[0]), dtype=bool)
    if flag_arr.size != nf:
        raise ValueError(f"flag length ({flag_arr.size}) must match internal faces ({nf}).")

    up_cell = np.where(flag_arr, N[:, 0], N[:, 1])
    if is_ad(x):
        S = coo_matrix(
            (np.ones(nf, dtype=np.float64), (np.arange(nf, dtype=np.intp), up_cell)),
            shape=(nf, nc),
            dtype=np.float64,
        ).tocsc()
        return mat_mul_ad(S, x)
    return np.asarray(x, dtype=np.float64)[up_cell]


@dataclass
class OperatorsTPFA:
    """Discrete TPFA finite-volume operators on internal connections."""

    T: Any
    T_all: np.ndarray
    N: np.ndarray
    internal_conn: np.ndarray
    pv: Any
    C: csc_matrix
    M: csc_matrix
    nc: int
    nf: int

    def copy(self) -> "OperatorsTPFA":
        """Return a copy with copied ``T``, ``T_all``, and ``pv`` values."""
        return OperatorsTPFA(
            T=self.T.copy(),
            T_all=self.T_all.copy(),
            N=self.N,
            internal_conn=self.internal_conn,
            pv=self.pv.copy(),
            C=self.C,
            M=self.M,
            nc=self.nc,
            nf=self.nf,
        )

    def Grad(self, x: Any) -> Any:
        """Discrete gradient ``x(N[:, 1]) - x(N[:, 0]) = -C @ x``."""
        return mat_mul_ad(-self.C, x)

    def Div(self, v: Any) -> Any:
        """Discrete divergence ``C.T @ v`` (positive out of ``N[:, 0]``, into ``N[:, 1]``)."""
        if self.nf == 0:
            return np.zeros(self.nc, dtype=np.float64)
        return mat_mul_ad(self.C.T, v)

    def AccDiv(self, acc: Any, flux: Any) -> Any:
        """Accumulate divergence into ``acc``: ``acc + Div(flux)``."""
        if self.nf == 0:
            return acc
        return acc + self.Div(flux)

    def faceAvg(self, x: Any) -> Any:
        """Arithmetic face average ``0.5 * (x(N[:, 0]) + x(N[:, 1]))``."""
        return mat_mul_ad(self.M, x)

    def faceUpstr(self, flag: ArrayLike, x: Any) -> Any:
        """Single-point upstream cell selection onto internal faces."""
        return face_upstr(flag, x, self.N, self.nc)


def setup_operators_tpfa(
    G: Grid,
    rock: Rock,
    *,
    neighbors: Optional[ArrayLike] = None,
    trans: Optional[ArrayLike] = None,
    porv: Optional[ArrayLike] = None,
) -> OperatorsTPFA:
    """Construct TPFA discrete operators ``Grad``, ``Div``, ``faceAvg``, ``faceUpstr``."""
    if neighbors is None:
        N_all = G.faces.neighbors
        int_inx = np.all(N_all != -1, axis=1)
        N = N_all[int_inx]
        if trans is None:
            T_all = get_face_transmissibility(G, rock)
            T = T_all[int_inx]
        else:
            t_arr = np.asarray(trans, dtype=np.float64).ravel()
            if t_arr.size == int(np.sum(int_inx)):
                T = t_arr.copy()
                T_all = np.zeros(G.faces.num, dtype=np.float64)
                T_all[int_inx] = T
            elif t_arr.size == G.faces.num:
                T_all = t_arr.copy()
                T = T_all[int_inx]
            else:
                raise ValueError("trans size does not match internal faces or all faces.")
    else:
        N_in = np.asarray(neighbors, dtype=np.intp)
        int_inx = np.all(N_in != -1, axis=1)
        N = N_in[int_inx]
        if G.faces is not None and G.faces.neighbors is not None:
            int_inx_grid = np.all(G.faces.neighbors != -1, axis=1)
            if int(np.sum(int_inx_grid)) == N.shape[0]:
                int_inx = int_inx_grid
        if trans is None:
            raise ValueError("trans must be provided when custom neighbors are supplied.")
        t_arr = np.asarray(trans, dtype=np.float64).ravel()
        if t_arr.size == N.shape[0]:
            T = t_arr.copy()
            T_all = np.zeros(int_inx.size, dtype=np.float64)
            T_all[int_inx] = T
        elif t_arr.size == int_inx.size:
            T_all = t_arr.copy()
            T = T_all[int_inx]
        else:
            raise ValueError("trans size does not match provided neighbors.")

    pv = (
        pore_volume(G, rock)
        if porv is None
        else np.asarray(porv, dtype=np.float64).ravel()
    )
    nc = int(pv.size)
    if nc != G.cells.num:
        raise ValueError("Dimension mismatch between grid and pore volumes.")
    nf = int(N.shape[0])

    if nf > 0:
        rows = np.concatenate([np.arange(nf, dtype=np.intp), np.arange(nf, dtype=np.intp)])
        cols = np.concatenate([N[:, 0], N[:, 1]])
        vals_c = np.concatenate([np.ones(nf, dtype=np.float64), -np.ones(nf, dtype=np.float64)])
        C = coo_matrix((vals_c, (rows, cols)), shape=(nf, nc), dtype=np.float64).tocsc()

        vals_m = np.full(2 * nf, 0.5, dtype=np.float64)
        M = coo_matrix((vals_m, (rows, cols)), shape=(nf, nc), dtype=np.float64).tocsc()
    else:
        C = csc_matrix((0, nc), dtype=np.float64)
        M = csc_matrix((0, nc), dtype=np.float64)

    return OperatorsTPFA(
        T=T,
        T_all=T_all,
        N=N,
        internal_conn=int_inx,
        pv=pv,
        C=C,
        M=M,
        nc=nc,
        nf=nf,
    )


__all__ = [
    "OperatorsTPFA",
    "get_face_transmissibility",
    "face_upstr",
    "setup_operators_tpfa",
]
