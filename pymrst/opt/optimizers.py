"""Constrained adjoint optimizers: MRST ``unitBoxBFGS``, ALM+L-BFGS, and KS+SLSQP.

Ports ``unitBoxBFGS.m``, ``LimitedMemoryHessian.m``, ``lineSearch.m``, and
``argmaxCubic.m`` from MRST-2026a to pure NumPy/SciPy, and provides dual
nonlinearly constrained solvers sharing a common evaluation history schema:

1. ``solve_alm_projected_lbfgs``: PHR Augmented Lagrangian + ``unit_box_bfgs``.
2. ``solve_ks_slsqp``: Kreisselmeier-Steinhauser constraint aggregation + cached Multi-RHS ``SLSQP``.
"""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize

ArrayLike = Any
_SQRT_EPS = float(np.sqrt(np.finfo(np.float64).eps))
_EPS = float(np.finfo(np.float64).eps)


def _subspace_prod(
    S: np.ndarray,
    Y: np.ndarray,
    th: float,
    Q: np.ndarray,
    v: np.ndarray,
) -> np.ndarray:
    """Byrd-Lu-Nocedal-Zhu (1995) L-BFGS product restricted to null(Q^T)."""
    if Q.ndim == 1 or Q.dtype == bool:
        proj_sub = lambda u: np.where(Q, 0.0, u)
        n_active = int(np.sum(Q))
        n_vars = int(v.size)
    else:
        proj_sub = lambda u: u - Q @ (Q.T @ u)
        n_vars, n_active = Q.shape

    if n_vars <= n_active:
        return np.zeros_like(v)

    n = int(S.shape[1])
    W = np.hstack([Y, S / th])
    tmp = S.T @ Y
    L = np.tril(tmp, k=-1)
    D = np.diag(np.diag(tmp))
    M = np.block([[-D, L.T], [L, (S.T @ S) / th]])

    pv = proj_sub(v)
    pW = proj_sub(W)

    try:
        r1 = np.linalg.solve(M, W.T @ pv)
        lhs = np.eye(2 * n) - th * np.linalg.solve(M, W.T @ pW)
        r2 = np.linalg.solve(lhs, r1)
        out = proj_sub(th * v + (th * th) * (W @ r2))
        if np.all(np.isfinite(out)):
            return out
    except np.linalg.LinAlgError:
        pass
    return proj_sub(th * v)


class LimitedMemoryHessian:
    """Pure-NumPy port of MRST ``LimitedMemoryHessian.m`` with subspace projection."""

    def __init__(
        self,
        init_scale: float = 1.0,
        init_strategy: str = "dynamic",
        m: int = 7,
        sign: float = 1.0,
    ) -> None:
        self.init_scale = float(init_scale)
        self.init_strategy = str(init_strategy).lower()
        self.m = int(m)
        self.sign = float(sign)
        self.nullspace: Optional[np.ndarray] = None
        self.S: Optional[np.ndarray] = None
        self.Y: Optional[np.ndarray] = None
        self.it_count = 0

    def copy(self) -> "LimitedMemoryHessian":
        out = LimitedMemoryHessian(
            init_scale=self.init_scale,
            init_strategy=self.init_strategy,
            m=self.m,
            sign=self.sign,
        )
        out.nullspace = None if self.nullspace is None else self.nullspace.copy()
        out.S = None if self.S is None else self.S.copy()
        out.Y = None if self.Y is None else self.Y.copy()
        out.it_count = self.it_count
        return out

    def reset(self) -> "LimitedMemoryHessian":
        out = LimitedMemoryHessian(
            init_scale=self.init_scale,
            init_strategy=self.init_strategy,
            m=self.m,
            sign=self.sign,
        )
        return out

    def set_nullspace(self, Q: Optional[np.ndarray] = None) -> "LimitedMemoryHessian":
        out = self.copy()
        out.nullspace = None if Q is None else Q.copy()
        return out

    def update(self, s: np.ndarray, y: np.ndarray) -> "LimitedMemoryHessian":
        out = self.copy()
        s_col = np.asarray(s, dtype=np.float64).ravel()[:, None]
        y_col = np.asarray(y, dtype=np.float64).ravel()[:, None]
        if out.it_count == 0:
            out.m = min(out.m, int(s_col.shape[0]))
            out.S = s_col
            out.Y = y_col
        else:
            assert out.S is not None and out.Y is not None
            if out.S.shape[1] >= out.m:
                out.S = np.hstack([out.S[:, 1:], s_col])
                out.Y = np.hstack([out.Y[:, 1:], y_col])
            else:
                out.S = np.hstack([out.S, s_col])
                out.Y = np.hstack([out.Y, y_col])
        out.it_count += 1
        return out

    def apply_initial(self, v: Any) -> Any:
        if self.init_strategy == "static" or self.S is None:
            return (self.sign * self.init_scale) * v
        if self.init_strategy == "dynamic":
            assert self.S is not None and self.Y is not None
            s = self.S[:, -1]
            y = self.Y[:, -1]
            yy = float(np.dot(y, y))
            sy = float(np.dot(s, y))
            th = (sy / yy) if yy > 1e-30 else (self.sign * self.init_scale)
            return th * v
        raise ValueError(f"Unknown L-BFGS init_strategy {self.init_strategy!r}.")

    def matvec(self, v: np.ndarray) -> np.ndarray:
        vec = np.asarray(v, dtype=np.float64).ravel()
        if self.it_count == 0 or self.S is None or self.Y is None:
            r = (self.sign * self.init_scale) * vec
            if self.nullspace is not None:
                Q = self.nullspace
                if Q.dtype == bool:
                    r = np.where(Q, 0.0, r)
                elif Q.shape[1] > 0:
                    r = r - Q @ (Q.T @ r)
            return r

        if self.nullspace is None or (
            self.nullspace.dtype != bool and self.nullspace.shape[1] == 0
        ):
            n_vec = int(self.S.shape[1])
            rho = np.empty(n_vec, dtype=np.float64)
            alpha = np.empty(n_vec, dtype=np.float64)
            q = vec.copy()
            for k in range(n_vec - 1, -1, -1):
                sk = self.S[:, k]
                yk = self.Y[:, k]
                sy = float(np.dot(sk, yk))
                rho[k] = (1.0 / sy) if abs(sy) > 1e-30 else 0.0
                alpha[k] = rho[k] * float(np.dot(sk, q))
                q = q - alpha[k] * yk
            r = np.asarray(self.apply_initial(q), dtype=np.float64)
            for k in range(n_vec):
                sk = self.S[:, k]
                yk = self.Y[:, k]
                beta = rho[k] * float(np.dot(yk, r))
                r = r + (alpha[k] - beta) * sk
            return r

        th = float(self.apply_initial(1.0))
        return _subspace_prod(self.S, self.Y, th, self.nullspace, vec)

    def __matmul__(self, v: np.ndarray) -> np.ndarray:
        return self.matvec(v)


def _expand_Q(Q: np.ndarray, v: np.ndarray) -> np.ndarray:
    v_col = np.asarray(v, dtype=np.float64).ravel()
    n0 = float(np.linalg.norm(v_col))
    if n0 <= 1e-30:
        return Q
    if Q.shape[1] > 0:
        v_col = v_col - Q @ (Q.T @ v_col)
    nv = float(np.linalg.norm(v_col))
    if nv / n0 > _SQRT_EPS:
        return np.hstack([Q, (v_col / nv)[:, None]])
    return Q


def _proj_Q(v: np.ndarray, Q: np.ndarray, H: Any = None) -> np.ndarray:
    vec = np.asarray(v, dtype=np.float64).ravel()
    has_q = Q is not None and Q.shape[1] > 0
    if not has_q:
        if H is None:
            return vec.copy()
        if isinstance(H, LimitedMemoryHessian):
            return H.matvec(vec)
        return np.asarray(H * vec, dtype=np.float64)

    if not isinstance(H, LimitedMemoryHessian):
        tmp = vec - Q @ (Q.T @ vec)
        if H is not None:
            tmp = np.asarray(H * tmp, dtype=np.float64)
            tmp = tmp - Q @ (Q.T @ tmp)
        return tmp

    H_sub = H.set_nullspace(Q)
    return H_sub.matvec(vec)


def _classify_constraints(
    A: np.ndarray, b: np.ndarray, u: np.ndarray, v: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    Av = A @ v
    sgn = np.where(np.abs(Av) < _SQRT_EPS, 0.0, np.sign(Av))
    act = (A @ u - b > -_SQRT_EPS) & (sgn > 0.0)
    return sgn, act


def _find_next_constraint(
    A: np.ndarray, b: np.ndarray, u: np.ndarray, d: np.ndarray, mask_ignore: np.ndarray
) -> Tuple[Optional[int], float]:
    denom = A @ d
    with np.errstate(divide="ignore", invalid="ignore"):
        s = (b - A @ u) / denom
        s = np.where(mask_ignore | (s < _EPS) | (~np.isfinite(s)), np.inf, s)
    if s.size == 0:
        return None, float("inf")
    ix = int(np.argmin(s))
    s_min = float(s[ix])
    if not np.isfinite(s_min):
        return None, float("inf")
    return ix, s_min


def _build_constraints(nu: int, lin_eq: Optional[Dict], lin_ineq: Optional[Dict]) -> Dict[str, Any]:
    A_box = np.vstack([-np.eye(nu, dtype=np.float64), np.eye(nu, dtype=np.float64)])
    b_box = np.concatenate([np.zeros(nu, dtype=np.float64), np.ones(nu, dtype=np.float64)])

    if lin_ineq is not None and len(lin_ineq.get("A", [])) > 0:
        Ai_raw = np.asarray(lin_ineq["A"], dtype=np.float64)
        bi_raw = np.asarray(lin_ineq["b"], dtype=np.float64).ravel()
        sc = max(float(np.linalg.norm(Ai_raw)), 1e-30)
        A_i = np.vstack([A_box, Ai_raw / sc])
        b_i = np.concatenate([b_box, bi_raw / sc])
    else:
        A_i = A_box
        b_i = b_box

    if lin_eq is not None and len(lin_eq.get("A", [])) > 0:
        Ae_raw = np.asarray(lin_eq["A"], dtype=np.float64)
        be_raw = np.asarray(lin_eq["b"], dtype=np.float64).ravel()
        sc = max(float(np.linalg.norm(Ae_raw)), 1e-30)
        A_e = Ae_raw / sc
        b_e = be_raw / sc
        U, s_vals, _ = np.linalg.svd(A_e.T, full_matrices=False)
        keep = s_vals > _SQRT_EPS * s_vals[0] if s_vals.size > 0 else np.zeros(0, dtype=bool)
        Q_e = U[:, keep]
    else:
        A_e = np.zeros((0, nu), dtype=np.float64)
        b_e = np.zeros(0, dtype=np.float64)
        Q_e = np.zeros((nu, 0), dtype=np.float64)

    return {"i_A": A_i, "i_b": b_i, "e_A": A_e, "e_b": b_e, "e_Q": Q_e}


def _check_feasible(
    u: np.ndarray, c: Dict[str, Any], enforce: bool = True
) -> Tuple[np.ndarray, bool, bool]:
    u_cur = np.asarray(u, dtype=np.float64).ravel().copy()
    Ae, be = c["e_A"], c["e_b"]
    Ai, bi = c["i_A"], c["i_b"]
    has_ec = Ae.shape[0] > 0
    has_ic = Ai.shape[0] > 0

    ec_ok = True
    if has_ec and np.any(np.abs(Ae @ u_cur - be) > _SQRT_EPS):
        rhs = be - Ae @ u_cur
        delta = np.linalg.lstsq(Ae, rhs, rcond=None)[0]
        u_cur = u_cur + delta
        ec_ok = False

    flag = ec_ok
    fixed = False
    max_it = 100
    for it in range(max_it):
        ic_ok = True
        if has_ic:
            ic_ok = not bool(np.any(Ai @ u_cur - bi > _SQRT_EPS))
            flag = flag and ic_ok
        if not enforce:
            break
        if ic_ok:
            fixed = True
            break

        Q = c["e_Q"].copy() if has_ec else np.zeros((u_cur.size, 0), dtype=np.float64)
        done = False
        cnt = 0
        ic_ix = np.empty(0, dtype=np.intp)
        while not done:
            if cnt == 0:
                ic_ix = np.flatnonzero(Ai @ u_cur - bi > _SQRT_EPS)
                if ic_ix.size > 0:
                    ic_ix = np.roll(ic_ix, -it % ic_ix.size)
            if ic_ix.size == 0 or cnt == ic_ix.size:
                done = True
                continue
            ix = int(ic_ix[cnt])
            a = Ai[ix]
            b_val = float(bi[ix])
            pa = a - (Q @ (Q.T @ a)) if Q.shape[1] > 0 else a.copy()
            if float(np.linalg.norm(pa)) < _SQRT_EPS * float(np.linalg.norm(a)):
                cnt += 1
            else:
                cnt = 0
                denom = float(np.dot(a, pa))
                if abs(denom) > 1e-30:
                    u_cur = u_cur + pa * ((b_val - float(np.dot(a, u_cur))) / denom)
                if Q.shape[1] < Q.shape[0] - 1:
                    Q = _expand_Q(Q, pa)
                else:
                    done = True

    return u_cur, flag, fixed


def _get_search_direction(
    u0: np.ndarray,
    g0: np.ndarray,
    Hi: Any,
    Hi_prev: Any,
    c: Dict[str, Any],
) -> Tuple[Optional[np.ndarray], Any, np.ndarray, float]:
    nu = u0.size
    Ai, bi = c["i_A"], c["i_b"]
    Ae, Qe = c["e_A"], c["e_Q"]
    g_inf = float(np.linalg.norm(g0, ord=np.inf))

    Hi_cur = Hi
    for k in range(3):
        if k == 1:
            Hi_cur = Hi_prev.copy() if isinstance(Hi_prev, LimitedMemoryHessian) else Hi_prev
        elif k == 2:
            Hi_cur = Hi_cur.reset() if isinstance(Hi_cur, LimitedMemoryHessian) else 1.0

        Q = Qe.copy()
        pg = -_proj_Q(g0, Q)
        d = -_proj_Q(g0, Q, Hi_cur)

        is_active = np.zeros(Ai.shape[0], dtype=bool)
        for kd in (1, 2):
            na, na_prev = 0, -1
            while na > na_prev:
                vec_chk = pg if kd == 1 else d
                _, active_cur = _classify_constraints(Ai, bi, u0, vec_chk)
                is_active = is_active | active_cur
                na_prev = na
                na = int(np.sum(is_active))
                if na > na_prev:
                    M_cols = []
                    if np.any(is_active):
                        M_cols.append(Ai[is_active].T)
                    if Ae.shape[0] > 0:
                        M_cols.append(Ae.T)
                    if M_cols:
                        M = np.hstack(M_cols)
                        U, s_vals, _ = np.linalg.svd(M, full_matrices=False)
                        keep = (
                            s_vals > _SQRT_EPS * s_vals[0]
                            if s_vals.size > 0 and s_vals[0] > 0.0
                            else np.zeros(0, dtype=bool)
                        )
                        Q = U[:, keep]
                    else:
                        Q = np.zeros((nu, 0), dtype=np.float64)
                    if kd == 1:
                        pg = -_proj_Q(g0, Q)
                    else:
                        d = -_proj_Q(g0, Q, Hi_cur)

        if float(np.linalg.norm(pg, ord=np.inf)) <= _SQRT_EPS * max(g_inf, 1e-30):
            return None, Hi_cur, pg, 0.0

        # Bend search path along encountered constraints inside [0, 1]
        dr = d.copy()
        gr = g0.copy()
        becomes_active = is_active.copy()
        d_acc = np.zeros(nu, dtype=np.float64)
        for _ in range(nu + Ai.shape[0] + 5):
            if float(np.linalg.norm(dr)) > _SQRT_EPS:
                sgn, _ = _classify_constraints(Ai, bi, u0 + d_acc, dr)
                ix, s = _find_next_constraint(Ai, bi, u0 + d_acc, dr, (sgn <= 0.0) | becomes_active)
            else:
                ix, s = None, 0.0
            if ix is not None and s <= 1.0 + _SQRT_EPS:
                becomes_active[ix] = True
                d_acc = d_acc + s * dr
                gr = (1.0 - s) * gr
                Q = _expand_Q(Q, Ai[ix])
                dr = -_proj_Q(gr, Q, Hi_cur)
            else:
                d_acc = d_acc + dr
                break

        d = d_acc
        sgn, _ = _classify_constraints(Ai, bi, u0, d)
        _, max_step = _find_next_constraint(Ai, bi, u0, d, sgn <= 0.0)
        if np.isfinite(max_step) and max_step < 1.0:
            d = max_step * d
            max_step = 1.0

        if not np.isfinite(max_step):
            max_step = 1.0

        is_decreasing = float(np.dot(d, g0)) <= 0.0
        hg0 = (
            Hi_cur.matvec(g0)
            if isinstance(Hi_cur, LimitedMemoryHessian)
            else np.asarray(Hi_cur * g0, dtype=np.float64)
        )
        is_zero = float(np.linalg.norm(d, ord=np.inf)) <= _SQRT_EPS * max(
            float(np.linalg.norm(hg0, ord=np.inf)), 1e-30
        )
        if is_decreasing and not is_zero:
            return d, Hi_cur, pg, float(max_step)

    return None, Hi_cur, pg, 0.0


def _argmax_cubic(p1: Tuple[float, float, float], p2: Tuple[float, float, float]) -> float:
    """Exact port of MRST ``argmaxCubic.m`` finding maximizer of cubic Hermite fit."""
    a1, v1, dv1 = p1
    a2, v2, dv2 = p2
    shift = a1
    a = a2 - shift
    if a <= 1e-30 or not np.isfinite(v2) or not np.isfinite(dv2):
        return float("inf")

    try:
        mat = np.array([[a ** 3, a ** 2], [3.0 * (a ** 2), 2.0 * a]], dtype=np.float64)
        rhs = np.array([v2 - dv1 * a - v1, dv2 - dv1], dtype=np.float64)
        c1, c2 = np.linalg.solve(mat, rhs)
    except np.linalg.LinAlgError:
        return 0.5 * (a1 + a2)

    poly = np.array([c1, c2, dv1, v1], dtype=np.float64)
    dpoly = np.polyder(poly)
    xe = np.roots(dpoly)
    if xe.size == 0:
        opt_x = -float("inf")
    elif np.any(np.abs(np.imag(xe)) > 1e-12):
        opt_x = float("inf")
    else:
        xe_r = np.real(xe)
        if xe_r.size == 1 or abs(xe_r[0] - xe_r[-1]) <= 1e-15:
            if abs(c1) > 1e-30:
                opt_x = float("inf")
            elif c2 < 0.0:
                opt_x = float(xe_r[0])
            else:
                opt_x = -float("inf")
        else:
            vals = np.polyval(poly, xe_r)
            opt_x = float(xe_r[int(np.argmax(vals))])
            if opt_x < 0.0:
                opt_x = -float("inf")

    return float(opt_x + shift)


def _line_search(
    u0: np.ndarray,
    v0: float,
    g0: np.ndarray,
    d: np.ndarray,
    f: Callable[[np.ndarray], Tuple[float, np.ndarray]],
    *,
    max_step: float,
    wolfe1: float,
    wolfe2: float,
    safeguard_fac: float,
    step_increase_tol: float,
    max_it: int,
) -> Tuple[np.ndarray, float, np.ndarray, Dict[str, Any]]:
    dv0 = float(np.dot(d, g0))
    if dv0 > 0.0:
        return u0, v0, g0, {"flag": -2, "step": 0.0, "nits": 0, "n_evals": 0}

    p0 = (0.0, float(v0), dv0)
    p1 = p0
    p2 = (float(max_step), float("inf"), float("inf"))

    best_u, best_v, best_g, best_a = u0, float(v0), g0, 0.0
    a = min(1.0, float(max_step)) if np.isfinite(max_step) else 1.0
    flag = -2
    it = 0
    n_evals = 0

    u = u0
    v = float(v0)
    g = g0

    while it < max_it:
        it += 1
        u_try = u0 + a * d
        v_try, g_try = f(u_try)
        n_evals += 1

        if np.isfinite(v_try) and v_try < best_v:
            best_u, best_v, best_g, best_a = u_try, float(v_try), g_try, float(a)

        dv_try = float(np.dot(d, g_try)) if np.all(np.isfinite(g_try)) else float("inf")
        p = (float(a), float(v_try), dv_try)

        w1 = np.isfinite(v_try) and (p[1] <= p0[1] + wolfe1 * p[0] * p0[2])
        w2 = np.isfinite(dv_try) and (abs(p[2]) <= wolfe2 * abs(p0[2]))

        if w1 and w2:
            u, v, g = u_try, float(v_try), g_try
            flag = 1
            break

        if (
            np.isfinite(max_step)
            and abs(max_step - p[0]) < _SQRT_EPS
            and p[1] < p0[1]
            and p[2] < 0.0
        ):
            u, v, g = u_try, float(v_try), g_try
            flag = -1
            break

        if p[0] > p2[0]:
            p1, p2 = p2, p
        elif p[2] >= 0.0 or not np.isfinite(p[1]):
            p2 = p
        else:
            if p1[1] <= p2[1]:
                p2 = p
            else:
                p1 = p

        if (p1[1] > p2[1] and p1[2] >= p2[2]) or not np.isfinite(p2[1]):
            a_next = float("inf") if np.isfinite(p2[1]) else 0.5 * (p1[0] + p[0])
        else:
            # Negate values because argmaxCubic finds maximum, while we minimize
            a_next = _argmax_cubic((p1[0], -p1[1], -p1[2]), (p2[0], -p2[1], -p2[2]))

        if a_next > p2[0]:
            a_cand = max(a_next, (1.0 + safeguard_fac) * p2[0])
            a_cand = min(a_cand, min(step_increase_tol * max(p2[0], 1e-8), max_step))
        elif a_next > p1[0]:
            span = p2[0] - p1[0]
            a_cand = max(a_next, p1[0] + safeguard_fac * span)
            a_cand = min(a_cand, p2[0] - safeguard_fac * span)
        else:
            a_cand = 0.5 * (p1[0] + min(p2[0], p[0] if not np.isfinite(p2[1]) else p2[0]))

        a = float(a_cand)

    if flag == -2:
        u, v, g, a = best_u, best_v, best_g, best_a

    return u, float(v), g, {"flag": flag, "step": float(a), "nits": it, "n_evals": n_evals}


def unit_box_bfgs(
    u0: ArrayLike,
    fun_and_grad: Callable[[np.ndarray], Tuple[float, np.ndarray]],
    *,
    maximize: bool = True,
    lin_eq: Optional[Dict[str, np.ndarray]] = None,
    lin_ineq: Optional[Dict[str, np.ndarray]] = None,
    max_it: int = 35,
    grad_tol: float = 1e-4,
    obj_change_tol: float = 1e-6,
    obj_change_tol_rel: float = -float("inf"),
    line_search_max_it: int = 6,
    wolfe1: float = 1e-4,
    wolfe2: float = 0.9,
    safeguard_fac: float = 1e-5,
    step_increase_tol: float = 10.0,
    max_initial_update: float = 0.05,
    step_init: Optional[float] = None,
    use_bfgs: bool = True,
    lbfgs_num: int = 7,
    lbfgs_strategy: str = "dynamic",
    enforce_feasible: bool = True,
    verbose: bool = False,
) -> Tuple[float, np.ndarray, Dict[str, Any]]:
    """Faithful port of MRST ``unitBoxBFGS.m`` for ``0 <= u <= 1`` + linear constraints."""
    u_curr = np.asarray(u0, dtype=np.float64).ravel().copy()
    c = _build_constraints(u_curr.size, lin_eq, lin_ineq)
    u_curr, flag0, fixed0 = _check_feasible(u_curr, c, enforce=True)
    if not flag0 and not fixed0:
        raise ValueError("Initial control vector u0 could not be projected to feasible set.")

    obj_sign = -1.0 if maximize else 1.0

    def _f(u_vec: np.ndarray) -> Tuple[float, np.ndarray]:
        val_raw, grad_raw = fun_and_grad(np.clip(u_vec, 0.0, 1.0))
        return float(obj_sign * val_raw), np.asarray(obj_sign * grad_raw, dtype=np.float64).ravel()

    v_curr, g_curr = _f(u_curr)
    n_evals = 1

    if step_init is None or not np.isfinite(step_init) or step_init <= 0.0:
        g_max = float(np.max(np.abs(g_curr))) if g_curr.size else 1.0
        step = float(max_initial_update / max(g_max, 1e-12))
    else:
        step = float(step_init)

    Hi = LimitedMemoryHessian(init_scale=step, m=lbfgs_num, init_strategy=lbfgs_strategy)
    Hi_prev = Hi.copy()

    history: Dict[str, Any] = {
        "val": [float(obj_sign * v_curr)],
        "u": [u_curr.copy()],
        "pg": [float(np.linalg.norm(g_curr, ord=np.inf))],
        "alpha": [np.nan],
        "lsit": [0],
        "lsfl": [0],
        "n_evals": n_evals,
        "stop_reason": "max_it",
    }

    best_u = u_curr.copy()
    best_v = float(v_curr)

    for it in range(1, int(max_it) + 1):
        d, Hi, pg, max_step = _get_search_direction(u_curr, g_curr, Hi, Hi_prev, c)
        pg_inf = float(np.linalg.norm(pg, ord=np.inf)) if pg.size else 0.0

        if d is None or pg_inf < float(grad_tol) or max_step <= 1e-14:
            history["val"].append(float(obj_sign * v_curr))
            history["u"].append(u_curr.copy())
            history["pg"].append(pg_inf)
            history["alpha"].append(0.0)
            history["lsit"].append(0)
            history["lsfl"].append(0)
            history["stop_reason"] = "zero_direction" if d is None else "grad_tol"
            break

        tmp, flag_fe, fixed_fe = _check_feasible(u_curr + d, c, enforce=enforce_feasible)
        if not flag_fe and fixed_fe:
            d = tmp - u_curr
            sgn, _ = _classify_constraints(c["i_A"], c["i_b"], u_curr, d)
            _, ms_chk = _find_next_constraint(c["i_A"], c["i_b"], u_curr, d, sgn <= 0.0)
            max_step = min(1.0, float(ms_chk)) if np.isfinite(ms_chk) else 1.0

        u_next, v_next, g_next, lsinfo = _line_search(
            u_curr,
            v_curr,
            g_curr,
            d,
            _f,
            max_step=max_step,
            wolfe1=wolfe1,
            wolfe2=wolfe2,
            safeguard_fac=safeguard_fac,
            step_increase_tol=step_increase_tol,
            max_it=line_search_max_it,
        )
        n_evals += int(lsinfo["n_evals"])

        if v_next < best_v:
            best_v = float(v_next)
            best_u = u_next.copy()

        if use_bfgs:
            du = u_next - u_curr
            dg = g_next - g_curr
            dg = np.where(np.isfinite(dg), dg, 0.0)
            if float(np.dot(du, dg)) > _SQRT_EPS * float(np.linalg.norm(du)) * float(
                np.linalg.norm(dg)
            ):
                Hi_prev = Hi.copy()
                Hi = Hi.update(du, dg)

        history["val"].append(float(obj_sign * v_next))
        history["u"].append(u_next.copy())
        history["pg"].append(pg_inf)
        history["alpha"].append(float(lsinfo["step"]))
        history["lsit"].append(int(lsinfo["nits"]))
        history["lsfl"].append(int(lsinfo["flag"]))

        dv = abs(v_next - v_curr)
        dv_rel = dv / max(abs(v_next), 1e-30)

        u_curr, v_curr, g_curr = u_next, v_next, g_next
        if verbose:
            print(
                f"  [unitBoxBFGS] it={it:2d} | obj={obj_sign*v_curr:.6e} | pg={pg_inf:.3e} | alpha={lsinfo['step']:.3g} | ls={lsinfo['nits']}",
                flush=True,
            )

        if pg_inf < float(grad_tol):
            history["stop_reason"] = "grad_tol"
            break
        if dv < float(obj_change_tol):
            history["stop_reason"] = "obj_change_tol"
            break
        if np.isfinite(obj_change_tol_rel) and dv_rel < float(obj_change_tol_rel):
            history["stop_reason"] = "obj_change_tol_rel"
            break
        if lsinfo["flag"] == -2 and dv == 0.0:
            history["stop_reason"] = "line_search_stalled"
            break

    history["n_evals"] = int(n_evals)
    return float(obj_sign * best_v), best_u, history


class EvaluationCache:
    """Single-point exact-bytes cache avoiding duplicate forward/adjoint evaluations."""

    def __init__(self, fn: Callable[[np.ndarray], Dict[str, Any]]) -> None:
        self._fn = fn
        self._last_key: Optional[bytes] = None
        self._last_val: Optional[Dict[str, Any]] = None
        self.calls = 0

    def __call__(self, u: np.ndarray) -> Dict[str, Any]:
        u_arr = np.clip(np.asarray(u, dtype=np.float64).ravel(), 0.0, 1.0)
        key = u_arr.tobytes()
        if self._last_key == key and self._last_val is not None:
            return self._last_val
        self.calls += 1
        res = self._fn(u_arr)
        self._last_key = key
        self._last_val = res
        return res


def solve_alm_projected_lbfgs(
    u0: ArrayLike,
    eval_alm_fn: Callable[[np.ndarray, np.ndarray, float], Dict[str, Any]],
    *,
    lin_eq: Optional[Dict[str, np.ndarray]] = None,
    lin_ineq: Optional[Dict[str, np.ndarray]] = None,
    rho0: float = 10.0,
    rho_scale: float = 3.0,
    rho_max: float = 5e4,
    max_outer: int = 7,
    inner_max_it: int = 18,
    viol_tol: float = 1e-3,
    grad_tol: float = 1e-4,
    obj_change_tol: float = 1e-6,
    verbose: bool = False,
) -> Dict[str, Any]:
    """PHR Augmented Lagrangian outer solver with inner ``unit_box_bfgs``.

    ``eval_alm_fn(u, mu, rho)`` evaluates one forward pass and one scalar
    adjoint pass, returning ``{"L_val", "L_grad", "obj", "c_vec", "max_viol", "failed"}``.
    """
    t0 = time.time()
    u_curr = np.clip(np.asarray(u0, dtype=np.float64).ravel().copy(), 0.0, 1.0)

    # Probe constraint vector length on initial point using scalar 0-D multiplier 0.0
    # (broadcasts seamlessly with any constraint vector shape (m_con,))
    mu_probe = np.array(0.0, dtype=np.float64)
    rho = float(rho0)

    probe = eval_alm_fn(u_curr, mu_probe, rho)
    c0 = np.asarray(probe["c_vec"], dtype=np.float64).ravel()
    m_con = int(c0.size)
    mu = np.zeros(m_con, dtype=np.float64)

    eval_history: List[Dict[str, Any]] = []
    outer_history: List[Dict[str, Any]] = []

    best_feas = {"obj": -float("inf"), "u": None, "c_vec": None, "max_viol": float("inf")}
    best_least = {
        "max_viol": float(probe["max_viol"]),
        "obj": float(probe["obj"]),
        "u": u_curr.copy(),
        "c_vec": c0.copy(),
    }

    def _record(ev: Dict[str, Any], u_vec: np.ndarray) -> None:
        nonlocal total_evals, best_feas, best_least
        total_evals += 1
        obj_v = float(ev["obj"])
        mv = float(ev["max_viol"])
        c_v = np.asarray(ev["c_vec"], dtype=np.float64).ravel()
        failed = bool(ev.get("failed", False))
        eval_history.append(
            {"eval": total_evals, "obj": obj_v, "max_viol": mv, "L_val": float(ev["L_val"]), "failed": failed}
        )
        if not failed:
            if mv <= float(viol_tol) and obj_v > float(best_feas["obj"]):
                best_feas = {"obj": obj_v, "u": u_vec.copy(), "c_vec": c_v.copy(), "max_viol": mv}
            if mv < float(best_least["max_viol"]) or (
                abs(mv - float(best_least["max_viol"])) <= 1e-6 and obj_v > float(best_least["obj"])
            ):
                best_least = {"max_viol": mv, "obj": obj_v, "u": u_vec.copy(), "c_vec": c_v.copy()}

    total_evals = 0
    _record(probe, u_curr)

    prev_viol = float(probe["max_viol"])
    prev_obj = float(probe["obj"])

    for outer in range(1, int(max_outer) + 1):
        cache_inner = EvaluationCache(lambda u_v, m_v=mu, r_v=rho: eval_alm_fn(u_v, m_v, r_v))

        def _inner_fg(u_v: np.ndarray) -> Tuple[float, np.ndarray]:
            u_c = np.clip(u_v, 0.0, 1.0)
            ev = cache_inner(u_c)
            _record(ev, u_c)
            return float(ev["L_val"]), np.asarray(ev["L_grad"], dtype=np.float64).ravel()

        _, u_next, inner_hist = unit_box_bfgs(
            u_curr,
            _inner_fg,
            maximize=False,
            lin_eq=lin_eq,
            lin_ineq=lin_ineq,
            max_it=inner_max_it,
            grad_tol=grad_tol,
            obj_change_tol=obj_change_tol,
            max_initial_update=0.08 if outer == 1 else 0.04,
            enforce_feasible=True,
            verbose=verbose,
        )

        # Evaluate true objective & constraints cleanly at outer iterate (reusing cache if already evaluated)
        was_cached = cache_inner._last_key == np.clip(np.asarray(u_next, dtype=np.float64).ravel(), 0.0, 1.0).tobytes()
        ev_end = cache_inner(u_next)
        if not was_cached:
            _record(ev_end, u_next)
        c_end = np.asarray(ev_end["c_vec"], dtype=np.float64).ravel()
        max_viol = float(ev_end["max_viol"])
        cur_obj = float(ev_end["obj"])

        # PHR multiplier & penalty parameter update
        if m_con > 0:
            mu = np.maximum(0.0, mu + rho * c_end)
            if max_viol > float(viol_tol) and max_viol > 0.5 * prev_viol:
                rho = min(rho * float(rho_scale), float(rho_max))

        outer_history.append(
            {
                "outer": outer,
                "obj": cur_obj,
                "max_viol": max_viol,
                "rho": float(rho),
                "mu_max": float(np.max(mu)) if mu.size else 0.0,
                "inner_iters": max(0, len(inner_hist["val"]) - 1),
                "evals_cum": total_evals,
            }
        )
        if verbose:
            print(
                f"[ALM] outer={outer} | obj={cur_obj:.6e} | max_viol={max_viol:.4e} | rho={rho:.1f} | evals={total_evals}",
                flush=True,
            )

        u_curr = u_next.copy()
        obj_diff = abs(cur_obj - prev_obj) / max(abs(cur_obj), 1.0)
        if max_viol <= float(viol_tol) and outer >= 2 and obj_diff < 1e-4:
            break
        prev_viol = max_viol
        prev_obj = cur_obj

    if best_feas["u"] is not None:
        u_opt = best_feas["u"]
        obj_opt = float(best_feas["obj"])
        max_v_opt = float(best_feas["max_viol"])
        c_opt = best_feas["c_vec"]
        feasible = True
    else:
        u_opt = best_least["u"]
        obj_opt = float(best_least["obj"])
        max_v_opt = float(best_least["max_viol"])
        c_opt = best_least["c_vec"]
        feasible = bool(max_v_opt <= float(viol_tol))

    return {
        "u_opt": u_opt,
        "obj_opt": obj_opt,
        "max_viol": max_v_opt,
        "c_opt": c_opt,
        "feasible": feasible,
        "n_evals": int(total_evals),
        "n_outer": len(outer_history),
        "wall_time_s": float(time.time() - t0),
        "history": eval_history,
        "outer_history": outer_history,
    }


def solve_ks_slsqp(
    u0: ArrayLike,
    eval_ks_fn: Callable[[np.ndarray], Dict[str, Any]],
    *,
    lin_eq: Optional[Dict[str, np.ndarray]] = None,
    lin_ineq: Optional[Dict[str, np.ndarray]] = None,
    max_it: int = 45,
    ftol: float = 1e-5,
    obj_scale: float = 1.0,
    viol_tol: float = 1e-3,
    verbose: bool = False,
) -> Dict[str, Any]:
    """KS-aggregated nonlinear constraint solver via evaluation-cached Multi-RHS ``SLSQP``."""
    t0 = time.time()
    u_start = np.clip(np.asarray(u0, dtype=np.float64).ravel().copy(), 0.0, 1.0)
    dim = int(u_start.size)

    eval_history: List[Dict[str, Any]] = []
    best_feas = {"obj": -float("inf"), "u": None, "c_vec": None, "max_viol": float("inf")}
    best_least = {"max_viol": float("inf"), "obj": -float("inf"), "u": u_start.copy(), "c_vec": np.empty(0)}

    def _wrapped_eval(u_vec: np.ndarray) -> Dict[str, Any]:
        nonlocal best_feas, best_least
        ev = eval_ks_fn(u_vec)
        obj_v = float(ev["obj"])
        mv = float(ev["max_true_viol"])
        c_v = np.asarray(ev["c_true"], dtype=np.float64).ravel()
        failed = bool(ev.get("failed", False))
        g_ks = np.asarray(ev["g_ks"], dtype=np.float64).ravel()

        eval_history.append(
            {
                "eval": len(eval_history) + 1,
                "obj": obj_v,
                "max_viol": mv,
                "max_ks": float(np.max(g_ks)) if g_ks.size else -float("inf"),
                "failed": failed,
            }
        )
        if not failed:
            if mv <= float(viol_tol) and obj_v > float(best_feas["obj"]):
                best_feas = {"obj": obj_v, "u": u_vec.copy(), "c_vec": c_v.copy(), "max_viol": mv}
            if mv < float(best_least["max_viol"]) or (
                abs(mv - float(best_least["max_viol"])) <= 1e-6 and obj_v > float(best_least["obj"])
            ):
                best_least = {"max_viol": mv, "obj": obj_v, "u": u_vec.copy(), "c_vec": c_v.copy()}

        if verbose:
            print(
                f"  [KS-SLSQP] eval={len(eval_history):3d} | obj={obj_v:.6e} | max_viol={mv:.4e} | max_ks={float(np.max(g_ks)) if g_ks.size else 0.0:.4e}",
                flush=True,
            )
        return ev

    cache = EvaluationCache(_wrapped_eval)
    sc = float(obj_scale) if obj_scale > 0.0 else 1.0

    # Seed cache on u_start so we know number of KS constraints
    ev0 = cache(u_start)
    has_ks = int(np.asarray(ev0["g_ks"]).size) > 0

    def _fun(u: np.ndarray) -> float:
        return -float(cache(u)["obj"]) / sc

    def _jac(u: np.ndarray) -> np.ndarray:
        return -np.asarray(cache(u)["grad_obj"], dtype=np.float64).ravel() / sc

    constraints: List[Dict[str, Any]] = []
    if has_ks:
        constraints.append(
            {
                "type": "ineq",
                "fun": lambda u: -np.asarray(cache(u)["g_ks"], dtype=np.float64).ravel(),
                "jac": lambda u: -np.asarray(cache(u)["J_ks"], dtype=np.float64),
            }
        )
    if lin_ineq is not None and len(lin_ineq.get("A", [])) > 0:
        Ai = np.asarray(lin_ineq["A"], dtype=np.float64)
        bi = np.asarray(lin_ineq["b"], dtype=np.float64).ravel()
        constraints.append(
            {
                "type": "ineq",
                "fun": lambda u, A=Ai, b=bi: b - A @ np.clip(np.asarray(u, dtype=np.float64), 0.0, 1.0),
                "jac": lambda u, A=Ai: -A,
            }
        )
    if lin_eq is not None and len(lin_eq.get("A", [])) > 0:
        Ae = np.asarray(lin_eq["A"], dtype=np.float64)
        be = np.asarray(lin_eq["b"], dtype=np.float64).ravel()
        constraints.append(
            {
                "type": "eq",
                "fun": lambda u, A=Ae, b=be: A @ np.clip(np.asarray(u, dtype=np.float64), 0.0, 1.0) - b,
                "jac": lambda u, A=Ae: A,
            }
        )

    bounds = [(0.0, 1.0)] * dim
    res = minimize(
        _fun,
        u_start,
        method="SLSQP",
        jac=_jac,
        bounds=bounds,
        constraints=constraints,
        options={"maxiter": int(max_it), "ftol": float(ftol), "disp": False},
    )

    # Ensure final SLSQP iterate is evaluated in best tracking
    u_slsqp = np.clip(np.asarray(res.x, dtype=np.float64).ravel(), 0.0, 1.0)
    ev_end = cache(u_slsqp)

    # Choose best feasible iterate (if SLSQP ended feasible and equal/better, use it)
    if best_feas["u"] is not None:
        u_opt = best_feas["u"]
        obj_opt = float(best_feas["obj"])
        max_v_opt = float(best_feas["max_viol"])
        c_opt = best_feas["c_vec"]
        feasible = True
    else:
        u_opt = best_least["u"]
        obj_opt = float(best_least["obj"])
        max_v_opt = float(best_least["max_viol"])
        c_opt = best_least["c_vec"]
        feasible = bool(max_v_opt <= float(viol_tol))

    msg = res.message.decode("utf-8", errors="replace") if isinstance(res.message, bytes) else str(res.message)
    return {
        "u_opt": u_opt,
        "obj_opt": obj_opt,
        "max_viol": max_v_opt,
        "c_opt": c_opt,
        "feasible": feasible,
        "n_evals": int(cache.calls),
        "n_iters": int(getattr(res, "nit", 0)),
        "slsqp_success": bool(res.success),
        "slsqp_message": msg,
        "wall_time_s": float(time.time() - t0),
        "history": eval_history,
        "ev_final": ev_end,
    }


__all__ = [
    "LimitedMemoryHessian",
    "unit_box_bfgs",
    "EvaluationCache",
    "solve_alm_projected_lbfgs",
    "solve_ks_slsqp",
]
