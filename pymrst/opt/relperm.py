"""Relative permeability endpoint & Corey exponent parameterization.

Supports:
- ``"swof"`` mode: Egg-compatible ``SWOF`` lookup-table endpoint scaling
  preserving exact baseline table values (``< 1e-14``) while parameterizing
  ``(swcr, sowcr, krw, kro)`` and optional exponent warping ``(nw, no)``.
- ``"corey"`` mode: Analytic Corey relative permeability curves over
  ``(swcr, sowcr, krw, kro)`` and optional ``(nw, no)``.

Provides ``ModelParameter``-compatible scaling/unscaling/gradient-chain
methods, ``ADI``-safe power evaluation (zero-base singularity guard),
non-mutating ``build_fluid(base_fluid, vals) -> ADIFluid``, and vectorized
state and parameter derivative evaluators for ``FastOilWaterAdapter``.
"""

from __future__ import annotations

import copy
from typing import Any, Callable, Dict, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.sparse import diags

from pymrst.ad.adi import ADI, _prepare_table, ad_clip, ad_interp1d
from pymrst.ad.fluid import ADIFluid

ArrayLike = Any

CANONICAL_RELPERM_PARAMS: Tuple[str, ...] = (
    "swcr",
    "sowcr",
    "krw",
    "kro",
    "nw",
    "no",
)

DEFAULT_RELPERM_BOX_LIMS: Dict[str, Tuple[float, float]] = {
    "swcr": (0.02, 0.45),
    "sowcr": (0.02, 0.45),
    "krw": (0.05, 1.50),
    "kro": (0.05, 1.50),
    "nw": (1.0, 6.0),
    "no": (1.0, 6.0),
}

DEFAULT_RELPERM_VALUES: Dict[str, float] = {
    "swcr": 0.15,
    "sowcr": 0.15,
    "krw": 0.80,
    "kro": 0.80,
    "nw": 2.0,
    "no": 2.0,
}


def _ad_safe_pow(x: Any, exp: float) -> Any:
    """Evaluate ``max(x, 0) ** exp`` safely for numeric arrays and ``ADI``.

    Protected ``ADI.__pow__`` evaluates ``b * np.power(a.val, b - 1.0)``
    without masking ``a.val <= 0``, which produces ``NaN``/``inf`` in
    Jacobians if ``exp < 1.0`` or when ``0 ** 0`` occurs. This helper
    explicitly zeroes derivatives wherever ``x.val <= 0`` (when ``exp != 1``).
    """
    e = float(exp)
    if e == 1.0:
        if isinstance(x, ADI):
            return x * 1.0
        if np.ndim(x) == 0:
            return float(x)
        return np.asarray(x, dtype=np.float64)
    if e == 0.0:
        if isinstance(x, ADI):
            return ADI(
                np.ones(x.val.size, dtype=np.float64),
                [0.0 * J for J in x.jac],
            )
        if np.ndim(x) == 0:
            return 1.0
        return np.ones_like(np.asarray(x, dtype=np.float64), dtype=np.float64)
    if isinstance(x, ADI):
        x_pos = np.maximum(x.val, 0.0)
        val = np.power(x_pos, e)
        d_da = np.zeros(x.val.size, dtype=np.float64)
        mask = x.val > 0.0
        if np.any(mask):
            d_da[mask] = e * np.power(x.val[mask], e - 1.0)
        n = int(x.val.size)
        if n == 1:
            scale = float(d_da[0])
            if scale == 0.0:
                new_jac = [0.0 * J for J in x.jac]
            else:
                new_jac = [(scale * J).tocsc() for J in x.jac]
        else:
            D = diags(d_da, offsets=0, shape=(n, n), format="csc", dtype=np.float64)
            new_jac = [(D @ J).tocsc() for J in x.jac]
        return ADI(val, new_jac)

    arr = np.maximum(np.asarray(x, dtype=np.float64), 0.0)
    out = np.power(arr, e)
    if np.ndim(x) == 0:
        return float(out)
    return out


def _unwrap_base_spec(fluid: Optional[ADIFluid]) -> Optional[Dict[str, Any]]:
    """Return underlying non-relperm_param ``fluid.spec`` if available."""
    if fluid is None:
        return None
    spec = getattr(fluid, "spec", None)
    if not isinstance(spec, dict):
        return None
    if spec.get("kind") == "relperm_param":
        return spec.get("base_spec")
    return spec


def _fast_interp_and_deriv(
    x_arr: np.ndarray,
    f_arr: np.ndarray,
    slopes: np.ndarray,
    ext_slopes: np.ndarray,
    xi: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Evaluate piecewise-linear table value and derivative matching ``ad_interp1d``."""
    n_seg_max = int(x_arr.size) - 2
    idx = np.searchsorted(x_arr, xi, side="right")
    seg = np.clip(idx - 1, 0, n_seg_max)
    val = f_arr[seg] + slopes[seg] * (xi - x_arr[seg])
    dy = ext_slopes[idx]
    return val, dy


class RelPermSpec:
    """Global relative-permeability parameter specification.

    Supports ``"swof"`` (``SWOF`` table endpoint scaling) and ``"corey"``
    (analytic Corey curves) over canonical parameters
    ``("swcr", "sowcr", "krw", "kro", "nw", "no")``.
    """

    def __init__(
        self,
        *,
        mode: str = "swof",
        base_fluid: Optional[ADIFluid] = None,
        active_params: Sequence[str] = ("swcr", "sowcr", "krw", "kro"),
        box_lims: Optional[Union[Dict[str, Tuple[float, float]], ArrayLike]] = None,
        scaling: Union[str, Dict[str, str], Sequence[str]] = "linear",
        defaults: Optional[Union[Dict[str, float], ArrayLike]] = None,
        nw_ref: float = 1.0,
        no_ref: float = 1.0,
    ) -> None:
        mode_l = str(mode).lower()
        if mode_l not in ("swof", "corey"):
            raise ValueError(f"Unsupported relperm mode {mode!r}; expected 'swof' or 'corey'.")
        self.mode: str = mode_l

        raw_ap = [str(p).lower() for p in active_params]
        if not raw_ap:
            raise ValueError("active_params must be non-empty.")
        if len(set(raw_ap)) != len(raw_ap):
            raise ValueError("active_params must not contain duplicate parameter names.")
        unknown = [p for p in raw_ap if p not in CANONICAL_RELPERM_PARAMS]
        if unknown:
            raise ValueError(
                f"Unknown relperm parameter(s) {unknown}; valid names are {CANONICAL_RELPERM_PARAMS}."
            )
        ap_set = set(raw_ap)
        self.active_params: Tuple[str, ...] = tuple(
            p for p in CANONICAL_RELPERM_PARAMS if p in ap_set
        )
        self.n_param: int = len(self.active_params)
        self.param_index: Dict[str, int] = {
            p: i for i, p in enumerate(self.active_params)
        }

        self.nw_ref: float = float(nw_ref)
        self.no_ref: float = float(no_ref)
        if self.nw_ref <= 0.0 or self.no_ref <= 0.0:
            raise ValueError("nw_ref and no_ref must be strictly positive.")

        base_spec = _unwrap_base_spec(base_fluid)

        if self.mode == "swof":
            if not isinstance(base_spec, dict) or "krW_tab" not in base_spec or "krO_tab" not in base_spec:
                raise ValueError(
                    "mode='swof' requires base_fluid with 'krW_tab' and 'krO_tab' in fluid.spec."
                )
            sw_raw, krw_raw = base_spec["krW_tab"]
            so_raw, kro_raw = base_spec["krO_tab"]

            sw_x, krw_f, sw_slopes = _prepare_table(sw_raw, krw_raw)
            so_x, kro_f, so_slopes = _prepare_table(so_raw, kro_raw)

            krw_max0 = float(np.max(krw_f))
            kro_max0 = float(np.max(kro_f))
            if krw_max0 <= 0.0 or kro_max0 <= 0.0:
                raise ValueError("Base SWOF tables must have positive maximum krw and kro.")

            kr_pts = base_spec.get("krPts") or (
                getattr(base_fluid, "krPts", None) if base_fluid is not None else None
            )

            zero_w = np.flatnonzero(krw_f <= 0.0)
            if zero_w.size > 0:
                swcr0 = float(sw_x[zero_w[-1]])
            elif isinstance(kr_pts, dict) and "w" in kr_pts:
                swcr0 = float(kr_pts["w"][1])
            else:
                swcr0 = float(sw_x[0])

            max_w = np.flatnonzero(krw_f >= krw_max0 - 1e-14)
            swu0 = float(sw_x[max_w[0]])

            zero_o = np.flatnonzero(kro_f <= np.finfo(np.float64).eps)
            if zero_o.size > 0:
                sowcr0 = float(so_x[zero_o[-1]])
            elif isinstance(kr_pts, dict) and "ow" in kr_pts:
                sowcr0 = float(kr_pts["ow"][1])
            else:
                sowcr0 = float(so_x[0])

            max_o = np.flatnonzero(kro_f >= kro_max0 - 1e-14)
            som0 = float(so_x[max_o[0]])

            if swu0 <= swcr0 or som0 <= sowcr0:
                raise ValueError(
                    f"Invalid base SWOF saturation windows: swcr0={swcr0}, swu0={swu0}, "
                    f"sowcr0={sowcr0}, som0={som0}."
                )

            self.swcr0: float = swcr0
            self.swu0: float = swu0
            self.krw_max0: float = krw_max0
            self.sowcr0: float = sowcr0
            self.som0: float = som0
            self.kro_max0: float = kro_max0
            self.delta_sw0: float = swu0 - swcr0
            self.delta_so0: float = som0 - sowcr0

            self.sw_tab: np.ndarray = sw_x.copy()
            self.krw_norm_tab: np.ndarray = (krw_f / krw_max0).copy()
            self.so_tab: np.ndarray = so_x.copy()
            self.kro_norm_tab: np.ndarray = (kro_f / kro_max0).copy()

            self._sw_slopes: np.ndarray = (sw_slopes / krw_max0).copy()
            self._sw_ext_slopes: np.ndarray = np.concatenate(
                (self._sw_slopes[:1], self._sw_slopes, self._sw_slopes[-1:])
            )
            self._so_slopes: np.ndarray = (so_slopes / kro_max0).copy()
            self._so_ext_slopes: np.ndarray = np.concatenate(
                (self._so_slopes[:1], self._so_slopes, self._so_slopes[-1:])
            )

            defaults_all: Dict[str, float] = {
                "swcr": swcr0,
                "sowcr": sowcr0,
                "krw": krw_max0,
                "kro": kro_max0,
                "nw": self.nw_ref,
                "no": self.no_ref,
            }
        else:
            defaults_all = dict(DEFAULT_RELPERM_VALUES)
            if isinstance(base_spec, dict) and base_spec.get("kind") == "simple":
                phases = str(base_spec["phases"])
                if "W" in phases and "O" in phases:
                    iw = phases.index("W")
                    io = phases.index("O")
                    smin_arr = np.asarray(base_spec["s_min"], dtype=np.float64)
                    n_arr = np.asarray(base_spec["n"], dtype=np.float64)
                    defaults_all["swcr"] = float(smin_arr[iw])
                    defaults_all["sowcr"] = float(smin_arr[io])
                    defaults_all["krw"] = 1.0
                    defaults_all["kro"] = 1.0
                    defaults_all["nw"] = max(1.0, float(n_arr[iw]))
                    defaults_all["no"] = max(1.0, float(n_arr[io]))
            elif base_fluid is not None and isinstance(getattr(base_fluid, "krPts", None), dict):
                kr_pts = base_fluid.krPts
                if "w" in kr_pts:
                    defaults_all["swcr"] = float(kr_pts["w"][1])
                    defaults_all["krw"] = float(kr_pts["w"][3])
                if "ow" in kr_pts:
                    defaults_all["sowcr"] = float(kr_pts["ow"][1])
                    defaults_all["kro"] = float(kr_pts["ow"][3])

        if defaults is not None:
            if isinstance(defaults, dict):
                for k, v in defaults.items():
                    kl = str(k).lower()
                    if kl not in CANONICAL_RELPERM_PARAMS:
                        raise ValueError(f"Unknown parameter {k!r} in defaults.")
                    defaults_all[kl] = float(v)
            else:
                d_arr = np.asarray(defaults, dtype=np.float64).ravel()
                if d_arr.size != self.n_param:
                    raise ValueError(
                        f"defaults length ({d_arr.size}) must match n_param ({self.n_param})."
                    )
                for i, p in enumerate(self.active_params):
                    defaults_all[p] = float(d_arr[i])

        bounds_map: Dict[str, Tuple[float, float]] = dict(DEFAULT_RELPERM_BOX_LIMS)
        if box_lims is not None:
            if isinstance(box_lims, dict):
                for k, v in box_lims.items():
                    kl = str(k).lower()
                    if kl not in CANONICAL_RELPERM_PARAMS:
                        raise ValueError(f"Unknown parameter {k!r} in box_lims.")
                    bounds_map[kl] = (float(v[0]), float(v[1]))
            else:
                b_arr = np.asarray(box_lims, dtype=np.float64)
                if b_arr.shape != (self.n_param, 2):
                    raise ValueError(
                        f"box_lims shape {b_arr.shape} must match ({self.n_param}, 2)."
                    )
                for i, p in enumerate(self.active_params):
                    bounds_map[p] = (float(b_arr[i, 0]), float(b_arr[i, 1]))
        elif self.mode == "corey":
            # Clamp auto-extracted s_min=0 defaults cleanly into default box if caller didn't override box_lims
            for p in ("swcr", "sowcr"):
                lo_b, hi_b = bounds_map[p]
                if defaults_all[p] < lo_b:
                    defaults_all[p] = lo_b
                elif defaults_all[p] > hi_b:
                    defaults_all[p] = hi_b

        self.box_lims: np.ndarray = np.array(
            [bounds_map[p] for p in self.active_params], dtype=np.float64
        )
        self.box_lims_dict: Dict[str, Tuple[float, float]] = {
            p: bounds_map[p] for p in self.active_params
        }

        if isinstance(scaling, str):
            scalings = [scaling.lower()] * self.n_param
        elif isinstance(scaling, dict):
            scalings = [str(scaling.get(p, "linear")).lower() for p in self.active_params]
        else:
            scalings = [str(s).lower() for s in scaling]
            if len(scalings) != self.n_param:
                raise ValueError(
                    f"scaling length ({len(scalings)}) must match n_param ({self.n_param})."
                )
        for s_mode in scalings:
            if s_mode not in ("linear", "log", "exp"):
                raise ValueError(f"Unsupported scaling {s_mode!r}.")
        self.scalings: Tuple[str, ...] = tuple(scalings)
        self.scaling: str = scalings[0] if len(set(scalings)) == 1 else "mixed"

        # Validate per-parameter bounds & ADI power singularity guards
        for i, p in enumerate(self.active_params):
            lo, hi = float(self.box_lims[i, 0]), float(self.box_lims[i, 1])
            if not (np.isfinite(lo) and np.isfinite(hi) and lo < hi):
                raise ValueError(f"Invalid box bounds ({lo}, {hi}) for parameter {p!r}.")
            if self.scalings[i] in ("log", "exp") and lo <= 0.0:
                raise ValueError(
                    f"Parameter {p!r} with {self.scalings[i]!r} scaling requires lower bound > 0, got {lo}."
                )
            if p in ("swcr", "sowcr") and lo < 0.0:
                raise ValueError(f"Saturation endpoint {p!r} lower bound must be >= 0, got {lo}.")
            if p in ("krw", "kro") and lo <= 0.0:
                raise ValueError(f"Endpoint relperm {p!r} lower bound must be > 0, got {lo}.")
            if p in ("nw", "no") and lo < 1.0:
                raise ValueError(
                    f"Exponent {p!r} lower bound must be >= 1.0 to avoid ADI zero-base power singularity, got {lo}."
                )

        # Validate saturation window non-degeneracy
        swcr_max = (
            float(bounds_map["swcr"][1])
            if "swcr" in self.param_index
            else float(defaults_all["swcr"])
        )
        sowcr_max = (
            float(bounds_map["sowcr"][1])
            if "sowcr" in self.param_index
            else float(defaults_all["sowcr"])
        )
        if swcr_max + sowcr_max > 0.95 + 1e-12:
            raise ValueError(
                f"Maximum critical saturations swcr_max ({swcr_max}) + sowcr_max ({sowcr_max}) "
                f"= {swcr_max + sowcr_max:.4f} exceeds 0.95."
            )

        if self.mode == "swof":
            swu_min = (self.swu0 + self.sowcr0) - sowcr_max
            som_min = (self.som0 + self.swcr0) - swcr_max
            if (swu_min - swcr_max) < 0.05 - 1e-12:
                raise ValueError(
                    f"SWOF water saturation window too narrow: swu_min - swcr_max = {swu_min - swcr_max:.4f} < 0.05."
                )
            if (som_min - sowcr_max) < 0.05 - 1e-12:
                raise ValueError(
                    f"SWOF oil saturation window too narrow: som_min - sowcr_max = {som_min - sowcr_max:.4f} < 0.05."
                )
            if "nw" in self.param_index and (float(bounds_map["nw"][0]) / self.nw_ref) < 1.0 - 1e-12:
                raise ValueError(
                    "Effective SWOF water exponent nw_min / nw_ref must be >= 1.0."
                )
            if "no" in self.param_index and (float(bounds_map["no"][0]) / self.no_ref) < 1.0 - 1e-12:
                raise ValueError(
                    "Effective SWOF oil exponent no_min / no_ref must be >= 1.0."
                )

        if defaults_all["nw"] < 1.0 or defaults_all["no"] < 1.0:
            raise ValueError("Default exponents nw and no must be >= 1.0.")
        if self.mode == "swof":
            if "nw" in self.param_index and (defaults_all["nw"] / self.nw_ref) < 1.0 - 1e-12:
                raise ValueError("Default SWOF effective exponent nw / nw_ref must be >= 1.0.")
            if "no" in self.param_index and (defaults_all["no"] / self.no_ref) < 1.0 - 1e-12:
                raise ValueError("Default SWOF effective exponent no / no_ref must be >= 1.0.")
        if defaults_all["swcr"] + defaults_all["sowcr"] > 0.95 + 1e-12:
            raise ValueError("Default swcr + sowcr must be <= 0.95.")

        self._defaults_all: Dict[str, float] = defaults_all
        self._defaults_vec: np.ndarray = np.array(
            [defaults_all[p] for p in self.active_params], dtype=np.float64
        )

    def get_defaults(self) -> np.ndarray:
        """Return default physical parameter vector in canonical ``active_params`` order."""
        return self._defaults_vec.copy()

    def get_defaults_dict(self) -> Dict[str, float]:
        """Return default physical parameters as a dictionary."""
        return {p: float(self._defaults_all[p]) for p in self.active_params}

    def _resolve_vals(self, vals: Any) -> Tuple[Dict[str, float], np.ndarray]:
        """Resolve array-like or dict ``vals`` into full parameter dict and active vector."""
        full = dict(self._defaults_all)
        if vals is None:
            return full, self._defaults_vec.copy()
        if isinstance(vals, dict):
            for k, v in vals.items():
                kl = str(k).lower()
                if kl not in CANONICAL_RELPERM_PARAMS:
                    raise ValueError(f"Unknown relperm parameter {k!r}.")
                full[kl] = float(v)
            vec = np.array([full[p] for p in self.active_params], dtype=np.float64)
            return full, vec

        arr = np.asarray(vals, dtype=np.float64).ravel()
        if arr.size != self.n_param:
            raise ValueError(f"Expected {self.n_param} relperm values, got {arr.size}.")
        for i, p in enumerate(self.active_params):
            full[p] = float(arr[i])
        return full, arr.copy()

    def scale(self, vals: Any) -> np.ndarray:
        """Map physical parameter values to scaled optimization coordinates ``[0, 1]``."""
        _, p_arr = self._resolve_vals(vals)
        lo = self.box_lims[:, 0]
        hi = self.box_lims[:, 1]
        span = hi - lo
        vs = (p_arr - lo) / span
        for i, sc in enumerate(self.scalings):
            if sc == "exp":
                base = hi[i] / lo[i]
                vs[i] = (np.power(base, vs[i]) - 1.0) / (base - 1.0)
            elif sc == "log":
                base = hi[i] / lo[i]
                vs[i] = np.log((base - 1.0) * vs[i] + 1.0) / np.log(base)
        return vs

    def unscale(self, pvec: ArrayLike) -> np.ndarray:
        """Map scaled optimization coordinates ``[0, 1]`` back to physical values."""
        v_arr = np.asarray(pvec, dtype=np.float64).ravel()
        if v_arr.size != self.n_param:
            raise ValueError(f"Expected {self.n_param} scaled values, got {v_arr.size}.")
        lo = self.box_lims[:, 0]
        hi = self.box_lims[:, 1]
        span = hi - lo
        pval = v_arr.copy()
        for i, sc in enumerate(self.scalings):
            if sc == "exp":
                base = hi[i] / lo[i]
                pval[i] = np.log((base - 1.0) * pval[i] + 1.0) / np.log(base)
            elif sc == "log":
                base = hi[i] / lo[i]
                pval[i] = (np.power(base, pval[i]) - 1.0) / (base - 1.0)
        return pval * span + lo

    def scale_gradient(self, g: ArrayLike, vals: Any) -> np.ndarray:
        """Apply chain rule ``d(unscale)/d(v_scaled)`` to physical gradient ``g``."""
        g_arr = np.asarray(g, dtype=np.float64).ravel()
        if g_arr.size != self.n_param:
            raise ValueError(f"Expected gradient of size {self.n_param}, got {g_arr.size}.")
        _, p_arr = self._resolve_vals(vals)
        lo = self.box_lims[:, 0]
        hi = self.box_lims[:, 1]
        span = hi - lo
        gs = g_arr * span
        for i, sc in enumerate(self.scalings):
            if sc == "linear":
                continue
            tmp = (p_arr[i] - lo[i]) / span[i]
            base = hi[i] / lo[i]
            if sc == "exp":
                d_exp = np.power(base, tmp) * (np.log(base) / (base - 1.0))
                gs[i] = gs[i] / d_exp
            elif sc == "log":
                d_log = (base - 1.0) / (((base - 1.0) * tmp + 1.0) * np.log(base))
                gs[i] = gs[i] / d_log
        return gs

    def _effective_exponents(self, full: Dict[str, float]) -> Tuple[float, float]:
        if self.mode == "corey":
            return float(full["nw"]), float(full["no"])
        aw = float(full["nw"]) / self.nw_ref if "nw" in self.param_index else 1.0
        ao = float(full["no"]) / self.no_ref if "no" in self.param_index else 1.0
        return aw, ao

    def make_kr_evaluators(
        self, vals: Any = None
    ) -> Tuple[
        Callable[[np.ndarray], Tuple[np.ndarray, np.ndarray]],
        Callable[[np.ndarray], Tuple[np.ndarray, np.ndarray]],
    ]:
        """Return vectorized ``(krW_fn(sW), krO_fn(sO))`` returning ``(val, der)``."""
        full, _ = self._resolve_vals(vals)
        swcr = float(full["swcr"])
        sowcr = float(full["sowcr"])
        krw_max = float(full["krw"])
        kro_max = float(full["kro"])
        aw, ao = self._effective_exponents(full)

        if self.mode == "corey":
            delta_s = 1.0 - swcr - sowcr
            if delta_s <= 0.0:
                raise ValueError(f"Degenerate mobile saturation window 1 - swcr - sowcr = {delta_s}.")
            inv_ds = 1.0 / delta_s

            def _eval_krw_corey(sW: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
                sw = np.asarray(sW, dtype=np.float64).ravel()
                u = (sw - swcr) * inv_ds
                in_rng = (u >= 0.0) & (u <= 1.0)
                uc = np.clip(u, 0.0, 1.0)
                krw = krw_max * np.power(uc, aw)
                if aw == 1.0:
                    dkrw = np.where(in_rng, krw_max * inv_ds, 0.0)
                else:
                    du = np.zeros(sw.size, dtype=np.float64)
                    pos = uc > 0.0
                    if np.any(pos):
                        du[pos] = krw_max * aw * np.power(uc[pos], aw - 1.0)
                    dkrw = np.where(in_rng, du * inv_ds, 0.0)
                return krw, dkrw

            def _eval_kro_corey(sO: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
                so = np.asarray(sO, dtype=np.float64).ravel()
                v = (so - sowcr) * inv_ds
                in_rng = (v >= 0.0) & (v <= 1.0)
                vc = np.clip(v, 0.0, 1.0)
                kro = kro_max * np.power(vc, ao)
                if ao == 1.0:
                    dkro = np.where(in_rng, kro_max * inv_ds, 0.0)
                else:
                    dv = np.zeros(so.size, dtype=np.float64)
                    pos = vc > 0.0
                    if np.any(pos):
                        dv[pos] = kro_max * ao * np.power(vc[pos], ao - 1.0)
                    dkro = np.where(in_rng, dv * inv_ds, 0.0)
                return kro, dkro

            return _eval_krw_corey, _eval_kro_corey

        # mode == "swof"
        swu = (self.swu0 + self.sowcr0) - sowcr
        som = (self.som0 + self.swcr0) - swcr
        delta_sw = swu - swcr
        delta_so = som - sowcr
        if delta_sw <= 0.0 or delta_so <= 0.0:
            raise ValueError(
                f"Degenerate SWOF saturation windows: delta_sw={delta_sw}, delta_so={delta_so}."
            )
        inv_dsw = 1.0 / delta_sw
        inv_dso = 1.0 / delta_so
        swcr0 = self.swcr0
        sowcr0 = self.sowcr0
        dsw0 = self.delta_sw0
        dso0 = self.delta_so0
        sw_x, sw_f, sw_sl, sw_esl = (
            self.sw_tab,
            self.krw_norm_tab,
            self._sw_slopes,
            self._sw_ext_slopes,
        )
        so_x, so_f, so_sl, so_esl = (
            self.so_tab,
            self.kro_norm_tab,
            self._so_slopes,
            self._so_ext_slopes,
        )

        def _eval_krw_swof(sW: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            sw = np.asarray(sW, dtype=np.float64).ravel()
            u = (sw - swcr) * inv_dsw
            in_rng = (u >= 0.0) & (u <= 1.0)
            uc = np.clip(u, 0.0, 1.0)
            s_tilde = swcr0 + uc * dsw0
            tw, dtw = _fast_interp_and_deriv(sw_x, sw_f, sw_sl, sw_esl, s_tilde)
            if aw == 1.0:
                krw = krw_max * tw
                dkrw = np.where(in_rng, krw_max * dtw * (dsw0 * inv_dsw), 0.0)
            else:
                tw_pos = np.maximum(tw, 0.0)
                krw = krw_max * np.power(tw_pos, aw)
                gw = np.zeros(sw.size, dtype=np.float64)
                pos = tw > 0.0
                if np.any(pos):
                    gw[pos] = krw_max * aw * np.power(tw[pos], aw - 1.0)
                dkrw = np.where(in_rng, gw * dtw * (dsw0 * inv_dsw), 0.0)
            return krw, dkrw

        def _eval_kro_swof(sO: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            so = np.asarray(sO, dtype=np.float64).ravel()
            v = (so - sowcr) * inv_dso
            in_rng = (v >= 0.0) & (v <= 1.0)
            vc = np.clip(v, 0.0, 1.0)
            s_tilde = sowcr0 + vc * dso0
            to, dto = _fast_interp_and_deriv(so_x, so_f, so_sl, so_esl, s_tilde)
            if ao == 1.0:
                kro = kro_max * to
                dkro = np.where(in_rng, kro_max * dto * (dso0 * inv_dso), 0.0)
            else:
                to_pos = np.maximum(to, 0.0)
                kro = kro_max * np.power(to_pos, ao)
                go = np.zeros(so.size, dtype=np.float64)
                pos = to > 0.0
                if np.any(pos):
                    go[pos] = kro_max * ao * np.power(to[pos], ao - 1.0)
                dkro = np.where(in_rng, go * dto * (dso0 * inv_dso), 0.0)
            return kro, dkro

        return _eval_krw_swof, _eval_kro_swof

    def eval_kr_and_state_derivs(
        self, sW: ArrayLike, vals: Any = None
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate ``(krW, dkrW_dsW, krO, dkrO_dsO)`` at water saturation ``sW``."""
        sw = np.asarray(sW, dtype=np.float64).ravel()
        so = 1.0 - sw
        krw_fn, kro_fn = self.make_kr_evaluators(vals)
        krW, dkrW_dsW = krw_fn(sw)
        krO, dkrO_dsO = kro_fn(so)
        return krW, dkrW_dsW, krO, dkrO_dsO

    def eval_kr_and_param_derivs(
        self, sW: ArrayLike, vals: Any = None
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate ``(krW, krO, dkrW_dtheta, dkrO_dtheta)`` at water saturation ``sW``."""
        sw = np.asarray(sW, dtype=np.float64).ravel()
        so = 1.0 - sw
        nc = int(sw.size)
        full, _ = self._resolve_vals(vals)
        swcr = float(full["swcr"])
        sowcr = float(full["sowcr"])
        krw_max = float(full["krw"])
        kro_max = float(full["kro"])
        aw, ao = self._effective_exponents(full)

        dkrW_dtheta = np.zeros((nc, self.n_param), dtype=np.float64)
        dkrO_dtheta = np.zeros((nc, self.n_param), dtype=np.float64)

        if self.mode == "corey":
            delta_s = 1.0 - swcr - sowcr
            if delta_s <= 0.0:
                raise ValueError(f"Degenerate mobile saturation window 1 - swcr - sowcr = {delta_s}.")
            inv_ds = 1.0 / delta_s

            u = (sw - swcr) * inv_ds
            in_w = (u >= 0.0) & (u <= 1.0)
            uc = np.clip(u, 0.0, 1.0)
            uc_pow = np.power(uc, aw)
            krW = krw_max * uc_pow

            if aw == 1.0:
                gw = np.where(in_w, krw_max * inv_ds, 0.0)
            else:
                du = np.zeros(nc, dtype=np.float64)
                pos_w = uc > 0.0
                if np.any(pos_w):
                    du[pos_w] = krw_max * aw * np.power(uc[pos_w], aw - 1.0)
                gw = np.where(in_w, du * inv_ds, 0.0)

            v = (so - sowcr) * inv_ds
            in_o = (v >= 0.0) & (v <= 1.0)
            vc = np.clip(v, 0.0, 1.0)
            vc_pow = np.power(vc, ao)
            krO = kro_max * vc_pow

            if ao == 1.0:
                go = np.where(in_o, kro_max * inv_ds, 0.0)
            else:
                dv = np.zeros(nc, dtype=np.float64)
                pos_o = vc > 0.0
                if np.any(pos_o):
                    dv[pos_o] = kro_max * ao * np.power(vc[pos_o], ao - 1.0)
                go = np.where(in_o, dv * inv_ds, 0.0)

            for i, p in enumerate(self.active_params):
                if p == "swcr":
                    dkrW_dtheta[:, i] = gw * (u - 1.0)
                    dkrO_dtheta[:, i] = go * v
                elif p == "sowcr":
                    dkrW_dtheta[:, i] = gw * u
                    dkrO_dtheta[:, i] = go * (v - 1.0)
                elif p == "krw":
                    dkrW_dtheta[:, i] = uc_pow
                elif p == "kro":
                    dkrO_dtheta[:, i] = vc_pow
                elif p == "nw":
                    m_log = (uc > 0.0) & (uc < 1.0)
                    if np.any(m_log):
                        dkrW_dtheta[m_log, i] = krW[m_log] * np.log(uc[m_log])
                elif p == "no":
                    m_log = (vc > 0.0) & (vc < 1.0)
                    if np.any(m_log):
                        dkrO_dtheta[m_log, i] = krO[m_log] * np.log(vc[m_log])

            return krW, krO, dkrW_dtheta, dkrO_dtheta

        # mode == "swof"
        swu = (self.swu0 + self.sowcr0) - sowcr
        som = (self.som0 + self.swcr0) - swcr
        delta_sw = swu - swcr
        delta_so = som - sowcr
        if delta_sw <= 0.0 or delta_so <= 0.0:
            raise ValueError(
                f"Degenerate SWOF saturation windows: delta_sw={delta_sw}, delta_so={delta_so}."
            )
        inv_dsw = 1.0 / delta_sw
        inv_dso = 1.0 / delta_so

        u = (sw - swcr) * inv_dsw
        in_w = (u >= 0.0) & (u <= 1.0)
        uc = np.clip(u, 0.0, 1.0)
        s_tilde_w = self.swcr0 + uc * self.delta_sw0
        tw, dtw = _fast_interp_and_deriv(
            self.sw_tab,
            self.krw_norm_tab,
            self._sw_slopes,
            self._sw_ext_slopes,
            s_tilde_w,
        )
        tw_pos = np.maximum(tw, 0.0)
        tw_pow = tw_pos if aw == 1.0 else np.power(tw_pos, aw)
        krW = krw_max * tw_pow

        if aw == 1.0:
            gw_base = np.where(in_w, krw_max * dtw * (self.delta_sw0 * inv_dsw), 0.0)
        else:
            gw_t = np.zeros(nc, dtype=np.float64)
            pos_w = tw > 0.0
            if np.any(pos_w):
                gw_t[pos_w] = krw_max * aw * np.power(tw[pos_w], aw - 1.0)
            gw_base = np.where(in_w, gw_t * dtw * (self.delta_sw0 * inv_dsw), 0.0)

        v = (so - sowcr) * inv_dso
        in_o = (v >= 0.0) & (v <= 1.0)
        vc = np.clip(v, 0.0, 1.0)
        s_tilde_o = self.sowcr0 + vc * self.delta_so0
        to, dto = _fast_interp_and_deriv(
            self.so_tab,
            self.kro_norm_tab,
            self._so_slopes,
            self._so_ext_slopes,
            s_tilde_o,
        )
        to_pos = np.maximum(to, 0.0)
        to_pow = to_pos if ao == 1.0 else np.power(to_pos, ao)
        krO = kro_max * to_pow

        if ao == 1.0:
            go_base = np.where(in_o, kro_max * dto * (self.delta_so0 * inv_dso), 0.0)
        else:
            go_t = np.zeros(nc, dtype=np.float64)
            pos_o = to > 0.0
            if np.any(pos_o):
                go_t[pos_o] = kro_max * ao * np.power(to[pos_o], ao - 1.0)
            go_base = np.where(in_o, go_t * dto * (self.delta_so0 * inv_dso), 0.0)

        for i, p in enumerate(self.active_params):
            if p == "swcr":
                dkrW_dtheta[:, i] = gw_base * (u - 1.0)
                dkrO_dtheta[:, i] = go_base * v
            elif p == "sowcr":
                dkrW_dtheta[:, i] = gw_base * u
                dkrO_dtheta[:, i] = go_base * (v - 1.0)
            elif p == "krw":
                dkrW_dtheta[:, i] = tw_pow
            elif p == "kro":
                dkrO_dtheta[:, i] = to_pow
            elif p == "nw":
                m_log = (tw > 0.0) & (tw < 1.0)
                if np.any(m_log):
                    dkrW_dtheta[m_log, i] = (
                        krW[m_log] * np.log(tw[m_log]) * (1.0 / self.nw_ref)
                    )
            elif p == "no":
                m_log = (to > 0.0) & (to < 1.0)
                if np.any(m_log):
                    dkrO_dtheta[m_log, i] = (
                        krO[m_log] * np.log(to[m_log]) * (1.0 / self.no_ref)
                    )

        return krW, krO, dkrW_dtheta, dkrO_dtheta

    def make_deriv_fn(
        self, vals: Any = None
    ) -> Callable[[np.ndarray], Tuple[np.ndarray, np.ndarray]]:
        """Return ``relperm_deriv_fn(sW) -> (dkrW_dtheta, dkrO_dtheta)`` for ``fast_adjoint_multi_rhs``."""
        _, val_vec = self._resolve_vals(vals)

        def _deriv_fn(sW: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            _, _, dkrW_dtheta, dkrO_dtheta = self.eval_kr_and_param_derivs(sW, val_vec)
            return dkrW_dtheta, dkrO_dtheta

        return _deriv_fn

    def build_fluid(self, base_fluid: ADIFluid, vals: Any = None) -> ADIFluid:
        """Construct a NEW ``ADIFluid`` without mutating ``base_fluid`` or ``base_fluid.spec``."""
        full, val_vec = self._resolve_vals(vals)
        swcr = float(full["swcr"])
        sowcr = float(full["sowcr"])
        krw_max = float(full["krw"])
        kro_max = float(full["kro"])
        aw, ao = self._effective_exponents(full)

        if self.mode == "corey":
            delta_s = 1.0 - swcr - sowcr
            if delta_s <= 0.0:
                raise ValueError(f"Degenerate mobile saturation window 1 - swcr - sowcr = {delta_s}.")
            inv_ds = 1.0 / delta_s

            def _krw_ad(sW: Any, sw0: float = swcr, ids: float = inv_ds, km: float = krw_max, exp_w: float = aw) -> Any:
                uc = ad_clip((sW - sw0) * ids, 0.0, 1.0)
                return km * _ad_safe_pow(uc, exp_w)

            def _kro_ad(sO: Any, so0: float = sowcr, ids: float = inv_ds, km: float = kro_max, exp_o: float = ao) -> Any:
                vc = ad_clip((sO - so0) * ids, 0.0, 1.0)
                return km * _ad_safe_pow(vc, exp_o)
        else:
            swu = (self.swu0 + self.sowcr0) - sowcr
            som = (self.som0 + self.swcr0) - swcr
            delta_sw = swu - swcr
            delta_so = som - sowcr
            if delta_sw <= 0.0 or delta_so <= 0.0:
                raise ValueError(
                    f"Degenerate SWOF saturation windows: delta_sw={delta_sw}, delta_so={delta_so}."
                )
            inv_dsw = 1.0 / delta_sw
            inv_dso = 1.0 / delta_so
            sw_tab = self.sw_tab
            krw_ntab = self.krw_norm_tab
            so_tab = self.so_tab
            kro_ntab = self.kro_norm_tab
            swcr0 = self.swcr0
            sowcr0 = self.sowcr0
            dsw0 = self.delta_sw0
            dso0 = self.delta_so0

            def _krw_ad(
                sW: Any,
                swc: float = swcr,
                idsw: float = inv_dsw,
                km: float = krw_max,
                exp_w: float = aw,
                sx: np.ndarray = sw_tab,
                ky: np.ndarray = krw_ntab,
                s0: float = swcr0,
                ds0: float = dsw0,
            ) -> Any:
                uc = ad_clip((sW - swc) * idsw, 0.0, 1.0)
                s_tilde = s0 + uc * ds0
                tw = ad_interp1d(sx, ky, s_tilde)
                return km * _ad_safe_pow(tw, exp_w)

            def _kro_ad(
                sO: Any,
                soc: float = sowcr,
                idso: float = inv_dso,
                km: float = kro_max,
                exp_o: float = ao,
                sx: np.ndarray = so_tab,
                ky: np.ndarray = kro_ntab,
                s0: float = sowcr0,
                ds0: float = dso0,
            ) -> Any:
                vc = ad_clip((sO - soc) * idso, 0.0, 1.0)
                s_tilde = s0 + vc * ds0
                to = ad_interp1d(sx, ky, s_tilde)
                return km * _ad_safe_pow(to, exp_o)

        base_kr_pts = getattr(base_fluid, "krPts", None)
        copied_kr_pts = (
            {k: (v.copy() if hasattr(v, "copy") else v) for k, v in base_kr_pts.items()}
            if isinstance(base_kr_pts, dict)
            else None
        )

        raw_base_spec = _unwrap_base_spec(base_fluid)
        copied_base_spec = (
            copy.deepcopy(raw_base_spec) if raw_base_spec is not None else None
        )

        new_spec: Dict[str, Any] = {
            "kind": "relperm_param",
            "relperm_spec": self,
            "relperm_vals": val_vec.copy(),
            "base_spec": copied_base_spec,
            "base_fluid_callables": {
                "bW": base_fluid.bW,
                "bO": base_fluid.bO,
                "bG": base_fluid.bG,
                "muW": base_fluid.muW,
                "muO": base_fluid.muO,
                "muG": base_fluid.muG,
                "pcOW": base_fluid.pcOW,
                "pvMultR": base_fluid.pvMultR,
            },
        }

        return ADIFluid(
            phases=base_fluid.phases,
            rhoWS=base_fluid.rhoWS,
            rhoOS=base_fluid.rhoOS,
            rhoGS=base_fluid.rhoGS,
            bW=base_fluid.bW,
            bO=base_fluid.bO,
            bG=base_fluid.bG,
            muW=base_fluid.muW,
            muO=base_fluid.muO,
            muG=base_fluid.muG,
            krW=_krw_ad,
            krO=_kro_ad,
            krG=base_fluid.krG,
            krOW=_kro_ad,
            krOG=base_fluid.krOG,
            pcOW=base_fluid.pcOW,
            krPts=copied_kr_pts,
            cW=base_fluid.cW,
            muWr=base_fluid.muWr,
            cR=base_fluid.cR,
            pvMultR=base_fluid.pvMultR,
            pRef=base_fluid.pRef,
            spec=new_spec,
        )


class SWOFEndpointScaler(RelPermSpec):
    """Egg-compatible ``SWOF`` lookup-table endpoint scaler."""

    def __init__(
        self,
        base_fluid: ADIFluid,
        *,
        active_params: Sequence[str] = ("swcr", "sowcr", "krw", "kro"),
        box_lims: Optional[Union[Dict[str, Tuple[float, float]], ArrayLike]] = None,
        scaling: Union[str, Dict[str, str], Sequence[str]] = "linear",
        defaults: Optional[Union[Dict[str, float], ArrayLike]] = None,
        nw_ref: float = 1.0,
        no_ref: float = 1.0,
    ) -> None:
        super().__init__(
            mode="swof",
            base_fluid=base_fluid,
            active_params=active_params,
            box_lims=box_lims,
            scaling=scaling,
            defaults=defaults,
            nw_ref=nw_ref,
            no_ref=no_ref,
        )


class CoreyRelPerm(RelPermSpec):
    """Analytic Corey relative permeability parameterization."""

    def __init__(
        self,
        base_fluid: Optional[ADIFluid] = None,
        *,
        active_params: Sequence[str] = ("swcr", "sowcr", "krw", "kro", "nw", "no"),
        box_lims: Optional[Union[Dict[str, Tuple[float, float]], ArrayLike]] = None,
        scaling: Union[str, Dict[str, str], Sequence[str]] = "linear",
        defaults: Optional[Union[Dict[str, float], ArrayLike]] = None,
    ) -> None:
        super().__init__(
            mode="corey",
            base_fluid=base_fluid,
            active_params=active_params,
            box_lims=box_lims,
            scaling=scaling,
            defaults=defaults,
        )


def build_parameterized_fluid(
    base_fluid: ADIFluid,
    vals: Any = None,
    *,
    mode: Optional[str] = None,
    spec: Optional[RelPermSpec] = None,
    active_params: Sequence[str] = ("swcr", "sowcr", "krw", "kro"),
    box_lims: Optional[Union[Dict[str, Tuple[float, float]], ArrayLike]] = None,
    scaling: Union[str, Dict[str, str], Sequence[str]] = "linear",
    defaults: Optional[Union[Dict[str, float], ArrayLike]] = None,
    nw_ref: float = 1.0,
    no_ref: float = 1.0,
) -> ADIFluid:
    """Build a new parameterized ``ADIFluid`` from ``base_fluid`` without mutating it."""
    if spec is None:
        use_mode = mode
        if use_mode is None:
            raw_spec = _unwrap_base_spec(base_fluid)
            if isinstance(raw_spec, dict) and "krW_tab" in raw_spec and "krO_tab" in raw_spec:
                use_mode = "swof"
            else:
                use_mode = "corey"
        spec = RelPermSpec(
            mode=use_mode,
            base_fluid=base_fluid,
            active_params=active_params,
            box_lims=box_lims,
            scaling=scaling,
            defaults=defaults,
            nw_ref=nw_ref,
            no_ref=no_ref,
        )
    return spec.build_fluid(base_fluid, vals)


__all__ = [
    "CANONICAL_RELPERM_PARAMS",
    "DEFAULT_RELPERM_BOX_LIMS",
    "DEFAULT_RELPERM_VALUES",
    "RelPermSpec",
    "SWOFEndpointScaler",
    "CoreyRelPerm",
    "build_parameterized_fluid",
]
