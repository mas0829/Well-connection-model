"""Portable weight serialization and optional PyTorch bridge for Hybrid GPSNet MLPs.

Provides zero-dependency ``.npz`` export/import of trained ``SmoothResidualMLP``
or ``HybridResidualEnsemble`` weights alongside ``TorchHybridResidualModule``,
which mirrors exact NumPy forward & physical projection math inside ``torch.nn``
whenever PyTorch is installed (raising a clear ``ImportError`` otherwise).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from pymrst.torch_physics.torch_layer import TORCH_AVAILABLE, _ModuleBase, _require_torch

if TORCH_AVAILABLE:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F


def _export_single_mlp(mlp: Any) -> Dict[str, Any]:
    return {
        "d_in": int(mlp.d_in),
        "d_out": int(mlp.d_out),
        "hidden_dims": tuple(int(x) for x in mlp.hidden_dims),
        "n_prod": int(mlp.n_prod),
        "n_inj": int(mlp.n_inj),
        "is_residual": bool(mlp.is_residual),
        "beta_pos": float(mlp.beta_pos),
        "p_min_bar": float(mlp.p_min_bar),
        "x_mean": np.asarray(mlp.x_mean, dtype=np.float64).copy(),
        "x_std": np.asarray(mlp.x_std, dtype=np.float64).copy(),
        "y_scale": np.asarray(mlp.y_scale, dtype=np.float64).copy(),
        "W1": np.asarray(mlp.W1, dtype=np.float64).copy(),
        "b1": np.asarray(mlp.b1, dtype=np.float64).copy(),
        "W2": np.asarray(mlp.W2, dtype=np.float64).copy(),
        "b2": np.asarray(mlp.b2, dtype=np.float64).copy(),
        "W3": np.asarray(mlp.W3, dtype=np.float64).copy(),
        "b3": np.asarray(mlp.b3, dtype=np.float64).copy(),
    }


def export_hybrid_mlp_weights(mlp_or_ensemble: Any) -> Dict[str, Any]:
    """Serialize a ``SmoothResidualMLP`` or ensemble into a portable weight dictionary."""
    if hasattr(mlp_or_ensemble, "members"):
        members = list(mlp_or_ensemble.members)
        if not members:
            raise ValueError("Cannot export weights from an unfitted/empty ensemble.")
        return {
            "kind": "ensemble",
            "n_members": len(members),
            "well_names": [str(x) for x in getattr(mlp_or_ensemble, "well_names", [])],
            "inj_indices": np.asarray(getattr(mlp_or_ensemble, "inj_indices", []), dtype=np.intp).copy(),
            "prod_indices": np.asarray(getattr(mlp_or_ensemble, "prod_indices", []), dtype=np.intp).copy(),
            "members": [_export_single_mlp(m) for m in members],
        }
    return {
        "kind": "single",
        "n_members": 1,
        "well_names": [],
        "inj_indices": np.empty(0, dtype=np.intp),
        "prod_indices": np.empty(0, dtype=np.intp),
        "members": [_export_single_mlp(mlp_or_ensemble)],
    }


def save_hybrid_weights_npz(path: Any, payload: Dict[str, Any]) -> Path:
    """Save exported Hybrid MLP / ensemble weights atomically to an ``.npz`` archive."""
    out_p = Path(path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    members = list(payload["members"])
    n_m = len(members)
    if n_m == 0:
        raise ValueError("Weight payload contains zero members.")

    m0 = members[0]
    arrays: Dict[str, Any] = {
        "kind": np.array([str(payload.get("kind", "ensemble"))]),
        "n_members": np.array([n_m], dtype=np.intp),
        "meta_dims": np.array(
            [
                int(m0["d_in"]),
                int(m0["d_out"]),
                int(m0["hidden_dims"][0]),
                int(m0["hidden_dims"][1]),
                int(m0["n_prod"]),
                int(m0["n_inj"]),
                1 if bool(m0["is_residual"]) else 0,
            ],
            dtype=np.intp,
        ),
        "meta_floats": np.array([float(m0["beta_pos"]), float(m0["p_min_bar"])], dtype=np.float64),
        "well_names": np.asarray(payload.get("well_names", []), dtype=str),
        "inj_indices": np.asarray(payload.get("inj_indices", []), dtype=np.intp),
        "prod_indices": np.asarray(payload.get("prod_indices", []), dtype=np.intp),
    }
    for k, m in enumerate(members):
        for key in ("x_mean", "x_std", "y_scale", "W1", "b1", "W2", "b2", "W3", "b3"):
            arrays[f"m{k}_{key}"] = np.asarray(m[key], dtype=np.float64)

    tmp = out_p.with_name(out_p.name + ".tmp")
    with open(str(tmp), "wb") as f:
        np.savez(f, **arrays)
    os.replace(str(tmp), str(out_p))
    return out_p


def load_hybrid_weights_npz(path: Any) -> Dict[str, Any]:
    """Load and validate an ``.npz`` archive produced by :func:`save_hybrid_weights_npz`."""
    in_p = Path(path)
    with np.load(str(in_p), allow_pickle=False) as d:
        required = {"kind", "n_members", "meta_dims", "meta_floats"}
        missing = [k for k in sorted(required) if k not in d]
        if missing:
            raise ValueError(f"Invalid hybrid weights archive {in_p}; missing keys {missing}.")
        n_m = int(d["n_members"][0])
        md = [int(x) for x in d["meta_dims"]]
        mf = [float(x) for x in d["meta_floats"]]
        members: List[Dict[str, Any]] = []
        for k in range(n_m):
            members.append(
                {
                    "d_in": md[0],
                    "d_out": md[1],
                    "hidden_dims": (md[2], md[3]),
                    "n_prod": md[4],
                    "n_inj": md[5],
                    "is_residual": bool(md[6]),
                    "beta_pos": mf[0],
                    "p_min_bar": mf[1],
                    "x_mean": np.asarray(d[f"m{k}_x_mean"], dtype=np.float64).copy(),
                    "x_std": np.asarray(d[f"m{k}_x_std"], dtype=np.float64).copy(),
                    "y_scale": np.asarray(d[f"m{k}_y_scale"], dtype=np.float64).copy(),
                    "W1": np.asarray(d[f"m{k}_W1"], dtype=np.float64).copy(),
                    "b1": np.asarray(d[f"m{k}_b1"], dtype=np.float64).copy(),
                    "W2": np.asarray(d[f"m{k}_W2"], dtype=np.float64).copy(),
                    "b2": np.asarray(d[f"m{k}_b2"], dtype=np.float64).copy(),
                    "W3": np.asarray(d[f"m{k}_W3"], dtype=np.float64).copy(),
                    "b3": np.asarray(d[f"m{k}_b3"], dtype=np.float64).copy(),
                }
            )
        return {
            "kind": str(d["kind"][0]),
            "n_members": n_m,
            "well_names": [str(x) for x in d["well_names"]] if "well_names" in d else [],
            "inj_indices": np.asarray(d["inj_indices"], dtype=np.intp).copy() if "inj_indices" in d else np.empty(0, dtype=np.intp),
            "prod_indices": np.asarray(d["prod_indices"], dtype=np.intp).copy() if "prod_indices" in d else np.empty(0, dtype=np.intp),
            "members": members,
        }


def reconstruct_smooth_mlp(member_dict: Dict[str, Any]) -> Any:
    """Reconstruct a NumPy :class:`SmoothResidualMLP` from serialized weight dict."""
    from pymrst.opt.hybrid_residual import SmoothResidualMLP

    mlp = SmoothResidualMLP(
        d_in=int(member_dict["d_in"]),
        d_out=int(member_dict["d_out"]),
        hidden_dims=tuple(int(x) for x in member_dict["hidden_dims"]),
        n_prod=int(member_dict["n_prod"]),
        n_inj=int(member_dict["n_inj"]),
        is_residual=bool(member_dict["is_residual"]),
        beta_pos=float(member_dict["beta_pos"]),
        p_min_bar=float(member_dict["p_min_bar"]),
    )
    mlp.x_mean = np.asarray(member_dict["x_mean"], dtype=np.float64).copy()
    mlp.x_std = np.asarray(member_dict["x_std"], dtype=np.float64).copy()
    mlp.y_scale = np.asarray(member_dict["y_scale"], dtype=np.float64).copy()
    mlp.W1 = np.asarray(member_dict["W1"], dtype=np.float64).copy()
    mlp.b1 = np.asarray(member_dict["b1"], dtype=np.float64).copy()
    mlp.W2 = np.asarray(member_dict["W2"], dtype=np.float64).copy()
    mlp.b2 = np.asarray(member_dict["b2"], dtype=np.float64).copy()
    mlp.W3 = np.asarray(member_dict["W3"], dtype=np.float64).copy()
    mlp.b3 = np.asarray(member_dict["b3"], dtype=np.float64).copy()
    return mlp


class TorchHybridResidualModule(_ModuleBase):  # pragma: no cover - active when torch installed
    """Differentiable PyTorch mirror of ``SmoothResidualMLP`` loaded from NumPy weights."""

    def __init__(
        self,
        member_dict: Dict[str, Any],
        *,
        dtype: Optional[Any] = None,
    ) -> None:
        _require_torch()
        super().__init__()
        use_dtype = torch.float64 if dtype is None else dtype
        d_in = int(member_dict["d_in"])
        d_out = int(member_dict["d_out"])
        h1, h2 = (int(x) for x in member_dict["hidden_dims"])

        self.n_prod = int(member_dict["n_prod"])
        self.n_inj = int(member_dict["n_inj"])
        self.is_residual = bool(member_dict["is_residual"])
        self.beta_pos = float(member_dict["beta_pos"])
        self.p_min_bar = float(member_dict["p_min_bar"])

        self.register_buffer("x_mean", torch.as_tensor(member_dict["x_mean"], dtype=use_dtype))
        self.register_buffer("x_std", torch.as_tensor(member_dict["x_std"], dtype=use_dtype))
        self.register_buffer("y_scale", torch.as_tensor(member_dict["y_scale"], dtype=use_dtype))

        self.fc1 = nn.Linear(d_in, h1).to(dtype=use_dtype)
        self.fc2 = nn.Linear(h1, h2).to(dtype=use_dtype)
        self.fc3 = nn.Linear(h2, d_out).to(dtype=use_dtype)
        with torch.no_grad():
            self.fc1.weight.copy_(torch.as_tensor(member_dict["W1"].T, dtype=use_dtype))
            self.fc1.bias.copy_(torch.as_tensor(member_dict["b1"], dtype=use_dtype))
            self.fc2.weight.copy_(torch.as_tensor(member_dict["W2"].T, dtype=use_dtype))
            self.fc2.bias.copy_(torch.as_tensor(member_dict["b2"], dtype=use_dtype))
            self.fc3.weight.copy_(torch.as_tensor(member_dict["W3"].T, dtype=use_dtype))
            self.fc3.bias.copy_(torch.as_tensor(member_dict["b3"], dtype=use_dtype))

    def forward(
        self, X: Any, Y_phys: Any, p_stat: Any
    ) -> Tuple[Any, Any]:
        xn = (X - self.x_mean) / self.x_std
        h = torch.tanh(self.fc1(xn))
        h = torch.tanh(self.fc2(h))
        raw = self.fc3(h) * self.y_scale
        base = Y_phys if self.is_residual else torch.zeros_like(Y_phys)
        pre = base + raw
        np_c = self.n_prod
        sp_qo = F.softplus(pre[:, :np_c], beta=self.beta_pos)
        sp_qw = F.softplus(pre[:, np_c : 2 * np_c], beta=self.beta_pos)
        sp_bhp = F.softplus(pre[:, 2 * np_c :] - self.p_min_bar, beta=self.beta_pos)
        y_hat = torch.cat([p_stat * sp_qo, p_stat * sp_qw, self.p_min_bar + sp_bhp], dim=1)
        return y_hat, raw


__all__ = [
    "export_hybrid_mlp_weights",
    "save_hybrid_weights_npz",
    "load_hybrid_weights_npz",
    "reconstruct_smooth_mlp",
    "TorchHybridResidualModule",
]
