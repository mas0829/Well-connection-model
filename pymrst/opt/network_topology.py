"""Dead-end-free waterflood network topology, dual/multi-channel parallel edges, and virtual aquifer node.

Implements Phase 2 Requirements R1, R2, and R3 non-destructively inside ``pymrst/opt/``
without modifying any core solver or legacy ``pymrst/network/`` file:

- **R1 (Dead-End-Free Topology)**: Strictly 1 shared cell per well (``0 .. nw-1``),
  contiguous strictly interior cells per edge, zero degree-0 or degree-1 non-well
  interior cells, zero unused/zeroed-out dummy faces, and dummy grid sizing
  ``L_cell = max(10.0, 200.0 * r_max)`` guaranteeing ``re >> r_w``.
- **R2 (Dual/K-Channel Parallel Edges)**: Preserves parallel edges between the same
  well pair ``(u, v)`` without deduplication, with asymmetric symmetry-breaking
  initialization (``channel_T_ratios``, ``channel_pv_ratios``) so channel adjoint
  gradients are distinct from iteration 0.
- **R3 (Virtual Aquifer Node)**: Physical large-pore-volume water-bearing aquifer
  cell connected via internal TPFA faces (``bc=None, src=None``) with deterministic
  compressibility validation and exact discrete adjoint compatibility for ``pv_aq``
  and ``T_aq``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from pymrst.ad.adi import value
from pymrst.ad.adjoint import ModelParameter, SimulationSetup, _copy_schedule, _copy_well
from pymrst.ad.oilwater import TwoPhaseOilWaterModel
from pymrst.ad.operators import setup_operators_tpfa
from pymrst.ad.solver import Schedule
from pymrst.core.geometry import compute_geometry
from pymrst.core.grid import cart_grid
from pymrst.core.rock import make_rock
from pymrst.core.state import State, init_state
from pymrst.core.well import Well, add_well
from pymrst.units import barsa

ArrayLike = Any


def _default_channel_T_ratios(k_channels: int) -> np.ndarray:
    """Return asymmetric symmetry-breaking initial transmissibility ratios for ``k_channels``."""
    k = int(k_channels)
    if k <= 1:
        return np.ones(1, dtype=np.float64)
    if k == 2:
        return np.array([1.8, 0.25], dtype=np.float64)
    return np.array([2.0 * (0.35 ** idx) for idx in range(k)], dtype=np.float64)


def _default_channel_pv_ratios(k_channels: int) -> np.ndarray:
    """Return asymmetric symmetry-breaking initial pore-volume fractions summing to 1.0."""
    k = int(k_channels)
    if k <= 1:
        return np.ones(1, dtype=np.float64)
    if k == 2:
        return np.array([0.35, 0.65], dtype=np.float64)
    weights = np.arange(1, k + 1, dtype=np.float64)
    return weights / float(np.sum(weights))


def _default_channel_name(channel: int, k_channels: int) -> str:
    """Return a human-readable channel role label."""
    if k_channels <= 1:
        return "main"
    if channel == 0:
        return "fast"
    if channel == k_channels - 1:
        return "slow"
    return "ch{}".format(int(channel))


@dataclass
class WaterfloodEdgeSpec:
    """Metadata and initial physical properties for a single interwell flow channel."""

    edge_id: int
    u: int
    v: int
    channel: int
    channel_name: str
    n_interior: int
    T_init: float
    pv_init: float
    label: str


@dataclass
class AquiferSpec:
    """Physical virtual aquifer node specification connected via internal TPFA faces."""

    pv_aq: float
    T_aq: Union[float, Sequence[float]]
    targets: Union[str, Sequence[int]] = "producers"
    p0_aq: Optional[float] = None
    sW0_aq: float = 1.0
    lump_T: bool = False
    allow_incompressible: bool = False
    name: str = "AQUIFER"

    def __post_init__(self) -> None:
        self.pv_aq = float(self.pv_aq)
        if not np.isfinite(self.pv_aq) or self.pv_aq <= 0.0:
            raise ValueError(f"AquiferSpec.pv_aq must be finite and > 0, got {self.pv_aq}.")

        self.sW0_aq = float(self.sW0_aq)
        if not np.isfinite(self.sW0_aq) or self.sW0_aq < 0.0 or self.sW0_aq > 1.0:
            raise ValueError(f"AquiferSpec.sW0_aq must lie in [0.0, 1.0], got {self.sW0_aq}.")

        if self.p0_aq is not None:
            self.p0_aq = float(self.p0_aq)
            if not np.isfinite(self.p0_aq):
                raise ValueError(f"AquiferSpec.p0_aq must be finite, got {self.p0_aq}.")

        self.lump_T = bool(self.lump_T)
        self.allow_incompressible = bool(self.allow_incompressible)
        self.name = str(self.name)

        if np.ndim(self.T_aq) == 0:
            t_val = float(self.T_aq)
            if not np.isfinite(t_val) or t_val <= 0.0:
                raise ValueError(f"AquiferSpec.T_aq must be finite and > 0, got {t_val}.")
            self.T_aq = t_val
        else:
            t_raw = np.asarray(self.T_aq, dtype=np.float64)
            if t_raw.ndim != 1 or t_raw.size == 0:
                raise ValueError("AquiferSpec.T_aq sequence must be 1D and non-empty.")
            if not np.all(np.isfinite(t_raw)) or np.any(t_raw <= 0.0):
                raise ValueError("All entries of AquiferSpec.T_aq must be finite and > 0.")
            self.T_aq = [float(x) for x in t_raw.tolist()]

        if isinstance(self.targets, str):
            if self.targets.lower() != "producers":
                raise ValueError(
                    f"Unsupported AquiferSpec.targets string {self.targets!r}; expected 'producers' or sequence of indices."
                )
            self.targets = "producers"
        else:
            tgt_arr = np.asarray(self.targets, dtype=np.intp).ravel()
            if tgt_arr.size == 0:
                raise ValueError("AquiferSpec.targets must not be empty.")
            if len(set(int(x) for x in tgt_arr.tolist())) != int(tgt_arr.size):
                raise ValueError("AquiferSpec.targets must not contain duplicate well indices.")
            self.targets = [int(x) for x in tgt_arr.tolist()]

    def resolve_targets_and_T(self, W_in: Sequence[Well]) -> Tuple[np.ndarray, np.ndarray]:
        """Resolve 0-based target well indices and per-connection initial ``T_aq``."""
        nw = len(W_in)
        if isinstance(self.targets, str):
            tgt_list = [k for k, w in enumerate(W_in) if int(w.sign) < 0]
            if not tgt_list:
                raise ValueError(
                    "AquiferSpec.targets='producers' found zero producer wells (w.sign < 0)."
                )
        else:
            tgt_list = [int(x) for x in self.targets]
            if not tgt_list:
                raise ValueError("AquiferSpec.targets must not be empty.")
            if any(k < 0 or k >= nw for k in tgt_list):
                raise ValueError(
                    f"AquiferSpec.targets indices must lie in [0, {nw - 1}], got {tgt_list}."
                )
            if len(set(tgt_list)) != len(tgt_list):
                raise ValueError("AquiferSpec.targets must not contain duplicate indices.")

        targets_arr = np.asarray(tgt_list, dtype=np.intp)
        n_tgt = int(targets_arr.size)

        if np.ndim(self.T_aq) == 0:
            t_arr = np.full(n_tgt, float(self.T_aq), dtype=np.float64)
        else:
            t_seq = np.asarray(self.T_aq, dtype=np.float64).ravel()
            if t_seq.size == 1:
                t_arr = np.full(n_tgt, float(t_seq[0]), dtype=np.float64)
            elif t_seq.size == n_tgt:
                t_arr = t_seq.copy()
            else:
                raise ValueError(
                    f"AquiferSpec.T_aq length ({t_seq.size}) must be 1 or match resolved targets ({n_tgt})."
                )

        if not np.all(np.isfinite(t_arr)) or np.any(t_arr <= 0.0):
            raise ValueError("All resolved AquiferSpec.T_aq entries must be finite and > 0.")

        return targets_arr, t_arr


def _check_aquifer_compressibility(fluid: Any, p0: float) -> None:
    """Verify nonzero water or rock compressibility when virtual aquifer is enabled."""
    dp = 1.0 * barsa
    p_probe = np.array([float(p0), float(p0) + float(dp)], dtype=np.float64)

    bw_vals = value(fluid.bW(p_probe))
    bw_diff = abs(float(bw_vals[1]) - float(bw_vals[0])) if bw_vals.size >= 2 else 0.0

    pvm_fn = getattr(fluid, "pvMultR", None)
    pvm_diff = 0.0
    if pvm_fn is not None:
        pvm_vals = value(pvm_fn(p_probe))
        pvm_diff = abs(float(pvm_vals[1]) - float(pvm_vals[0])) if pvm_vals.size >= 2 else 0.0

    if bw_diff <= 0.0 and pvm_diff <= 0.0:
        raise ValueError(
            "Virtual aquifer requires nonzero water or rock compressibility unless allow_incompressible=True."
        )


@dataclass
class WaterfloodNetworkGraph:
    """Dead-end-free interwell network graph (duck-type compatible with ``NetworkGraph``)."""

    num_nodes: int
    end_nodes: np.ndarray
    nodes: np.ndarray
    well: np.ndarray
    subwell: np.ndarray
    name: List[str]
    cells: List[List[int]]
    x_data: np.ndarray
    y_data: np.ndarray
    z_data: np.ndarray
    cell_ix: List[np.ndarray] = field(default_factory=list)
    face_ix: List[np.ndarray] = field(default_factory=list)
    face_ix_nodes: Optional[np.ndarray] = None
    T: Optional[np.ndarray] = None
    pv: Optional[np.ndarray] = None
    well_cells: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.intp))
    edge_specs: List[WaterfloodEdgeSpec] = field(default_factory=list)
    channel_ids: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.intp))
    aquifer_cell_ix: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.intp))
    aquifer_face_ix: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.intp))
    aquifer_target_nodes: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.intp))
    aquifer_T_init: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    aquifer_pv_init: float = 0.0

    @property
    def num_edges(self) -> int:
        return int(self.end_nodes.shape[0])


class DeadEndFreeGPSNet:
    """Dead-end-free interwell pipe-network surrogate with parallel channels & optional virtual aquifer.

    Duck-type compatible with :class:`pymrst.network.gpsnet.GPSNet`,
    :class:`pymrst.opt.fast_oilwater.FastOilWaterAdapter`,
    :class:`pymrst.opt.calibration.GPSNetCalibrator`, and
    :func:`pymrst.opt.diagnostics.diagnose_interwell_channels`.
    """

    def __init__(
        self,
        *,
        nc: int,
        W_in: Sequence[Well],
        network_type: str,
        graph: WaterfloodNetworkGraph,
        W: Sequence[Well],
        state0: State,
        model: TwoPhaseOilWaterModel,
        aquifer_spec: Optional[AquiferSpec] = None,
        well_pv_fraction: float = 0.05,
        p0: float = 100.0 * barsa,
        s0: Optional[np.ndarray] = None,
    ) -> None:
        self.nc = int(nc)
        self.W_in = list(W_in)
        self.type = str(network_type)
        self.graph = graph
        self.W = list(W)
        self.state0 = state0
        self.model = model
        self.aquifer_spec = aquifer_spec
        self.has_aquifer = bool(
            aquifer_spec is not None and graph.aquifer_cell_ix.size > 0
        )
        self.well_pv_fraction = float(well_pv_fraction)
        self._p0 = float(p0)
        self._s0 = (
            np.array([0.0, 1.0], dtype=np.float64)
            if s0 is None
            else np.asarray(s0, dtype=np.float64).ravel().copy()
        )

    def get_mapping(self, kind: str) -> Tuple[np.ndarray, np.ndarray]:
        """Return 0-based ``(group_no, subset_indices)`` for cells, faces, or aquifer."""
        key = str(kind).lower()
        if key == "cells":
            indices = self.graph.cell_ix
            edge_parts: List[np.ndarray] = []
            sub_parts: List[np.ndarray] = []
            for i, ix in enumerate(indices):
                edge_parts.append(np.full(ix.size, i, dtype=np.intp))
                sub_parts.append(ix)
            if not sub_parts:
                return np.empty(0, dtype=np.intp), np.empty(0, dtype=np.intp)
            return np.concatenate(edge_parts), np.concatenate(sub_parts)

        if key == "faces":
            indices = self.graph.face_ix
            edge_parts = []
            sub_parts = []
            for i, ix in enumerate(indices):
                edge_parts.append(np.full(ix.size, i, dtype=np.intp))
                sub_parts.append(ix)
            if not sub_parts:
                return np.empty(0, dtype=np.intp), np.empty(0, dtype=np.intp)
            return np.concatenate(edge_parts), np.concatenate(sub_parts)

        if key == "aquifer_cells":
            aq_c = self.graph.aquifer_cell_ix
            if aq_c.size == 0:
                return np.empty(0, dtype=np.intp), np.empty(0, dtype=np.intp)
            return np.zeros(aq_c.size, dtype=np.intp), aq_c.copy()

        if key == "aquifer_faces":
            aq_f = self.graph.aquifer_face_ix
            if aq_f.size == 0:
                return np.empty(0, dtype=np.intp), np.empty(0, dtype=np.intp)
            n_aq_f = int(aq_f.size)
            if self.aquifer_spec is not None and self.aquifer_spec.lump_T:
                lump = np.zeros(n_aq_f, dtype=np.intp)
            else:
                lump = np.arange(n_aq_f, dtype=np.intp)
            return lump, aq_f.copy()

        raise ValueError(
            f"Unknown mapping type {kind!r}; expected 'cells', 'faces', 'aquifer_cells', or 'aquifer_faces'."
        )

    def get_scaled_parameter_vector(
        self,
        setup: SimulationSetup,
        params: Sequence[ModelParameter],
        *,
        connscale: Any = 1.0,
        rand_sw: bool = False,
        rng: Optional[Any] = None,
    ) -> np.ndarray:
        """Return initial scaled ``[0, 1]`` parameter vector for structural & aquifer parameters."""
        n_p = len(params)
        if np.ndim(connscale) == 0:
            cs_arr = np.full(n_p, float(connscale), dtype=np.float64)
        else:
            cs_arr = np.asarray(connscale, dtype=np.float64).ravel()
            if cs_arr.size != n_p:
                raise ValueError("connscale length must match len(params).")

        rand_gen = np.random.RandomState() if rng is None else rng
        scaled_parts: List[np.ndarray] = []
        for k, p in enumerate(params):
            val = p.get_parameter(setup)
            lname = p.name.lower()
            if lname == "conntrans":
                val = cs_arr[k] * val
            elif lname == "sw" and rand_sw:
                val = rand_gen.rand(val.size)
            scaled_parts.append(p.scale(val))
        return np.concatenate(scaled_parts) if scaled_parts else np.empty(0, dtype=np.float64)

    def validate_dead_end_free(
        self, *, allow_disconnected_wells: bool = False
    ) -> Dict[str, Any]:
        """Verify all dead-end-free cell, face, degree, and well-cell invariants."""
        nw = len(self.W)
        nc_total = int(self.model.G.cells.num)
        nf_total = int(self.model.operators.nf)
        N = np.asarray(self.model.operators.N, dtype=np.intp)
        T = np.asarray(self.model.operators.T, dtype=np.float64).ravel()
        pv = np.asarray(self.model.operators.pv, dtype=np.float64).ravel()

        if nc_total != int(self.model.operators.nc) or pv.size != nc_total:
            raise ValueError(
                f"Cell count mismatch: G.cells.num={nc_total}, operators.nc={self.model.operators.nc}, pv.size={pv.size}."
            )
        if N.shape != (nf_total, 2) or T.size != nf_total:
            raise ValueError(
                f"Face count mismatch: N.shape={N.shape}, T.size={T.size}, nf={nf_total}."
            )
        if np.any(pv <= 0.0) or not np.all(np.isfinite(pv)):
            raise ValueError("All cell pore volumes must be finite and strictly > 0.")
        if np.any(T <= 0.0) or not np.all(np.isfinite(T)):
            raise ValueError("All face transmissibilities must be finite and strictly > 0 (zero unused faces).")
        if np.any(N < 0) or np.any(N >= nc_total):
            raise ValueError("Operators.N contains out-of-range cell indices.")
        if np.any(N[:, 0] == N[:, 1]):
            raise ValueError("Operators.N contains self-loop faces.")

        well_cells = np.asarray(self.graph.well_cells, dtype=np.intp).ravel()
        if well_cells.size != nw:
            raise ValueError(f"graph.well_cells length ({well_cells.size}) != nw ({nw}).")
        for k, w in enumerate(self.W):
            if w.cells.size != 1 or int(w.cells[0]) != int(well_cells[k]):
                raise ValueError(
                    f"Well {k} ({w.name}) must have exactly 1 cell equal to {well_cells[k]}, got {w.cells}."
                )

        int_parts = [np.asarray(c, dtype=np.intp).ravel() for c in self.graph.cell_ix]
        for e, c_arr in enumerate(int_parts):
            if c_arr.size < 1:
                raise ValueError(f"Edge {e} has {c_arr.size} interior cells; expected >= 1.")
        interior_cells = np.concatenate(int_parts) if int_parts else np.empty(0, dtype=np.intp)
        aquifer_cells = np.asarray(self.graph.aquifer_cell_ix, dtype=np.intp).ravel()

        all_cell_parts = np.concatenate([well_cells, interior_cells, aquifer_cells])
        if all_cell_parts.size != nc_total or np.unique(all_cell_parts).size != nc_total:
            raise ValueError(
                "Well, interior, and aquifer cells do not form an exact disjoint union of [0, nc_total)."
            )
        if not np.array_equal(np.sort(all_cell_parts), np.arange(nc_total, dtype=np.intp)):
            raise ValueError("Cell partition does not exactly cover [0, nc_total).")

        face_parts = [np.asarray(f, dtype=np.intp).ravel() for f in self.graph.face_ix]
        edge_faces = np.concatenate(face_parts) if face_parts else np.empty(0, dtype=np.intp)
        aquifer_faces = np.asarray(self.graph.aquifer_face_ix, dtype=np.intp).ravel()

        all_face_parts = np.concatenate([edge_faces, aquifer_faces])
        if all_face_parts.size != nf_total or np.unique(all_face_parts).size != nf_total:
            raise ValueError(
                "Edge faces and aquifer faces do not form an exact disjoint union of [0, nf_total)."
            )
        if not np.array_equal(np.sort(all_face_parts), np.arange(nf_total, dtype=np.intp)):
            raise ValueError("Face partition does not exactly cover [0, nf_total).")

        # Verify chain topology for every edge
        en = self.graph.end_nodes
        for e in range(self.graph.num_edges):
            u = int(en[e, 0])
            v = int(en[e, 1])
            c_chain = np.concatenate(([well_cells[u]], int_parts[e], [well_cells[v]]))
            f_chain = face_parts[e]
            if f_chain.size != c_chain.size - 1:
                raise ValueError(f"Edge {e} face count mismatch.")
            expected_N = np.column_stack([c_chain[:-1], c_chain[1:]])
            if not np.array_equal(N[f_chain], expected_N):
                raise ValueError(f"Edge {e} faces do not match contiguous chain N[f].")

        deg = np.bincount(N.ravel(), minlength=nc_total)
        if interior_cells.size > 0:
            int_deg = deg[interior_cells]
            if not np.all(int_deg == 2):
                bad = interior_cells[int_deg != 2]
                raise ValueError(
                    f"Interior cells must have degree strictly == 2; found degrees {int_deg[int_deg != 2]} at cells {bad}."
                )
            min_int_deg = int(np.min(int_deg))
            max_int_deg = int(np.max(int_deg))
        else:
            min_int_deg = 0
            max_int_deg = 0

        if aquifer_cells.size > 0:
            aq_deg = deg[aquifer_cells]
            if int(aq_deg[0]) != int(aquifer_faces.size) or int(aq_deg[0]) < 1:
                raise ValueError(
                    f"Aquifer cell degree ({aq_deg[0]}) must equal number of aquifer faces ({aquifer_faces.size})."
                )

        well_deg = deg[well_cells]
        disconnected_wells = [int(k) for k in range(nw) if int(well_deg[k]) == 0]
        if not allow_disconnected_wells and disconnected_wells:
            raise ValueError(
                f"Disconnected wells with degree 0 found: {disconnected_wells}."
            )

        n_deg0_interior = int(np.sum(deg[interior_cells] == 0)) if interior_cells.size > 0 else 0
        n_deg1_interior = int(np.sum(deg[interior_cells] == 1)) if interior_cells.size > 0 else 0

        return {
            "valid": True,
            "nc_total": nc_total,
            "nf_total": nf_total,
            "n_wells": nw,
            "n_edges": self.graph.num_edges,
            "n_interior_cells": int(interior_cells.size),
            "n_aquifer_cells": int(aquifer_cells.size),
            "n_aquifer_faces": int(aquifer_faces.size),
            "min_interior_degree": min_int_deg,
            "max_interior_degree": max_int_deg,
            "n_deg0_non_well": n_deg0_interior,
            "n_deg1_non_well": n_deg1_interior,
            "n_unused_faces": 0,
            "disconnected_wells": disconnected_wells,
            "well_degrees": well_deg.copy(),
        }

    def extract_subgraph(
        self,
        kept_edge_indices: Sequence[int],
        *,
        edge_pv_values: Optional[np.ndarray] = None,
        edge_T_values: Optional[np.ndarray] = None,
        wi_values: Optional[np.ndarray] = None,
        well_pv: Optional[np.ndarray] = None,
        aquifer_pv: Optional[float] = None,
        aquifer_T: Optional[np.ndarray] = None,
        fluid: Optional[Any] = None,
        base_setup: Optional[SimulationSetup] = None,
        allow_disconnected_wells: bool = False,
    ) -> Tuple["DeadEndFreeGPSNet", Optional[SimulationSetup]]:
        """Physically rebuild a clean dead-end-free network over surviving edges ``kept_edge_indices``."""
        kept = np.asarray(kept_edge_indices, dtype=np.intp).ravel()
        E_orig = self.graph.num_edges
        if kept.size == 0:
            raise ValueError("kept_edge_indices must contain at least one edge.")
        if np.any(kept < 0) or np.any(kept >= E_orig):
            raise ValueError(
                f"kept_edge_indices must lie in [0, {E_orig - 1}], got {kept.tolist()}."
            )
        if np.unique(kept).size != kept.size:
            raise ValueError("kept_edge_indices must not contain duplicates.")

        src_model = self.model if base_setup is None else base_setup.model
        src_pv = np.asarray(src_model.operators.pv, dtype=np.float64).ravel()
        src_T = np.asarray(src_model.operators.T, dtype=np.float64).ravel()
        nw = len(self.W)
        E_kept = int(kept.size)

        if edge_pv_values is not None:
            pv_arr = np.asarray(edge_pv_values, dtype=np.float64).ravel()
            if pv_arr.size == E_orig:
                edge_pv_use = pv_arr[kept].copy()
            elif pv_arr.size == E_kept:
                edge_pv_use = pv_arr.copy()
            else:
                raise ValueError(
                    f"edge_pv_values size ({pv_arr.size}) must equal E_orig ({E_orig}) or E_kept ({E_kept})."
                )
        else:
            edge_pv_use = np.array(
                [float(np.sum(src_pv[self.graph.cell_ix[int(e)]])) for e in kept],
                dtype=np.float64,
            )

        if edge_T_values is not None:
            t_arr = np.asarray(edge_T_values, dtype=np.float64).ravel()
            if t_arr.size == E_orig:
                edge_T_use = t_arr[kept].copy()
            elif t_arr.size == E_kept:
                edge_T_use = t_arr.copy()
            else:
                raise ValueError(
                    f"edge_T_values size ({t_arr.size}) must equal E_orig ({E_orig}) or E_kept ({E_kept})."
                )
        else:
            edge_T_use = np.array(
                [float(np.mean(src_T[self.graph.face_ix[int(e)]])) for e in kept],
                dtype=np.float64,
            )

        if np.any(edge_pv_use <= 0.0) or not np.all(np.isfinite(edge_pv_use)):
            raise ValueError("All kept edge_pv values must be finite and > 0.")
        if np.any(edge_T_use <= 0.0) or not np.all(np.isfinite(edge_T_use)):
            raise ValueError("All kept edge_T values must be finite and > 0.")

        if well_pv is not None:
            well_pv_use = np.asarray(well_pv, dtype=np.float64).ravel().copy()
            if well_pv_use.size != nw:
                raise ValueError(f"well_pv length ({well_pv_use.size}) must match nw ({nw}).")
        else:
            well_pv_use = np.asarray(
                src_pv[self.graph.well_cells], dtype=np.float64
            ).copy()
        if np.any(well_pv_use <= 0.0) or not np.all(np.isfinite(well_pv_use)):
            raise ValueError("All well_pv entries must be finite and > 0.")

        if wi_values is not None:
            wi_arr = np.asarray(wi_values, dtype=np.float64).ravel()
            if wi_arr.size != nw:
                raise ValueError(f"wi_values length ({wi_arr.size}) must match nw ({nw}).")
            if np.any(wi_arr <= 0.0) or not np.all(np.isfinite(wi_arr)):
                raise ValueError("All wi_values must be finite and > 0.")
        else:
            wi_arr = None

        fluid_use = (
            fluid
            if fluid is not None
            else (base_setup.model.fluid if base_setup is not None else self.model.fluid)
        )

        aq_spec_use: Optional[AquiferSpec] = None
        if self.has_aquifer and self.aquifer_spec is not None:
            aq_pv_use = (
                float(aquifer_pv)
                if aquifer_pv is not None
                else float(src_pv[self.graph.aquifer_cell_ix[0]])
            )
            if aquifer_T is not None:
                aq_T_raw = np.asarray(aquifer_T, dtype=np.float64).ravel()
                if aq_T_raw.size == 1:
                    aq_T_use: Union[float, List[float]] = float(aq_T_raw[0])
                elif aq_T_raw.size == self.graph.aquifer_face_ix.size:
                    aq_T_use = [float(x) for x in aq_T_raw.tolist()]
                else:
                    raise ValueError(
                        f"aquifer_T size ({aq_T_raw.size}) must be 1 or {self.graph.aquifer_face_ix.size}."
                    )
            else:
                aq_T_use = [
                    float(x) for x in src_T[self.graph.aquifer_face_ix].tolist()
                ]
            aq_spec_use = AquiferSpec(
                pv_aq=aq_pv_use,
                T_aq=aq_T_use,
                targets=self.aquifer_spec.targets,
                p0_aq=self.aquifer_spec.p0_aq,
                sW0_aq=self.aquifer_spec.sW0_aq,
                lump_T=self.aquifer_spec.lump_T,
                allow_incompressible=self.aquifer_spec.allow_incompressible,
                name=self.aquifer_spec.name,
            )
        elif aquifer_pv is not None or aquifer_T is not None:
            raise ValueError("aquifer_pv / aquifer_T supplied, but source network has no aquifer.")

        kept_specs_orig = [self.graph.edge_specs[int(e)] for e in kept]
        end_nodes_new = self.graph.end_nodes[kept].copy()
        n_int_per_edge = [int(es.n_interior) for es in kept_specs_orig]
        channel_ids_new = np.array([int(es.channel) for es in kept_specs_orig], dtype=np.intp)
        channel_names_new = [str(es.channel_name) for es in kept_specs_orig]
        labels_new = [str(es.label) for es in kept_specs_orig]

        well_coords = np.column_stack(
            [self.graph.x_data, self.graph.y_data, self.graph.z_data]
        )

        # Construct W_ref carrying updated WI if available
        W_ref = [_copy_well(w) for w in self.W_in]
        if wi_arr is not None:
            for k, w in enumerate(W_ref):
                w.WI = np.array([float(wi_arr[k])], dtype=np.float64)

        sub_net = _assemble_dead_end_free_network(
            W_in=W_ref,
            end_nodes=end_nodes_new,
            n_int_per_edge=n_int_per_edge,
            channel_ids=channel_ids_new,
            channel_names=channel_names_new,
            edge_labels=labels_new,
            edge_T=edge_T_use,
            edge_pv=edge_pv_use,
            well_pv=well_pv_use,
            well_pv_fraction=self.well_pv_fraction,
            aquifer=aq_spec_use,
            p0=self._p0,
            s0=self._s0,
            fluid=fluid_use,
            grav_vec=self.model.gravity_vec,
            well_coords=well_coords,
            tol_cnv=self.model.tol_cnv,
            perm_mean=float(np.mean(self.model.rock.perm[:, 0])),
            poro_mean=float(np.mean(self.model.rock.poro)),
            nc_ref=self.nc,
            network_type=self.type,
            allow_disconnected_wells=allow_disconnected_wells,
        )

        # Preserve single-cell well WI values onto sub_net.W
        if wi_arr is not None:
            for k, w in enumerate(sub_net.W):
                w.WI = np.array([float(wi_arr[k])], dtype=np.float64)
        elif base_setup is not None and base_setup.schedule.control and base_setup.schedule.control[0].W:
            for k, (w_sub, w_base) in enumerate(zip(sub_net.W, base_setup.schedule.control[0].W)):
                w_sub.WI = np.array([float(np.sum(w_base.WI))], dtype=np.float64)
        else:
            for w_sub, w_old in zip(sub_net.W, self.W):
                w_sub.WI = np.array([float(np.sum(w_old.WI))], dtype=np.float64)

        sub_setup: Optional[SimulationSetup] = None
        if base_setup is not None:
            sub_setup = dead_end_free_simulation_setup(sub_net, base_setup.schedule)
            if wi_arr is not None:
                for ctrl in sub_setup.schedule.control:
                    if ctrl.W is None:
                        continue
                    for k, w in enumerate(ctrl.W):
                        w.WI = np.array([float(wi_arr[k])], dtype=np.float64)

        return sub_net, sub_setup


def _resolve_ratio_matrix(
    ratios: Optional[Any],
    counts: Sequence[int],
    default_fn: Any,
    name: str,
) -> List[np.ndarray]:
    """Resolve per-base-edge channel ratios supporting uniform 1D, flat E-length, or ragged inputs."""
    n_base = len(counts)
    total_E = int(sum(counts))

    if ratios is None:
        return [default_fn(int(k)) for k in counts]

    # Check if sequence-of-sequences matching n_base
    if isinstance(ratios, (list, tuple)) and len(ratios) == n_base and n_base > 0:
        first_is_seq = isinstance(ratios[0], (list, tuple, np.ndarray))
        if first_is_seq:
            out: List[np.ndarray] = []
            for b, k in enumerate(counts):
                arr = np.asarray(ratios[b], dtype=np.float64).ravel()
                if arr.size != int(k):
                    raise ValueError(
                        f"{name}[{b}] length ({arr.size}) must match n_channels[{b}]={k}."
                    )
                if not np.all(np.isfinite(arr)) or np.any(arr <= 0.0):
                    raise ValueError(f"All entries of {name}[{b}] must be finite and > 0.")
                out.append(arr.copy())
            return out

    flat = np.asarray(ratios, dtype=np.float64).ravel()
    if not np.all(np.isfinite(flat)) or np.any(flat <= 0.0):
        raise ValueError(f"All entries of {name} must be finite and > 0.")

    unique_k = set(int(k) for k in counts)
    if len(unique_k) == 1:
        k_val = next(iter(unique_k))
        if flat.size == k_val:
            return [flat.copy() for _ in range(n_base)]

    if flat.size == total_E:
        out_flat: List[np.ndarray] = []
        off = 0
        for k in counts:
            k_i = int(k)
            out_flat.append(flat[off : off + k_i].copy())
            off += k_i
        return out_flat

    raise ValueError(
        f"{name} shape/length ({flat.size}) incompatible with channel counts {list(counts)}."
    )


def _assemble_dead_end_free_network(
    *,
    W_in: Sequence[Well],
    end_nodes: np.ndarray,
    n_int_per_edge: Sequence[int],
    channel_ids: np.ndarray,
    channel_names: Sequence[str],
    edge_labels: Sequence[str],
    edge_T: np.ndarray,
    edge_pv: np.ndarray,
    well_pv: np.ndarray,
    well_pv_fraction: float,
    aquifer: Optional[AquiferSpec],
    p0: float,
    s0: Optional[ArrayLike],
    fluid: Any,
    grav_vec: Optional[ArrayLike],
    well_coords: np.ndarray,
    tol_cnv: float,
    perm_mean: float,
    poro_mean: float,
    nc_ref: int,
    network_type: str,
    allow_disconnected_wells: bool = False,
) -> DeadEndFreeGPSNet:
    """Internal builder creating dummy grid, TPFA operators, state0, wells, and graph."""
    nw = len(W_in)
    E = int(end_nodes.shape[0])
    n_int_arr = [int(x) for x in n_int_per_edge]
    n_int_total = int(sum(n_int_arr))

    if aquifer is not None:
        if not aquifer.allow_incompressible:
            _check_aquifer_compressibility(fluid, float(p0))
        aq_targets, aq_T_arr = aquifer.resolve_targets_and_T(W_in)
        n_aq_cells = 1
        n_aq_conns = int(aq_targets.size)
    else:
        aq_targets = np.empty(0, dtype=np.intp)
        aq_T_arr = np.empty(0, dtype=np.float64)
        n_aq_cells = 0
        n_aq_conns = 0

    nc_total = nw + n_int_total + n_aq_cells
    nf_edges = int(sum(n_i + 1 for n_i in n_int_arr))
    nf_total = nf_edges + n_aq_conns

    # Build dead-end-free cell & face partitions
    well_cells = np.arange(nw, dtype=np.intp)
    N_rows: List[Tuple[int, int]] = []
    T_graph = np.zeros(nf_total, dtype=np.float64)
    pv_graph = np.zeros(nc_total, dtype=np.float64)
    pv_graph[:nw] = np.asarray(well_pv, dtype=np.float64).ravel()

    edge_cell_ix: List[np.ndarray] = []
    edge_face_ix: List[np.ndarray] = []
    edge_specs: List[WaterfloodEdgeSpec] = []
    face_ix_nodes = np.full(nw, -1, dtype=np.intp)

    c_cursor = nw
    f_cursor = 0
    for e in range(E):
        u = int(end_nodes[e, 0])
        v = int(end_nodes[e, 1])
        n_int_e = n_int_arr[e]
        c_ix_e = np.arange(c_cursor, c_cursor + n_int_e, dtype=np.intp)
        c_cursor += n_int_e

        pv_graph[c_ix_e] = float(edge_pv[e]) / float(n_int_e)

        c_chain = np.concatenate(([well_cells[u]], c_ix_e, [well_cells[v]]))
        f_ix_e = np.arange(f_cursor, f_cursor + n_int_e + 1, dtype=np.intp)
        for j in range(n_int_e + 1):
            N_rows.append((int(c_chain[j]), int(c_chain[j + 1])))
            T_graph[f_cursor + j] = float(edge_T[e])
        if face_ix_nodes[u] < 0:
            face_ix_nodes[u] = int(f_ix_e[0])
        if face_ix_nodes[v] < 0:
            face_ix_nodes[v] = int(f_ix_e[-1])
        f_cursor += n_int_e + 1

        edge_cell_ix.append(c_ix_e)
        edge_face_ix.append(f_ix_e)
        edge_specs.append(
            WaterfloodEdgeSpec(
                edge_id=e,
                u=u,
                v=v,
                channel=int(channel_ids[e]),
                channel_name=str(channel_names[e]),
                n_interior=n_int_e,
                T_init=float(edge_T[e]),
                pv_init=float(edge_pv[e]),
                label=str(edge_labels[e]),
            )
        )

    if n_aq_cells > 0:
        assert aquifer is not None
        aquifer_cell_ix = np.array([c_cursor], dtype=np.intp)
        pv_graph[c_cursor] = float(aquifer.pv_aq)
        aquifer_face_ix = np.arange(f_cursor, f_cursor + n_aq_conns, dtype=np.intp)
        for j in range(n_aq_conns):
            N_rows.append((c_cursor, int(well_cells[int(aq_targets[j])])))
            T_graph[f_cursor + j] = float(aq_T_arr[j])
        aquifer_pv_init = float(aquifer.pv_aq)
    else:
        aquifer_cell_ix = np.empty(0, dtype=np.intp)
        aquifer_face_ix = np.empty(0, dtype=np.intp)
        aquifer_pv_init = 0.0

    N_graph = (
        np.asarray(N_rows, dtype=np.intp)
        if N_rows
        else np.empty((0, 2), dtype=np.intp)
    )

    # Dummy grid with L_cell = max(10.0, 200.0 * r_max) so re >> r_w
    r_max = max([float(np.max(w.r)) for w in W_in] + [0.1])
    L_cell = max(10.0, 200.0 * r_max)
    L_tot = float(nc_total) * L_cell
    G = compute_geometry(cart_grid([nc_total, 1, 1], [L_tot, L_cell, L_cell]))
    rock = make_rock(G, float(perm_mean), float(poro_mean))

    use_grav = (
        np.zeros(3, dtype=np.float64)
        if grav_vec is None
        else np.asarray(grav_vec, dtype=np.float64).ravel().copy()
    )
    model = TwoPhaseOilWaterModel(
        G,
        rock,
        fluid,
        grav_vec=use_grav,
        tol_cnv=float(tol_cnv),
    )
    model.operators = setup_operators_tpfa(
        G, rock, neighbors=N_graph, trans=T_graph, porv=pv_graph
    )
    g_sub = model.gravity_vec[: G.griddim]
    if float(np.linalg.norm(g_sub)) > 0.0 and model.operators.nf > 0:
        model.gdz = model.operators.Grad(G.cells.centroids @ g_sub)
    else:
        model.gdz = np.zeros(model.operators.nf, dtype=np.float64)

    W: List[Well] = []
    for k, w_in in enumerate(W_in):
        r_src = np.asarray(w_in.r, dtype=np.float64).ravel()
        r_use = float(r_src[0]) if r_src.size > 0 else 0.1
        comp_use = np.asarray(w_in.compi[:2], dtype=np.float64)
        W = add_well(
            W,
            G,
            rock,
            [int(well_cells[k])],
            radius=r_use,
            well_type=w_in.type,
            val=w_in.val,
            name=w_in.name,
            comp_i=comp_use,
            sign=w_in.sign,
            lims=None if w_in.lims is None else dict(w_in.lims),
            status=w_in.status,
        )

    if s0 is None:
        s0_arr = np.array([0.0, 1.0], dtype=np.float64)
    else:
        s0_arr = np.asarray(s0, dtype=np.float64).ravel()
        if s0_arr.size != 2:
            raise ValueError(f"Expected 2 phase saturations in s0, got {s0_arr.size}.")

    state0 = init_state(G, W, float(p0), s0_arr)
    if aquifer is not None and aquifer_cell_ix.size > 0:
        aq_c = int(aquifer_cell_ix[0])
        state0.s[aq_c, 0] = float(aquifer.sW0_aq)
        state0.s[aq_c, 1] = 1.0 - float(aquifer.sW0_aq)
        state0.pressure[aq_c] = (
            float(p0) if aquifer.p0_aq is None else float(aquifer.p0_aq)
        )

    graph = WaterfloodNetworkGraph(
        num_nodes=nw,
        end_nodes=end_nodes.copy(),
        nodes=np.arange(nw, dtype=np.intp),
        well=np.arange(nw, dtype=np.intp),
        subwell=np.zeros(nw, dtype=np.intp),
        name=[str(w.name) for w in W_in],
        cells=[[int(well_cells[k])] for k in range(nw)],
        x_data=np.asarray(well_coords[:, 0], dtype=np.float64).copy(),
        y_data=np.asarray(well_coords[:, 1], dtype=np.float64).copy(),
        z_data=np.asarray(well_coords[:, 2], dtype=np.float64).copy(),
        cell_ix=edge_cell_ix,
        face_ix=edge_face_ix,
        face_ix_nodes=face_ix_nodes,
        T=edge_T.copy(),
        pv=edge_pv.copy(),
        well_cells=well_cells,
        edge_specs=edge_specs,
        channel_ids=channel_ids.copy(),
        aquifer_cell_ix=aquifer_cell_ix,
        aquifer_face_ix=aquifer_face_ix,
        aquifer_target_nodes=aq_targets,
        aquifer_T_init=aq_T_arr,
        aquifer_pv_init=aquifer_pv_init,
    )

    net = DeadEndFreeGPSNet(
        nc=int(nc_ref),
        W_in=W_in,
        network_type=network_type,
        graph=graph,
        W=W,
        state0=state0,
        model=model,
        aquifer_spec=aquifer,
        well_pv_fraction=float(well_pv_fraction),
        p0=float(p0),
        s0=s0_arr,
    )
    net.validate_dead_end_free(allow_disconnected_wells=allow_disconnected_wells)
    return net


def build_dead_end_free_gpsnet(
    model_true: Any,
    W_in: Sequence[Well],
    *,
    edges: Optional[ArrayLike] = None,
    injectors: Optional[Sequence[int]] = None,
    producers: Optional[Sequence[int]] = None,
    nc: int = 10,
    n_interior: Optional[int] = None,
    n_channels: Union[int, Sequence[int]] = 1,
    channel_T_ratios: Optional[Sequence[float]] = None,
    channel_pv_ratios: Optional[Sequence[float]] = None,
    edge_T: Optional[ArrayLike] = None,
    edge_pv: Optional[ArrayLike] = None,
    well_pv_fraction: float = 0.05,
    aquifer: Optional[AquiferSpec] = None,
    p0: float = 100.0 * barsa,
    s0: Optional[ArrayLike] = None,
    fluid: Optional[Any] = None,
    grav_vec: Optional[ArrayLike] = None,
    well_coords: Optional[ArrayLike] = None,
    tol_cnv: float = 1e-6,
) -> DeadEndFreeGPSNet:
    """Construct a dead-end-free waterflood network surrogate with optional parallel channels & aquifer."""
    W_list = list(W_in)
    nw = len(W_list)
    if nw < 2:
        raise ValueError("build_dead_end_free_gpsnet requires at least 2 wells.")

    if n_interior is not None:
        n_int = int(n_interior)
        if n_int < 1:
            raise ValueError(f"n_interior must be >= 1, got {n_interior}.")
        use_nc = n_int + 2
    else:
        use_nc = int(nc)
        if use_nc < 3:
            raise ValueError(f"nc must be >= 3 (so n_interior = nc - 2 >= 1), got {nc}.")
        n_int = use_nc - 2

    wpv_frac = float(well_pv_fraction)
    if not np.isfinite(wpv_frac) or wpv_frac <= 0.0:
        raise ValueError(f"well_pv_fraction must be finite and strictly > 0, got {well_pv_fraction}.")

    # Resolve base edges without deduplication
    if edges is not None:
        network_type = "user_defined_edges"
        e_raw = np.asarray(edges, dtype=np.intp)
        if e_raw.ndim != 2 or e_raw.shape[1] != 2 or e_raw.shape[0] == 0:
            raise ValueError(
                f"edges must have shape (n_edges, 2) with n_edges >= 1, got {e_raw.shape}."
            )
        if np.any(e_raw < 0) or np.any(e_raw >= nw):
            raise ValueError(f"Edge well indices must lie in [0, {nw - 1}].")
        if np.any(e_raw[:, 0] == e_raw[:, 1]):
            raise ValueError("Self-loop edges (u == v) are not allowed.")
        base_edges = e_raw.copy()
    elif injectors is not None or producers is not None:
        if injectors is None or producers is None:
            raise ValueError("Both injectors and producers must be supplied together.")
        network_type = "injectors_to_producers"
        inj = [int(i) for i in injectors]
        prod = [int(p) for p in producers]
        if not inj or not prod:
            raise ValueError("injectors and producers must both be non-empty.")
        if any(i < 0 or i >= nw for i in inj) or any(p < 0 or p >= nw for p in prod):
            raise ValueError(f"Well indices must lie in [0, {nw - 1}].")
        pairs = [(i, p) for i in inj for p in prod if i != p]
        if not pairs:
            raise ValueError("injectors and producers produced zero valid distinct well pairs.")
        base_edges = np.asarray(pairs, dtype=np.intp)
    else:
        network_type = "all_to_all"
        pairs = [(u, v) for u in range(nw) for v in range(u + 1, nw)]
        base_edges = np.asarray(pairs, dtype=np.intp)

    n_base_edges = int(base_edges.shape[0])

    # Resolve channel counts per base edge
    if np.ndim(n_channels) == 0:
        k_uni = int(n_channels)
        if k_uni < 1:
            raise ValueError(f"n_channels must be >= 1, got {n_channels}.")
        ch_counts = [k_uni] * n_base_edges
    else:
        ch_arr = np.asarray(n_channels, dtype=np.intp).ravel()
        if ch_arr.size != n_base_edges:
            raise ValueError(
                f"n_channels sequence length ({ch_arr.size}) must match base edges ({n_base_edges})."
            )
        if np.any(ch_arr < 1):
            raise ValueError("All n_channels entries must be >= 1.")
        ch_counts = [int(x) for x in ch_arr.tolist()]

    # Detect explicit duplicate (u, v) pairs when n_channels == 1 across all base edges
    explicit_parallel = False
    if all(k == 1 for k in ch_counts):
        pair_groups: Dict[Tuple[int, int], List[int]] = {}
        for b in range(n_base_edges):
            u, v = int(base_edges[b, 0]), int(base_edges[b, 1])
            key = (min(u, v), max(u, v))
            pair_groups.setdefault(key, []).append(b)
        explicit_parallel = any(len(idxs) > 1 for idxs in pair_groups.values())

    # Resolve well coordinates from model_true.G (handling multi-perforation wells) or well_coords
    if well_coords is not None:
        wc_arr = np.asarray(well_coords, dtype=np.float64)
        if wc_arr.ndim != 2 or wc_arr.shape[0] != nw or wc_arr.shape[1] not in (2, 3):
            raise ValueError(
                f"well_coords must have shape ({nw}, 2) or ({nw}, 3), got {wc_arr.shape}."
            )
        if wc_arr.shape[1] == 2:
            coords_3d = np.column_stack([wc_arr, np.zeros(nw, dtype=np.float64)])
        else:
            coords_3d = wc_arr.copy()
    else:
        if model_true.G.cells.centroids is None:
            raise ValueError("model_true.G must have computed centroids; call compute_geometry first.")
        src_centroids = np.asarray(model_true.G.cells.centroids, dtype=np.float64)
        coords_3d = np.zeros((nw, 3), dtype=np.float64)
        sdim = int(src_centroids.shape[1]) if src_centroids.ndim == 2 else 1
        for k, w in enumerate(W_list):
            c_idx = np.asarray(w.cells, dtype=np.intp).ravel()
            c_mean = np.mean(src_centroids[c_idx], axis=0)
            coords_3d[k, 0] = float(c_mean[0]) if sdim >= 1 else 0.0
            coords_3d[k, 1] = float(c_mean[1]) if sdim >= 2 else 0.0
            coords_3d[k, 2] = float(c_mean[2]) if sdim >= 3 else 0.0

    # Baseline physical pv_init & T_init formulas matching MRST GPSNet magnitude
    poro_mean = float(np.mean(model_true.rock.poro))
    perm_mean = float(np.mean(model_true.rock.perm[:, 0]))
    V_bulk = float(
        np.sum(np.asarray(model_true.operators.pv, dtype=np.float64) / model_true.rock.poro)
    )
    L_ref = float(np.cbrt(V_bulk * 25.0))
    dx_ref = L_ref / float(use_nc)
    dy_ref = L_ref / 5.0
    dz_ref = (L_ref / 5.0) / float(max(n_base_edges, 1))
    pv_cell_ref = poro_mean * dx_ref * dy_ref * dz_ref
    pv_edge_default = pv_cell_ref * float(n_int)
    T_edge_default = perm_mean * (dy_ref * dz_ref) / dx_ref

    well_names = [str(w.name) for w in W_list]

    # Expand edges & compute initial T and pv
    expanded_pairs: List[Tuple[int, int]] = []
    expanded_ch_ids: List[int] = []
    expanded_ch_names: List[str] = []
    expanded_labels: List[str] = []
    expanded_T: List[float] = []
    expanded_pv: List[float] = []

    if explicit_parallel:
        # Preserve original order of base_edges; assign channel index within duplicate {u, v} groups
        E_total = n_base_edges
        pair_pos: Dict[int, Tuple[int, int]] = {}
        for key, idxs in pair_groups.items():
            k_grp = len(idxs)
            for pos, b_idx in enumerate(idxs):
                pair_pos[b_idx] = (pos, k_grp)

        # Build ratio lookup per base edge
        t_ratio_list = np.ones(E_total, dtype=np.float64)
        pv_ratio_list = np.ones(E_total, dtype=np.float64)
        if channel_T_ratios is not None:
            tr_arr = np.asarray(channel_T_ratios, dtype=np.float64).ravel()
            if tr_arr.size != E_total:
                raise ValueError(
                    f"channel_T_ratios length ({tr_arr.size}) must match edges ({E_total})."
                )
            if not np.all(np.isfinite(tr_arr)) or np.any(tr_arr <= 0.0):
                raise ValueError("All channel_T_ratios must be finite and > 0.")
            t_ratio_list = tr_arr
        else:
            for b in range(E_total):
                pos, k_grp = pair_pos[b]
                t_ratio_list[b] = float(_default_channel_T_ratios(k_grp)[pos])

        if channel_pv_ratios is not None:
            pvr_arr = np.asarray(channel_pv_ratios, dtype=np.float64).ravel()
            if pvr_arr.size != E_total:
                raise ValueError(
                    f"channel_pv_ratios length ({pvr_arr.size}) must match edges ({E_total})."
                )
            if not np.all(np.isfinite(pvr_arr)) or np.any(pvr_arr <= 0.0):
                raise ValueError("All channel_pv_ratios must be finite and > 0.")
            pv_ratio_list = pvr_arr
        else:
            for b in range(E_total):
                pos, k_grp = pair_pos[b]
                pv_ratio_list[b] = float(_default_channel_pv_ratios(k_grp)[pos])

        for b in range(E_total):
            u, v = int(base_edges[b, 0]), int(base_edges[b, 1])
            pos, k_grp = pair_pos[b]
            cname = _default_channel_name(pos, k_grp)
            lbl = (
                f"{well_names[u]}->{well_names[v]}"
                if k_grp == 1
                else f"{well_names[u]}->{well_names[v]} [{cname}]"
            )
            expanded_pairs.append((u, v))
            expanded_ch_ids.append(pos)
            expanded_ch_names.append(cname)
            expanded_labels.append(lbl)
            expanded_T.append(T_edge_default * float(t_ratio_list[b]))
            expanded_pv.append(pv_edge_default * float(pv_ratio_list[b]))
    else:
        t_ratios_per_base = _resolve_ratio_matrix(
            channel_T_ratios, ch_counts, _default_channel_T_ratios, "channel_T_ratios"
        )
        pv_ratios_per_base = _resolve_ratio_matrix(
            channel_pv_ratios, ch_counts, _default_channel_pv_ratios, "channel_pv_ratios"
        )
        for b in range(n_base_edges):
            u, v = int(base_edges[b, 0]), int(base_edges[b, 1])
            k_b = ch_counts[b]
            tr_b = t_ratios_per_base[b]
            pvr_b = pv_ratios_per_base[b]
            for ch in range(k_b):
                cname = _default_channel_name(ch, k_b)
                lbl = (
                    f"{well_names[u]}->{well_names[v]}"
                    if k_b == 1
                    else f"{well_names[u]}->{well_names[v]} [{cname}]"
                )
                expanded_pairs.append((u, v))
                expanded_ch_ids.append(ch)
                expanded_ch_names.append(cname)
                expanded_labels.append(lbl)
                expanded_T.append(T_edge_default * float(tr_b[ch]))
                expanded_pv.append(pv_edge_default * float(pvr_b[ch]))

    end_nodes_final = np.asarray(expanded_pairs, dtype=np.intp)
    E_final = int(end_nodes_final.shape[0])
    edge_T_arr = np.asarray(expanded_T, dtype=np.float64)
    edge_pv_arr = np.asarray(expanded_pv, dtype=np.float64)

    if edge_T is not None:
        et_in = np.asarray(edge_T, dtype=np.float64).ravel()
        if et_in.size == E_final:
            edge_T_arr = et_in.copy()
        elif et_in.size == n_base_edges and E_final != n_base_edges and not explicit_parallel:
            t_ratios_per_base = _resolve_ratio_matrix(
                channel_T_ratios, ch_counts, _default_channel_T_ratios, "channel_T_ratios"
            )
            vals_t: List[float] = []
            for b in range(n_base_edges):
                for ch in range(ch_counts[b]):
                    vals_t.append(float(et_in[b]) * float(t_ratios_per_base[b][ch]))
            edge_T_arr = np.asarray(vals_t, dtype=np.float64)
        else:
            raise ValueError(
                f"edge_T length ({et_in.size}) must match expanded edge count ({E_final})."
            )
    if np.any(edge_T_arr <= 0.0) or not np.all(np.isfinite(edge_T_arr)):
        raise ValueError("All edge_T entries must be finite and > 0.")

    if edge_pv is not None:
        epv_in = np.asarray(edge_pv, dtype=np.float64).ravel()
        if epv_in.size == E_final:
            edge_pv_arr = epv_in.copy()
        elif epv_in.size == n_base_edges and E_final != n_base_edges and not explicit_parallel:
            pv_ratios_per_base = _resolve_ratio_matrix(
                channel_pv_ratios, ch_counts, _default_channel_pv_ratios, "channel_pv_ratios"
            )
            vals_pv: List[float] = []
            for b in range(n_base_edges):
                for ch in range(ch_counts[b]):
                    vals_pv.append(float(epv_in[b]) * float(pv_ratios_per_base[b][ch]))
            edge_pv_arr = np.asarray(vals_pv, dtype=np.float64)
        else:
            raise ValueError(
                f"edge_pv length ({epv_in.size}) must match expanded edge count ({E_final})."
            )
    if np.any(edge_pv_arr <= 0.0) or not np.all(np.isfinite(edge_pv_arr)):
        raise ValueError("All edge_pv entries must be finite and > 0.")

    well_pv_arr = np.full(nw, wpv_frac * pv_cell_ref, dtype=np.float64)
    use_fluid = model_true.fluid if fluid is None else fluid

    return _assemble_dead_end_free_network(
        W_in=W_list,
        end_nodes=end_nodes_final,
        n_int_per_edge=[n_int] * E_final,
        channel_ids=np.asarray(expanded_ch_ids, dtype=np.intp),
        channel_names=expanded_ch_names,
        edge_labels=expanded_labels,
        edge_T=edge_T_arr,
        edge_pv=edge_pv_arr,
        well_pv=well_pv_arr,
        well_pv_fraction=wpv_frac,
        aquifer=aquifer,
        p0=float(p0),
        s0=s0,
        fluid=use_fluid,
        grav_vec=grav_vec,
        well_coords=coords_3d,
        tol_cnv=float(tol_cnv),
        perm_mean=perm_mean,
        poro_mean=poro_mean,
        nc_ref=use_nc,
        network_type=network_type,
        allow_disconnected_wells=False,
    )


def dead_end_free_simulation_setup(
    net: DeadEndFreeGPSNet, i_schedule: Schedule
) -> SimulationSetup:
    """Remap a fine-scale ``Schedule`` onto single-cell ``net.W`` with summed ``WI``."""
    sched = _copy_schedule(i_schedule)
    for ctrl in sched.control:
        if ctrl.W is None:
            continue
        if len(ctrl.W) != len(net.W):
            raise ValueError(
                f"Schedule control well count ({len(ctrl.W)}) does not match network ({len(net.W)})."
            )
        new_wells: List[Well] = []
        for w_net, w_fine in zip(net.W, ctrl.W):
            wi_new = _copy_well(w_net)
            wi_new.type = str(w_fine.type)
            wi_new.val = float(w_fine.val)
            wi_new.WI = np.full(
                w_net.cells.size,
                float(np.sum(np.asarray(w_fine.WI, dtype=np.float64))),
                dtype=np.float64,
            )
            wi_new.status = bool(w_fine.status)
            wi_new.sign = int(w_fine.sign)
            wi_new.compi = np.asarray(w_fine.compi[:2], dtype=np.float64).copy()
            wi_new.lims = None if w_fine.lims is None else dict(w_fine.lims)
            new_wells.append(wi_new)
        ctrl.W = new_wells
    return SimulationSetup(
        state0=net.state0.copy(),
        model=net.model.copy(),
        schedule=sched,
    )


__all__ = [
    "WaterfloodEdgeSpec",
    "AquiferSpec",
    "WaterfloodNetworkGraph",
    "DeadEndFreeGPSNet",
    "build_dead_end_free_gpsnet",
    "dead_end_free_simulation_setup",
]
