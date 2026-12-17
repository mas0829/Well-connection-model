"""Well-to-well graph topology builder for data-driven network models.

Ports ``modules/network-models/Network.m`` from MRST-2026a.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np

from pymrst.core.grid import Grid
from pymrst.core.well import Well

ArrayLike = Any


@dataclass
class NetworkGraph:
    """Undirected well-node connectivity graph mirroring MRST's ``graph`` fields."""

    num_nodes: int
    end_nodes: np.ndarray  # shape (num_edges, 2), 0-based (u < v)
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

    @property
    def num_edges(self) -> int:
        return int(self.end_nodes.shape[0])


def _canonical_unique_edges(pairs: Sequence[Tuple[int, int]]) -> np.ndarray:
    """Canonicalize undirected pairs ``(min(u, v), max(u, v))`` sorted by ``(u, v)``."""
    cleaned: set = set()
    for u_raw, v_raw in pairs:
        u = int(u_raw)
        v = int(v_raw)
        if u == v:
            continue
        cleaned.add((min(u, v), max(u, v)))
    if not cleaned:
        return np.empty((0, 2), dtype=np.intp)
    ordered = sorted(cleaned)
    return np.asarray(ordered, dtype=np.intp)


class Network:
    """Interwell graph topology defined over well perforation nodes."""

    def __init__(
        self,
        W: Sequence[Well],
        G: Grid,
        *,
        network_type: str = "all_to_all",
        edges: Optional[ArrayLike] = None,
        injectors: Optional[Sequence[int]] = None,
        producers: Optional[Sequence[int]] = None,
        edge_T: Optional[ArrayLike] = None,
        edge_pv: Optional[ArrayLike] = None,
    ) -> None:
        if G.cells.centroids is None:
            raise ValueError("Grid must have computed centroids; call compute_geometry(G) first.")
        self.G = G
        self.W = list(W)

        ntype = str(network_type).lower()
        if edges is not None:
            ntype = "user_defined_edges"
        elif injectors is not None and producers is not None:
            ntype = "injectors_to_producers"

        n_w_cells = [int(w.cells.size) for w in self.W]
        num_nodes = sum(n_w_cells)
        if num_nodes < 2:
            raise ValueError("Network requires at least 2 well perforation nodes.")

        nodes = np.arange(num_nodes, dtype=np.intp)
        well = np.zeros(num_nodes, dtype=np.intp)
        subwell = np.zeros(num_nodes, dtype=np.intp)
        names: List[str] = [""] * num_nodes
        cells_list: List[List[int]] = [[] for _ in range(num_nodes)]
        x_data = np.zeros(num_nodes, dtype=np.float64)
        y_data = np.zeros(num_nodes, dtype=np.float64)
        z_data = np.zeros(num_nodes, dtype=np.float64)

        coords = G.cells.centroids
        node_idx = 0
        for iw, w in enumerate(self.W):
            for i, c in enumerate(w.cells):
                well[node_idx] = iw
                subwell[node_idx] = i
                names[node_idx] = str(w.name)
                x_data[node_idx] = float(coords[int(c), 0])
                y_data[node_idx] = float(coords[int(c), 1]) if coords.shape[1] > 1 else 0.0
                z_data[node_idx] = float(coords[int(c), 2]) if coords.shape[1] > 2 else 0.0
                node_idx += 1

        if ntype == "all_to_all":
            pairs = [
                (u, v)
                for u in range(num_nodes)
                for v in range(u + 1, num_nodes)
            ]
            end_nodes = np.asarray(pairs, dtype=np.intp)
        elif ntype == "user_defined_edges":
            e_arr = np.asarray(edges, dtype=np.intp)
            if e_arr.ndim != 2 or e_arr.shape[1] != 2:
                raise ValueError(f"edges must have shape (n_edges, 2), got {e_arr.shape}.")
            if np.any(e_arr < 0) or np.any(e_arr >= num_nodes):
                raise ValueError(f"Edge node indices must lie in [0, {num_nodes - 1}].")
            deg = np.bincount(e_arr.ravel(), minlength=num_nodes)
            if np.any(deg == 0):
                raise ValueError("Each node must participate in at least one edge.")
            end_nodes = _canonical_unique_edges(
                [(int(r[0]), int(r[1])) for r in e_arr]
            )
        elif ntype == "injectors_to_producers":
            if injectors is None or producers is None:
                raise ValueError("injectors and producers must be supplied for 'injectors_to_producers'.")
            inj = [int(i) for i in injectors]
            prod = [int(p) for p in producers]
            if any(i < 0 or i >= num_nodes for i in inj) or any(
                p < 0 or p >= num_nodes for p in prod
            ):
                raise ValueError(f"Node indices must lie in [0, {num_nodes - 1}].")
            pairs = [(i, p) for i in inj for p in prod]
            end_nodes = _canonical_unique_edges(pairs)
        else:
            raise ValueError(
                f"Unsupported network_type {network_type!r}. Supported: "
                "'all_to_all', 'injectors_to_producers', 'user_defined_edges'."
            )

        t_arr = None if edge_T is None else np.asarray(edge_T, dtype=np.float64).ravel()
        pv_arr = None if edge_pv is None else np.asarray(edge_pv, dtype=np.float64).ravel()
        if t_arr is not None and t_arr.size != end_nodes.shape[0]:
            raise ValueError("edge_T length must match number of edges.")
        if pv_arr is not None and pv_arr.size != end_nodes.shape[0]:
            raise ValueError("edge_pv length must match number of edges.")

        self.type = ntype
        self.network = NetworkGraph(
            num_nodes=num_nodes,
            end_nodes=end_nodes,
            nodes=nodes,
            well=well,
            subwell=subwell,
            name=names,
            cells=cells_list,
            x_data=x_data,
            y_data=y_data,
            z_data=z_data,
            T=t_arr,
            pv=pv_arr,
        )


__all__ = ["NetworkGraph", "Network"]
