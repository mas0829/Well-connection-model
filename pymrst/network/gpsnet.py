"""GPSNet 1D pipe-network surrogate grid/model builder and schedule setup.

Ports ``modules/network-models/GPSNet.m`` and
``modules/network-models/utils/gpsNetSimulationSetup.m`` from MRST-2026a.
"""

from __future__ import annotations

from typing import Any, List, Optional, Sequence, Tuple

import numpy as np

from pymrst.ad.adjoint import ModelParameter, SimulationSetup, _copy_schedule, _copy_well
from pymrst.ad.oilwater import TwoPhaseOilWaterModel
from pymrst.ad.operators import setup_operators_tpfa
from pymrst.ad.solver import Schedule
from pymrst.core.geometry import compute_geometry
from pymrst.core.grid import cart_grid
from pymrst.core.rock import make_rock
from pymrst.core.state import State, init_state
from pymrst.core.well import Well, add_well
from pymrst.network.network import Network, NetworkGraph
from pymrst.units import barsa, meter

ArrayLike = Any


class GPSNet:
    """Data-driven interwell 1D flow-path network reservoir surrogate."""

    def __init__(
        self,
        model_true: Any,
        network: Network,
        W_in: Sequence[Well],
        nc: int = 10,
        *,
        p0: float = 100.0 * barsa,
        s0: Optional[ArrayLike] = None,
        fluid: Optional[Any] = None,
        grav_vec: Optional[ArrayLike] = None,
    ) -> None:
        if int(nc) < 3:
            raise ValueError("GPSNet requires nc >= 3 cells per network edge.")
        self.nc = int(nc)
        self.W_in = list(W_in)
        self.type = network.type

        g_src = network.network
        graph = NetworkGraph(
            num_nodes=g_src.num_nodes,
            end_nodes=g_src.end_nodes.copy(),
            nodes=g_src.nodes.copy(),
            well=g_src.well.copy(),
            subwell=g_src.subwell.copy(),
            name=list(g_src.name),
            cells=[[] for _ in range(g_src.num_nodes)],
            x_data=g_src.x_data.copy(),
            y_data=g_src.y_data.copy(),
            z_data=g_src.z_data.copy(),
            T=None if g_src.T is None else g_src.T.copy(),
            pv=None if g_src.pv is None else g_src.pv.copy(),
        )
        num_edges = graph.num_edges
        num_nodes = graph.num_nodes

        total_bulk_vol = float(
            np.sum(np.asarray(model_true.operators.pv, dtype=np.float64) / model_true.rock.poro)
        )
        L = float(np.cbrt(total_bulk_vol * 25.0)) * (meter ** 3)
        G = cart_grid([self.nc, 1, num_edges], [L, L / 5.0, L / 5.0])
        G = compute_geometry(G)

        poro = float(np.mean(model_true.rock.poro))
        perm = float(np.mean(model_true.rock.perm[:, 0]))
        rock = make_rock(G, perm, poro)
        use_fluid = model_true.fluid if fluid is None else fluid
        use_grav = np.zeros(3, dtype=np.float64) if grav_vec is None else grav_vec

        model = TwoPhaseOilWaterModel(
            G,
            rock,
            use_fluid,
            grav_vec=use_grav,
            tol_cnv=1e-6,
        )

        N = model.operators.N.copy()
        T = model.operators.T.copy()
        pv = model.operators.pv.copy()

        # Keep only X-direction transmissibilities initially; zero vertical Y/Z faces.
        nf = self.nc - 1
        T[nf * num_edges :] = 0.0

        face_ix_nodes = np.full(num_nodes, -1, dtype=np.intp)
        w_cells: List[List[int]] = [[] for _ in range(len(self.W_in))]
        edge_cell_ix: List[np.ndarray] = []
        edge_face_ix: List[np.ndarray] = []

        en = graph.end_nodes
        for i in range(num_edges):
            cell_l = i * self.nc
            cell_r = (i + 1) * self.nc - 1
            edge_cell_ix.append(np.arange(cell_l + 1, cell_r, dtype=np.intp))

            node_l = int(en[i, 0])
            node_r = int(en[i, 1])

            if face_ix_nodes[node_l] < 0:
                first_ix = i * nf
                face_ix_nodes[node_l] = first_ix
                w_cells[int(graph.well[node_l])].append(cell_l)
                graph.cells[node_l].append(cell_l)
            else:
                N = np.vstack([N, np.array([[graph.cells[node_l][-1], cell_l + 1]], dtype=np.intp)])
                T = np.append(T, float(T[0]))
                first_ix = int(T.size) - 1

            intern_ix = list(range(1 + i * nf, (self.nc - 2) + i * nf))

            if face_ix_nodes[node_r] < 0:
                last_ix = (self.nc - 2) + i * nf
                face_ix_nodes[node_r] = last_ix
                w_cells[int(graph.well[node_r])].append(cell_r)
                graph.cells[node_r].append(cell_r)
            else:
                N = np.vstack([N, np.array([[cell_r - 1, graph.cells[node_r][-1]]], dtype=np.intp)])
                T = np.append(T, float(T[0]))
                last_ix = int(T.size) - 1

            edge_face_ix.append(np.asarray([first_ix] + intern_ix + [last_ix], dtype=np.intp))

        graph.cell_ix = edge_cell_ix
        graph.face_ix = edge_face_ix
        graph.face_ix_nodes = face_ix_nodes

        W: List[Well] = []
        for iw, w_in in enumerate(self.W_in):
            c_w = w_cells[iw]
            r_src = np.asarray(w_in.r, dtype=np.float64).ravel()
            r_use = r_src[: len(c_w)] if r_src.size >= len(c_w) else np.resize(r_src, len(c_w))
            comp_use = np.asarray(w_in.compi[:2], dtype=np.float64)
            W = add_well(
                W,
                G,
                rock,
                c_w,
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

        state0 = init_state(G, W, p0, s0_arr)

        model.operators = setup_operators_tpfa(G, rock, neighbors=N, trans=T, porv=pv)
        g_sub = model.gravity_vec[: G.griddim]
        if float(np.linalg.norm(g_sub)) > 0.0 and model.operators.nf > 0:
            model.gdz = model.operators.Grad(G.cells.centroids @ g_sub)
        else:
            model.gdz = np.zeros(model.operators.nf, dtype=np.float64)

        self.graph = graph
        self.W = W
        self.state0 = state0
        self.model = model

    def get_mapping(self, kind: str) -> Tuple[np.ndarray, np.ndarray]:
        """Return 0-based ``(edge_no, subset_indices)`` for ``'cells'`` or ``'faces'``."""
        key = str(kind).lower()
        if key == "cells":
            indices = self.graph.cell_ix
        elif key == "faces":
            indices = self.graph.face_ix
        else:
            raise ValueError(f"Unknown mapping type {kind!r}; expected 'cells' or 'faces'.")

        edge_parts: List[np.ndarray] = []
        sub_parts: List[np.ndarray] = []
        for i, ix in enumerate(indices):
            edge_parts.append(np.full(ix.size, i, dtype=np.intp))
            sub_parts.append(ix)

        if not sub_parts:
            return np.empty(0, dtype=np.intp), np.empty(0, dtype=np.intp)
        return np.concatenate(edge_parts), np.concatenate(sub_parts)

    def get_scaled_parameter_vector(
        self,
        setup: SimulationSetup,
        params: Sequence[ModelParameter],
        *,
        connscale: Any = 1.0,
        rand_sw: bool = False,
        rng: Optional[Any] = None,
    ) -> np.ndarray:
        """Return initial scaled ``[0, 1]`` parameter vector matching ``GPSNet.m``."""
        n_p = len(params)
        if np.ndim(connscale) == 0:
            cs_arr = np.full(n_p, float(connscale), dtype=np.float64)
        else:
            cs_arr = np.asarray(connscale, dtype=np.float64).ravel()
            if cs_arr.size != n_p:
                raise ValueError("connscale length must match len(params).")

        rand_gen = np.random if rng is None else rng
        is_diag = self.type in ("fd_preprocessor", "fd_postprocessor")
        scaled_parts: List[np.ndarray] = []
        for k, p in enumerate(params):
            val = p.get_parameter_value(setup)
            lname = p.name.lower()
            if lname == "porevolume" and is_diag and self.graph.pv is not None:
                val = self.graph.pv / float(self.nc)
            elif lname == "transmissibility" and is_diag and self.graph.T is not None:
                val = self.graph.T.copy()
            elif lname == "conntrans":
                val = cs_arr[k] * val
            elif lname == "sw" and rand_sw:
                val = rand_gen.rand(val.size)
            scaled_parts.append(p.scale(val))
        return np.concatenate(scaled_parts) if scaled_parts else np.empty(0, dtype=np.float64)


def gpsnet_simulation_setup(gpsnet: GPSNet, i_schedule: Schedule) -> SimulationSetup:
    """Remap a fine-scale ``Schedule`` onto ``gpsnet.W`` with summed ``WI``."""
    sched = _copy_schedule(i_schedule)
    for ctrl in sched.control:
        if ctrl.W is None:
            continue
        new_wells: List[Well] = []
        for w_net, w_fine in zip(gpsnet.W, ctrl.W):
            wi_new = _copy_well(w_net)
            wi_new.type = str(w_fine.type)
            wi_new.val = float(w_fine.val)
            wi_new.WI = np.full(
                w_net.cells.size,
                float(np.sum(np.asarray(w_fine.WI, dtype=np.float64))),
                dtype=np.float64,
            )
            wi_new.status = bool(w_fine.status)
            wi_new.lims = None if w_fine.lims is None else dict(w_fine.lims)
            new_wells.append(wi_new)
        ctrl.W = new_wells
    return SimulationSetup(
        state0=gpsnet.state0.copy(),
        model=gpsnet.model.copy(),
        schedule=sched,
    )


__all__ = ["GPSNet", "gpsnet_simulation_setup"]
