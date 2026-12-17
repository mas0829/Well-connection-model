"""Multi-realization geological ensemble construction & exact ensemble-adjoint evaluators."""

from __future__ import annotations

import contextlib
import csv
import os
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize

from pymrst.ad.adjoint import (
    ModelParameter,
    SimulationSetup,
    _copy_schedule,
    _copy_well,
    add_parameter,
    evaluate_match,
    match_observed_ow,
)
from pymrst.ad.solver import Schedule
from pymrst.core.geometry import compute_geometry
from pymrst.core.rock import Rock, compress_rock
from pymrst.core.state import State
from pymrst.io import (
    convert_deck_schedule,
    convert_deck_units,
    init_eclipse_grid,
    init_eclipse_problem_ad,
    init_eclipse_rock,
    process_wells,
    read_eclipse_deck,
    read_grdecl,
)
from pymrst.network import GPSNet, Network, gpsnet_simulation_setup
from pymrst.opt.controls import InjectorRateControlSpec
from pymrst.opt.fast_oilwater import (
    FastOilWaterAdapter,
    fast_adjoint_multi_rhs,
    fast_simulate_schedule_ad,
)
from pymrst.opt.objectives import (
    ks_aggregate,
    ks_weights,
    make_reactive_wcut_control_logic,
    npv_ow,
    step_production_metrics,
    temporal_smoothness_penalty,
    watercut_constraint_step,
)
from pymrst.opt.risk import (
    cvar_upper,
    mean_cvar_value_and_weights,
    smooth_cvar_upper,
)
from pymrst.units import barsa, darcy, day, gravity_context, milli

ArrayLike = Any

EGG_15_EDGES = np.array(
    [
        [0, 8], [1, 8], [1, 9], [2, 8], [2, 10],
        [3, 8], [3, 9], [3, 10], [3, 11],
        [4, 9], [4, 11], [5, 10], [6, 10], [6, 11], [7, 11],
    ],
    dtype=np.intp,
)

_DEFAULT_ECON: Dict[str, float] = {
    "oil_price": 126.0,
    "water_prod_cost": 19.0,
    "water_inj_cost": 6.0,
    "discount_factor": 0.10,
}


def _natural_perm_key(path: Path) -> Tuple[int, str]:
    """Natural numeric sort key extracting the first integer from ``path.stem``."""
    m = re.search(r"(\d+)", path.stem)
    return (int(m.group(1)) if m else 0, path.name)


@contextlib.contextmanager
def _single_thread_blas() -> Iterator[None]:
    """Temporarily restrict BLAS/OMP thread pools to 1 thread for parallel workers."""
    keys = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
    old_vals = {k: os.environ.get(k) for k in keys}
    try:
        for k in keys:
            os.environ[k] = "1"
        yield
    finally:
        for k, prev in old_vals.items():
            if prev is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = prev


def _apply_member_wi_to_schedule(
    schedule: Schedule,
    wi_list: Sequence[np.ndarray],
) -> None:
    """Write ``wi_list`` onto every control step's wells in ``schedule`` in-place."""
    for ctrl in schedule.control:
        if ctrl.W is None:
            continue
        for k, w in enumerate(ctrl.W):
            if k >= len(wi_list):
                break
            wi_arr = np.asarray(wi_list[k], dtype=np.float64).ravel()
            n_perf = int(w.cells.size)
            if wi_arr.size == n_perf:
                w.WI = wi_arr.copy()
            elif wi_arr.size == 1:
                w.WI = np.full(n_perf, float(wi_arr[0]), dtype=np.float64)
            else:
                w.WI = np.full(n_perf, float(np.sum(wi_arr)), dtype=np.float64)


def _apply_member_to_setup(
    base_setup: SimulationSetup,
    member: "RealizationMember",
) -> SimulationSetup:
    """Return an isolated ``SimulationSetup`` copy populated with ``member`` parameters."""
    setup_m = base_setup.copy()
    setup_m.model.operators.pv = np.asarray(member.pv, dtype=np.float64).ravel().copy()
    setup_m.model.operators.T = np.asarray(member.T, dtype=np.float64).ravel().copy()
    _apply_member_wi_to_schedule(setup_m.schedule, member.WI)
    return setup_m


@dataclass
class RealizationMember:
    """Single geological realization parameterized in GPSNet space."""

    realization_id: str
    index: int
    weight: float
    pv: np.ndarray
    T: np.ndarray
    WI: List[np.ndarray]
    perm_inc_path: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class GeologicalEnsemble:
    """Ensemble of ``RealizationMember`` surrogates with deterministic train/test split."""

    base_setup: SimulationSetup
    members: List[RealizationMember]
    train_indices: np.ndarray
    test_indices: np.ndarray
    source: str
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.members)

    def apply_member(self, idx: int) -> SimulationSetup:
        """Return a clean ``SimulationSetup`` copy for member ``idx``."""
        return _apply_member_to_setup(self.base_setup, self.members[int(idx)])

    def select_subset(self, indices: Sequence[int]) -> List[RealizationMember]:
        """Return ``RealizationMember`` objects for the requested ``indices``."""
        return [self.members[int(i)] for i in indices]


def _corridor_metrics_for_rock(
    centroids: np.ndarray,
    perm_xy: np.ndarray,
    well_xy: np.ndarray,
    edges: np.ndarray,
    corridor_radius_m: float,
    n_bins: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute longitudinal-binned harmonic mean & sweep heterogeneity ratio per edge."""
    n_edges = int(edges.shape[0])
    k_harm = np.zeros(n_edges, dtype=np.float64)
    eta_sweep = np.ones(n_edges, dtype=np.float64)
    k_arith = np.zeros(n_edges, dtype=np.float64)
    k_geom = np.zeros(n_edges, dtype=np.float64)
    counts = np.zeros(n_edges, dtype=np.intp)

    cx = centroids[:, 0]
    cy = centroids[:, 1]
    kx = perm_xy[:, 0]
    ky = perm_xy[:, 1]
    rad = float(corridor_radius_m)
    nb = max(int(n_bins), 1)

    for e in range(n_edges):
        u_i = int(edges[e, 0])
        v_i = int(edges[e, 1])
        dx_w = float(well_xy[v_i, 0] - well_xy[u_i, 0])
        dy_w = float(well_xy[v_i, 1] - well_xy[u_i, 1])
        len2 = dx_w * dx_w + dy_w * dy_w
        if len2 <= 1e-12:
            continue

        len_w = float(np.sqrt(len2))
        cos_t = dx_w / len_w
        sin_t = dy_w / len_w
        cos2 = cos_t * cos_t
        sin2 = sin_t * sin_t

        dx = cx - float(well_xy[u_i, 0])
        dy = cy - float(well_xy[u_i, 1])
        t_proj = (dx * dx_w + dy * dy_w) / len2
        perp_x = dx - t_proj * dx_w
        perp_y = dy - t_proj * dy_w
        perp_dist = np.hypot(perp_x, perp_y)

        mask = (t_proj >= -0.1) & (t_proj <= 1.1) & (perp_dist <= rad)
        n_c = int(np.count_nonzero(mask))
        counts[e] = n_c
        if n_c == 0:
            continue

        k_dir = kx[mask] * cos2 + ky[mask] * sin2
        k_dir_pos = np.maximum(k_dir, 1e-30)

        t_m = np.clip(t_proj[mask], 0.0, 1.0 - 1e-12)
        bin_idx = np.clip(np.floor(t_m * float(nb)).astype(np.intp), 0, nb - 1)
        slice_means: List[float] = []
        for b in range(nb):
            in_b = k_dir_pos[bin_idx == b]
            if in_b.size > 0:
                slice_means.append(float(np.mean(in_b)))

        if slice_means:
            sm_arr = np.maximum(np.asarray(slice_means, dtype=np.float64), 1e-30)
            k_harm[e] = float(sm_arr.size / float(np.sum(1.0 / sm_arr)))

        ka = float(np.mean(k_dir_pos))
        kg = float(np.exp(np.mean(np.log(k_dir_pos))))
        k_arith[e] = ka
        k_geom[e] = kg
        eta_sweep[e] = kg / max(ka, 1e-30)

    return k_harm, eta_sweep, k_arith, k_geom, counts


def compute_egg_3d_corridor_descriptors(
    deck_path: Path,
    perm_inc_paths: Sequence[Path],
    *,
    edges: np.ndarray,
    corridor_radius_m: float = 40.0,
    n_bins: int = 8,
) -> Dict[str, Any]:
    """Extract exact 3D Peaceman ``WI`` and directional corridor descriptors for realizations."""
    sorted_paths = sorted([Path(p) for p in perm_inc_paths], key=_natural_perm_key)
    edges_arr = np.asarray(edges, dtype=np.intp)
    n_edges = int(edges_arr.shape[0])

    with gravity_context("reset", "on"):
        deck_raw = read_eclipse_deck(deck_path)
        perm_unit = 1.0 if deck_raw.get("RUNSPEC", {}).get("SI") else float(milli * darcy)
        deck_si = convert_deck_units(deck_raw)

        cart_dims = tuple(int(v) for v in deck_si["RUNSPEC"]["cartDims"])
        nc_global = int(np.prod(cart_dims))
        rock_nom_full = init_eclipse_rock(deck_si)
        act = (
            np.asarray(deck_si["GRID"]["ACTNUM"]).ravel() > 0
            if "ACTNUM" in deck_si["GRID"]
            else np.ones(nc_global, dtype=bool)
        )
        pv_local = (
            rock_nom_full.poro * rock_nom_full.ntg
            if rock_nom_full.ntg is not None
            else rock_nom_full.poro
        )
        perm_ok = np.any(rock_nom_full.perm > 0.0, axis=1)
        deck_si["GRID"]["ACTNUM"] = (act & (pv_local > 0.0) & perm_ok).astype(np.int32)

        G_3d = compute_geometry(init_eclipse_grid(deck_si))
        active_map = G_3d.cells.index_map
        rock_nom = compress_rock(rock_nom_full, active_map)

        sched_1 = convert_deck_schedule(
            G_3d, rock_nom, deck_si, phases="WO", step_limit=1
        )
        wells_nom = sched_1.control[0].W or []
        well_names = [str(w.name) for w in wells_nom]
        nw = len(wells_nom)
        raw_ctrl0 = deck_si["SCHEDULE"]["control"][0]

    centroids = G_3d.cells.centroids
    well_xy = np.zeros((nw, 2), dtype=np.float64)
    for k, w in enumerate(wells_nom):
        well_xy[k] = np.mean(centroids[w.cells, :2], axis=0)

    WI_nom = np.array([float(np.sum(w.WI)) for w in wells_nom], dtype=np.float64)
    nom_perm_xy = rock_nom.perm[:, :2] if rock_nom.perm.shape[1] >= 2 else np.column_stack(
        [rock_nom.perm[:, 0], rock_nom.perm[:, 0]]
    )
    k_harm_nom, eta_nom, k_arith_nom, k_geom_nom, counts_nom = _corridor_metrics_for_rock(
        centroids, nom_perm_xy, well_xy, edges_arr, corridor_radius_m, n_bins
    )

    R = len(sorted_paths)
    WI_mat = np.zeros((R, nw), dtype=np.float64)
    k_harm_mat = np.zeros((R, n_edges), dtype=np.float64)
    eta_mat = np.ones((R, n_edges), dtype=np.float64)
    k_arith_mat = np.zeros((R, n_edges), dtype=np.float64)
    k_geom_mat = np.zeros((R, n_edges), dtype=np.float64)

    for r_idx, p_path in enumerate(sorted_paths):
        grdecl = read_grdecl(p_path, cart_dims=cart_dims)
        kx_raw = grdecl.get("PERMX", grdecl.get("PERMXX"))
        if kx_raw is None:
            raise ValueError(f"PERMX missing in realization file {p_path}.")
        kx = np.asarray(kx_raw, dtype=np.float64).ravel()[active_map] * perm_unit

        ky_raw = grdecl.get("PERMY", grdecl.get("PERMYY"))
        ky = (
            np.asarray(ky_raw, dtype=np.float64).ravel()[active_map] * perm_unit
            if ky_raw is not None
            else kx.copy()
        )
        kz_raw = grdecl.get("PERMZ", grdecl.get("PERMZZ"))
        kz = (
            np.asarray(kz_raw, dtype=np.float64).ravel()[active_map] * perm_unit
            if kz_raw is not None
            else 0.1 * kx
        )

        rock_r = Rock(
            perm=np.column_stack([kx, ky, kz]),
            poro=rock_nom.poro,
            ntg=rock_nom.ntg,
        )
        wells_r = process_wells(G_3d, rock_r, raw_ctrl0, phases="WO")
        w_map = {str(w.name): float(np.sum(w.WI)) for w in wells_r}
        for k, wn in enumerate(well_names):
            WI_mat[r_idx, k] = w_map.get(wn, WI_nom[k])

        perm_xy_r = np.column_stack([kx, ky])
        kh_r, eta_r, ka_r, kg_r, _ = _corridor_metrics_for_rock(
            centroids, perm_xy_r, well_xy, edges_arr, corridor_radius_m, n_bins
        )
        k_harm_mat[r_idx] = kh_r
        eta_mat[r_idx] = eta_r
        k_arith_mat[r_idx] = ka_r
        k_geom_mat[r_idx] = kg_r

    return {
        "perm_inc_paths": [str(p) for p in sorted_paths],
        "realization_ids": [p.stem for p in sorted_paths],
        "well_names": well_names,
        "WI_nom": WI_nom,
        "K_harm_nom": k_harm_nom,
        "eta_sweep_nom": eta_nom,
        "K_arith_nom": k_arith_nom,
        "K_geom_nom": k_geom_nom,
        "WI": WI_mat,
        "K_harm": k_harm_mat,
        "eta_sweep": eta_mat,
        "K_arith": k_arith_mat,
        "K_geom": k_geom_mat,
        "corridor_cell_counts": counts_nom,
    }


def _evaluate_base_schedule_npvs(
    base_setup: SimulationSetup,
    members: Sequence[RealizationMember],
    econ: Optional[Dict[str, float]] = None,
    workers: int = 1,
) -> np.ndarray:
    """Evaluate baseline schedule NPV across all ``members`` for stratified splitting."""
    use_econ = dict(_DEFAULT_ECON)
    if econ:
        use_econ.update(econ)

    def _eval_one(m: RealizationMember) -> float:
        setup_m = _apply_member_to_setup(base_setup, m)
        adp = FastOilWaterAdapter(setup_m.model)
        _, sts, rep = fast_simulate_schedule_ad(
            setup_m.state0, setup_m.model, setup_m.schedule, adapter=adp
        )
        if rep.get("Failure", False) or len(sts) != int(setup_m.schedule.step.val.size):
            return -1e30
        return float(npv_ow(sts, setup_m.schedule, **use_econ))

    if int(workers) > 1 and len(members) > 1:
        with _single_thread_blas():
            with ThreadPoolExecutor(max_workers=min(int(workers), len(members))) as ex:
                npvs = list(ex.map(_eval_one, members))
    else:
        npvs = [_eval_one(m) for m in members]

    return np.asarray(npvs, dtype=np.float64)


def _stratified_train_test_split(
    base_setup: SimulationSetup,
    members: Sequence[RealizationMember],
    *,
    n_train: int,
    n_test: int,
    seed: int,
    workers: int = 4,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic quantile-stratified train / held-out split by baseline NPV."""
    N_total = len(members)
    n_tr = int(n_train)
    n_te = int(n_test)
    if n_tr < 1 or n_te < 0 or (n_tr + n_te) > N_total:
        raise ValueError(
            f"Invalid split sizes n_train={n_train}, n_test={n_test} for N_total={N_total}."
        )

    base_npvs = _evaluate_base_schedule_npvs(base_setup, members, workers=workers)
    for m, val in zip(members, base_npvs):
        m.metadata["base_npv_disc_usd"] = float(val)

    order = sorted(range(N_total), key=lambda i: (float(base_npvs[i]), i))
    strata = np.array_split(np.asarray(order, dtype=np.intp), n_tr)
    rng = np.random.RandomState(int(seed))

    train_list: List[int] = []
    for chunk in strata:
        pick = int(chunk[int(rng.randint(0, int(chunk.size)))])
        train_list.append(pick)

    train_set = set(train_list)
    rem = np.asarray([i for i in order if i not in train_set], dtype=np.intp)
    if rem.size > 0:
        perm = rng.permutation(rem.size)
        rem = rem[perm]

    train_idx = np.asarray(train_list, dtype=np.intp)
    test_idx = rem[:n_te].astype(np.intp, copy=True)
    return train_idx, test_idx, base_npvs


def _load_calibrated_egg_gpsnet(
    deck_path: Path,
    cal_params_csv: Optional[Path],
    nc_per_edge: int = 10,
) -> Tuple[GPSNet, SimulationSetup, List[ModelParameter], np.ndarray, np.ndarray, np.ndarray]:
    """Build Egg GPSNet setup + parameter descriptors and apply ``cal_params_csv`` if supplied."""
    with gravity_context("reset", "on"):
        _, model_3d, sched_3d = init_eclipse_problem_ad(str(deck_path), step_limit=123)
        W_egg = sched_3d.control[0].W or []
        Wnw = [_copy_well(w) for w in W_egg]
        for wc, w in zip(Wnw, W_egg):
            wc.cells = w.cells[-1:].copy()
        ntwrk = Network(Wnw, model_3d.G, edges=EGG_15_EDGES)
        gpsnet = GPSNet(
            model_3d,
            ntwrk,
            W_egg,
            nc=int(nc_per_edge),
            p0=400.0 * barsa,
            s0=[0.1, 0.9],
            grav_vec=np.zeros(3, dtype=np.float64),
        )

    setup = gpsnet_simulation_setup(gpsnet, sched_3d)
    ce, cix = gpsnet.get_mapping("cells")
    fe, fix = gpsnet.get_mapping("faces")
    params = add_parameter(
        None, setup, name="porevolume", scaling="linear",
        lumping=ce, subset=cix, relative_limits=(0.01, 5.0),
    )
    params = add_parameter(
        params, setup, name="conntrans", scaling="log", relative_limits=(0.001, 20.0),
    )
    params = add_parameter(
        params, setup, name="transmissibility", scaling="log",
        lumping=fe, subset=fix, relative_limits=(0.001, 100.0),
    )

    pv_init = params[0].get_parameter(setup).copy()
    wi_init = params[1].get_parameter(setup).copy()
    t_init = params[2].get_parameter(setup).copy()

    if cal_params_csv is not None:
        with open(str(cal_params_csv), "r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        for p in params:
            vals = np.array(
                [float(r["cal_value"]) for r in rows if r["param_group"] == p.name],
                dtype=np.float64,
            )
            if vals.size != p.n_param:
                raise ValueError(
                    f"Expected {p.n_param} calibrated values for {p.name}, got {vals.size}."
                )
            p.set_parameter(setup, vals)

    return gpsnet, setup, params, pv_init, wi_init, t_init


def _atomic_save_npz(path: Path, **arrays: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(str(tmp), "wb") as f:
        np.savez(f, **arrays)
    os.replace(str(tmp), str(path))


def build_egg_3d_gpsnet_ensemble(
    deck_path: Path,
    cal_params_csv: Path,
    *,
    perm_dir: Optional[Path] = None,
    n_train: int = 20,
    n_test: int = 80,
    seed: int = 123,
    nc_per_edge: int = 10,
    corridor_radius_m: float = 40.0,
    cache_path: Optional[Path] = None,
    force_rebuild: bool = False,
) -> GeologicalEnsemble:
    """Construct 3D-rock-grounded 100-member Egg GPSNet ensemble (or perturbed fallback)."""
    deck_p = Path(deck_path)
    cal_p = Path(cal_params_csv)
    gpsnet, base_setup, params, pv_init, wi_init, t_init = _load_calibrated_egg_gpsnet(
        deck_p, cal_p, nc_per_edge=int(nc_per_edge)
    )

    use_perm_dir = (
        deck_p.resolve().parent.parent / "Permeability_Realizations"
        if perm_dir is None
        else Path(perm_dir)
    )
    perm_paths: List[Path] = []
    if use_perm_dir.is_dir():
        perm_paths = sorted(use_perm_dir.glob("PERM*_ECL.INC"), key=_natural_perm_key)

    if len(perm_paths) == 0:
        return build_perturbed_gpsnet_ensemble(
            base_setup,
            gpsnet,
            cal_params_csv=cal_p,
            n_members=max(int(n_train) + int(n_test), 40),
            n_train=int(n_train),
            n_test=int(n_test),
            seed=int(seed),
        )

    R = len(perm_paths)
    if int(n_train) < 1 or int(n_test) < 0 or (int(n_train) + int(n_test)) > R:
        raise ValueError(
            f"Invalid split sizes n_train={n_train}, n_test={n_test} for N_total={R}."
        )

    wells_base = base_setup.schedule.control[0].W or []
    wi_sizes = np.array([int(w.cells.size) for w in wells_base], dtype=np.intp)

    cache_p = None if cache_path is None else Path(cache_path)
    if cache_p is not None and cache_p.is_file() and not force_rebuild:
        try:
            with np.load(str(cache_p), allow_pickle=False) as d:
                meta_arr = np.asarray(d["meta_params"], dtype=np.float64).ravel()
                ok = (
                    meta_arr.size >= 6
                    and int(round(meta_arr[0])) == R
                    and int(round(meta_arr[1])) == int(n_train)
                    and int(round(meta_arr[2])) == int(n_test)
                    and int(round(meta_arr[3])) == int(seed)
                    and abs(float(meta_arr[4]) - float(corridor_radius_m)) <= 1e-9
                    and int(round(meta_arr[5])) == int(nc_per_edge)
                )
                if ok:
                    r_ids = [str(x) for x in d["realization_ids"]]
                    p_strs = [str(x) for x in d["perm_inc_paths"]]
                    weights = np.asarray(d["weights"], dtype=np.float64)
                    pv_mat = np.asarray(d["pv_mat"], dtype=np.float64)
                    T_mat = np.asarray(d["T_mat"], dtype=np.float64)
                    WI_flat = np.asarray(d["WI_flat"], dtype=np.float64)
                    wi_sm = np.asarray(d["wi_scale_means"], dtype=np.float64)
                    t_sm = np.asarray(d["t_scale_means"], dtype=np.float64)
                    pv_sm = np.asarray(d["pv_scale_means"], dtype=np.float64)
                    base_npvs = np.asarray(d["base_npvs"], dtype=np.float64)
                    train_idx = np.asarray(d["train_indices"], dtype=np.intp)
                    test_idx = np.asarray(d["test_indices"], dtype=np.intp)

                    members_cached: List[RealizationMember] = []
                    for r in range(R):
                        wi_list: List[np.ndarray] = []
                        off = 0
                        for sz in wi_sizes:
                            wi_list.append(WI_flat[r, off : off + int(sz)].copy())
                            off += int(sz)
                        members_cached.append(
                            RealizationMember(
                                realization_id=r_ids[r],
                                index=r,
                                weight=float(weights[r]),
                                pv=pv_mat[r].copy(),
                                T=T_mat[r].copy(),
                                WI=wi_list,
                                perm_inc_path=p_strs[r] if p_strs[r] else None,
                                metadata={
                                    "wi_scale_mean": float(wi_sm[r]),
                                    "t_scale_mean": float(t_sm[r]),
                                    "pv_scale_mean": float(pv_sm[r]),
                                    "base_npv_disc_usd": float(base_npvs[r]),
                                },
                            )
                        )
                    return GeologicalEnsemble(
                        base_setup=base_setup,
                        members=members_cached,
                        train_indices=train_idx,
                        test_indices=test_idx,
                        source="egg_3d_perm",
                        metadata={"from_cache": True, "cache_path": str(cache_p)},
                    )
        except Exception:
            pass

    desc = compute_egg_3d_corridor_descriptors(
        deck_p,
        perm_paths,
        edges=EGG_15_EDGES,
        corridor_radius_m=float(corridor_radius_m),
        n_bins=8,
    )

    ce, cix = gpsnet.get_mapping("cells")
    fe, fix = gpsnet.get_mapping("faces")

    pv_cal_nom = params[0].get_parameter(base_setup).copy()
    wi_cal_nom = params[1].get_parameter(base_setup).copy()
    t_cal_nom = params[2].get_parameter(base_setup).copy()

    pv_base_full = np.asarray(base_setup.model.operators.pv, dtype=np.float64).copy()
    T_base_full = np.asarray(base_setup.model.operators.T, dtype=np.float64).copy()

    pv_lo = 0.01 * pv_init
    pv_hi = 5.0 * pv_init
    wi_lo = 0.001 * float(np.min(wi_init))
    wi_hi = 20.0 * float(np.max(wi_init))
    t_lo = 0.001 * t_init
    t_hi = 100.0 * t_init

    WI_3d = desc["WI"]
    WI_nom = desc["WI_nom"]
    K_harm = desc["K_harm"]
    K_harm_nom = desc["K_harm_nom"]
    eta_sweep = desc["eta_sweep"]
    eta_sweep_nom = desc["eta_sweep_nom"]
    counts_nom = desc["corridor_cell_counts"]

    n_edges = int(EGG_15_EDGES.shape[0])
    nw = len(wells_base)
    members: List[RealizationMember] = []
    wi_scale_means = np.zeros(R, dtype=np.float64)
    t_scale_means = np.zeros(R, dtype=np.float64)
    pv_scale_means = np.zeros(R, dtype=np.float64)

    for r in range(R):
        alpha_wi = np.where(WI_nom > 0.0, WI_3d[r] / np.maximum(WI_nom, 1e-30), 1.0)
        wi_r = np.clip(wi_cal_nom * alpha_wi, wi_lo, wi_hi)

        alpha_t = np.ones(n_edges, dtype=np.float64)
        alpha_pv = np.ones(n_edges, dtype=np.float64)
        for e in range(n_edges):
            if counts_nom[e] > 0 and K_harm_nom[e] > 0.0 and K_harm[r, e] > 0.0:
                alpha_t[e] = K_harm[r, e] / K_harm_nom[e]
                alpha_pv[e] = eta_sweep[r, e] / max(eta_sweep_nom[e], 1e-30)

        t_edge_r = np.clip(t_cal_nom * alpha_t, t_lo, t_hi)
        pv_edge_r = np.clip(pv_cal_nom * alpha_pv, pv_lo, pv_hi)

        pv_full = pv_base_full.copy()
        pv_full[cix] = pv_edge_r[ce]
        T_full = T_base_full.copy()
        T_full[fix] = t_edge_r[fe]

        wi_list: List[np.ndarray] = []
        for k in range(nw):
            wi_list.append(np.full(int(wi_sizes[k]), float(wi_r[k]), dtype=np.float64))

        wi_sm_r = float(np.mean(wi_r / np.maximum(wi_cal_nom, 1e-30)))
        t_sm_r = float(np.mean(t_edge_r / np.maximum(t_cal_nom, 1e-30)))
        pv_sm_r = float(np.mean(pv_edge_r / np.maximum(pv_cal_nom, 1e-30)))
        wi_scale_means[r] = wi_sm_r
        t_scale_means[r] = t_sm_r
        pv_scale_means[r] = pv_sm_r

        members.append(
            RealizationMember(
                realization_id=str(desc["realization_ids"][r]),
                index=r,
                weight=1.0 / float(R),
                pv=pv_full,
                T=T_full,
                WI=wi_list,
                perm_inc_path=str(desc["perm_inc_paths"][r]),
                metadata={
                    "wi_scale_mean": wi_sm_r,
                    "t_scale_mean": t_sm_r,
                    "pv_scale_mean": pv_sm_r,
                    "alpha_wi": alpha_wi,
                    "alpha_t": alpha_t,
                    "alpha_pv": alpha_pv,
                },
            )
        )

    train_idx, test_idx, base_npvs = _stratified_train_test_split(
        base_setup,
        members,
        n_train=int(n_train),
        n_test=int(n_test),
        seed=int(seed),
        workers=4,
    )

    if cache_p is not None:
        _atomic_save_npz(
            cache_p,
            meta_params=np.array(
                [R, int(n_train), int(n_test), int(seed), float(corridor_radius_m), float(nc_per_edge)],
                dtype=np.float64,
            ),
            realization_ids=np.asarray([m.realization_id for m in members], dtype="U64"),
            perm_inc_paths=np.asarray([m.perm_inc_path or "" for m in members], dtype="U512"),
            weights=np.asarray([m.weight for m in members], dtype=np.float64),
            pv_mat=np.vstack([m.pv for m in members]),
            T_mat=np.vstack([m.T for m in members]),
            WI_flat=np.vstack([np.concatenate(m.WI) for m in members]),
            wi_scale_means=wi_scale_means,
            t_scale_means=t_scale_means,
            pv_scale_means=pv_scale_means,
            base_npvs=base_npvs,
            train_indices=train_idx,
            test_indices=test_idx,
            K_harm=K_harm,
            eta_sweep=eta_sweep,
            WI_3d=WI_3d,
            K_harm_nom=K_harm_nom,
            eta_sweep_nom=eta_sweep_nom,
            WI_nom=WI_nom,
        )

    return GeologicalEnsemble(
        base_setup=base_setup,
        members=members,
        train_indices=train_idx,
        test_indices=test_idx,
        source="egg_3d_perm",
        metadata={"from_cache": False, "perm_dir": str(use_perm_dir)},
    )


def _lognormal_multipliers(
    rng: np.random.RandomState,
    size: int,
    cv: float,
) -> np.ndarray:
    """Draw log-normal multipliers with mean 1.0 and coefficient of variation ``cv``."""
    cv_f = float(cv)
    if cv_f <= 0.0:
        return np.ones(int(size), dtype=np.float64)
    sigma = float(np.sqrt(np.log(1.0 + cv_f * cv_f)))
    mu = -0.5 * sigma * sigma
    return np.exp(mu + sigma * rng.randn(int(size)))


def _expand_box_lims(box_lims: np.ndarray, n_param: int) -> Tuple[np.ndarray, np.ndarray]:
    if box_lims.shape[0] == 1:
        lo = np.full(int(n_param), float(box_lims[0, 0]), dtype=np.float64)
        hi = np.full(int(n_param), float(box_lims[0, 1]), dtype=np.float64)
    else:
        lo = box_lims[:, 0].astype(np.float64, copy=True)
        hi = box_lims[:, 1].astype(np.float64, copy=True)
    return lo, hi


def build_perturbed_gpsnet_ensemble(
    base_setup: SimulationSetup,
    gpsnet: GPSNet,
    *,
    cal_params_csv: Optional[Path] = None,
    n_members: int = 40,
    n_train: int = 16,
    n_test: int = 24,
    seed: int = 123,
    cv_pv: float = 0.25,
    cv_wi: float = 0.25,
    cv_t: float = 0.45,
) -> GeologicalEnsemble:
    """Build reproducible log-normal perturbed GPSNet ensemble clamped to Phase 1 box bounds."""
    R = int(n_members)
    if R < 1:
        raise ValueError(f"n_members must be >= 1, got {n_members}.")
    if int(n_train) < 1 or int(n_test) < 0 or (int(n_train) + int(n_test)) > R:
        raise ValueError(
            f"Invalid split sizes n_train={n_train}, n_test={n_test} for n_members={R}."
        )

    setup_nom = base_setup.copy()
    ce, cix = gpsnet.get_mapping("cells")
    fe, fix = gpsnet.get_mapping("faces")
    params = add_parameter(
        None, setup_nom, name="porevolume", scaling="linear",
        lumping=ce, subset=cix, relative_limits=(0.01, 5.0),
    )
    params = add_parameter(
        params, setup_nom, name="conntrans", scaling="log", relative_limits=(0.001, 20.0),
    )
    params = add_parameter(
        params, setup_nom, name="transmissibility", scaling="log",
        lumping=fe, subset=fix, relative_limits=(0.001, 100.0),
    )
    p_pv, p_wi, p_t = params[0], params[1], params[2]

    pv_lo, pv_hi = _expand_box_lims(p_pv.box_lims, p_pv.n_param)
    wi_lo, wi_hi = _expand_box_lims(p_wi.box_lims, p_wi.n_param)
    t_lo, t_hi = _expand_box_lims(p_t.box_lims, p_t.n_param)

    if cal_params_csv is not None:
        with open(str(cal_params_csv), "r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        for p in params:
            vals = np.array(
                [float(r["cal_value"]) for r in rows if r["param_group"] == p.name],
                dtype=np.float64,
            )
            if vals.size != p.n_param:
                raise ValueError(
                    f"Expected {p.n_param} calibrated values for {p.name}, got {vals.size}."
                )
            p.set_parameter(setup_nom, vals)

    pv_nom = p_pv.get_parameter(setup_nom).copy()
    wi_nom = p_wi.get_parameter(setup_nom).copy()
    t_nom = p_t.get_parameter(setup_nom).copy()

    rng = np.random.RandomState(int(seed))
    members: List[RealizationMember] = []

    for r in range(R):
        m_pv = _lognormal_multipliers(rng, pv_nom.size, cv_pv)
        m_wi = _lognormal_multipliers(rng, wi_nom.size, cv_wi)
        m_t = _lognormal_multipliers(rng, t_nom.size, cv_t)

        pv_r = np.clip(pv_nom * m_pv, pv_lo, pv_hi)
        wi_r = np.clip(wi_nom * m_wi, wi_lo, wi_hi)
        t_r = np.clip(t_nom * m_t, t_lo, t_hi)

        tmp = setup_nom.copy()
        p_pv.set_parameter(tmp, pv_r)
        p_wi.set_parameter(tmp, wi_r)
        p_t.set_parameter(tmp, t_r)

        wells_r = tmp.schedule.control[0].W or []
        wi_list = [np.asarray(w.WI, dtype=np.float64).copy() for w in wells_r]
        members.append(
            RealizationMember(
                realization_id=f"PERT_{r + 1}",
                index=r,
                weight=1.0 / float(R),
                pv=np.asarray(tmp.model.operators.pv, dtype=np.float64).copy(),
                T=np.asarray(tmp.model.operators.T, dtype=np.float64).copy(),
                WI=wi_list,
                perm_inc_path=None,
                metadata={
                    "wi_scale_mean": float(np.mean(wi_r / np.maximum(wi_nom, 1e-30))),
                    "t_scale_mean": float(np.mean(t_r / np.maximum(t_nom, 1e-30))),
                    "pv_scale_mean": float(np.mean(pv_r / np.maximum(pv_nom, 1e-30))),
                },
            )
        )

    train_idx, test_idx, _ = _stratified_train_test_split(
        setup_nom,
        members,
        n_train=int(n_train),
        n_test=int(n_test),
        seed=int(seed),
        workers=1,
    )
    return GeologicalEnsemble(
        base_setup=setup_nom,
        members=members,
        train_indices=train_idx,
        test_indices=test_idx,
        source="perturbed_gpsnet",
        metadata={"seed": int(seed), "cv_pv": float(cv_pv), "cv_wi": float(cv_wi), "cv_t": float(cv_t)},
    )


def calibrate_gpsnet_member_to_3d(
    base_setup: SimulationSetup,
    gpsnet: GPSNet,
    member: RealizationMember,
    observed_3d_states: Sequence[State],
    *,
    maxiter: int = 30,
    maxfun: int = 50,
) -> RealizationMember:
    """Refine a ``RealizationMember``'s ``(pv, WI, T)`` against 3D observations via L-BFGS-B."""
    ce, cix = gpsnet.get_mapping("cells")
    fe, fix = gpsnet.get_mapping("faces")
    params = add_parameter(
        None, base_setup, name="porevolume", scaling="linear",
        lumping=ce, subset=cix, relative_limits=(0.01, 5.0),
    )
    params = add_parameter(
        params, base_setup, name="conntrans", scaling="log", relative_limits=(0.001, 20.0),
    )
    params = add_parameter(
        params, base_setup, name="transmissibility", scaling="log",
        lumping=fe, subset=fix, relative_limits=(0.001, 100.0),
    )

    setup_init = _apply_member_to_setup(base_setup, member)
    pvec0 = np.clip(
        np.concatenate([p.scale(p.get_parameter(setup_init)) for p in params]),
        0.0,
        1.0,
    )

    def _obj_fn(model: Any, states: Sequence[State], schedule: Schedule, states_ref: Sequence[Any], **kwargs: Any) -> List[Any]:
        return match_observed_ow(model, states, schedule, states_ref, **kwargs)

    misfit0 = float(
        evaluate_match(
            pvec0,
            _obj_fn,
            base_setup,
            params,
            observed_3d_states,
            gradient="none",
            enforce_bounds=True,
        )
    )
    obj_scale = max(misfit0, 1e-12)
    best = {"misfit": 1.0, "pvec": pvec0.copy()}

    def _scipy_obj(pvec: np.ndarray) -> Tuple[float, np.ndarray]:
        p_c = np.clip(np.asarray(pvec, dtype=np.float64).ravel(), 0.0, 1.0)
        try:
            res = evaluate_match(
                p_c,
                _obj_fn,
                base_setup,
                params,
                observed_3d_states,
                gradient="adjoint",
                obj_scaling=obj_scale,
                enforce_bounds=True,
            )
            val, grad = float(res[0]), np.asarray(res[1], dtype=np.float64).ravel()
            if np.isfinite(val) and np.all(np.isfinite(grad)):
                if val < float(best["misfit"]):
                    best["misfit"] = val
                    best["pvec"] = p_c.copy()
                return val, grad
        except Exception:
            pass
        return 1e6, np.zeros_like(p_c)

    minimize(
        _scipy_obj,
        pvec0,
        method="L-BFGS-B",
        jac=True,
        bounds=[(0.0, 1.0)] * int(pvec0.size),
        options={"maxiter": int(maxiter), "maxfun": int(maxfun), "ftol": 1e-9},
    )

    setup_opt = base_setup.copy()
    offset = 0
    for p in params:
        n_p = int(p.n_param)
        pval = p.unscale(best["pvec"][offset : offset + n_p])
        offset += n_p
        p.set_parameter(setup_opt, pval)

    wells_opt = setup_opt.schedule.control[0].W or []
    meta_new = dict(member.metadata)
    meta_new["calibrated_misfit_rel"] = float(best["misfit"])
    meta_new["calibrated_misfit_abs"] = float(best["misfit"]) * obj_scale

    return RealizationMember(
        realization_id=member.realization_id,
        index=member.index,
        weight=member.weight,
        pv=np.asarray(setup_opt.model.operators.pv, dtype=np.float64).copy(),
        T=np.asarray(setup_opt.model.operators.T, dtype=np.float64).copy(),
        WI=[np.asarray(w.WI, dtype=np.float64).copy() for w in wells_opt],
        perm_inc_path=member.perm_inc_path,
        metadata=meta_new,
    )


def select_representative_realizations(
    values: Sequence[float],
    realization_ids: Sequence[str],
    *,
    quantiles: Sequence[float] = (0.10, 0.50, 0.90),
) -> Dict[str, Dict[str, Any]]:
    """Select representative realizations closest to requested empirical quantiles."""
    vals = np.asarray(values, dtype=np.float64).ravel()
    if vals.size == 0 or len(realization_ids) != vals.size:
        raise ValueError("values and realization_ids must be non-empty and have matching lengths.")

    order = np.argsort(vals, kind="mergesort")
    sorted_vals = vals[order]
    out: Dict[str, Dict[str, Any]] = {}
    for q in quantiles:
        qf = float(q)
        target = float(np.percentile(vals, 100.0 * qf))
        pos = int(np.argmin(np.abs(sorted_vals - target)))
        idx = int(order[pos])
        label = f"P{int(round(qf * 100.0))}"
        out[label] = {
            "index": idx,
            "realization_id": str(realization_ids[idx]),
            "value": float(vals[idx]),
            "target_quantile": qf,
        }
    return out


def evaluate_ensemble_member(
    member: RealizationMember,
    base_setup: SimulationSetup,
    spec: InjectorRateControlSpec,
    u: ArrayLike,
    *,
    econ: Dict[str, float],
    wct_limit: float = 0.85,
    early_steps: Optional[Sequence[int]] = None,
    early_days: float = 1800.0,
    reactive_wct: Optional[float] = None,
    template_schedule: Optional[Schedule] = None,
    compute_grad_npv: bool = False,
    ks_beta: float = 150.0,
    ks_period_groups: Optional[Sequence[Sequence[int]]] = None,
    compute_step_wct_grads: bool = False,
    scalar_npv_weight: Optional[float] = None,
    scalar_step_wct_weights: Optional[Dict[int, float]] = None,
    obj_scale: float = 1e6,
) -> Dict[str, Any]:
    """Run isolated forward + optional Multi-RHS or scalar-RHS adjoint for one member."""
    u_c = np.clip(np.asarray(u, dtype=np.float64).ravel(), 0.0, 1.0)
    member_setup = _apply_member_to_setup(base_setup, member)
    tmpl = member_setup.schedule if template_schedule is None else template_schedule
    sched = spec.schedule_from_u(u_c, template_schedule=tmpl)
    # CRITICAL: re-apply member.WI after schedule_from_u so template_schedule never overwrites WI
    _apply_member_wi_to_schedule(sched, member.WI)

    if early_steps is None:
        t_days_arr = np.cumsum(np.asarray(sched.step.val, dtype=np.float64).ravel()) / day
        early_idx = [int(i) for i in np.flatnonzero(t_days_arr <= float(early_days) + 1e-6)]
    else:
        early_idx = [int(i) for i in early_steps]

    adp = FastOilWaterAdapter(member_setup.model)
    logic = (
        make_reactive_wcut_control_logic(wcut_lim=float(reactive_wct))
        if reactive_wct is not None
        else None
    )
    _, states, rep = fast_simulate_schedule_ad(
        member_setup.state0,
        member_setup.model,
        sched,
        adapter=adp,
        control_logic=logic,
    )
    eff_sched = rep.get("EffectiveSchedule", sched)
    failed = bool(rep.get("Failure", False)) or (len(states) != int(eff_sched.step.val.size))

    n_ks = len(ks_period_groups) if ks_period_groups is not None else 0
    if failed:
        return {
            "realization_id": member.realization_id,
            "index": int(member.index),
            "weight": float(member.weight),
            "failed": True,
            "npv_disc": -1e12,
            "npv_undisc": -1e12,
            "cum_oil_m3": 0.0,
            "cum_water_prod_m3": 0.0,
            "cum_water_inj_m3": 0.0,
            "max_fwct_early": 1.0,
            "fwct_end": 1.0,
            "max_inj_bhp_bar": 0.0,
            "c_early": np.full(len(early_idx), 1.0 - float(wct_limit), dtype=np.float64),
            "g_ks": np.ones(n_ks, dtype=np.float64) if ks_period_groups is not None else None,
            "grad_npv_u": np.zeros(spec.dim, dtype=np.float64) if compute_grad_npv else None,
            "J_ks_u": np.zeros((n_ks, spec.dim), dtype=np.float64) if ks_period_groups is not None else None,
            "grad_scalar_u": np.zeros(spec.dim, dtype=np.float64) if scalar_npv_weight is not None else None,
            "grad_c_early_u": np.zeros((len(early_idx), spec.dim), dtype=np.float64) if compute_step_wct_grads else None,
        }

    use_econ = dict(_DEFAULT_ECON)
    if econ:
        use_econ.update(econ)

    metrics = step_production_metrics(
        states,
        eff_sched,
        oil_price=use_econ["oil_price"],
        water_prod_cost=use_econ["water_prod_cost"],
        water_inj_cost=use_econ["water_inj_cost"],
        discount_factor=use_econ["discount_factor"],
        early_window_days=float(early_days),
    )
    inj_bhp_bar = metrics["bhp"][:, spec.inj_indices] / barsa
    max_inj_bhp_bar = float(np.max(inj_bhp_bar)) if inj_bhp_bar.size > 0 else 0.0

    nc = adp.nc
    wct_steps_set = set(early_idx)
    if scalar_step_wct_weights:
        wct_steps_set.update(int(s) for s in scalar_step_wct_weights.keys())
    if ks_period_groups is not None:
        for grp in ks_period_groups:
            wct_steps_set.update(int(s) for s in grp)

    step_c_map: Dict[int, float] = {}
    step_gx_map: Dict[int, np.ndarray] = {}
    for s in sorted(wct_steps_set):
        cv, gx = watercut_constraint_step(
            states[s], wcut_max=float(wct_limit), mode="field", nc=nc
        )
        step_c_map[s] = float(cv)
        step_gx_map[s] = gx

    c_early = np.array([step_c_map[s] for s in early_idx], dtype=np.float64)
    if early_idx:
        max_fwct_early = float(np.max(metrics["FWCT"][early_idx]))
    else:
        max_fwct_early = float(metrics["max_fwct_early"])

    g_ks: Optional[np.ndarray] = None
    ks_group_weights: List[Dict[int, float]] = []
    if ks_period_groups is not None:
        g_ks = np.zeros(n_ks, dtype=np.float64)
        for k_col, grp in enumerate(ks_period_groups):
            grp_list = [int(s) for s in grp]
            if grp_list:
                c_sub = np.array([step_c_map[s] for s in grp_list], dtype=np.float64)
                g_ks[k_col] = ks_aggregate(c_sub, beta=float(ks_beta))
                w_sub = ks_weights(c_sub, beta=float(ks_beta))
                ks_group_weights.append({s: float(w) for s, w in zip(grp_list, w_sub)})
            else:
                g_ks[k_col] = -float(wct_limit)
                ks_group_weights.append({})

    grad_npv_u: Optional[np.ndarray] = None
    J_ks_u: Optional[np.ndarray] = None
    grad_scalar_u: Optional[np.ndarray] = None
    grad_c_early_u: Optional[np.ndarray] = None

    if scalar_npv_weight is not None:
        w_npv_s = float(scalar_npv_weight) / float(obj_scale)
        wct_w = {} if scalar_step_wct_weights is None else scalar_step_wct_weights

        def _rhs_scalar(step: int, state: State, dt: float, wells: Any) -> np.ndarray:
            g = -w_npv_s * npv_ow(
                states,
                eff_sched,
                compute_partials=True,
                t_step=step,
                nc=nc,
                **use_econ,
            )
            wt = float(wct_w.get(int(step), 0.0))
            if wt != 0.0 and int(step) in step_gx_map:
                g = g + wt * step_gx_map[int(step)]
            return g

        adj = fast_adjoint_multi_rhs(
            member_setup.state0,
            states,
            member_setup.model,
            eff_sched,
            _rhs_scalar,
            adapter=adp,
        )
        grad_scalar_u = spec.grad_u_from_per_step_rate(adj["per_step_rate"][:, :, 0])

    elif compute_grad_npv or (ks_period_groups is not None) or compute_step_wct_grads:
        col_npv = 0 if compute_grad_npv else -1
        col_ks_start = 1 if compute_grad_npv else 0
        col_step_start = col_ks_start + n_ks
        n_step_cols = len(early_idx) if compute_step_wct_grads else 0
        m_rhs = col_step_start + n_step_cols

        if m_rhs > 0:
            early_pos_map = (
                {s: col_step_start + idx for idx, s in enumerate(early_idx)}
                if compute_step_wct_grads
                else {}
            )

            def _rhs_multi(step: int, state: State, dt: float, wells: Any) -> np.ndarray:
                nw = len(state.well_sol)
                R_mat = np.zeros((2 * nc + 3 * nw, m_rhs), dtype=np.float64)
                if compute_grad_npv:
                    R_mat[:, col_npv] = npv_ow(
                        states,
                        eff_sched,
                        compute_partials=True,
                        t_step=step,
                        nc=nc,
                        **use_econ,
                    )
                if ks_period_groups is not None:
                    gx_s = step_gx_map.get(int(step))
                    if gx_s is not None:
                        for k_col, w_dict in enumerate(ks_group_weights):
                            wt = w_dict.get(int(step), 0.0)
                            if wt != 0.0:
                                R_mat[:, col_ks_start + k_col] = wt * gx_s
                if int(step) in early_pos_map:
                    R_mat[:, early_pos_map[int(step)]] = step_gx_map[int(step)]
                return R_mat

            adj = fast_adjoint_multi_rhs(
                member_setup.state0,
                states,
                member_setup.model,
                eff_sched,
                _rhs_multi,
                adapter=adp,
            )
            grad_all = spec.grad_u_from_per_step_rate(adj["per_step_rate"])
            if compute_grad_npv:
                grad_npv_u = grad_all[:, col_npv].copy()
            if ks_period_groups is not None:
                J_ks_u = grad_all[:, col_ks_start : col_ks_start + n_ks].T.copy()
            if compute_step_wct_grads:
                grad_c_early_u = grad_all[:, col_step_start : col_step_start + n_step_cols].T.copy()
        else:
            if ks_period_groups is not None:
                J_ks_u = np.zeros((0, spec.dim), dtype=np.float64)
            if compute_step_wct_grads:
                grad_c_early_u = np.zeros((0, spec.dim), dtype=np.float64)

    return {
        "realization_id": member.realization_id,
        "index": int(member.index),
        "weight": float(member.weight),
        "failed": False,
        "npv_disc": float(metrics["npv_disc"]),
        "npv_undisc": float(metrics["npv_undisc"]),
        "cum_oil_m3": float(metrics["cum_oil_m3"]),
        "cum_water_prod_m3": float(metrics["cum_water_prod_m3"]),
        "cum_water_inj_m3": float(metrics["cum_water_inj_m3"]),
        "max_fwct_early": max_fwct_early,
        "fwct_end": float(metrics["fwct_end"]),
        "max_inj_bhp_bar": max_inj_bhp_bar,
        "c_early": c_early,
        "g_ks": g_ks,
        "grad_npv_u": grad_npv_u,
        "J_ks_u": J_ks_u,
        "grad_scalar_u": grad_scalar_u,
        "grad_c_early_u": grad_c_early_u,
    }


def evaluate_ensemble(
    ensemble: GeologicalEnsemble,
    spec: InjectorRateControlSpec,
    u: ArrayLike,
    *,
    indices: Optional[Sequence[int]] = None,
    econ: Optional[Dict[str, float]] = None,
    wct_limit: float = 0.85,
    early_steps: Optional[Sequence[int]] = None,
    early_days: float = 1800.0,
    reactive_wct: Optional[float] = None,
    template_schedule: Optional[Schedule] = None,
    compute_grad_npv: bool = False,
    ks_beta: float = 150.0,
    ks_period_groups: Optional[Sequence[Sequence[int]]] = None,
    compute_step_wct_grads: bool = False,
    workers: int = 1,
) -> Dict[str, Any]:
    """Evaluate an ensemble (subset) in sequential or ``ThreadPoolExecutor`` parallel mode."""
    use_idx = (
        list(range(len(ensemble.members)))
        if indices is None
        else [int(i) for i in indices]
    )
    if len(use_idx) < 1:
        raise ValueError("indices must select at least one realization.")

    sub_members = ensemble.select_subset(use_idx)
    use_econ = dict(_DEFAULT_ECON)
    if econ:
        use_econ.update(econ)

    def _run_member(m: RealizationMember) -> Dict[str, Any]:
        return evaluate_ensemble_member(
            m,
            ensemble.base_setup,
            spec,
            u,
            econ=use_econ,
            wct_limit=wct_limit,
            early_steps=early_steps,
            early_days=early_days,
            reactive_wct=reactive_wct,
            template_schedule=template_schedule,
            compute_grad_npv=compute_grad_npv,
            ks_beta=ks_beta,
            ks_period_groups=ks_period_groups,
            compute_step_wct_grads=compute_step_wct_grads,
        )

    if int(workers) > 1 and len(sub_members) > 1:
        with _single_thread_blas():
            with ThreadPoolExecutor(max_workers=min(int(workers), len(sub_members))) as ex:
                member_results = list(ex.map(_run_member, sub_members))
    else:
        member_results = [_run_member(m) for m in sub_members]

    w_raw = np.array([float(m.weight) for m in sub_members], dtype=np.float64)
    w_sum = float(np.sum(w_raw))
    weights = (
        w_raw / w_sum
        if w_sum > 0.0
        else np.full(len(sub_members), 1.0 / float(len(sub_members)), dtype=np.float64)
    )

    npv_disc_arr = np.array([float(r["npv_disc"]) for r in member_results], dtype=np.float64)
    npv_undisc_arr = np.array([float(r["npv_undisc"]) for r in member_results], dtype=np.float64)
    cum_oil_arr = np.array([float(r["cum_oil_m3"]) for r in member_results], dtype=np.float64)
    cum_wp_arr = np.array([float(r["cum_water_prod_m3"]) for r in member_results], dtype=np.float64)
    cum_wi_arr = np.array([float(r["cum_water_inj_m3"]) for r in member_results], dtype=np.float64)
    max_fwct_arr = np.array([float(r["max_fwct_early"]) for r in member_results], dtype=np.float64)
    fwct_end_arr = np.array([float(r["fwct_end"]) for r in member_results], dtype=np.float64)
    max_bhp_arr = np.array([float(r["max_inj_bhp_bar"]) for r in member_results], dtype=np.float64)

    any_failed = bool(any(bool(r["failed"]) for r in member_results))
    g_ks_mat = (
        np.vstack([np.asarray(r["g_ks"], dtype=np.float64) for r in member_results])
        if ks_period_groups is not None
        else None
    )
    grad_npv_mat = (
        np.vstack([np.asarray(r["grad_npv_u"], dtype=np.float64) for r in member_results])
        if compute_grad_npv
        else None
    )
    J_ks_tensor = (
        np.stack([np.asarray(r["J_ks_u"], dtype=np.float64) for r in member_results], axis=0)
        if ks_period_groups is not None
        else None
    )

    return {
        "members": member_results,
        "indices": np.asarray(use_idx, dtype=np.intp),
        "weights": weights,
        "npv_disc": npv_disc_arr,
        "npv_undisc": npv_undisc_arr,
        "cum_oil_m3": cum_oil_arr,
        "cum_water_prod_m3": cum_wp_arr,
        "cum_water_inj_m3": cum_wi_arr,
        "max_fwct_early": max_fwct_arr,
        "fwct_end": fwct_end_arr,
        "max_inj_bhp_bar": max_bhp_arr,
        "wct_viol": max_fwct_arr - float(wct_limit),
        "g_ks": g_ks_mat,
        "any_failed": any_failed,
        "grad_npv_u": grad_npv_mat,
        "J_ks_u": J_ks_tensor,
    }


def _resolve_opt_indices(
    ensemble: GeologicalEnsemble,
    indices: Optional[Sequence[int]],
) -> List[int]:
    if indices is not None:
        return [int(i) for i in indices]
    if ensemble.train_indices is not None and len(ensemble.train_indices) > 0:
        return [int(i) for i in ensemble.train_indices]
    return list(range(len(ensemble.members)))


def _resolve_early_steps(
    ensemble: GeologicalEnsemble,
    early_steps: Optional[Sequence[int]],
    early_days: float = 1800.0,
) -> List[int]:
    if early_steps is not None:
        return [int(s) for s in early_steps]
    dts = np.asarray(ensemble.base_setup.schedule.step.val, dtype=np.float64).ravel()
    t_days = np.cumsum(dts) / day
    return [int(i) for i in np.flatnonzero(t_days <= float(early_days) + 1e-6)]


def make_ensemble_adjoint_ks_eval(
    ensemble: GeologicalEnsemble,
    spec: InjectorRateControlSpec,
    *,
    indices: Optional[Sequence[int]] = None,
    econ: Optional[Dict[str, float]] = None,
    alpha: float = 0.15,
    risk_aversion: float = 0.5,
    tau_npv: float = 1e5,
    wct_limit: float = 0.85,
    early_steps: Optional[Sequence[int]] = None,
    wct_risk_mode: str = "ks_worst",
    wct_alpha: float = 0.15,
    tau_wct: float = 5e-3,
    ks_beta_time: float = 150.0,
    ks_beta_ens: float = 150.0,
    smooth_weight: float = 1e-3,
    obj_scale: float = 1e6,
    workers: int = 1,
) -> Callable[[np.ndarray], Dict[str, Any]]:
    """Build evaluation callable for ``solve_ks_slsqp`` using Multi-RHS ensemble adjoints."""
    mode = str(wct_risk_mode).lower()
    if mode not in ("ks_worst", "cvar", "mean"):
        raise ValueError(
            f"Unsupported wct_risk_mode {wct_risk_mode!r}; expected 'ks_worst', 'cvar', or 'mean'."
        )

    use_idx = _resolve_opt_indices(ensemble, indices)
    early_use = _resolve_early_steps(ensemble, early_steps)
    use_econ = dict(_DEFAULT_ECON)
    if econ:
        use_econ.update(econ)

    if mode == "ks_worst":
        early_set = set(early_use)
        early_periods = sorted(set(int(spec.step_to_ctrl[s]) for s in early_use))
        ks_groups: List[List[int]] = [
            [int(s) for s in spec.period_step_indices(p) if int(s) in early_set]
            for p in early_periods
        ]
        ks_groups = [g for g in ks_groups if len(g) > 0]
    else:
        ks_groups = [early_use] if early_use else []

    n_ks = len(ks_groups)
    obj_sc = float(obj_scale)

    def _eval_ks(u: np.ndarray) -> Dict[str, Any]:
        u_c = np.clip(np.asarray(u, dtype=np.float64).ravel(), 0.0, 1.0)
        res = evaluate_ensemble(
            ensemble,
            spec,
            u_c,
            indices=use_idx,
            econ=use_econ,
            wct_limit=float(wct_limit),
            early_steps=early_use,
            compute_grad_npv=True,
            ks_beta=float(ks_beta_time),
            ks_period_groups=ks_groups if n_ks > 0 else None,
            workers=workers,
        )
        if res["any_failed"]:
            return {
                "obj": -1e12,
                "grad_obj": np.zeros(spec.dim, dtype=np.float64),
                "g_ks": np.ones(max(n_ks, 1), dtype=np.float64),
                "J_ks": np.zeros((max(n_ks, 1), spec.dim), dtype=np.float64),
                "c_true": np.ones(max(len(early_use), 1), dtype=np.float64),
                "max_true_viol": 1.0,
                "risk_npv": -1e12,
                "mean_npv": -1e12,
                "cvar_npv": -1e12,
                "failed": True,
            }

        weights = res["weights"]
        npv_disc = res["npv_disc"]
        grad_npv_u = res["grad_npv_u"]

        risk_npv, w_npv, npv_info = mean_cvar_value_and_weights(
            npv_disc,
            alpha=float(alpha),
            risk_aversion=float(risk_aversion),
            tau=float(tau_npv),
            weights=weights,
            tail="lower",
        )
        sm_val, sm_grad = temporal_smoothness_penalty(
            u_c.reshape(spec.n_ctrl, spec.n_inj), weight=float(smooth_weight)
        )
        obj = float(risk_npv - sm_val * obj_sc)
        grad_obj = np.einsum("r,rd->d", w_npv, grad_npv_u) - sm_grad.ravel() * obj_sc

        if n_ks == 0:
            g_ks = np.empty(0, dtype=np.float64)
            J_ks = np.empty((0, spec.dim), dtype=np.float64)
            c_true = np.empty(0, dtype=np.float64)
            max_true_viol = -float(wct_limit)
        elif mode == "ks_worst":
            g_ks_mat = res["g_ks"]
            J_ks_u = res["J_ks_u"]
            g_ks = np.zeros(n_ks, dtype=np.float64)
            J_ks = np.zeros((n_ks, spec.dim), dtype=np.float64)
            for k in range(n_ks):
                g_ks[k] = ks_aggregate(g_ks_mat[:, k], beta=float(ks_beta_ens))
                w_ens_k = ks_weights(g_ks_mat[:, k], beta=float(ks_beta_ens))
                J_ks[k] = np.einsum("r,rd->d", w_ens_k, J_ks_u[:, k, :])
            c_true = np.concatenate(
                [np.asarray(m["c_early"], dtype=np.float64) for m in res["members"]]
            )
            max_true_viol = float(np.max(c_true))
        elif mode == "cvar":
            c_max_smooth = res["g_ks"][:, 0]
            J_ks_u = res["J_ks_u"]
            g_ks_val, w_wct, _ = smooth_cvar_upper(
                c_max_smooth,
                alpha=float(wct_alpha),
                tau=float(tau_wct),
                weights=weights,
            )
            g_ks = np.array([g_ks_val], dtype=np.float64)
            J_ks = np.einsum("r,rd->d", w_wct, J_ks_u[:, 0, :])[None, :]
            c_true_val, _, _ = cvar_upper(
                res["wct_viol"], alpha=float(wct_alpha), weights=weights
            )
            c_true = np.array([c_true_val], dtype=np.float64)
            max_true_viol = float(c_true_val)
        else:
            c_max_smooth = res["g_ks"][:, 0]
            J_ks_u = res["J_ks_u"]
            g_ks = np.array([float(np.sum(weights * c_max_smooth))], dtype=np.float64)
            J_ks = np.einsum("r,rd->d", weights, J_ks_u[:, 0, :])[None, :]
            c_true_val = float(np.sum(weights * res["wct_viol"]))
            c_true = np.array([c_true_val], dtype=np.float64)
            max_true_viol = float(c_true_val)

        return {
            "obj": obj,
            "grad_obj": grad_obj,
            "g_ks": g_ks,
            "J_ks": J_ks,
            "c_true": c_true,
            "max_true_viol": max_true_viol,
            "risk_npv": float(risk_npv),
            "mean_npv": float(npv_info["mean"]),
            "cvar_npv": float(npv_info["cvar"]),
            "failed": False,
        }

    return _eval_ks


def make_ensemble_adjoint_alm_eval(
    ensemble: GeologicalEnsemble,
    spec: InjectorRateControlSpec,
    *,
    indices: Optional[Sequence[int]] = None,
    econ: Optional[Dict[str, float]] = None,
    alpha: float = 0.15,
    risk_aversion: float = 0.5,
    tau_npv: float = 1e5,
    wct_limit: float = 0.85,
    early_steps: Optional[Sequence[int]] = None,
    wct_risk_mode: str = "all_steps",
    wct_alpha: float = 0.15,
    tau_wct: float = 5e-3,
    ks_beta_time: float = 150.0,
    smooth_weight: float = 1e-3,
    obj_scale: float = 1e6,
    workers: int = 1,
) -> Callable[[np.ndarray, np.ndarray, float], Dict[str, Any]]:
    """Build evaluation callable for ``solve_alm_projected_lbfgs`` with 1 scalar adjoint per member."""
    mode = str(wct_risk_mode).lower()
    if mode not in ("all_steps", "per_realization", "cvar"):
        raise ValueError(
            f"Unsupported wct_risk_mode {wct_risk_mode!r}; expected 'all_steps', 'per_realization', or 'cvar'."
        )

    use_idx = _resolve_opt_indices(ensemble, indices)
    early_use = _resolve_early_steps(ensemble, early_steps)
    use_econ = dict(_DEFAULT_ECON)
    if econ:
        use_econ.update(econ)

    sub_members = ensemble.select_subset(use_idx)
    R = len(sub_members)
    M = len(early_use)
    obj_sc = float(obj_scale)

    def _eval_alm(u: np.ndarray, mu: np.ndarray, rho: float) -> Dict[str, Any]:
        u_c = np.clip(np.asarray(u, dtype=np.float64).ravel(), 0.0, 1.0)
        mu_arr = np.asarray(mu, dtype=np.float64).ravel()
        rho_f = float(rho)

        fwd_res = evaluate_ensemble(
            ensemble,
            spec,
            u_c,
            indices=use_idx,
            econ=use_econ,
            wct_limit=float(wct_limit),
            early_steps=early_use,
            compute_grad_npv=False,
            ks_period_groups=None,
            workers=workers,
        )
        if fwd_res["any_failed"]:
            m_con = R * M if mode == "all_steps" else (R if mode == "per_realization" else 1)
            return {
                "L_val": 1e6,
                "L_grad": np.zeros(spec.dim, dtype=np.float64),
                "obj": -1e12,
                "risk_npv": -1e12,
                "mean_npv": -1e12,
                "cvar_npv": -1e12,
                "c_vec": np.ones(max(m_con, 1), dtype=np.float64),
                "max_viol": 1.0,
                "failed": True,
            }

        weights = fwd_res["weights"]
        risk_npv, w_npv, npv_info = mean_cvar_value_and_weights(
            fwd_res["npv_disc"],
            alpha=float(alpha),
            risk_aversion=float(risk_aversion),
            tau=float(tau_npv),
            weights=weights,
            tail="lower",
        )
        sm_val, sm_grad = temporal_smoothness_penalty(
            u_c.reshape(spec.n_ctrl, spec.n_inj), weight=float(smooth_weight)
        )

        step_coeffs: List[Dict[int, float]] = [{} for _ in range(R)]
        if M == 0:
            c_vec = np.empty(0, dtype=np.float64)
            eff = np.empty(0, dtype=np.float64)
        elif mode == "all_steps":
            c_vec = np.concatenate(
                [np.asarray(m["c_early"], dtype=np.float64) for m in fwd_res["members"]]
            )
            eff = np.maximum(0.0, mu_arr + rho_f * c_vec)
            for r in range(R):
                eff_r = eff[r * M : (r + 1) * M]
                step_coeffs[r] = {
                    int(s): float(eff_r[idx])
                    for idx, s in enumerate(early_use)
                    if eff_r[idx] != 0.0
                }
        elif mode == "per_realization":
            c_vec = np.array(
                [
                    ks_aggregate(m["c_early"], beta=float(ks_beta_time))
                    for m in fwd_res["members"]
                ],
                dtype=np.float64,
            )
            eff = np.maximum(0.0, mu_arr + rho_f * c_vec)
            for r in range(R):
                if eff[r] > 0.0:
                    w_ks_r = ks_weights(
                        fwd_res["members"][r]["c_early"], beta=float(ks_beta_time)
                    )
                    step_coeffs[r] = {
                        int(s): float(eff[r] * w_ks_r[idx])
                        for idx, s in enumerate(early_use)
                        if w_ks_r[idx] != 0.0
                    }
        else:
            c_ks_r = np.array(
                [
                    ks_aggregate(m["c_early"], beta=float(ks_beta_time))
                    for m in fwd_res["members"]
                ],
                dtype=np.float64,
            )
            c_cvar, w_wct, _ = smooth_cvar_upper(
                c_ks_r,
                alpha=float(wct_alpha),
                tau=float(tau_wct),
                weights=weights,
            )
            c_vec = np.array([c_cvar], dtype=np.float64)
            eff = np.maximum(0.0, mu_arr + rho_f * c_vec)
            eff0 = float(eff[0])
            if eff0 > 0.0:
                for r in range(R):
                    coeff_r = eff0 * float(w_wct[r])
                    if coeff_r > 0.0:
                        w_ks_r = ks_weights(
                            fwd_res["members"][r]["c_early"], beta=float(ks_beta_time)
                        )
                        step_coeffs[r] = {
                            int(s): float(coeff_r * w_ks_r[idx])
                            for idx, s in enumerate(early_use)
                            if w_ks_r[idx] != 0.0
                        }

        def _adj_one(r_idx: int) -> Dict[str, Any]:
            return evaluate_ensemble_member(
                sub_members[r_idx],
                ensemble.base_setup,
                spec,
                u_c,
                econ=use_econ,
                wct_limit=float(wct_limit),
                early_steps=early_use,
                scalar_npv_weight=float(w_npv[r_idx]),
                scalar_step_wct_weights=step_coeffs[r_idx],
                obj_scale=obj_sc,
            )

        if int(workers) > 1 and R > 1:
            with _single_thread_blas():
                with ThreadPoolExecutor(max_workers=min(int(workers), R)) as ex:
                    adj_results = list(ex.map(_adj_one, range(R)))
        else:
            adj_results = [_adj_one(r_idx) for r_idx in range(R)]

        adj_failed = bool(any(bool(a["failed"]) for a in adj_results))
        if adj_failed:
            return {
                "L_val": 1e6,
                "L_grad": np.zeros(spec.dim, dtype=np.float64),
                "obj": -1e12,
                "risk_npv": -1e12,
                "mean_npv": -1e12,
                "cvar_npv": -1e12,
                "c_vec": c_vec,
                "max_viol": 1.0,
                "failed": True,
            }

        L_grad = (
            np.sum(
                [np.asarray(a["grad_scalar_u"], dtype=np.float64) for a in adj_results],
                axis=0,
            )
            + sm_grad.ravel()
        )
        pen_term = (
            (0.5 / rho_f) * float(np.sum(eff * eff - mu_arr * mu_arr))
            if eff.size > 0
            else 0.0
        )
        L_val = float(-risk_npv / obj_sc + sm_val + pen_term)
        obj = float(risk_npv - sm_val * obj_sc)

        return {
            "L_val": L_val,
            "L_grad": L_grad,
            "obj": obj,
            "risk_npv": float(risk_npv),
            "mean_npv": float(npv_info["mean"]),
            "cvar_npv": float(npv_info["cvar"]),
            "c_vec": c_vec,
            "max_viol": float(np.max(c_vec)) if c_vec.size > 0 else -float(wct_limit),
            "failed": False,
        }

    return _eval_alm


def build_real_3d_gpsnet_ensemble(
    deck_path: Path,
    base_setup: SimulationSetup,
    gpsnet: Any,
    perm_inc_paths: Sequence[Path],
    *,
    n_train: int = 4,
    n_test: int = 4,
    seed: int = 123,
    corridor_radius_m: float = 40.0,
    n_bins: int = 8,
    allow_fallback: bool = False,
) -> GeologicalEnsemble:
    """Build a 3D-rock-grounded GPSNet ensemble for an arbitrary deck & ``DeadEndFreeGPSNet`` topology.

    When ``perm_inc_paths`` is empty, raises ``FileNotFoundError`` unless
    ``allow_fallback=True`` (explicit opt-in to perturbed fallback).
    """
    sorted_perms = sorted([Path(p) for p in perm_inc_paths], key=_natural_perm_key)
    if len(sorted_perms) == 0:
        if not allow_fallback:
            raise FileNotFoundError(
                "No PERM*.INC realization files found and allow_fallback=False."
            )
        return build_perturbed_gpsnet_ensemble(
            base_setup,
            gpsnet,
            n_members=max(int(n_train) + int(n_test), 4),
            n_train=int(n_train),
            n_test=int(n_test),
            seed=int(seed),
        )

    R = len(sorted_perms)
    if int(n_train) < 1 or int(n_test) < 0 or (int(n_train) + int(n_test)) > R:
        raise ValueError(
            "Invalid split sizes n_train={}, n_test={} for R={}.".format(n_train, n_test, R)
        )

    edges_arr = np.asarray(gpsnet.graph.end_nodes, dtype=np.intp)
    desc = compute_egg_3d_corridor_descriptors(
        Path(deck_path),
        sorted_perms,
        edges=edges_arr,
        corridor_radius_m=float(corridor_radius_m),
        n_bins=int(n_bins),
    )

    ce, cix = gpsnet.get_mapping("cells")
    fe, fix = gpsnet.get_mapping("faces")
    setup_nom = base_setup.copy()
    p_pv = add_parameter(
        None, setup_nom, name="porevolume", scaling="linear",
        lumping=ce, subset=cix, relative_limits=(0.01, 5.0),
    )[0]
    p_wi = add_parameter(
        None, setup_nom, name="conntrans", scaling="log", relative_limits=(0.001, 20.0),
    )[0]
    p_t = add_parameter(
        None, setup_nom, name="transmissibility", scaling="log",
        lumping=fe, subset=fix, relative_limits=(0.001, 100.0),
    )[0]

    pv_nom = p_pv.get_parameter(setup_nom).copy()
    wi_nom = p_wi.get_parameter(setup_nom).copy()
    t_nom = p_t.get_parameter(setup_nom).copy()
    pv_lo, pv_hi = _expand_box_lims(p_pv.box_lims, p_pv.n_param)
    wi_lo, wi_hi = _expand_box_lims(p_wi.box_lims, p_wi.n_param)
    t_lo, t_hi = _expand_box_lims(p_t.box_lims, p_t.n_param)

    pv_base_full = np.asarray(setup_nom.model.operators.pv, dtype=np.float64).copy()
    T_base_full = np.asarray(setup_nom.model.operators.T, dtype=np.float64).copy()
    wells_base = setup_nom.schedule.control[0].W or []
    wi_sizes = np.array([int(w.cells.size) for w in wells_base], dtype=np.intp)
    nw = len(wells_base)
    n_edges = int(edges_arr.shape[0])

    WI_3d = desc["WI"]
    WI_nom = desc["WI_nom"]
    K_harm = desc["K_harm"]
    K_harm_nom = desc["K_harm_nom"]
    eta_sweep = desc["eta_sweep"]
    eta_sweep_nom = desc["eta_sweep_nom"]
    counts_nom = desc["corridor_cell_counts"]

    members: List[RealizationMember] = []
    for r in range(R):
        alpha_wi = np.where(WI_nom > 0.0, WI_3d[r] / np.maximum(WI_nom, 1e-30), 1.0)
        wi_r = np.clip(wi_nom * alpha_wi, wi_lo, wi_hi)

        alpha_t = np.ones(n_edges, dtype=np.float64)
        alpha_pv = np.ones(n_edges, dtype=np.float64)
        for e in range(n_edges):
            if counts_nom[e] > 0 and K_harm_nom[e] > 0.0 and K_harm[r, e] > 0.0:
                alpha_t[e] = K_harm[r, e] / K_harm_nom[e]
                alpha_pv[e] = eta_sweep[r, e] / max(eta_sweep_nom[e], 1e-30)

        t_edge_r = np.clip(t_nom * alpha_t, t_lo, t_hi)
        pv_edge_r = np.clip(pv_nom * alpha_pv, pv_lo, pv_hi)

        pv_full = pv_base_full.copy()
        pv_full[cix] = pv_edge_r[ce]
        T_full = T_base_full.copy()
        T_full[fix] = t_edge_r[fe]
        wi_list = [np.full(int(wi_sizes[k]), float(wi_r[k]), dtype=np.float64) for k in range(nw)]

        members.append(
            RealizationMember(
                realization_id=str(desc["realization_ids"][r]),
                index=r,
                weight=1.0 / float(R),
                pv=pv_full,
                T=T_full,
                WI=wi_list,
                perm_inc_path=str(desc["perm_inc_paths"][r]),
                metadata={
                    "wi_scale_mean": float(np.mean(wi_r / np.maximum(wi_nom, 1e-30))),
                    "t_scale_mean": float(np.mean(t_edge_r / np.maximum(t_nom, 1e-30))),
                    "pv_scale_mean": float(np.mean(pv_edge_r / np.maximum(pv_nom, 1e-30))),
                    "alpha_wi": alpha_wi,
                    "alpha_t": alpha_t,
                    "alpha_pv": alpha_pv,
                },
            )
        )

    train_idx, test_idx, _ = _stratified_train_test_split(
        setup_nom,
        members,
        n_train=int(n_train),
        n_test=int(n_test),
        seed=int(seed),
        workers=1,
    )
    return GeologicalEnsemble(
        base_setup=setup_nom,
        members=members,
        train_indices=train_idx,
        test_indices=test_idx,
        source="real_3d_gpsnet",
        metadata={"from_cache": False, "n_perm_files": R},
    )


__all__ = [
    "EGG_15_EDGES",
    "RealizationMember",
    "GeologicalEnsemble",
    "compute_egg_3d_corridor_descriptors",
    "build_egg_3d_gpsnet_ensemble",
    "build_real_3d_gpsnet_ensemble",
    "build_perturbed_gpsnet_ensemble",
    "calibrate_gpsnet_member_to_3d",
    "select_representative_realizations",
    "evaluate_ensemble_member",
    "evaluate_ensemble",
    "make_ensemble_adjoint_ks_eval",
    "make_ensemble_adjoint_alm_eval",
]
