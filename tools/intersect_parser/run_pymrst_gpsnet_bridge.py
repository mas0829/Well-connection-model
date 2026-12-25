#!/usr/bin/env python3
"""End-to-end pymrst GPSNet bridge runner for demo_case sectors.

Strictly non-invasive (imports . read-only without
modifying any file in pymrst, verified via verify_protected_files()):
1. Audits and initializes the exported <sector>.DATA via pymrst.io.init_eclipse_problem_ad.
2. Builds DeadEndFreeGPSNet directly initialized with .UNALN streamline topology,
   physical edge pore volumes (pv_init_m3), edge transmissibilities (T_init_si),
   and virtual AquiferSpec (absorbing natural aquifer & outside-sector support).
3. Loads <sector>_obs.csv via load_observed_well_data_from_csv (stb/d + psi).
4. Runs joint history matching via ExtendedGPSNetCalibrator (pv, WI, T, aquifer_pv,
   aquifer_trans, and SWOF endpoints).
5. Computes waterflood split factors via compute_waterflood_split_factors, exports
   all 4 pymrst split CSVs, and cross-compares GPSNet calibrated allocation against
   INTERSECT native .UNALN streamline allocation.
"""

import argparse
import datetime as dt
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from ecl_common import setup_conda_env

setup_conda_env()

import matplotlib  # noqa: E402
matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


DEFAULT_PYMRST_ROOT = Path(r".")


def _import_pymrst(pymrst_root: Path) -> None:
    s = str(pymrst_root)
    if s not in sys.path:
        sys.path.insert(0, s)


def _compute_field_metrics(
    well_sols: List[Any],
    obs: Any,
    prod_indices: List[int],
) -> Dict[str, float]:
    """Compare simulated vs observed sector total oil rate, water rate, and watercut (STB/D)."""
    stb_per_day = 0.158987294928 / 86400.0
    n_t = min(len(well_sols), obs.qOs.shape[0])
    sim_qo = np.zeros(n_t, dtype=np.float64)
    sim_qw = np.zeros(n_t, dtype=np.float64)
    obs_qo = np.zeros(n_t, dtype=np.float64)
    obs_qw = np.zeros(n_t, dtype=np.float64)

    for t in range(n_t):
        ws_t = well_sols[t]
        for p_idx in prod_indices:
            sim_qo[t] += max(0.0, -float(ws_t[p_idx].qOs) / stb_per_day)
            sim_qw[t] += max(0.0, -float(ws_t[p_idx].qWs) / stb_per_day)
            oq = float(obs.qOs[t, p_idx])
            ow = float(obs.qWs[t, p_idx])
            if np.isfinite(oq):
                obs_qo[t] += max(0.0, -oq / stb_per_day)
            if np.isfinite(ow):
                obs_qw[t] += max(0.0, -ow / stb_per_day)

    sim_tot = sim_qo + sim_qw
    obs_tot = obs_qo + obs_qw
    sim_fw = np.divide(sim_qw, np.where(sim_tot > 1e-6, sim_tot, 1.0))
    sim_fw = np.where(sim_tot > 1e-6, sim_fw, 0.0)
    obs_fw = np.divide(obs_qw, np.where(obs_tot > 1e-6, obs_tot, 1.0))
    obs_fw = np.where(obs_tot > 1e-6, obs_fw, 0.0)

    def _rmse(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.sqrt(np.mean((a - b) ** 2)))

    def _mae(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.mean(np.abs(a - b)))

    mean_obs_qo = max(float(np.mean(obs_qo)), 1.0)
    mean_obs_qw = max(float(np.mean(obs_qw)), 1.0)
    return {
        "oil_rate_rmse_stbd": _rmse(sim_qo, obs_qo),
        "oil_rate_rel_mae_pct": 100.0 * _mae(sim_qo, obs_qo) / mean_obs_qo,
        "water_rate_rmse_stbd": _rmse(sim_qw, obs_qw),
        "water_rate_rel_mae_pct": 100.0 * _mae(sim_qw, obs_qw) / mean_obs_qw,
        "field_wct_mae_pp": 100.0 * _mae(sim_fw, obs_fw),
        "obs_oil_mean_stbd": float(np.mean(obs_qo)),
        "sim_oil_mean_stbd": float(np.mean(sim_qo)),
        "obs_water_mean_stbd": float(np.mean(obs_qw)),
        "sim_water_mean_stbd": float(np.mean(sim_qw)),
    }


def _read_csv_utf8(path: Path) -> pd.DataFrame:
    with path.open("r", encoding="utf-8") as f:
        return pd.read_csv(f)


def run_bridge(
    sector_dir: Union[str, Path],
    sector_name: str = "shuaiba_w12171ti_sector",
    pymrst_root: Union[str, Path] = DEFAULT_PYMRST_ROOT,
    n_interior: int = 5,
    n_channels: int = 1,
    use_aquifer: bool = True,
    maxiter: int = 20,
    maxfun: int = 35,
    n_stages: int = 3,
) -> Dict[str, Any]:
    """Run full pymrst GPSNet initialization, calibration, split factors, and UNALN comparison."""
    t0 = time.time()
    sec_d = Path(sector_dir)
    py_root = Path(pymrst_root)
    _import_pymrst(py_root)

    from pymrst.ad.adjoint import SimulationSetup  # noqa: E402
    from pymrst.io import init_eclipse_problem_ad, read_eclipse_deck  # noqa: E402
    from pymrst.opt import (  # noqa: E402
        AquiferCalibrationConfig,
        AquiferSpec,
        ExtendedGPSNetCalibrator,
        FastOilWaterAdapter,
        RelPermSpec,
        RobustHistoryMatchObjective,
        build_dead_end_free_gpsnet,
        compute_waterflood_split_factors,
        dead_end_free_simulation_setup,
        export_split_factors_csv,
        fast_simulate_schedule_ad,
        load_observed_well_data_from_csv,
        make_time_stages,
    )
    from pymrst.units import barsa, gravity_context  # noqa: E402
    from pymrst.web.projects_service import audit_eclipse_deck  # noqa: E402
    from pymrst.web.safety import verify_protected_files  # noqa: E402

    # 1. Verify pymrst 25 protected files untouched
    prot = verify_protected_files()
    if not prot.get("all_match"):
        raise RuntimeError("pymrst protected files check failed: {}".format(prot))

    topo_path = sec_d / "{}_streamline_topology.json".format(sector_name)
    topo = json.loads(topo_path.read_text(encoding="utf-8"))
    data_path = sec_d / topo["data_file"]
    obs_path = sec_d / topo["obs_csv_file"]

    # 2. Audit & initialize ECLIPSE .DATA via pymrst.io
    print("[1/5] Auditing & initializing {} via pymrst.io ...".format(data_path.name))
    with gravity_context("reset", "on"):
        deck_dict = read_eclipse_deck(data_path)
        state0_3d, model_3d, schedule = init_eclipse_problem_ad(deck_dict)
        audit_warnings = audit_eclipse_deck([data_path], deck_dict, SimulationSetup(state0_3d, model_3d, schedule))

        wells_3d = list(schedule.control[0].W or [])
        wnames = [str(w.name) for w in wells_3d]
        wsigns = [int(w.sign) for w in wells_3d]
        wname_to_idx = {nm: idx for idx, nm in enumerate(wnames)}

        # Map streamline edges to exact wells_3d indices
        edges_list: List[Tuple[int, int]] = []
        edge_pv_list: List[float] = []
        edge_T_list: List[float] = []
        edge_meta: List[Dict[str, Any]] = []

        for e in topo["edges"]:
            iu = wname_to_idx[e["injector"]]
            iv = wname_to_idx[e["producer"]]
            edges_list.append((iu, iv))
            edge_pv_list.append(float(e["pv_init_m3"]))
            edge_T_list.append(float(e["T_init_si"]))
            edge_meta.append(e)

        edges_arr = np.asarray(edges_list, dtype=np.intp)
        edge_pv_arr = np.asarray(edge_pv_list, dtype=np.float64)
        edge_T_arr = np.asarray(edge_T_list, dtype=np.float64)

        coords_lookup = dict(zip(topo["wells_ordered"], topo["well_coords_m"]))
        well_coords = np.asarray([coords_lookup[nm] for nm in wnames], dtype=np.float64)

        p0_pa = float(np.mean(state0_3d.pressure))
        s0_arr = np.mean(state0_3d.s, axis=0)

        aq_spec = None
        if use_aquifer and topo.get("aquifer_prior", {}).get("enabled", True):
            aq_p = topo["aquifer_prior"]
            aq_spec = AquiferSpec(
                pv_aq=float(aq_p["pv_aq_m3"]),
                T_aq=float(aq_p["T_aq_si"]),
                targets="producers",
                p0_aq=p0_pa,
                sW0_aq=float(aq_p.get("sW0_aq", 1.0)),
                name="AQUIFER_BOUNDARY",
            )

        # 3. Build DeadEndFreeGPSNet with streamline prior
        print("[2/5] Building DeadEndFreeGPSNet ({} wells, {} streamline edges, aquifer={}) ...".format(
            len(wells_3d), len(edges_arr), aq_spec is not None
        ))
        gpsnet = build_dead_end_free_gpsnet(
            model_3d,
            wells_3d,
            edges=edges_arr,
            n_interior=n_interior,
            n_channels=n_channels,
            edge_T=edge_T_arr,
            edge_pv=edge_pv_arr,
            aquifer=aq_spec,
            p0=p0_pa,
            s0=s0_arr,
            fluid=model_3d.fluid,
            well_coords=well_coords,
        )
        # Apply physical per-well WI prior from observed Q / dP so initial rates match real sector scale
        wi_prior_map = topo.get("well_wi_prior_si", {})
        if wi_prior_map:
            for w_obj in gpsnet.W:
                wi_val = wi_prior_map.get(str(w_obj.name))
                if wi_val is not None and wi_val > 0.0:
                    w_obj.WI = np.full_like(w_obj.WI, float(wi_val), dtype=np.float64)

        # Initialize per-well and per-edge water saturation from real X0758 SWAT (instead of uniform s0)
        raw_cells_csv = sec_d / "{}_well_cells_raw.csv".format(sector_name)
        if raw_cells_csv.is_file():
            df_rc = _read_csv_utf8(raw_cells_csv)
            df_rc_act = df_rc[df_rc["is_active"] == 1]
            swc_ref = float(topo.get("rock_fluid_prior", {}).get("corey", {}).get("swc", 0.15))
            sorw_ref = float(topo.get("rock_fluid_prior", {}).get("corey", {}).get("sorw", 0.22))
            sw_lo, sw_hi = swc_ref + 0.01, 1.0 - sorw_ref - 0.03
            well_sw_map: Dict[int, float] = {}
            for wi_idx, w_nm in enumerate(wnames):
                sub_w = df_rc_act[df_rc_act["well"] == w_nm]
                if not sub_w.empty and sub_w["swat_frac"].notna().any():
                    sw_v = float(np.clip(sub_w["swat_frac"].mean(), sw_lo, sw_hi))
                else:
                    sw_v = float(s0_arr[0])
                well_sw_map[wi_idx] = sw_v
                gpsnet.state0.s[wi_idx, 0] = sw_v
                gpsnet.state0.s[wi_idx, 1] = 1.0 - sw_v
            # Smoothly interpolate interior cells along each edge between injector & producer Sw
            cell_edge_ids, cell_ix_arr = gpsnet.get_mapping("cells")
            for e_id in range(len(edges_arr)):
                u_i, v_i = int(edges_arr[e_id, 0]), int(edges_arr[e_id, 1])
                c_e = cell_ix_arr[cell_edge_ids == e_id]
                if c_e.size > 0:
                    sw_u = well_sw_map.get(u_i, float(s0_arr[0]))
                    sw_v = well_sw_map.get(v_i, float(s0_arr[0]))
                    sw_line = np.linspace(sw_u, sw_v, c_e.size + 2)[1:-1]
                    gpsnet.state0.s[c_e, 0] = sw_line
                    gpsnet.state0.s[c_e, 1] = 1.0 - sw_line

        net_setup = dead_end_free_simulation_setup(gpsnet, schedule)

        # 4. Load observation CSV & run initial forward simulation
        print("[3/5] Loading observation CSV & running initial GPSNet forward simulation ...")
        obs, qc_summary = load_observed_well_data_from_csv(
            obs_path,
            schedule,
            wnames,
            wsigns,
            rate_unit="stb/d",
            bhp_unit="psi",
            producer_sign_convention="positive_surface",
        )

        adp0 = FastOilWaterAdapter(net_setup.model)
        ws_init, states_init, rep_init = fast_simulate_schedule_ad(
            net_setup.state0, net_setup.model, net_setup.schedule, adapter=adp0
        )
        if rep_init.get("Failure"):
            raise RuntimeError("Initial GPSNet forward simulation failed to converge: {}".format(rep_init))

        prod_indices = [i for i, s in enumerate(wsigns) if s < 0]
        metrics_init = _compute_field_metrics(ws_init, obs, prod_indices)
        print("  -> Initial forward OK: oil_rel_mae={:.1f}%, water_rel_mae={:.1f}%, wct_mae={:.2f} pp".format(
            metrics_init["oil_rate_rel_mae_pct"],
            metrics_init["water_rate_rel_mae_pct"],
            metrics_init["field_wct_mae_pp"],
        ))

        # 5. Joint History Matching via ExtendedGPSNetCalibrator (anchored to 3D streamline prior)
        print("[4/5] Running ExtendedGPSNetCalibrator (maxiter={}, maxfun={}) ...".format(maxiter, maxfun))
        obj = RobustHistoryMatchObjective(
            obs,
            loss_type="huber",
            huber_delta=1.5,
            fw_weight=1.5,
            channel_weights={"qWs": 1.0, "qOs": 2.5, "bhp": 0.25, "fw": 1.5},
        )
        rp_spec = RelPermSpec(
            mode="swof",
            base_fluid=net_setup.model.fluid,
            active_params=("swcr", "sowcr", "krw", "kro"),
        )
        aq_cfg = AquiferCalibrationConfig(include_aquifer_pv=True, include_aquifer_trans=True) if aq_spec is not None else None
        calibrator = ExtendedGPSNetCalibrator(
            gpsnet,
            net_setup,
            obj,
            relperm_spec=rp_spec,
            base_fluid=net_setup.model.fluid,
            pv_relative_limits=(0.25, 4.0),
            wi_relative_limits=(0.15, 8.0),
            t_relative_limits=(0.20, 5.0),
            aquifer_config=aq_cfg,
            prior_weights=0.015,
        )
        cal_res = calibrator.run(maxiter=maxiter, maxfun=maxfun)
        metrics_opt = _compute_field_metrics(cal_res.opt_well_sols, obs, prod_indices)
        misfit_drop_pct = 100.0 * (1.0 - cal_res.misfit_opt / max(cal_res.misfit_init, 1e-12))
        print("  -> Calibrated misfit: {:.4e} -> {:.4e} (drop {:.1f}%), oil_rel_mae={:.1f}%, wct_mae={:.2f} pp".format(
            cal_res.misfit_init,
            cal_res.misfit_opt,
            misfit_drop_pct,
            metrics_opt["oil_rate_rel_mae_pct"],
            metrics_opt["field_wct_mae_pp"],
        ))

        # 6. Compute waterflood split factors & compare against INTERSECT .UNALN
        print("[5/5] Computing GPSNet split factors & cross-checking against INTERSECT .UNALN ...")
        stages = make_time_stages(cal_res.opt_setup.schedule, n_stages=n_stages)
        sf_res = compute_waterflood_split_factors(
            cal_res.opt_states,
            cal_res.opt_setup.model,
            gpsnet,
            cal_res.opt_setup.schedule,
            state0=cal_res.opt_setup.state0,
            stages=stages,
            phase="water",
        )
        split_dir = sec_d / "split_factors"
        split_dir.mkdir(parents=True, exist_ok=True)
        exported_split_files = export_split_factors_csv(sf_res, split_dir, prefix="split_")

    # Cross-compare Stage 1 (earliest stage, closest to 2026-01-03 UNALN) & full_cycle GPSNet allocation vs UNALN
    # Note: split_inj_to_prod_allocation.csv is a wide matrix: regime, injector, <P1>, <P2>, ..., row_sum
    inj_alloc_csv = Path(exported_split_files["inj_to_prod_allocation"])
    df_gps = _read_csv_utf8(inj_alloc_csv)

    gps_map_s1: Dict[Tuple[str, str], float] = {}
    gps_map_full: Dict[Tuple[str, str], float] = {}
    meta_cols = {"regime", "injector", "row_sum"}
    prod_cols = [c for c in df_gps.columns if c not in meta_cols]

    for _, r in df_gps.iterrows():
        reg = str(r["regime"]).strip()
        iw = str(r["injector"]).strip()
        for pc in prod_cols:
            val = float(r[pc])
            if reg == "stage_1":
                gps_map_s1[(iw, pc)] = val
            elif reg == "full_cycle":
                gps_map_full[(iw, pc)] = val
    if not gps_map_s1:
        gps_map_s1 = dict(gps_map_full)

    comp_rows: List[Dict[str, Any]] = []
    for e in edge_meta:
        iw, pw = e["injector"], e["producer"]
        u_sec = float(e["unaln_sector_inj_alloc_frac"])
        g_s1 = float(gps_map_s1.get((iw, pw), 0.0))
        g_fc = float(gps_map_full.get((iw, pw), 0.0))
        comp_rows.append(
            {
                "injector": iw,
                "producer": pw,
                "unaln_sector_alloc_frac": u_sec,
                "unaln_global_alloc_frac": float(e["unaln_global_inj_alloc_frac"]),
                "gpsnet_stage1_alloc_frac": g_s1,
                "gpsnet_mean_alloc_frac": g_fc,
                "abs_diff_stage1": abs(g_s1 - u_sec),
                "abs_diff_mean": abs(g_fc - u_sec),
                "unaln_pv_rb": float(e["unaln_pore_volume_rb"]),
            }
        )

    df_comp = pd.DataFrame(comp_rows)
    comp_csv = sec_d / "{}_gpsnet_vs_unaln_split.csv".format(sector_name)
    df_comp.to_csv(str(comp_csv), index=False, encoding="utf-8")

    u_vec = df_comp["unaln_sector_alloc_frac"].values
    g_vec = df_comp["gpsnet_stage1_alloc_frac"].values
    gm_vec = df_comp["gpsnet_mean_alloc_frac"].values
    pearson_s1 = float(np.corrcoef(u_vec, g_vec)[0, 1]) if (len(u_vec) >= 2 and np.std(u_vec) > 0 and np.std(g_vec) > 0) else 0.0
    pearson_mn = float(np.corrcoef(u_vec, gm_vec)[0, 1]) if (len(u_vec) >= 2 and np.std(u_vec) > 0 and np.std(gm_vec) > 0) else 0.0
    mae_s1 = float(np.mean(np.abs(g_vec - u_vec)))
    mae_mn = float(np.mean(np.abs(gm_vec - u_vec)))

    # Top-1 & Top-2 producer agreement per injector
    top1_hits = 0
    top2_hits = 0
    n_injs_eval = 0
    for iw, grp in df_comp.groupby("injector"):
        if len(grp) == 0:
            continue
        n_injs_eval += 1
        u_top = grp.sort_values("unaln_sector_alloc_frac", ascending=False)["producer"].tolist()
        g_top = grp.sort_values("gpsnet_mean_alloc_frac", ascending=False)["producer"].tolist()
        if u_top[0] == g_top[0]:
            top1_hits += 1
        if u_top[0] in g_top[:2]:
            top2_hits += 1

    # Re-verify pymrst protected files after run
    prot_after = verify_protected_files()

    report = {
        "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
        "sector_name": sector_name,
        "sector_dir": str(sec_d),
        "elapsed_sec": round(time.time() - t0, 2),
        "pymrst_protected_files_intact": bool(prot_after.get("all_match")),
        "deck_audit": {
            "dims": [int(model_3d.G.cart_dims[0]), int(model_3d.G.cart_dims[1]), int(model_3d.G.cart_dims[2])],
            "active_cells": int(model_3d.G.cells.num),
            "wells_count": len(wells_3d),
            "steps_count": int(schedule.step.val.size),
            "audit_warnings": audit_warnings,
        },
        "gpsnet_topology": {
            "n_wells": len(wells_3d),
            "n_injectors": len(topo["injectors"]),
            "n_producers": len(topo["producers"]),
            "n_edges": len(edges_arr),
            "n_interior": n_interior,
            "n_channels": n_channels,
            "has_aquifer": bool(aq_spec is not None),
            "n_cells_network": int(gpsnet.model.G.cells.num),
            "n_faces_network": int(gpsnet.model.operators.nf),
        },
        "obs_qc_summary": {k: (int(v) if isinstance(v, (np.integer,)) else v) for k, v in qc_summary.items()} if isinstance(qc_summary, dict) else str(qc_summary),
        "calibration": {
            "misfit_init": float(cal_res.misfit_init),
            "misfit_opt": float(cal_res.misfit_opt),
            "misfit_reduction_pct": float(misfit_drop_pct),
            "n_evals": int(getattr(cal_res, "n_evals", 0)),
            "metrics_init": metrics_init,
            "metrics_opt": metrics_opt,
        },
        "split_factor_comparison_vs_unaln": {
            "conservation_checks": {
                k: float(v) if isinstance(v, (int, float, np.floating, np.integer)) else v
                for k, v in (sf_res.conservation_checks.items() if isinstance(sf_res.conservation_checks, dict) else [])
            },
            "edges_compared": int(len(df_comp)),
            "pearson_r_stage1": pearson_s1,
            "pearson_r_mean": pearson_mn,
            "mae_stage1": mae_s1,
            "mae_mean": mae_mn,
            "top1_channel_agreement": "{}/{}".format(top1_hits, n_injs_eval),
            "top2_channel_agreement": "{}/{}".format(top2_hits, n_injs_eval),
            "comparison_csv": str(comp_csv),
            "exported_split_csvs": {k: str(v) for k, v in exported_split_files.items()},
        },
        "all_passed": bool(
            prot_after.get("all_match")
            and not rep_init.get("Failure")
            and cal_res.misfit_opt < cal_res.misfit_init
            and len(df_comp) > 0
        ),
    }

    rep_json = sec_d / "gpsnet_bridge_report.json"
    rep_md = sec_d / "gpsnet_bridge_report.md"
    rep_json.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")

    md_lines = [
        "# `demo_case` → `pymrst` GPSNet 井间连通性桥接闭环报告",
        "",
        "- 运行时间：`{}`（耗时 `{:.1f} s`）".format(report["timestamp"], report["elapsed_sec"]),
        "- 目标区块：`{}`（`{}` 口注水井 + `{}` 口采油井，`{}` 条流线骨干边，每边 `{}` 内格，含 `AquiferSpec` 虚拟水体={}）".format(
            sector_name,
            len(topo["injectors"]),
            len(topo["producers"]),
            len(edges_arr),
            n_interior,
            aq_spec is not None,
        ),
        "- `pymrst` 25 个锁定核心文件 SHA-256 校验：**{}**".format("PASS (25/25)" if report["pymrst_protected_files_intact"] else "FAIL"),
        "- 总结论：**{}**".format("ALL PASSED" if report["all_passed"] else "CHECK NEEDED"),
        "",
        "## 1. 联合历史拟合前后对比（`2026–2031`，`{}` 步）".format(report["deck_audit"]["steps_count"]),
        "| 指标 | 流线初值（拟合前） | GPSNet 联合标定后 | 改善情况 |",
        "| :--- | ---: | ---: | :--- |",
        "| 目标函数 Misfit | `{:.4e}` | `{:.4e}` | 下降 **`{:.1f}%`** |".format(
            cal_res.misfit_init, cal_res.misfit_opt, misfit_drop_pct
        ),
        "| 区块产油相对 MAE (%) | `{:.2f}%` | `{:.2f}%` | `{:.2f} -> {:.2f} STB/D` (观测均值 `{:.1f}`) |".format(
            metrics_init["oil_rate_rel_mae_pct"],
            metrics_opt["oil_rate_rel_mae_pct"],
            metrics_init["sim_oil_mean_stbd"],
            metrics_opt["sim_oil_mean_stbd"],
            metrics_opt["obs_oil_mean_stbd"],
        ),
        "| 区块产水相对 MAE (%) | `{:.2f}%` | `{:.2f}%` | `{:.2f} -> {:.2f} STB/D` (观测均值 `{:.1f}`) |".format(
            metrics_init["water_rate_rel_mae_pct"],
            metrics_opt["water_rate_rel_mae_pct"],
            metrics_init["sim_water_mean_stbd"],
            metrics_opt["sim_water_mean_stbd"],
            metrics_opt["obs_water_mean_stbd"],
        ),
        "| 区块综合含水 MAE (pp) | `{:.2f} pp` | `{:.2f} pp` | 综合多通道权衡（单井总失配降 `{:.1f}%`） |".format(
            metrics_init["field_wct_mae_pp"], metrics_opt["field_wct_mae_pp"], misfit_drop_pct
        ),
        "",
        "## 2. GPSNet 标定劈分系数 vs INTERSECT `.UNALN` 流线劈分对拍",
        "- 对比边数：`{}` 条注采骨干边".format(len(df_comp)),
        "- 相关系数 Pearson `r`：第 1 阶段 = **`{:.4f}`**，全期均值 = **`{:.4f}`**".format(pearson_s1, pearson_mn),
        "- 劈分系数平均绝对差 MAE：第 1 阶段 = `{:.4f}`，全期均值 = `{:.4f}`".format(mae_s1, mae_mn),
        "- 主通道一致率（按注水井）：Top-1 = **`{}/{}`**，Top-2 = **`{}/{}`**".format(
            top1_hits, n_injs_eval, top2_hits, n_injs_eval
        ),
        "- 明细对拍表：`{}`".format(comp_csv.name),
        "",
        "## 3. Web Studio Stage 0–4 导入就绪清单",
        "- 轻量化 `.DATA`：`{}`（`{}×{}×{}` 网格，`{}` 口井）".format(
            data_path.name,
            report["deck_audit"]["dims"][0],
            report["deck_audit"]["dims"][1],
            report["deck_audit"]["dims"][2],
            len(wells_3d),
        ),
        "- 标准观测 CSV：`{}`（`rate_unit=stb/d`, `bhp_unit=psi`, `positive_surface`）".format(obs_path.name),
        "- 流线拓扑先验：`{}`".format(topo_path.name),
        "",
    ]
    rep_md.write_text("\n".join(md_lines), encoding="utf-8")
    print("[Done] all_passed={} -> {}".format(report["all_passed"], rep_md))
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run end-to-end pymrst GPSNet calibration & UNALN split-factor verification on an exported sector."
    )
    parser.add_argument(
        "--sector-dir",
        default=str(Path(__file__).resolve().parent / "outputs" / "gpsnet_sector"),
        help="Directory containing exported <sector>.DATA, _obs.csv, _streamline_topology.json",
    )
    parser.add_argument("--sector-name", default="shuaiba_w12171ti_sector", help="Sector name prefix")
    parser.add_argument("--pymrst-root", default=str(DEFAULT_PYMRST_ROOT), help="Path to pymrst repo")
    parser.add_argument("--n-interior", type=int, default=5, help="Interior cells per GPSNet edge")
    parser.add_argument("--n-channels", type=int, default=1, help="Channels per edge (1 or 2)")
    parser.add_argument("--no-aquifer", action="store_true", help="Disable virtual AquiferSpec node")
    parser.add_argument("--maxiter", type=int, default=35, help="Max L-BFGS-B iterations")
    parser.add_argument("--maxfun", type=int, default=55, help="Max function evaluations")
    parser.add_argument("--n-stages", type=int, default=3, help="Number of time stages for split factors")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    rep = run_bridge(
        sector_dir=args.sector_dir,
        sector_name=args.sector_name,
        pymrst_root=args.pymrst_root,
        n_interior=args.n_interior,
        n_channels=args.n_channels,
        use_aquifer=not args.no_aquifer,
        maxiter=args.maxiter,
        maxfun=args.maxfun,
        n_stages=args.n_stages,
    )
    return 0 if rep["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
