#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Four Whitelist 3D Measure Patch Templates for Phase 2/3 Sector .DATA Decks (P0-1 Upgraded).

Manages TWO tagged whitelist slots cleanly:
1. `include/MEASURE_PATCH.INC` (`-- BEGIN_SIM_MCP_PATCH:measure_ops`):
   Static/initial completions (`COMPDAT`, `WELSPECS`, cell-level `WELOPEN`) and future-month
   `target_month` (`YYYY-MM`) scheduled actions via native OPM Flow `ACTIONX`.
2. `include/MEASURE_STEP_OVERRIDES.INC` (`-- BEGIN_SIM_MCP_PATCH:step_overrides`):
   Included AFTER every monthly `WCONINJE`/`WCONPROD` block in `WELLS_BASE.INC`, so
   `injection_adjust` (`WCONINJE`) and `sidetrack` (`WELOPEN orig 'SHUT'`) persist across
   ALL future months and are NEVER overwritten by `WELLS_BASE.INC`!

P0-1 Enhancements:
- Multi-measure accumulation (`mode="append" | "replace"`, `measure_id`, `remove_measure_id`)
  backed by `include/measure_registry.json`.
- Real grid `ACTNUM` validation (hard-rejects inactive/pinched-out cells) + duplicate-perforation
  warning + automatic cell-level Peaceman `CF` from `include/grid_props_cache.npz` (real `PERMX`,
  `PERMY`, `DX`, `DY`, `DZ`).
- `target_month` (`YYYY-MM`) scheduling via OPM Flow `ACTIONX` (`YEAR >= Y AND MNTH >= M`).

Strictly Python 3.7+ compatible (pure stdlib + optional numpy for grid cache).
"""

import datetime as dt
import difflib
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

ALLOWED_MEASURES = ("reperf", "water_shutoff", "sidetrack", "acidizing", "injection_adjust", "new_well")


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _estimate_peaceman_cf_field(
    permx_md: float,
    permy_md: float,
    dx_ft: float,
    dy_ft: float,
    dz_ft: float,
    rw_ft: float = 0.354,
    skin: float = 0.0,
) -> float:
    """Estimate ECLIPSE_FIELD connection transmissibility CF [cP*RB/(day*psi)] via Peaceman formula."""
    kx = max(1e-4, float(permx_md))
    ky = max(1e-4, float(permy_md))
    k_eff = math.sqrt(kx * ky)
    r_kx_ky = math.sqrt(kx / ky)
    r_ky_kx = math.sqrt(ky / kx)
    num = math.sqrt(r_ky_kx * (dx_ft ** 2) + r_kx_ky * (dy_ft ** 2))
    den = (r_ky_kx ** 0.5) + (r_kx_ky ** 0.5)
    ro = max(rw_ft * 1.5, 0.28 * num / max(den, 1e-6))
    kh = k_eff * max(0.1, float(dz_ft))
    denom = max(0.5, math.log(ro / max(rw_ft, 0.05)) + float(skin))
    return 0.001127 * 2.0 * math.pi * kh / denom


def _load_sector_grid_cache(sector_dir: Optional[Path], manifest: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Load real cell ACTNUM/PERMX/PERMY/DZ/DX/DY cache if available (gracefully returns None on mock manifests)."""
    cache_path_str = manifest.get("grid_props_cache_npz")
    cand = Path(cache_path_str) if cache_path_str else (sector_dir / "include" / "grid_props_cache.npz" if sector_dir else None)
    if cand is None or not cand.is_file():
        return None
    try:
        import numpy as np  # lazy import so pure-stdlib Py3.11 environments still work cleanly
        with np.load(str(cand)) as z:
            return {
                "actnum": z["actnum"],
                "permx": z["permx"],
                "permy": z["permy"],
                "dz": z["dz"],
                "dx_med_ft": float(z["dx_med_ft"]),
                "dy_med_ft": float(z["dy_med_ft"]),
            }
    except Exception:
        return None


def global_to_local_ijk(
    manifest: Dict[str, Any],
    i_global: int,
    j_global: int,
    k_global: int,
) -> Tuple[int, int, int]:
    """Convert 1-based global (I, J, K) to 1-based local sector (ic, jc, kc) with bounds checks."""
    box = manifest["global_box"]
    ci, cj, ck = manifest["coarsen_ijk"]
    ni, nj, nk = manifest["sector_dimens"]
    if not (box["i_min"] <= i_global <= box["i_max"]):
        raise ValueError("Global I={} outside sector box [{}..{}]".format(i_global, box["i_min"], box["i_max"]))
    if not (box["j_min"] <= j_global <= box["j_max"]):
        raise ValueError("Global J={} outside sector box [{}..{}]".format(j_global, box["j_min"], box["j_max"]))
    if not (box["k_min"] <= k_global <= box["k_max"]):
        raise ValueError("Global K={} outside sector box [{}..{}]".format(k_global, box["k_min"], box["k_max"]))
    ic = (int(i_global) - int(box["i_min"])) // int(ci) + 1
    jc = (int(j_global) - int(box["j_min"])) // int(cj) + 1
    kc = (int(k_global) - int(box["k_min"])) // int(ck) + 1
    ic = max(1, min(int(ni), ic))
    jc = max(1, min(int(nj), jc))
    kc = max(1, min(int(nk), kc))
    return ic, jc, kc


def _resolve_cell_coords(manifest: Dict[str, Any], cell: Dict[str, Any]) -> Tuple[int, int, int]:
    """Accept either local (i_loc, j_loc, k_loc) or global (i, j, k)."""
    if "i_loc" in cell and "j_loc" in cell and "k_loc" in cell:
        ni, nj, nk = manifest["sector_dimens"]
        ic, jc, kc = int(cell["i_loc"]), int(cell["j_loc"]), int(cell["k_loc"])
        if not (1 <= ic <= ni and 1 <= jc <= nj and 1 <= kc <= nk):
            raise ValueError("Local cell ({},{},{}) outside sector dimens {}".format(ic, jc, kc, (ni, nj, nk)))
        return ic, jc, kc
    return global_to_local_ijk(manifest, int(cell["i"]), int(cell["j"]), int(cell["k"]))


def _parse_target_month(target_month: Optional[str]) -> Optional[Tuple[int, int]]:
    """Parse optional YYYY-MM or YYYY-MM-DD target_month string into (year, month)."""
    if not target_month:
        return None
    s = str(target_month).strip()
    m = re.match(r"^(\d{4})-(\d{2})(?:-\d{2})?$", s)
    if not m:
        raise ValueError("Invalid target_month {!r}; expected 'YYYY-MM' or 'YYYY-MM-DD'".format(target_month))
    yr, mo = int(m.group(1)), int(m.group(2))
    if not (1950 <= yr <= 2100 and 1 <= mo <= 12):
        raise ValueError("Out-of-range target_month {!r}".format(target_month))
    return yr, mo


def _wrap_with_actionx(
    action_name: str,
    ym: Tuple[int, int],
    body_lines: List[str],
    max_triggers: int = 1,
) -> List[str]:
    """Wrap ECLIPSE keywords inside native OPM Flow ACTIONX triggered at YEAR >= Y AND MNTH >= M."""
    clean_name = re.sub(r"[^A-Za-z0-9_]", "", action_name.upper())[:8] or "ACTM01"
    yr, mo = ym
    out = [
        "ACTIONX",
        "  '{}' {} /".format(clean_name, int(max_triggers)),
        "  YEAR >= {} AND".format(yr),
        "  MNTH >= {} /".format(mo),
        "/",
    ]
    out.extend(body_lines)
    out.append("ENDACTIO")
    return out


def render_measure_patch_blocks(
    manifest: Dict[str, Any],
    measure_type: str,
    params: Dict[str, Any],
    grid_cache: Optional[Dict[str, Any]] = None,
    measure_id: Optional[str] = None,
) -> Tuple[str, str, List[str], List[str]]:
    """Render validated ECLIPSE/OPM keywords split into (static_patch_block, step_override_block, errors, warnings).

    - static_patch_block -> written into `include/MEASURE_PATCH.INC`
    - step_override_block -> written into `include/MEASURE_STEP_OVERRIDES.INC` (persists AFTER every monthly WCONINJE/WCONPROD!)
    """
    mtype = str(measure_type).strip().lower()
    if mtype not in ALLOWED_MEASURES:
        raise ValueError("Unsupported measure_type {!r}; allowed={}".format(measure_type, ALLOWED_MEASURES))

    errors: List[str] = []
    warnings: List[str] = []
    static_lines: List[str] = []
    step_lines: List[str] = []

    ym: Optional[Tuple[int, int]] = None
    if params.get("target_month"):
        try:
            ym = _parse_target_month(params.get("target_month"))
        except Exception as exc:
            errors.append(str(exc))

    # Ignore ACTIONX wrapper if target_month is <= sector start month
    start_iso = str(manifest.get("restart_date_iso") or "2026-01-01")
    start_ym = _parse_target_month(start_iso[:7]) if len(start_iso) >= 7 else None
    use_actionx = (ym is not None) and (start_ym is None or ym > start_ym)

    existing_map = manifest.get("existing_conns_by_well") or {}
    tag = measure_id or "{}_{}".format(mtype[:4], dt.datetime.now().strftime("%H%M%S"))
    hdr = "-- Whitelist 3D Measure [{}]: {} (target_month={}) | generated {}".format(
        tag, mtype, params.get("target_month") or "t0", dt.datetime.now().isoformat(timespec="seconds")
    )

    def _cell_grid_props(ic: int, jc: int, kc: int, c: Dict[str, Any]) -> Tuple[float, float, float, float, float]:
        """Resolve real cell PERMX/PERMY/DX/DY/DZ from grid_cache when available, else user params/defaults."""
        if grid_cache is not None:
            is_act = int(grid_cache["actnum"][ic - 1, jc - 1, kc - 1])
            if is_act == 0:
                raise ValueError("Cell ({},{},{}) is INACTIVE or pinched-out in sector ACTNUM".format(ic, jc, kc))
            kx_def = float(grid_cache["permx"][ic - 1, jc - 1, kc - 1])
            ky_def = float(grid_cache["permy"][ic - 1, jc - 1, kc - 1])
            dz_def = float(grid_cache["dz"][ic - 1, jc - 1, kc - 1])
            dx_def = float(grid_cache["dx_med_ft"])
            dy_def = float(grid_cache["dy_med_ft"])
        else:
            kx_def, ky_def, dx_def, dy_def, dz_def = 100.0, 100.0, 320.0, 320.0, 5.0
        kx = float(c["permx_md"]) if c.get("permx_md") is not None else kx_def
        ky = float(c["permy_md"]) if c.get("permy_md") is not None else (float(c["permx_md"]) if c.get("permx_md") is not None else ky_def)
        dx = float(c["dx_ft"]) if c.get("dx_ft") is not None else dx_def
        dy = float(c["dy_ft"]) if c.get("dy_ft") is not None else dy_def
        dz = float(c["dz_ft"]) if c.get("dz_ft") is not None else dz_def
        return kx, ky, dx, dy, dz

    if mtype == "reperf":
        well = str(params.get("well", "")).strip()
        cells = params.get("cells") or []
        if not well:
            errors.append("reperf requires non-empty well name")
        if not cells:
            errors.append("reperf requires non-empty cells list")
        existing_set = {tuple(int(x) for x in triple) for triple in (existing_map.get(well) or [])}
        if not errors:
            kw_lines = ["COMPDAT"]
            for idx, c in enumerate(cells):
                try:
                    ic, jc, kc = _resolve_cell_coords(manifest, c)
                    kx, ky, dx, dy, dz = _cell_grid_props(ic, jc, kc, c)
                except Exception as exc:
                    errors.append("cells[{}]: {}".format(idx, exc))
                    continue
                if (ic, jc, kc) in existing_set:
                    warnings.append("cells[{}]: ({},{},{}) is already perforated in well {}".format(idx, ic, jc, kc, well))
                if c.get("cf") is not None:
                    cf = float(c["cf"])
                else:
                    cf = _estimate_peaceman_cf_field(kx, ky, dx, dy, dz, skin=float(c.get("skin", 0.0)))
                if cf <= 0 or cf > 50000:
                    errors.append("cells[{}]: estimated CF={} out of bounds (0, 50000]".format(idx, cf))
                    continue
                rw_diam = float(c.get("diameter_ft", 0.708))
                kw_lines.append("  '{}' {} {} {} {} 'OPEN' 1* {:.5f} {:.3f} /".format(well, ic, jc, kc, kc, cf, rw_diam))
            kw_lines.append("/")
            if not errors:
                static_lines.append(hdr)
                if use_actionx and ym is not None:
                    static_lines.extend(_wrap_with_actionx("RP" + tag, ym, kw_lines, max_triggers=1))
                else:
                    static_lines.extend(kw_lines)

    elif mtype == "water_shutoff":
        well = str(params.get("well", "")).strip()
        cells = params.get("cells") or []
        if not well:
            errors.append("water_shutoff requires non-empty well name")
        if not cells:
            errors.append("water_shutoff requires non-empty cells list to shut")
        if not errors:
            kw_lines = ["WELOPEN"]
            for idx, c in enumerate(cells):
                try:
                    ic, jc, kc = _resolve_cell_coords(manifest, c)
                    if grid_cache is not None and int(grid_cache["actnum"][ic - 1, jc - 1, kc - 1]) == 0:
                        raise ValueError("Cell ({},{},{}) is INACTIVE in sector ACTNUM".format(ic, jc, kc))
                except Exception as exc:
                    errors.append("cells[{}]: {}".format(idx, exc))
                    continue
                kw_lines.append("  '{}' 'SHUT' {} {} {} /".format(well, ic, jc, kc))
            kw_lines.append("/")
            if not errors:
                static_lines.append(hdr)
                if use_actionx and ym is not None:
                    static_lines.extend(_wrap_with_actionx("WS" + tag, ym, kw_lines, max_triggers=1))
                else:
                    static_lines.extend(kw_lines)

    elif mtype == "sidetrack":
        orig_well = str(params.get("original_well", "")).strip()
        new_well = str(params.get("sidetrack_well", "")).strip()
        cells = params.get("cells") or []
        shut_original = bool(params.get("shut_original", True))
        group = str(params.get("group") or "CORE_PRD").strip()
        phase = str(params.get("phase") or "OIL").strip().upper()
        ctrl_mode = str(params.get("control_mode") or "BHP").strip().upper()
        bhp_psi = float(params.get("bhp_psi", 2800.0))
        lrat_max = float(params.get("max_lrat_stbd", 3000.0))
        orat_max = float(params.get("max_orat_stbd", 2000.0))
        shut_ym = _parse_target_month(params.get("shut_original_month")) if params.get("shut_original_month") else None
        if not new_well:
            errors.append("sidetrack requires non-empty sidetrack_well")
        elif len(new_well) > 8:
            warnings.append("sidetrack_well {!r} exceeds 8 chars (OPM supports >8 chars, classic ECLIPSE truncates)".format(new_well))
        if not cells:
            errors.append("sidetrack requires non-empty trajectory cells")
        if bhp_psi < 550.0 or bhp_psi > 6000.0:
            errors.append("sidetrack bhp_psi={} outside [550, 6000]".format(bhp_psi))
        if ctrl_mode not in ("BHP", "LRAT", "ORAT"):
            errors.append("sidetrack control_mode={!r} must be BHP/LRAT/ORAT".format(ctrl_mode))

        resolved_cells: List[Tuple[int, int, int, float, float]] = []
        for idx, c in enumerate(cells):
            try:
                ic, jc, kc = _resolve_cell_coords(manifest, c)
                kx, ky, dx, dy, dz = _cell_grid_props(ic, jc, kc, c)
                cf = float(c["cf"]) if c.get("cf") is not None else _estimate_peaceman_cf_field(
                    kx, ky, dx, dy, dz, skin=float(c.get("skin", 0.0))
                )
                resolved_cells.append((ic, jc, kc, cf, float(c.get("diameter_ft", 0.708))))
            except Exception as exc:
                errors.append("cells[{}]: {}".format(idx, exc))

        if not errors and resolved_cells:
            ic0, jc0, _kc0, _cf0, _d0 = resolved_cells[0]
            static_lines.append(hdr)
            static_lines.append("WELSPECS")
            static_lines.append("  '{}' '{}' {} {} 1* '{}' /".format(new_well, group, ic0, jc0, phase))
            static_lines.append("/")
            static_lines.append("COMPDAT")
            for ic, jc, kc, cf, diam in resolved_cells:
                static_lines.append("  '{}' {} {} {} {} 'OPEN' 1* {:.5f} {:.3f} /".format(new_well, ic, jc, kc, kc, cf, diam))
            static_lines.append("/")

            if ctrl_mode == "BHP":
                wcon_open = "  '{}' 'OPEN' 'BHP' 5* {:.2f} /".format(new_well, bhp_psi)
            elif ctrl_mode == "ORAT":
                wcon_open = "  '{}' 'OPEN' 'ORAT' {:.2f} 4* {:.2f} /".format(new_well, orat_max, bhp_psi)
            else:
                wcon_open = "  '{}' 'OPEN' 'LRAT' 3* {:.2f} 1* {:.2f} /".format(new_well, lrat_max, bhp_psi)

            # Support separate shut_original_month (drilling downtime window before sidetrack online!)
            if shut_original and orig_well:
                shut_blk = ["WELOPEN", "  '{}' 'SHUT' /".format(orig_well), "/"]
                if shut_ym is not None and (start_ym is None or shut_ym > start_ym):
                    step_lines.append(hdr + " [shut_original]")
                    step_lines.extend(_wrap_with_actionx("SO" + tag, shut_ym, shut_blk, max_triggers=200))
                elif use_actionx and ym is not None and shut_ym is None:
                    step_lines.append(hdr + " [shut_original]")
                    step_lines.extend(_wrap_with_actionx("SO" + tag, ym, shut_blk, max_triggers=200))
                else:
                    step_lines.append(hdr + " [shut_original]")
                    step_lines.extend(shut_blk)

            open_blk = ["WCONPROD", wcon_open, "/"]
            if use_actionx and ym is not None:
                static_lines.append("WCONPROD")
                static_lines.append("  '{}' 'SHUT' 'BHP' 5* {:.2f} /".format(new_well, bhp_psi))
                static_lines.append("/")
                step_lines.append(hdr + " [sidetrack_online]")
                step_lines.extend(_wrap_with_actionx("ST" + tag, ym, open_blk, max_triggers=200))
            else:
                step_lines.append(hdr + " [sidetrack_online]")
                step_lines.extend(open_blk)

    elif mtype == "new_well":
        new_well = str(params.get("well", "")).strip()
        role = str(params.get("role") or "PRD").strip().upper()  # PRD or INJ
        cells = params.get("cells") or []
        group = str(params.get("group") or ("CORE_INJ" if role == "INJ" else "CORE_PRD")).strip()
        phase = str(params.get("phase") or ("WATER" if role == "INJ" else "OIL")).strip().upper()
        ctrl_mode = str(params.get("control_mode") or ("RATE" if role == "INJ" else "BHP")).strip().upper()
        bhp_psi = float(params.get("bhp_psi", 7200.0 if role == "INJ" else 2600.0))
        rate_val = float(params.get("rate_stbd", params.get("rate_bwpd", 2500.0)))

        if not new_well:
            errors.append("new_well requires non-empty well name")
        elif len(new_well) > 8:
            warnings.append("new_well {!r} exceeds 8 chars (OPM supports >8 chars)".format(new_well))
        if role not in ("PRD", "INJ"):
            errors.append("new_well role={!r} must be PRD or INJ".format(role))
        if not cells:
            errors.append("new_well requires non-empty completion cells list")
        if role == "PRD" and not (550.0 <= bhp_psi <= 6000.0):
            errors.append("new_well producer bhp_psi={} outside [550, 6000]".format(bhp_psi))
        if role == "INJ" and not (1000.0 <= bhp_psi <= 9000.0):
            errors.append("new_well injector bhp_psi={} outside [1000, 9000]".format(bhp_psi))

        resolved_cells_nw: List[Tuple[int, int, int, float, float]] = []
        for idx, c in enumerate(cells):
            try:
                ic, jc, kc = _resolve_cell_coords(manifest, c)
                kx, ky, dx, dy, dz = _cell_grid_props(ic, jc, kc, c)
                cf = float(c["cf"]) if c.get("cf") is not None else _estimate_peaceman_cf_field(
                    kx, ky, dx, dy, dz, skin=float(c.get("skin", 0.0))
                )
                resolved_cells_nw.append((ic, jc, kc, cf, float(c.get("diameter_ft", 0.708))))
            except Exception as exc:
                errors.append("cells[{}]: {}".format(idx, exc))

        if not errors and resolved_cells_nw:
            ic0, jc0, _kc0, _cf0, _d0 = resolved_cells_nw[0]
            static_lines.append(hdr)
            static_lines.append("WELSPECS")
            static_lines.append("  '{}' '{}' {} {} 1* '{}' /".format(new_well, group, ic0, jc0, phase))
            static_lines.append("/")
            static_lines.append("COMPDAT")
            for ic, jc, kc, cf, diam in resolved_cells_nw:
                static_lines.append("  '{}' {} {} {} {} 'OPEN' 1* {:.5f} {:.3f} /".format(new_well, ic, jc, kc, kc, cf, diam))
            static_lines.append("/")

            if role == "INJ":
                ctrl_blk = ["WCONINJE", "  '{}' 'WATER' 'OPEN' 'RATE' {:.2f} 1* {:.2f} /".format(new_well, rate_val, bhp_psi), "/"]
                shut_init = ["WCONINJE", "  '{}' 'WATER' 'SHUT' 'RATE' 0.0 1* {:.2f} /".format(new_well, bhp_psi), "/"]
            else:
                if ctrl_mode == "LRAT":
                    w_row = "  '{}' 'OPEN' 'LRAT' 3* {:.2f} 1* {:.2f} /".format(new_well, rate_val, bhp_psi)
                elif ctrl_mode == "ORAT":
                    w_row = "  '{}' 'OPEN' 'ORAT' {:.2f} 4* {:.2f} /".format(new_well, rate_val, bhp_psi)
                else:
                    w_row = "  '{}' 'OPEN' 'BHP' 5* {:.2f} /".format(new_well, bhp_psi)
                ctrl_blk = ["WCONPROD", w_row, "/"]
                shut_init = ["WCONPROD", "  '{}' 'SHUT' 'BHP' 5* {:.2f} /".format(new_well, bhp_psi), "/"]

            if use_actionx and ym is not None:
                static_lines.extend(shut_init)
                step_lines.append(hdr)
                step_lines.extend(_wrap_with_actionx("NW" + tag, ym, ctrl_blk, max_triggers=200))
            else:
                step_lines.append(hdr)
                step_lines.extend(ctrl_blk)

    elif mtype == "acidizing":
        well = str(params.get("well", "")).strip()
        track = str(params.get("track") or "A1").strip().upper()  # A1 (active well stimulation) | B (shut-in reopen)
        shut_ym = _parse_target_month(params.get("shut_month")) if params.get("shut_month") else None
        if not well:
            errors.append("acidizing requires non-empty well name")
        if track not in ("A1", "B"):
            errors.append("acidizing track={!r} must be A1 or B".format(track))

        # Resolve pi_multiplier either directly or from skin_before -> skin_after (ln(ro/rw) ~ 7.0 default)
        pi_mult_raw = params.get("pi_multiplier")
        if pi_mult_raw is not None:
            pi_mult = float(pi_mult_raw)
        elif params.get("skin_before") is not None and params.get("skin_after") is not None:
            ln_r = float(params.get("ln_ro_rw", 7.0))
            s_bef = float(params["skin_before"])
            s_aft = float(params["skin_after"])
            denom = max(0.5, ln_r + s_aft)
            pi_mult = max(0.2, min(10.0, (ln_r + s_bef) / denom))
        else:
            pi_mult = 1.80

        if not (0.2 <= pi_mult <= 10.0):
            errors.append("acidizing pi_multiplier={} outside safe bounds [0.2, 10.0]".format(pi_mult))

        if not errors:
            # Optional construction shut-in window for Track A1 (deducts downtime opportunity cost)
            if track == "A1" and shut_ym is not None:
                shut_blk = ["WELOPEN", "  '{}' 'SHUT' /".format(well), "/"]
                step_lines.append(hdr + " [acidizing_shut_in]")
                if start_ym is None or shut_ym > start_ym:
                    step_lines.extend(_wrap_with_actionx("AS" + tag, shut_ym, shut_blk, max_triggers=1))
                else:
                    step_lines.extend(shut_blk)

            kw_lines: List[str] = []
            if track == "B" or shut_ym is not None:
                kw_lines.extend(["WELOPEN", "  '{}' 'OPEN' /".format(well), "/"])
            kw_lines.extend([
                "WPIMULT",
                "  '{}' {:.4f} /".format(well, pi_mult),
                "/",
            ])

            static_lines.append(hdr + " [track={} pi_mult={:.3f}]".format(track, pi_mult))
            if use_actionx and ym is not None:
                static_lines.extend(_wrap_with_actionx("AC" + tag, ym, kw_lines, max_triggers=1))
            else:
                static_lines.extend(kw_lines)

    elif mtype == "injection_adjust":
        adjustments = params.get("adjustments") or []
        if not adjustments:
            errors.append("injection_adjust requires non-empty adjustments list of {well, rate_bwpd, [bhp_psi]}")
        if not errors:
            kw_lines = ["WCONINJE"]
            for idx, adj in enumerate(adjustments):
                w = str(adj.get("well", "")).strip()
                rate = float(adj.get("rate_bwpd", 0.0))
                bhp = float(adj.get("bhp_psi", 7200.0))
                if not w:
                    errors.append("adjustments[{}]: empty well".format(idx))
                    continue
                if rate < 0.0 or rate > 50000.0:
                    errors.append("adjustments[{}]: well={} rate={} outside [0, 50000]".format(idx, w, rate))
                    continue
                if bhp < 1000.0 or bhp > 9000.0:
                    errors.append("adjustments[{}]: well={} bhp={} outside [1000, 9000]".format(idx, w, bhp))
                    continue
                status = "SHUT" if rate < 0.5 else "OPEN"
                kw_lines.append("  '{}' 'WATER' '{}' 'RATE' {:.2f} 1* {:.2f} /".format(w, status, rate, bhp))
            kw_lines.append("/")
            if not errors:
                # Route to step_override_block so WCONINJE persists AFTER every monthly step in WELLS_BASE.INC!
                step_lines.append(hdr)
                if use_actionx and ym is not None:
                    step_lines.extend(_wrap_with_actionx("IJ" + tag, ym, kw_lines, max_triggers=200))
                else:
                    step_lines.extend(kw_lines)

    return "\n".join(static_lines), "\n".join(step_lines), errors, warnings


def render_measure_patch_block(
    manifest: Dict[str, Any],
    measure_type: str,
    params: Dict[str, Any],
) -> Tuple[str, List[str], List[str]]:
    """Backwards-compatible helper returning combined patch text, errors, warnings."""
    s_blk, o_blk, errors, warnings = render_measure_patch_blocks(manifest, measure_type, params)
    parts = [p for p in (s_blk, o_blk) if p.strip()]
    return "\n".join(parts), errors, warnings


def _replace_marker_slot(old_text: str, begin_m: str, end_m: str, body: str) -> str:
    pat = re.compile(re.escape(begin_m) + r".*?" + re.escape(end_m), re.S)
    if not pat.search(old_text):
        raise ValueError("Missing patch markers {} / {}".format(begin_m, end_m))
    replacement = "{}\n{}\n{}".format(begin_m, body.strip() if body.strip() else "-- (Empty slot)", end_m)
    return pat.sub(replacement, old_text, count=1)


def apply_sector_measure_patch(
    sector_dir: Union[str, Path],
    measure_type: str,
    params: Dict[str, Any],
    dry_run: bool = True,
    target_patch_path: Optional[Union[str, Path]] = None,
    mode: str = "replace",
    measure_id: Optional[str] = None,
    remove_measure_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Apply (replace or append) a whitelist 3D measure patch with real-grid validation, diff & backup.

    - Writes static completions into `include/MEASURE_PATCH.INC`.
    - Writes persistent control overrides (`injection_adjust`, `sidetrack` shut-original) into
      `include/MEASURE_STEP_OVERRIDES.INC` so they are NEVER overwritten by `WELLS_BASE.INC`!
    - Supports `mode="append"` for stacking multiple distinct measures tracked in `include/measure_registry.json`.
    """
    sdir = Path(sector_dir).resolve()
    manifest_p = sdir / "manifest.json"
    if not manifest_p.is_file():
        raise FileNotFoundError("Sector manifest.json not found in {}".format(sdir))
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    grid_cache = _load_sector_grid_cache(sdir, manifest)

    patch_p = Path(target_patch_path).resolve() if target_patch_path else Path(manifest["measure_patch_inc"]).resolve()
    if not patch_p.is_file():
        raise FileNotFoundError("MEASURE_PATCH.INC not found: {}".format(patch_p))

    step_ov_str = manifest.get("measure_step_overrides_inc")
    step_ov_p = Path(step_ov_str).resolve() if step_ov_str else (patch_p.parent / "MEASURE_STEP_OVERRIDES.INC")
    has_step_ov = step_ov_p.is_file()

    reg_p = patch_p.parent / "measure_registry.json"
    registry: List[Dict[str, Any]] = []
    if mode == "append" and reg_p.is_file():
        try:
            registry = json.loads(reg_p.read_text(encoding="utf-8"))
        except Exception:
            registry = []

    if remove_measure_id:
        registry = [m for m in registry if m.get("measure_id") != remove_measure_id]

    mid = measure_id or "{}_{:02d}".format(measure_type, len(registry) + 1)
    if measure_type:
        # Validate new measure first
        s_blk, o_blk, errors, warnings = render_measure_patch_blocks(
            manifest, measure_type, params, grid_cache=grid_cache, measure_id=mid
        )
        # Replace existing entry with same measure_id if appending
        registry = [m for m in registry if m.get("measure_id") != mid]
        registry.append(
            {
                "measure_id": mid,
                "measure_type": measure_type,
                "params": params,
                "static_block": s_blk,
                "step_override_block": o_blk,
            }
        )
    else:
        errors, warnings = [], []

    # Re-render full static & step-override bodies from registry
    static_parts = [m["static_block"] for m in registry if m.get("static_block", "").strip()]
    step_parts = [m["step_override_block"] for m in registry if m.get("step_override_block", "").strip()]

    # Backwards compatibility: if sector predates MEASURE_STEP_OVERRIDES.INC, fold step_parts into MEASURE_PATCH.INC
    if not has_step_ov and step_parts:
        warnings.append(
            "Sector deck lacks include/MEASURE_STEP_OVERRIDES.INC; rebuild sector with updated slice_sector.py "
            "for persistent multi-month injection_adjust overrides."
        )
        static_parts.extend(step_parts)
        step_parts = []

    old_static = patch_p.read_text(encoding="utf-8")
    new_static = _replace_marker_slot(
        old_static,
        "-- BEGIN_SIM_MCP_PATCH:measure_ops",
        "-- END_SIM_MCP_PATCH:measure_ops",
        "\n\n".join(static_parts) if static_parts else "-- (No static measure patch applied)",
    )
    diff_static = "".join(
        difflib.unified_diff(
            old_static.splitlines(keepends=True),
            new_static.splitlines(keepends=True),
            fromfile=str(patch_p),
            tofile=str(patch_p),
            n=3,
        )
    )

    old_step = step_ov_p.read_text(encoding="utf-8") if has_step_ov else ""
    new_step = (
        _replace_marker_slot(
            old_step,
            "-- BEGIN_SIM_MCP_PATCH:step_overrides",
            "-- END_SIM_MCP_PATCH:step_overrides",
            "\n\n".join(step_parts) if step_parts else "-- (No persistent step overrides - baseline run)",
        )
        if has_step_ov
        else ""
    )
    diff_step = (
        "".join(
            difflib.unified_diff(
                old_step.splitlines(keepends=True),
                new_step.splitlines(keepends=True),
                fromfile=str(step_ov_p),
                tofile=str(step_ov_p),
                n=3,
            )
        )
        if has_step_ov
        else ""
    )
    combined_diff = "\n".join(d for d in (diff_static, diff_step) if d.strip())

    precheck_passed = len(errors) == 0
    written = False
    backup_path: Optional[str] = None
    if not dry_run:
        if not precheck_passed:
            raise ValueError("Measure precheck failed: {}".format(errors))
        ts_tag = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        bak = patch_p.with_name("{}.bak.{}".format(patch_p.name, ts_tag))
        shutil.copy2(str(patch_p), str(bak))
        backup_path = str(bak)
        patch_p.write_text(new_static, encoding="utf-8")
        if has_step_ov:
            step_ov_p.write_text(new_step, encoding="utf-8")
        reg_p.write_text(json.dumps(registry, indent=2, ensure_ascii=False), encoding="utf-8")
        written = True

    return {
        "measure_id": mid,
        "measure_type": measure_type,
        "mode": mode,
        "active_measure_ids": [m["measure_id"] for m in registry],
        "dry_run": bool(dry_run),
        "written": written,
        "patch_path": str(patch_p),
        "step_overrides_path": str(step_ov_p) if has_step_ov else None,
        "grid_validated": grid_cache is not None,
        "backup_path": backup_path,
        "source_sha256": _sha256(old_static + old_step),
        "target_sha256": _sha256(new_static + new_step),
        "precheck_passed": precheck_passed,
        "precheck_errors": errors,
        "precheck_warnings": warnings,
        "unified_diff": combined_diff,
    }


def reset_sector_measure_patch(sector_dir: Union[str, Path]) -> str:
    """Restore MEASURE_PATCH.INC, MEASURE_STEP_OVERRIDES.INC, and measure_registry.json to clean baseline."""
    sdir = Path(sector_dir).resolve()
    manifest = json.loads((sdir / "manifest.json").read_text(encoding="utf-8"))
    patch_p = Path(manifest["measure_patch_inc"])
    clean_static = (
        "-- Whitelist 3D Measure Patch Slot (managed by measure_templates.py / deck_editor.py)\n"
        "-- BEGIN_SIM_MCP_PATCH:measure_ops\n"
        "-- (No measure patch applied - baseline run)\n"
        "-- END_SIM_MCP_PATCH:measure_ops\n"
    )
    patch_p.write_text(clean_static, encoding="utf-8")

    step_ov_str = manifest.get("measure_step_overrides_inc")
    step_ov_p = Path(step_ov_str) if step_ov_str else (patch_p.parent / "MEASURE_STEP_OVERRIDES.INC")
    if step_ov_p.is_file():
        clean_step = (
            "-- Whitelist Persistent Per-Step Control Overrides (included AFTER each step's WCONINJE/WCONPROD)\n"
            "-- BEGIN_SIM_MCP_PATCH:step_overrides\n"
            "-- (No persistent step overrides - baseline run)\n"
            "-- END_SIM_MCP_PATCH:step_overrides\n"
        )
        step_ov_p.write_text(clean_step, encoding="utf-8")

    reg_p = patch_p.parent / "measure_registry.json"
    if reg_p.is_file():
        reg_p.unlink()
    return str(patch_p)
