"""Unit tests and MATLAB MRST-2026a golden-oracle verification for Phase 4A (pymrst.io)."""

from __future__ import annotations

import textwrap
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest
from scipy.io import loadmat

import pymrst
from pymrst.ad import (
    TwoPhaseOilWaterModel,
    ad_interp1d,
    dinterp_table,
    init_variables_adi,
    interp_table,
    simple_schedule,
    simulate_schedule_ad,
)
from pymrst.ad.fluid import ADIFluid
from pymrst.core import (
    cart_grid,
    cart_to_active,
    compress_rock,
    compute_geometry,
    compute_trans,
    extract_subgrid,
    make_rock,
    remove_cells,
    vertical_well,
)
from pymrst.core.state import init_state
from pymrst.io import (
    convert_deck_units,
    extend_tab,
    init_deck_adi_fluid,
    init_eclipse_grid,
    init_eclipse_problem_ad,
    init_eclipse_rock,
    process_grdecl,
    read_eclipse_deck,
    read_grdecl,
    replace_deck_permeability,
)
from pymrst.units import barsa, centi, day, gravity_context, meter, milli, darcy, poise

ORACLE_PATH = Path(__file__).resolve().parent / "oracle" / "phase4a_egg_oracle.mat"
EGG_DATA_DIR = Path(r"D:\mrst\MRST-2026a\core\examples\data\Egg")
EGG_DECK_PATH = EGG_DATA_DIR / "MRST" / "Egg_Model_ECL.DATA"
EGG_PERM1_PATH = EGG_DATA_DIR / "Permeability_Realizations" / "PERM1_ECL.INC"


def test_extract_subgrid_remove_cells_cart_to_active_and_compress_rock():
    G = compute_geometry(cart_grid([3, 2, 2], [30.0, 20.0, 10.0]))
    rock_full = make_rock(
        G,
        np.arange(1, G.cells.num + 1, dtype=np.float64)[:, None] * 10.0 * milli * darcy,
        np.linspace(0.15, 0.30, G.cells.num),
    )

    # Remove cells [0, 5, 11] via boolean mask vs integer indices
    sub, gc, gf, gn = extract_subgrid(G, np.arange(G.cells.num) != 0, return_maps=True)
    rem = remove_cells(G, [0])
    assert sub.cells.num == G.cells.num - 1 == rem.cells.num
    assert sub.type[-1] == "extractSubgrid"
    assert rem.type[-1] == "removeCells"
    assert_array_equal(sub.cells.index_map, np.arange(1, G.cells.num))
    assert_array_equal(sub.cells.index_map, gc)
    assert_allclose(sub.cells.volumes, G.cells.volumes[1:])
    assert_allclose(sub.cells.centroids, G.cells.centroids[1:])
    assert_allclose(sub.faces.areas, G.faces.areas[gf])
    assert_allclose(sub.nodes.coords, G.nodes.coords[gn])

    # Former shared faces with cell 0 must now have -1 exterior neighbor
    assert np.all(np.isin(sub.faces.neighbors, np.arange(-1, sub.cells.num)))
    # Recompute geometry from scratch on subgrid matches preserved geometry
    sub_re = compute_geometry(sub)
    assert_allclose(sub_re.cells.volumes, sub.cells.volumes, rtol=1e-13)
    assert_allclose(sub_re.cells.centroids, sub.cells.centroids, rtol=1e-13)

    # cart_to_active mapping with inactive cell 0
    mapped_drop = cart_to_active(sub, [0, 1, 2], drop_inactive=True)
    mapped_keep = cart_to_active(sub, [0, 1, 2], drop_inactive=False)
    assert_array_equal(mapped_drop, [0, 1])
    assert_array_equal(mapped_keep, [-1, 0, 1])

    # compress_rock matches subgrid index_map
    rk_sub = compress_rock(rock_full, sub.cells.index_map)
    assert rk_sub.perm.shape == (sub.cells.num, 1)
    assert_allclose(rk_sub.perm, rock_full.perm[1:])
    assert_allclose(rk_sub.poro, rock_full.poro[1:])


def test_ad_interp1d_values_and_finite_differences():
    xp = np.array([0.1, 0.3, 0.7, 0.9])
    fp = np.array([0.0, 0.08, 0.45, 0.85])

    # Interior, knots, and linear extrapolation on both ends
    xq = np.array([-0.1, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1.1])
    yq = interp_table(xp, fp, xq)
    dyq = dinterp_table(xp, fp, xq)

    # Check exact slopes including linear extrapolation
    assert_allclose(yq[0], 0.0 + ((0.08 - 0.0) / 0.2) * (-0.1 - 0.1))
    assert_allclose(yq[-1], 0.85 + ((0.85 - 0.45) / 0.2) * (1.1 - 0.9))
    assert_allclose(dyq[0], 0.08 / 0.2)
    assert_allclose(dyq[-1], (0.85 - 0.45) / 0.2)

    # Reverse xp order produces identical interpolant
    assert_allclose(interp_table(xp[::-1], fp[::-1], xq), yq)
    assert_allclose(dinterp_table(xp[::-1], fp[::-1], xq), dyq)

    # ADI Jacobian matches finite difference away from knots
    x_smooth = np.array([-0.05, 0.2, 0.5, 0.8, 1.05])
    (x_ad,) = init_variables_adi(x_smooth)
    y_ad = ad_interp1d(xp, fp, x_ad)
    eps = 1e-7
    fd = (interp_table(xp, fp, x_smooth + eps) - interp_table(xp, fp, x_smooth - eps)) / (2.0 * eps)
    assert_allclose(y_ad.val, interp_table(xp, fp, x_smooth), rtol=1e-13)
    assert_allclose(y_ad.jac[0].diagonal(), fd, rtol=1e-8)


def test_eclipse_parser_operators_include_and_unit_conversion(tmpdir):
    tmp_path = Path(str(tmpdir))
    inc_file = tmp_path / "perm_box.inc"
    inc_file.write_text(
        textwrap.dedent(
            """\
            -- Permeability include
            PERMX
              12*100.0 /
            BOX
              1 2 1 1 2 2 /
            MULTIPLY
              'PERMX' 2.0 /
            /
            ENDBOX
            COPY
              'PERMX' 'PERMY' /
              'PERMX' 'PERMZ' /
            /
            MULTIPLY
              'PERMZ' 0.1 1 3 1 2 1 2 /
            /
            """
        ),
        encoding="utf-8",
    )

    data_file = tmp_path / "mini.DATA"
    data_file.write_text(
        textwrap.dedent(
            """\
            RUNSPEC
            TITLE
              Mini Unit Test /
            DIMENS
              3 2 2 /
            FIELD
            WATER
            OIL
            START
              1 JAN 2020 /

            GRID
            DXV
              3*50.0 /
            DYV
              2*50.0 /
            DZV
              2*10.0 /
            INCLUDE
              'perm_box.inc' /
            PORO
              12*0.2 /
            INIT
            /

            PROPS
            DENSITY
              50.0 62.4 0.05 /
            PVTW
              3000.0 1.01 3.0E-6 0.8 0.0 /
            PVDO
              1000.0 1.05 2.5
              4000.0 1.00 2.0 /
            ROCK
              3000.0 4.0E-6 /
            SWOF
              0.2, 0.0, 1.0, 5.0
              0.8, 0.6, 0.0, 0.0 /

            SOLUTION
            PRESSURE
              12*3000.0 /
            SWAT
              12*0.2 /

            SCHEDULE
            WELSPECS
              'I1' 'G1' 1 1 1* 'WATER' /
              'P1' 'G1' 3 2 1* 'OIL' /
            /
            COMPDAT
              'I1' 2* 1 2 'OPEN' 2* 0.5 1* 0 /
              'P1' 2* 1 2 'OPEN' 2* 0.5 1* 0 /
            /
            WCONINJE
              'I1' 'WATER' 'OPEN' 'RATE' 100.0 1* 5000.0 /
            /
            WCONPROD
              'P1' 'OPEN' 'BHP' 5* 2000.0 /
            /
            TUNING
              0.1 10 /
              /
              12 /
            DATES
              1 FEB 2020 /
            /
            END
            """
        ),
        encoding="utf-8",
    )

    raw = read_eclipse_deck(data_file)
    assert raw["RUNSPEC"]["FIELD"] is True
    assert raw["RUNSPEC"]["cartDims"] == (3, 2, 2)
    permx_3d = raw["GRID"]["PERMX"].reshape((3, 2, 2), order="F")
    assert_allclose(permx_3d[:2, :1, 1], 200.0)
    assert_allclose(permx_3d[2, :, :], 100.0)
    assert_allclose(raw["GRID"]["PERMZ"], 0.1 * raw["GRID"]["PERMX"])
    # 1 JAN 2020 -> 1 FEB 2020 = 31 days
    assert_allclose(raw["SCHEDULE"]["step"]["val"], [31.0])

    # Stand-alone read_grdecl with optional cart_dims and with SPECGRID
    grdecl = read_grdecl(inc_file, cart_dims=(3, 2, 2))
    assert_allclose(grdecl["PERMX"], raw["GRID"]["PERMX"])

    grdecl_file = tmp_path / "mini.GRDECL"
    grdecl_file.write_text(
        "SPECGRID\n  3 2 2 1 F /\nACTNUM\n  12*1 /\n",
        encoding="utf-8",
    )
    grdecl_sp = read_grdecl(grdecl_file)
    assert grdecl_sp["cartDims"] == (3, 2, 2)
    assert_array_equal(grdecl_sp["ACTNUM"], np.ones(12, dtype=np.int32))

    si_deck = convert_deck_units(raw)
    assert si_deck["RUNSPEC"]["SI"] is True
    assert_allclose(si_deck["GRID"]["DXV"], 50.0 * pymrst.units.ft)
    assert_allclose(si_deck["GRID"]["PERMX"][-1], 100.0 * milli * darcy)
    assert_allclose(si_deck["SCHEDULE"]["step"]["val"], [31.0 * day])
    # Idempotence on already-SI deck
    si_again = convert_deck_units(si_deck)
    assert_allclose(si_again["GRID"]["DXV"], si_deck["GRID"]["DXV"])


def test_optional_matlab_oracle_cornerpoint_grdecl():
    if not ORACLE_PATH.is_file():
        pytest.fail(f"Missing MATLAB oracle file: {ORACLE_PATH}")
    ref = loadmat(str(ORACLE_PATH), squeeze_me=True)

    # 1) Conforming undulating corner-point grid with inactive cells
    cp_grdecl = {
        "cartDims": tuple(int(v) for v in np.asarray(ref["cp_cartDims"]).ravel()),
        "COORD": ref["cp_COORD"],
        "ZCORN": ref["cp_ZCORN"],
        "ACTNUM": ref["cp_ACTNUM"],
    }
    G_cp = compute_geometry(process_grdecl(cp_grdecl, repair_zcorn=True))
    assert G_cp.cells.num == int(ref["cp_nc"])
    assert G_cp.faces.num == int(ref["cp_nf"])
    assert G_cp.nodes.num == int(ref["cp_nn"])
    assert_array_equal(G_cp.cells.index_map, np.asarray(ref["cp_indexMap"], dtype=np.intp) - 1)
    assert_allclose(G_cp.cells.volumes, ref["cp_volumes"], rtol=1e-12)
    assert_allclose(G_cp.cells.centroids, ref["cp_centroids"], rtol=1e-12)
    assert_allclose(G_cp.faces.areas, ref["cp_face_areas"], rtol=1e-12)

    perm_cp = np.column_stack(
        [
            ref["cp_permx"][G_cp.cells.index_map],
            ref["cp_permy"][G_cp.cells.index_map],
            ref["cp_permz"][G_cp.cells.index_map],
        ]
    )
    rock_cp = make_rock(G_cp, perm_cp, ref["cp_poro"][G_cp.cells.index_map])
    T_cp = compute_trans(G_cp, rock_cp)
    assert_allclose(T_cp, ref["cp_T"], rtol=1e-12)

    # 2) Faulted corner-point grid with shifted fault throw
    flt_grdecl = {
        "cartDims": tuple(int(v) for v in np.asarray(ref["flt_cartDims"]).ravel()),
        "COORD": ref["flt_COORD"],
        "ZCORN": ref["flt_ZCORN"],
        "ACTNUM": ref["flt_ACTNUM"],
    }
    G_flt = compute_geometry(process_grdecl(flt_grdecl, repair_zcorn=True))
    assert G_flt.cells.num == int(ref["flt_nc"])
    assert G_flt.faces.num == int(ref["flt_nf"])
    assert_allclose(float(np.sum(G_flt.cells.volumes)), float(ref["flt_total_vol"]), rtol=1e-12)
    assert_allclose(G_flt.cells.volumes, ref["flt_volumes"], rtol=1e-12)
    assert_allclose(G_flt.cells.centroids, ref["flt_centroids"], rtol=1e-12)


def test_optional_matlab_oracle_pvdo_pcow_and_limit_switching():
    if not ORACLE_PATH.is_file():
        pytest.fail(f"Missing MATLAB oracle file: {ORACLE_PATH}")
    ref = loadmat(str(ORACLE_PATH), squeeze_me=True)

    with gravity_context("reset", "on"):
        G = compute_geometry(cart_grid([5, 5, 2], [50.0, 50.0, 10.0]))
        rock = make_rock(G, 50.0 * milli * darcy, 0.2)

        swof_raw = np.asarray(ref["lim_swof"], dtype=np.float64)
        pvdo_raw = np.asarray(ref["lim_pvdo"], dtype=np.float64)
        swof_ext = extend_tab(swof_raw, 1.0)
        sw_tab = swof_ext[:, 0]
        krw_tab = swof_ext[:, 1]
        so_tab = 1.0 - sw_tab[::-1]
        krow_tab = swof_ext[::-1, 2]
        pc_tab = swof_ext[:, 3]

        fluid = ADIFluid(
            phases="WO",
            rhoWS=1000.0,
            rhoOS=800.0,
            bW=lambda pw: 1.0 + (1e-5 / barsa) * (pw - 200.0 * barsa),
            muW=lambda pw: pw * 0.0 + 1.0 * centi * poise,
            bO=lambda po: ad_interp1d(pvdo_raw[:, 0], 1.0 / pvdo_raw[:, 1], po),
            muO=lambda po: ad_interp1d(pvdo_raw[:, 0], pvdo_raw[:, 2], po),
            krW=lambda sw: ad_interp1d(sw_tab, krw_tab, sw),
            krOW=lambda so: ad_interp1d(so_tab, krow_tab, so),
            pcOW=lambda sw: ad_interp1d(sw_tab, pc_tab, sw),
        )

        W = vertical_well(
            None,
            G,
            rock,
            0,
            0,
            [0, 1],
            well_type="rate",
            val=120.0 * (meter ** 3) / day,
            radius=0.1,
            comp_i=[1.0, 0.0],
            name="INJ1",
            sign=1,
            lims={"rate": 120.0 * (meter ** 3) / day, "bhp": 215.0 * barsa},
        )
        W = vertical_well(
            W,
            G,
            rock,
            4,
            4,
            [0, 1],
            well_type="bhp",
            val=180.0 * barsa,
            radius=0.1,
            comp_i=[0.0, 1.0],
            name="PROD1",
            sign=-1,
            lims={"bhp": 180.0 * barsa, "orat": -float("inf"), "lrat": -float("inf"), "wrat": -float("inf")},
        )

        model = TwoPhaseOilWaterModel(G, rock, fluid)
        state0 = init_state(G, W, 200.0 * barsa, [0.2, 0.8])
        sched = simple_schedule([5.0 * day] * 3, W=W)
        ws, states, rep = simulate_schedule_ad(state0, model, sched)

        assert not rep["Failure"]
        assert ws[-1][0].type == str(ref["lim_switched_type"]) == "bhp"
        assert_allclose(states[-1].pressure, ref["lim_p"], rtol=1e-4)
        assert_allclose(states[-1].s[:, 0], ref["lim_sw"], atol=5e-4)
        assert_allclose([w.qWs for w in ws[-1]], ref["lim_qWs"], rtol=1e-4, atol=1e-8)
        assert_allclose([w.qOs for w in ws[-1]], ref["lim_qOs"], rtol=1e-4, atol=1e-8)
        assert_allclose([w.pressure for w in ws[-1]], ref["lim_bhp"], rtol=1e-5)


def test_optional_matlab_oracle_egg_oilwater_model():
    if not ORACLE_PATH.is_file():
        pytest.fail(f"Missing MATLAB oracle file: {ORACLE_PATH}")
    if not EGG_DECK_PATH.is_file():
        pytest.fail(f"Missing Egg dataset: {EGG_DECK_PATH}")
    ref = loadmat(str(ORACLE_PATH), squeeze_me=True)

    with gravity_context("reset", "on"):
        state0, model, schedule = init_eclipse_problem_ad(EGG_DECK_PATH)
        G = model.G
        rock = model.rock
        fluid = model.fluid

        # Grid, geometry, rock, and discrete TPFA operators
        assert G.cells.num == int(ref["egg_nc"]) == 18553
        assert G.faces.num == int(ref["egg_nf"]) == 59205
        assert G.nodes.num == int(ref["egg_nn"]) == 22227
        assert G.cart_dims == tuple(int(v) for v in ref["egg_cartDims"]) == (60, 60, 7)
        assert_array_equal(G.cells.index_map, np.asarray(ref["egg_indexMap"], dtype=np.intp) - 1)
        assert_allclose(G.cells.volumes, ref["egg_volumes"], rtol=1e-12)
        assert_allclose(G.cells.centroids, ref["egg_centroids"], rtol=1e-12)
        assert_allclose(rock.perm, np.asarray(ref["egg_perm"], dtype=np.float64), rtol=1e-12)
        assert_allclose(rock.poro, np.asarray(ref["egg_poro"], dtype=np.float64), rtol=1e-12)
        assert_allclose(rock.ntg, np.asarray(ref["egg_ntg"], dtype=np.float64), rtol=1e-12)
        assert_allclose(model.operators.pv, np.asarray(ref["egg_pv"], dtype=np.float64), rtol=1e-12)
        assert_allclose(model.operators.T, np.asarray(ref["egg_T"], dtype=np.float64), rtol=1e-11)

        # Fluid properties & SWOF/PVT derivatives
        p_probe = np.asarray(ref["p_probe"], dtype=np.float64)
        sw_probe = np.asarray(ref["sw_probe"], dtype=np.float64)
        assert_allclose(fluid.rhoWS, float(ref["rhoWS"]))
        assert_allclose(fluid.rhoOS, float(ref["rhoOS"]))
        assert_allclose(fluid.bW(p_probe), ref["bW_probe"], rtol=1e-12)
        assert_allclose(fluid.muW(p_probe), ref["muW_probe"], rtol=1e-12)
        assert_allclose(fluid.bO(p_probe), ref["bO_probe"], rtol=1e-12)
        assert_allclose(fluid.muO(p_probe), ref["muO_probe"], rtol=1e-12)
        assert_allclose(fluid.pvMultR(p_probe), ref["pvMult_probe"], rtol=1e-12)

        (sw_ad,) = init_variables_adi(sw_probe)
        krw_ad = fluid.krW(sw_ad)
        krow_ad = fluid.krOW(1.0 - sw_ad)
        assert_allclose(krw_ad.val, ref["krW_probe"], rtol=1e-12)
        assert_allclose(krow_ad.val, ref["krOW_probe"], rtol=1e-12)
        assert_allclose(krw_ad.jac[0].diagonal(), np.asarray(ref["dkrW_probe"].toarray()).ravel(), rtol=1e-12)
        assert_allclose(-krow_ad.jac[0].diagonal(), np.asarray(ref["dkrOW_probe"].toarray()).ravel(), rtol=1e-12)

        # EQUIL initial hydrostatic state
        assert_allclose(state0.pressure, ref["egg_p0"], rtol=1e-7)
        assert_allclose(state0.s, ref["egg_s0"], rtol=1e-7, atol=1e-12)

        # Schedule & all 12 Peaceman wells
        W = schedule.control[0].W
        assert W is not None and len(W) == 12
        ref_names = [str(s) for s in ref["egg_w_names"]]
        assert [w.name for w in W] == ref_names
        assert_allclose(schedule.step.val, ref["egg_dt_all"], rtol=1e-12)

        for k, w in enumerate(W):
            assert_array_equal(w.cells, np.asarray(ref["egg_w_cells"][k], dtype=np.intp) - 1)
            assert_allclose(w.WI, ref["egg_w_WI"][k], rtol=1e-11)
            assert_allclose(w.dZ, ref["egg_w_dZ"][k], rtol=1e-12, atol=1e-14)
            assert_allclose(w.ref_depth, float(ref["egg_w_refDepth"][k]), rtol=1e-12)
            assert_allclose(w.val, float(ref["egg_w_val"][k]), rtol=1e-12)
            assert w.sign == int(ref["egg_w_sign"][k])
            assert_allclose(w.lims["bhp"], float(ref["egg_w_lims_bhp"][k]), rtol=1e-12)

        # 5-step fully-implicit simulation parity against MRST-2026a
        sched5 = simple_schedule(schedule.step.val[:5], W=W)
        ws5, st5, rep5 = simulate_schedule_ad(state0, model, sched5)
        assert not rep5["Failure"]

        p5_py = np.column_stack([s.pressure for s in st5])
        sw5_py = np.column_stack([s.s[:, 0] for s in st5])
        qWs5_py = np.array([[w.qWs for w in ws] for ws in ws5])
        qOs5_py = np.array([[w.qOs for w in ws] for ws in ws5])
        bhp5_py = np.array([[w.pressure for w in ws] for ws in ws5])

        assert_allclose(p5_py, ref["egg_p5"], rtol=1e-4)
        assert_allclose(sw5_py, ref["egg_sw5"], atol=1e-4)
        assert_allclose(qWs5_py, ref["egg_qWs5"], rtol=1e-3, atol=1e-7)
        assert_allclose(qOs5_py, ref["egg_qOs5"], rtol=1e-3, atol=1e-7)
        assert_allclose(bhp5_py, ref["egg_bhp5"], rtol=1e-4)

        # Permeability realization swapping via replace_deck_permeability
        if EGG_PERM1_PATH.is_file():
            st1, mod1, _ = init_eclipse_problem_ad(
                EGG_DECK_PATH, perm_inc_path=EGG_PERM1_PATH, step_limit=2
            )
            assert mod1.G.cells.num == 18553
            assert not np.allclose(mod1.rock.perm[:, 0], rock.perm[:, 0], rtol=1e-6, atol=0.0)
            assert np.allclose(st1.s, state0.s)
