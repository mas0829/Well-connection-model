"""Unit tests for Steps 5-7: trans, bc, well, and state."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from scipy.io import loadmat

from pymrst.core.bc import (
    add_bc,
    add_source,
    boundary_face_indices,
    fluxside,
    pside,
)
from pymrst.core.geometry import compute_geometry
from pymrst.core.grid import cart_grid, tensor_grid
from pymrst.core.rock import make_rock
from pymrst.core.state import init_res_sol, init_state, init_well_sol
from pymrst.core.trans import compute_trans
from pymrst.core.well import add_well, cell_dims, compute_well_index, vertical_well
from pymrst.units import barsa, darcy, day, gravity, meter, milli
from pymrst.utils import matlab_to_py_index


@pytest.fixture(autouse=True)
def _reset_gravity():
    gravity("reset")
    yield
    gravity("reset")


def test_compute_trans_xyz_loc_ntg_and_grdecl() -> None:
    G = compute_geometry(tensor_grid([0.0, 2.0, 6.0], [0.0, 3.0, 9.0], [0.0, 5.0]))
    rock_diag = make_rock(G, [100.0 * milli * darcy, 40.0 * milli * darcy, 10.0 * milli * darcy], 0.25, ntg=0.8)

    T_xyz = compute_trans(G, rock_diag, k_system="xyz")
    T_loc = compute_trans(G, rock_diag, k_system="loc_xyz")
    np.testing.assert_allclose(T_xyz, T_loc, rtol=1e-14)

    # Check exact analytical half-transmissibility for cell 0 (dx=2, dy=3, dz=5):
    # W/E area = dy*dz = 15, dist = dx/2 = 1, ntg=0.8 -> T_x = 0.8 * kx * 15 / 1 = 12 * kx
    # S/N area = dx*dz = 10, dist = dy/2 = 1.5, ntg=0.8 -> T_y = 0.8 * ky * 10 / 1.5
    # T/B area = dx*dy = 6, dist = dz/2 = 2.5, ntg ignored -> T_z = kz * 6 / 2.5 = 2.4 * kz
    kx, ky, kz = rock_diag.perm[0]
    np.testing.assert_allclose(
        T_xyz[:6],
        [
            0.8 * kx * 15.0 / 1.0,
            0.8 * kx * 15.0 / 1.0,
            0.8 * ky * 10.0 / 1.5,
            0.8 * ky * 10.0 / 1.5,
            kz * 6.0 / 2.5,
            kz * 6.0 / 2.5,
        ],
        rtol=1e-14,
    )

    # GRDECL MULTX multiplier on 2x1x1 grid
    G2 = compute_geometry(cart_grid([2, 1, 1], [4.0, 2.0, 2.0]))
    r2 = make_rock(G2, 100.0 * milli * darcy, 0.2)
    T_base = compute_trans(G2, r2)
    T_mult = compute_trans(G2, r2, grdecl={"MULTX": [0.5, 1.0]})
    # Cell 0 East face (tag 2) gets 0.5; Cell 1 West face (tag 1) gets MULTX[0]=0.5
    assert T_mult[1] == pytest.approx(0.5 * T_base[1])
    assert T_mult[6] == pytest.approx(0.5 * T_base[6])
    assert T_mult[0] == pytest.approx(T_base[0])

    # fix_negative turns negative half-trans into positive
    bad_cc = G2.cells.centroids.copy()
    bad_cc[0, 0] = 5.0  # move cell 0 centroid east of its east face (x=2)
    T_neg = compute_trans(G2, r2, cell_centers=bad_cc, fix_negative=False)
    T_fix = compute_trans(G2, r2, cell_centers=bad_cc, fix_negative=True)
    assert np.any(T_neg < 0.0)
    np.testing.assert_allclose(T_fix, np.abs(T_neg))


def test_bc_pside_fluxside_and_source() -> None:
    G = compute_geometry(cart_grid([4, 3, 2], [40.0, 30.0, 20.0]))
    west = boundary_face_indices(G, "West")
    assert west.size == 3 * 2
    west_sub = boundary_face_indices(G, "XMin", i1=[0, 2], i2=[1])
    assert west_sub.size == 2

    bc = pside(None, G, "West", 200.0 * barsa, sat=[1.0, 0.0])
    bc = fluxside(bc, G, "East", -10.0 * (meter ** 3) / day, sat=[0.0, 1.0])
    assert bc.face.size == 12
    assert bc.sat is not None and bc.sat.shape == (12, 2)
    np.testing.assert_allclose(np.sum(bc.value[6:]), -10.0 * (meter ** 3) / day)

    with pytest.raises(ValueError, match="overlaps"):
        add_bc(bc, west[:1], "pressure", 100.0)

    src = add_source(None, [0], 5.0 * (meter ** 3) / day, sat=[1.0, 0.0])
    src = add_source(src, [23], -5.0 * (meter ** 3) / day, sat=[0.0, 1.0])
    assert src.cell.tolist() == [0, 23]
    with pytest.raises(ValueError, match="overlap"):
        add_source(src, [0], 1.0)


def test_well_peaceman_and_vertical_well() -> None:
    gravity("on")
    G = compute_geometry(cart_grid([4, 3, 2], [40.0, 30.0, 20.0]))
    rock = make_rock(G, [100.0 * milli * darcy, 50.0 * milli * darcy, 10.0 * milli * darcy], 0.25)

    dx, dy, dz = cell_dims(G, [0, 1])
    np.testing.assert_allclose(dx, [10.0, 10.0])
    np.testing.assert_allclose(dy, [10.0, 10.0])
    np.testing.assert_allclose(dz, [10.0, 10.0])

    # Manual Peaceman WI check for isotropic cell
    rock_iso = make_rock(G, 100.0 * milli * darcy, 0.25)
    wi_tpf = compute_well_index(G, rock_iso, 0.1, [0], direction="z")
    re_expected = 0.14 * np.sqrt(10.0 ** 2 + 10.0 ** 2)
    wi_expected = 2.0 * np.pi * (10.0 * 100.0 * milli * darcy) / np.log(re_expected / 0.1)
    assert wi_tpf[0] == pytest.approx(wi_expected, rel=1e-14)

    wi_rt = compute_well_index(G, rock_iso, 0.1, [0], inner_product="ip_rt")
    assert wi_rt[0] < wi_tpf[0]  # larger wc (0.292 vs 0.14) -> larger re -> smaller WI

    W = vertical_well(
        None, G, rock, 0, 0, [0, 1],
        well_type="rate", val=100.0 * (meter ** 3) / day, comp_i=[1.0, 0.0], name="INJ1"
    )
    W = vertical_well(
        W, G, rock, 3, 2, None,
        well_type="bhp", val=100.0 * barsa, comp_i=[0.0, 1.0], name="PROD1"
    )
    assert len(W) == 2
    assert W[0].sign == 1
    assert W[0].cells.tolist() == [0, 12]
    assert W[1].cells.tolist() == [11, 23]
    np.testing.assert_allclose(W[0].dZ, [5.0, 15.0])

    with pytest.raises(ValueError, match="negative WI"):
        compute_well_index(G, rock_iso, 5.0, [0])


def test_state_init_and_copy_isolation() -> None:
    G = compute_geometry(cart_grid([3, 2], [6.0, 4.0]))
    rock = make_rock(G, 100.0 * milli * darcy, 0.2)
    W = vertical_well(None, G, rock, 0, 0, comp_i=[1.0, 0.0])

    st = init_state(G, W, 150.0 * barsa, [0.2, 0.8])
    assert st.pressure.shape == (6,)
    assert st.flux.shape == (G.faces.num,)
    assert st.s.shape == (6, 2)
    assert len(st.well_sol) == 1
    assert st.well_sol[0].pressure == pytest.approx(150.0 * barsa)

    # Copy must isolate arrays and well_sol from mutation
    st_copy = st.copy()
    st_copy.pressure[0] = 0.0
    st_copy.s[0, 0] = 0.99
    st_copy.well_sol[0].flux[0] = 123.0
    assert st.pressure[0] == pytest.approx(150.0 * barsa)
    assert st.s[0, 0] == pytest.approx(0.2)
    assert st.well_sol[0].flux[0] == 0.0

    # Phase count mismatch error
    W_bad = add_well(None, G, rock, [0], comp_i=[1.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="Number of phases"):
        init_state(G, W_bad, 100.0, [0.2, 0.8])


def test_optional_matlab_oracle_step5_7() -> None:
    oracle_path = Path(__file__).parent / "oracle" / "step5_7_oracle.mat"
    if not oracle_path.exists():
        pytest.skip("step5_7_oracle.mat not generated yet; run export_step5_7_core.m")

    data = loadmat(oracle_path, squeeze_me=True, struct_as_record=False)
    with pytest.warns(None):
        gravity("reset", "on")
        G = compute_geometry(cart_grid([4, 3, 2], [40.0, 30.0, 20.0]))
        rock = make_rock(
            G,
            [100.0 * milli * darcy, 50.0 * milli * darcy, 10.0 * milli * darcy],
            0.25,
            ntg=0.8,
        )
        T_xyz = compute_trans(G, rock, k_system="xyz")
        T_loc = compute_trans(G, rock, k_system="loc_xyz")
        W = vertical_well(
            None, G, rock, 0, 0, [0, 1],
            well_type="rate", val=100.0 * (meter ** 3) / day,
            radius=0.1, comp_i=[1.0, 0.0], name="INJ1",
        )
        W = vertical_well(
            W, G, rock, 3, 2, None,
            well_type="bhp", val=100.0 * barsa,
            radius=0.125, comp_i=[0.0, 1.0], name="PROD1",
        )

    np.testing.assert_allclose(T_xyz, data["T_xyz"], rtol=1e-13)
    np.testing.assert_allclose(T_loc, data["T_loc"], rtol=1e-13)
    mat_W = data["W"]
    for idx in range(2):
        np.testing.assert_array_equal(W[idx].cells, matlab_to_py_index(mat_W[idx].cells))
        np.testing.assert_allclose(W[idx].WI, mat_W[idx].WI, rtol=1e-13)
        np.testing.assert_allclose(W[idx].dZ, mat_W[idx].dZ, rtol=1e-13)
        np.testing.assert_allclose(W[idx].rR, mat_W[idx].rR, rtol=1e-13)
