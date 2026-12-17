"""Unit tests for Step 4: pymrst.core.rock."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from scipy.io import loadmat

from pymrst.core.geometry import compute_geometry
from pymrst.core.grid import cart_grid
from pymrst.core.rock import make_rock, perm_tensor, pore_volume
from pymrst.units import darcy, milli
from pymrst.utils import matlab_to_py_index


def test_make_rock_1d_2d_3d_variants() -> None:
    # 1D scalar
    G1 = compute_geometry(cart_grid([4], [8.0]))
    r1 = make_rock(G1, 100.0 * milli * darcy, 0.25)
    assert r1.perm.shape == (4, 1)
    assert r1.poro.shape == (4,)
    assert r1.ntg is None
    np.testing.assert_allclose(r1.perm, 100.0 * milli * darcy)
    np.testing.assert_allclose(r1.poro, 0.25)

    # 2D uniform diagonal + ntg
    G2 = compute_geometry(cart_grid([3, 2], [6.0, 4.0]))
    r2 = make_rock(G2, [100.0 * milli * darcy, 20.0 * milli * darcy], 0.3, ntg=0.8)
    assert r2.perm.shape == (6, 2)
    np.testing.assert_allclose(r2.perm[:, 0], 100.0 * milli * darcy)
    np.testing.assert_allclose(r2.perm[:, 1], 20.0 * milli * darcy)
    assert r2.ntg is not None
    np.testing.assert_allclose(r2.ntg, 0.8)

    # 2D heterogeneous isotropic when nc == 6 (requires (nc, 1) if ambiguous with 3D,
    # and works directly as 1D in 2D since valid_nk=(1,2,3))
    het_iso = np.arange(1.0, 7.0) * milli * darcy
    r2_het = make_rock(G2, het_iso, np.linspace(0.1, 0.3, 6))
    assert r2_het.perm.shape == (6, 1)
    np.testing.assert_allclose(r2_het.perm[:, 0], het_iso)

    # 3D heterogeneous full symmetric tensor
    G3 = compute_geometry(cart_grid([2, 2, 2], [4.0, 6.0, 8.0]))
    k_full = np.outer(np.arange(1.0, 9.0), [100.0, 10.0, 5.0, 80.0, 2.0, 25.0]) * milli * darcy
    r3 = make_rock(G3, k_full, np.linspace(0.15, 0.30, 8), ntg=np.linspace(0.6, 1.0, 8))
    assert r3.perm.shape == (8, 6)
    np.testing.assert_allclose(r3.perm, k_full)

    # Zero/negative porosity triggers UserWarning
    with pytest.warns(UserWarning, match="Zero or negative porosity"):
        make_rock(G1, 1.0, [0.2, 0.0, -0.1, 0.3])


def test_perm_tensor_and_bilinear_form() -> None:
    rng = np.random.RandomState(42)

    # 1D
    G1 = cart_grid([4])
    r1 = make_rock(G1, 3.5, 0.2)
    K1, r_idx1, c_idx1 = perm_tensor(r1, 1)
    assert K1.shape == (4, 1)
    np.testing.assert_array_equal(r_idx1, [0])
    np.testing.assert_array_equal(c_idx1, [0])

    # 2D full symmetric
    G2 = cart_grid([3, 2])
    r2 = make_rock(G2, [10.0, 2.5, 7.0], 0.25)
    K2, r_idx2, c_idx2 = perm_tensor(r2, 2)
    assert K2.shape == (6, 4)
    np.testing.assert_array_equal(r_idx2, [0, 0, 1, 1])
    np.testing.assert_array_equal(c_idx2, [0, 1, 0, 1])
    x2 = rng.randn(6, 2)
    y2 = rng.randn(6, 2)
    K2_mat = np.array([[10.0, 2.5], [2.5, 7.0]])
    bilinear_2 = np.sum(x2[:, r_idx2] * K2 * y2[:, c_idx2], axis=1)
    expected_2 = np.einsum("ni,ij,nj->n", x2, K2_mat, y2)
    np.testing.assert_allclose(bilinear_2, expected_2, rtol=1e-14)

    # 3D diagonal and full symmetric
    G3 = cart_grid([2, 2, 2])
    r3_diag = make_rock(G3, [10.0, 20.0, 30.0], 0.2)
    K3d, r_idx3, c_idx3 = perm_tensor(r3_diag, 3)
    assert K3d.shape == (8, 9)
    np.testing.assert_allclose(K3d[0], [10.0, 0.0, 0.0, 0.0, 20.0, 0.0, 0.0, 0.0, 30.0])

    r3_full = make_rock(G3, [10.0, 1.5, -0.5, 20.0, 2.0, 30.0], 0.2)
    K3f, r_idx3, c_idx3 = perm_tensor(r3_full, 3)
    x3 = rng.randn(8, 3)
    y3 = rng.randn(8, 3)
    K3_mat = np.array([[10.0, 1.5, -0.5], [1.5, 20.0, 2.0], [-0.5, 2.0, 30.0]])
    bilinear_3 = np.sum(x3[:, r_idx3] * K3f * y3[:, c_idx3], axis=1)
    expected_3 = np.einsum("ni,ij,nj->n", x3, K3_mat, y3)
    np.testing.assert_allclose(bilinear_3, expected_3, rtol=1e-14)


def test_pore_volume() -> None:
    G = compute_geometry(cart_grid([2, 2], [4.0, 6.0]))  # each cell volume = 6.0
    r_no_ntg = make_rock(G, 100.0 * milli * darcy, [0.1, 0.2, 0.3, 0.4])
    np.testing.assert_allclose(pore_volume(G, r_no_ntg), [0.6, 1.2, 1.8, 2.4])

    r_ntg = make_rock(G, 100.0 * milli * darcy, [0.1, 0.2, 0.3, 0.4], ntg=[0.5, 0.5, 1.0, 0.25])
    np.testing.assert_allclose(pore_volume(G, r_ntg), [0.3, 0.6, 1.8, 0.6])

    G_nogeom = cart_grid([2, 2])
    with pytest.raises(ValueError, match="compute_geometry"):
        pore_volume(G_nogeom, r_no_ntg)


def test_rock_validation_errors() -> None:
    G2 = cart_grid([2, 2])
    with pytest.raises(ValueError):
        make_rock(G2, np.ones((4, 6)), 0.2)  # 6 components invalid in 2D
    with pytest.raises(ValueError):
        make_rock(G2, np.ones((3, 1)), 0.2)  # wrong row count
    with pytest.raises(ValueError):
        make_rock(G2, np.ones((2, 2, 1)), 0.2)  # >2D perm
    with pytest.raises(ValueError):
        make_rock(G2, 1.0, np.ones((4, 2)))  # multi-col poro
    with pytest.raises(ValueError):
        make_rock(G2, 1.0, [0.2, 0.2, 0.2])  # wrong poro len

    r2 = make_rock(G2, [1.0, 2.0], 0.2)
    with pytest.raises(ValueError):
        perm_tensor(r2, 1)  # 2-comp perm invalid in 1D
    with pytest.raises(ValueError):
        perm_tensor(r2, 4)  # unsupported dim


def test_optional_matlab_oracle_rock() -> None:
    oracle_path = Path(__file__).parent / "oracle" / "step4_oracle.mat"
    if not oracle_path.exists():
        pytest.skip("step4_oracle.mat not generated yet; run export_step4_rock.m")

    data = loadmat(oracle_path, squeeze_me=True, struct_as_record=False)
    g1 = compute_geometry(cart_grid([4], [8.0]))
    g2 = compute_geometry(cart_grid([3, 2], [6.0, 4.0]))
    g3 = compute_geometry(cart_grid([2, 2, 2], [4.0, 6.0, 8.0]))

    r1 = make_rock(g1, 100.0 * milli * darcy, 0.25)
    K1, r1_i, c1_i = perm_tensor(r1, 1)
    np.testing.assert_allclose(K1[:, 0], data["K1"], rtol=1e-14)
    np.testing.assert_array_equal(r1_i, matlab_to_py_index([data["r1_idx"]]))
    np.testing.assert_array_equal(c1_i, matlab_to_py_index([data["c1_idx"]]))
    np.testing.assert_allclose(pore_volume(g1, r1), data["pv1"], rtol=1e-14)

    r2_full = make_rock(g2, [100.0 * milli * darcy, 15.0 * milli * darcy, 40.0 * milli * darcy], 0.3, ntg=0.8)
    K2_full, r2_i, c2_i = perm_tensor(r2_full, 2)
    np.testing.assert_allclose(K2_full, data["K2_full"], rtol=1e-14)
    np.testing.assert_array_equal(r2_i, matlab_to_py_index(data["r2_idx"]))
    np.testing.assert_array_equal(c2_i, matlab_to_py_index(data["c2_idx"]))
    np.testing.assert_allclose(pore_volume(g2, r2_full), data["pv2_ntg"], rtol=1e-14)

    k3_het = np.outer(np.arange(1.0, 9.0), [100.0, 10.0, 5.0, 80.0, 2.0, 25.0]) * milli * darcy
    r3_full = make_rock(g3, k3_het, np.linspace(0.15, 0.30, 8), ntg=np.linspace(0.6, 1.0, 8))
    K3_full, r3_i, c3_i = perm_tensor(r3_full, 3)
    np.testing.assert_allclose(K3_full, data["K3_full"], rtol=1e-14)
    np.testing.assert_array_equal(r3_i, matlab_to_py_index(data["r3_idx"]))
    np.testing.assert_array_equal(c3_i, matlab_to_py_index(data["c3_idx"]))
    np.testing.assert_allclose(pore_volume(g3, r3_full), data["pv3"], rtol=1e-14)
