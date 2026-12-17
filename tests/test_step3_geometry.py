"""Unit tests for Step 3: pymrst.core.geometry."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
from scipy.io import loadmat

from pymrst.core.geometry import compute_geometry, find_neighbors, find_normal_directions
from pymrst.core.grid import cart_grid, grid_cell_no, tensor_grid


def _assert_outward_normals(G) -> None:
    """Verify every face normal points from neighbors[:, 0] toward neighbors[:, 1]."""
    cno = grid_cell_no(G)
    cf = G.cells.faces[:, 0]
    sgn = 2.0 * (G.faces.neighbors[cf, 0] == cno).astype(float) - 1.0
    vec = G.faces.centroids[cf] - G.cells.centroids[cno]
    dots = np.sum(vec * G.faces.normals[cf], axis=1) * sgn
    assert np.all(dots > 0.0)


def test_geometry_1d() -> None:
    G = compute_geometry(tensor_grid([0.0, 1.0, 4.0, 10.0]))
    assert G.has_geometry
    assert "computeGeometry" in G.type
    np.testing.assert_allclose(G.cells.volumes, [1.0, 3.0, 6.0])
    np.testing.assert_allclose(G.cells.centroids, [[0.5], [2.5], [7.0]])
    np.testing.assert_allclose(G.faces.areas, np.ones(4))
    np.testing.assert_allclose(G.faces.normals, np.ones((4, 1)))
    np.testing.assert_allclose(G.faces.centroids, [[0.0], [1.0], [4.0], [10.0]])


def test_geometry_2d_planar() -> None:
    G = compute_geometry(cart_grid([3, 2], [6.0, 4.0]))
    assert G.has_geometry
    np.testing.assert_allclose(G.cells.volumes, np.full(6, 4.0))

    # Cell (0,0) center=(1,1), (1,0)=(3,1), (2,0)=(5,1), (0,1)=(1,3), ...
    expected_cc = np.array(
        [[1.0, 1.0], [3.0, 1.0], [5.0, 1.0], [1.0, 3.0], [3.0, 3.0], [5.0, 3.0]]
    )
    np.testing.assert_allclose(G.cells.centroids, expected_cc)

    # ||normals|| == areas
    np.testing.assert_allclose(
        np.linalg.norm(G.faces.normals, axis=1), G.faces.areas, rtol=1e-14
    )
    # First 8 are X-faces (length=2, normal=[2,0]); next 9 are Y-faces (length=2, normal=[0,2])
    np.testing.assert_allclose(G.faces.areas, np.full(17, 2.0))
    np.testing.assert_allclose(G.faces.normals[:8], np.tile([2.0, 0.0], (8, 1)))
    np.testing.assert_allclose(G.faces.normals[8:], np.tile([0.0, 2.0], (9, 1)))
    _assert_outward_normals(G)


def test_geometry_2d_embedded_in_3d() -> None:
    # Build a 2D grid tilted at 45 degrees in 3D space (z = x)
    G = cart_grid([2, 2], [2.0, 4.0])
    x = G.nodes.coords[:, 0]
    y = G.nodes.coords[:, 1]
    G.nodes.coords = np.column_stack([x, y, x.copy()])
    G = compute_geometry(G)

    # Each cell has dx=1 (x) -> tilted length sqrt(2), dy=2 -> area = 2*sqrt(2)
    np.testing.assert_allclose(G.cells.volumes, np.full(4, 2.0 * np.sqrt(2.0)))
    np.testing.assert_allclose(
        G.cells.centroids,
        [[0.5, 1.0, 0.5], [1.5, 1.0, 1.5], [0.5, 3.0, 0.5], [1.5, 3.0, 1.5]],
    )


def test_geometry_3d_uniform_and_block_invariance() -> None:
    G_single = compute_geometry(
        tensor_grid([0.0, 1.0, 3.0], [0.0, 2.0, 5.0, 6.0], [0.0, 2.0, 5.0]),
        max_block_size=None,
    )
    G_blocked = compute_geometry(
        tensor_grid([0.0, 1.0, 3.0], [0.0, 2.0, 5.0, 6.0], [0.0, 2.0, 5.0]),
        max_block_size=3,
    )

    np.testing.assert_allclose(G_single.cells.volumes, G_blocked.cells.volumes, rtol=1e-14)
    np.testing.assert_allclose(G_single.cells.centroids, G_blocked.cells.centroids, rtol=1e-14)
    np.testing.assert_allclose(G_single.faces.areas, G_blocked.faces.areas, rtol=1e-14)
    np.testing.assert_allclose(G_single.faces.normals, G_blocked.faces.normals, rtol=1e-14)
    np.testing.assert_allclose(G_single.faces.centroids, G_blocked.faces.centroids, rtol=1e-14)

    # Exact total volume = 3 * 6 * 5 = 90
    assert float(np.sum(G_single.cells.volumes)) == pytest.approx(90.0)
    # First cell: [0,1] x [0,2] x [0,2] -> volume = 4, centroid = [0.5, 1.0, 1.0]
    assert G_single.cells.volumes[0] == pytest.approx(4.0)
    np.testing.assert_allclose(G_single.cells.centroids[0], [0.5, 1.0, 1.0])
    np.testing.assert_allclose(
        np.linalg.norm(G_single.faces.normals, axis=1), G_single.faces.areas, rtol=1e-14
    )
    _assert_outward_normals(G_single)


def test_geometry_3d_warped_depthz_and_hingenodes() -> None:
    x = np.array([0.0, 1.0, 3.0, 6.0])
    y = np.array([0.0, 2.0, 5.0])
    z = np.array([0.0, 2.0, 6.0])
    xx, yy = np.meshgrid(x, y, indexing="ij")
    dz = 0.5 * np.sin(xx) * np.cos(yy)

    G = compute_geometry(tensor_grid(x, y, z, depthz=dz.ravel(order="F")))
    assert np.all(G.cells.volumes > 0.0)
    # Vertical columns have constant dz thickness 6 -> total volume = 6 * 5 * 6 = 180
    assert float(np.sum(G.cells.volumes)) == pytest.approx(180.0, rel=1e-12)
    # Planar vertical faces satisfy ||normals|| == areas exactly; warped Z-faces satisfy ||normals|| <= areas
    n_norms = np.linalg.norm(G.faces.normals, axis=1)
    num_planar = (x.size * (y.size - 1) + (x.size - 1) * y.size) * (z.size - 1)
    np.testing.assert_allclose(n_norms[:num_planar], G.faces.areas[:num_planar], rtol=1e-13)
    assert np.all(n_norms[num_planar:] > 0.0)
    assert np.all(n_norms[num_planar:] <= G.faces.areas[num_planar:] + 1e-14)
    _assert_outward_normals(G)

    # Test hingenodes on a flat face (planar quad center override preserves exact area)
    G_flat = cart_grid([2, 2, 2], [2.0, 2.0, 2.0])
    G_ref = compute_geometry(deepcopy(G_flat))
    hinge = {
        "faces": [0],
        "nodes": np.array([[0.0, 0.4, 0.6]]),  # shifted inside the x=0 face [0,1]x[0,1]
    }
    G_hinge = compute_geometry(G_flat, hingenodes=hinge)
    assert G_hinge.faces.areas[0] == pytest.approx(G_ref.faces.areas[0], rel=1e-14)
    np.testing.assert_allclose(G_hinge.cells.volumes, G_ref.cells.volumes, rtol=1e-14)

    with pytest.raises(ValueError):
        compute_geometry(cart_grid([2, 2]), hingenodes=hinge)


def test_find_neighbors_and_normal_directions() -> None:
    for G_orig in (
        compute_geometry(cart_grid([3, 2], [6.0, 4.0])),
        compute_geometry(cart_grid([2, 3, 2], [4.0, 9.0, 6.0])),
    ):
        G_rec = deepcopy(G_orig)
        # Deliberately flip some face node order on boundary/internal checks?
        # Here keep node order, scramble neighbors, and verify reconstruction.
        G_rec.faces.neighbors = np.full_like(G_rec.faces.neighbors, -99)
        G_rec = compute_geometry(G_rec, find_neighbors=True)

        np.testing.assert_allclose(G_rec.cells.volumes, G_orig.cells.volumes, rtol=1e-14)
        np.testing.assert_allclose(G_rec.cells.centroids, G_orig.cells.centroids, rtol=1e-14)
        np.testing.assert_allclose(G_rec.faces.areas, G_orig.faces.areas, rtol=1e-14)
        _assert_outward_normals(G_rec)


def test_optional_matlab_oracle_geometry() -> None:
    oracle_path = Path(__file__).parent / "oracle" / "step3_oracle.mat"
    if not oracle_path.exists():
        pytest.skip("step3_oracle.mat not generated yet; run export_step3_geometry.m")

    data = loadmat(oracle_path, squeeze_me=True, struct_as_record=False)
    x = np.array([0.0, 1.0, 3.0, 6.0])
    y = np.array([0.0, 2.0, 5.0])
    z = np.array([0.0, 2.0, 6.0])
    xx, yy = np.meshgrid(x, y, indexing="ij")
    dz = (0.5 * np.sin(xx) * np.cos(yy)).ravel(order="F")

    cases = [
        (compute_geometry(cart_grid([5], [10.0])), data["g1"]),
        (compute_geometry(cart_grid([3, 2], [6.0, 4.0])), data["g2"]),
        (compute_geometry(cart_grid([2, 3, 2], [4.0, 9.0, 6.0])), data["g3"]),
        (compute_geometry(tensor_grid(x, y, z, depthz=dz)), data["gw"]),
    ]

    for py_g, mat_g in cases:
        mat_fn = np.asarray(mat_g.faces.normals, dtype=float)
        mat_fc = np.asarray(mat_g.faces.centroids, dtype=float)
        mat_cc = np.asarray(mat_g.cells.centroids, dtype=float)
        if py_g.griddim == 1:
            mat_fn = mat_fn.reshape(-1, 1)
            mat_fc = mat_fc.reshape(-1, 1)
            mat_cc = mat_cc.reshape(-1, 1)

        np.testing.assert_allclose(py_g.cells.volumes, mat_g.cells.volumes, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(py_g.cells.centroids, mat_cc, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(py_g.faces.areas, mat_g.faces.areas, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(py_g.faces.normals, mat_fn, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(py_g.faces.centroids, mat_fc, rtol=1e-13, atol=1e-13)
