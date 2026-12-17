"""Unit tests for Step 2: pymrst.core.grid."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from scipy.io import loadmat

from pymrst.core.grid import (
    FACE_BOTTOM,
    FACE_EAST,
    FACE_NORTH,
    FACE_SOUTH,
    FACE_TOP,
    FACE_WEST,
    cart_grid,
    grid_cell_faces,
    grid_cell_no,
    grid_face_nodes,
    grid_logical_indices,
    tensor_grid,
)
from pymrst.utils import matlab_to_py_index


def _assert_neighbor_tag_invariant(G) -> None:
    """Odd tags (W/S/T) must sit on neighbors[:, 1]; even tags (E/N/B) on [:, 0]."""
    cno = grid_cell_no(G)
    faces = G.cells.faces[:, 0]
    tags = G.cells.faces[:, 1]
    neigh = G.faces.neighbors[faces]

    odd = (tags % 2) == 1
    even = (tags % 2) == 0
    np.testing.assert_array_equal(neigh[odd, 1], cno[odd])
    np.testing.assert_array_equal(neigh[even, 0], cno[even])


def test_cart_grid_1d_structure() -> None:
    G = cart_grid([5], [10.0])
    assert G.griddim == 1
    assert G.cart_dims == (5,)
    assert G.type == ["tensorGrid", "cartGrid"]
    assert not G.has_geometry
    assert G.cells.num == 5
    assert G.nodes.num == 6
    assert G.faces.num == 6
    assert G.nodes.coords.shape == (6, 1)
    np.testing.assert_allclose(G.nodes.coords[:, 0], [0.0, 2.0, 4.0, 6.0, 8.0, 10.0])
    np.testing.assert_array_equal(
        G.faces.neighbors,
        [[-1, 0], [0, 1], [1, 2], [2, 3], [3, 4], [4, -1]],
    )
    _assert_neighbor_tag_invariant(G)


def test_cart_grid_2d_structure_and_orientation() -> None:
    G = cart_grid([3, 2], [6.0, 4.0])
    assert G.griddim == 2
    assert G.cart_dims == (3, 2)
    assert G.cells.num == 6
    assert G.nodes.num == 12
    assert G.faces.num == 4 * 2 + 3 * 3  # numFX=8, numFY=9 -> 17
    assert G.cells.faces.shape == (24, 2)
    np.testing.assert_array_equal(
        G.cells.faces[:4, 1], [FACE_WEST, FACE_SOUTH, FACE_EAST, FACE_NORTH]
    )
    _assert_neighbor_tag_invariant(G)

    # Check 2D face-node orientation: edge vector (n2 - n1) -> normal [dy, -dx]
    fn = G.faces.nodes.reshape(-1, 2)
    e = G.nodes.coords[fn[:, 1]] - G.nodes.coords[fn[:, 0]]
    normals = np.column_stack([e[:, 1], -e[:, 0]])
    # First 8 are X-faces (+x), next 9 are Y-faces (+y)
    assert np.all(normals[:8, 0] > 0.0)
    np.testing.assert_allclose(normals[:8, 1], 0.0)
    assert np.all(normals[8:, 1] > 0.0)
    np.testing.assert_allclose(normals[8:, 0], 0.0)


def test_cart_grid_3d_structure_and_orientation() -> None:
    G = cart_grid([2, 3, 2], [4.0, 9.0, 6.0])
    assert G.griddim == 3
    assert G.cart_dims == (2, 3, 2)
    assert G.cells.num == 12
    assert G.nodes.num == 3 * 4 * 3  # 36
    # numFX = 3*3*2=18, numFY = 2*4*2=16, numFZ = 2*3*3=18 -> 52
    assert G.faces.num == 52
    assert G.cells.faces.shape == (72, 2)
    np.testing.assert_array_equal(
        G.cells.faces[:6, 1],
        [FACE_WEST, FACE_EAST, FACE_SOUTH, FACE_NORTH, FACE_TOP, FACE_BOTTOM],
    )
    _assert_neighbor_tag_invariant(G)

    # Check 3D face-node right-hand-rule orientation
    fn = G.faces.nodes.reshape(-1, 4)
    v1 = G.nodes.coords[fn[:, 1]] - G.nodes.coords[fn[:, 0]]
    v2 = G.nodes.coords[fn[:, 2]] - G.nodes.coords[fn[:, 0]]
    cross_n = np.cross(v1, v2)
    assert np.all(cross_n[:18, 0] > 0.0)
    assert np.all(cross_n[18:34, 1] > 0.0)
    assert np.all(cross_n[34:, 2] > 0.0)


def test_tensor_grid_depthz_cellnodes_and_sanitization() -> None:
    dz = np.arange(1, 13, dtype=float)  # (4, 3) in Fortran order
    G = tensor_grid(
        [0.0, 1.0, 3.0, 6.0],
        [0.0, 2.0, 5.0],
        [100.0, 102.0, 106.0],
        depthz=dz,
        cellnodes=True,
    )
    assert G.type == ["tensorGrid"]
    assert G.cart_dims == (3, 2, 2)
    assert G.cell_nodes is not None
    assert G.cell_nodes.shape == (12, 8)
    # First node of cell (0,0,0) is node 0 -> z = 100 + dz[0] = 101
    assert G.nodes.coords[0, 2] == pytest.approx(101.0)
    # Node (3, 2, 0): index 3 + 4*2 = 11 -> z = 100 + 12 = 112
    assert G.nodes.coords[11, 2] == pytest.approx(112.0)

    # 1D and 2D cellnodes
    G1 = tensor_grid([0.0, 1.0, 3.0], cellnodes=True)
    assert G1.cell_nodes is not None and G1.cell_nodes.shape == (2, 1)
    G2 = tensor_grid([0.0, 1.0, 3.0], [0.0, 2.0, 5.0], cellnodes=True)
    assert G2.cell_nodes is not None and G2.cell_nodes.shape == (4, 4)

    # Non-monotone axis triggers warning and truncates
    with pytest.warns(UserWarning, match="Nonmonotone x-data"):
        G_bad = tensor_grid([0.0, 2.0, 1.0, 3.0])
    assert G_bad.cart_dims == (2,)
    np.testing.assert_allclose(G_bad.nodes.coords[:, 0], [0.0, 2.0, 3.0])


def test_grid_query_helpers() -> None:
    G = cart_grid([2, 3, 2])

    cno = grid_cell_no(G)
    assert cno.shape == (72,)
    assert np.all(cno[:6] == 0)
    assert np.all(cno[6:12] == 1)

    cno_sub = grid_cell_no(G, [2, 7])
    assert cno_sub.shape == (12,)
    assert np.all(cno_sub[:6] == 0)
    assert np.all(cno_sub[6:] == 1)

    i, j, k = grid_logical_indices(G)
    # I fastest, J middle, K slowest
    np.testing.assert_array_equal(i, np.tile([0, 1], 6))
    np.testing.assert_array_equal(j, np.tile([0, 0, 1, 1, 2, 2], 2))
    np.testing.assert_array_equal(k, np.repeat([0, 1], 6))

    i_sub, j_sub, k_sub = grid_logical_indices(G, [1, 7])
    np.testing.assert_array_equal(i_sub, [1, 1])
    np.testing.assert_array_equal(j_sub, [0, 0])
    np.testing.assert_array_equal(k_sub, [0, 1])

    cf, cpos = grid_cell_faces(G, [1, 4])
    np.testing.assert_array_equal(cpos, [0, 6, 12])
    np.testing.assert_array_equal(cf[:6], G.cells.faces[6:12, 0])
    np.testing.assert_array_equal(cf[6:], G.cells.faces[24:30, 0])

    fn, fpos = grid_face_nodes(G, [0, 9])
    np.testing.assert_array_equal(fpos, [0, 4, 8])
    np.testing.assert_array_equal(fn[:4], G.faces.nodes[0:4])
    np.testing.assert_array_equal(fn[4:], G.faces.nodes[36:40])


def test_grid_validation_errors() -> None:
    with pytest.raises(ValueError):
        cart_grid([0, 2])
    with pytest.raises(ValueError):
        cart_grid([2, 2, 2, 2])
    with pytest.raises(ValueError):
        cart_grid([2, 3], [1.0])
    with pytest.raises(ValueError):
        cart_grid([2, 3], [1.0, -2.0])
    with pytest.raises(ValueError):
        tensor_grid([0.0, 1.0], [0.0, 1.0], [0.0, 1.0], depthz=[1.0, 2.0])
    with pytest.raises(ValueError):
        tensor_grid([0.0, 1.0], depthz=[1.0])

    G = cart_grid([2, 2])
    with pytest.raises(ValueError):
        grid_cell_no(G, [])
    with pytest.raises(ValueError):
        grid_cell_no(G, [4])
    with pytest.raises(ValueError):
        grid_face_nodes(G, [-1])


def test_optional_matlab_oracle_grid() -> None:
    oracle_path = Path(__file__).parent / "oracle" / "step2_oracle.mat"
    if not oracle_path.exists():
        pytest.skip("step2_oracle.mat not generated yet; run export_step2_grid.m")

    data = loadmat(oracle_path, squeeze_me=True, struct_as_record=False)

    cases = [
        (cart_grid([5], [10.0]), data["g1"]),
        (cart_grid([3, 2], [6.0, 4.0]), data["g2"]),
        (cart_grid([2, 3, 2], [4.0, 9.0, 6.0]), data["g3"]),
        (
            tensor_grid(
                [0.0, 1.0, 3.0, 6.0],
                [0.0, 2.0, 5.0],
                [100.0, 102.0, 106.0],
                depthz=np.arange(1, 13, dtype=float),
            ),
            data["gt"],
        ),
        (cart_grid([2, 3, 2], [4.0, 9.0, 6.0], cellnodes=True), data["g3cn"]),
    ]

    for py_g, mat_g in cases:
        assert py_g.cells.num == int(mat_g.cells.num)
        assert py_g.faces.num == int(mat_g.faces.num)
        assert py_g.nodes.num == int(mat_g.nodes.num)

        mat_coords = np.asarray(mat_g.nodes.coords, dtype=np.float64)
        if py_g.griddim == 1:
            mat_coords = mat_coords.reshape(-1, 1)
        np.testing.assert_allclose(py_g.nodes.coords, mat_coords, rtol=1e-14, atol=1e-14)

        np.testing.assert_array_equal(
            py_g.cells.face_pos, matlab_to_py_index(mat_g.cells.facePos)
        )
        np.testing.assert_array_equal(
            py_g.cells.faces[:, 0], matlab_to_py_index(mat_g.cells.faces[:, 0])
        )
        np.testing.assert_array_equal(py_g.cells.faces[:, 1], mat_g.cells.faces[:, 1])
        np.testing.assert_array_equal(
            py_g.faces.node_pos, matlab_to_py_index(mat_g.faces.nodePos)
        )
        np.testing.assert_array_equal(
            py_g.faces.nodes, matlab_to_py_index(mat_g.faces.nodes)
        )
        np.testing.assert_array_equal(
            py_g.faces.neighbors,
            matlab_to_py_index(mat_g.faces.neighbors, sentinel_zero=True),
        )
        if py_g.cell_nodes is not None:
            np.testing.assert_array_equal(
                py_g.cell_nodes, matlab_to_py_index(mat_g.cellNodes)
            )
