"""Unit tests for Step 1: pymrst.units and pymrst.utils."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from scipy.io import loadmat

import pymrst
from pymrst import units, utils
from pymrst.units import (
    Kelvin,
    Newton,
    Pascal,
    Rankine,
    ampere,
    atm,
    barsa,
    btu,
    centi,
    convert_from,
    convert_to,
    dalton,
    darcy,
    day,
    deci,
    dyne,
    farad,
    ft,
    gal,
    gallon,
    get_unit_system,
    giga,
    gram,
    gravity,
    gravity_context,
    hour,
    inch,
    joule,
    kilo,
    kilogram,
    lbf,
    litre,
    mega,
    meter,
    micro,
    milli,
    minute,
    mol,
    nano,
    ohm,
    pico,
    poise,
    pound,
    psia,
    second,
    siemens,
    site,
    stb,
    tonne,
    volt,
    watt,
    year,
)
from pymrst.utils import (
    accumarray,
    matlab_to_py_index,
    mcolon,
    py_to_matlab_index,
    rldecode,
    rlencode,
)


@pytest.fixture(autouse=True)
def _reset_gravity_between_tests():
    """Prevent gravity state leakage across tests."""
    gravity("reset")
    yield
    gravity("reset")


def test_package_exports() -> None:
    assert pymrst.__version__ == "0.1.0"
    assert pymrst.units is units
    assert pymrst.utils is utils


def test_si_prefixes_and_base_units() -> None:
    assert pico == 1e-12
    assert nano == 1e-9
    assert micro == 1e-6
    assert milli == 1e-3
    assert centi == 1e-2
    assert deci == 1e-1
    assert kilo == 1e3
    assert mega == 1e6
    assert giga == 1e9

    for base in (
        meter,
        second,
        kilogram,
        Pascal,
        Newton,
        joule,
        watt,
        Kelvin,
        ampere,
        volt,
        ohm,
        farad,
        siemens,
        mol,
    ):
        assert base == 1.0


def test_exact_mrst_non_si_constants() -> None:
    assert gram == 1e-3
    assert tonne == 1000.0
    assert dalton == 1.66053904020e-27
    assert minute == 60.0
    assert hour == 3600.0
    assert day == 86400.0
    assert year == pytest.approx(365.2425 * 86400.0, rel=1e-15)
    assert barsa == 1e5
    assert atm == 101325.0
    assert poise == 0.1
    assert darcy == pytest.approx(1e-7 / 101325.0, rel=1e-15)
    assert dyne == 1e-5
    assert inch == pytest.approx(0.0254, rel=1e-15)
    assert ft == pytest.approx(0.3048, rel=1e-15)
    assert litre == pytest.approx(1e-3, rel=1e-15)
    assert gallon == pytest.approx(231.0 * (0.0254 ** 3), rel=1e-15)
    assert stb == pytest.approx(42.0 * 231.0 * (0.0254 ** 3), rel=1e-15)
    assert pound == 0.45359237
    assert lbf == pytest.approx(0.45359237 * 9.80665, rel=1e-15)
    assert psia == pytest.approx(0.45359237 * 9.80665 / (0.0254 ** 2), rel=1e-15)
    assert btu == 1054.3503
    assert Rankine == pytest.approx(5.0 / 9.0, rel=1e-15)
    assert gal == 0.01
    assert gal != gallon
    assert site == pytest.approx(1.0 / 6.00221413e23, rel=1e-15)


def test_convert_from_and_to() -> None:
    assert convert_from(200.0, barsa) == pytest.approx(200e5)
    assert convert_to(200e5, barsa) == pytest.approx(200.0)

    arr = np.array([100.0, 200.0, 50.0])
    si = convert_from(arr, milli * darcy)
    assert isinstance(si, np.ndarray)
    np.testing.assert_allclose(convert_to(si, milli * darcy), arr, rtol=1e-15)

    p_psia = convert_to(convert_from(1.0, atm), psia)
    assert p_psia == pytest.approx(101325.0 / psia, rel=1e-15)

    for bad_unit in (True, "barsa", 1 + 2j):
        with pytest.raises(TypeError):
            convert_from(1.0, bad_unit)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            convert_to(1.0, bad_unit)  # type: ignore[arg-type]


def test_get_unit_system() -> None:
    metric = get_unit_system("metric")
    assert metric.length == meter
    assert metric.time == day
    assert metric.press == barsa
    assert metric.viscosity == pytest.approx(centi * poise)
    assert metric.perm == pytest.approx(milli * darcy)
    assert metric.resvolume == 1.0
    assert metric.trans == pytest.approx(centi * poise / (day * barsa))

    field = get_unit_system("FIELD")
    assert field.length == ft
    assert field.time == day
    assert field.press == psia
    assert field.resvolume == stb
    assert field.trans == pytest.approx(centi * poise * stb / (day * psia))

    lab = get_unit_system("Lab")
    assert lab.length == pytest.approx(0.01)
    assert lab.time == hour
    assert lab.press == atm
    assert lab.resvolume == pytest.approx(1e-6)
    assert lab.trans == pytest.approx(centi * poise * 1e-6 / (hour * atm))

    si = get_unit_system("si")
    assert (
        si.length,
        si.time,
        si.press,
        si.viscosity,
        si.perm,
        si.resvolume,
        si.trans,
    ) == (1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0)

    with pytest.raises(ValueError):
        get_unit_system("unknown")


def test_gravity_state_machine() -> None:
    # Default: off -> [0, 0, 0]
    np.testing.assert_array_equal(gravity(), [0.0, 0.0, 0.0])

    # bool True must enable gravity (not set magnitude to 1.0)
    np.testing.assert_allclose(gravity(True), [0.0, 0.0, 9.80665])
    np.testing.assert_allclose(gravity("x"), [9.80665, 0.0, 0.0])
    np.testing.assert_allclose(gravity("y"), [0.0, 9.80665, 0.0])
    np.testing.assert_allclose(gravity("z"), [0.0, 0.0, 9.80665])
    np.testing.assert_allclose(gravity(2.0), [0.0, 0.0, 2.0])
    np.testing.assert_allclose(gravity([1.0, -3.0]), [1.0, -3.0, 0.0])
    np.testing.assert_allclose(gravity([1.0, 2.0, -9.8]), [1.0, 2.0, -9.8])

    # Disable via np.bool_
    np.testing.assert_array_equal(gravity(np.bool_(False)), [0.0, 0.0, 0.0])
    np.testing.assert_allclose(gravity("yes"), [1.0, 2.0, -9.8])

    # Combined args & reset
    np.testing.assert_allclose(gravity("reset", "on", "x", 5.0), [5.0, 0.0, 0.0])

    # Zero-direction guard when setting scalar magnitude
    gravity([0.0, 0.0, 0.0])
    with pytest.raises(ValueError):
        gravity(9.81)

    gravity("reset")
    with pytest.raises(ValueError):
        gravity("invalid_mode")
    with pytest.raises(ValueError):
        gravity([1.0, 2.0, 3.0, 4.0])
    with pytest.raises(TypeError):
        gravity(1 + 1j)


def test_gravity_context() -> None:
    gravity("on", "y", 3.0)
    with gravity_context("x", 9.80665) as g_inner:
        np.testing.assert_allclose(g_inner, [9.80665, 0.0, 0.0])
        np.testing.assert_allclose(gravity(), [9.80665, 0.0, 0.0])
    np.testing.assert_allclose(gravity(), [0.0, 3.0, 0.0])


def test_rldecode_and_rlencode() -> None:
    mat = np.array(
        [
            [1, 2, 3, 4],
            [1, 2, 3, 4],
            [3, 4, 5, 6],
            [3, 3, 3, 3],
            [3, 3, 4, 5],
            [3, 3, 4, 5],
        ]
    )
    enc, cnt = rlencode(mat, axis=0)
    np.testing.assert_array_equal(
        enc, np.array([[1, 2, 3, 4], [3, 4, 5, 6], [3, 3, 3, 3], [3, 3, 4, 5]])
    )
    np.testing.assert_array_equal(cnt, np.array([2, 1, 1, 2]))
    np.testing.assert_array_equal(rldecode(enc, cnt, axis=0), mat)

    # Along axis=1 and axis=2 (3D)
    a3 = np.arange(6).reshape(1, 2, 3)
    dec_a1 = rldecode(a3, [2, 3], axis=1)
    assert dec_a1.shape == (1, 5, 3)
    enc_a1, cnt_a1 = rlencode(dec_a1, axis=1)
    np.testing.assert_array_equal(enc_a1, a3)
    np.testing.assert_array_equal(cnt_a1, [2, 3])

    # Scalar repeat count and zero repeat count
    np.testing.assert_array_equal(rldecode([10, 20], 3), [10, 10, 10, 20, 20, 20])
    np.testing.assert_array_equal(rldecode([10, 20, 30], [2, 0, 1]), [10, 10, 30])

    # Consecutive NaNs compressed as equal
    arr_nan = np.array([1.0, np.nan, np.nan, 2.0, np.nan])
    enc_n, cnt_n = rlencode(arr_nan)
    np.testing.assert_array_equal(cnt_n, [1, 2, 1, 1])
    assert np.isnan(enc_n[1]) and np.isnan(enc_n[3])

    # Empty array
    enc_e, cnt_e = rlencode(np.empty((0, 3)))
    assert enc_e.shape == (0, 3)
    assert cnt_e.size == 0

    with pytest.raises(ValueError):
        rldecode([1, 2], [-1, 1])
    with pytest.raises(ValueError):
        rldecode([1, 2], [1, 2, 3])


def test_mcolon() -> None:
    # Integer inputs -> np.intp usable directly for indexing
    res_int = mcolon([1, 5, 10], [3, 4, 12])
    assert res_int.dtype == np.intp
    np.testing.assert_array_equal(res_int, [1, 2, 3, 10, 11, 12])
    arr = np.arange(20)
    np.testing.assert_array_equal(arr[res_int], res_int)

    # Scalar broadcasting & empty ranges
    np.testing.assert_array_equal(mcolon(1, [2, 0, 3]), [1, 2, 1, 2, 3])
    assert mcolon([5, 6], [2, 3]).size == 0
    assert mcolon([], []).size == 0

    # Strides (positive, negative, zero, float)
    res_pos = mcolon([1, 10], [7, 14], [2, 3])
    assert res_pos.dtype == np.intp
    np.testing.assert_array_equal(res_pos, [1, 3, 5, 7, 10, 13])

    res_neg = mcolon([10, 5], [2, 5], [-3, -1])
    assert res_neg.dtype == np.intp
    np.testing.assert_array_equal(res_neg, [10, 7, 4, 5])

    assert mcolon([1, 2], [5, 6], 0).size == 0

    res_flt = mcolon([0.0, 1.5], [1.0, 2.75], [0.25, 0.5])
    assert res_flt.dtype == np.float64
    np.testing.assert_allclose(res_flt, [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5])

    with pytest.raises(ValueError):
        mcolon([1, 2], [3, 4, 5])


def test_accumarray() -> None:
    np.testing.assert_allclose(accumarray([0, 2, 0, 3], [1.5, 2.0, 2.5, 4.0]), [4.0, 0.0, 2.0, 4.0])
    np.testing.assert_allclose(accumarray([0, 0, 2], 1.0, size=5), [2.0, 0.0, 1.0, 0.0, 0.0])
    np.testing.assert_allclose(accumarray([], [], size=3), [0.0, 0.0, 0.0])

    with pytest.raises(ValueError):
        accumarray([-1, 0], [1.0, 2.0])
    with pytest.raises(ValueError):
        accumarray([0, 1], [1.0])
    with pytest.raises(ValueError):
        accumarray([0, 4], [1.0, 2.0], size=3)


def test_index_conversion_helpers() -> None:
    m_idx = np.array([[1, 2], [0, 5]])
    p_idx = matlab_to_py_index(m_idx, sentinel_zero=True)
    np.testing.assert_array_equal(p_idx, [[0, 1], [-1, 4]])
    np.testing.assert_array_equal(
        py_to_matlab_index(p_idx, sentinel_neg_one=True), m_idx
    )

    with pytest.raises(ValueError):
        matlab_to_py_index([0, 1], sentinel_zero=False)
    with pytest.raises(ValueError):
        py_to_matlab_index([-1, 0], sentinel_neg_one=False)
    with pytest.raises(ValueError):
        py_to_matlab_index([-2, 0], sentinel_neg_one=True)


def test_optional_matlab_oracle() -> None:
    oracle_path = Path(__file__).parent / "oracle" / "step1_oracle.mat"
    if not oracle_path.exists():
        pytest.skip("step1_oracle.mat not generated yet; run export_step1_units_utils.m")

    data = loadmat(oracle_path, squeeze_me=True, struct_as_record=False)
    u_const = data["u_const"]
    for name in (
        "pico", "nano", "micro", "milli", "centi", "deci", "kilo", "mega", "giga",
        "meter", "second", "kilogram", "Pascal", "Newton", "joule", "watt",
        "Kelvin", "ampere", "volt", "ohm", "farad", "siemens", "mol",
        "gram", "tonne", "dalton", "minute", "hour", "day", "year",
        "barsa", "atm", "poise", "darcy", "dyne", "inch", "ft", "litre",
        "gallon", "stb", "pound", "lbf", "psia", "btu", "Rankine", "gal", "site",
    ):
        assert getattr(units, name) == pytest.approx(float(getattr(u_const, name)), rel=1e-14)

    for sys_key, mat_key in (
        ("metric", "sys_metric"),
        ("field", "sys_field"),
        ("lab", "sys_lab"),
        ("si", "sys_si"),
    ):
        py_sys = get_unit_system(sys_key)
        mat_sys = data[mat_key]
        for field in ("length", "time", "press", "viscosity", "perm", "resvolume", "trans"):
            assert getattr(py_sys, field) == pytest.approx(
                float(getattr(mat_sys, field)), rel=1e-14
            )

    np.testing.assert_allclose(mcolon([1, 5, 10], [3, 4, 12]), data["mc_unit"])
    np.testing.assert_allclose(mcolon([1, 10], [7, 14], [2, 3]), data["mc_pos"])
    np.testing.assert_allclose(mcolon([10, 5], [2, 5], [-3, -1]), data["mc_neg"])
    np.testing.assert_allclose(mcolon([0.0, 1.5], [1.0, 2.75], [0.25, 0.5]), data["mc_flt"])
