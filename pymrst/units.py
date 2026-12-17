"""Physical units, unit-system conversions, and gravity state matching MRST.

Ports ``core/utils/units/*.m`` and ``core/params/gravity.m`` from MRST-2026a.
All quantities inside ``pymrst`` are stored in strict SI units.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator, Union

import numpy as np

NumericLike = Union[int, float, np.number, np.ndarray]

# ---------------------------------------------------------------------------
# SI prefixes
# ---------------------------------------------------------------------------
pico: float = 1e-12
nano: float = 1e-9
micro: float = 1e-6
milli: float = 1e-3
centi: float = 1e-2
deci: float = 1e-1
kilo: float = 1e3
mega: float = 1e6
giga: float = 1e9

# ---------------------------------------------------------------------------
# SI base and derived units (all 1.0 in MRST's strict SI convention)
# ---------------------------------------------------------------------------
meter: float = 1.0
second: float = 1.0
kilogram: float = 1.0
Pascal: float = 1.0
Newton: float = 1.0
joule: float = 1.0
watt: float = 1.0
Kelvin: float = 1.0
ampere: float = 1.0
volt: float = 1.0
ohm: float = 1.0
farad: float = 1.0
siemens: float = 1.0
mol: float = 1.0

# ---------------------------------------------------------------------------
# Mass, time, pressure, viscosity, permeability, volume, force, energy, temp
# ---------------------------------------------------------------------------
gram: float = 1e-3 * kilogram
tonne: float = 1000.0 * kilogram
dalton: float = 1.66053904020e-27

minute: float = 60.0 * second
hour: float = 60.0 * minute
day: float = 24.0 * hour
year: float = 365.2425 * day

barsa: float = 1e5 * Pascal
atm: float = 101325.0 * Pascal
poise: float = 0.1 * Pascal * second

# Compute darcy using the exact formula in MRST core/utils/units/darcy.m
_mu_cp: float = centi * poise
_cm: float = centi * meter
_p_grad: float = atm / _cm
_vel: float = ((_cm ** 3) / second) / (_cm ** 2)
darcy: float = _vel * _mu_cp / _p_grad  # == 1e-7 / 101325 == 9.869232667160130e-13

dyne: float = 1e-5 * Newton

inch: float = 2.54 * centi * meter
ft: float = 0.3048 * meter
litre: float = (deci * meter) ** 3
gallon: float = 231.0 * (inch ** 3)
stb: float = 42.0 * gallon

pound: float = 0.45359237 * kilogram
lbf: float = pound * (9.80665 * meter / (second ** 2))
psia: float = lbf / (inch ** 2)

btu: float = 1054.3503
Rankine: float = 5.0 / 9.0
gal: float = 0.01  # 1 Gal = 0.01 m/s^2 (gravity acceleration, NOT gallon)
site: float = (6.00221413e23) ** -1


def _validate_unit(unit: NumericLike) -> Union[float, np.ndarray]:
    """Validate that ``unit`` is a real numeric scalar or array (not bool/str)."""
    if isinstance(unit, (bool, np.bool_, str)):
        raise TypeError(f"Unsupported 'unit' representation {type(unit).__name__!r}")
    if isinstance(unit, (int, float, np.integer, np.floating)):
        return float(unit)
    arr = np.asarray(unit)
    if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.number):
        raise TypeError(f"Unsupported 'unit' dtype {arr.dtype!r}")
    if np.iscomplexobj(arr):
        raise TypeError("Complex 'unit' values are not supported")
    return arr


def _is_scalar(val: object) -> bool:
    """Return True if ``val`` is a Python or NumPy scalar."""
    return isinstance(val, (int, float, np.number)) or (
        isinstance(val, np.ndarray) and val.ndim == 0
    )


def convert_from(q: NumericLike, unit: NumericLike) -> Union[float, np.ndarray]:
    """Convert physical quantity ``q`` from ``unit`` to strict SI (``q * unit``)."""
    u = _validate_unit(unit)
    if _is_scalar(q) and _is_scalar(u):
        return float(q) * float(u)
    return np.asarray(q) * u


def convert_to(q: NumericLike, unit: NumericLike) -> Union[float, np.ndarray]:
    """Convert physical quantity ``q`` from strict SI to ``unit`` (``q / unit``)."""
    u = _validate_unit(unit)
    if _is_scalar(q) and _is_scalar(u):
        return float(q) / float(u)
    return np.asarray(q) / u


@dataclass(frozen=True)
class UnitSystem:
    """Conversion factors from an ECLIPSE unit convention to strict SI."""

    length: float
    time: float
    press: float
    viscosity: float
    perm: float
    resvolume: float
    trans: float


def get_unit_system(name: str) -> UnitSystem:
    """Return conversion factors for ``'METRIC'``, ``'FIELD'``, ``'LAB'``, or ``'SI'``."""
    key = name.lower()
    if key == "metric":
        return UnitSystem(
            length=meter,
            time=day,
            press=barsa,
            viscosity=centi * poise,
            perm=milli * darcy,
            resvolume=meter ** 3,
            trans=centi * poise * (meter ** 3) / (day * barsa),
        )
    if key == "field":
        return UnitSystem(
            length=ft,
            time=day,
            press=psia,
            viscosity=centi * poise,
            perm=milli * darcy,
            resvolume=stb,
            trans=centi * poise * stb / (day * psia),
        )
    if key == "lab":
        cm = centi * meter
        return UnitSystem(
            length=cm,
            time=hour,
            press=atm,
            viscosity=centi * poise,
            perm=milli * darcy,
            resvolume=cm ** 3,
            trans=centi * poise * (cm ** 3) / (hour * atm),
        )
    if key == "si":
        return UnitSystem(
            length=1.0,
            time=1.0,
            press=1.0,
            viscosity=1.0,
            perm=1.0,
            resvolume=1.0,
            trans=1.0,
        )
    raise ValueError("Input unit system must be either METRIC, FIELD, LAB or SI.")


# ---------------------------------------------------------------------------
# Stateful gravity configuration (mirrors core/params/gravity.m)
# ---------------------------------------------------------------------------
_GRAVITY_G: float = 9.80665
_GRAVITY_VEC: np.ndarray = np.array([0.0, 0.0, 1.0], dtype=float)
_GRAVITY_ON: bool = False


def _reset_gravity() -> None:
    """Restore default gravity state (off, 9.80665 m/s^2 along +z)."""
    global _GRAVITY_G, _GRAVITY_VEC, _GRAVITY_ON
    _GRAVITY_G = 9.80665
    _GRAVITY_VEC = np.array([0.0, 0.0, 1.0], dtype=float)
    _GRAVITY_ON = False


def gravity(*args: object) -> np.ndarray:
    """Manage and query the global gravity vector field [m/s^2].

    Mirrors ``core/params/gravity.m``. Supported positional arguments:
    - ``'off'``/``'no'``/``'false'`` or ``False``: disable gravity.
    - ``'on'``/``'yes'``/``'true'`` or ``True``: enable gravity.
    - ``'x'``, ``'y'``, ``'z'``: set unit direction along coordinate axis.
    - ``'reset'``: restore default state (off, 9.80665 along +z).
    - Scalar real float/int: set acceleration magnitude [m/s^2].
    - 2- or 3-element real vector: set explicit gravity vector [m/s^2].
    """
    global _GRAVITY_G, _GRAVITY_VEC, _GRAVITY_ON

    for arg in args:
        if isinstance(arg, str):
            cmd = arg.lower()
            if cmd in ("off", "no", "false"):
                _GRAVITY_ON = False
            elif cmd in ("on", "yes", "true"):
                _GRAVITY_ON = True
            elif cmd == "x":
                _GRAVITY_VEC = np.array([1.0, 0.0, 0.0], dtype=float)
            elif cmd == "y":
                _GRAVITY_VEC = np.array([0.0, 1.0, 0.0], dtype=float)
            elif cmd == "z":
                _GRAVITY_VEC = np.array([0.0, 0.0, 1.0], dtype=float)
            elif cmd == "reset":
                _reset_gravity()
            else:
                raise ValueError(f"Unsupported gravity control mode {arg!r}.")
        elif isinstance(arg, (bool, np.bool_)):
            # Check bool BEFORE numeric because bool is a subclass of int in Python.
            _GRAVITY_ON = bool(arg)
        elif isinstance(arg, (int, float, np.number, list, tuple, np.ndarray)):
            arr = np.asarray(arg)
            if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.number):
                raise TypeError(
                    "Gravity control does not conform to any supported mode."
                )
            if np.iscomplexobj(arr):
                raise TypeError("Gravity vector must be real-valued.")
            flat = arr.astype(float).ravel()
            if flat.size == 1:
                vec_norm = float(np.linalg.norm(_GRAVITY_VEC))
                if not (vec_norm > 0.0):
                    raise ValueError(
                        "Gravity direction is [0, 0, 0]; call gravity('reset') first."
                    )
                _GRAVITY_G = float(flat[0])
                _GRAVITY_VEC = _GRAVITY_VEC / vec_norm
            elif flat.size == 2:
                _GRAVITY_G = 1.0
                _GRAVITY_VEC = np.array([flat[0], flat[1], 0.0], dtype=float)
            elif flat.size == 3:
                _GRAVITY_G = 1.0
                _GRAVITY_VEC = flat.copy()
            else:
                raise ValueError(
                    f"Gravity vector must have 1, 2, or 3 components, got {flat.size}."
                )
        else:
            raise TypeError("Gravity control does not conform to any supported mode.")

    if _GRAVITY_ON:
        return (_GRAVITY_G * _GRAVITY_VEC).copy()
    return np.zeros(3, dtype=float)


@contextmanager
def gravity_context(*args: object) -> Iterator[np.ndarray]:
    """Temporarily apply ``gravity(*args)`` and restore previous state on exit."""
    global _GRAVITY_G, _GRAVITY_VEC, _GRAVITY_ON
    saved_g = _GRAVITY_G
    saved_vec = _GRAVITY_VEC.copy()
    saved_on = _GRAVITY_ON
    try:
        yield gravity(*args)
    finally:
        _GRAVITY_G = saved_g
        _GRAVITY_VEC = saved_vec
        _GRAVITY_ON = saved_on


__all__ = [
    "pico",
    "nano",
    "micro",
    "milli",
    "centi",
    "deci",
    "kilo",
    "mega",
    "giga",
    "meter",
    "second",
    "kilogram",
    "Pascal",
    "Newton",
    "joule",
    "watt",
    "Kelvin",
    "ampere",
    "volt",
    "ohm",
    "farad",
    "siemens",
    "mol",
    "gram",
    "tonne",
    "dalton",
    "minute",
    "hour",
    "day",
    "year",
    "barsa",
    "atm",
    "poise",
    "darcy",
    "dyne",
    "inch",
    "ft",
    "litre",
    "gallon",
    "stb",
    "pound",
    "lbf",
    "psia",
    "btu",
    "Rankine",
    "gal",
    "site",
    "UnitSystem",
    "convert_from",
    "convert_to",
    "get_unit_system",
    "gravity",
    "gravity_context",
]
