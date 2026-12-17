"""Eclipse ``.DATA`` / ``.INC`` / ``.GRDECL`` input deck reader and unit converter.

Ports ``model-io/deckformat/deckinput/{readEclipseDeck,readGRID,readPROPS,readREGIONS,readSOLUTION,readSCHEDULE,readWellKW,applyOperator,convertDeckUnits}.m``
and ``model-io/deckformat/deckinput/readGRDECL.m`` from MRST-2026a.
"""

from __future__ import annotations

import copy
import datetime as _dt
import re
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np

from pymrst.units import (
    atm,
    barsa,
    centi,
    darcy,
    day,
    ft,
    gram,
    hour,
    kilogram,
    meter,
    milli,
    poise,
    pound,
    psia,
    stb,
)

ArrayLike = Any

_MONTH_MAP = {
    "JAN": 1,
    "FEB": 2,
    "MAR": 3,
    "APR": 4,
    "MAY": 5,
    "JUN": 6,
    "JUL": 7,
    "JLY": 7,
    "AUG": 8,
    "SEP": 9,
    "OCT": 10,
    "NOV": 11,
    "DEC": 12,
}

_SECTION_NAMES = {
    "RUNSPEC",
    "GRID",
    "EDIT",
    "PROPS",
    "REGIONS",
    "SOLUTION",
    "SUMMARY",
    "SCHEDULE",
    "END",
}

_UNIT_SYSTEMS = ("METRIC", "FIELD", "LAB", "SI")

_GRID_BOX_ARRAYS = {
    "DX",
    "DY",
    "DZ",
    "DEPTH",
    "TOPS",
    "ACTNUM",
    "PORO",
    "NTG",
    "MULTPV",
    "PERMX",
    "PERMXY",
    "PERMXZ",
    "PERMYX",
    "PERMY",
    "PERMYZ",
    "PERMZX",
    "PERMZY",
    "PERMZ",
    "PERMXX",
    "PERMYY",
    "PERMZZ",
    "MULTX",
    "MULTX-",
    "MULTY",
    "MULTY-",
    "MULTZ",
    "MULTZ-",
    "FLUXNUM",
    "MULTNUM",
    "OPERNUM",
    "PINCHNUM",
}

_OPERATORS = {"ADD", "COPY", "EQUALS", "MAXVALUE", "MINVALUE", "MULTIPLY"}


def _parse_float(token: str) -> float:
    """Parse Eclipse/Fortran float literal (supports ``D``/``d`` exponents)."""
    cleaned = token.strip().replace("d", "e").replace("D", "e")
    return float(cleaned)


def _strip_quotes(token: str) -> str:
    if len(token) >= 2 and token[0] == token[-1] and token[0] in ("'", '"'):
        return token[1:-1]
    return token


def _tokenize_line(line: str) -> List[str]:
    """Tokenize a single line, stripping ``--`` comments outside quotes."""
    tokens: List[str] = []
    n = len(line)
    i = 0
    while i < n:
        ch = line[i]
        if ch.isspace() or ch == ",":
            i += 1
            continue
        if ch == "-" and i + 1 < n and line[i + 1] == "-":
            break
        if ch == "/":
            tokens.append("/")
            i += 1
            continue
        if ch in ("'", '"'):
            quote = ch
            j = i + 1
            while j < n and line[j] != quote:
                j += 1
            if j < n:
                j += 1
            tokens.append(line[i:j])
            i = j
            continue
        j = i
        while j < n:
            c = line[j]
            if c.isspace() or c in (",", "/") or (c == "-" and j + 1 < n and line[j + 1] == "-"):
                break
            j += 1
        tokens.append(line[i:j])
        i = j
    return tokens


class _TokenStream:
    """Recursive Eclipse token stream supporting ``INCLUDE`` and pushback."""

    def __init__(self, path: Path) -> None:
        self._stack: List[Tuple[Path, List[str], int]] = []
        self._pushback: List[str] = []
        self._push_file(path)

    def _push_file(self, path: Path) -> None:
        text = path.read_text(encoding="utf-8", errors="replace")
        raw_tokens: List[str] = []
        for line in text.splitlines():
            raw_tokens.extend(_tokenize_line(line))
        self._stack.append((path.parent, raw_tokens, 0))

    def _next_raw(self) -> Optional[str]:
        if self._pushback:
            return self._pushback.pop()
        while self._stack:
            base_dir, toks, idx = self._stack[-1]
            if idx >= len(toks):
                self._stack.pop()
                continue
            self._stack[-1] = (base_dir, toks, idx + 1)
            tok = toks[idx]
            if tok.upper() == "INCLUDE":
                inc_toks = self._read_raw_record()
                if not inc_toks:
                    raise ValueError(f"Empty INCLUDE specification in {base_dir}.")
                inc_name = _strip_quotes(inc_toks[0])
                inc_path = (base_dir / inc_name).resolve()
                if not inc_path.is_file():
                    raise FileNotFoundError(f"INCLUDE file not found: {inc_path}")
                self._push_file(inc_path)
                continue
            return tok
        return None

    def _read_raw_record(self) -> List[str]:
        out: List[str] = []
        while self._stack:
            base_dir, toks, idx = self._stack[-1]
            if idx >= len(toks):
                self._stack.pop()
                continue
            self._stack[-1] = (base_dir, toks, idx + 1)
            tok = toks[idx]
            if tok == "/":
                return out
            out.append(tok)
        return out

    def unread(self, tok: str) -> None:
        self._pushback.append(tok)

    def next_keyword(self) -> Optional[str]:
        while True:
            tok = self._next_raw()
            if tok is None:
                return None
            if tok == "/":
                continue
            return _strip_quotes(tok).upper()

    def read_record_tokens(self) -> List[str]:
        """Read raw tokens until ``/``."""
        items: List[str] = []
        while True:
            tok = self._next_raw()
            if tok is None or tok == "/":
                return items
            items.append(tok)

    def read_defaulted_record(self, template: Sequence[str]) -> List[str]:
        """Read one ``/``-terminated record expanding ``N*`` defaults and ``N*val`` repeats."""
        out = list(template)
        raw = self.read_record_tokens()
        pos = 0
        m = len(out)
        for tok in raw:
            if pos >= m:
                break
            m_rep = re.fullmatch(r"(\d+)\*(.*)", tok)
            if m_rep:
                cnt = int(m_rep.group(1))
                val = m_rep.group(2)
                if val == "":
                    pos += cnt
                else:
                    clean_val = _strip_quotes(val)
                    for _ in range(cnt):
                        if pos < m:
                            out[pos] = clean_val
                            pos += 1
            else:
                out[pos] = _strip_quotes(tok)
                pos += 1
        return out

    def read_defaulted_kw(
        self,
        template: Sequence[str],
        *,
        nrec: Optional[int] = None,
    ) -> List[List[str]]:
        """Read multiple ``/``-terminated records until empty record or ``nrec`` rows."""
        rows: List[List[str]] = []
        if nrec is not None:
            for _ in range(nrec):
                rows.append(self.read_defaulted_record(template))
            return rows

        while True:
            raw = self.read_record_tokens()
            if not raw:
                break
            out = list(template)
            pos = 0
            m = len(out)
            for tok in raw:
                if pos >= m:
                    break
                m_rep = re.fullmatch(r"(\d+)\*(.*)", tok)
                if m_rep:
                    cnt = int(m_rep.group(1))
                    val = m_rep.group(2)
                    if val == "":
                        pos += cnt
                    else:
                        clean_val = _strip_quotes(val)
                        for _ in range(cnt):
                            if pos < m:
                                out[pos] = clean_val
                                pos += 1
                else:
                    out[pos] = _strip_quotes(tok)
                    pos += 1
            rows.append(out)
        return rows

    def read_numeric_vector(self) -> np.ndarray:
        """Read numeric array up to ``/`` expanding ``N*val`` repeats."""
        vals: List[float] = []
        for tok in self.read_record_tokens():
            m_rep = re.fullmatch(r"(\d+)\*(.+)", tok)
            if m_rep:
                cnt = int(m_rep.group(1))
                val = _parse_float(m_rep.group(2))
                vals.extend([val] * cnt)
            else:
                vals.append(_parse_float(tok))
        return np.asarray(vals, dtype=np.float64)

    def read_table_list(self, ntabs: int, ncols: int) -> List[np.ndarray]:
        """Read ``ntabs`` slash-terminated table blocks of ``ncols`` columns."""
        tables: List[np.ndarray] = []
        for _ in range(ntabs):
            arr = self.read_numeric_vector()
            if arr.size % ncols != 0:
                raise ValueError(
                    f"Table data count ({arr.size}) not divisible by {ncols} columns."
                )
            tables.append(arr.reshape((-1, ncols)))
        return tables


def _box_indices(dims: Tuple[int, int, int], box: Sequence[int]) -> np.ndarray:
    """Convert 1-based inclusive box ``[i1, i2, j1, j2, k1, k2]`` to Fortran 0-based indices."""
    nx, ny, nz = dims
    i1, i2, j1, j2, k1, k2 = [int(v) for v in box]
    ii, jj, kk = np.meshgrid(
        np.arange(i1 - 1, i2, dtype=np.intp),
        np.arange(j1 - 1, j2, dtype=np.intp),
        np.arange(k1 - 1, k2, dtype=np.intp),
        indexing="ij",
    )
    return (ii + nx * (jj + ny * kk)).ravel(order="F")


def _apply_operator(
    section: Dict[str, Any],
    stream: _TokenStream,
    kw: str,
    dims: Tuple[int, int, int],
    box: Sequence[int],
) -> None:
    """Apply Eclipse array operators (ADD, COPY, EQUALS, MAXVALUE, MINVALUE, MULTIPLY)."""
    nc = int(np.prod(dims))
    cur_box = list(box)
    while True:
        raw = stream.read_record_tokens()
        if not raw:
            break
        tmpl = ["", "1"] + [str(v) for v in cur_box]
        pos = 0
        rec = list(tmpl)
        for tok in raw:
            if pos >= len(rec):
                break
            m_rep = re.fullmatch(r"(\d+)\*(.*)", tok)
            if m_rep:
                cnt = int(m_rep.group(1))
                val = m_rep.group(2)
                if val == "":
                    pos += cnt
                else:
                    clean_val = _strip_quotes(val)
                    for _ in range(cnt):
                        if pos < len(rec):
                            rec[pos] = clean_val
                            pos += 1
            else:
                rec[pos] = _strip_quotes(tok)
                pos += 1

        target = rec[0].upper()
        arg = rec[1]
        cur_box = [int(float(v)) for v in rec[2:8]]
        idx = _box_indices(dims, cur_box)

        if target not in section:
            if kw == "ADD":
                section[target] = np.zeros(nc, dtype=np.float64)
            elif kw == "MULTIPLY":
                section[target] = np.ones(nc, dtype=np.float64)
            elif kw == "EQUALS":
                section[target] = (
                    np.ones(nc, dtype=np.float64)
                    if target.startswith("MULT")
                    else np.full(nc, np.nan, dtype=np.float64)
                )

        if kw == "ADD":
            section[target][idx] += _parse_float(arg)
        elif kw == "MULTIPLY":
            section[target][idx] *= _parse_float(arg)
        elif kw == "EQUALS":
            section[target][idx] = _parse_float(arg)
        elif kw == "COPY":
            dst = arg.upper()
            if dst not in section:
                section[dst] = np.zeros(max(nc, section[target].size), dtype=np.float64)
            section[dst][idx] = section[target][idx]
        elif kw == "MAXVALUE":
            if target in section:
                val = _parse_float(arg)
                arr = section[target][idx]
                arr = np.where(np.isnan(arr), val, np.minimum(arr, val))
                section[target][idx] = arr
        elif kw == "MINVALUE":
            if target in section:
                val = _parse_float(arg)
                arr = section[target][idx]
                arr = np.where(np.isnan(arr), val, np.maximum(arr, val))
                section[target][idx] = arr


def _default_date() -> _dt.datetime:
    return _dt.datetime(1983, 1, 1)


def _parse_eclipse_date(tokens: Sequence[str]) -> _dt.datetime:
    day_val = int(float(tokens[0]))
    month_str = _strip_quotes(tokens[1]).upper()[:3]
    year_val = int(float(tokens[2]))
    return _dt.datetime(year_val, _MONTH_MAP[month_str], day_val)


def _key_field_name(kw: str) -> str:
    """Convert Eclipse keyword like ``MULTX-`` to ``MULTX_`` when storing."""
    return kw.replace("-", "_")


def _default_control(prev: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    ctrl: Dict[str, Any] = {
        "WELSPECS": [],
        "COMPDAT": [],
        "WCONINJ": [],
        "WCONINJE": [],
        "WCONINJH": [],
        "WCONPROD": [],
        "WCONHIST": [],
        "WPIMULT": [],
        "RPTSCHED": [],
        "RPTRST": [],
    }
    if prev is not None:
        for k in ("WELSPECS", "COMPDAT", "WCONINJ", "WCONINJE", "WCONINJH", "WCONPROD", "WCONHIST"):
            ctrl[k] = [list(row) for row in prev[k]]
    return ctrl


def _expand_wildcard_rows(rows: List[List[Any]], well_names: Sequence[str]) -> List[List[Any]]:
    expanded: List[List[Any]] = []
    for row in rows:
        pat = str(row[0])
        if "*" in pat:
            rx = re.compile("^" + re.escape(pat).replace(r"\*", ".*") + "$")
            for wn in well_names:
                if rx.match(wn):
                    nr = list(row)
                    nr[0] = wn
                    expanded.append(nr)
        else:
            expanded.append(row)
    return expanded


def _assign_well_control_rows(
    ctrl: Dict[str, Any], kw: str, rows: List[List[Any]]
) -> None:
    if not rows:
        return
    known = [r[0] for r in ctrl["WELSPECS"]]
    rows = _expand_wildcard_rows(rows, known)
    # Deduplicate keeping last record for each well
    seen: Dict[str, List[Any]] = {}
    for row in rows:
        seen[str(row[0])] = row
    dedup = list(seen.values())
    names = {str(r[0]) for r in dedup}

    exclude = ("WCONINJ", "WCONINJE", "WCONINJH", "WCONPROD", "WCONHIST")
    for k in exclude:
        ctrl[k] = [r for r in ctrl[k] if str(r[0]) not in names]
    ctrl[kw].extend(dedup)


def read_eclipse_deck(path: Union[str, Path]) -> Dict[str, Any]:
    """Read an Eclipse ``.DATA`` input file (with ``INCLUDE`` expansion).

    Ports ``readEclipseDeck.m`` from MRST-2026a. Returns dictionary with keys
    ``RUNSPEC``, ``GRID``, ``PROPS``, ``REGIONS``, ``SOLUTION``, ``SCHEDULE``,
    and ``UnhandledKeywords``.
    """
    file_path = Path(path).resolve()
    if not file_path.is_file():
        raise FileNotFoundError(f"Deck file not found: {file_path}")

    stream = _TokenStream(file_path)
    deck: Dict[str, Any] = {
        "RUNSPEC": {},
        "GRID": {},
        "PROPS": {},
        "REGIONS": {},
        "SOLUTION": {},
        "SCHEDULE": {"control": [], "step": {"val": [], "control": []}},
        "UnhandledKeywords": [],
    }

    section: Optional[str] = None
    dims: Optional[Tuple[int, int, int]] = None
    box: Optional[List[int]] = None
    start_date = _default_date()

    # Schedule state
    schd_ctrl = _default_control()
    def_ctrl = False
    cno = 0
    prev_date = start_date

    while True:
        kw = stream.next_keyword()
        if kw is None or kw == "END":
            break

        if kw in _SECTION_NAMES:
            if kw == "SUMMARY":
                # Skip summary keywords until SCHEDULE or END
                while True:
                    sk = stream.next_keyword()
                    if sk is None or sk == "END":
                        kw = "END"
                        break
                    if sk == "SCHEDULE":
                        section = "SCHEDULE"
                        prev_date = deck["RUNSPEC"].get("START", start_date)
                        break
                if kw == "END":
                    break
                continue
            section = kw
            if section == "SCHEDULE":
                prev_date = deck["RUNSPEC"].get("START", start_date)
            continue

        if kw in ("ECHO", "NOECHO"):
            continue

        # ------------------------------------------------------------------
        # RUNSPEC
        # ------------------------------------------------------------------
        if section == "RUNSPEC":
            rs = deck["RUNSPEC"]
            if kw in _UNIT_SYSTEMS or kw in ("WATER", "OIL", "GAS", "DISGAS", "VAPOIL", "UNIFOUT", "FMTOUT"):
                rs[kw] = True
            elif kw == "TITLE":
                rec = stream.read_record_tokens()
                rs["TITLE"] = " ".join(rec)
            elif kw == "DIMENS":
                vals = stream.read_defaulted_record(["1", "1", "1"])
                dims = (int(float(vals[0])), int(float(vals[1])), int(float(vals[2])))
                rs["DIMENS"] = np.array(dims, dtype=np.intp)
                rs["cartDims"] = dims
                box = [1, dims[0], 1, dims[1], 1, dims[2]]
            elif kw == "TABDIMS":
                tmpl = ["1"] * 12
                vals = stream.read_defaulted_record(tmpl)
                rs["TABDIMS"] = np.array([int(float(v)) for v in vals], dtype=np.intp)
            elif kw == "EQLDIMS":
                tmpl = ["1", "100", "20", "1", "20"]
                vals = stream.read_defaulted_record(tmpl)
                rs["EQLDIMS"] = np.array([int(float(v)) for v in vals], dtype=np.intp)
            elif kw == "REGDIMS":
                vals = stream.read_defaulted_record(["1", "1", "0", "0", "0", "1"])
                rs["REGDIMS"] = np.array([int(float(v)) for v in vals], dtype=np.intp)
            elif kw == "WELLDIMS":
                vals = stream.read_defaulted_record(["0"] * 12)
                rs["WELLDIMS"] = np.array([int(float(v)) for v in vals], dtype=np.intp)
            elif kw == "START":
                toks = stream.read_record_tokens()
                if len(toks) >= 3:
                    start_date = _parse_eclipse_date(toks)
                    rs["START"] = start_date
            elif kw in ("NUMRES", "VFPPDIMS", "VFPIDIMS", "AQUDIMS", "NSTACK"):
                stream.read_record_tokens()
            else:
                deck["UnhandledKeywords"].append(("RUNSPEC", kw))

        # ------------------------------------------------------------------
        # GRID
        # ------------------------------------------------------------------
        elif section == "GRID":
            grd = deck["GRID"]
            if dims is None and kw != "SPECGRID":
                raise ValueError("DIMENS or SPECGRID must precede GRID arrays.")

            if kw == "SPECGRID":
                vals = stream.read_defaulted_record(["1", "1", "1", "1", "F"])
                dims = (int(float(vals[0])), int(float(vals[1])), int(float(vals[2])))
                deck["RUNSPEC"]["cartDims"] = dims
                grd["cartDims"] = dims
                box = [1, dims[0], 1, dims[1], 1, dims[2]]
            elif kw in ("INIT",):
                continue
            elif kw == "BOX":
                assert dims is not None and box is not None
                vals = stream.read_defaulted_record([str(v) for v in box])
                box = [int(float(v)) for v in vals]
            elif kw == "ENDBOX":
                assert dims is not None
                box = [1, dims[0], 1, dims[1], 1, dims[2]]
            elif kw in _OPERATORS:
                assert dims is not None and box is not None
                _apply_operator(grd, stream, kw, dims, box)
            elif kw in ("DXV", "DYV", "DZV"):
                grd[kw] = stream.read_numeric_vector()
            elif kw == "DEPTHZ":
                grd[kw] = stream.read_numeric_vector()
            elif kw == "COORD":
                grd[kw] = stream.read_numeric_vector()
            elif kw == "ZCORN":
                grd[kw] = stream.read_numeric_vector()
            elif kw == "PINCH":
                vals = stream.read_defaulted_record(["1.0e-3", "GAP", "Inf", "TOPBOT", "TOP"])
                grd[kw] = [_parse_float(vals[0]), vals[1], _parse_float(vals[2]), vals[3], vals[4]]
            elif kw in _GRID_BOX_ARRAYS:
                assert dims is not None and box is not None
                nc = int(np.prod(dims))
                fname = _key_field_name(kw)
                if fname not in grd:
                    default_fill = (
                        1.0
                        if (kw in ("ACTNUM", "NTG", "MULTPV") or kw.startswith("MULT") or kw.endswith("NUM"))
                        else np.nan
                    )
                    grd[fname] = np.full(nc, default_fill, dtype=np.float64)
                vec = stream.read_numeric_vector()
                idx = _box_indices(dims, box)
                if vec.size != idx.size:
                    raise ValueError(
                        f"Keyword {kw} expected {idx.size} values in box {box}, got {vec.size}."
                    )
                grd[fname][idx] = vec
            else:
                deck["UnhandledKeywords"].append(("GRID", kw))

        # ------------------------------------------------------------------
        # PROPS
        # ------------------------------------------------------------------
        elif section == "PROPS":
            prp = deck["PROPS"]
            tabdims = deck["RUNSPEC"].get("TABDIMS", np.array([1, 1]))
            ntsfun = int(tabdims[0]) if tabdims.size >= 1 else 1
            ntpvt = int(tabdims[1]) if tabdims.size >= 2 else 1

            if kw == "DENSITY":
                rows = stream.read_defaulted_kw(["0.0", "0.0", "0.0"], nrec=ntpvt)
                prp[kw] = np.array([[_parse_float(x) for x in r] for r in rows], dtype=np.float64)
            elif kw == "PVCDO":
                rows = stream.read_defaulted_kw(["0.0"] * 5, nrec=ntpvt)
                prp[kw] = np.array([[_parse_float(x) for x in r] for r in rows], dtype=np.float64)
            elif kw == "PVTW":
                rows = stream.read_defaulted_kw(["0.0"] * 5, nrec=ntpvt)
                prp[kw] = np.array([[_parse_float(x) for x in r] for r in rows], dtype=np.float64)
            elif kw == "ROCK":
                rows = stream.read_defaulted_kw(["NaN"] * 6, nrec=ntpvt)
                prp[kw] = np.array([[_parse_float(x) for x in r] for r in rows], dtype=np.float64)
            elif kw in ("PVDG", "PVDO", "PVDS"):
                prp[kw] = stream.read_table_list(ntpvt, 3)
            elif kw in ("SWOF", "SGOF", "SGWFN", "SLGOF"):
                prp[kw] = stream.read_table_list(ntsfun, 4)
            elif kw in ("SGFN", "SWFN", "SOF3"):
                prp[kw] = stream.read_table_list(ntsfun, 3)
            elif kw == "SOF2":
                prp[kw] = stream.read_table_list(ntsfun, 2)
            elif kw in ("STONE", "STONE1", "STONE2", "SIMPLE"):
                prp[kw] = True
            else:
                deck["UnhandledKeywords"].append(("PROPS", kw))

        # ------------------------------------------------------------------
        # REGIONS
        # ------------------------------------------------------------------
        elif section == "REGIONS":
            reg = deck["REGIONS"]
            assert dims is not None and box is not None
            if kw == "BOX":
                vals = stream.read_defaulted_record([str(v) for v in box])
                box = [int(float(v)) for v in vals]
            elif kw == "ENDBOX":
                box = [1, dims[0], 1, dims[1], 1, dims[2]]
            elif kw in _OPERATORS:
                _apply_operator(reg, stream, kw, dims, box)
            elif kw in ("SATNUM", "PVTNUM", "EQLNUM", "IMBNUM", "FLUXNUM", "FIPNUM"):
                nc = int(np.prod(dims))
                if kw not in reg:
                    reg[kw] = np.ones(nc, dtype=np.intp)
                vec = stream.read_numeric_vector()
                idx = _box_indices(dims, box)
                reg[kw][idx] = np.asarray(vec, dtype=np.intp)
            else:
                deck["UnhandledKeywords"].append(("REGIONS", kw))

        # ------------------------------------------------------------------
        # SOLUTION
        # ------------------------------------------------------------------
        elif section == "SOLUTION":
            sln = deck["SOLUTION"]
            assert dims is not None and box is not None
            ntequil = int(deck["RUNSPEC"].get("EQLDIMS", np.array([1]))[0])

            if kw == "BOX":
                vals = stream.read_defaulted_record([str(v) for v in box])
                box = [int(float(v)) for v in vals]
            elif kw == "ENDBOX":
                box = [1, dims[0], 1, dims[1], 1, dims[2]]
            elif kw in _OPERATORS:
                _apply_operator(sln, stream, kw, dims, box)
            elif kw == "EQUIL":
                tmpl = ["0"] * 11
                tmpl[9] = "1"
                rows = stream.read_defaulted_kw(tmpl, nrec=ntequil)
                sln[kw] = np.array([[_parse_float(x) for x in r] for r in rows], dtype=np.float64)
            elif kw == "DATUM":
                toks = stream.read_record_tokens()
                sln[kw] = _parse_float(toks[0])
            elif kw in ("PRESSURE", "SWAT", "SOIL", "SGAS", "RS", "RV"):
                nc = int(np.prod(dims))
                if kw not in sln:
                    sln[kw] = np.zeros(nc, dtype=np.float64)
                vec = stream.read_numeric_vector()
                idx = _box_indices(dims, box)
                sln[kw][idx] = vec
            elif kw in ("RPTSOL", "RPTRST"):
                sln[kw] = stream.read_record_tokens()
            else:
                deck["UnhandledKeywords"].append(("SOLUTION", kw))

        # ------------------------------------------------------------------
        # SCHEDULE
        # ------------------------------------------------------------------
        elif section == "SCHEDULE":
            schd = deck["SCHEDULE"]
            if kw in ("RPTSCHED", "RPTRST"):
                if not def_ctrl:
                    def_ctrl = True
                    cno += 1
                    schd_ctrl = _default_control(schd_ctrl if cno > 1 else None)
                schd_ctrl[kw] = stream.read_record_tokens()
            elif kw == "TUNING":
                # TUNING has 3 slash-terminated records in Eclipse
                stream.read_record_tokens()
                stream.read_record_tokens()
                stream.read_record_tokens()
            elif kw == "WELSPECS":
                if not def_ctrl:
                    def_ctrl = True
                    cno += 1
                    schd_ctrl = _default_control(schd_ctrl if cno > 1 else None)
                tmpl = [
                    "Default", "Default", "NaN", "NaN", "NaN", "Default",
                    "0.0", "STD", "SHUT", "YES", "0", "SEG", "0",
                    "FrontSim", "FrontSim", "STD",
                ]
                rows = stream.read_defaulted_kw(tmpl)
                parsed: List[List[Any]] = []
                num_cols = {2, 3, 4, 6, 10, 12}
                existing_names = {r[0]: idx for idx, r in enumerate(schd_ctrl["WELSPECS"])}
                for r in rows:
                    row: List[Any] = [
                        _parse_float(r[c]) if c in num_cols else r[c]
                        for c in range(len(r))
                    ]
                    if row[0] in existing_names:
                        schd_ctrl["WELSPECS"][existing_names[row[0]]] = row
                    else:
                        existing_names[row[0]] = len(schd_ctrl["WELSPECS"])
                        schd_ctrl["WELSPECS"].append(row)
            elif kw == "COMPDAT":
                if not def_ctrl:
                    def_ctrl = True
                    cno += 1
                    schd_ctrl = _default_control(schd_ctrl if cno > 1 else None)
                tmpl = [
                    "Default", "-1", "-1", "Default", "Default",
                    "OPEN", "-1", "-1.0", "0.0", "-1.0",
                    "0.0", "Default", "Z", "-1",
                ]
                rows = stream.read_defaulted_kw(tmpl)
                num_cols = {1, 2, 3, 4, 6, 7, 8, 9, 10, 13}
                parsed = [
                    [_parse_float(r[c]) if c in num_cols else r[c] for c in range(len(r))]
                    for r in rows
                ]
                parsed = _expand_wildcard_rows(parsed, [r[0] for r in schd_ctrl["WELSPECS"]])
                schd_ctrl["COMPDAT"].extend(parsed)
            elif kw == "WCONINJE":
                if not def_ctrl:
                    def_ctrl = True
                    cno += 1
                    schd_ctrl = _default_control(schd_ctrl if cno > 1 else None)
                tmpl = [
                    "Default", "Default", "OPEN", "Default",
                    "inf", "inf", "NaN", "inf", "0",
                    "0.0", "0.0", "0", "0", "0",
                ]
                rows = stream.read_defaulted_kw(tmpl)
                parsed = [
                    [_parse_float(r[c]) if c >= 4 else r[c] for c in range(len(r))]
                    for r in rows
                ]
                _assign_well_control_rows(schd_ctrl, kw, parsed)
            elif kw == "WCONINJ":
                if not def_ctrl:
                    def_ctrl = True
                    cno += 1
                    schd_ctrl = _default_control(schd_ctrl if cno > 1 else None)
                tmpl = [
                    "Default", "Default", "OPEN", "Default", "inf", "inf",
                    "0.0", "NONE", "-1", "inf", "0.0", "0.0",
                ]
                rows = stream.read_defaulted_kw(tmpl)
                num_cols = {4, 5, 6, 8, 9, 10, 11}
                parsed = [
                    [_parse_float(r[c]) if c in num_cols else r[c] for c in range(len(r))]
                    for r in rows
                ]
                _assign_well_control_rows(schd_ctrl, kw, parsed)
            elif kw == "WCONINJH":
                if not def_ctrl:
                    def_ctrl = True
                    cno += 1
                    schd_ctrl = _default_control(schd_ctrl if cno > 1 else None)
                tmpl = [
                    "Default", "Default", "OPEN", "0.0", "0.0", "0.0",
                    "0", "0.0", "0", "0.0", "0.0",
                ]
                rows = stream.read_defaulted_kw(tmpl)
                parsed = [
                    [_parse_float(r[c]) if c >= 3 else r[c] for c in range(len(r))]
                    for r in rows
                ]
                _assign_well_control_rows(schd_ctrl, kw, parsed)
            elif kw == "WCONPROD":
                if not def_ctrl:
                    def_ctrl = True
                    cno += 1
                    schd_ctrl = _default_control(schd_ctrl if cno > 1 else None)
                tmpl = [
                    "Default", "OPEN", "Default", "inf", "inf", "inf",
                    "inf", "inf", "NaN", "0.0", "0", "0.0",
                ]
                rows = stream.read_defaulted_kw(tmpl)
                parsed = [
                    [_parse_float(r[c]) if c >= 3 else r[c] for c in range(len(r))]
                    for r in rows
                ]
                _assign_well_control_rows(schd_ctrl, kw, parsed)
            elif kw == "WCONHIST":
                if not def_ctrl:
                    def_ctrl = True
                    cno += 1
                    schd_ctrl = _default_control(schd_ctrl if cno > 1 else None)
                tmpl = [
                    "Default", "OPEN", "Default", "0.0", "0.0",
                    "0.0", "0", "Default", "0.0", "0.0", "0.0",
                ]
                rows = stream.read_defaulted_kw(tmpl)
                num_cols = {3, 4, 5, 6, 8, 9, 10}
                parsed = [
                    [_parse_float(r[c]) if c in num_cols else r[c] for c in range(len(r))]
                    for r in rows
                ]
                _assign_well_control_rows(schd_ctrl, kw, parsed)
            elif kw == "WPIMULT":
                if not def_ctrl:
                    def_ctrl = True
                    cno += 1
                    schd_ctrl = _default_control(schd_ctrl if cno > 1 else None)
                tmpl = ["Default", "1.0", "-1", "-1", "-1", "-1", "-1"]
                rows = stream.read_defaulted_kw(tmpl)
                parsed = [
                    [_parse_float(r[c]) if c >= 1 else r[c] for c in range(len(r))]
                    for r in rows
                ]
                schd_ctrl["WPIMULT"].append(parsed)
            elif kw in ("WELOPEN", "WELLOPEN"):
                if not def_ctrl:
                    def_ctrl = True
                    cno += 1
                    schd_ctrl = _default_control(schd_ctrl if cno > 1 else None)
                tmpl = ["Default", "OPEN", "-1", "-1", "-1", "-1", "-1"]
                rows = stream.read_defaulted_kw(tmpl)
                for r in rows:
                    wname, flag = r[0], r[1]
                    ijk = [int(float(r[c])) for c in range(2, 7)]
                    if all(v < 0 for v in ijk):
                        for ikw in ("WCONINJ", "WCONINJE", "WCONINJH"):
                            for wr in schd_ctrl[ikw]:
                                if wr[0] == wname:
                                    wr[2] = flag
                        for pkw in ("WCONPROD", "WCONHIST"):
                            for wr in schd_ctrl[pkw]:
                                if wr[0] == wname:
                                    wr[1] = flag
                    else:
                        for idx_c, cr in enumerate(schd_ctrl["COMPDAT"]):
                            if cr[0] != wname:
                                continue
                            ok = (
                                (ijk[0] <= 0 or int(cr[1]) == ijk[0])
                                and (ijk[1] <= 0 or int(cr[2]) == ijk[1])
                                and (ijk[2] <= 0 or int(cr[3]) == ijk[2])
                            )
                            if ok:
                                cr[5] = flag
            elif kw in ("WELTARG", "WELLTARG"):
                if not def_ctrl:
                    def_ctrl = True
                    cno += 1
                    schd_ctrl = _default_control(schd_ctrl if cno > 1 else None)
                rows = stream.read_defaulted_kw(["Default", "Default", "NaN"])
                inj_cols = {"RATE": 4, "RESV": 5, "BHP": 6}
                prod_cols = {"ORAT": 3, "WRAT": 4, "GRAT": 5, "LRAT": 6, "RESV": 7, "BHP": 8}
                for r in rows:
                    wname, mode, val = r[0], r[1].upper(), _parse_float(r[2])
                    for ikw in ("WCONINJE", "WCONINJH"):
                        for wr in schd_ctrl[ikw]:
                            if wr[0] == wname and mode in inj_cols:
                                wr[inj_cols[mode]] = val
                    for pkw in ("WCONPROD", "WCONHIST"):
                        for wr in schd_ctrl[pkw]:
                            if wr[0] == wname and mode in prod_cols:
                                wr[prod_cols[mode]] = val
            elif kw in ("TSTEP", "DATES"):
                if def_ctrl:
                    def_ctrl = False
                    schd["control"].append(schd_ctrl)
                if kw == "TSTEP":
                    dts = stream.read_numeric_vector()
                    for dt_v in dts:
                        schd["step"]["val"].append(float(dt_v))
                        schd["step"]["control"].append(cno)
                else:
                    while True:
                        toks = stream.read_record_tokens()
                        if not toks:
                            break
                        new_date = _parse_eclipse_date(toks)
                        dt_days = (new_date - prev_date).total_seconds() / 86400.0
                        if dt_days <= 0.0:
                            raise ValueError("DATES entries must be strictly increasing.")
                        schd["step"]["val"].append(dt_days)
                        schd["step"]["control"].append(cno)
                        prev_date = new_date
            else:
                deck["UnhandledKeywords"].append(("SCHEDULE", kw))

    if def_ctrl:
        deck["SCHEDULE"]["control"].append(schd_ctrl)

    schd = deck["SCHEDULE"]
    schd["step"] = {
        "val": np.asarray(schd["step"]["val"], dtype=np.float64),
        "control": np.asarray(schd["step"]["control"], dtype=np.intp),
    }

    if deck["GRID"] and "ACTNUM" in deck["GRID"]:
        deck["GRID"]["ACTNUM"] = np.asarray(deck["GRID"]["ACTNUM"], dtype=np.int32).ravel()
    if deck["GRID"] and "cartDims" in deck["RUNSPEC"]:
        deck["GRID"]["cartDims"] = tuple(int(v) for v in deck["RUNSPEC"]["cartDims"])

    if not any(u in deck["RUNSPEC"] for u in ("METRIC", "FIELD", "LAB", "SI")):
        deck["RUNSPEC"]["METRIC"] = True

    return deck


def read_grdecl(
    path: Union[str, Path],
    *,
    cart_dims: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    """Read a standalone Eclipse ``.GRDECL`` grid file (ports ``readGRDECL.m``)."""
    file_path = Path(path).resolve()
    if not file_path.is_file():
        raise FileNotFoundError(f"GRDECL file not found: {file_path}")

    stream = _TokenStream(file_path)
    grdecl: Dict[str, Any] = {}
    dims: Optional[Tuple[int, int, int]] = (
        tuple(int(v) for v in cart_dims) if cart_dims is not None else None
    )
    box: Optional[List[int]] = (
        [1, dims[0], 1, dims[1], 1, dims[2]] if dims is not None else None
    )
    if dims is not None:
        grdecl["cartDims"] = dims

    while True:
        kw = stream.next_keyword()
        if kw is None or kw == "END":
            break
        if kw in ("ECHO", "NOECHO"):
            continue
        if kw in ("SPECGRID", "DIMENS"):
            vals = stream.read_defaulted_record(["1", "1", "1", "1", "F"])
            dims = (int(float(vals[0])), int(float(vals[1])), int(float(vals[2])))
            grdecl["cartDims"] = dims
            box = [1, dims[0], 1, dims[1], 1, dims[2]]
        elif kw == "BOX":
            assert box is not None
            vals = stream.read_defaulted_record([str(v) for v in box])
            box = [int(float(v)) for v in vals]
        elif kw == "ENDBOX":
            assert dims is not None
            box = [1, dims[0], 1, dims[1], 1, dims[2]]
        elif kw in _OPERATORS:
            assert dims is not None and box is not None
            _apply_operator(grdecl, stream, kw, dims, box)
        elif kw in ("COORD", "ZCORN", "DXV", "DYV", "DZV", "DEPTHZ"):
            grdecl[kw] = stream.read_numeric_vector()
        elif kw in _GRID_BOX_ARRAYS:
            assert dims is not None and box is not None
            nc = int(np.prod(dims))
            fname = _key_field_name(kw)
            if fname not in grdecl:
                default_fill = (
                    1.0
                    if (kw in ("ACTNUM", "NTG", "MULTPV") or kw.startswith("MULT"))
                    else np.nan
                )
                grdecl[fname] = np.full(nc, default_fill, dtype=np.float64)
            vec = stream.read_numeric_vector()
            idx = _box_indices(dims, box)
            grdecl[fname][idx] = vec

    if "ACTNUM" in grdecl:
        grdecl["ACTNUM"] = np.asarray(grdecl["ACTNUM"], dtype=np.int32).ravel()
    return grdecl


def replace_deck_permeability(
    deck: Dict[str, Any],
    perm_inc_path: Union[str, Path],
) -> Dict[str, Any]:
    """Replace ``PERMX``, ``PERMY``, ``PERMZ`` from an external ``.INC`` file (in deck units)."""
    if any(u in deck.get("RUNSPEC", {}) for u in ("SI",)) and "SI" in deck["RUNSPEC"]:
        raise ValueError(
            "replace_deck_permeability must be called BEFORE convert_deck_units."
        )
    inc_path = Path(perm_inc_path).resolve()
    if not inc_path.is_file():
        raise FileNotFoundError(f"Permeability include file not found: {inc_path}")

    dims = tuple(int(v) for v in deck["RUNSPEC"]["cartDims"])
    nc = int(np.prod(dims))
    box = [1, dims[0], 1, dims[1], 1, dims[2]]
    out = copy.deepcopy(deck)
    grd = out["GRID"]
    stream = _TokenStream(inc_path)

    while True:
        kw = stream.next_keyword()
        if kw is None or kw == "END":
            break
        if kw in ("ECHO", "NOECHO"):
            continue
        if kw in ("PERMX", "PERMY", "PERMZ", "PERMXY", "PERMXZ", "PERMYZ"):
            vec = stream.read_numeric_vector()
            if vec.size != nc:
                raise ValueError(
                    f"Keyword {kw} in {inc_path.name} has {vec.size} entries, expected {nc}."
                )
            grd[kw] = vec
        elif kw in _OPERATORS:
            _apply_operator(grd, stream, kw, dims, box)
        else:
            # Skip unexpected record cleanly
            stream.read_record_tokens()
    return out


def _unit_conversion_factors(unit_name: str) -> Dict[str, float]:
    """Return MRST ``unitConversionFactors(unit_name, 'SI')`` scalars."""
    name = unit_name.upper()
    if name == "METRIC":
        return {
            "length": meter,
            "time": day,
            "density": kilogram / (meter ** 3),
            "press": barsa,
            "compr": 1.0 / barsa,
            "viscosity": centi * poise,
            "perm": milli * darcy,
            "liqvol_s": meter ** 3,
            "liqvol_r": meter ** 3,
            "gasvol_s": meter ** 3,
            "gasvol_r": meter ** 3,
            "trans": centi * poise * (meter ** 3) / (day * barsa),
        }
    if name == "FIELD":
        mscf = 1000.0 * (ft ** 3)
        return {
            "length": ft,
            "time": day,
            "density": pound / (ft ** 3),
            "press": psia,
            "compr": 1.0 / psia,
            "viscosity": centi * poise,
            "perm": milli * darcy,
            "liqvol_s": stb,
            "liqvol_r": stb,
            "gasvol_s": mscf,
            "gasvol_r": stb,
            "trans": centi * poise * stb / (day * psia),
        }
    if name == "LAB":
        cm = centi * meter
        return {
            "length": cm,
            "time": hour,
            "density": gram / (cm ** 3),
            "press": atm,
            "compr": 1.0 / atm,
            "viscosity": centi * poise,
            "perm": milli * darcy,
            "liqvol_s": cm ** 3,
            "liqvol_r": cm ** 3,
            "gasvol_s": cm ** 3,
            "gasvol_r": cm ** 3,
            "trans": centi * poise * (cm ** 3) / (hour * atm),
        }
    if name == "SI":
        return {
            "length": 1.0,
            "time": 1.0,
            "density": 1.0,
            "press": 1.0,
            "compr": 1.0,
            "viscosity": 1.0,
            "perm": 1.0,
            "liqvol_s": 1.0,
            "liqvol_r": 1.0,
            "gasvol_s": 1.0,
            "gasvol_r": 1.0,
            "trans": 1.0,
        }
    raise ValueError(f"Unsupported Eclipse unit system {unit_name!r}.")


def convert_deck_units(deck: Dict[str, Any]) -> Dict[str, Any]:
    """Convert a parsed Eclipse deck dictionary in-place (on a copy) to strict SI.

    Ports ``convertDeckUnits.m`` from MRST-2026a. Safe if called on a deck that is
    already converted to ``SI``.
    """
    out = copy.deepcopy(deck)
    rspec = out["RUNSPEC"]
    found = [u for u in _UNIT_SYSTEMS if rspec.get(u)]
    if len(found) != 1:
        raise ValueError(
            "Input unit system must be exactly one of METRIC, FIELD, LAB, or SI."
        )
    unit_name = found[0]
    if unit_name == "SI":
        return out

    u = _unit_conversion_factors(unit_name)
    out["PCUNIT"] = u["press"]
    rspec.pop(unit_name, None)
    rspec["SI"] = True

    # GRID section
    grd = out.get("GRID", {})
    perm_keys = {
        "PERMX", "PERMXY", "PERMXZ", "PERMYX", "PERMY", "PERMYZ",
        "PERMZX", "PERMZY", "PERMZ", "PERMXX", "PERMYY", "PERMZZ",
    }
    len_keys = {
        "DXV", "DYV", "DZV", "DEPTHZ", "DX", "DY", "DZ", "TOPS",
        "COORDX", "COORDY", "COORDZ", "COORD", "ZCORN", "DEPTH",
    }
    for key in list(grd.keys()):
        if key in perm_keys:
            grd[key] = np.asarray(grd[key], dtype=np.float64) * u["perm"]
        elif key in len_keys:
            grd[key] = np.asarray(grd[key], dtype=np.float64) * u["length"]
        elif key == "PINCH":
            grd[key][0] = float(grd[key][0]) * u["length"]
            grd[key][2] = float(grd[key][2]) * u["length"]

    # PROPS section
    prp = out.get("PROPS", {})
    for key in list(prp.keys()):
        if key in ("DENSITY", "SDENSITY"):
            prp[key] = np.asarray(prp[key], dtype=np.float64) * u["density"]
        elif key == "ROCK":
            unt = np.array([u["press"], u["compr"], u["compr"], u["compr"], 1.0, 1.0])
            arr = np.asarray(prp[key], dtype=np.float64)
            prp[key] = arr * unt[: arr.shape[1]]
        elif key == "PVCDO":
            unt = np.array([u["press"], 1.0, u["compr"], u["viscosity"], u["compr"]])
            prp[key] = np.asarray(prp[key], dtype=np.float64) * unt
        elif key == "PVTW":
            unt = np.array(
                [u["press"], u["liqvol_r"] / u["liqvol_s"], u["compr"], u["viscosity"], u["compr"]]
            )
            prp[key] = np.asarray(prp[key], dtype=np.float64) * unt
        elif key == "PVDO":
            unt = np.array([u["press"], u["liqvol_r"] / u["liqvol_s"], u["viscosity"]])
            prp[key] = [np.asarray(t, dtype=np.float64) * unt for t in prp[key]]
        elif key in ("PVDG", "PVDS"):
            unt = np.array([u["press"], u["gasvol_r"] / u["gasvol_s"], u["viscosity"]])
            prp[key] = [np.asarray(t, dtype=np.float64) * unt for t in prp[key]]
        elif key in ("SWOF", "SGOF", "SGWFN", "SLGOF"):
            unt = np.array([1.0, 1.0, 1.0, u["press"]])
            prp[key] = [np.asarray(t, dtype=np.float64) * unt for t in prp[key]]
        elif key in ("SGFN", "SWFN"):
            unt = np.array([1.0, 1.0, u["press"]])
            prp[key] = [np.asarray(t, dtype=np.float64) * unt for t in prp[key]]

    # SOLUTION section
    sln = out.get("SOLUTION", {})
    for key in list(sln.keys()):
        if key == "EQUIL":
            unt = np.array(
                [u["length"], u["press"], u["length"], u["press"], u["length"], u["press"], 1.0, 1.0, 1.0, 1.0, 1.0]
            )
            arr = np.asarray(sln[key], dtype=np.float64)
            sln[key] = arr * unt[: arr.shape[1]]
        elif key == "DATUM":
            sln[key] = float(sln[key]) * u["length"]
        elif key in ("PRESSURE", "PBUB"):
            sln[key] = np.asarray(sln[key], dtype=np.float64) * u["press"]
        elif key == "RS":
            sln[key] = np.asarray(sln[key], dtype=np.float64) * (u["gasvol_s"] / u["liqvol_s"])
        elif key == "RV":
            sln[key] = np.asarray(sln[key], dtype=np.float64) * (u["liqvol_s"] / u["gasvol_s"])

    # SCHEDULE section
    schd = out.get("SCHEDULE", {})
    if "step" in schd and "val" in schd["step"]:
        schd["step"]["val"] = np.asarray(schd["step"]["val"], dtype=np.float64) * u["time"]

    lrat = u["liqvol_s"] / u["time"]
    grat = u["gasvol_s"] / u["time"]
    resv = u["liqvol_r"] / u["time"]

    for ctrl in schd.get("control", []):
        for row in ctrl.get("WELSPECS", []):
            row[4] = float(row[4]) * u["length"]
            row[6] = float(row[6]) * u["length"]

        for row in ctrl.get("COMPDAT", []):
            row[7] = float(row[7]) * u["trans"]
            row[8] = float(row[8]) * u["length"]
            row[9] = float(row[9]) * (u["perm"] * u["length"])
            row[13] = float(row[13]) * u["length"]

        for row in ctrl.get("WCONINJE", []):
            phase = str(row[1]).upper()
            r_u = grat if phase == "GAS" else lrat
            row[4] = float(row[4]) * r_u
            row[5] = float(row[5]) * resv
            if np.isnan(row[6]):
                row[6] = 100e3 * psia
            else:
                row[6] = float(row[6]) * u["press"]
            row[7] = float(row[7]) * u["press"]
            row[10] = float(row[10]) * (u["gasvol_s"] / u["liqvol_s"])

        for row in ctrl.get("WCONINJ", []):
            phase = str(row[1]).upper()
            r_u = grat if phase == "GAS" else lrat
            row[4] = float(row[4]) * r_u
            row[5] = float(row[5]) * resv
            if float(row[8]) == -1.0:
                row[8] = 100e3 * psia
            else:
                row[8] = float(row[8]) * u["press"]
            row[9] = float(row[9]) * u["press"]

        for row in ctrl.get("WCONINJH", []):
            phase = str(row[1]).upper()
            r_u = grat if phase == "GAS" else lrat
            row[3] = float(row[3]) * r_u
            row[4] = float(row[4]) * u["press"]
            row[5] = float(row[5]) * u["press"]

        for row in ctrl.get("WCONPROD", []):
            cols = (3, 4, 5, 6, 7, 8, 9)
            mults = (lrat, lrat, grat, lrat, resv, u["press"], u["press"])
            for c, f in zip(cols, mults):
                row[c] = float(row[c]) * f

        for row in ctrl.get("WCONHIST", []):
            cols = (3, 4, 5, 8, 9, 10)
            mults = (lrat, lrat, grat, u["press"], u["press"], grat)
            for c, f in zip(cols, mults):
                row[c] = float(row[c]) * f

    return out


__all__ = [
    "read_eclipse_deck",
    "read_grdecl",
    "replace_deck_permeability",
    "convert_deck_units",
]
