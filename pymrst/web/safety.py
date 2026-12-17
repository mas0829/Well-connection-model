"""Safety, integrity verification, path containment, and strict validation helpers."""

from __future__ import annotations

import hashlib
import math
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
WORKSPACES_ROOT = PROJECT_ROOT / "workspaces"

PROTECTED_CORE_FILES: Dict[str, str] = {
    "pymrst/ad/adi.py": "B35FC5EA4B82B335AD60D37DD1CD3F6081284B01EBFC6FDECB39087B3918CA2C",
    "pymrst/ad/adjoint.py": "E93D5A88948F793D5FE81FAE79CB0159C6AB556D01A92688340250C1728BA127",
    "pymrst/ad/fluid.py": "BC09012BAAC91D411A8CDB99AA3527765043B801FC6CB77A8D6D1694CF1FE73E",
    "pymrst/ad/oilwater.py": "28F0BFDF0ECEAC84F9FF6702BBE5CA897965464BA57B0191C6987626728F37EB",
    "pymrst/ad/operators.py": "AC4ACC2938BDB8A16331B8D8FFCCA42CE5162387587FB03ADF6801B01AC67D34",
    "pymrst/ad/solver.py": "1FD0057FC25FFD200C411DF6160A5E8A73F2ECE92304B5A3534ED004FA95E563",
    "pymrst/ad/__init__.py": "F1F9880C75E85A56372265C9C97AC8725BA18A6BEA0F63AB142B349EFD072FD0",
    "pymrst/network/gpsnet.py": "9AF54E5A212F96970A10D58A228F89784444416400574B410F8DF7764618D76C",
    "pymrst/network/network.py": "30F5EE279375B2EC7687C02E15079754ACD2361C8783C1744E253DEB3FA6DD23",
    "pymrst/network/__init__.py": "17386035DD30FBDE366BCB4BD4F611C65B88298B1182EB5F81DFEF1032EE8EB1",
}

PROTECTED_BASELINE_REPORT_FILES: Dict[str, str] = {
    "reports/egg_gpsnet_123/REPORT.md": "E842A276A6CE8A0843B15B43ED2C710AEDB42B7D292FC691D941A83F785A8473",
    "reports/egg_gpsnet_123/metrics.json": "E31505C83679739A01A50F4F1E9964E08E3BC1308ED5F7A11865EA7738BA3CDD",
    "reports/egg_gpsnet_123/calibrated_parameters.csv": "D28EB253D7107C94BF0931958D03F7671060EB70ECDB0F8F7E91CE13C84216D3",
    "reports/egg_gpsnet_123/calibration_checkpoint.json": "D15A307A53A3E32ADA24994280B2FA09039CEC1175A879224B696242CD664C3F",
    "reports/egg_gpsnet_123/calibration_history.csv": "D6DCB621A4DA993C48ED32B64A6ECB28DE8868A72D6F6BC7E92B6BC0A0CB40BE",
    "reports/egg_gpsnet_123/trajectories.npz": "CCAE72276267AD05E40124797984A080F7A02D0BDB2293A720CB99638824CDE0",
    "reports/egg_gpsnet_123/plots/calibrated_parameters.png": "A2BB8B46FF9029D24B030BB26E192F67873D887EC9565B2AE1FFD2D90EC04CBB",
    "reports/egg_gpsnet_123/plots/calibration_convergence.png": "43677D4BA175638EF25F809E72B090A8F57371065389C0725CE4AD1BA51D453B",
    "reports/egg_gpsnet_123/plots/field_rates_watercut_bhp.png": "EB102BEC8F22ABCF491F27797397E66905987784B94AC1AB8E1164C23CBA0A6D",
    "reports/egg_gpsnet_123/plots/injectors_bhp.png": "C2CCD32C9569461AE2B0EC5BDDC6B1DD15A418A636403C5DF990F3A08B1EEDBE",
    "reports/egg_gpsnet_123/plots/injectors_qw.png": "A18057EBBBF1291BA9C845264D425230052C7C4AE1E4F344EFE6E8518C48843E",
    "reports/egg_gpsnet_123/plots/producers_bhp.png": "4B025CF918E0FA1ACCB1D9036ED7B7110C631769E8CEBAA760A3C65CA504C353",
    "reports/egg_gpsnet_123/plots/producers_qo.png": "DFEDF3331419AF32C3DD60107ED50D6DA036845DE79FC1D3E1F803ABAD6C660D",
    "reports/egg_gpsnet_123/plots/producers_qw.png": "CF02736A05A8CBE7ACDA26CA82B14A10A579FF14BC21FF53EFB4CE706D3EDC81",
    "reports/egg_gpsnet_123/plots/producers_watercut.png": "F0D70A879E1173CA964C898AFB4CE732C7BD9D2927B487A4A9486FCAA44ECE99",
}

PROTECTED_FILES: Dict[str, str] = {}
PROTECTED_FILES.update(PROTECTED_CORE_FILES)
PROTECTED_FILES.update(PROTECTED_BASELINE_REPORT_FILES)


class InputValidationError(ValueError):
    """Raised when user-supplied API inputs fail strict type or range validation."""

    def __init__(
        self,
        message: str,
        *,
        error_fields: Optional[List[Dict[str, str]]] = None,
    ) -> None:
        super().__init__(message)
        self.error_fields = list(error_fields) if error_fields else []


class PathSafetyError(ValueError):
    """Raised when a requested path violates containment or extension allowlists."""


class JobCancelledError(Exception):
    """Raised inside cooperative job callbacks when cancellation is requested."""


class ConflictError(Exception):
    """Raised when an operation conflicts with active jobs or artifact dependencies."""


class QuotaExceededError(Exception):
    """Raised when a project upload or artifact write exceeds workspace disk quota."""


def compute_sha256(file_path: Union[str, Path]) -> str:
    """Compute uppercase SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(str(file_path), "rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest().upper()


def verify_protected_files(project_root: Optional[Path] = None) -> Dict[str, Any]:
    """Verify SHA-256 digests of all 25 locked core and baseline report files."""
    root = PROJECT_ROOT if project_root is None else Path(project_root)
    files_out: List[Dict[str, Any]] = []
    mismatched: List[str] = []
    core_ok = True
    baseline_ok = True

    for group_name, mapping in (
        ("core", PROTECTED_CORE_FILES),
        ("baseline_report", PROTECTED_BASELINE_REPORT_FILES),
    ):
        for rel_path, expected in mapping.items():
            full_path = root.joinpath(*rel_path.split("/"))
            if full_path.is_file():
                actual: Optional[str] = compute_sha256(full_path)
                match = bool(actual == expected)
            else:
                actual = None
                match = False
            if not match:
                mismatched.append(rel_path)
                if group_name == "core":
                    core_ok = False
                else:
                    baseline_ok = False
            files_out.append(
                {
                    "path": rel_path,
                    "group": group_name,
                    "expected": expected,
                    "actual": actual,
                    "match": match,
                }
            )

    total = len(files_out)
    matched = total - len(mismatched)
    all_match = bool(core_ok and baseline_ok and matched == total)
    return {
        "ok": True,
        "all_match": all_match,
        "core_all_match": core_ok,
        "baseline_report_all_match": baseline_ok,
        "summary": {
            "total": total,
            "matched": matched,
            "mismatched": mismatched,
        },
        "files": files_out,
    }


def safe_resolve_under(
    base_dir: Union[str, Path],
    rel_path: str,
    *,
    allowed_extensions: Optional[Sequence[str]] = None,
) -> Path:
    """Resolve ``rel_path`` strictly under ``base_dir`` (Python 3.7 compatible)."""
    if not isinstance(rel_path, str) or not rel_path.strip():
        raise PathSafetyError("Empty path is not allowed.")
    if "\x00" in rel_path:
        raise PathSafetyError("Null byte in path is not allowed.")

    cleaned = rel_path.replace("\\", "/").strip()
    if cleaned.startswith("/") or os.path.isabs(rel_path) or os.path.isabs(cleaned):
        raise PathSafetyError("Absolute paths are not allowed.")
    if len(cleaned) >= 2 and cleaned[1] == ":" and cleaned[0].isalpha():
        raise PathSafetyError("Drive-qualified paths are not allowed.")

    parts = [p for p in cleaned.split("/") if p != ""]
    if not parts or any(part in (".", "..") for part in parts):
        raise PathSafetyError("Path traversal segments are not allowed.")

    base_real = os.path.realpath(str(base_dir))
    target_real = os.path.realpath(os.path.join(base_real, *parts))

    base_norm = os.path.normcase(base_real)
    target_norm = os.path.normcase(target_real)

    try:
        common = os.path.commonpath([base_norm, target_norm])
    except ValueError:
        raise PathSafetyError("Resolved path is outside allowed root.")

    if common != base_norm or target_norm == base_norm:
        raise PathSafetyError("Resolved path escapes allowed directory.")

    base_path_obj = Path(base_real)
    target_path_obj = Path(target_real)
    try:
        target_path_obj.relative_to(base_path_obj)
    except ValueError:
        raise PathSafetyError("Resolved path is not relative to allowed root.")

    if allowed_extensions is not None:
        exts = set(str(e).lower() for e in allowed_extensions)
        if target_path_obj.suffix.lower() not in exts:
            raise PathSafetyError(
                "Unsupported file extension {!r}.".format(target_path_obj.suffix)
            )

    return target_path_obj


def sanitize_json_value(obj: Any) -> Any:
    """Recursively convert NumPy types and non-finite floats into strict JSON-safe Python values."""
    if obj is None:
        return None
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        fv = float(obj)
        return fv if math.isfinite(fv) else None
    if isinstance(obj, str):
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.ndarray):
        return sanitize_json_value(obj.tolist())
    if isinstance(obj, dict):
        return {str(k): sanitize_json_value(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json_value(v) for v in obj]
    if hasattr(obj, "item") and callable(getattr(obj, "item")):
        try:
            return sanitize_json_value(obj.item())
        except Exception:
            pass
    return str(obj)


def parse_bool_param(val: Any, name: str) -> bool:
    """Strictly parse a boolean parameter without ``bool('false') == True`` pitfalls."""
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    if isinstance(val, str):
        s = val.strip().lower()
        if s in ("true", "1", "yes", "on"):
            return True
        if s in ("false", "0", "no", "off"):
            return False
    raise InputValidationError(
        "Field {!r} must be a boolean (or 'true'/'false'), got {!r}.".format(name, val)
    )


def parse_int_param(
    val: Any,
    name: str,
    *,
    min_val: Optional[int] = None,
    max_val: Optional[int] = None,
) -> int:
    """Strictly parse an integer parameter, rejecting booleans and non-integral floats."""
    if isinstance(val, (bool, np.bool_)) or val is None or isinstance(val, (list, dict)):
        raise InputValidationError(
            "Field {!r} must be an integer, got {!r}.".format(name, val)
        )
    if isinstance(val, (int, np.integer)):
        iv = int(val)
    elif isinstance(val, (float, np.floating)):
        fv = float(val)
        if not math.isfinite(fv) or not fv.is_integer():
            raise InputValidationError(
                "Field {!r} must be a finite integer, got {!r}.".format(name, val)
            )
        iv = int(fv)
    elif isinstance(val, str):
        s = val.strip()
        if not s:
            raise InputValidationError("Field {!r} must not be empty.".format(name))
        try:
            iv = int(s, 10)
        except ValueError:
            raise InputValidationError(
                "Field {!r} must be an integer, got {!r}.".format(name, val)
            )
    else:
        raise InputValidationError(
            "Field {!r} must be an integer, got {!r}.".format(name, val)
        )

    if min_val is not None and iv < int(min_val):
        raise InputValidationError(
            "Field {!r} must be >= {}, got {}.".format(name, min_val, iv)
        )
    if max_val is not None and iv > int(max_val):
        raise InputValidationError(
            "Field {!r} must be <= {}, got {}.".format(name, max_val, iv)
        )
    return iv


def parse_float_param(
    val: Any,
    name: str,
    *,
    min_val: Optional[float] = None,
    max_val: Optional[float] = None,
) -> float:
    """Strictly parse a finite floating-point parameter, rejecting booleans."""
    if isinstance(val, (bool, np.bool_)) or val is None or isinstance(val, (list, dict)):
        raise InputValidationError(
            "Field {!r} must be a finite number, got {!r}.".format(name, val)
        )
    try:
        fv = float(val)
    except (TypeError, ValueError):
        raise InputValidationError(
            "Field {!r} must be a finite number, got {!r}.".format(name, val)
        )
    if not math.isfinite(fv):
        raise InputValidationError(
            "Field {!r} must be finite (no NaN/Inf), got {!r}.".format(name, val)
        )
    if min_val is not None and fv < float(min_val):
        raise InputValidationError(
            "Field {!r} must be >= {}, got {}.".format(name, min_val, fv)
        )
    if max_val is not None and fv > float(max_val):
        raise InputValidationError(
            "Field {!r} must be <= {}, got {}.".format(name, max_val, fv)
        )
    return fv


def parse_choice_param(val: Any, name: str, choices: Sequence[str]) -> str:
    """Validate that ``val`` is a string matching one of ``choices``."""
    if not isinstance(val, str):
        raise InputValidationError(
            "Field {!r} must be a string in {}, got {!r}.".format(name, list(choices), val)
        )
    if val not in choices:
        raise InputValidationError(
            "Field {!r} must be one of {}, got {!r}.".format(name, list(choices), val)
        )
    return val


def parse_str_param(
    val: Any,
    name: str,
    *,
    allow_empty: bool = True,
    max_len: int = 2000,
) -> str:
    """Validate a string parameter."""
    if not isinstance(val, str):
        raise InputValidationError(
            "Field {!r} must be a string, got {!r}.".format(name, val)
        )
    if not allow_empty and not val.strip():
        raise InputValidationError("Field {!r} must not be empty.".format(name))
    if len(val) > int(max_len):
        raise InputValidationError(
            "Field {!r} exceeds maximum length {}.".format(name, max_len)
        )
    return val


_SLUG_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")
_SECRET_KEY_TOKENS = ("api_key", "apikey", "authorization", "secret", "password", "token")


def sanitize_project_slug(name: str, field_name: str = "project_id") -> str:
    """Validate/derive a safe ``[a-zA-Z0-9_-]{1,64}`` identifier."""
    if not isinstance(name, str) or not name.strip():
        raise InputValidationError(
            "Field {!r} must be a non-empty string.".format(field_name)
        )
    s = name.strip()
    if not _SLUG_RE.match(s):
        raise InputValidationError(
            "Field {!r} must match [a-zA-Z0-9_-]{{1,64}}, got {!r}.".format(field_name, s)
        )
    return s


def redact_secrets(obj: Any) -> Any:
    """Recursively strip sensitive credential keys from dicts/lists before JSON/logs."""
    if isinstance(obj, dict):
        out: Dict[str, Any] = {}
        for k, v in obj.items():
            ks = str(k).lower()
            if ks == "api_key" or ks == "authorization" or "api_key" in ks:
                continue
            out[str(k)] = redact_secrets(v)
        return out
    if isinstance(obj, (list, tuple)):
        return [redact_secrets(v) for v in obj]
    return obj


def _strip_eclipse_quotes(tok: str) -> str:
    if len(tok) >= 2 and tok[0] == tok[-1] and tok[0] in ("'", '"'):
        return tok[1:-1]
    return tok


def _tokenize_eclipse_line(line: str) -> List[str]:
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
            q = ch
            j = i + 1
            while j < n and line[j] != q:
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


def scan_eclipse_includes_safe(
    entry_path: Path,
    allowed_root: Path,
    *,
    allowed_extensions: Sequence[str] = (".data", ".inc", ".grdecl", ".ecl", ".txt"),
) -> List[Path]:
    """Recursively validate all ECLIPSE ``INCLUDE`` references inside ``allowed_root``.

    Prevents arbitrary file reads via ``pymrst.io.deck._TokenStream`` by validating
    both lexical relative path shape and canonical symlink-free containment under
    ``allowed_root`` before invoking ``read_eclipse_deck``.
    """
    root_real = os.path.realpath(str(allowed_root))
    root_norm = os.path.normcase(root_real)
    entry_real = os.path.realpath(str(entry_path))
    entry_norm = os.path.normcase(entry_real)
    try:
        common = os.path.commonpath([root_norm, entry_norm])
    except ValueError:
        raise PathSafetyError("Deck entry path is outside allowed root.")
    if common != root_norm or entry_norm == root_norm:
        raise PathSafetyError("Deck entry path escapes allowed root.")

    exts = set(str(e).lower() for e in allowed_extensions)
    visited: Dict[str, Path] = {}
    visiting: set = set()

    def _visit(fpath: Path) -> None:
        real_str = os.path.realpath(str(fpath))
        norm_str = os.path.normcase(real_str)
        if norm_str in visiting:
            raise PathSafetyError("Circular INCLUDE reference detected: {}".format(fpath.name))
        if norm_str in visited:
            return
        if not os.path.isfile(real_str):
            raise PathSafetyError("Referenced deck file not found: {}".format(fpath.name))
        if Path(real_str).suffix.lower() not in exts:
            raise PathSafetyError(
                "Unsupported INCLUDE extension {!r}.".format(Path(real_str).suffix)
            )
        visiting.add(norm_str)
        visited[norm_str] = Path(real_str)

        text = Path(real_str).read_text(encoding="utf-8", errors="replace")
        tokens: List[str] = []
        for line in text.splitlines():
            tokens.extend(_tokenize_eclipse_line(line))

        idx = 0
        n_tok = len(tokens)
        while idx < n_tok:
            tok = _strip_eclipse_quotes(tokens[idx]).upper()
            idx += 1
            if tok != "INCLUDE":
                continue
            rec: List[str] = []
            while idx < n_tok and tokens[idx] != "/":
                rec.append(tokens[idx])
                idx += 1
            if idx < n_tok and tokens[idx] == "/":
                idx += 1
            if not rec:
                raise PathSafetyError("Empty INCLUDE record in {}".format(fpath.name))
            inc_name = _strip_eclipse_quotes(rec[0]).strip()
            if not inc_name or "\x00" in inc_name:
                raise PathSafetyError("Invalid INCLUDE target path.")
            cleaned = inc_name.replace("\\", "/")
            if cleaned.startswith("/") or os.path.isabs(inc_name) or os.path.isabs(cleaned):
                raise PathSafetyError("Absolute INCLUDE path is forbidden: {!r}".format(inc_name))
            if len(cleaned) >= 2 and cleaned[1] == ":" and cleaned[0].isalpha():
                raise PathSafetyError("Drive-qualified INCLUDE path is forbidden: {!r}".format(inc_name))
            parts = [p for p in cleaned.split("/") if p != ""]
            if not parts or any(part in (".", "..") for part in parts):
                raise PathSafetyError("Path traversal segments in INCLUDE are forbidden: {!r}".format(inc_name))

            cand_real = os.path.realpath(os.path.join(os.path.dirname(real_str), *parts))
            cand_norm = os.path.normcase(cand_real)
            try:
                cand_common = os.path.commonpath([root_norm, cand_norm])
            except ValueError:
                raise PathSafetyError("INCLUDE path outside allowed root: {!r}".format(inc_name))
            if cand_common != root_norm or cand_norm == root_norm:
                raise PathSafetyError("INCLUDE path escapes workspace: {!r}".format(inc_name))
            _visit(Path(cand_real))

        visiting.remove(norm_str)

    _visit(Path(entry_real))
    return list(visited.values())


__all__ = [
    "PROJECT_ROOT",
    "WORKSPACES_ROOT",
    "PROTECTED_CORE_FILES",
    "PROTECTED_BASELINE_REPORT_FILES",
    "PROTECTED_FILES",
    "InputValidationError",
    "PathSafetyError",
    "JobCancelledError",
    "ConflictError",
    "QuotaExceededError",
    "compute_sha256",
    "verify_protected_files",
    "safe_resolve_under",
    "sanitize_json_value",
    "sanitize_project_slug",
    "redact_secrets",
    "scan_eclipse_includes_safe",
    "parse_bool_param",
    "parse_int_param",
    "parse_float_param",
    "parse_choice_param",
    "parse_str_param",
]
