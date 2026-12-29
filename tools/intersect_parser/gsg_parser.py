#!/usr/bin/env python3
"""Parser for SLB INTERSECT proprietary .gsg (GSG000_b, little-endian) files.

Strictly Python 3.7.0 compatible and memory-safe:
- Constant-time O(1) INDEX lookup via uint64 footer at file_size - 8.
- Streams PILLARS with optional k_slice to keep single-layer RAM < 15 MB
  (full 3D mode stays well below 900 MB).
- Supports vertical (flag=1) and inclined (flag=2) pillars with exact linear
  (X(z), Y(z)) interpolation and split-pillar quadrant branch mapping
  (p01->bmap[1], p00->bmap[3], p10->bmap[2], p11->bmap[0]).
- Supports PROP (tag=1 RLE and tag=0 restart raw b"c   " / b"ca  ") and
  PARTIALPROP (vectorized RLE via np.repeat in Fortran (I,J,K) order,
  version-safe post-box header, and duplicate-section disambiguation).
"""

import struct
from pathlib import Path
from typing import Any, BinaryIO, Dict, List, Optional, Sequence, Tuple, Union

from ecl_common import setup_conda_env

setup_conda_env()

import numpy as np  # noqa: E402


GSG_MAGIC = b"GSG000_b"
GSG_CRLF = b"\r\n1\n2\r34"
GSG_ENDIAN_MAGIC = 0x04030201


def _read_lstring(f: BinaryIO) -> str:
    len_bytes = f.read(4)
    if len(len_bytes) < 4:
        raise EOFError("Truncated GSG lstring length")
    n = struct.unpack("<i", len_bytes)[0]
    if n < 0:
        raise ValueError("Negative GSG lstring length: {}".format(n))
    raw = f.read(n)
    if len(raw) < n:
        raise EOFError("Truncated GSG lstring payload")
    return raw.decode("ascii", errors="replace")


class _ChunkedStream:
    """Buffered stream reader over a fixed byte span so PILLARS needs < 16 MB RAM."""

    def __init__(self, f: BinaryIO, start_offset: int, total_bytes: int, chunk_bytes: int = 8 * 1024 * 1024) -> None:
        self._f = f
        self._f.seek(start_offset)
        self._remaining = total_bytes
        self._chunk_bytes = chunk_bytes
        self._buf = bytearray()
        self._pos = 0

    def _ensure(self, n: int) -> None:
        avail = len(self._buf) - self._pos
        if avail >= n:
            return
        if self._pos > 0:
            del self._buf[: self._pos]
            self._pos = 0
        while len(self._buf) < n and self._remaining > 0:
            to_read = min(self._remaining, max(self._chunk_bytes, n - len(self._buf)))
            chunk = self._f.read(to_read)
            if not chunk:
                break
            self._buf.extend(chunk)
            self._remaining -= len(chunk)
        if len(self._buf) < n:
            raise EOFError("Unexpected EOF in GSG stream: needed {} bytes, got {}".format(n, len(self._buf)))

    def read_int32(self) -> int:
        self._ensure(4)
        val = struct.unpack_from("<i", self._buf, self._pos)[0]
        self._pos += 4
        return int(val)

    def read_ints(self, count: int) -> Tuple[int, ...]:
        nb = count * 4
        self._ensure(nb)
        vals = struct.unpack_from("<{}i".format(count), self._buf, self._pos)
        self._pos += nb
        return vals

    def read_doubles(self, count: int) -> np.ndarray:
        nb = count * 8
        self._ensure(nb)
        arr = np.frombuffer(self._buf, dtype="<f8", count=count, offset=self._pos).astype(np.float64, copy=True)
        self._pos += nb
        return arr

    def skip(self, nb: int) -> None:
        if nb <= 0:
            return
        avail = len(self._buf) - self._pos
        if avail >= nb:
            self._pos += nb
            return
        to_seek = nb - avail
        self._buf.clear()
        self._pos = 0
        if to_seek > self._remaining:
            raise EOFError("Cannot skip {} bytes past end of section".format(nb))
        self._f.seek(to_seek, 1)
        self._remaining -= to_seek


class GsgFile:
    """Context manager and reader for SLB INTERSECT GSG000_b binary files."""

    def __init__(self, path: Union[str, Path]) -> None:
        self.path = Path(path)
        self._f: Optional[BinaryIO] = None
        self._file_size: int = 0
        self._header: Optional[Dict[str, Any]] = None
        self._index_offset: Optional[int] = None
        self._sections: Optional[List[Dict[str, Any]]] = None
        self._axes: Optional[Dict[str, Any]] = None
        self._grid: Optional[Dict[str, Any]] = None
        self._areal: Optional[np.ndarray] = None
        self._full_pillars: Optional[Dict[str, Any]] = None

    def __enter__(self) -> "GsgFile":
        self.open()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def open(self) -> None:
        if self._f is None:
            self._f = self.path.open("rb")
            self._f.seek(0, 2)
            self._file_size = self._f.tell()
            self._f.seek(0)

    def close(self) -> None:
        if self._f is not None:
            self._f.close()
            self._f = None

    def _require_file(self) -> BinaryIO:
        if self._f is None:
            self.open()
        assert self._f is not None
        return self._f

    def read_header(self) -> Dict[str, Any]:
        if self._header is not None:
            return self._header
        f = self._require_file()
        f.seek(0)
        magic = f.read(8)
        if magic != GSG_MAGIC:
            raise ValueError("Invalid GSG magic {!r} in {}".format(magic, self.path))
        crlf = f.read(8)
        if crlf != GSG_CRLF:
            raise ValueError("Unexpected GSG CRLF tag {!r} in {}".format(crlf, self.path))
        endian, ver1, ver2 = struct.unpack("<Iii", f.read(12))
        if endian != GSG_ENDIAN_MAGIC:
            raise ValueError("Unexpected GSG endianness 0x{:08x} in {}".format(endian, self.path))
        sim = _read_lstring(f)
        rel = _read_lstring(f)
        extra = struct.unpack("<4i", f.read(16))
        try:
            rel_major = int(rel.split(".")[0])
        except Exception:
            rel_major = 0
        self._header = {
            "magic": magic.decode("ascii"),
            "ver1": ver1,
            "ver2": ver2,
            "sim": sim,
            "rel": rel,
            "rel_major": rel_major,
            "extra": extra,
            "header_end_offset": f.tell(),
        }
        return self._header

    def read_index(self) -> List[Dict[str, Any]]:
        if self._sections is not None:
            return self._sections
        f = self._require_file()
        if self._file_size < 16:
            raise ValueError("File too small to be GSG: {}".format(self.path))
        f.seek(self._file_size - 8)
        index_offset = struct.unpack("<Q", f.read(8))[0]
        if index_offset >= self._file_size:
            raise ValueError("Invalid GSG index_offset {} in {}".format(index_offset, self.path))
        f.seek(index_offset)
        idx_name = _read_lstring(f)
        if idx_name != "INDEX":
            raise ValueError("Expected INDEX section at {}, got {!r}".format(index_offset, idx_name))
        idx_tag, nsec = struct.unpack("<ii", f.read(8))
        raw_secs: List[Tuple[str, int, int]] = []
        for _ in range(nsec):
            sec_name = _read_lstring(f)
            sec_tag, payload_off = struct.unpack("<iQ", f.read(12))
            raw_secs.append((sec_name, sec_tag, payload_off))

        sections: List[Dict[str, Any]] = []
        for i, (sec_name, sec_tag, payload_off) in enumerate(raw_secs):
            if i + 1 < nsec:
                next_name = raw_secs[i + 1][0]
                next_payload = raw_secs[i + 1][2]
                next_hdr_off = next_payload - (4 + len(next_name.encode("ascii", errors="replace")) + 4)
            else:
                next_hdr_off = index_offset
            span = next_hdr_off - payload_off
            sections.append(
                {
                    "index": i,
                    "name": sec_name,
                    "tag": sec_tag,
                    "payload_offset": payload_off,
                    "span": span,
                }
            )

        self._index_offset = index_offset
        self._sections = sections
        return sections

    def _find_section(self, sec_name: str) -> Dict[str, Any]:
        for sec in self.read_index():
            if sec["name"] == sec_name:
                return sec
        raise KeyError("Section {!r} not found in {}".format(sec_name, self.path))

    def list_sections(self) -> List[Dict[str, Any]]:
        """List all GSG sections with lightweight property metadata (no large array reads)."""
        f = self._require_file()
        hdr = self.read_header()
        rel_major = hdr["rel_major"]
        out: List[Dict[str, Any]] = []
        for sec in self.read_index():
            item = dict(sec)
            nm = sec["name"]
            tg = sec["tag"]
            off = sec["payload_offset"]
            if nm == "PROP":
                f.seek(off)
                u1 = struct.unpack("<i", f.read(4))[0]
                pname = _read_lstring(f)
                dch = f.read(4).decode("ascii", errors="replace")
                i0, i1, i2 = struct.unpack("<3i", f.read(12))
                item["u1"] = u1
                item["prop_name"] = pname
                item["dtype_ch"] = dch
                item["meta_ints"] = (i0, i1, i2)
                if tg == 1:
                    item["mode"] = struct.unpack("<i", f.read(4))[0]
            elif nm == "PARTIALPROP":
                f.seek(off)
                rname = _read_lstring(f)
                pname = _read_lstring(f)
                dch = f.read(4).decode("ascii", errors="replace")
                box = struct.unpack("<6i", f.read(24))
                if rel_major < 2025:
                    # Check if 2-int or 1-int post-box header matches section span
                    pos_box = f.tell()
                    rem = (off + sec["span"]) - pos_box
                    val_sz = 4 if dch.startswith("i") else 8
                    pair_sz = 4 + val_sz
                    box_cnt = (box[1] - box[0] + 1) * (box[3] - box[2] + 1) * (box[5] - box[4] + 1)
                    if rem >= 12:
                        u_a, u_b, mode_2 = struct.unpack("<3i", f.read(12))
                        if (mode_2 == 1 and (rem - 12) % pair_sz == 0) or (
                            mode_2 == 0 and (rem - 12) == box_cnt * val_sz
                        ):
                            up = (u_a, u_b)
                            mode = mode_2
                        else:
                            f.seek(pos_box)
                            up = struct.unpack("<1i", f.read(4))
                            mode = struct.unpack("<i", f.read(4))[0]
                    else:
                        up = struct.unpack("<1i", f.read(4))
                        mode = struct.unpack("<i", f.read(4))[0]
                else:
                    up = struct.unpack("<2i", f.read(8))
                    mode = struct.unpack("<i", f.read(4))[0]
                item["region_name"] = rname
                item["prop_name"] = pname
                item["dtype_ch"] = dch
                item["box"] = box
                item["u_post"] = up
                item["mode"] = mode
            out.append(item)
        return out

    def read_axes(self) -> Dict[str, Any]:
        if self._axes is not None:
            return self._axes
        f = self._require_file()
        sec = self._find_section("AXES")
        f.seek(sec["payload_offset"])
        dirs = [f.read(4).decode("ascii", errors="replace").strip() for _ in range(3)]
        ints = struct.unpack("<2i", f.read(8))
        doubles = struct.unpack("<6d", f.read(48))
        self._axes = {
            "unit_tags": dirs,
            "ints": ints,
            "doubles": doubles,
            "origin_x": doubles[0],
            "origin_y": doubles[1],
            "origin_z": doubles[2],
            "rot_or_sin": doubles[3],
            "scale_or_cos": doubles[4],
            "scale_z": doubles[5],
        }
        return self._axes

    def to_world_xy(
        self, x_local: Union[float, np.ndarray], y_local: Union[float, np.ndarray]
    ) -> Tuple[Union[float, np.ndarray], Union[float, np.ndarray]]:
        axes = self.read_axes()
        ox = axes["origin_x"]
        oy = axes["origin_y"]
        s = axes["rot_or_sin"]
        c = axes["scale_or_cos"]
        if s == 0.0 and c == 1.0:
            return ox + x_local, oy + y_local
        return ox + c * x_local - s * y_local, oy + s * x_local + c * y_local

    def read_grid(self) -> Dict[str, Any]:
        if self._grid is not None:
            return self._grid
        f = self._require_file()
        sec = self._find_section("GRID")
        f.seek(sec["payload_offset"])
        flag = struct.unpack("<i", f.read(4))[0]
        grid_name = _read_lstring(f)
        unk, nx, ny, nz, act_flag = struct.unpack("<5i", f.read(20))
        kind = f.read(4).decode("ascii", errors="replace")
        k2 = struct.unpack("<i", f.read(4))[0]
        sub = f.read(8).decode("ascii", errors="replace")
        tail = struct.unpack("<2i", f.read(8))
        self._grid = {
            "flag": flag,
            "grid_name": grid_name,
            "unk": unk,
            "nx": nx,
            "ny": ny,
            "nz": nz,
            "act_flag": act_flag,
            "kind": kind,
            "k2": k2,
            "sub": sub,
            "tail": tail,
        }
        return self._grid

    def read_areal(self) -> np.ndarray:
        if self._areal is not None:
            return self._areal
        f = self._require_file()
        grid = self.read_grid()
        nx, ny = grid["nx"], grid["ny"]
        sec = self._find_section("AREAL")
        f.seek(sec["payload_offset"])
        hdr = struct.unpack("<4i", f.read(16))
        ncol = nx * ny
        raw = f.read(ncol * 24)
        if len(raw) < ncol * 24:
            raise EOFError("Truncated AREAL payload in {}".format(self.path))
        arr = np.frombuffer(raw, dtype="<i4").reshape((ncol, 6)).astype(np.int32, copy=True)
        # Ensure canonical col_idx = i0 + nx * j0 order
        if not np.array_equal(arr[:, 0], np.arange(ncol, dtype=np.int32)):
            order = np.argsort(arr[:, 0])
            arr = arr[order]
        self._areal = arr
        return self._areal

    def read_pillars(
        self, k_slice: Optional[Union[int, Tuple[int, int], Sequence[int]]] = None
    ) -> Dict[str, Any]:
        """Stream PILLARS section from disk.

        Args:
            k_slice:
              - None: read all (nz+1) Z-interfaces into memory.
              - int (1-based layer K): stream keeping only Z-interfaces (K-1, K).
              - (k0, k1) tuple (0-based inclusive Z-interface indices): keep k0..k1.
        """
        f = self._require_file()
        sec = self._find_section("PILLARS")
        stream = _ChunkedStream(f, sec["payload_offset"], sec["span"])
        hdr = stream.read_ints(16)
        npil = int(hdr[1])
        nzw = int(hdr[2])
        has_sub = bool(hdr[13] != 0)

        if k_slice is None:
            k0, k1 = 0, nzw - 1
        elif isinstance(k_slice, int):
            if k_slice < 1 or k_slice > nzw - 1:
                raise ValueError("k_slice layer {} out of range [1, {}]".format(k_slice, nzw - 1))
            k0, k1 = k_slice - 1, k_slice
        else:
            if len(k_slice) != 2:
                raise ValueError("k_slice sequence must have length 2, got {!r}".format(k_slice))
            k0, k1 = int(k_slice[0]), int(k_slice[1])
            if k0 < 0 or k1 >= nzw or k0 > k1:
                raise ValueError("Invalid k_slice ({}, {}) for nzw={}".format(k0, k1, nzw))

        nk = k1 - k0 + 1
        pil_coords = np.empty((npil, 6), dtype=np.float64)
        pil_z = np.empty((npil, nk), dtype=np.float64)
        split_pillars: Dict[int, Tuple[Tuple[int, int, int, int], np.ndarray]] = {}

        is_full = (k0 == 0 and k1 == nzw - 1)
        head_skip_bytes = k0 * 8
        tail_skip_bytes = (nzw - 1 - k1) * 8

        for pidx in range(npil):
            flag = stream.read_int32()
            if flag == 1:
                vals = stream.read_doubles(4)
                x_t, y_t, z_t, z_b = vals[0], vals[1], vals[2], vals[3]
                pil_coords[pidx, 0] = x_t
                pil_coords[pidx, 1] = y_t
                pil_coords[pidx, 2] = z_t
                pil_coords[pidx, 3] = x_t
                pil_coords[pidx, 4] = y_t
                pil_coords[pidx, 5] = z_b
            elif flag == 2:
                pil_coords[pidx, :] = stream.read_doubles(6)
            else:
                raise ValueError("Unknown GSG pillar flag {} at pillar {}".format(flag, pidx))

            if has_sub:
                sub = stream.read_int32()
                if sub == 1:
                    if is_full:
                        pil_z[pidx, :] = stream.read_doubles(nzw)
                    else:
                        if head_skip_bytes:
                            stream.skip(head_skip_bytes)
                        pil_z[pidx, :] = stream.read_doubles(nk)
                        if tail_skip_bytes:
                            stream.skip(tail_skip_bytes)
                elif sub >= 2:
                    bmap = stream.read_ints(4)
                    if is_full:
                        z_all = stream.read_doubles(sub * nzw).reshape((sub, nzw))
                    else:
                        z_all = np.empty((sub, nk), dtype=np.float64)
                        for b in range(sub):
                            if head_skip_bytes:
                                stream.skip(head_skip_bytes)
                            z_all[b, :] = stream.read_doubles(nk)
                            if tail_skip_bytes:
                                stream.skip(tail_skip_bytes)
                    pil_z[pidx, :] = z_all[0, :]
                    split_pillars[pidx] = ((int(bmap[0]), int(bmap[1]), int(bmap[2]), int(bmap[3])), z_all)
                else:
                    raise ValueError("Invalid GSG pillar sub={} at pillar {}".format(sub, pidx))
            else:
                if is_full:
                    pil_z[pidx, :] = stream.read_doubles(nzw)
                else:
                    if head_skip_bytes:
                        stream.skip(head_skip_bytes)
                    pil_z[pidx, :] = stream.read_doubles(nk)
                    if tail_skip_bytes:
                        stream.skip(tail_skip_bytes)

        result = {
            "hdr": hdr,
            "npil": npil,
            "nzw": nzw,
            "has_sub": has_sub,
            "k_range": (k0, k1),
            "pil_coords": pil_coords,
            "pil_z": pil_z,
            "split_pillars": split_pillars,
        }
        if is_full:
            self._full_pillars = result
        return result

    def compute_layer_geometry(self, k_1based: int) -> Dict[str, np.ndarray]:
        """Compute (nx, ny) cell geometry arrays for 1-based layer K."""
        grid = self.read_grid()
        nx, ny, nz = grid["nx"], grid["ny"], grid["nz"]
        if k_1based < 1 or k_1based > nz:
            raise ValueError("k_1based {} out of range [1, {}]".format(k_1based, nz))

        areal = self.read_areal()
        p01 = areal[:, 2]
        p00 = areal[:, 3]
        p10 = areal[:, 4]
        p11 = areal[:, 5]

        if self._full_pillars is not None:
            k0 = k_1based - 1
            pil_coords = self._full_pillars["pil_coords"]
            pil_z_pair = self._full_pillars["pil_z"][:, k0 : k0 + 2]
            split_src = self._full_pillars["split_pillars"]
            split_slice = {
                pidx: (bmap, z_all[:, k0 : k0 + 2]) for pidx, (bmap, z_all) in split_src.items()
            }
        else:
            p_data = self.read_pillars(k_slice=k_1based)
            pil_coords = p_data["pil_coords"]
            pil_z_pair = p_data["pil_z"]
            split_slice = p_data["split_pillars"]

        npil = pil_coords.shape[0]
        zt_base = pil_z_pair[:, 0]
        zb_base = pil_z_pair[:, 1]

        zt_01 = zt_base[p01].copy()
        zb_01 = zb_base[p01].copy()
        zt_00 = zt_base[p00].copy()
        zb_00 = zb_base[p00].copy()
        zt_10 = zt_base[p10].copy()
        zb_10 = zb_base[p10].copy()
        zt_11 = zt_base[p11].copy()
        zb_11 = zb_base[p11].copy()

        if split_slice:
            n_split = len(split_slice)
            max_sub = max(z_sub.shape[0] for (_, z_sub) in split_slice.values())
            split_lookup = np.full(npil, -1, dtype=np.int32)
            split_bmap = np.zeros((n_split, 4), dtype=np.int32)
            split_z = np.zeros((n_split, max_sub, 2), dtype=np.float64)
            for s_idx, (pidx, (bmap, z_sub)) in enumerate(split_slice.items()):
                split_lookup[pidx] = s_idx
                split_bmap[s_idx, :] = bmap
                split_z[s_idx, : z_sub.shape[0], :] = z_sub

            # Exact quadrant branch mapping:
            # p01 -> bmap[1], p00 -> bmap[3], p10 -> bmap[2], p11 -> bmap[0]
            for pil_arr, q_idx, zt_arr, zb_arr in (
                (p01, 1, zt_01, zb_01),
                (p00, 3, zt_00, zb_00),
                (p10, 2, zt_10, zb_10),
                (p11, 0, zt_11, zb_11),
            ):
                sid = split_lookup[pil_arr]
                mask = sid >= 0
                if np.any(mask):
                    s_hit = sid[mask]
                    br = split_bmap[s_hit, q_idx]
                    zt_arr[mask] = split_z[s_hit, br, 0]
                    zb_arr[mask] = split_z[s_hit, br, 1]

        def _corner_xy(pil_arr: np.ndarray, zt_arr: np.ndarray, zb_arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            z_mid = 0.5 * (zt_arr + zb_arr)
            c = pil_coords[pil_arr]
            x_t = c[:, 0]
            y_t = c[:, 1]
            z_t = c[:, 2]
            x_b = c[:, 3]
            y_b = c[:, 4]
            z_b = c[:, 5]
            dz_p = z_b - z_t
            valid = np.abs(dz_p) > 1e-12
            safe_dz = np.where(valid, dz_p, 1.0)
            t = np.where(valid, (z_mid - z_t) / safe_dz, 0.0)
            return x_t + t * (x_b - x_t), y_t + t * (y_b - y_t)

        x01, y01 = _corner_xy(p01, zt_01, zb_01)
        x00, y00 = _corner_xy(p00, zt_00, zb_00)
        x10, y10 = _corner_xy(p10, zt_10, zb_10)
        x11, y11 = _corner_xy(p11, zt_11, zb_11)

        x_local = (0.25 * (x01 + x00 + x10 + x11)).reshape((nx, ny), order="F")
        y_local = (0.25 * (y01 + y00 + y10 + y11)).reshape((nx, ny), order="F")
        x_world, y_world = self.to_world_xy(x_local, y_local)

        z_top_stack = np.stack([zt_01, zt_00, zt_10, zt_11], axis=-1).reshape((nx, ny, 4), order="F")
        z_bot_stack = np.stack([zb_01, zb_00, zb_10, zb_11], axis=-1).reshape((nx, ny, 4), order="F")

        tops = np.min(z_top_stack, axis=-1)
        bottoms = np.max(z_bot_stack, axis=-1)
        depth = 0.5 * (np.mean(z_top_stack, axis=-1) + np.mean(z_bot_stack, axis=-1))
        dz = np.mean(z_bot_stack, axis=-1) - np.mean(z_top_stack, axis=-1)

        xm_w = 0.5 * (x00 + x01)
        ym_w = 0.5 * (y00 + y01)
        xm_e = 0.5 * (x10 + x11)
        ym_e = 0.5 * (y10 + y11)
        dx = np.hypot(xm_e - xm_w, ym_e - ym_w).reshape((nx, ny), order="F")

        xm_s = 0.5 * (x00 + x10)
        ym_s = 0.5 * (y00 + y10)
        xm_n = 0.5 * (x01 + x11)
        ym_n = 0.5 * (y01 + y11)
        dy = np.hypot(xm_n - xm_s, ym_n - ym_s).reshape((nx, ny), order="F")

        return {
            "x_local": x_local,
            "y_local": y_local,
            "x_world": x_world,
            "y_world": y_world,
            "tops": tops,
            "bottoms": bottoms,
            "depth": depth,
            "dx": dx,
            "dy": dy,
            "dz": dz,
            "z_top_corners": z_top_stack,
            "z_bot_corners": z_bot_stack,
        }

    def read_prop(self, name: str, k_1based: Optional[int] = None) -> np.ndarray:
        """Read a PROP section (tag=1 RLE in geom_and_props, or tag=0 raw in reservoir.gsg)."""
        f = self._require_file()
        grid = self.read_grid()
        nx, ny, nz = grid["nx"], grid["ny"], grid["nz"]

        target_sec: Optional[Dict[str, Any]] = None
        for sec in self.read_index():
            if sec["name"] != "PROP":
                continue
            f.seek(sec["payload_offset"])
            _u1 = struct.unpack("<i", f.read(4))[0]
            pname = _read_lstring(f)
            if pname == name:
                target_sec = sec
                break

        if target_sec is None:
            raise KeyError("PROP {!r} not found in {}".format(name, self.path))

        off = target_sec["payload_offset"]
        span = target_sec["span"]
        tg = target_sec["tag"]
        f.seek(off)
        _u1 = struct.unpack("<i", f.read(4))[0]
        _pname = _read_lstring(f)
        dch = f.read(4)

        if tg == 1:
            _u2, _u3, total, mode = struct.unpack("<4i", f.read(16))
            rem = (off + span) - f.tell()
            raw = f.read(rem)
            if mode == 1:
                rle_dt = np.dtype([("cnt", "<i4"), ("val", "<i4")], align=False)
                pairs = np.frombuffer(raw, dtype=rle_dt)
                arr = np.repeat(pairs["val"], pairs["cnt"]).astype(np.int32, copy=False)
            elif mode == 0:
                arr = np.frombuffer(raw[: total * 4], dtype="<i4").astype(np.int32, copy=True)
            else:
                raise ValueError("Unsupported PROP tag=1 mode={} for {!r}".format(mode, name))
            if len(arr) != total:
                raise ValueError(
                    "PROP {!r} decoded length {} != expected {}".format(name, len(arr), total)
                )
            if k_1based is not None:
                if k_1based < 1 or k_1based > nz:
                    raise ValueError("k_1based {} out of range [1, {}]".format(k_1based, nz))
                k0 = k_1based - 1
                nxy = nx * ny
                slc = arr[k0 * nxy : (k0 + 1) * nxy].reshape((nx, ny), order="F").copy()
                del arr
                return slc
            return arr

        if tg == 0:
            flag, _u2, count = struct.unpack("<3i", f.read(12))
            rem = (off + span) - f.tell()
            if dch == b"c   ":
                expected_bytes = count * 4
                if rem < expected_bytes:
                    raise EOFError(
                        "PROP {!r} b'c   ' short payload: {} < {}".format(name, rem, expected_bytes)
                    )
                if k_1based is not None:
                    if k_1based < 1 or k_1based > nz:
                        raise ValueError("k_1based {} out of range [1, {}]".format(k_1based, nz))
                    k0 = k_1based - 1
                    nxy = nx * ny
                    f.seek(k0 * nxy * 4, 1)
                    raw = f.read(nxy * 4)
                    return np.frombuffer(raw, dtype="<i4").astype(np.int32, copy=True).reshape((nx, ny), order="F")
                raw = f.read(expected_bytes)
                return np.frombuffer(raw, dtype="<i4").astype(np.int32, copy=True)

            if dch == b"ca  ":
                if k_1based is not None:
                    raise ValueError(
                        "Cannot slice active-only PROP {!r} (dtype b'ca  ') by k_1based without Activity mask".format(
                            name
                        )
                    )
                if flag == 2:
                    expected_bytes = count * 8
                    if rem < expected_bytes:
                        raise EOFError("PROP {!r} short float64 payload".format(name))
                    raw = f.read(expected_bytes)
                    return np.frombuffer(raw, dtype="<f8").astype(np.float64, copy=True)
                elif flag == 0:
                    expected_bytes = count * 4
                    if rem < expected_bytes:
                        raise EOFError("PROP {!r} short int32 payload".format(name))
                    raw = f.read(expected_bytes)
                    return np.frombuffer(raw, dtype="<i4").astype(np.int32, copy=True)
                else:
                    raise ValueError("Unsupported PROP b'ca  ' flag={} for {!r}".format(flag, name))

            raise ValueError("Unsupported PROP tag=0 dtype_ch={!r} for {!r}".format(dch, name))

        raise ValueError("Unsupported PROP tag={} for {!r}".format(tg, name))

    def read_partialprop(self, name: str, k_1based: Optional[int] = None) -> np.ndarray:
        """Read a PARTIALPROP section (e.g. PORO, PERMX, ACTNUM, FIPNUM).

        Deduplicates repeated sections with the same prop_name (e.g. duplicate
        ACTNUM entries), decodes vectorized RLE in Fortran (I, J, K) order,
        and slices only layer k_1based before dropping full 3D arrays when requested.
        """
        arr, _box = self.read_partialprop_with_box(name, k_1based=k_1based)
        return arr

    def read_partialprop_with_box(
        self, name: str, k_1based: Optional[int] = None
    ) -> Tuple[np.ndarray, Tuple[int, int, int, int, int, int]]:
        f = self._require_file()
        hdr = self.read_header()
        grid = self.read_grid()
        nx, ny, nz = grid["nx"], grid["ny"], grid["nz"]
        rel_major = hdr["rel_major"]

        candidates: List[Tuple[Dict[str, Any], Tuple[int, int, int, int, int, int], bytes, int, int]] = []
        for sec in self.read_index():
            if sec["name"] != "PARTIALPROP":
                continue
            off = sec["payload_offset"]
            f.seek(off)
            _rname = _read_lstring(f)
            pname = _read_lstring(f)
            if pname != name:
                continue
            dch = f.read(4)
            box = struct.unpack("<6i", f.read(24))
            pos_after_box = f.tell()
            rem_after_box = (off + sec["span"]) - pos_after_box
            candidates.append((sec, box, dch, pos_after_box, rem_after_box))

        if not candidates:
            raise KeyError("PARTIALPROP {!r} not found in {}".format(name, self.path))

        # Prefer full-grid box match when duplicates exist (e.g. ACTNUM_..._1 vs ..._1_1)
        chosen = candidates[0]
        for cand in candidates:
            if cand[1] == (1, nx, 1, ny, 1, nz):
                chosen = cand
                break

        sec, box, dch, pos_after_box, rem_after_box = chosen
        i1, i2, j1, j2, k1, k2 = box
        bx = i2 - i1 + 1
        by = j2 - j1 + 1
        bz = k2 - k1 + 1
        box_count = bx * by * bz

        if dch == b"i   ":
            val_dt = "<i4"
            out_dt = np.int32
            val_sz = 4
        elif dch == b"d   ":
            val_dt = "<f8"
            out_dt = np.float64
            val_sz = 8
        else:
            raise ValueError("Unsupported PARTIALPROP dtype_ch={!r} for {!r}".format(dch, name))
        pair_sz = 4 + val_sz

        f.seek(pos_after_box)
        mode: Optional[int] = None
        data_bytes = 0

        # Detect 2-int vs 1-int post-box header reliably against exact byte span
        if rem_after_box >= 12:
            _u1, _u2, mode_2 = struct.unpack("<3i", f.read(12))
            rem_2 = rem_after_box - 12
            if (mode_2 == 1 and rem_2 % pair_sz == 0) or (
                mode_2 == 0 and rem_2 == box_count * val_sz
            ):
                mode = mode_2
                data_bytes = rem_2

        if mode is None and rem_after_box >= 8:
            f.seek(pos_after_box)
            _u1, mode_1 = struct.unpack("<2i", f.read(8))
            rem_1 = rem_after_box - 8
            if (mode_1 == 1 and rem_1 % pair_sz == 0) or (
                mode_1 == 0 and rem_1 == box_count * val_sz
            ):
                mode = mode_1
                data_bytes = rem_1

        if mode is None:
            raise ValueError(
                "Could not align PARTIALPROP {!r} post-box header (rel_major={}, rem={})".format(
                    name, rel_major, rem_after_box
                )
            )

        raw = f.read(data_bytes)
        if mode == 1:
            rle_dt = np.dtype([("cnt", "<i4"), ("val", val_dt)], align=False)
            pairs = np.frombuffer(raw, dtype=rle_dt)
            arr = np.repeat(pairs["val"], pairs["cnt"]).astype(out_dt, copy=False)
        elif mode == 0:
            arr = np.frombuffer(raw, dtype=val_dt).astype(out_dt, copy=True)
        else:
            raise ValueError("Unsupported PARTIALPROP mode={} for {!r}".format(mode, name))

        if len(arr) != box_count:
            raise ValueError(
                "PARTIALPROP {!r} decoded length {} != box_count {}".format(name, len(arr), box_count)
            )

        if k_1based is not None:
            if k_1based < k1 or k_1based > k2:
                raise ValueError(
                    "k_1based {} outside PARTIALPROP {!r} K-range [{}, {}]".format(
                        k_1based, name, k1, k2
                    )
                )
            k_rel = k_1based - k1
            nxy = bx * by
            slc = arr[k_rel * nxy : (k_rel + 1) * nxy].reshape((bx, by), order="F").copy()
            del arr
            return slc, box

        return arr, box
