# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: Apache-2.0

"""Pure-Python lossless F32 -> BF16 compaction for ExecuTorch DFlash2 .ptn drafts.

Glimmer 1.5's native DFlash2 draft stores 12 large projection/codebook weights
(`kernel_projection.weight` and `codebook.weight`) as F32 whose low 16 bits are
all zero. Converting those tensors to BF16 saves ~408.6 MiB of VRAM while
expanding back to the exact original F32 bytes.
"""

from __future__ import annotations

import array
import hashlib
import json
import os
import struct
import sys
import tempfile
import zipfile
from pathlib import Path

TARGET_SUFFIXES = ("kernel_projection.weight", "codebook.weight")
SCALAR_TYPE_FLOAT = 6
SCALAR_TYPE_BFLOAT16 = 15
_CHUNK_BYTES = 16 * 1024 * 1024  # multiple of 4 bytes


def _u16(buf: bytes | bytearray, off: int) -> int:
    return struct.unpack_from("<H", buf, off)[0]


def _i32(buf: bytes | bytearray, off: int) -> int:
    return struct.unpack_from("<i", buf, off)[0]


def _u32(buf: bytes | bytearray, off: int) -> int:
    return struct.unpack_from("<I", buf, off)[0]


def _fb_field_pos(buf: bytes | bytearray, table: int, slot: int) -> int | None:
    """Return absolute byte offset of a FlatBuffers table field, or None if absent."""
    vtable = table - _i32(buf, table)
    vtable_len = _u16(buf, vtable)
    if slot >= vtable_len:
        return None
    field_off = _u16(buf, vtable + slot)
    return None if field_off == 0 else table + field_off


def _fb_table(buf: bytes | bytearray, field_pos: int) -> int:
    return field_pos + _u32(buf, field_pos)


def _fb_string(buf: bytes | bytearray, field_pos: int) -> str:
    start = field_pos + _u32(buf, field_pos)
    length = _u32(buf, start)
    return bytes(buf[start + 4 : start + 4 + length]).decode("utf-8")


def _fb_table_vector(buf: bytes | bytearray, field_pos: int) -> list[int]:
    vec = field_pos + _u32(buf, field_pos)
    count = _u32(buf, vec)
    base = vec + 4
    return [base + i * 4 + _u32(buf, base + i * 4) for i in range(count)]


def _find_target_dtype_offsets(ptg: bytes | bytearray) -> dict[str, int]:
    """Locate `TensorMeta.dtype` byte offsets for F32 target constants in `program.ptg`.

    Layout from `native_graph.fbs`:
      Program:        slot 6 -> methods: [Method]
      Method:         slot 8 -> constants: [NamedTensorRef]
      NamedTensorRef: slot 6 -> data_key: string, slot 8 -> meta: TensorMeta
      TensorMeta:     slot 4 -> dtype: ScalarType (byte; FLOAT=6, BFLOAT16=15)
    """
    if len(ptg) < 8:
        return {}
    root = _u32(ptg, 0)
    methods_field = _fb_field_pos(ptg, root, 6)
    if methods_field is None:
        return {}
    methods = _fb_table_vector(ptg, methods_field)
    if not methods:
        return {}
    constants_field = _fb_field_pos(ptg, methods[0], 8)
    if constants_field is None:
        return {}
    offsets: dict[str, int] = {}
    for ref in _fb_table_vector(ptg, constants_field):
        key_field = _fb_field_pos(ptg, ref, 6)
        meta_field = _fb_field_pos(ptg, ref, 8)
        if key_field is None or meta_field is None:
            continue
        data_key = _fb_string(ptg, key_field)
        if not data_key.endswith(TARGET_SUFFIXES):
            continue
        meta = _fb_table(ptg, meta_field)
        dtype_pos = _fb_field_pos(ptg, meta, 4)
        if dtype_pos is None:
            continue
        dtype = ptg[dtype_pos]
        if dtype == SCALAR_TYPE_FLOAT:
            offsets[data_key] = dtype_pos
        elif dtype == SCALAR_TYPE_BFLOAT16:
            continue
        else:
            return {}
    return offsets


def _read_exact(stream, n: int) -> bytes:
    chunks = []
    remaining = n
    while remaining > 0:
        chunk = stream.read(remaining)
        if not chunk:
            raise ValueError(f"Unexpected EOF ({remaining} bytes remaining)")
        chunks.append(chunk)
        remaining -= len(chunk)
    return chunks[0] if len(chunks) == 1 else b"".join(chunks)


def _read_safetensors_header(zf: zipfile.ZipFile) -> tuple[dict, bytes, int]:
    with zf.open("program.safetensors") as f:
        raw_len = _read_exact(f, 8)
        hdr_len = int.from_bytes(raw_len, "little")
        hdr_bytes = _read_exact(f, hdr_len)
    return json.loads(hdr_bytes), hdr_bytes, 8 + hdr_len


def _compact_f32_chunk_to_bf16(chunk: bytes, key: str) -> bytes:
    if len(chunk) % 4 != 0:
        raise ValueError(f"{key} byte length {len(chunk)} is not a multiple of 4")
    words = array.array("H")
    words.frombytes(chunk)
    if sys.byteorder != "little":
        words.byteswap()
    if words[0::2].tobytes().strip(b"\x00"):
        raise ValueError(f"{key} cannot be represented losslessly in BF16")
    high = words[1::2]
    if sys.byteorder != "little":
        high.byteswap()
    return high.tobytes()


def compact_draft_bf16(src: Path, out: Path, *, overwrite: bool = False) -> tuple[int, int]:
    """Losslessly compact BF16-representable F32 DFlash2 weights from `src` into `out`.

    Returns `(num_compacted_tensors, saved_bytes)`. Raises `ValueError` if the
    package does not contain lossless F32 target weights or if `out` exists
    without `overwrite=True`.
    """
    if out.exists() and not overwrite:
        raise FileExistsError(f"Output already exists: {out}")
    if sys.byteorder != "little":
        raise RuntimeError("DFlash2 BF16 compaction requires a little-endian host")

    with zipfile.ZipFile(src) as z:
        names = z.namelist()
        if "program.ptg" not in names or "program.safetensors" not in names:
            raise ValueError(f"Not a native .ptn package: {src}")
        raw_ptg = bytearray(z.read("program.ptg"))
        dtype_offsets = _find_target_dtype_offsets(raw_ptg)
        if not dtype_offsets:
            raise ValueError(f"No compactable F32 DFlash2 target weights found in {src}")
        head, _hdr_bytes, data_start = _read_safetensors_header(z)

        # Verify every target key exists as F32 in safetensors too.
        for k, pos in dtype_offsets.items():
            entry = head.get(k)
            if not isinstance(entry, dict) or entry.get("dtype") != "F32":
                raise ValueError(f"Safetensors dtype mismatch for {k}")
            raw_ptg[pos] = SCALAR_TYPE_BFLOAT16

        # Build updated safetensors header preserving original key order and byte layout order.
        ordered = sorted(
            ((k, v) for k, v in head.items() if isinstance(v, dict) and "data_offsets" in v),
            key=lambda item: item[1]["data_offsets"][0],
        )
        new_head: dict = {k: (dict(v) if isinstance(v, dict) else v) for k, v in head.items()}
        offset = 0
        tensor_plan: list[tuple[str, int, int, bool]] = []
        for k, meta in ordered:
            start, end = meta["data_offsets"]
            length = end - start
            compact = k in dtype_offsets
            if compact and length % 4 != 0:
                raise ValueError(f"{k} byte length {length} is not divisible by 4")
            new_len = length // 2 if compact else length
            updated = new_head[k]
            if compact:
                updated["dtype"] = "BF16"
            updated["data_offsets"] = [offset, offset + new_len]
            tensor_plan.append((k, start, length, compact))
            offset += new_len

        header_json = json.dumps(new_head, separators=(",", ":")).encode("utf-8")
        header_json += b" " * (-(len(header_json) + 8) % 64)

        out.parent.mkdir(parents=True, exist_ok=True)
        fd, temp_name = tempfile.mkstemp(prefix=f".{out.name}.", suffix=".part", dir=out.parent)
        os.close(fd)
        temp_path = Path(temp_name)
        try:
            with zipfile.ZipFile(temp_path, "w") as dest:
                for name in names:
                    if name != "program.safetensors":
                        dest.writestr(name, bytes(raw_ptg) if name == "program.ptg" else z.read(name))
                        continue
                    info = zipfile.ZipInfo(name)
                    pad = -(dest.fp.tell() + 30 + len(name) + 4) % 64
                    info.extra = struct.pack("<HH", 0xFEED, pad) + bytes(pad)
                    with dest.open(info, "w") as dst_stream, z.open("program.safetensors") as src_stream:
                        _read_exact(src_stream, data_start)
                        dst_stream.write(struct.pack("<Q", len(header_json)) + header_json)
                        cursor = 0
                        for k, start, length, compact in tensor_plan:
                            if start != cursor:
                                raise ValueError(f"Non-contiguous safetensors layout at {k}: {start} != {cursor}")
                            remaining = length
                            while remaining > 0:
                                step = min(remaining, _CHUNK_BYTES)
                                chunk = _read_exact(src_stream, step)
                                dst_stream.write(_compact_f32_chunk_to_bf16(chunk, k) if compact else chunk)
                                remaining -= step
                            cursor += length

            # Sanity-verify written package metadata before publishing atomically.
            with zipfile.ZipFile(temp_path) as check:
                if check.read("program.ptg") != bytes(raw_ptg):
                    raise ValueError("Compacted program.ptg verification failed")
                check_head, _, _ = _read_safetensors_header(check)
                if check_head != new_head:
                    raise ValueError("Compacted safetensors header verification failed")
            os.replace(temp_path, out)
        except BaseException:
            temp_path.unlink(missing_ok=True)
            raise

    saved = src.stat().st_size - out.stat().st_size
    return len(dtype_offsets), saved


def _cache_dir() -> Path:
    override = os.environ.get("MUSE_CACHE_DIR")
    if override:
        return Path(override).expanduser()
    xdg = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg).expanduser() if xdg else Path.home() / ".cache"
    return base / "muse-inference" / "dflash-bf16"


def maybe_compact_dflash_bf16(draft: Path) -> Path:
    """Return a cached lossless BF16-compacted copy of `draft`, or `draft` unchanged.

    Never modifies `draft` in place so Hugging Face snapshot hashes stay valid.
    Returns `draft` untouched if already compacted, not a valid DFlash2 package,
    disabled via `MUSE_COMPACT_DFLASH_BF16=0`, or if compaction fails.
    """
    if os.environ.get("MUSE_COMPACT_DFLASH_BF16", "1") == "0":
        return draft
    if sys.byteorder != "little":
        return draft
    try:
        if not draft.is_file() or draft.stat().st_size < 1024:
            return draft
        with zipfile.ZipFile(draft) as z:
            names = z.namelist()
            if "program.ptg" not in names or "program.safetensors" not in names:
                return draft
            ptg = z.read("program.ptg")
            dtype_offsets = _find_target_dtype_offsets(ptg)
            if not dtype_offsets:
                return draft
            head, hdr_bytes, _ = _read_safetensors_header(z)
            if not all(isinstance(head.get(k), dict) and head[k].get("dtype") == "F32" for k in dtype_offsets):
                return draft
        fingerprint = hashlib.sha256()
        fingerprint.update(struct.pack("<Q", draft.stat().st_size))
        fingerprint.update(ptg)
        fingerprint.update(hdr_bytes)
        cached = _cache_dir() / f"{draft.stem}-{fingerprint.hexdigest()[:16]}.bf16.ptn"
        if cached.is_file():
            try:
                with zipfile.ZipFile(cached) as cz:
                    if "program.ptg" in cz.namelist() and "program.safetensors" in cz.namelist():
                        return cached
            except zipfile.BadZipFile:
                cached.unlink(missing_ok=True)
        count, saved = compact_draft_bf16(draft, cached, overwrite=True)
        print(
            f"[Muse] Compacted DFlash2 draft ({count} F32->BF16 lossless weights, "
            f"saved {saved / (1024 * 1024):.1f} MiB): {cached}",
            file=sys.stderr,
            flush=True,
        )
        return cached
    except Exception as exc:
        print(
            f"[Muse] Skipped automatic DFlash2 BF16 compaction ({exc}); using {draft.name}.",
            file=sys.stderr,
            flush=True,
        )
        return draft
