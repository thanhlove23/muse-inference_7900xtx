"""Repack the pinned Glimmer CUDA weights into the Seven R4 native graph.

The layout records byte offsets, not weights. PTG templates contain graph
structure only. Never load or execute code from a downloaded model.
"""

import json
import os
import shutil
import struct
import zipfile
from pathlib import Path

import numpy as np

from .dflash_bf16 import compact_draft_bf16

DATA = Path(__file__).with_name("seven")
E2M1 = np.array([0.0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6], dtype="<f4")
E4M3 = np.array(
    [np.ldexp(i, -9) if i < 8 else np.ldexp(1 + (i & 7) / 8, (i >> 3) - 7) for i in range(127)],
    dtype="<f4",
)


def _read(fd, offset, size):
    data = os.pread(fd, size, offset)
    if len(data) != size:
        raise ValueError(f"Truncated NVFP4 input at byte {offset}")
    return data


def _project(fd, entry, writer):
    # Q/K use split-half RoPE. Each block packs four scales then four
    # 16-element groups, pairing the first eight nibbles with the last eight.
    rows, columns = entry["shape"][0], entry["columns"]
    role = entry["role"]
    for start in range(0, rows, 128):
        n = min(128, rows - start)

        def load(offset, stride):
            raw = _read(fd, offset + start * stride, n * stride)
            array = np.frombuffer(raw, np.uint8).reshape(n, stride)
            if role in ("q", "k"):
                return array.reshape(64, 2, stride).transpose(1, 0, 2).reshape(128, stride)
            return array

        codes = load(entry["codes"], columns // 2).reshape(-1, 8)
        scales = load(entry["scales"], columns // 16)
        if role == "embedding":
            divisor = struct.unpack("<f", _read(fd, entry["other"], 4))[0]
            indices = np.empty((len(codes), 16), np.uint8)
            indices[:, ::2], indices[:, 1::2] = codes & 15, codes >> 4
            scale = np.divide(E4M3[scales], divisor, dtype=np.float32)
            bits = (E2M1[indices] * scale.reshape(-1, 1)).view("<u4")
            # BF16 round-to-nearest-even, preserving negative zero.
            writer.write(((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype("<u2").tobytes())
        else:
            packed = np.empty((len(codes) // 4, 36), np.uint8)
            packed[:, :4] = scales.reshape(-1, 4)
            pairs = packed[:, 4:].reshape(-1, 4, 8)
            codes = codes.reshape(-1, 4, 8)
            pairs[:, :, ::2] = (codes[:, :, :4] & 15) | (codes[:, :, 4:] << 4)
            pairs[:, :, 1::2] = (codes[:, :, :4] >> 4) | (codes[:, :, 4:] & 240)
            writer.write(packed.tobytes())


def convert_target(source: Path, destination: Path):
    layout = json.loads((DATA / "layout.json").read_text())
    tensors = {}
    end = 0
    for name, item in layout.items():
        start, end = end, end + item["size"]
        tensors[name] = dict(dtype=item["dtype"], shape=item["shape"], data_offsets=[start, end])
    header = json.dumps(tensors, separators=(",", ":")).encode()
    header += b" " * (-len(header) % 8)
    contract = {}

    def info(name):
        return zipfile.ZipInfo(name, (2026, 12, 23, 0, 0, 0))

    with source.open("rb") as blob, zipfile.ZipFile(destination, "x") as out:
        fd = blob.fileno()
        out.writestr(info("program.ptg"), (DATA / "target.ptg").read_bytes())
        with out.open(info("program.safetensors"), "w", force_zip64=True) as writer:
            writer.write(struct.pack("<Q", len(header)) + header)
            for name, item in layout.items():
                if "constant" in item:
                    writer.write(bytes.fromhex(item["constant"]))
                elif "offset" in item:
                    writer.write(_read(fd, item["offset"], item["size"]))
                else:
                    role = item["role"]
                    if role != "embedding":
                        gain = layout[name + ".port_weight_global"]["offset"]
                        contract[name] = dict(
                            logical_shape=[item["shape"][0], item["columns"]],
                            role=role,
                            weight=_read(fd, gain, 4).hex(),
                            other=_read(fd, item["other"], 4).hex(),
                            other_role="static_input_scale"
                            if role in ("gate", "up", "down")
                            else "weight_global_divisor",
                        )
                    _project(fd, item, writer)
        for filename in ("aliases.json", "metadata.json", "annotations.json"):
            out.writestr(info(filename), (DATA / ("target-" + filename)).read_bytes())
        aliases = json.loads((DATA / "target-aliases.json").read_text())
        contract.update(
            {key: contract[owner] for key, owner in aliases.items() if owner in contract}
        )
        out.writestr(info("nvfp4-contract.json"), json.dumps(contract, sort_keys=True))


def convert_draft(source: Path, destination: Path):
    """Preserve compacted private tensors. Bind the shared embedding and head to NVFP4."""
    compact = destination.with_suffix(".bf16")
    compact_draft_bf16(source, compact)

    def info(name):
        return zipfile.ZipInfo(name, (2026, 12, 23, 20, 27, 38))

    with zipfile.ZipFile(compact) as raw, zipfile.ZipFile(destination, "x") as out:
        out.writestr(info("program.ptg"), (DATA / "draft.ptg").read_bytes())
        with (
            raw.open("program.safetensors") as src,
            out.open("program.safetensors", "w", force_zip64=True) as dst,
        ):
            shutil.copyfileobj(src, dst, 8 << 20)
        for filename in ("metadata.json", "annotations.json"):
            out.writestr(info(filename), (DATA / ("draft-" + filename)).read_bytes())
    compact.unlink()
