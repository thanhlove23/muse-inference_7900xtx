"""Losslessly compact the twelve BF16-representable DFlash2 weights."""

import argparse
import json
import os
import struct
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("input", type=Path)
parser.add_argument("output", type=Path)
parser.add_argument("--flatc", default="flatc")
parser.add_argument(
    "--schema",
    type=Path,
    default=Path(__file__).resolve().parents[1]
    / "third-party/executorch/backends/native/serialization/native_graph.fbs",
)
args = parser.parse_args()
if not __debug__:
    parser.error("Verification requires Python without -O")
if args.output.exists():
    parser.error("Output already exists")

src, out = args.input, args.output
kind = ("kernel_projection.weight", "codebook.weight")


def decode(raw):
    graph = work / "check.ptg"
    graph.write_bytes(raw)
    subprocess.run(
        [args.flatc, "--strict-json", "--json", "-o", work, args.schema, "--", graph], check=True
    )
    return json.loads((work / "check.json").read_text())


def tensors(z):
    b = z.read("program.safetensors")
    n = int.from_bytes(b[:8], "little")
    return json.loads(b[8 : 8 + n]), memoryview(b)[8 + n :]


with tempfile.TemporaryDirectory(dir=out.parent) as directory, zipfile.ZipFile(src) as z:
    work = Path(directory)
    subprocess.run([args.flatc, "--python", "-o", work, args.schema], check=True)
    sys.path.insert(0, str(work))
    from native_backend.Program import Program

    raw = bytearray(z.read("program.ptg"))
    expected = decode(raw)
    m = Program.GetRootAs(raw, 0).Methods(0)
    head, data = tensors(z)
    keys = set()
    for i, c in enumerate(expected["methods"][0]["constants"]):
        k = c["data_key"]
        if not k.endswith(kind):
            continue
        meta = m.Constants(i).Meta()
        assert meta.Dtype() == 6 and head[k]["dtype"] == "F32" and c["meta"]["dtype"] == "FLOAT"
        assert meta._tab.Offset(4)
        raw[meta._tab.Pos + meta._tab.Offset(4)] = 15
        c["meta"]["dtype"] = "BFLOAT16"
        keys.add(k)
    assert len(keys) == 12 and decode(raw) == expected, "Unexpected DFlash2 tensor layout"
    parts = []
    size = 0
    for k, v in sorted(head.items(), key=lambda item: item[1]["data_offsets"][0]):
        a, b = v["data_offsets"]
        buf = data[a:b]
        if k in keys:
            x = np.frombuffer(buf, "<u4")
            if np.any(x & 65535):
                raise ValueError(f"{k} cannot be represented exactly in BF16")
            buf = memoryview((x >> 16).astype("<u2")).cast("B")
            v["dtype"] = "BF16"
        v["data_offsets"] = [size, size + len(buf)]
        size += len(buf)
        parts.append(buf)
    h = json.dumps(head, separators=(",", ":")).encode()
    h += b" " * (-(len(h) + 8) % 64)
    temp = work / "verified.zip"
    with zipfile.ZipFile(temp, "w") as dest:
        for name in z.namelist():
            if name != "program.safetensors":
                dest.writestr(name, raw if name == "program.ptg" else z.read(name))
                continue
            info = zipfile.ZipInfo(name)
            pad = -(dest.fp.tell() + 30 + len(name) + 4) % 64
            info.extra = struct.pack("<HH", 0xFEED, pad) + bytes(pad)
            with dest.open(info, "w") as f:
                f.write(struct.pack("<Q", len(h)) + h)
                for p in parts:
                    f.write(p)
    with zipfile.ZipFile(temp) as dest:
        assert dest.read("program.ptg") == raw
        for name in z.namelist():
            if name not in ("program.ptg", "program.safetensors"):
                assert z.read(name) == dest.read(name)
        new, values = tensors(dest)
        assert new == head
        orig, _data = tensors(z)
        for k, v in orig.items():
            a, b = v["data_offsets"]
            lo, hi = new[k]["data_offsets"]
            item = values[lo:hi]
            if k in keys:
                item = (np.frombuffer(item, "<u2").astype("<u4") << 16).tobytes()
            assert item == data[a:b], k
    os.link(temp, out)
    print(
        out,
        len(keys),
        "weights; all bytes verified after expansion; saved MiB:",
        (src.stat().st_size - out.stat().st_size) / 2**20,
    )
