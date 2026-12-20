"""Offline wheel assembler for an already compiled native worker and ggml modules."""

import argparse
import base64
import csv
import hashlib
import io
import re
import runpy
import subprocess
import tomllib
import zipfile
from pathlib import Path

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--worker", required=True, type=Path)
parser.add_argument("--native", required=True, type=Path)
parser.add_argument("--notices", required=True, type=Path)
parser.add_argument("--mask", type=Path, default=root / "build/libmuse_mask.so")
parser.add_argument("--topk", type=Path, default=root / "build/libmuse_topk.so")
args = parser.parse_args()
project = tomllib.loads((root / "pyproject.toml").read_text())["project"]
rocm = runpy.run_path(str(root / "packaging/rocm.py"))
version = project["version"] + "+" + rocm["LOCAL_VERSION"]
tag = "py3-none-linux_x86_64"
stem = f"muse_inference-{version}"
dist = root / "dist"
dist.mkdir(exist_ok=True)
wheel = dist / f"{stem}-{tag}.whl"
info = stem + ".dist-info/"
package = root / "python/src/muse_inference"
records = []


def elf(path):
    data = path.read_bytes()
    if not data.startswith(b"\x7fELF"):
        raise ValueError(f"Expected ELF: {path}")
    # Replace a reserved CMake runpath in the packaged copy only.
    dynamic = subprocess.check_output(["readelf", "-d", path], text=True)
    paths = re.findall(r"\((?:RUNPATH|RPATH)\).*?\[(.*?)\]", dynamic)
    if paths == ["$ORIGIN"]:
        return data
    if len(paths) == 1:
        old = paths[0].encode() + b"\0"
        if len(old) >= 8 and data.count(old) == 1:
            return data.replace(old, b"$ORIGIN".ljust(len(old), b"\0"))
    raise ValueError(f"Stage {path} with patchelf --set-rpath '$ORIGIN' first")


def add(name, data, mode=0o644):
    if isinstance(data, str):
        data = data.encode()
    entry = zipfile.ZipInfo(name)
    entry.external_attr = (0o100000 | mode) << 16
    archive.writestr(entry, data, compress_type=zipfile.ZIP_DEFLATED)
    digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip("=")
    records.append((name, "sha256=" + digest, len(data)))


native = {
    name: args.native / name
    for name in ["libggml.so.1", "libggml-base.so.1", "libz.so.1", "libggml-cpu-x64.so"]
}
native.update({f.name: f for f in sorted(args.native.glob("libggml-cpu-*.so"))})
native.update(
    {
        "libggml-hip.so": root / "build/libggml-hip.so",
        "libmuse_mask.so": args.mask,
        "libmuse_topk.so": args.topk,
        "muse_glimmer_batching_worker": args.worker,
    }
)
temp = wheel.with_suffix(".part")
with zipfile.ZipFile(temp, "w") as archive:
    for base in [package, root / "tokenizers"]:
        for file in sorted(base.rglob("*")):
            if file.is_file() and not {"_native", "__pycache__"}.intersection(file.parts):
                add(
                    "muse_inference/"
                    + file.relative_to(base if base == package else root).as_posix(),
                    file.read_bytes(),
                )
    for name in ["default_config.toml", "models.yaml"]:
        add("muse_inference/" + name, (root / name).read_bytes())
    for name, path in native.items():
        add("muse_inference/_native/" + name, elf(path), 0o755)
    add("muse_inference/_native/THIRD_PARTY_NOTICES", args.notices.read_bytes())
    add(info + "licenses/LICENSE", (root / "LICENSE").read_bytes())
    add(
        info + "WHEEL",
        f"Wheel-Version: 1.0\nGenerator: muse-rdna3\nRoot-Is-Purelib: false\nTag: {tag}\n",
    )
    add(info + "entry_points.txt", "[console_scripts]\nmuse-inference = muse_inference.cli:main\n")
    add(
        info + "METADATA",
        f"Metadata-Version: 2.4\nName: muse-inference\nVersion: {version}\n"
        f"Summary: {project['description']}\nRequires-Python: {project['requires-python']}\n"
        "License-Expression: Apache-2.0\nLicense-File: LICENSE\n"
        + "".join(f"Requires-Dist: {d}\n" for d in project["dependencies"])
        + "\n",
    )
    record = io.StringIO()
    csv.writer(record).writerows([*records, (info + "RECORD", "", "")])
    add(info + "RECORD", record.getvalue())
temp.replace(wheel)
print(wheel)
