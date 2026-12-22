"""Package the pinned stock runtime, including the settle sidecar."""

import argparse
import base64
import csv
import hashlib
import io
import tomllib
import zipfile
from pathlib import Path

from restore import here, repo, digest, source

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--native", type=Path, required=True)
parser.add_argument("--out", type=Path, required=True)
args = parser.parse_args()
project = tomllib.loads((repo / "pyproject.toml").read_text())["project"]
version = project["version"]
stem = f"muse_inference-{version}"
info = stem + ".dist-info/"
tag = "py3-none-linux_x86_64"
args.out.mkdir(exist_ok=True, parents=True)
wheel = args.out / f"{stem}-7rdna3-{tag}.whl"
records = []


def add(name, data, mode=0o644):
    if isinstance(data, str):
        data = data.encode()
    entry = zipfile.ZipInfo(name)
    entry.external_attr = (0o100000 | mode) << 16
    archive.writestr(entry, data, compress_type=zipfile.ZIP_DEFLATED)
    checksum = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip("=")
    records.append((name, "sha256=" + checksum, len(data)))


with zipfile.ZipFile(wheel.with_suffix(".part"), "w") as archive:
    for line in (here / "stock.sha256").read_text().splitlines():
        expected, name = line.split("  ")
        if not name.startswith("muse_inference/"):
            continue
        data = source(name, args.native).read_bytes()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(name)
        add(name, data, 0o755 if name.endswith("/muse_glimmer_batching_worker") else 0o644)
    add("muse_inference/stock_cli.py", (here / "stock_cli.py").read_bytes())
    add("muse_inference/stock.json", (here / "config.template.json").read_bytes())
    add(info + "licenses/LICENSE", (repo / "LICENSE").read_bytes())
    add(
        info + "WHEEL",
        f"Wheel-Version: 1.0\nGenerator: muse-rdna3\nRoot-Is-Purelib: false\nBuild: 7rdna3\nTag: {tag}\n",
    )
    add(
        info + "entry_points.txt",
        "[console_scripts]\nmuse-inference = muse_inference.stock_cli:main\n",
    )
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
wheel.with_suffix(".part").replace(wheel)
wheel.with_suffix(".whl.sha256").write_text(f"{digest(wheel)}  {wheel.name}\n")
print(wheel)
