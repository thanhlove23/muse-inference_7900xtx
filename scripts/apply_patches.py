"""Check the complete patch set before changing either source tree."""

import argparse
import shutil
import subprocess
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("executorch", type=Path)
parser.add_argument("--check", action="store_true")
args = parser.parse_args()
patches = Path(__file__).resolve().parents[1] / "patches"
et = args.executorch.resolve()
llama = et / "backends/native/third-party/llama.cpp"
commands = []
for directory, name in [(et, "executorch"), (llama, "ggml")]:
    files = sorted((patches / name).glob("*.patch"))
    # A single input lets later patches see changes from earlier ones during --check.
    series = b"".join(file.read_bytes() for file in files)
    subprocess.run(["git", "apply", "--check", "-"], input=series, cwd=directory, check=True)
    commands.append((directory, files))
cuda = llama / "ggml/src/ggml-cuda"
kernels = list((patches / "ggml/muse_kernels").iterdir())
for source in kernels:
    target = cuda / source.name
    if target.exists() and target.read_bytes() != source.read_bytes():
        parser.error(f"Refusing to overwrite {target}")
if not args.check:
    for directory, files in commands:
        subprocess.run(["git", "apply", *files], cwd=directory, check=True)
    for source in kernels:
        shutil.copyfile(source, cuda / source.name)
