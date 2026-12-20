"""Compile gfx1100 replacements for a ggml HIP CMake link command."""

import argparse
import os
import shlex
import subprocess
from pathlib import Path

root = Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--ggml", type=Path, required=True)
p.add_argument("--link", type=Path, required=True)
p.add_argument("--link-dir", type=Path)
p.add_argument("--rocm", type=Path, default=os.getenv("ROCM_PATH", "/opt/rocm"))
p.add_argument(
    "--reuse-attention-mmvq",
    action="store_true",
    help="Link template already includes G2, Q-Norm and MMQ4",
)
p.add_argument("--output", type=Path, default=root / "build")
args = p.parse_args()
args.rocm = args.rocm.absolute()
out = args.output.resolve()
out.mkdir(parents=True, exist_ok=True)
os.environ["TMPDIR"] = str(out)
os.environ["HIP_PLATFORM"] = "amd"
os.environ["ROCM_PATH"] = str(args.rocm)
compiler = args.rocm / "llvm/bin/clang++"
flags = shlex.split(
    " ".join((root / "scripts" / f"HIP_{name}.txt").read_text() for name in ("DEFINES", "FLAGS"))
)
g = args.ggml.resolve()
headers = Path(os.environ.get("GGML_HEADERS", g))
if not headers.is_absolute():
    headers = headers.resolve()
src = g / "src/ggml-cuda"
link = shlex.split(args.link.read_text())
# CMake globs new CUDA sources on a configured patched tree. Replace its object once.
link = [arg for arg in link if Path(arg).name != "muse_prefill.cu.o"]
link[0] = compiler
link[link.index("-o") + 1] = out / "libggml-hip.so"
stage = out / "units"
stage.mkdir(exist_ok=True)
for file in (root / "patches/ggml/muse_kernels").iterdir():
    (stage / file.name).write_bytes(file.read_bytes())
units = ["ggml-cuda", "mmq", "muse_prefill"]
if not args.reuse_attention_mmvq:
    units.extend(["fattn", "mmvq", "norm"])
for unit in units:
    (stage / (unit + ".cu")).write_bytes((src / (unit + ".cu")).read_bytes())
    extra = ["-DMUSE_PAIR", "-DMUSE_ALU"] if unit == "mmq" else []
    obj = out / (unit + ".o")
    subprocess.run(
        [
            args.rocm / "bin/hipcc",
            *flags,
            *extra,
            "-I" + str(headers / "src"),
            "-I" + str(headers / "include"),
            "-iquote",
            headers / "src/ggml-cuda",
            "-x",
            "hip",
            "-c",
            unit + ".cu",
            "-o",
            obj.name,
        ],
        cwd=stage,
        check=True,
    )
    (stage / obj.name).replace(obj)
    if unit == "muse_prefill":
        link.insert(link.index(out / "mmq.o") + 1, obj)
    else:
        (i,) = [i for i, x in enumerate(link) if Path(x).name == unit + ".cu.o"]
        link[i] = obj
if not args.reuse_attention_mmvq and not any(
    Path(x).name == "fattn-vec-instance-q4_1-q4_1.cu.o" for x in link
):
    q4_1_src = src / "template-instances/fattn-vec-instance-q4_1-q4_1.cu"
    if q4_1_src.is_file():
        q4_1_obj = out / "fattn-vec-instance-q4_1-q4_1.o"
        subprocess.run(
            [
                args.rocm / "bin/hipcc",
                *flags,
                "-I" + str(headers / "src"),
                "-I" + str(headers / "include"),
                "-iquote",
                headers / "src/ggml-cuda",
                "-x",
                "hip",
                "-c",
                str(q4_1_src),
                "-o",
                str(q4_1_obj),
            ],
            cwd=stage,
            check=True,
        )
        link.insert(link.index(out / "fattn.o") + 1, q4_1_obj)
subprocess.run(link, cwd=args.link_dir or args.link.parent, check=True)
et = out / "executorch"
cache = et / "extension/llm/cache"
cache.mkdir(parents=True, exist_ok=True)
sources = root / "patches/executorch"
(cache / "gpu_mask.h").write_bytes((sources / "gpu_mask.h").read_bytes())
# topk.hip includes src/executorch/muse_pair.h from the patched worker tree.
pair = next((d / "muse_pair.h" for d in g.parents if (d / "muse_pair.h").is_file()), None)
if pair is None:
    p.error("--ggml must point inside the patched ExecuTorch tree containing muse_pair.h")
include = out / "src/executorch"
include.mkdir(parents=True, exist_ok=True)
(include / "muse_pair.h").write_bytes(pair.read_bytes())
for source, library in [("GpuMask.hip", "libmuse_mask.so"), ("topk.hip", "libmuse_topk.so")]:
    subprocess.run(
        [
            compiler,
            "-x",
            "hip",
            "--rocm-path=" + str(args.rocm),
            "--offload-arch=gfx1100",
            "-std=c++17",
            "-O3",
            "-fPIC",
            "-shared",
            "-I" + str(out),
            sources / source,
            "-L" + str(args.rocm / "lib"),
            "-lamdhip64",
            "-Wl,--enable-new-dtags,-rpath,$ORIGIN",
            "-Wl,-z,defs",
            "-o",
            out / library,
        ],
        check=True,
    )
