"""Package the tested gfx1100 native directory without any model or cache data."""

import argparse
import hashlib
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path


def pack(source: Path, archive: Path):
    files = [
        "muse_glimmer_batching_worker",
        "THIRD_PARTY_NOTICES",
        "libggml.so.1",
        "libggml-base.so.1",
        "libggml-hip.so",
        "libz.so.1",
        "libmuse_mask.so",
        "libmuse_excerpt.so",
        "libmuse_topk.so",
        "libmuse_settle.so",
        "libmuse_nv4_connected.so",
        "libmuse_nv4_kvsettle.so",
        "libmuse_nvfp4_opt.so",
        *(p.name for p in source.glob("libggml-cpu-*.so")),
    ]
    if "libggml-cpu-x64.so" not in files:
        raise ValueError("Missing baseline CPU module")
    if b"Copyright (c) 2026 catonooka" not in (source / "THIRD_PARTY_NOTICES").read_bytes():
        raise ValueError("Missing Nefon PHOTON license in THIRD_PARTY_NOTICES")
    with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(archive, "w") as bundle:
        for name in sorted(files):
            dest = Path(tmp) / name
            shutil.copyfile(source / name, dest)
            if name != "THIRD_PARTY_NOTICES":
                subprocess.run(["patchelf", "--set-rpath", "$ORIGIN", dest], check=True)
            info = zipfile.ZipInfo(name)
            if name == "muse_glimmer_batching_worker":
                info.external_attr = 0o100755 << 16
            elif name == "libmuse_excerpt.so":
                info.external_attr = 0o100644 << 16
            bundle.writestr(info, dest.read_bytes(), compress_type=zipfile.ZIP_DEFLATED)
    with archive.open("rb") as f:
        print(hashlib.file_digest(f, "sha256").hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native", type=Path)
    parser.add_argument("--dosa", type=Path, help="Directory containing the tested alternate worker and HIP pair")
    args = parser.parse_args()
    pack(args.native, Path(__file__).with_name("seven-gfx1100.zip"))
    # The alternate pair is already stripped and validated in the runtime tests.
    if args.dosa is not None:
        archive = Path(__file__).with_name("seven-dosa-gfx1100.zip")
        with zipfile.ZipFile(archive, "w") as bundle:
            for name in ("libggml-hip.so", "muse_glimmer_batching_worker"):
                entry = zipfile.ZipInfo(name)
                entry.external_attr = (0o100755 if name.startswith("muse_") else 0o100644) << 16
                bundle.writestr(entry, (args.dosa / name).read_bytes(), compress_type=zipfile.ZIP_DEFLATED)
        print(hashlib.sha256(archive.read_bytes()).hexdigest())
