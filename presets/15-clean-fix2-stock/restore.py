"""Reassemble the stock research preset using an existing native runtime."""

import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

here = Path(__file__).resolve().parent
repo = here.parents[1]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def source(name, native):
    relative = Path(name)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(name)
    if name.startswith("muse_inference/_native/"):
        return native / relative.name
    for path in (here / "overlay" / name, repo / "python/src" / name):
        if path.is_file():
            return path
    return repo / relative.relative_to("muse_inference")


def restore(args):
    config = json.loads((here / "config.template.json").read_text())
    config["argv"][0] = str(args.python.absolute())
    config["providers"][0]["path"] = str(args.python.resolve(strict=True))
    for entry, path in zip(config["assets"], (args.model, args.draft), strict=True):
        path = path.resolve(strict=True)
        info = path.stat()
        if info.st_size != entry["size"]:
            raise ValueError(f"Unexpected model size for {path}")
        config["argv"][config["argv"].index(entry["path"])] = str(path)
        entry.update(path=str(path), dev=info.st_dev, ino=info.st_ino, ns=info.st_mtime_ns)

    out = args.out.resolve()
    out.mkdir(mode=0o700)
    manifest = []
    for line in (here / "stock.sha256").read_text().splitlines():
        expected, name = line.split("  ", 1)
        if name == "config.json":
            target = out / name
            target.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n")
            expected = digest(target)
        else:
            src = source(name, args.native)
            target = out / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, target)
            if digest(target) != expected:
                raise ValueError(f"Stock checksum mismatch for {name}")
        target.chmod(
            0o500
            if target.name in {"muse-after16-plus3", "muse_glimmer_batching_worker"}
            else 0o400
        )
        manifest.append(f"{expected}  {name}\n")
    (out / "SHA256SUMS").write_text("".join(manifest))
    subprocess.run([out / "muse-after16-plus3", "--check"], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("native", "python", "model", "draft", "out"):
        parser.add_argument("--" + option, type=Path, required=True)
    restore(parser.parse_args())
