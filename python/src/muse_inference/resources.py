# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path


def resource_path(name: str) -> Path:
    source = Path(__file__).resolve()
    root = source.parents[3]
    if source == root / "python/src/muse_inference/resources.py":
        return root / name
    return source.parent / name


def native_dir(mode: str = "dense") -> Path:
    from ._attention import MODES

    if mode not in MODES:
        raise ValueError(f"Unsupported mode {mode!r}")
    return Path(__file__).with_name("_native_dosa" if mode == "dosa" else "_native")


# Pin the measured pairs. Refuse mixed files even when a different HIP build is on the loader path.
_PAIRS = {
    "dense": ("be48d4c224c8263e847aa2d6790b94fa29a5a4004e6ba267acc38ebba316e576",
              "5d861708b80e163deb49e84864c944840e4e322a74e96553b2d353944ca2eb91"),
    "dosa": ("3ddf18d2dfc7a39cdaddda384d83ad62d29b167b9bc01cb8029ff17b15ac1254",
             "77e5ef109676628c5479143e07edf9b11fc5b1449033b6610972db4f14c50886"),
}


def verify_backend(mode: str) -> str:
    import hashlib
    import os

    folder = native_dir(mode)
    worker = folder / "muse_glimmer_batching_worker"
    hip = folder / "libggml-hip.so"
    if not os.access(worker, os.X_OK):
        raise ValueError(f"Missing or non-executable worker for mode={mode}")
    for path, expected in zip((worker, hip), _PAIRS[mode], strict=True):
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Expected a bundled file for mode={mode} at {path}")
        with path.open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() != expected:
                raise ValueError(f"Wrong binary for mode={mode} at {path}")
    return _PAIRS[mode][1][:10]


def _provenance() -> dict:
    """The wheel's record of how its worker was built; empty without one."""
    try:
        provenance = json.loads((Path(__file__).with_name("_vendor") / "provenance.json").read_text())
    except (OSError, ValueError):
        return {}
    return provenance if isinstance(provenance, dict) else {}


def installed_backend() -> str | None:
    """The backend the packaged worker was built for, as the wheel's provenance records it."""
    return _provenance().get("backend")


def seven_only() -> bool:
    """The Seven package supports a single target, even if provenance is missing."""
    return installed_backend() not in {"cuda", "metal"}


def installed_rocm_version() -> str | None:
    """The ROCm release a ROCm wheel's worker was built against, as its provenance records it."""
    version = _provenance().get("rocm_version")
    return version if isinstance(version, str) else None


def served_model_suffix() -> str:
    """The model format this build serves: .ptn for the ROCm build, .pte for the CUDA and Metal builds."""
    return ".ptn" if installed_backend() == "rocm" else ".pte"
