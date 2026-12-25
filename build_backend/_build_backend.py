# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: Apache-2.0

"""Package the Seven R7 v6 NVFP4 distribution on Linux x86-64."""

import os
import platform
import runpy
from pathlib import Path

from setuptools import build_meta as _setuptools
from setuptools.build_meta import (  # noqa: F401
    build_sdist,
    get_requires_for_build_sdist,
    prepare_metadata_for_build_editable,
    prepare_metadata_for_build_wheel,
)


def _require_seven():
    if (platform.system() != "Linux" or platform.machine() != "x86_64"
            or os.environ.get("MUSE_INFERENCE_NATIVE_BACKEND", "rocm") != "rocm"):
        raise RuntimeError("r9.1(nvfp4) supports only Linux x86-64 and ROCm on gfx1100.")


def get_requires_for_build_wheel(config_settings=None):
    _require_seven()
    return _setuptools.get_requires_for_build_wheel(config_settings)


get_requires_for_build_editable = get_requires_for_build_wheel


def build_wheel(wheel_directory, config_settings=None, metadata_directory=None):
    _require_seven()
    name = _setuptools.build_wheel(wheel_directory, config_settings, metadata_directory)
    check = runpy.run_path(str(Path(__file__).resolve().parents[1] / "packaging/check_wheel.py"))
    check["check_wheel"](Path(wheel_directory) / name)
    return name


def build_editable(wheel_directory, config_settings=None, metadata_directory=None):
    _require_seven()
    return _setuptools.build_editable(wheel_directory, config_settings, metadata_directory)
