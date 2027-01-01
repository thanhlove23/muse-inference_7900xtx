# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: Apache-2.0

"""Pins and choices of the ROCm wheel, kept in one place."""

# The ROCm release the worker is built against; the wheel carries it as its local version.
ROCM_VERSION = "10.0"
LOCAL_VERSION = f"rocm{ROCM_VERSION}.rdna3.r14.3.nvfp4"
# The optimized backend targets Navi 31.
GPU_TARGETS = "gfx1100"
HIP_FLAGS = "--offload-compress"
# ggml loads its backends at run time from the worker's directory: every CPU variant,
# of which the x64 baseline loads on any x86-64 CPU, and the HIP backend.
MODULE_PATTERNS = ("libggml-cpu*.so", "libggml-hip.so", "libmuse_mask.so")
# The HIP backend and mask helper link the ROCm runtime; the worker and CPU variants start without it.
HIP_MODULE = "libggml-hip.so"
REQUIRED_MODULES = ("libggml-cpu-x64.so", HIP_MODULE, "libmuse_mask.so")
# Third-party code in the worker and its modules, as ExecuTorch-relative roots. The
# wheel's notices cover exactly these, plus the payload's own licenses.
LICENSE_ROOTS = (
    "backends/native/third-party/llama.cpp",
    "backends/xnnpack/third-party/FXdiv",
    "backends/xnnpack/third-party/cpuinfo",
    "backends/xnnpack/third-party/pthreadpool",
    "extension/llm/tokenizers",
    "extension/llm/tokenizers/third-party/abseil-cpp",
    "extension/llm/tokenizers/third-party/json",
    "extension/llm/tokenizers/third-party/pcre2",
    "extension/llm/tokenizers/third-party/re2",
    "kernels/optimized/third-party/eigen",
    "third-party/flatbuffers",
    "third-party/gflags",
    "third-party/json",
    "third-party/pocketfft",
)
# Code from outside ExecuTorch's tree: libzip is linked statically, zlib is bundled and
# stb's headers are compiled in. The payload carries their licenses in licenses/<name>/,
# so a payload staged away from its build tree still has every notice.
PAYLOAD_LICENSES = ("libzip", "stb", "zlib")
# The build takes libzip's and zlib's license files as inputs, and stb's from the copy it compiled.
LICENSE_INPUTS = ("libzip", "zlib")
