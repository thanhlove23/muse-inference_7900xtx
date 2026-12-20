# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: Apache-2.0

"""Automatic max-safe context sizing from live Linux AMDGPU free VRAM.

Reads `/sys/class/drm/card*/device/mem_info_vram_{total,used}` directly without
initializing HIP/ROCm, keeping a desktop/compositor headroom reserve (default
1,536 MiB) so 24 GiB RDNA3 cards do not starve Wayland/display framebuffers
when serving with vision or alongside desktop applications.
"""

from __future__ import annotations

import os
import sys
from contextvars import ContextVar
from pathlib import Path

MIB = 1024 * 1024
DEFAULT_RESERVE_MIB = 1536
MIN_AUTO_CONTEXT = 4096
CONTEXT_ALIGN = 256

# Calibrated against RX 7900 XTX 24 GiB measurements (Glimmer 1.5 30B native-int4,
# chunk 510, FP16 Rolling KV, K15 DFlash2, concurrency=1):
#   model.ptn (14,955 MiB) + BF16 draft (1,794 MiB) + fixed runtime/local KV/graph (1,536 MiB)
#   + 262,144 * 14,346 B/row (3,586.5 MiB) = 21,871.5 MiB (measured: 21,820-21,860 MiB).
FIXED_OVERHEAD_BYTES = 1536 * MIB
VISION_WORKSPACE_BYTES = 450 * MIB
PREFILL_1A_EXTRA_BYTES = 815 * MIB
# Per-context-row GPU memory with Rolling KV (13 global layers + global F16 attn mask + v2 mask meta).
# Q4_1 also allocates 1 global layer of temporary F16 K/V scratch (2 * 2 * 128 * 2 = 1,024 B/row)
# inside ggml's MMA_F16 FlashAttention path.
BYTES_PER_ROW_FP16 = 13 * 1024 + 2 * 511 + 12       # 14,346 B/row (~13.68 MiB / 1024 rows)
BYTES_PER_ROW_Q4_1 = 13 * 312 + 1024 + 2 * 511 + 12  #  6,114 B/row (~5.83 MiB / 1024 rows)


def default_vision_device(kv_storage: str) -> str:
    """Default vision encoder device: GPU when Q4_1 KV frees ~2 GiB VRAM, else CPU (0 MiB GPU VRAM)."""
    return "gpu" if kv_storage == "q4_1" else "cpu"

_EXPLICIT_CONTEXT: ContextVar[bool] = ContextVar("muse_explicit_context", default=False)


def set_explicit_context(explicit: bool):
    return _EXPLICIT_CONTEXT.set(explicit)


def reset_explicit_context(token) -> None:
    _EXPLICIT_CONTEXT.reset(token)


def amd_free_vram_bytes(drm_root: Path = Path("/sys/class/drm")) -> tuple[int, int] | None:
    """Return `(free_bytes, total_bytes)` for the target AMD GPU, or None if unavailable."""
    if not drm_root.is_dir():
        return None
    cards: list[tuple[int, int]] = []
    for card in sorted(drm_root.glob("card[0-9]*")):
        if "-" in card.name:
            continue
        dev = card / "device"
        try:
            vendor = (dev / "vendor").read_text().strip().lower()
            if vendor != "0x1002":
                continue
            total = int((dev / "mem_info_vram_total").read_text().strip())
            used = int((dev / "mem_info_vram_used").read_text().strip())
        except (OSError, ValueError):
            continue
        if total > 0:
            cards.append((max(0, total - used), total))
    if not cards:
        return None
    # Prefer the discrete GPU with largest total VRAM (avoids small integrated GPUs).
    return max(cards, key=lambda item: item[1])


def estimate_max_context(
    requested: int,
    *,
    free_vram_bytes: int,
    model_bytes: int,
    draft_bytes: int,
    vision_bytes: int,
    kv_storage: str,
    prefill_mode: str,
    reserve_mib: int = DEFAULT_RESERVE_MIB,
) -> int:
    """Compute the largest 256-aligned context <= `requested` that fits in `free_vram_bytes`."""
    reserve = max(0, reserve_mib) * MIB
    fixed = model_bytes + draft_bytes + FIXED_OVERHEAD_BYTES
    if vision_bytes > 0:
        fixed += vision_bytes + VISION_WORKSPACE_BYTES
    if prefill_mode == "1a":
        fixed += PREFILL_1A_EXTRA_BYTES
    available = free_vram_bytes - reserve - fixed
    if available <= 0:
        return min(requested, MIN_AUTO_CONTEXT)
    per_row = BYTES_PER_ROW_Q4_1 if kv_storage == "q4_1" else BYTES_PER_ROW_FP16
    fitted = int(available // per_row)
    fitted = (fitted // CONTEXT_ALIGN) * CONTEXT_ALIGN
    fitted = max(MIN_AUTO_CONTEXT, fitted)
    return min(requested, fitted)


def auto_fit_context(
    model: Path,
    *,
    requested: int,
    draft: Path | None,
    vision: Path | None,
    kv_storage: str,
    concurrency: int,
    drm_root: Path = Path("/sys/class/drm"),
) -> int:
    """Auto-fit single-session ROCm context to live free VRAM unless explicitly overridden."""
    if _EXPLICIT_CONTEXT.get():
        return requested
    if concurrency != 1 or os.environ.get("MUSE_AUTO_CONTEXT", "1") == "0":
        return requested
    if os.environ.get("MUSE_LOCAL_ROLLING_KV", "1") == "0":
        return requested
    try:
        model_bytes = model.stat().st_size
    except OSError:
        return requested
    # Skip dummy/empty test files (< 1 GiB) so offline unit tests stay deterministic.
    if model_bytes < (1 << 30):
        return requested
    vram = amd_free_vram_bytes(drm_root)
    if vram is None:
        return requested
    free_bytes, _total_bytes = vram
    draft_bytes = draft.stat().st_size if draft and draft.is_file() else 0
    has_vision = bool(vision and vision.is_file())
    vision_device = os.environ.get("MUSE_VISION_DEVICE", default_vision_device(kv_storage)).strip().lower()
    vision_on_gpu = has_vision and vision_device != "cpu"
    vision_bytes = vision.stat().st_size if vision_on_gpu else 0
    prefill_mode = os.environ.get("MUSE_PREFILL_MODE", "1b").strip().lower()
    try:
        reserve_mib = int(os.environ.get("MUSE_VRAM_RESERVE_MIB", str(DEFAULT_RESERVE_MIB)))
    except ValueError:
        reserve_mib = DEFAULT_RESERVE_MIB

    fitted = estimate_max_context(
        requested,
        free_vram_bytes=free_bytes,
        model_bytes=model_bytes,
        draft_bytes=draft_bytes,
        vision_bytes=vision_bytes,
        kv_storage=kv_storage,
        prefill_mode=prefill_mode,
        reserve_mib=reserve_mib,
    )
    if fitted < requested:
        vision_label = "gpu" if vision_on_gpu else ("cpu" if has_vision else "off")
        print(
            f"[Muse] Auto-context: {fitted} (from {requested}; free VRAM {free_bytes / MIB:.0f} MiB, "
            f"reserve {reserve_mib} MiB, vision={vision_label}; "
            "--context or MUSE_AUTO_CONTEXT=0 overrides)",
            file=sys.stderr,
            flush=True,
        )
    return fitted
