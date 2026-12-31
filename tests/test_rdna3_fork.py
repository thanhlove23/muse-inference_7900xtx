"""Offline checks only. Never start the worker or query a device."""

import hashlib
import io
import os
import runpy
import zipfile
from pathlib import Path

import pytest
from muse_inference import glimmer
from muse_inference._vendor.glimmer import serve_batching as serving
from muse_inference._vendor.llm_server.hud.metrics import Metrics
from muse_inference.config import load_settings
from muse_inference.timings import RequestMetrics


@pytest.mark.parametrize(
    "sessions,forced,capacity",
    [(1, None, True), (1, "0", False), (2, None, False), (2, "1", False)],
)
def test_worker_options(tmp_path, monkeypatch, sessions, forced, capacity):
    monkeypatch.setattr(glimmer, "installed_backend", lambda: "rocm")
    monkeypatch.setattr(glimmer.platform, "system", lambda: "Linux")
    monkeypatch.delenv("MUSE_LOCAL_ROLLING_KV", raising=False)
    if forced:
        monkeypatch.setenv("MUSE_LOCAL_ROLLING_KV", forced)
    settings = load_settings({"native_device": "gpu", "dflash": True, "concurrency": sessions})
    model = tmp_path / "model.ptn"
    model.touch()
    (tmp_path / "dflash2.ptn").touch()
    monkeypatch.setattr(glimmer, "native_dir", lambda mode="dense": tmp_path)
    (tmp_path / settings.worker).touch(mode=0o755)
    options = glimmer.server_options(model, settings)
    cmd = serving._worker_command(serving._parse_args(options))
    assert ("--offgraph_initial_capacity=262144" in cmd) is capacity
    assert "--dflash_n_draft=15" in cmd and "--dflash=true" in cmd
    assert "--max_sessions=" + str(sessions) in cmd
    env = glimmer.native_rocm_worker_environment(settings, dict(os.environ))
    assert env["MUSE_LOCAL_ROLLING_KV"] == (forced or str(int(sessions == 1)))


def test_defaults(monkeypatch):
    monkeypatch.setattr(glimmer, "rocm_library_dirs", lambda: [Path("/rocm/lib")])
    s = load_settings({})
    assert (s.context, s.concurrency, s.prefix_cache_entries, s.prefix_checkpoint_prompt_end) == (
        262144,
        1,
        2,
        "every",
    )
    assert (s.native_kv_storage, s.native_device, s.native_dflash, s.dflash_n_draft, s.port) == (
        "fp16",
        "auto",
        True,
        15,
        8080,
    )
    expected = dict(
        MUSE_LOCAL_ROLLING_KV="1",
        MUSE_EXPERIMENT_SWA_SLICE="1",
        MUSE_EXPERIMENT_GPU_MASK="1",
        GGML_HIP_RMSNORM_VEC_FIX="0",
        MUSE_PREFILL_MODE="1b",
        MUSE_DECODE_W4A16="1",
        MUSE_DECODE_KV256="2",
        MUSE_DECODE_KV_PARTS="13",
        MUSE_DECODE_QGO="2",
        MUSE_FUSE_GLU="2",
        MUSE_FUSE_GLU_PARTS="2",
        MUSE_FUSE_QGKV="1",
        MUSE_FUSE_QGKV_PARTS="2",
        MUSE_LOGITS_DIRECT="1",
        MUSE_GPU_TOPK="1",
        MUSE_SPEC_TREE="1",
        MUSE_R7_MASK="1",
        MUSE_SPEC_TREE_MAX_CHILDREN="4",
        MUSE_SPEC_TREE_MAX_DEPTH="15",
        MUSE_SPEC_TREE_TEMP="1.5",
        MUSE_PREFILL_FUSE_QGKV="1",
        MUSE_FA_MODE="1",
        MUSE_FA_MIN_KV="16384",
        MUSE_FA_MASK_SKIP="0",
        MUSE_VISION_DEVICE="cpu",
        MUSE_LOG_TURNS="1",
    )
    env = glimmer.native_rocm_worker_environment(s, {"LD_LIBRARY_PATH": "/existing"})
    assert expected.items() <= env.items()
    disabled = dict(MUSE_PREFILL_FUSE_QGKV="0", MUSE_FA_MODE="0", MUSE_FA_MIN_KV="0", MUSE_FA_MASK_SKIP="0")
    assert disabled.items() <= glimmer.native_rocm_worker_environment(s, disabled.copy()).items()
    for knob in ("FUSE_GLU", "OPT_TILES", "PREFETCH", "DOWN_SPLIT", "KV_TILE"):
        assert env.get("MUSE_PREFILL_" + knob, "0") == "0"
    assert env["GGML_CUDA_DISABLE_GRAPHS"] == "1"
    assert env["LD_LIBRARY_PATH"] == f"{glimmer.native_dir()}:/rocm/lib:/existing"
    custom = {k: "0" if v != "0" else "1" for k, v in expected.items()}
    custom["MUSE_VISION_DEVICE"] = "gpu"
    assert custom.items() <= glimmer.native_rocm_worker_environment(s, custom).items()
    assert "GGML_CUDA_DISABLE_GRAPHS" not in glimmer.native_rocm_worker_environment(
        s, {"GGML_CUDA_DISABLE_GRAPHS": "0"}
    )
    assert glimmer.native_rocm_worker_environment(s, {"GGML_CUDA_DISABLE_GRAPHS": "1"})["GGML_CUDA_DISABLE_GRAPHS"] == "1"
    # Q4_1 KV frees ~2 GiB VRAM, so vision defaults to GPU unless explicitly overridden
    s_q4 = load_settings({"native_kv_storage": "q4_1"})
    assert glimmer.native_rocm_worker_environment(s_q4, {})["MUSE_VISION_DEVICE"] == "gpu"
    assert glimmer.native_rocm_worker_environment(s_q4, {"MUSE_VISION_DEVICE": "cpu"})["MUSE_VISION_DEVICE"] == "cpu"
    worker = glimmer.native_rocm_worker_environment
    assert worker(s, {"MUSE_R7_MASK": "0"})["MUSE_R7_MASK"] == "0"
    assert worker(s_q4, {"MUSE_VISION_DEVICE": " cpu "})["MUSE_VISION_DEVICE"] == "cpu"
    with pytest.raises(ValueError, match="MUSE_VISION_DEVICE"):
        worker(s, {"MUSE_VISION_DEVICE": "auto"})
    assert worker(s, {"MUSE_SPEC_REJ": "1"})["MUSE_SPEC_TREE"] == "0"
    assert worker(s, {"MUSE_SPEC_REJ": "1", "MUSE_SPEC_TREE": "1"})["MUSE_SPEC_TREE"] == "1"


def test_retarget_copy(tmp_path, monkeypatch):
    script = runpy.run_path(str(Path(__file__).parents[1] / "scripts/retarget_prefill_chunk.py"))
    edits, copy = script["edits"], script["write_copy"]
    graph = (511).to_bytes(8, "little") + bytes(2831360 - 8)
    target = (1025).to_bytes(8, "little") + graph[8:]
    for key, data in [("STOCK", graph), ("TARGET", target)]:
        monkeypatch.setitem(edits.__globals__, key, hashlib.sha256(data).hexdigest())

    def archive(compression):
        source = io.BytesIO()
        with zipfile.ZipFile(source, "w", compression) as z:
            z.writestr("program.ptg", graph)
            z.writestr("weights", b"unchanged")
        return source

    with pytest.raises(ValueError, match="layout"):
        edits(archive(zipfile.ZIP_DEFLATED), 1024)
    source = archive(zipfile.ZIP_STORED)
    changes = edits(source, 1024)
    dst = tmp_path / "out.ptn"
    copy(source, dst, changes)
    with pytest.raises(FileExistsError):
        copy(source, dst, changes)
    with zipfile.ZipFile(dst) as z:
        assert z.read("program.ptg") == target
        assert z.read("weights") == b"unchanged"
    source.truncate(100)
    with pytest.raises(ValueError, match="Truncated"):
        copy(source, tmp_path / "bad.ptn", changes)
    assert list(tmp_path.iterdir()) == [dst]



@pytest.mark.parametrize("version", ["10.0", "10.1"])
def test_system_rocm(tmp_path, monkeypatch, version):
    monkeypatch.setenv("ROCM_PATH", str(tmp_path))
    monkeypatch.setattr(glimmer, "installed_rocm_version", lambda: "10.0")
    monkeypatch.setattr(glimmer, "_wheel_libraries", lambda *_: {})
    (tmp_path / ".info").mkdir()
    (tmp_path / ".info/version").write_text(version)
    (tmp_path / "lib").mkdir()
    names = ("libamdhip64.so.7", "libhipblas.so.3", "librocblas.so.5")
    for name in names:
        (tmp_path / "lib" / name).touch()
    assert glimmer.system_rocm_release(tmp_path) == "10"
    assert glimmer.rocm_runtime().libraries == dict.fromkeys(names, tmp_path / "lib")


def test_turn_logs(monkeypatch, capsys):
    monkeypatch.delenv("MUSE_LOG_TURNS", raising=False)
    metrics = RequestMetrics(Metrics(), False)
    turn = metrics.begin(None)
    turn.output(turn.started + 0.01)
    turn.prompt_tokens, turn.reused_tokens, turn.output_tokens = 10, 2, 5
    turn.prefill_rate, turn.decode_rate = 1200, 70
    metrics.finish(turn)
    log = capsys.readouterr().err
    assert "[Muse]" in log and "#1 start" in log
    assert (
        "done prompt=10 cached=2 out=5 prefill=1200.0 tok/s decode=70.0 tok/s TTFT=10ms total="
        in log
    )
    monkeypatch.setenv("MUSE_LOG_TURNS", "0")
    metrics = RequestMetrics(Metrics(), True)
    metrics.finish(metrics.begin(None))
    assert capsys.readouterr().err == ""


def _build_synthetic_ptg(constants: list[tuple[str, int]]) -> bytes:
    """Build a minimal valid FlatBuffers `Program` with `methods[0].constants` (forward uoffsets)."""
    import struct

    buf = bytearray(b"\x00\x00\x00\x00")  # root offset placeholder

    def align4():
        while len(buf) % 4:
            buf.append(0)

    def add_vtable(table_size: int, field_offsets: list[int]) -> int:
        align4()
        pos = len(buf)
        buf.extend(struct.pack("<HH", 4 + 2 * len(field_offsets), table_size))
        for off in field_offsets:
            buf.extend(struct.pack("<H", off))
        return pos

    def add_string(text: str) -> int:
        align4()
        pos = len(buf)
        raw = text.encode("utf-8")
        buf.extend(struct.pack("<I", len(raw)))
        buf.extend(raw)
        buf.append(0)
        return pos

    # Vtables live before tables (signed soffset_t = table_pos - vtable_pos > 0)
    prog_vt = add_vtable(8, [0, 4])       # slot 6 (methods) -> +4
    method_vt = add_vtable(8, [0, 0, 4])  # slot 8 (constants) -> +4
    ref_vt = add_vtable(12, [0, 4, 8])    # slot 6 (data_key) -> +4, slot 8 (meta) -> +8
    meta_vt = add_vtable(8, [4])          # slot 4 (dtype) -> +4

    # Program table -> Methods vector -> Method table -> Constants vector -> Refs -> Strings & Metas
    align4()
    prog_pos = len(buf)
    struct.pack_into("<I", buf, 0, prog_pos)
    buf.extend(struct.pack("<iI", prog_pos - prog_vt, 0))

    align4()
    mvec_pos = len(buf)
    struct.pack_into("<I", buf, prog_pos + 4, mvec_pos - (prog_pos + 4))
    buf.extend(struct.pack("<II", 1, 0))

    align4()
    method_pos = len(buf)
    struct.pack_into("<I", buf, mvec_pos + 4, method_pos - (mvec_pos + 4))
    buf.extend(struct.pack("<iI", method_pos - method_vt, 0))

    align4()
    cvec_pos = len(buf)
    struct.pack_into("<I", buf, method_pos + 4, cvec_pos - (method_pos + 4))
    buf.extend(struct.pack("<I", len(constants)))
    buf.extend(b"\x00" * (4 * len(constants)))

    for i, (key, dtype) in enumerate(constants):
        align4()
        ref_pos = len(buf)
        elem_pos = cvec_pos + 4 + i * 4
        struct.pack_into("<I", buf, elem_pos, ref_pos - elem_pos)
        buf.extend(struct.pack("<iII", ref_pos - ref_vt, 0, 0))

        key_pos = add_string(key)
        struct.pack_into("<I", buf, ref_pos + 4, key_pos - (ref_pos + 4))

        align4()
        meta_pos = len(buf)
        struct.pack_into("<I", buf, ref_pos + 8, meta_pos - (ref_pos + 8))
        buf.extend(struct.pack("<iB3x", meta_pos - meta_vt, dtype))

    return bytes(buf)


def _write_synthetic_ptn(path: Path, tensors: dict[str, tuple[str, bytes]], ptg_dtypes: dict[str, int]) -> None:
    import json
    import struct
    import zipfile

    ptg = _build_synthetic_ptg([(k, ptg_dtypes[k]) for k in tensors])
    head = {}
    payload = bytearray()
    for k, (dtype, raw) in tensors.items():
        start = len(payload)
        payload.extend(raw)
        head[k] = {"dtype": dtype, "shape": [len(raw) // (4 if dtype == "F32" else 2)], "data_offsets": [start, len(payload)]}
    h = json.dumps(head, separators=(",", ":")).encode()
    h += b" " * (-(len(h) + 8) % 64)
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("program.ptg", ptg)
        z.writestr("program.safetensors", struct.pack("<Q", len(h)) + h + bytes(payload))


def test_dflash_bf16_compaction_and_cache(tmp_path, monkeypatch, capsys):
    import json
    import struct
    import zipfile

    from muse_inference.dflash_bf16 import (
        SCALAR_TYPE_BFLOAT16,
        SCALAR_TYPE_FLOAT,
        compact_draft_bf16,
        maybe_compact_dflash_bf16,
    )

    # Lossless F32 values (low 16 bits == 0) for target weights, plus a non-target F32 weight
    target_f32 = b"".join(struct.pack("<HH", 0, 0x3F80 + i) for i in range(512))
    other_f32 = struct.pack("<ff", 1.234567, -0.987654)
    src = tmp_path / "dflash2.ptn"
    _write_synthetic_ptn(
        src,
        {
            "draft_forward/draft.layers.0.attention_conv.kernel_projection.weight": ("F32", target_f32),
            "draft_forward/draft.candidate_selector.predecessor_codebook.weight": ("F32", target_f32),
            "draft_forward/draft.hidden_norm.weight": ("F32", other_f32),
        },
        {
            "draft_forward/draft.layers.0.attention_conv.kernel_projection.weight": SCALAR_TYPE_FLOAT,
            "draft_forward/draft.candidate_selector.predecessor_codebook.weight": SCALAR_TYPE_FLOAT,
            "draft_forward/draft.hidden_norm.weight": SCALAR_TYPE_FLOAT,
        },
    )
    out = tmp_path / "out.ptn"
    count, saved = compact_draft_bf16(src, out)
    assert count == 2 and saved > 0

    # Verify byte-exact roundtrip back to F32 and 64-byte alignment
    with zipfile.ZipFile(out) as z:
        raw_st = z.read("program.safetensors")
        hlen = int.from_bytes(raw_st[:8], "little")
        hdr = json.loads(raw_st[8 : 8 + hlen])
        body = raw_st[8 + hlen :]
        assert hdr["draft_forward/draft.hidden_norm.weight"]["dtype"] == "F32"
        for k in (
            "draft_forward/draft.layers.0.attention_conv.kernel_projection.weight",
            "draft_forward/draft.candidate_selector.predecessor_codebook.weight",
        ):
            assert hdr[k]["dtype"] == "BF16"
            a, b = hdr[k]["data_offsets"]
            bf16 = body[a:b]
            expanded = b"".join(b"\x00\x00" + bf16[i : i + 2] for i in range(0, len(bf16), 2))
            assert expanded == target_f32

    # Non-lossless F32 must fail loudly
    lossy = tmp_path / "lossy.ptn"
    _write_synthetic_ptn(
        lossy,
        {"draft_forward/draft.layers.0.attention_conv.kernel_projection.weight": ("F32", struct.pack("<f", 1.234567))},
        {"draft_forward/draft.layers.0.attention_conv.kernel_projection.weight": SCALAR_TYPE_FLOAT},
    )
    with pytest.raises(ValueError, match="losslessly in BF16"):
        compact_draft_bf16(lossy, tmp_path / "lossy_out.ptn")

    # Auto-cache helper: compacts once, reuses cache on 2nd call, skips already-BF16 and env=0
    monkeypatch.setenv("MUSE_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.delenv("MUSE_COMPACT_DFLASH_BF16", raising=False)
    first = maybe_compact_dflash_bf16(src)
    assert first != src and first.is_file()
    assert "Compacted DFlash2 draft (2 F32->BF16" in capsys.readouterr().err
    second = maybe_compact_dflash_bf16(src)
    assert second == first and capsys.readouterr().err == ""
    assert maybe_compact_dflash_bf16(first) == first  # already BF16 -> instant no-op
    monkeypatch.setenv("MUSE_COMPACT_DFLASH_BF16", "0")
    assert maybe_compact_dflash_bf16(src) == src

    # Verify already-BF16 synthetic package is untouched
    bf16_pkg = tmp_path / "already_bf16.ptn"
    _write_synthetic_ptn(
        bf16_pkg,
        {"draft_forward/draft.layers.0.attention_conv.kernel_projection.weight": ("BF16", b"\x80\x3f" * 512)},
        {"draft_forward/draft.layers.0.attention_conv.kernel_projection.weight": SCALAR_TYPE_BFLOAT16},
    )
    monkeypatch.delenv("MUSE_COMPACT_DFLASH_BF16", raising=False)
    assert maybe_compact_dflash_bf16(bf16_pkg) == bf16_pkg


def test_vram_auto_context_sizing(tmp_path, monkeypatch, capsys):
    from muse_inference.vram_budget import (
        MIB,
        amd_free_vram_bytes,
        auto_fit_context,
        estimate_max_context,
        reset_explicit_context,
        set_explicit_context,
    )

    model_b = 14955 * MIB
    draft_b = 1794 * MIB
    vision_b = 1721 * MIB

    # 24 GiB RX 7900 XTX with ~350 MiB desktop used -> 24,210 MiB free
    free_24g_idle = 24210 * MIB
    # Text-only fits full 262,144 cleanly with 1,536 MiB reserve
    assert estimate_max_context(
        262144, free_vram_bytes=free_24g_idle, model_bytes=model_b, draft_bytes=draft_b,
        vision_bytes=0, kv_storage="fp16", prefill_mode="1b",
    ) == 262144
    # Vision on 24 GiB idle auto-fits well above 131K (~165K, 256-aligned)
    v_ctx = estimate_max_context(
        262144, free_vram_bytes=free_24g_idle, model_bytes=model_b, draft_bytes=draft_b,
        vision_bytes=vision_b, kv_storage="fp16", prefill_mode="1b",
    )
    assert 155000 <= v_ctx <= 175000 and v_ctx % 256 == 0
    # Vision on 32 GiB card reaches full 262,144 automatically
    assert estimate_max_context(
        262144, free_vram_bytes=32000 * MIB, model_bytes=model_b, draft_bytes=draft_b,
        vision_bytes=vision_b, kv_storage="fp16", prefill_mode="1b",
    ) == 262144
    # Text-only on busy desktop (2.5 GiB already used -> 22,060 MiB free) auto-clamps safely
    busy_ctx = estimate_max_context(
        262144, free_vram_bytes=22060 * MIB, model_bytes=model_b, draft_bytes=draft_b,
        vision_bytes=0, kv_storage="fp16", prefill_mode="1b",
    )
    assert 150000 <= busy_ctx < 262144 and busy_ctx % 256 == 0
    # 1a prefill accounts for extra workspace VRAM
    ctx_1a = estimate_max_context(
        262144, free_vram_bytes=free_24g_idle, model_bytes=model_b, draft_bytes=draft_b,
        vision_bytes=vision_b, kv_storage="fp16", prefill_mode="1a",
    )
    assert ctx_1a < v_ctx

    # Mock sysfs DRM directory: small AMD iGPU (512 MiB) + 24 GiB discrete GPU
    drm = tmp_path / "drm"
    for name, vendor, total, used in [
        ("card0", "0x1002", 512 * MIB, 100 * MIB),
        ("card1", "0x1002", 24560 * MIB, 350 * MIB),
    ]:
        dev = drm / name / "device"
        dev.mkdir(parents=True)
        (dev / "vendor").write_text(vendor + "\n")
        (dev / "mem_info_vram_total").write_text(f"{total}\n")
        (dev / "mem_info_vram_used").write_text(f"{used}\n")
    assert amd_free_vram_bytes(drm) == (24210 * MIB, 24560 * MIB)

    # Sparse real-sized files for auto_fit_context integration check
    m = tmp_path / "model.ptn"
    d = tmp_path / "draft.ptn"
    v = tmp_path / "vision.ptn"
    for p, sz in [(m, model_b), (d, draft_b), (v, vision_b)]:
        with p.open("wb") as f:
            f.truncate(sz)
    monkeypatch.delenv("MUSE_AUTO_CONTEXT", raising=False)
    monkeypatch.delenv("MUSE_VRAM_RESERVE_MIB", raising=False)
    monkeypatch.delenv("MUSE_VISION_DEVICE", raising=False)
    # Default MUSE_VISION_DEVICE=cpu (with fp16 KV) uses 0 MiB GPU VRAM -> full 262,144 even with vision.ptn
    assert auto_fit_context(m, requested=262144, draft=d, vision=v, kv_storage="fp16", concurrency=1, drm_root=drm) == 262144
    assert capsys.readouterr().err == ""

    # With q4_1 KV and unset MUSE_VISION_DEVICE, vision auto-selects GPU and still fits full 262,144 on idle 24 GiB
    assert auto_fit_context(m, requested=262144, draft=d, vision=v, kv_storage="q4_1", concurrency=1, drm_root=drm) == 262144
    assert capsys.readouterr().err == ""

    # On a heavily loaded 24 GiB GPU (21,000 MiB free), q4_1 + GPU vision auto-clamps safely with vision=gpu
    (drm / "card1/device/mem_info_vram_used").write_text(f"{3560 * MIB}\n")
    q4_busy = auto_fit_context(m, requested=262144, draft=d, vision=v, kv_storage="q4_1", concurrency=1, drm_root=drm)
    assert 4096 <= q4_busy < 262144 and q4_busy % 256 == 0
    err_q4 = capsys.readouterr().err
    assert f"Auto-context: {q4_busy}" in err_q4 and "vision=gpu" in err_q4
    (drm / "card1/device/mem_info_vram_used").write_text(f"{350 * MIB}\n")

    # MUSE_VISION_DEVICE=gpu with fp16 KV accounts for vision.ptn + workspace and auto-fits (~162K)
    monkeypatch.setenv("MUSE_VISION_DEVICE", "gpu")
    fitted = auto_fit_context(m, requested=262144, draft=d, vision=v, kv_storage="fp16", concurrency=1, drm_root=drm)
    assert fitted == v_ctx
    err = capsys.readouterr().err
    assert f"Auto-context: {v_ctx}" in err and "vision=gpu" in err

    # Explicit --context and MUSE_AUTO_CONTEXT=0 both bypass auto-clamping
    tok = set_explicit_context(True)
    try:
        assert auto_fit_context(m, requested=262144, draft=d, vision=v, kv_storage="fp16", concurrency=1, drm_root=drm) == 262144
    finally:
        reset_explicit_context(tok)
    monkeypatch.setenv("MUSE_AUTO_CONTEXT", "0")
    assert auto_fit_context(m, requested=262144, draft=d, vision=v, kv_storage="fp16", concurrency=1, drm_root=drm) == 262144


def test_native_vision_multi_image_limit():
    import base64
    import inspect

    from muse_inference._vendor.glimmer.serve import _normalize_image_request
    from muse_inference._vendor.llm_server.errors import APIError
    from muse_inference._vendor.llm_server.protocol import ChatCompletionRequest

    # Native vision server wiring must allow 8 images per conversation (same as CUDA/MLX).
    src = inspect.getsource(serving.build_app_from_args)
    assert "max_images=8," in src and "max_images=1 if getattr" not in src

    png_1x1 = (
        b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
        b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc```\x00\x00"
        b"\x00\x04\x00\x01\xf6\x178U\x00\x00\x00\x00IEND\xaeB`\x82"
    )
    url = "data:image/png;base64," + base64.b64encode(png_1x1).decode("ascii")

    def make_req(n: int) -> ChatCompletionRequest:
        msgs = [
            {"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": f"img {i}"}]}
            for i in range(n)
        ]
        return ChatCompletionRequest(model="glimmer_1_5", messages=msgs)

    _, imgs = _normalize_image_request(make_req(8), max_image_bytes=20 * 1024 * 1024, max_images=8)
    assert len(imgs) == 8
    with pytest.raises(APIError, match="At most 8 images"):
        _normalize_image_request(make_req(9), max_image_bytes=20 * 1024 * 1024, max_images=8)


def test_hud_average_excludes_idle_time():
    from types import SimpleNamespace

    from muse_inference._vendor.llm_server.hud.terminal import render

    metrics = Metrics()
    metrics.started -= 10_000  # Long idle uptime must not dilute active averages
    turn = metrics.begin(None)
    turn.record_stats(
        SimpleNamespace(
            terminal_received=True,
            prompt_tokens=1000,
            completion_tokens=100,
            prefilled_prompt_tokens=800,
            reused_prompt_tokens=200,
            prefill_ms=800.0,   # 1,000 tok/s
            decode_ms=1000.0,   # 100 tok/s
            prefill_tok_s=1000.0,
            decode_tok_s=100.0,
        )
    )
    metrics.finish(turn)
    out = render(metrics, "glimmer_1_5", 262144, 1, width=120, height=24)
    assert "Avg since ready: Decode 100.0 tok/s | Prefill 1,000.0 tok/s | Output 100" in out
    assert "averages exclude idle time" in out


def test_default_sampling_top_p_top_k():
    from muse_inference._vendor.llm_server.protocol import ChatCompletionRequest
    from muse_inference._vendor.llm_server.serving_chat import ServingChat
    from muse_inference._vendor.llm_server.session_runtime import GenerationOptions

    opts_default = GenerationOptions(max_new_tokens=16)
    assert (opts_default.top_p, opts_default.top_k) == (0.95, 64)

    srv = ServingChat.__new__(ServingChat)
    srv._default_max_tokens = 256
    srv._max_context = 0

    req_omitted = ChatCompletionRequest(
        model="glimmer_1_5",
        messages=[{"role": "user", "content": "hi"}],
        temperature=1.0,
    )
    opts = srv._options(req_omitted, [])
    assert (opts.temperature, opts.top_p, opts.top_k) == (1.0, 0.95, 64)

    req_override = ChatCompletionRequest(
        model="glimmer_1_5",
        messages=[{"role": "user", "content": "hi"}],
        temperature=1.0,
        top_p=1.0,
        top_k=0,
    )
    opts_ov = srv._options(req_override, [])
    assert (opts_ov.temperature, opts_ov.top_p, opts_ov.top_k) == (1.0, 1.0, 0)





