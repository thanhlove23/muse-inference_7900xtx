"""Offline checks only. Never start the worker or query a device."""

import os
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
    monkeypatch.setattr(glimmer, "native_dir", lambda: tmp_path)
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
        8000,
    )
    expected = dict(
        MUSE_LOCAL_ROLLING_KV="1",
        MUSE_EXPERIMENT_SWA_SLICE="1",
        MUSE_EXPERIMENT_GPU_MASK="1",
        GGML_HIP_RMSNORM_VEC_FIX="0",
        MUSE_PREFILL_MODE="1b",
        MUSE_DECODE_W4A16="1",
        MUSE_LOG_TURNS="1",
    )
    env = glimmer.native_rocm_worker_environment(s, {"LD_LIBRARY_PATH": "/existing"})
    assert expected.items() <= env.items()
    assert env["LD_LIBRARY_PATH"] == f"{glimmer.native_dir()}:/rocm/lib:/existing"
    custom = {k: "0" if v != "0" else "1" for k, v in expected.items()}
    assert custom.items() <= glimmer.native_rocm_worker_environment(s, custom).items()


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
