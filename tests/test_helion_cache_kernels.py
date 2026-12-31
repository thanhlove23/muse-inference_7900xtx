# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: Apache-2.0

"""The Mac worker builds in the Helion attention kernels, and the server runs them and a model's Helion linear kernels by default."""

import os
import platform
import runpy
import sys
from importlib.util import find_spec
from pathlib import Path

import pytest
from muse_inference import glimmer
from muse_inference.config import load_settings

ROOT = Path(__file__).resolve().parents[1]


pytestmark = pytest.mark.usefixtures("upstream_backends")


def test_worker_builds_in_the_pinned_helion_attention_kernels(tmp_path):
    build = runpy.run_path(str(ROOT / "packaging/build_native.py"))
    for name in build["HELION_CACHE_KERNELS"]:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).touch()
    sources = build["helion_cache_kernel_sources"](tmp_path).split(";")
    assert sources == [str(tmp_path / name) for name in build["HELION_CACHE_KERNELS"]]


def test_worker_build_refuses_a_checkout_without_the_kernels(tmp_path):
    build = runpy.run_path(str(ROOT / "packaging/build_native.py"))
    with pytest.raises(RuntimeError, match="lacks the Helion attention kernels"):
        build["helion_cache_kernel_sources"](tmp_path)


@pytest.mark.parametrize(
    ("system", "overrides", "inherited", "expected"),
    [
        ("Darwin", {}, None, "1"),  # on by default
        ("Darwin", {"helion_attention": False}, None, "0"),
        ("Darwin", {}, "0", "1"),  # the setting decides, not the inherited environment
        ("Linux", {}, None, None),  # CUDA workers have no such kernels
    ],
)
def test_helion_attention_setting_sets_the_worker_environment(
    monkeypatch, system, overrides, inherited, expected
):
    monkeypatch.setattr(platform, "system", lambda: system)
    if inherited is None:
        monkeypatch.delenv(glimmer.HELION_CACHE_KERNELS_ENV, raising=False)
    else:
        monkeypatch.setenv(glimmer.HELION_CACHE_KERNELS_ENV, inherited)
    env = glimmer.worker_environment(load_settings(overrides))
    assert (env or {}).get(glimmer.HELION_CACHE_KERNELS_ENV) == expected
    # The server's own environment is left as it was.
    assert os.environ.get(glimmer.HELION_CACHE_KERNELS_ENV) == inherited


def test_each_app_starts_its_worker_with_its_own_helion_setting(tmp_path, monkeypatch):
    """Two apps built before either starts: each worker gets its own app's settings at spawn."""
    if find_spec("muse_inference._vendor") is None:
        pytest.skip("Unstaged source checkout: needs the staged serving runtime")
    from fastapi.testclient import TestClient

    monkeypatch.setattr(platform, "system", lambda: "Darwin")
    monkeypatch.setattr(glimmer, "native_dir", lambda mode="dense": tmp_path)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv(glimmer.HELION_CACHE_KERNELS_ENV, "1")
    monkeypatch.setenv(glimmer.HELION_LINEAR_KERNELS_ENV, "0")
    worker = tmp_path / "env_worker"
    worker.write_text(
        f"#!{sys.executable}\n"
        + f"""
import json, os, sys
with open({str(tmp_path / "spawned")!r}, "a") as log:
    log.write(" ".join(
        os.environ.get(name, "unset")
        for name in ({glimmer.HELION_CACHE_KERNELS_ENV!r}, {glimmer.HELION_LINEAR_KERNELS_ENV!r})
    ) + "\\n")
print(json.dumps({{"ready": True, "multiplexed": True}}), flush=True)
for line in sys.stdin:
    pass
"""
    )
    worker.chmod(0o700)
    model = tmp_path / "unused.pte"
    model.touch()

    def app(helion_attention, device_optimized_linears=True):
        settings = load_settings({
            "worker": worker.name,
            "helion_attention": helion_attention,
            "device_optimized_linears": device_optimized_linears,
        })
        return glimmer.build_app(model, settings, api_dialect="openai", evict_idle_sessions=False)

    off, on = app(False), app(True, device_optimized_linears=False)
    with TestClient(off):
        pass
    with TestClient(on):
        pass
    assert (tmp_path / "spawned").read_text().splitlines() == ["0 1", "1 0"]


@pytest.mark.parametrize(("system", "expected"), [("Darwin", True), ("Linux", False)])
def test_helion_attention_is_a_metal_backend_setting(monkeypatch, system, expected):
    monkeypatch.setattr(platform, "system", lambda: system)
    assert load_settings({}).helion_attention is expected


def test_helion_attention_is_a_serve_flag():
    from muse_inference import cli

    assert cli.parser().parse_args(["serve", "--no-helion-attention"]).helion_attention is False
    assert cli.parser().parse_args(["serve"]).helion_attention is None


@pytest.mark.parametrize(
    ("system", "overrides", "inherited", "expected"),
    [
        ("Darwin", {}, None, "1"),  # on by default
        ("Darwin", {"device_optimized_linears": False}, None, "0"),
        ("Darwin", {}, "0", "1"),  # the setting decides, not the inherited environment
        ("Linux", {}, None, None),  # CUDA workers have no such kernels
    ],
)
def test_device_optimized_linears_setting_sets_the_worker_environment(
    monkeypatch, system, overrides, inherited, expected
):
    monkeypatch.setattr(platform, "system", lambda: system)
    if inherited is None:
        monkeypatch.delenv(glimmer.HELION_LINEAR_KERNELS_ENV, raising=False)
    else:
        monkeypatch.setenv(glimmer.HELION_LINEAR_KERNELS_ENV, inherited)
    env = glimmer.worker_environment(load_settings(overrides))
    assert (env or {}).get(glimmer.HELION_LINEAR_KERNELS_ENV) == expected
    assert os.environ.get(glimmer.HELION_LINEAR_KERNELS_ENV) == inherited


@pytest.mark.parametrize(("system", "expected"), [("Darwin", True), ("Linux", False)])
def test_device_optimized_linears_is_a_metal_backend_setting(monkeypatch, system, expected):
    monkeypatch.setattr(platform, "system", lambda: system)
    assert load_settings({}).device_optimized_linears is expected


def test_device_optimized_linears_is_a_serve_flag():
    from muse_inference import cli

    assert cli.parser().parse_args(["serve", "--no-device-optimized-linears"]).device_optimized_linears is False
    assert cli.parser().parse_args(["serve"]).device_optimized_linears is None
