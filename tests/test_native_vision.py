# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: Apache-2.0

"""Image prompts for .ptn models: a vision package exported from the same model."""
import importlib.util

import pytest
from muse_inference import glimmer
from muse_inference.config import load_settings

VISION_HELP = "usage: serve_batching [--native-vision-ptn NATIVE_VISION_PTN]"


@pytest.fixture
def package(tmp_path, monkeypatch):
    monkeypatch.setattr(glimmer, "gpu_available", lambda: True)
    monkeypatch.setattr(glimmer, "launcher_help", lambda: VISION_HELP)
    model, vision, tokenizer = tmp_path / "glimmer.ptn", tmp_path / "vision.ptn", tmp_path / "tokenizer"
    model.write_bytes(b"base")
    vision.write_bytes(b"vision")
    tokenizer.mkdir()
    (tokenizer / "tokenizer.json").write_text("{}")

    def settings(**overrides):
        return load_settings({"tokenizer": str(tokenizer), "native_vision_ptn": str(vision), **overrides})

    return model, vision, settings


@pytest.fixture
def with_draft(package, monkeypatch):
    model = package[0]
    (model.parent / "dflash.ptn").write_bytes(b"draft")
    monkeypatch.setattr(glimmer, "native_dflash_supported", lambda: True)
    return package


@pytest.mark.parametrize("accepts", [True, False])
def test_dflash_stays_on_with_images_only_where_the_launcher_accepts_it(with_draft, monkeypatch, capsys, accepts):
    model, vision, settings = with_draft
    monkeypatch.setattr(glimmer, "native_vision_dflash_supported", lambda: accepts)
    options = glimmer.server_options(model, settings(dflash=True))
    assert options[options.index("--native-vision-ptn") + 1] == str(vision)
    assert ("--dflash-draft" in options) is accepts
    refused = "DFlash is off: this installation's launcher does not serve images with DFlash."
    assert (refused in capsys.readouterr().err) is not accepts


# These probe the staged launcher package itself.
vendored = pytest.mark.skipif(
    importlib.util.find_spec("muse_inference._vendor") is None, reason="Unstaged source checkout: needs the staged launcher"
)


@vendored
@pytest.mark.parametrize(("message", "accepts"), [
    ("serve_batching: error: Native vision does not support --dflash", False),
    ("serve_batching: error: --model-path does not exist: /nonexistent", True),
])
def test_the_dflash_capability_comes_from_the_launchers_own_refusal(monkeypatch, message, accepts):
    import importlib
    import sys
    import types

    def parse(argv):
        # Every argument the launcher requires is there, so only the vision and DFlash check can refuse.
        for required in ("--worker-bin", "--model-path", "--tokenizer-path", "--hf-tokenizer", "--max-context"):
            assert required in argv
        assert "--dflash" in argv and "--native-vision-ptn" in argv
        # A launcher without the pair manifest would refuse the option itself, not DFlash.
        assert not any(arg.startswith("--native-vision-manifest") for arg in argv)
        print(message, file=sys.stderr)
        raise SystemExit(2)

    package = importlib.import_module("muse_inference._vendor.glimmer")
    monkeypatch.setattr(package, "serve_batching", types.SimpleNamespace(_parse_args=parse), raising=False)
    glimmer.native_vision_dflash_supported.cache_clear()
    try:
        assert glimmer.native_vision_dflash_supported() is accepts
    finally:
        glimmer.native_vision_dflash_supported.cache_clear()


def _unreadable(argv):
    raise RuntimeError("the launcher changed")


@vendored
@pytest.mark.parametrize("launcher", [{}, {"_parse_args": _unreadable}], ids=["no parser", "parser raises"])
def test_a_probe_that_cannot_run_keeps_dflash_off(monkeypatch, launcher):
    import importlib
    import types

    package = importlib.import_module("muse_inference._vendor.glimmer")
    monkeypatch.setattr(package, "serve_batching", types.SimpleNamespace(**launcher), raising=False)
    glimmer.native_vision_dflash_supported.cache_clear()
    try:
        assert glimmer.native_vision_dflash_supported() is False
    finally:
        glimmer.native_vision_dflash_supported.cache_clear()


def test_serve_passes_only_the_vision_package(package):
    # The launcher compares the sources the two packages record; serve passes the vision package alone.
    model, vision, settings = package
    options = glimmer.server_options(model, settings())
    assert options[options.index("--native-vision-ptn") + 1] == str(vision)
    assert not any(option.startswith("--native-vision-manifest") for option in options)


def test_a_missing_vision_package_is_named(package, tmp_path):
    model, _, settings = package
    with pytest.raises(ValueError, match="Native vision package not found: .*absent"):
        glimmer.server_options(model, settings(native_vision_ptn=str(tmp_path / "absent")))


def test_a_pair_manifest_is_no_longer_a_setting(package):
    _, _, settings = package
    with pytest.raises(ValueError, match="native_vision_manifest"):
        settings(native_vision_manifest="/models/pair.json")


def test_the_packaged_launcher_without_native_vision_refuses_images(package, monkeypatch):
    model, _, settings = package
    monkeypatch.undo()
    monkeypatch.setattr(glimmer, "gpu_available", lambda: True)
    glimmer.launcher_help.cache_clear()
    try:
        if "--native-vision-ptn" in glimmer.launcher_help():
            pytest.skip("the packaged launcher already serves native images")
        with pytest.raises(ValueError, match="its launcher has no native vision support"):
            glimmer.server_options(model, settings())
    finally:
        glimmer.launcher_help.cache_clear()


def test_text_only_serving_is_unchanged(tmp_path, monkeypatch):
    monkeypatch.setattr(glimmer, "gpu_available", lambda: True)
    monkeypatch.setattr(glimmer, "launcher_help", lambda: pytest.fail("text-only serving must not probe for vision"))
    options = glimmer.server_options(tmp_path / "glimmer.ptn", load_settings({}))
    assert not any(option.startswith("--native-vision") for option in options)


def test_a_pte_refuses_a_vision_package(upstream_backends, package, monkeypatch):
    model, _, settings = package
    monkeypatch.setattr(glimmer.platform, "system", lambda: "Darwin")
    with pytest.raises(ValueError, match="a .pte carries its own vision encoder"):
        glimmer.server_options(model.with_suffix(".pte"), settings())
