# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: Apache-2.0

"""The kv_storage setting reaches the worker only when set."""

import pytest
from muse_inference import glimmer
from muse_inference.config import load_settings

pytestmark = pytest.mark.usefixtures("upstream_backends")


def test_kv_storage_is_left_to_the_worker_by_default(tmp_path, monkeypatch):
    monkeypatch.setattr(glimmer.platform, "system", lambda: "Darwin")
    options = glimmer.server_options(tmp_path / "model.pte", load_settings({}))
    assert "--kv-storage" not in options


def test_kv_storage_reaches_the_server(tmp_path, monkeypatch):
    monkeypatch.setattr(glimmer.platform, "system", lambda: "Darwin")
    settings = load_settings({"kv_storage": "q4_gs32_zpf16"})
    options = glimmer.server_options(tmp_path / "model.pte", settings)
    assert options[options.index("--kv-storage") + 1] == "q4_gs32_zpf16"


def test_kv_storage_rejects_unknown_formats():
    with pytest.raises(ValueError, match="kv_storage"):
        load_settings({"kv_storage": "int8"})
