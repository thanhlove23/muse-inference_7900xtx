# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: Apache-2.0

"""Small ET12 fixtures compiled with flatc 24.3.25, not a copy of the reader's layout.

To reproduce either fixture, put the JSON in its docstring in model.json and run:
    flatc -b third-party/executorch/schema/program.fbs model.json
    xxd -p model.pte
"""

import pytest


@pytest.fixture(scope="module")
def upstream_backends():
    """Opt in only for upstream multi-backend tests that use synthetic exports."""
    from muse_inference import download, glimmer, resources

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(resources, "seven_only", lambda: False)
        for module in (download, glimmer):
            if hasattr(module, "installed_backend"):
                patch.setattr(module, "installed_backend", lambda: None)
        yield


@pytest.fixture
def vision_pte():
    """{"execution_plan":[{"name":"forward"},{"name":"vision_encoder"}]}"""
    return bytes.fromhex("""
        10000000 45543132 08000800 00000400 08000000 04000000 02000000 2c000000
        04000000 e2ffffff 04000000 0e000000 76697369 6f6e5f65 6e636f64 65720000
        00000600 08000400 06000000 04000000 07000000 666f7277 61726400
    """)


@pytest.fixture
def text_pte():
    """{"execution_plan":[{"name":"forward","container_meta_type":{"encoded_inp_str":"vision_encoder"}},{"name":"vision_encoder_aux"}]}"""
    return bytes.fromhex("""
        10000000 45543132 08000800 00000400 08000000 04000000 02000000 30000000
        04000000 caffffff 04000000 12000000 76697369 6f6e5f65 6e636f64 65725f61
        75780000 08000e00 04000800 08000000 2c000000 0c000000 00000600 08000400
        06000000 04000000 0e000000 76697369 6f6e5f65 6e636f64 65720000 07000000
        666f7277 61726400
    """)


@pytest.fixture
def hub(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from huggingface_hub.errors import LocalEntryNotFoundError
    from muse_inference import download

    state = tmp_path / "data" / "default-model"
    monkeypatch.setattr(download, "default_model_file", lambda: state)
    snapshot = tmp_path / "cache" / "snapshots" / ("a" * 40)
    monkeypatch.setattr(download, "snapshot_download", Mock(side_effect=LocalEntryNotFoundError("not cached")))
    # Nothing is cached file by file either, so no test reads the real Hub cache.
    monkeypatch.setattr(download, "try_to_load_from_cache", lambda *args, **kwargs: None)

    payloads = {}

    def fetch(repo_id, filename, revision, force_download=False):
        path = snapshot / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payloads.get(filename, b"downloaded"))
        return str(path)

    api = Mock()
    info = SimpleNamespace(sha="a" * 40, siblings=[])
    api.model_info.return_value = info
    monkeypatch.setattr(download, "HfApi", lambda: api)
    fetch = Mock(side_effect=fetch)
    monkeypatch.setattr(download, "hf_hub_download", fetch)
    return SimpleNamespace(state=state, snapshot=snapshot, api=api, info=info, fetch=fetch, payloads=payloads)
