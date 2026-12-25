"""CPU checks against Seven R7 v6's native block and server contracts."""

import hashlib
import io
import json
import os
import zipfile
from pathlib import Path

import pytest
from muse_inference import glimmer
from muse_inference.seven_convert import DATA, _project


@pytest.mark.parametrize("role", ["v", "q", "k"])
def test_nvfp4_block_repack(tmp_path, role):
    # 128 rows per head. First and second halves of each group share output bytes.
    packed = bytes([0x10, 0x32, 0x54, 0x76, 0x98, 0xBA, 0xDC, 0xFE])
    src = tmp_path / "input"
    src.write_bytes(packed * (128 * 4) + b"".join(bytes([i]) * 4 for i in range(128)))
    out = io.BytesIO()
    with src.open("rb") as file:
        _project(
            file.fileno(), dict(role=role, shape=[128, 36], columns=64, codes=0, scales=4096), out
        )
    for row in range(128):
        source = row if role == "v" else (row % 64) * 2 + row // 64
        assert (
            out.getvalue()[row * 36 : (row + 1) * 36]
            == bytes([source]) * 4 + bytes.fromhex("8091a2b3c4d5e6f7") * 4
        )


def test_r9_1_native_payload():
    path = Path(__file__).resolve().parents[1] / "packaging/seven-gfx1100.zip"
    with zipfile.ZipFile(path) as payload:
        assert len(set(payload.namelist())) == len(payload.infolist()) == 26
        for info in payload.infolist():
            assert info.date_time == (1980, 1, 1, 0, 0, 0)
            data = payload.read(info)
            content = info.filename.lower().encode() + data.lower()
            for marker in (b"ddtree", b"muse_l4", b"calib-buffer"):
                assert marker not in content, info.filename
        assert hashlib.sha256(payload.read("libggml-hip.so")).hexdigest() == (
            "48f8ffac20f82f440958c1370bc5a5873b94e3c0e11a074aef8e86c22a927423"
        )
        assert hashlib.sha256(payload.read("muse_glimmer_batching_worker")).hexdigest() == (
            "b3d3879ee7750c83222a5bb0ba589b9c6099f5deb76ecf3542a45d5de13d8318"
        )


def test_graph_layout():
    entries = json.loads((DATA / "layout.json").read_text())
    assert sum(x.get("role") == "embedding" for x in entries.values()) == 1
    assert sum("codes" in x for x in entries.values()) == 418
    for entry in entries.values():
        if "codes" in entry:
            n = entry["shape"][0] * entry["columns"]
            assert entry["size"] == (n * 2 if entry["role"] == "embedding" else n * 36 // 64)


def test_profile_only_applies_to_nvfp4(tmp_path, monkeypatch):
    model = tmp_path / "model.ptn"
    monkeypatch.setenv("MUSE_SPEC_TREE_TEMP", "1.5")
    with zipfile.ZipFile(model, "w") as z:
        z.writestr("nvfp4-contract.json", "{}")
    assert not glimmer.is_seven_model(model)
    with monkeypatch.context() as patch:
        patch.setattr(glimmer, "is_seven_model", lambda path: True)
        with glimmer.serving_environment(model):
            assert os.environ["MUSE_SPEC_TREE_TEMP"] == "1.8"
            assert os.environ["MUSE_SPEC_TREE_MAX_CHILDREN"] == "8"
            assert os.environ["MUSE_NV4_GLOBAL_KV"] == "official-v1"
            assert os.environ["MUSE_VISION_DEVICE"] == "cpu"
            assert os.environ["MUSE_SWA_WMMA"] == "1"
            assert os.environ["MUSE_DOSA_SPARSE"] == "1"
            for flag in ("MUSE_V4_GPACK", "MUSE_M510_FUSE", "MUSE_DOSA_V4", "MUSE_FOLDED_V4"):
                assert os.environ[flag] == "1"
            assert os.environ["MUSE_NV4_PREFIX_NAMESPACE"] == (
                "e59c1a8b719f2f186e2848821c816557df93e95e0bd678f2abf8c64a4b73aa4f"
            )
    assert os.environ["MUSE_SPEC_TREE_TEMP"] == "1.5"
    with zipfile.ZipFile(model, "w") as z:
        z.writestr("program.ptg", "legacy")
    with pytest.raises(ValueError, match="Only Seven R7 v6 NVFP4"), glimmer.serving_environment(model):
        pytest.fail("legacy model accepted")
    assert os.environ["MUSE_SPEC_TREE_TEMP"] == "1.5"


def test_r9_1_public_cli(tmp_path):
    """Exercise the packaged entry point independently of the in-process backend mocks."""
    import subprocess
    import sys

    def cli(*args):
        return subprocess.run(
            [sys.executable, "-m", "muse_inference", *args],
            env=dict(os.environ, XDG_DATA_HOME=str(tmp_path), MUSE_INFERENCE_CATALOG=str(tmp_path / "missing")),
            text=True, capture_output=True, timeout=20,
        )

    assert cli("--version").stdout.strip() == "r9.1(nvfp4)"
    assert "Seven R7 v6" in cli("serve", "--help").stdout
    assert "--variant" not in cli("pull", "--help").stdout
    listing = cli("pull", "--list")
    assert listing.returncode == 0 and "native-nvfp4" in listing.stdout and "int4" not in listing.stdout
    assert cli("pull", "glimmer", "--variant", "native-int4").returncode == 2
    assert cli("pull", "1.0").returncode == 1
    fake = tmp_path / "model.ptn"
    with zipfile.ZipFile(fake, "w") as archive:
        archive.writestr("nvfp4-contract.json", "{}")
        archive.writestr("program.ptg", "legacy")
    rejected = cli("serve", "--model", str(fake))
    assert rejected.returncode == 1 and "Only Seven R7 v6 NVFP4" in rejected.stderr
