"""CPU checks against Seven r14's native block and server contracts."""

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


def test_r14_native_payload():
    path = Path(__file__).resolve().parents[1] / "packaging/seven-gfx1100.zip"
    with zipfile.ZipFile(path) as payload:
        assert len(set(payload.namelist())) == len(payload.infolist()) == 27
        assert b"Copyright (c) 2026 catonooka" in payload.read("THIRD_PARTY_NOTICES")
        assert hashlib.sha256(payload.read("libmuse_excerpt.so")).hexdigest() == (
            "f816a76187285c92419b117120e1d82c5f07e6e983fdf65b7dad93c7dfb0d2da"
        )
        for info in payload.infolist():
            assert info.date_time == (1980, 1, 1, 0, 0, 0)
            data = payload.read(info)
            content = info.filename.encode() + data
            # The C++ symbol for nvkvhip::r7::scan embeds "r7L4" (length of "scan").
            if info.filename == "libggml-hip.so":
                content = content.replace(b"_ZN7nvkvhip2r7L4scanENS0_5InputENS0_4WorkE", b"")
            content = content.lower()
            for marker in (b"ddtree", b"muse_l4", b"calib-buffer", b"expanded_part", b"r7l4",
                           b"muse_eagle_reject", b"reject_log"):
                assert marker not in content, info.filename
        assert payload.getinfo("muse_glimmer_batching_worker").external_attr >> 16 & 0o777 == 0o755
        assert hashlib.sha256(payload.read("libggml-hip.so")).hexdigest() == (
            "5d861708b80e163deb49e84864c944840e4e322a74e96553b2d353944ca2eb91"
        )
        assert hashlib.sha256(payload.read("muse_glimmer_batching_worker")).hexdigest() == (
            "f3b72af705ca96553d1db9a432ca50a6340d03c66e50f6ff140b33d1d2b2465b"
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
    monkeypatch.setenv("MUSE_SWA_KV_PATCH", "1")
    monkeypatch.setenv("MUSE_REPEAT_BREAKER", "1")
    monkeypatch.setenv("MUSE_SPEC_TREE_TEMP", "1.5")
    monkeypatch.setenv("MUSE_DOSA_SPARSE", "1")
    monkeypatch.setenv("MUSE_R7_FOLDED_GQA", "1")
    monkeypatch.setenv("MUSE_KV_DIRECT", "0")
    monkeypatch.setenv("MUSE_KV_DIRECT_DRAFT_TILES", "1")
    monkeypatch.setenv("MUSE_KV_DIRECT_SKIP_TOP", "1")
    with zipfile.ZipFile(model, "w") as z:
        z.writestr("nvfp4-contract.json", "{}")
    assert not glimmer.is_seven_model(model)
    with monkeypatch.context() as patch:
        patch.setattr(glimmer, "is_seven_model", lambda path: True)
        with glimmer.serving_environment(model):
            assert os.environ["MUSE_SPEC_TREE_TEMP"] == "1.8"
            assert os.environ["MUSE_KV_DIRECT"] == "1"
            assert os.environ["MUSE_KV_DIRECT_DRAFT_TILES"] == "0"
            assert "MUSE_KV_DIRECT_SKIP_TOP" not in os.environ
            assert os.environ["MUSE_SPEC_TREE_MAX_CHILDREN"] == "8"
            assert os.environ["MUSE_NV4_GLOBAL_KV"] == "official-v1"
            assert os.environ["MUSE_VISION_DEVICE"] == "cpu"
            assert os.environ["MUSE_SWA_KV_PATCH"] == "0"
            assert os.environ["MUSE_REPEAT_BREAKER"] == "0"
            assert os.environ["MUSE_SWA_WMMA"] == "1"
            assert os.environ["MUSE_DOSA_SPARSE"] == "0"
            assert os.environ["MUSE_R7_FOLDED_GQA"] == "0"
            for flag in ("MUSE_V4_GPACK", "MUSE_M510_FUSE", "MUSE_DOSA_V4", "MUSE_FOLDED_V4",
                         "MUSE_DOWN_PREFETCH", "MUSE_DOSA_V5"):
                assert os.environ[flag] == "1"
            assert os.environ["MUSE_NV4_PREFIX_NAMESPACE"] == (
                "9b5eac88bb0f4771f8affe8986044ecab7cf837cff79cbd5194d3466ef46ebf8"
            )
    assert os.environ["MUSE_SPEC_TREE_TEMP"] == "1.5"
    assert os.environ["MUSE_SWA_KV_PATCH"] == "1"
    assert os.environ["MUSE_REPEAT_BREAKER"] == "1"
    assert os.environ["MUSE_KV_DIRECT"] == "0"
    assert os.environ["MUSE_KV_DIRECT_DRAFT_TILES"] == "1"
    assert os.environ["MUSE_KV_DIRECT_SKIP_TOP"] == "1"
    with zipfile.ZipFile(model, "w") as z:
        z.writestr("program.ptg", "legacy")
    with pytest.raises(ValueError, match="Only Seven r14 NVFP4"), glimmer.serving_environment(model):
        pytest.fail("legacy model accepted")
    assert os.environ["MUSE_SPEC_TREE_TEMP"] == "1.5"


@pytest.mark.parametrize("pack,language", [(True, True), (True, False), (False, True), (False, False)])
def test_eagle_paths_scoped_to_complete_model(tmp_path, monkeypatch, pack, language):
    monkeypatch.setattr(glimmer, "is_seven_model", lambda path: True)
    model = tmp_path / "model.ptn"
    model.touch()
    paths = {
        "MUSE_EAGLE3_PACK_PATH": tmp_path / "eagle3_v6_direct64k.bin",
        "MUSE_EAGLE3_LANG_PATH": tmp_path / "language.bin",
        "MUSE_EAGLE3_EMB_PATH": model,
    }
    if pack:
        paths["MUSE_EAGLE3_PACK_PATH"].touch()
    if language:
        paths["MUSE_EAGLE3_LANG_PATH"].touch()
    for key in paths:
        monkeypatch.setenv(key, "old")
    with glimmer.serving_environment(model):
        assert os.environ["MUSE_KO_HYBRID_ROUTE"] == "1"
        assert os.environ["MUSE_DFLASH_FUSE"] == "1"
        for key, path in paths.items():
            assert os.environ.get(key) == (str(path) if pack and language else None)
    assert all(os.environ[key] == "old" for key in paths)


def test_r14_public_cli(tmp_path):
    """Exercise the packaged entry point independently of the in-process backend mocks."""
    import subprocess
    import sys

    def cli(*args):
        return subprocess.run(
            [sys.executable, "-m", "muse_inference", *args],
            env=dict(os.environ, XDG_DATA_HOME=str(tmp_path), MUSE_INFERENCE_CATALOG=str(tmp_path / "missing")),
            text=True, capture_output=True, timeout=20,
        )

    assert cli("--version").stdout.strip() == "r14.3(nvfp4)"
    assert "Seven r14" in cli("serve", "--help").stdout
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
    assert rejected.returncode == 1 and "Only Seven r14 NVFP4" in rejected.stderr
