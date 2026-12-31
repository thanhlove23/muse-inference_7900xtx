"""Exercise the shipped catalog, CLI and backend with a tiny local Hub fixture."""

import hashlib
from pathlib import Path
from unittest.mock import Mock

import httpx
import pytest
from muse_inference import download, glimmer, resources, runtime
from muse_inference.cli import main


@pytest.fixture
def rocm_glimmer(monkeypatch):
    monkeypatch.setattr(download.platform, "system", lambda: "Linux")
    monkeypatch.setattr(download.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(download, "cuda_sm", Mock(side_effect=AssertionError("ROCm must not probe CUDA")))
    assert resources.seven_only() and download.installed_backend() == "rocm"
    monkeypatch.setattr(glimmer, "gpu_architectures", lambda: {"gfx1100"})
    return download._model_source("glimmer")


@pytest.mark.parametrize("name", ["native-int4", "native-int4-text", "cuda-int4-text", "native-nvfp4"])
def test_r7_no_variant_selector(hub, rocm_glimmer, capsys, name):
    with pytest.raises(SystemExit) as error:
        main(["pull", "glimmer", "--variant", name])
    assert error.value.code == 2
    assert "unrecognized arguments" in capsys.readouterr().err
    hub.fetch.assert_not_called()


def test_r7_rejects_old_models_and_catalog_override(hub, rocm_glimmer, monkeypatch, capsys):
    monkeypatch.setenv("MUSE_INFERENCE_CATALOG", str(Path(__file__).parent / "fixtures/upstream-models.yaml"))
    assert main(["pull", "--list"]) == 0
    listing = capsys.readouterr().out
    assert "native-nvfp4" in listing and "int4" not in listing and "glimmer_1_0" not in listing
    assert main(["pull", "1.0"]) == 1
    with pytest.raises(ValueError):
        download._model_source("glimmer", "native-int4")
    hub.fetch.assert_not_called()


def test_r7_preserves_legacy_files(hub, rocm_glimmer, monkeypatch, capsys):
    old = hub.state.parent / "native-int4/model.ptn"
    old.parent.mkdir(parents=True)
    old.write_bytes(b"old")
    hub.state.write_text(str(old))
    monkeypatch.setattr(runtime, "serve", Mock(side_effect=AssertionError))
    assert main(["serve"]) == 1
    assert "pull glimmer" in capsys.readouterr().err
    assert main(["serve", "--model", str(old)]) == 1
    assert "Only Seven r14 NVFP4" in capsys.readouterr().err
    config = hub.state.parent / "legacy.toml"
    config.write_text(f'model = "{old}"\n')
    assert main(["serve", "--config", str(config)]) == 1
    assert "Only Seven r14 NVFP4" in capsys.readouterr().err
    assert main(["pull", "--remove"]) == 0
    assert old.read_bytes() == b"old" and hub.state.read_text() == str(old)


def test_nested_vision_cannot_redirect_removal_through_a_symlink(hub, rocm_glimmer, capsys):
    model = download._seven_root() / "model.ptn"
    model.parent.mkdir(parents=True)
    model.write_bytes(b"base")
    vision = hub.state.parent / "unrelated/vision.ptn"
    vision.parent.mkdir()
    vision.write_bytes(b"other")
    (model.parent / "vision").symlink_to(vision.parent, target_is_directory=True)
    download._save_default(model, rocm_glimmer)
    assert main(["pull", "--remove"]) == 1
    assert "symlinked directory" in capsys.readouterr().err
    assert model.exists() and vision.exists() and hub.state.exists()


ASSET_PINS = {
    "eagle3_v6_direct64k.bin": "6744968b3c3638525bfb6bab9b18491b42aef0ad6d11dee84d36eca7789dad5a",
    "language.bin": "5a3996dcdaa1d94fdc7e083efa06534814d5fcfbfde5ebbdf59e70f058ecaf98",
}


@pytest.fixture
def release_assets(monkeypatch):
    monkeypatch.delenv("MUSE_R14_RELEASE_BASE_URL", raising=False)
    requests = []
    assets = {name: name.encode() for name in ASSET_PINS}

    def respond(request):
        assert request.method == "GET"
        name = request.url.path.split("/")[-1]
        if request.url.host != "cdn.invalid":
            requests.append(str(request.url))
            return httpx.Response(302, headers={"Location": f"https://cdn.invalid/{name}"})
        return httpx.Response(200, content=assets[name])

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        monkeypatch.setattr(download.httpx, "stream", client.stream)
        yield requests, assets


def test_seven_default_install_and_serve(hub, rocm_glimmer, monkeypatch, capsys, release_assets):
    from muse_inference import seven_convert

    source = download._model_source("glimmer")
    assert source == download._model_source("1.5") == download._model_source("glimmer_1_5", "native-nvfp4")
    assert source.directory == "native-nvfp4-r4"
    assert download.resolve_vision_variant("glimmer", enabled=False) == "native-nvfp4-text"
    assert download.resolve_vision_variant("glimmer") == "native-nvfp4"
    requests, assets = release_assets
    for variant in (source, download._model_source("glimmer", "native-nvfp4-text")):
        assert set(variant.files) == set(variant.sha256)
        assert ASSET_PINS.items() <= variant.sha256.items()
    assert set(source.sha256) == download.SEVEN_INPUTS.keys() | ASSET_PINS.keys()
    assert source == rocm_glimmer
    assert all(filename != "native-int4/model.ptn" for filename, _ in download.SEVEN_INPUTS.values())
    hub.state.parent.mkdir()
    hub.state.write_text("/previous/model.ptn")
    assert main(["pull", "glimmer"]) == 1
    assert "SHA-256 mismatch" in capsys.readouterr().err
    assert hub.state.read_text() == "/previous/model.ptn"

    def digest(path):
        for name, (filename, sha) in download.SEVEN_INPUTS.items():
            if path == hub.snapshot / filename:
                return sha
        return source.sha256["vision/vision.ptn" if path.name == "vision.ptn" else path.name]

    monkeypatch.setattr(download, "_sha256", digest)
    monkeypatch.setattr(glimmer, "is_seven_model", lambda path: path.read_bytes() == b"downloaded")
    for name in ("convert_target", "convert_draft"):
        monkeypatch.setattr(seven_convert, name, lambda src, dst: dst.write_bytes(src.read_bytes()))
    hub.fetch.reset_mock()
    assert main(["pull", "glimmer", "--no-vision"]) == 0
    assert hub.fetch.call_count == 2 and download.default_model().vision is None
    base = "https://github.com/thanhlove23/muse-inference_7900xtx/releases/download/r14.1-nvfp4"
    assert requests == [f"{base}/{name}" for name in assets]
    assert main(["pull", "--list"]) == 0
    assert "native-nvfp4-text [downloaded] [selected]" in capsys.readouterr().out
    assert main(["pull", "glimmer"]) == 0
    assert main(["pull", "glimmer"]) == 0
    assert hub.fetch.call_count == 3
    assert len(requests) == 2
    assert {call.args[1] for call in hub.fetch.call_args_list} == {
        filename for filename, _ in download.SEVEN_INPUTS.values()
    }
    assert all(c.kwargs["revision"] == source.revision for c in hub.fetch.call_args_list)
    serve = Mock()
    monkeypatch.setattr(runtime, "serve", serve)
    assert main(["serve"]) == 0
    model, settings = serve.call_args.args
    assert model == hub.state.parent / source.directory / "model.ptn"
    assert settings.dflash and settings.dflash_n_draft == 15 and settings.context == 262144
    assert settings.native_vision_ptn == str(model.parent / "vision/vision.ptn")
    assert main(["pull", "glimmer", "--list"]) == 0
    assert "native-nvfp4 [recommended] [downloaded] [selected]" in capsys.readouterr().out
    assert main(["pull", "glimmer", "--remove"]) == 0
    assert not model.exists() and not hub.state.exists()
    assert not any((model.parent / name).exists() for name in assets)


@pytest.mark.parametrize("name", ASSET_PINS)
def test_release_asset_sha256_and_atomic_repair(hub, rocm_glimmer, monkeypatch, release_assets, name):
    requests, assets = release_assets
    monkeypatch.setenv("MUSE_R14_RELEASE_BASE_URL", "https://mirror.invalid/r14/")
    root = download._seven_root()
    root.mkdir(parents=True)
    contents = {file: assets.get(file, b"model") for file in rocm_glimmer.files}
    pins = {file: hashlib.sha256(data).hexdigest() for file, data in contents.items()}
    source = rocm_glimmer.model_copy(update={"sha256": pins})
    for file, data in contents.items():
        path = root / file
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(data)
    target = root / name
    target.write_bytes(b"previous")
    hub.state.write_text("previous selection")
    assets[name] = b"corrupt"
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        download._pull_seven(source, force=False)
    assert target.read_bytes() == b"previous"
    assert hub.state.read_text() == "previous selection"
    assert {p.name for p in root.iterdir() if p.is_dir()} == {"vision"}
    assets[name] = contents[name]
    download._pull_seven(source, force=False)
    assert target.read_bytes() == contents[name]
    download._pull_seven(source, force=False)
    assert requests == [f"https://mirror.invalid/r14/{name}"] * 2
    hub.fetch.assert_not_called()


@pytest.mark.parametrize("args", [["glimmer", "--remove"], ["--remove"]])
@pytest.mark.parametrize("names", [["model.ptn"], ["model.ptn", "dflash2.ptn"], ["vision/vision.ptn"]])
def test_remove_interrupted_pull(hub, rocm_glimmer, args, names):
    root = download._seven_root()
    for name in names:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"partial")
    untouched = root / "notes"
    untouched.write_bytes(b"keep")
    hub.state.write_text("/old-installation/model.ptn")
    assert main(["pull", *args]) == 0
    assert all(not (root / name).exists() for name in names)
    assert untouched.read_bytes() == b"keep"
    assert hub.state.read_text() == "/old-installation/model.ptn"
    hub.fetch.assert_not_called()


def test_remove_after_text_only_switch(hub, rocm_glimmer):
    root = download._seven_root()
    for name in rocm_glimmer.files:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"complete")
    text = download._model_source("glimmer", "native-nvfp4-text")
    download._save_default(root / "model.ptn", text)
    assert main(["pull", "glimmer", "--remove"]) == 0
    assert not any(p.is_file() for p in root.rglob("*")) and not hub.state.exists()


def test_remove_refuses_redirected_export(hub, rocm_glimmer):
    root = download._seven_root()
    other = root.parent / "other"
    other.mkdir(parents=True)
    (other / "model.ptn").write_bytes(b"keep")
    root.symlink_to(other, target_is_directory=True)
    assert main(["pull", "glimmer", "--remove"]) == 1
    assert (other / "model.ptn").read_bytes() == b"keep"


def test_reject_incompatible_gpu_before_download(hub, rocm_glimmer, monkeypatch, capsys):
    monkeypatch.setattr(glimmer, "gpu_architectures", lambda: {"gfx942"})
    assert main(["pull", "glimmer"]) == 1
    assert "gfx942" in capsys.readouterr().err
    hub.fetch.assert_not_called()
    assert not download._seven_root().exists()


def test_mixed_gpu_visibility(monkeypatch):
    monkeypatch.setattr(glimmer, "gpu_architectures", lambda: {"gfx1100", "gfx1030"})
    glimmer.check_seven_gpu(downloading=True)
    with pytest.raises(ValueError, match="ROCR_VISIBLE_DEVICES"):
        glimmer.check_seven_gpu()
    monkeypatch.setattr(glimmer, "gpu_architectures", set)
    glimmer.check_seven_gpu()
