# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: Apache-2.0

"""Check rendered Glimmer 1.5 inputs in both Seven server modes, without a GPU."""

import os

import pytest
from muse_inference import glimmer
from muse_inference._glimmer_chat import SelectedTemplate
from muse_inference._vendor.llm_server.protocol import ChatMessage
from muse_inference.resources import resource_path

DIRECTIVE = "Always think concisely in English before answering in the user's language."


@pytest.fixture(params=["dense", "dosa"])
def seven(request, tmp_path, monkeypatch):
    monkeypatch.setattr(glimmer, "is_seven_model", lambda _: True)
    monkeypatch.delenv("MUSE_EN_THINK_PROMPT", raising=False)
    monkeypatch.delenv("MUSE_EN_THINK_PROMPT_TEXT", raising=False)
    return glimmer.serving_environment(tmp_path / "model.ptn", request.param)


def template(monkeypatch):
    # A short request needs no native excerpt library in the source checkout.
    with monkeypatch.context() as patch:
        patch.setenv("MUSE_EXCERPT", "0")
        return SelectedTemplate(resource_path("tokenizers/glimmer_1_5"))


def test_default_matches_explicit_benchmark_directive(seven, monkeypatch):
    user = ChatMessage(role="user", content="한국어로 한 문장만 답해 줘.")
    system = ChatMessage(role="system", content=DIRECTIVE)
    with seven:
        renderer = template(monkeypatch)
        implicit = renderer.render([user], template_kwargs={"reasoning_effort": "low"})
        explicit = renderer.render([system, user], template_kwargs={"reasoning_effort": "low"})
        assert implicit == explicit
        assert implicit.count(DIRECTIVE) == 1
        assert implicit.index(DIRECTIVE) < implicit.index("<|start|>user")
        assert "Reasoning strength: 8." in implicit and user.content in implicit


def test_existing_instructions_and_history_are_preserved(seven, monkeypatch):
    with seven:
        renderer = template(monkeypatch)
        for role, content in (("system", "Keep units."), ("developer", [{"type": "text", "text": "Keep units."}])):
            messages = [
                ChatMessage(role=role, content=content),
                ChatMessage(role="user", content="Convert 3 km to metres."),
                ChatMessage(role="assistant", content="3000 m"),
                ChatMessage(role="user", content="두 배는?"),
            ]
            before = [m.model_dump() for m in messages]
            prompt = renderer.render(messages)
            assert "Keep units.\n\n" + DIRECTIVE in prompt
            assert prompt.count(DIRECTIVE) == 1
            assert "3000 m" in prompt and "두 배는?" in prompt
            assert renderer.render(messages) == prompt
            assert [m.model_dump() for m in messages] == before


def test_duplicate_text_block_is_not_appended(seven, monkeypatch):
    with seven:
        renderer = template(monkeypatch)
        system = ChatMessage(role="system", content=[{"type": "input_text", "text": DIRECTIVE}])
        assert renderer.render([system, ChatMessage(role="user", content="Hello")]).count(DIRECTIVE) == 1


def test_opt_out_restores_unmodified_prompt(seven, monkeypatch):
    monkeypatch.setenv("MUSE_EN_THINK_PROMPT", "0")
    with seven:
        assert os.environ["MUSE_EN_THINK_PROMPT"] == "0"
        assert DIRECTIVE not in template(monkeypatch).render([ChatMessage(role="user", content="Hello")])
    assert os.environ["MUSE_EN_THINK_PROMPT"] == "0"


def test_unprofiled_template_preserves_original_prompt(monkeypatch):
    monkeypatch.delenv("MUSE_NV4_GLOBAL_KV", raising=False)
    monkeypatch.setenv("MUSE_EN_THINK_PROMPT", "1")
    assert DIRECTIVE not in template(monkeypatch).render([ChatMessage(role="user", content="Hello")])
