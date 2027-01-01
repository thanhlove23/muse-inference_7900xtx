# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: Apache-2.0

"""Serving adapters for a user-selected HF tokenizer or a Glimmer 1.5 release profile."""

import os
from dataclasses import dataclass

from . import _excerpt
from ._vendor.glimmer.chat_template import MuseGlimmerChatTemplate
from ._vendor.glimmer.framing import token_framing
from ._vendor.glimmer.serve import MuseGlimmerServingChat
from ._vendor.llm_server.errors import APIError
from ._vendor.llm_server.protocol import ChatMessage
from ._vendor.llm_server.serving_chat import ToolContext
from ._vendor.llm_server.session_runtime import PromptInput

_ENGLISH_REASONING = "Think in English."


def _with_english_reasoning(messages: list[ChatMessage]) -> list[ChatMessage]:
    """Keep the instruction in the stable prefix without editing the client's transcript."""
    if not messages or messages[0].role not in ("system", "developer"):
        return [ChatMessage(role="system", content=_ENGLISH_REASONING), *messages]

    first = messages[0]
    content = first.content
    if isinstance(content, list):
        if any(
            part.get("type") in ("text", "input_text", "output_text")
            and _ENGLISH_REASONING in str(part.get("text", ""))
            for part in content
        ):
            return messages
        content = [*content, {"type": "text", "text": "\n\n" + _ENGLISH_REASONING}]
    else:
        if content and _ENGLISH_REASONING in content:
            return messages
        content = f"{content}\n\n{_ENGLISH_REASONING}" if content else _ENGLISH_REASONING
    return [first.model_copy(update={"content": content}), *messages[1:]]


class SelectedTemplate(MuseGlimmerChatTemplate):
    def __init__(self, tokenizer_dir, **kwargs):
        # Explicit None selects the tokenizer's Jinja instead of the legacy default.
        kwargs.setdefault("chat_template", None)
        super().__init__(tokenizer_dir, **kwargs)
        self._english_reasoning = (
            os.getenv("MUSE_NV4_GLOBAL_KV") == "official-v1" and os.getenv("MUSE_EN_THINK_PROMPT") == "1"
        )
        _excerpt.attach(self, tokenizer_dir)

    def _prepare_inputs(self, messages, tools):
        if self._english_reasoning:
            messages = _with_english_reasoning(messages)
        return super()._prepare_inputs(messages, tools)


@dataclass
class _ExcerptPrompt(PromptInput):
    """Private worker metadata, separate from the rendered tokens and client messages."""

    excerpt_tail_tokens: int = 0


class SelectedTemplateChat(MuseGlimmerServingChat):
    def __init__(self, *args, **kwargs):
        from .vram_budget import check_nvfp4_startup_headroom

        # The serving lifespan owns the initialized worker and closes it on refusal.
        check_nvfp4_startup_headroom()
        super().__init__(*args, **kwargs)
        # Only remove redundant string stops confirmed by the worker's token-ID
        # handshake. Explicit request stops and ignore_eos keep their semantics.
        covered = {"<|eot|>", "<|end_of_text|>"}.intersection(self._native_stops or ())
        self._stops = [s for s in self._stops if s not in covered]
        self._content_specials = [s for s in self._content_specials if s not in covered]

    def _framing(self, req):
        return token_framing(not req.ignore_eos and "<|eot|>" in (self._native_stops or ()))

    async def _stream(self, req, *args, **kwargs):
        # The response iterator outlives _create. Never leave a context token
        # active across an outward yield or reset it in a different ASGI task.
        stream = super()._stream(req, *args, **kwargs)
        try:
            while True:
                with self._framing(req):
                    chunk = await anext(stream, None)
                if chunk is None:
                    break
                yield chunk
        finally:
            with self._framing(req):
                await stream.aclose()

    async def _create(self, req, lease, admission, observer=None):
        with self._framing(req):
            return await self._create_with_excerpt(req, lease, admission, observer)

    async def _create_with_excerpt(self, req, lease, admission, observer=None):
        if not getattr(self._template, "excerpts", None):
            return await super()._create(req, lease, admission, observer)
        context = _excerpt.request_context(req, self._max_context, engine=self._template.excerpts)
        token = _excerpt.active_request.set(context)
        try:
            return await super()._create(req, lease, admission, observer)
        finally:
            _excerpt.active_request.reset(token)

    def _with_images(self, prompt, images):
        bound = super()._with_images(prompt, images)
        enriched = bound if images else _excerpt.with_excerpt(self._template, bound)
        if enriched is bound:
            return bound
        # Only the final text segment can change. Tool results and questions
        # about older messages start the temporary suffix at a special token.
        before = bound.text if bound.text is not None else bound.segments[-1]["text"]
        after = enriched.text if enriched.text is not None else enriched.segments[-1]["text"]
        context = _excerpt.active_request.get()
        end = before.rfind(context[0].question) if context else len(before)
        start = before.rfind(_excerpt.USER_HEADER, 0, end)
        if end < 0 or start < 0 or not after.startswith("<|start|>", start) or before[:start] != after[:start]:
            return bound
        if context and before[start + len(_excerpt.USER_HEADER):end].strip():
            # The current message contains the source document itself. Its
            # last line break separates the document from the inserted quote.
            # Glimmer keeps CR/LF separate from the following word. Include
            # any indentation, which can merge with the first inserted token.
            line = before.rfind("\n", start, end) + 1
            if (line <= start or before[line:end].strip() or before[:end] != after[:end]
                    or not after.startswith(_excerpt._HEADER + "\n", end)):
                return bound
            start = line
        try:
            length = self._template.count_tokens(after[start:])
        except (ValueError, RuntimeError, OverflowError, MemoryError):
            return bound
        if not length:
            return bound
        return _ExcerptPrompt(text=enriched.text, segments=enriched.segments, excerpt_tail_tokens=length)

    async def _create_response(self, req, prompt_input, *args, tool_context=None, **kwargs):
        if isinstance(prompt_input, _ExcerptPrompt):
            # The next turn must render the caller's messages. Never splice the
            # generated ids (including hidden reasoning) from an augmented turn.
            # This per-response flag also survives streaming and admission retries.
            if tool_context is None:
                tool_context = ToolContext()
            tool_context.skip_replay = True
        return await super()._create_response(
            req, prompt_input, *args, tool_context=tool_context, **kwargs
        )

    def _normalize_reasoning(self, req):
        reasoning = req.reasoning or {}
        self._validate_reasoning_options(reasoning)
        kwargs = dict(req.chat_template_kwargs or {})
        # Accept OpenAI, OpenRouter, and direct template kwargs without allowing
        # one control to silently override another. No override: keep Jinja's default.
        controls = [v for v in (req.reasoning_effort, reasoning.get("effort"),
                                kwargs.get("reasoning_effort"), kwargs.get("reasoning_strength")) if v is not None]
        if controls:
            effort = controls[0]
            if any(value != effort for value in controls[1:]):
                raise APIError(400, "Conflicting reasoning effort controls", "invalid_request_error", "invalid_value")
            if effort not in ("low", "medium", "high", "xhigh"):
                raise APIError(400, "Expected reasoning effort low, medium, high or xhigh",
                               "invalid_request_error", "invalid_value")
            kwargs["reasoning_effort"] = effort  # Glimmer 1.5
            kwargs["reasoning_strength"] = effort  # external templates using the older keyword
        return req.model_copy(update={"reasoning": None, "reasoning_effort": None, "chat_template_kwargs": kwargs})
