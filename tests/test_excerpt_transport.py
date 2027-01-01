"""Check the session-to-worker boundary on both sides of an augmented turn."""

import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace

from muse_inference._glimmer_chat import _ExcerptPrompt
from muse_inference._vendor.llm_server.multiplexed_worker_client import MultiplexedWorkerClient
from muse_inference._vendor.llm_server.session_runtime import (
    GenerationOptions,
    GenStats,
    PromptInput,
    SessionRuntime,
)


def test_only_augmented_requests_carry_the_cache_boundary():
    sent = []

    def submit(request, request_id):
        sent.append(request)
        return SimpleNamespace()

    client = SimpleNamespace(_ensure_usable=lambda: None, _submit=submit)

    @asynccontextmanager
    async def operation(session_id):
        yield None

    @asynccontextmanager
    async def generate(prompt, request, generation, operation, request_id):
        MultiplexedWorkerClient.generate(client, prompt.text, request)

        async def stream():
            yield "ok"

        yield stream()

    runtime = SimpleNamespace(
        _worker=client, _native=True, _operation=operation,
        _ensure_healthy=lambda: None, _native_generation=generate,
    )

    async def send(prompt):
        chunks = SessionRuntime._generate_stream(
            runtime, "chat", prompt, GenerationOptions(8), SimpleNamespace(stats=GenStats())
        )
        assert [part async for part in chunks] == ["ok"]

    asyncio.run(send(_ExcerptPrompt(text="quoted", excerpt_tail_tokens=12)))
    asyncio.run(send(_ExcerptPrompt(segments=[{"text": "quote"}], excerpt_tail_tokens=8)))
    asyncio.run(send(PromptInput(text="next")))
    assert [request.get("excerpt_tail_tokens") for request in sent] == [12, 8, None]
    assert sent[1]["prompt_segments"] == [{"text": "quote"}]
    assert sent[2]["prompt"] == "next"
