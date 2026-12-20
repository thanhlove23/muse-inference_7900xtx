# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: Apache-2.0

"""Expose the serving adapter's per-turn HUD measurements on timed requests."""

import json
import os
import sys
import time
from contextvars import ContextVar

from starlette.datastructures import Headers, MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from .constants import LEGACY_TIMINGS_HEADER, TIMINGS_HEADER

_request: ContextVar[Scope | None] = ContextVar("muse_inference_timed_request", default=None)


class RequestMetrics:
    """Keep the HUD collector and associate its turn with the requesting client."""

    def __init__(self, metrics, hud_enabled: bool):
        self.metrics = metrics
        self.hud_enabled = hud_enabled
        self.log_turns = os.getenv("MUSE_LOG_TURNS", "1") != "0"

    def begin(self, session_id):
        scope = _request.get()
        if scope is None and not self.hud_enabled and not self.log_turns:
            return None
        turn = self.metrics.begin(session_id)
        if self.log_turns:
            print(
                f"[Muse] {time.strftime('%H:%M:%S')} #{turn.number} start",
                file=sys.stderr,
                flush=True,
            )
        if scope is not None:
            scope["muse_inference.turn"] = turn
        return turn

    def finish(self, turn, state="done"):
        if turn.ended is not None:
            return
        self.metrics.finish(turn, state)
        if not self.log_turns:
            return

        def fmt(value, digits=0):
            return "-" if value is None else f"{value:.{digits}f}"

        ttft = None if turn.first_output is None else 1000 * (turn.first_output - turn.started)
        print(
            f"[Muse] {time.strftime('%H:%M:%S')} #{turn.number} {turn.state}"
            f" prompt={fmt(turn.prompt_tokens)} cached={fmt(turn.reused_tokens)} out={fmt(turn.output_tokens)}"
            f" prefill={fmt(turn.prefill_rate, 1)} tok/s decode={fmt(turn.decode_rate, 1)} tok/s"
            f" TTFT={fmt(ttft)}ms total={turn.ended - turn.started:.2f}s",
            file=sys.stderr,
            flush=True,
        )

    def __getattr__(self, name):
        return getattr(self.metrics, name)


class TimingHeaders:
    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send):
        if scope["type"] != "http" or scope["path"] != "/v1/chat/completions":
            await self.app(scope, receive, send)
            return
        headers = Headers(scope=scope)
        requested = [
            name for name in (TIMINGS_HEADER, LEGACY_TIMINGS_HEADER) if headers.get(name) == "1"
        ]
        if not requested:
            await self.app(scope, receive, send)
            return

        async def send_with_timings(message: Message):
            if message["type"] == "http.response.start" and message["status"] == 200:
                turn = scope.get("muse_inference.turn")
                # Non-streaming completions finish before their response headers are sent.
                if turn is not None and turn.ended is not None:
                    ttft = (
                        None
                        if turn.first_output is None
                        else (turn.first_output - turn.started) * 1000
                    )
                    values = {
                        "ttft_ms": ttft,
                        "prefill_tok_s": turn.prefill_rate,
                        "decode_tok_s": turn.decode_rate,
                    }
                    timing = json.dumps(
                        {key: value for key, value in values.items() if value is not None}
                    )
                    response = MutableHeaders(scope=message)
                    for name in requested:
                        response[name] = timing
            await send(message)

        token = _request.set(scope)
        try:
            await self.app(scope, receive, send_with_timings)
        finally:
            _request.reset(token)
