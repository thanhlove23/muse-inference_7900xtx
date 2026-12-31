"""Bounded, extractive prompt augmentation for long, plain-text Glimmer turns."""

import ctypes
import hashlib
import logging
import os
import re
from array import array
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path

_LOG = logging.getLogger(__name__)
_THRESHOLD = 32768
_LIMIT = 262144
_WORD = re.compile(r"[\w]+(?:[=:.@-][\w]+)*")
_HEADER = "[원문 발췌]"
_FOOTER = "발췌 끝"
# The vendor builds image bindings and exact replay segments before checking
# context length. Only the plain-text case is eligible for an added quotation.
active_request = ContextVar("muse_excerpt_request", default=None)


@dataclass(frozen=True)
class Source:
    text: str
    question: str


def _long(text):
    return len(text) > _THRESHOLD // 4 and len(text.encode("utf-8")) >= _THRESHOLD


def _plain_turns(messages):
    """Match the Glimmer renderer's text concatenation without editing the transcript."""
    turns = []
    for message in messages:
        if (message.role == "tool" or getattr(message, "tool_calls", None)
                or getattr(message, "tool_call_id", None) is not None):
            return None
        content = message.content
        if isinstance(content, list):
            if not content or not all(
                isinstance(part, dict) and part.keys() == {"type", "text"}
                and part["type"] == "text" and isinstance(part["text"], str)
                for part in content
            ):
                return None
            content = "".join(part["text"] for part in content)
        if not isinstance(content, str):
            return None
        turns.append((message.role, content))
    return turns


def source_for(messages):
    """Use only a user-supplied document. Never quote system, assistant or tool output."""
    if not messages or messages[-1].role != "user":
        return None
    turns = _plain_turns(messages)
    if not turns:
        return None
    last = turns[-1][1].strip()
    if not last or _HEADER in last or _FOOTER in last or "<|" in last:
        return None
    if _long(last):
        # Prefer a blank-line separator. Also accept a final question on its own line.
        for sep in ("\r\n\r\n", "\n\n", "\n"):
            text, found, question = last.rpartition(sep)
            if not found or not 0 < len(question.strip()) <= 2048:
                continue
            if sep == "\n" and _WORD.fullmatch(question.strip()) and "=" in question:
                before, gap, sentence = text.rpartition("\n")
                if gap and sentence.strip() and "=" not in sentence and len(sentence) < 512:
                    text, question = before, sentence + sep + question
            if _long(text):
                return Source(text.rstrip(), question.strip())
    elif len(last) <= 2048:
        for role, content in reversed(turns[:-1]):
            if role == "user" and _long(content):
                if _HEADER in content or "<|" in content:
                    return None
                return Source(content.strip(), last)
    return None


def _terms(text):
    return {s.casefold() for s in _WORD.findall(text) if len(s) > 1}


def choose_lines(lines, question, count):
    """Select at most three complete original lines, covering distinct query terms."""
    remaining = _terms(question)
    rows = {s: _terms(s) for s in lines if s.strip() and len(s) <= 1024 and "<|" not in s
            and _HEADER not in s and _FOOTER not in s}
    result = []
    while remaining and len(result) < 3 and rows:
        best = max(rows, key=lambda s: len(rows[s] & remaining))
        terms = rows.pop(best)
        if not terms & remaining:
            break
        if count(best) <= 48:
            result.append(best)
            remaining -= terms
    return result


def _lines(text, offsets, starts, lo, hi):
    for pos in starts:
        # The model prepends BOS, which was stripped by the server renderer.
        left, right = max(0, pos - 1 - 32), min(len(offsets), pos - 1 + 160)
        if left >= right:
            continue
        start, end = offsets[left][0], offsets[right - 1][1]
        if end <= lo or start >= hi:
            continue
        a = text.rfind("\n", max(lo, start - 256), min(hi, start))
        b = text.find("\n", max(lo, end), min(hi, end + 256))
        if a < lo:
            if start - lo > 256:
                continue
            a = lo - 1
        if b < lo and hi - end <= 256:
            b = hi
        if b < lo or b > hi:
            continue
        yield from text[a + 1:b].splitlines()


class Excerpts:
    """One prefix index per template. Cache token IDs and offsets, never a prior answer."""

    def __init__(self, tokenizer_dir, library=None):
        from tokenizers import Tokenizer

        self.tokenizer = Tokenizer.from_file(str(Path(tokenizer_dir) / "tokenizer.json"))
        if self.tokenizer.token_to_id("<|begin_of_text|>") != 200000 or self.tokenizer.get_vocab_size() != 202048:
            raise ValueError("Long-context excerpts require the bundled Glimmer 1.5 tokenizer")
        path = library or Path(__file__).parent / "_native/libmuse_excerpt.so"
        rank = ctypes.CDLL(str(path)).muse_rank_excerpt
        rank.argtypes = [ctypes.POINTER(ctypes.c_int64), ctypes.c_int, ctypes.c_int,
                         ctypes.POINTER(ctypes.c_int32), ctypes.c_int]
        rank.restype = ctypes.c_int
        self._rank = rank
        self._index = None

    def _encode(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False)

    def _prefix(self, text):
        key = hashlib.sha256(text.encode("utf-8")).digest()
        saved = self._index
        if saved is not None and key == saved[0]:
            return saved[1], saved[2]
        encoded = self._encode(text)
        if not _THRESHOLD < len(encoded.ids) < _LIMIT:
            return None, None
        values = array("q", [200000])
        values.extend(encoded.ids)
        offsets = encoded.offsets
        self._index = key, values, offsets
        return values, offsets

    def add(self, prompt, source, budget):
        if source is None or budget <= _THRESHOLD:
            return prompt
        question = source.question
        at = prompt.rfind(question)
        if at < 0 or len(prompt) - at > 4096:
            return prompt
        start = prompt.rfind(source.text, 0, at)
        if start < 0:
            return prompt
        end = start + len(source.text)
        tail = prompt[at:]
        query = self._encode(tail).ids
        if not 1 <= len(query) <= 256:
            return prompt
        prefix, offsets = self._prefix(prompt[:at])
        if prefix is None:
            return prompt
        ids = prefix + array("q", query)
        if len(ids) > min(budget, _LIMIT) - 256:
            return prompt
        starts = (ctypes.c_int32 * 16)()
        size = self._rank((ctypes.c_int64 * len(ids)).from_buffer(ids), len(ids), len(query), starts, 16)
        if size <= 0 or size > 16:
            return prompt
        rows = choose_lines(_lines(prompt, offsets, starts[:size], start, end), question,
                            lambda row: len(self._encode(row).ids))
        if not rows:
            return prompt
        insert = "\n".join([_HEADER, *rows, _FOOTER]) + "\n\n"
        if len(self._encode(insert + tail).ids) > 256:
            return prompt
        # Do not change the transcript, move the question, or remove original document tokens.
        return prompt[:at] + insert + tail


def attach(template, tokenizer_dir):
    if os.getenv("MUSE_EXCERPT") == "1" and Path(tokenizer_dir).name == "glimmer_1_5":
        template.excerpts = Excerpts(tokenizer_dir)


def request_context(req, limit):
    # Pi advertises its tools on every request, even in a plain text chat.
    # Actual calls and results anywhere in the supplied history are excluded above.
    if not limit or getattr(req, "response_format", None) or not req.messages:
        return None
    if getattr(req, "tool_choice", None) not in (None, "auto", "none"):
        return None
    source = source_for(req.messages)
    if source is None:
        return None
    return source, limit - max(req.resolved_max_tokens(), 0)


def with_excerpt(template, prompt):
    context = active_request.get()
    engine = getattr(template, "excerpts", None)
    if not context or not engine or prompt.text is None:
        return prompt
    try:
        text = engine.add(prompt.text, *context)
    except (ValueError, RuntimeError, OverflowError, MemoryError):
        _LOG.warning("Excerpt unavailable. Keeping the original prompt.")
        return prompt
    if text is prompt.text:
        return prompt
    return type(prompt)(text=text)
