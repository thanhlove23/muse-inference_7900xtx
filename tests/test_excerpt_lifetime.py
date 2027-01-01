"""Exercise actual transcript recording and prompt replay with a fake generator."""

import json

import pytest
from fastapi.testclient import TestClient
from muse_inference import _excerpt
from muse_inference._glimmer_chat import SelectedTemplate, SelectedTemplateChat
from muse_inference._vendor.glimmer import serve
from muse_inference._vendor.glimmer.stream_parser import MuseGlimmerToolReasoningParser
from muse_inference._vendor.glimmer.tool_parsers.atem import AtemToolCallDetector
from muse_inference._vendor.llm_server.protocol import ChatMessage
from muse_inference._vendor.llm_server.server import build_app
from muse_inference.resources import resource_path


class Runtime:
    default_stop_strings = ["<|eot|>", "<|end_of_text|>"]
    healthy = True

    def __init__(self):
        self.calls = []

    async def open(self, session_id):
        pass

    def stop(self):
        pass

    async def generate_stream(self, session_id, prompt, options, stats=None, *, observer=None):
        self.calls.append(prompt)
        stats.completion_tokens = 4
        stats.finish_reason = "stop"
        stats.matched_stop = ""
        # Stand-in for raw generated ids. The client only sends back the visible text.
        stats.generated_token_ids = [173, 44, 913, 501]
        yield " to=user<|message|>OK<|eom|>"


@pytest.fixture
def app(monkeypatch):
    monkeypatch.delenv("MUSE_EXCERPT", raising=False)
    template = SelectedTemplate(
        resource_path("tokenizers/glimmer_1_5"),
        assistant_header=serve._ASSISTANT_HEADER,
        strip_rendered_bos=True,
        append_generation_prompt_after_tool_response=True,
    )
    runtime = Runtime()
    chat = SelectedTemplateChat(
        runtime,
        template,
        "test-model",
        max_context=65536,
        prompt_token_offset=1,
        reasoning_extractor=serve._extract_muse_glimmer_reasoning,
        content_filter_specials=serve._MUSE_GLIMMER_HEADER_SPECIALS,
        tool_detector_cls=AtemToolCallDetector,
        tool_reasoning_parser_factory=MuseGlimmerToolReasoningParser,
    )
    with TestClient(build_app(chat, "test-model")) as client:
        yield client, runtime, chat


def ask(client, messages, stream, sid="chat"):
    resp = client.post(
        "/v1/chat/completions",
        json=dict(
            model="test-model",
            messages=messages,
            stream=stream,
            session_id=sid,
            max_tokens=24,
        ),
    )
    assert resp.status_code == 200, resp.text
    if stream:
        chunks = [json.loads(x[6:]) for x in resp.text.splitlines() if x.startswith("data: {")]
        text = "".join(c["delta"].get("content", "") for x in chunks for c in x["choices"])
    else:
        text = resp.json()["choices"][0]["message"]["content"]
    assert text == "OK"
    return [*messages, dict(role="assistant", content=text), dict(role="user", content="계속")]


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("prior_ids", [False, True])
def test_excerpt_is_one_turn_and_preserves_clean_replay(app, monkeypatch, stream, prior_ids):
    client, runtime, chat = app
    chat._template.excerpts = object()
    messages = [dict(role="user", content="원본")]
    marker = "[일회성 합성 발췌]"

    def insert(template, prompt):
        from muse_inference._vendor.llm_server.session_runtime import PromptInput

        if prompt.text is not None:
            return PromptInput(text=prompt.text.replace("원본 질문", marker + "원본 질문"))
        parts = prompt.segments
        return PromptInput(
            segments=[
                *parts[:-1],
                {"text": parts[-1]["text"].replace("원본 질문", marker + "원본 질문")},
            ]
        )

    with monkeypatch.context() as mp:
        mp.setattr(_excerpt, "with_excerpt", lambda template, prompt: prompt)
        if prior_ids:
            messages = ask(client, messages, not stream)
            assert chat._transcript._turns["chat"][0]["ids"] == [173, 44, 913, 501]
        messages[-1]["content"] = "원본 질문"
        mp.setattr(_excerpt, "with_excerpt", insert)
        messages = ask(client, messages, stream)
        once = runtime.calls[-1]
        assert marker in str(once)
        tail = once.text if once.text is not None else once.segments[-1]["text"]
        start = tail.rindex(_excerpt.USER_HEADER)
        assert once.excerpt_tail_tokens == chat._template.count_tokens(tail[start:])
        assert once.excerpt_tail_tokens > 0
        assert chat._transcript._turns["chat"][int(prior_ids)]["ids"] is None
        mp.setattr(_excerpt, "with_excerpt", lambda template, prompt: prompt)
        ask(client, messages, not stream)
        follow = runtime.calls[-1]
        assert not getattr(follow, "excerpt_tail_tokens", 0)
        assert marker not in str(follow)
        assert "원본 질문" in str(follow) and "OK" in str(follow)
        assert chat._transcript._turns["chat"][int(prior_ids) + 1]["ids"] == [173, 44, 913, 501]
        if prior_ids:
            assert [p["ids"] for p in follow.segments if "ids" in p] == [[173, 44, 913, 501]]
        else:
            assert follow.segments is None
            assert follow.text == chat._template.render([ChatMessage(**m) for m in messages])
    assert _excerpt.active_request.get() is None


@pytest.mark.parametrize(
    "fault", ["changed_history", "missing_header", "invalid_count", "tokenizer_error"]
)
def test_unverified_boundary_keeps_original_prompt(app, monkeypatch, fault):
    from muse_inference._vendor.llm_server.session_runtime import PromptInput

    _, _, chat = app
    header = _excerpt.USER_HEADER
    raw = PromptInput(text="history" + header + "question")
    text = "history" + header + "quote question"
    if fault == "changed_history":
        text = text.replace("history", "other")
    if fault == "missing_header":
        text = text.replace(header, "")
    if fault == "invalid_count":
        monkeypatch.setattr(chat._template, "count_tokens", lambda _: None)
    if fault == "tokenizer_error":

        def fail(_):
            raise ValueError("unavailable")

        monkeypatch.setattr(chat._template, "count_tokens", fail)
    monkeypatch.setattr(_excerpt, "with_excerpt", lambda template, prompt: PromptInput(text=text))
    assert chat._with_images(raw, {}) is raw


@pytest.mark.parametrize("separator", ["\n", "\n\n", "\r\n\r\n", ".\n\n  ", "。\n\t"])
@pytest.mark.parametrize("segmented", [False, True])
def test_inline_document_keeps_its_clean_kv(app, monkeypatch, separator, segmented):
    from muse_inference._vendor.llm_server.session_runtime import PromptInput

    from tokenizers import Tokenizer

    _, _, chat = app
    doc = "기타\n" * 3000 + "서울 배송일 4월 8일"
    question = "서울 배송일은?"
    prefix = _excerpt.USER_HEADER + doc + separator
    tail = question + "<|eot|><|start|>assistant"
    excerpt = "[원문 발췌]\n서울 배송일 4월 8일\n발췌 끝\n\n"
    before = prefix + tail
    after = prefix + excerpt + tail

    def make(text):
        if segmented:
            return PromptInput(segments=[{"ids": [109, 335]}, {"text": text}])
        return PromptInput(text=text)

    monkeypatch.setattr(_excerpt, "with_excerpt", lambda template, prompt: make(after))
    token = _excerpt.active_request.set((_excerpt.Source(doc, question), 65536))
    try:
        once = chat._with_images(make(before), {})
    finally:
        _excerpt.active_request.reset(token)

    tokenizer = Tokenizer.from_file(str(resource_path("tokenizers/glimmer_1_5") / "tokenizer.json"))
    raw = tokenizer.encode(before, add_special_tokens=False)
    enriched = tokenizer.encode(after, add_special_tokens=False)
    keep = len(enriched.ids) - once.excerpt_tail_tokens
    assert 0 < once.excerpt_tail_tokens <= 256
    assert keep >= 8192 and raw.ids[:keep] == enriched.ids[:keep]
    assert all(end <= len(prefix) for _, end in enriched.offsets[:keep])
    assert (
        tokenizer.decode(enriched.ids[keep:], skip_special_tokens=False)
        .lstrip()
        .startswith(excerpt)
    )
    if segmented:
        assert once.segments[0] == {"ids": [109, 335]}


def _follow_source(previous, question="숫자 80426만 그대로 답하세요."):
    return _excerpt.source_for(
        [
            ChatMessage(role="user", content=previous),
            ChatMessage(role="assistant", content="78251"),
            ChatMessage(role="user", content=question),
        ]
    )


@pytest.mark.parametrize(
    "separator,old_question",
    [
        ("\n\n", "서울 운송코드는? 숫자 다섯 자리만 답하세요."),
        ("\r\n\r\n", "서울 운송코드는？ 숫자 다섯 자리만 답하세요."),
        ("\n", "Which shipping code applies to Seoul? Give five digits."),
        ("\n\n", "서울 운송코드 알려줘"),
        ("\n", "서울 운송코드를 숫자 다섯 자리만 답하세요."),
        ("\r\n\r\n", "서울과 부산 운송코드 비교해 주세요!"),
        ("\n\n", "Please show the shipping code for Seoul."),
        ("\n\n", "서울 운송코드는?\n숫자 다섯 자리만 답하세요."),
    ],
)
def test_old_inline_question_is_not_new_evidence(separator, old_question):
    doc = "기타\n" * 3000 + "서울 운송코드 78251\n부산 운송코드 51098"
    previous = doc + separator + old_question
    current = _excerpt.source_for([ChatMessage(role="user", content=previous)])
    assert current.text == doc and current.question == old_question
    assert _follow_source(previous).text == doc
    assert _follow_source(previous, "부산 운송코드는?").text == doc


@pytest.mark.parametrize(
    "payload",
    [
        "기타\n" * 3000 + "서울 운송코드 78251\n부산 운송코드 51098",
        "기타\n" * 3000 + "링크 https://example.org/a?q=b",
        "id,text\n1,first\n2,배송일 확인?",
        "id,text\n1,first\n2,서울 운송코드 알려줘",
        "기타\n" * 3000 + "서울 운송코드 알려줘\n부산 운송코드 51098",
        'id,text\n1,first\n2,"배송일 확인?\n\n서울 운송코드는? 질문입니다."',
        '{"id":1,"note":"first"}\n{"id":2,"note":"배송일 확인? yes"}',
    ],
)
def test_history_keeps_complete_data_and_questions_inside_records(payload):
    assert _follow_source(payload).text == payload


def test_prior_question_after_csv_is_not_a_record():
    doc = "id,city\nAB1,Seoul\nAB2,Busan"
    assert _follow_source(doc + "\n\nWhich city is AB2?").text == doc
