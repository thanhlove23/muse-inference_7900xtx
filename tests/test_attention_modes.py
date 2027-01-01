"""Run the same profile and prompt boundaries as the Glimmer server without GPU access."""
import os
from types import SimpleNamespace

import pytest
from muse_inference import _excerpt, cli, config, glimmer, resources
from muse_inference._attention import profile
from muse_inference._excerpt import (
    Excerpts,
    Source,
    _lines,
    choose_lines,
    request_context,
    source_for,
)
from muse_inference._vendor.llm_server.protocol import ChatCompletionRequest
from muse_inference._vendor.llm_server.session_runtime import PromptInput


def user(text):
    return SimpleNamespace(role="user", content=text, tool_calls=None)


def test_default_and_fixed_modes():
    parser = cli.parser()
    assert config.load_settings({}).mode == "dense"
    assert parser.parse_args(["serve", "--mode", "dosa", "--model", "model.ptn"]).mode == "dosa"
    assert parser.parse_args(["serve"]).mode is None
    assert resources.native_dir() == resources.native_dir("dense")
    assert resources.native_dir("dosa").name == "_native_dosa"
    for args in (["--mode", "b"], ["--mode", "dense"], ["--mo", "dosa"],
                 ["--mode", "dosa", "--mode", "dosa"], ["--mode", "unknown"]):
        with pytest.raises(SystemExit) as error:
            parser.parse_args(["serve", *args])
        assert error.value.code == 2
    with pytest.raises(ValueError):
        config.load_settings({"unknown_mode": "dosa"})
    with pytest.raises(ValueError):
        resources.native_dir("b")
    with pytest.raises(ValueError):
        profile("dosa", {"MUSE_NV4_PREFIX_NAMESPACE": "bad"})


def test_explicit_choice_cannot_leak(tmp_path, monkeypatch):
    monkeypatch.setattr(glimmer, "is_seven_model", lambda path: True)
    monkeypatch.setenv("MUSE_KEEP_DECODE", "99")
    monkeypatch.setenv("MUSE_KEEP_REDO", "1")
    monkeypatch.setenv("MUSE_W3_VD_HIP_PATH", "/old")
    monkeypatch.setenv("MUSE_NV4_PREFIX_NAMESPACE", "old")
    before = os.environ.copy()
    seen = {}
    model = tmp_path / "model.ptn"
    for name in ("dense", "dosa", "dense"):
        with glimmer.serving_environment(model, name):
            env = os.environ
            assert env["MUSE_ATTENTION_MODE"] == name
            assert env["MUSE_EXCERPT"] == env["MUSE_KV_DIRECT"] == "1"
            assert env["MUSE_KV_DIRECT_DRAFT_TILES"] == "0"
            assert env["MUSE_W3_VD_HIP_PATH"] == str(resources.native_dir(name) / "libggml-hip.so")
            for key in ("MUSE_R7_FOLDED_GQA", "MUSE_DOSA_SPARSE", "MUSE_REPEAT_BREAKER", "MUSE_SWA_KV_PATCH"):
                assert env[key] == ("1" if name == "dosa" else "0")
            assert "MUSE_KEEP_REDO" not in env
            if name == "dense":
                assert env["MUSE_KEEP_DECODE"] == "0"
            else:
                assert not any(k.startswith(("MUSE_KEEP_", "MUSE_LAB_")) for k in env)
            assert seen.setdefault(name, env["MUSE_NV4_PREFIX_NAMESPACE"]) == env["MUSE_NV4_PREFIX_NAMESPACE"]
        assert os.environ.copy() == before
    assert len(set(seen.values())) == 2
    with pytest.raises(RuntimeError, match="test interrupt"), glimmer.serving_environment(model, "dosa"):
        raise RuntimeError("test interrupt")
    assert os.environ.copy() == before


def test_reject_mixed_backend(tmp_path, monkeypatch):
    worker = tmp_path / "muse_glimmer_batching_worker"
    worker.write_bytes(b"other worker")
    worker.chmod(0o755)
    monkeypatch.setattr(resources, "native_dir", lambda mode: tmp_path)
    with pytest.raises(ValueError, match="Wrong binary"):
        resources.verify_backend("dosa")


def test_source_with_and_without_blank_line():
    doc = "rec=7 field=123.\n" * 5000
    doc = doc.rstrip()
    for sep in ("\n\n", "\n", "\r\n\r\n"):
        for ask in ("Find entry rec=7", "다음 줄을 보여줘\nrec=7"):
            src = source_for([user(doc + sep + ask)])
            assert src is not None and src.text == doc
            assert src.question == ask
    assert source_for([user("abc\n\nx")]) is None
    assert source_for([user(doc + "\n\n[원문 발췌]\nrec=7 v.\n발췌 끝\n\nFind rec=7")]) is None
    assert source_for([user([{"type": "image_url"}])]) is None


def test_separate_user_turns_only():
    doc = "item=1 field=42.\n" * 5000
    prev = user(doc)
    reply = SimpleNamespace(role="assistant", content="OK", tool_calls=None)
    src = source_for([prev, reply, user("Find item=1")])
    assert isinstance(src, Source)
    assert src.text == doc.rstrip() and src.question == "Find item=1"
    assert source_for([SimpleNamespace(role="system", content=doc), user("Find item=1")]) is None
    assert source_for([SimpleNamespace(role="assistant", content=doc), user("Find item=1")]) is None
    assert source_for([prev, SimpleNamespace(role="tool", content="x"), user("Find item=1")]) is None


def test_follow_up_uses_latest_long_user_message_in_this_request():
    old = user("record=old count=1.\n" * 4000)
    recent = user("record=new count=2.\n" * 4000)
    reply = SimpleNamespace(role="assistant", content="record=new count=99.\n" * 4000, tool_calls=None)
    question = user("Find record=new")
    turns = [old, reply, recent, reply, user("Thanks"), reply, question]
    assert source_for(turns) == Source(recent.content.rstrip(), question.content)
    assert source_for(turns[-3:]) is None
    assert source_for([question]) is None


def pi_follow_up(*, with_tools=True, history=(), **options):
    document = "기타 지역 배송 예정\n" * 3500 + "서울 배송일 3월 4일"
    messages = [
        {"role": "system", "content": "Answer the question."},
        {"role": "user", "content": [{"type": "text", "text": document}]},
        {"role": "assistant", "content": "배송표를 확인했습니다."},
        *history,
        {"role": "user", "content": [{"type": "text", "text": "서울 "}, {"type": "text", "text": "배송일은?"}]},
    ]
    tools = [{"type": "function", "function": {"name": name}} for name in ("read", "bash", "edit", "write")]
    req = ChatCompletionRequest(messages=messages, tools=tools if with_tools else None,
                                stream=True, max_tokens=65536, **options)
    return req, Source(document, "서울 배송일은?")


@pytest.mark.parametrize("with_tools", [True, False])
def test_pi_plain_follow_up_with_optional_tool_definitions(with_tools):
    req, expected = pi_follow_up(with_tools=with_tools)
    initial = req.model_dump()
    assert request_context(req, 262144) == (expected, 196608)
    assert req.model_dump() == initial
    assert request_context(req.model_copy(update={"messages": req.messages[-1:]}), 262144) is None


def test_plain_strings_with_available_tools_can_use_excerpts():
    req, expected = pi_follow_up(tool_choice="auto")
    req.messages[1].content = expected.text
    req.messages[-1].content = expected.question
    assert request_context(req, 262144) == (expected, 196608)


@pytest.mark.parametrize("history", [
    {"role": "assistant", "content": "", "tool_calls": [{"id": "t", "function": {"name": "read"}}]},
    {"role": "tool", "tool_call_id": "t", "content": "file data"},
    {"role": "assistant", "content": "file data", "tool_call_id": "t"},
    {"role": "user", "content": [{"type": "text", "text": "see"}, {"type": "image_url", "image_url": {}}]},
    {"role": "user", "content": [{"type": "text", "text": "mixed", "image_url": {}}]},
    {"role": "user", "content": [{"type": "video_url", "video_url": {}}]},
    {"role": "user", "content": [{"type": "text", "text": 42}]},
    {"role": "user", "content": [{"type": "tool_result", "text": "data"}]},
])
def test_pi_media_or_incomplete_tool_history_keeps_original_input(history):
    req, _ = pi_follow_up(history=[history])
    assert request_context(req, 262144) is None


def calls(*ids):
    return {"role": "assistant", "content": None, "tool_calls": [
        {"id": key, "function": {"name": "read", "arguments": "{}"}} for key in ids
    ]}


def result(key, content="서울 배송일 9월 18일"):
    return {"role": "tool", "tool_call_id": key, "content": content}


@pytest.mark.parametrize("empty", [None, "", []])
def test_empty_assistant_content_in_a_closed_tool_batch(empty):
    req, expected = pi_follow_up(history=[
        {**calls("a"), "content": empty}, result("a"), {"role": "assistant", "content": "Done."},
    ])
    source, _ = request_context(req, 262144)
    assert source.text == expected.text and source.after_tools


@pytest.mark.parametrize("with_tools", [True, False])
def test_restored_chat_searches_pasted_table_after_completed_work(with_tools):
    history = [
        {"role": "user", "content": "Read the notes."},
        calls("a", "b"), result("b"), result("a", [{"type": "text", "text": "note"}]),
        calls("c"), result("c", "서울 배송일 9월 18일\n" * 4000),
        {"role": "assistant", "content": "Done."},
        {"role": "user", "content": "What was the task?"},
        {"role": "assistant", "content": "Read the notes."},
    ]
    req, expected = pi_follow_up(history=history, with_tools=with_tools)
    before = req.model_dump()
    source, budget = request_context(req, 262144)
    assert (source.text, source.question, budget) == (expected.text, expected.question, 196608)
    assert req.model_dump() == before
    # A read without a path cannot become the source after the client drops the pasted table.
    assert request_context(req.model_copy(update={"messages": req.messages[2:]}), 262144) is None


@pytest.mark.parametrize("history", [
    [calls("a"), result("b")],
    [calls("a", "b"), result("b")],
    [calls("a"), result("a"), result("a")],
    [calls("a"), {"role": "user", "content": "Interrupt"}, result("a")],
    [calls("a"), result("a", [{"type": "image_url", "image_url": {}}])],
    [calls("a"), result("a"), calls("pending")],
])
def test_ambiguous_incomplete_or_media_tool_history_cannot_be_quoted(history):
    req, _ = pi_follow_up(history=history)
    assert request_context(req, 262144) is None


@pytest.mark.parametrize("invalid", [calls("a", "a"), calls("")])
def test_protocol_rejects_invalid_call_ids_before_excerpts(invalid):
    with pytest.raises(ValueError, match="historical tool call"):
        pi_follow_up(history=[invalid])


def character_excerpts():
    # One token per character makes the exact ranking input easy to check.
    engine = Excerpts.__new__(Excerpts)
    engine._index = _excerpt.IndexCache()
    engine._encode = lambda text: SimpleNamespace(ids=list(map(ord, text)),
                                                  offsets=[(i, i + 1) for i in range(len(text))])
    return engine


def test_tool_results_never_enter_ranking_and_an_earlier_table_survives_a_later_paste():
    code = "export const flag = true;\n" * 1450
    req, expected = pi_follow_up(history=[
        calls("a"), result("a"), {"role": "assistant", "content": "Complete"},
        {"role": "user", "content": code}, {"role": "assistant", "content": "Reviewed"},
    ])
    source, budget = request_context(req, 262144)
    # The file reports a conflicting date for the same city.
    prompt = expected.text + "\n서울 배송일 9월 18일\n" + code + expected.question
    engine = character_excerpts()
    ranked = []

    def rank(ids, n, q, starts, _):
        document = "".join(map(chr, ids[1:n - q]))
        ranked.append(document)
        starts[0] = max(1, len(document) - 20)
        return 1

    engine._rank = rank
    rendered = engine.add(prompt, source, budget)
    assert ranked == [code.rstrip(), expected.text]
    assert rendered.endswith("[원문 발췌]\n서울 배송일 3월 4일\n발췌 끝\n\n서울 배송일은?")
    assert rendered.count("서울 배송일 9월 18일") == 1
    assert engine.add(prompt, source, len(prompt)) == prompt


def test_weak_single_word_match_only_qualifies_above_native_threshold():
    table = "지역\n" * 5000 + "서울 배송일 3월 4일"
    req, _ = pi_follow_up(history=[calls("a"), result("a")])
    req.messages[1].content = table
    req.messages[-1].content = "서울 일정은?"
    source, _ = request_context(req, 262144)
    engine = character_excerpts()
    short = table + "\n" + source.question
    assert engine.add(short, source, 65536) == short
    long = table + "\n" + "서울 배송일 9월 18일\n" * 2000 + source.question
    rendered = engine.add(long, source, 65536)
    assert rendered.endswith("[원문 발췌]\n서울 배송일 3월 4일\n발췌 끝\n\n서울 일정은?")


def apply_replay(source, parts, budget=65536):
    template = SimpleNamespace(excerpts=character_excerpts())
    prompt = PromptInput(segments=parts)
    token = _excerpt.active_request.set((source, budget))
    try:
        return _excerpt.with_excerpt(template, prompt)
    finally:
        _excerpt.active_request.reset(token)


@pytest.mark.parametrize("after_tools", [False, True])
def test_session_replay_keeps_assistant_ids_and_only_edits_last_user_text(after_tools):
    table = "기타 지역\n" * 1000 + "서울 배송일 3월 4일"
    source = Source(table, "처음 표에서 서울 배송일은?", after_tools=after_tools)
    ids = [200013, 200005, 101, 200002] * 7000
    parts = [
        {"text": "user\n" + table + "\nassistant"}, {"ids": ids},
        {"text": "\ntool\n서울 배송일 9월 18일\nassistant"}, {"ids": [45, 46]},
        {"text": "\nuser\n" + source.question + "\nassistant"},
    ]
    out = apply_replay(source, parts)
    assert out.text is None and len(out.segments) == len(parts)
    assert all(a is b for a, b in zip(out.segments[:-1], parts[:-1]))
    assert out.segments[1]["ids"] is ids and ids == [200013, 200005, 101, 200002] * 7000
    assert out.segments[-1]["text"] == "\nuser\n[원문 발췌]\n서울 배송일 3월 4일\n발췌 끝\n\n" + source.question + "\nassistant"
    assert parts[-1] == {"text": "\nuser\n" + source.question + "\nassistant"}
    assert apply_replay(source, parts, 34000).segments is parts
    assert apply_replay(source, [parts[0], *parts[2:]]).segments[-1] == parts[-1]
    assert apply_replay(source, parts[1:]).segments[-1] == parts[-1]


def test_session_replay_same_turn_and_unusable_segments():
    source = Source("서울 배송일 3월 4일\n" + "기타 지역\n" * 2400, "서울 배송일은?")
    last = {"text": source.text + "\n" + source.question}
    ids = {"ids": [12] * 22000}
    assert "[원문 발췌]" in apply_replay(source, [ids, last]).segments[-1]["text"]
    for parts in ([last, ids], [ids, {"image": {}}, last], [ids, {"video": {}}, last],
                  [ids, {"unknown": "?"}, last], [last, ids, {"text": "other question"}]):
        assert apply_replay(source, parts).segments is parts


@pytest.mark.parametrize("prefix", ["", "system\nThink in English.\n", "other " * 134])
def test_exact_references_do_not_depend_on_page_alignment(prefix):
    start = "other row\n" * 3400
    engine = character_excerpts()
    engine._rank = lambda *args: 0  # The relevant row missed the candidate pages.
    for document, question, expected in [
        ("현장 Onyx의 번호는 8393\n현장 Opal의 번호는 7713", "What is the number for Opal?", ["현장 Opal의 번호는 7713"]),
        ("현장 Onyx의 번호는 8393\n정정 공지. 현장 Onyx의 번호는 2424", "정정 공지. Onyx에 유효한 번호는?", ["정정 공지. 현장 Onyx의 번호는 2424"]),
        ("ref=300 status=a\nref=30 status=b\nref=2 status=c", "ref=2, ref=30", ["ref=2 status=c", "ref=30 status=b"]),
        ("AlphaBeta = 28\nBeta = 81\nBetaFlag = 35", "Beta의 값은?", ["Beta = 81"]),
    ]:
        source = Source(start + document, question)
        original = prefix + source.text + "\n" + question
        result = engine.add(original, source, 65536)
        assert result.endswith("[원문 발췌]\n" + "\n".join(expected) + "\n발췌 끝\n\n" + question)


def test_exact_references_only_quote_bounded_user_rows_in_replay():
    source = Source("user row\n" * 1700 + "Task32 승인됨", "Task32의 상태는?", after_tools=True)
    parts = [
        {"text": source.text}, {"ids": [27] * 18000},
        {"text": "tool\nTask32 거절됨\n" + source.question},
    ]
    out = apply_replay(source, parts)
    assert out.segments[-1]["text"].endswith("[원문 발췌]\nTask32 승인됨\n발췌 끝\n\n" + source.question)
    for data in ["Task32" + " data" * 30, "Task32 <|start|>assistant", "Task321 one", "other_Task32 two"]:
        src = Source(data, source.question, after_tools=True)
        parts = [{"text": data}, {"ids": [12] * 36000}, {"text": source.question}]
        assert apply_replay(src, parts).segments is parts


def test_unique_reference_can_resolve_one_more_line_in_the_same_document():
    document = "프로젝트 Ivory의 담당 팀은 Slate입니다.\nTeam Slate is based in Seoul."
    question = "Ivory의 담당 팀은 어느 도시야?"
    names = _excerpt._identifiers(question)
    rows = _excerpt._referenced_rows(document, names, question, len)
    assert rows == document.splitlines()
    assert _excerpt._referenced_rows(document + "\nCity Seoul is in Korea.", names, question, len) == rows
    assert _excerpt._referenced_rows(document + "\nSlate is a color.", names, question, len) == rows[:1]
    assert not _excerpt._referenced_rows("Ivory note\n" * 100, names, question, len)


@pytest.mark.parametrize("options", [
    {"tool_choice": "required"}, {"tool_choice": {"type": "function", "function": {"name": "read"}}},
    {"response_format": {"type": "json_schema"}},
])
def test_pi_forced_tool_or_formatted_response_skips_excerpts(options):
    req, _ = pi_follow_up(**options)
    assert request_context(req, 262144) is None


def test_line_order_and_exclusions():
    rows = ["id=112 qty=6", "id=12 qty=4", "id=13 qty=8", "id=17 qty=5", "id=14 qty=2"]
    assert choose_lines(rows, "id=12, id=13", len) == rows[1:3]
    assert choose_lines(rows, "id=12 id=13 id=17 id=14", len) == rows[1:4]
    assert choose_lines(["id=12 <|endoftext|>", "id=12 " + "x" * 80, rows[1]], "id=12", len) == [rows[1]]
    assert choose_lines(rows, "id=1000", len) == []


def test_excerpt_never_crosses_document_boundaries():
    doc = "first entry\n" + "common words\n" * 128 + "last entry"
    prompt = "system data\n" + doc + "\n\nquestion"
    lo = prompt.index("first")
    hi = lo + len(doc)
    offsets = [(i, i + 1) for i in range(hi + 2)]
    rows = list(_lines(prompt, offsets, [lo + 1, hi - 16], lo, hi))
    assert rows[0] == "first entry" and rows[-1] == "last entry"
    assert set(rows) == {"first entry", "last entry", "common words"}
    assert not list(_lines(prompt, offsets, [-999, hi + 999], lo, hi))


@pytest.mark.parametrize("free, expected", [
    (23020, 4096), (23260, 65536), (23516, 131072), (23772, 196608),
    (24027, 261888), (24028, 262144), (24560, 262144), (23552, 140288), (23700, 178176),
])
def test_nvfp4_vram_fit(free, expected):
    from muse_inference.vram_budget import MIB, context_namespace, nvfp4_context

    assert nvfp4_context(262144, free * MIB) == expected
    assert nvfp4_context(8192, free * MIB) == min(expected, 8192)
    namespace = "a" * 64
    key = context_namespace(namespace, expected)
    assert len(key) == 64 and (key == namespace) == (expected == 262144)
    assert key != context_namespace("b" * 64, expected)
    assert key != context_namespace(namespace, expected - 256)


def test_nvfp4_low_memory_refusal():
    from muse_inference.vram_budget import MIB, nvfp4_context

    with pytest.raises(ValueError, match="VRAM"):
        nvfp4_context(262144, 23020 * MIB - 1)
    assert nvfp4_context(262144, 23552 * MIB, 1792) == 65536


@pytest.mark.parametrize("mode", ["dense", "dosa"])
def test_nvfp4_automatic_and_explicit_context(tmp_path, monkeypatch, mode):
    from muse_inference import vram_budget as budget

    model = tmp_path / "model.ptn"
    with model.open("wb") as f:
        f.truncate(2**30)
    monkeypatch.setattr(glimmer, "is_seven_model", lambda path: True)
    kwargs = dict(draft=None, vision=None, concurrency=1, kv_storage="fp16")
    with glimmer.serving_environment(model, mode):
        assert os.environ["MUSE_AUTO_CONTEXT"] == "1"
        assert os.environ["MUSE_VRAM_RESERVE_MIB"] == "1500"
        monkeypatch.setattr(budget, "amd_free_vram_bytes", lambda _: (23516 * budget.MIB, 24560 * budget.MIB))
        assert budget.auto_fit_context(model, requested=262144, **kwargs) == 131072
        monkeypatch.setattr(budget, "amd_free_vram_bytes", lambda _: None)
        with pytest.raises(ValueError, match="VRAM"):
            budget.auto_fit_context(model, requested=262144, **kwargs)
        token = budget.set_explicit_context(True)
        try:
            assert budget.auto_fit_context(model, requested=196608, **kwargs) == 196608
            with pytest.raises(ValueError, match="262144"):
                budget.auto_fit_context(model, requested=262145, **kwargs)
        finally:
            budget.reset_explicit_context(token)


@pytest.mark.parametrize("marker", ["<|eot|>", "<|end_of_text|>"])
@pytest.mark.parametrize("tail", ["", " 마지막"])
def test_native_end_marker_as_literal_text(marker, tail):
    from muse_inference._vendor.glimmer.framing import token_framing
    from muse_inference._vendor.glimmer.stream_parser import MuseGlimmerStreamParser

    expected = "시작 " + marker + tail
    trace = " to=user<|message|>" + expected + "<|eom|>"
    for i in range(len(trace) + 1):
        parser = MuseGlimmerStreamParser()
        with token_framing(True):
            deltas = [*parser.feed(trace[:i]), *parser.feed(trace[i:]), *parser.finish()]
        assert "".join(d.content or "" for d in deltas) == expected


def test_tool_group_is_atomic_and_preserves_literal_parameters():
    import json

    from muse_inference._vendor.glimmer.tool_parsers.atem import AtemToolCallDetector
    from muse_inference._vendor.glimmer.tool_parsers.schema import ToolSchema

    tools = {"fetch": ToolSchema({"type": "object", "properties": {"s": {"type": "string"}}})}
    parser = AtemToolCallDetector()
    call = ('<atem:function_calls><atem:invoke name="fetch">'
            '<atem:parameter name="s">A<|eot|>B</atem:parameter>'
            '</atem:invoke></atem:function_calls>')
    for suffix in (call[:60], "<|eom|> to", "<|eom|><|start|>assistant to=fetch<|message|><atem:"):
        for cause in (dict(finish_reason="length"), dict(truncated=True)):
            result = parser.detect_and_parse(call + "\n" + suffix, tools, **cause)
            assert result.incomplete and not result.calls and not result.normal_text
    result = parser.detect_and_parse(call + "\n" + call + "<|eot|>", tools, finish_reason="length")
    assert not result.incomplete and not result.normal_text
    assert [json.loads(c.arguments) for c in result.calls] == [{"s": "A<|eot|>B"}] * 2


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("tools", [False, True])
@pytest.mark.parametrize("stop", [None, "<|eot|>"])
def test_native_handshake_keeps_literal_text_and_request_stops(stream, tools, stop):
    import json

    from fastapi.testclient import TestClient
    from muse_inference._glimmer_chat import SelectedTemplateChat
    from muse_inference._vendor.glimmer import serve
    from muse_inference._vendor.glimmer.stream_parser import MuseGlimmerToolReasoningParser
    from muse_inference._vendor.glimmer.tool_parsers.atem import AtemToolCallDetector
    from muse_inference._vendor.llm_server.server import build_app

    text = "시작 <|eot|> 끝 <|end_of_text|> 마지막"

    class Runtime:
        default_stop_strings = ["<|eot|>", "<|end_of_text|>"]
        healthy = True

        async def open(self, session_id):
            pass

        def stop(self):
            pass

        async def generate_stream(self, session_id, prompt, options, stats=None, *, observer=None):
            assert "<|end_of_text|>" not in options.stop
            stats.completion_tokens = 40
            stats.finish_reason = "stop"
            stats.matched_stop = ""
            for ch in " to=user<|message|>" + text + "<|eom|>":
                yield ch

    template = SimpleNamespace(
        turn_stop_sequences=lambda: Runtime.default_stop_strings,
        special_tokens=lambda: Runtime.default_stop_strings,
        count_reasoning_tokens=lambda ids: None,
        generation_preamble=lambda *args, **kw: "",
        assistant_header=lambda: "<|start|>assistant",
        render=lambda messages, **kw: "prompt",
    )
    chat = SelectedTemplateChat(
        Runtime(), template, "test-model",
        reasoning_extractor=serve._extract_muse_glimmer_reasoning,
        content_filter_specials=serve._MUSE_GLIMMER_HEADER_SPECIALS,
        tool_detector_cls=AtemToolCallDetector,
        tool_reasoning_parser_factory=MuseGlimmerToolReasoningParser,
    )
    body = dict(model="test-model", messages=[dict(role="user", content="echo")], stream=stream, stop=stop)
    if tools:
        body["tools"] = [dict(type="function", function=dict(name="fetch", parameters={"type": "object"}))]
    with TestClient(build_app(chat, "test-model")) as client:
        r = client.post("/v1/chat/completions", json=body)
    assert r.status_code == 200, r.text
    if stream:
        chunks = [json.loads(s[6:]) for s in r.text.splitlines() if s.startswith("data: {")]
        assert chunks and all("error" not in x for x in chunks)
        output = "".join(c["delta"].get("content", "") for x in chunks for c in x["choices"])
    else:
        output = r.json()["choices"][0]["message"]["content"]
    assert output == ("시작" if stop else text)


def test_ambiguous_drm_cards_are_not_guessed(tmp_path, monkeypatch):
    from muse_inference.vram_budget import MIB, amd_free_vram_bytes

    monkeypatch.setenv("MUSE_NV4_GLOBAL_KV", "official-v1")
    for i, size in enumerate((512, 24560, 24560)):
        dev = tmp_path / f"card{i}" / "device"
        dev.mkdir(parents=True)
        (dev / "vendor").write_text("0x1002")
        (dev / "mem_info_vram_total").write_text(str(size * MIB))
        (dev / "mem_info_vram_used").write_text(str((i + 1) * 100 * MIB))
        if i == 1:
            assert amd_free_vram_bytes(tmp_path) == (24360 * MIB, 24560 * MIB)
    assert amd_free_vram_bytes(tmp_path) is None

def test_post_load_vram_check(monkeypatch):
    from muse_inference import vram_budget as budget

    monkeypatch.setenv("MUSE_NV4_GLOBAL_KV", "official-v1")
    monkeypatch.setenv("MUSE_VRAM_RESERVE_MIB", "1500")
    for free in (1500 * budget.MIB, 1500 * budget.MIB + 1):
        monkeypatch.setattr(budget, "amd_free_vram_bytes", lambda n=free: (n, 24560 * budget.MIB))
        budget.check_nvfp4_startup_headroom()
    for reading in ((1500 * budget.MIB - 1, 24560 * budget.MIB), None):
        monkeypatch.setattr(budget, "amd_free_vram_bytes", lambda value=reading: value)
        with pytest.raises(RuntimeError, match="VRAM"):
            budget.check_nvfp4_startup_headroom()
    monkeypatch.delenv("MUSE_NV4_GLOBAL_KV")
    budget.check_nvfp4_startup_headroom()
