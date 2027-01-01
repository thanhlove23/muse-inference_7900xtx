"""Synthetic read histories. Never copy local transcripts or paths into the tests."""

import json
from types import SimpleNamespace

import pytest
from muse_inference import _excerpt
from muse_inference._vendor.llm_server.protocol import ChatCompletionRequest
from muse_inference._vendor.llm_server.session_runtime import PromptInput

USER = "<|start|>user<|message|>"
END = "<|eot|>"
ANSWER = "서울 배송일 9월 18일"
ASK = "아까 읽은 배송표에서 서울 배송일은?"
PATH = "배송표.txt"
HEADER = "[도구 결과 발췌: 배송표.txt]"


def engine():
    # Count characters as tokens; real Glimmer framing is tested separately.
    e = _excerpt.Excerpts.__new__(_excerpt.Excerpts)
    e._index = _excerpt.IndexCache()
    e._encode = lambda text: SimpleNamespace(
        ids=list(map(ord, text)), offsets=[(i, i + 1) for i in range(len(text))]
    )
    e._rank = lambda ids, size, tail, starts, capacity: starts.__setitem__(0, size - tail - 2) or 1
    return e


def batch(*calls):
    return dict(
        role="assistant",
        content=None,
        tool_calls=[
            dict(id=key, function=dict(name=name, arguments=json.dumps(args)))
            for key, name, args in calls
        ],
    )


def result(key, body):
    return dict(role="tool", tool_call_id=key, content=body)


def read(body=ANSWER, *, path=PATH, key="a", name="read", **args):
    return [batch((key, name, dict(path=path, **args))), result(key, body)]


def frame(name, body):
    wire = f"{name}.{name}"
    return (
        f'<|start|>tool {wire}<|message|><tool_output name="{wire}">\n'
        + body
        + "\n</tool_output>"
        + END
    )


def render(
    history,
    ask=ASK,
    *,
    pasted="",
    replay=False,
    padding=34000,
    budget=120000,
    index=None,
    session=None,
    drop=False,
):
    req = ChatCompletionRequest(
        messages=[
            dict(role="user", content=pasted or "배송표 읽어줘"),
            *history,
            dict(role="assistant", content="OK"),
            dict(role="user", content=ask),
        ],
        session_id=session,
        max_tokens=500,
    )
    before = req.model_dump()
    names = {c.id: c.function.name for m in req.messages for c in m.tool_calls or []}
    prefix = USER + req.messages[0].content + END
    if not drop:
        for m in req.messages:
            if m.role == "tool":
                body = (
                    m.content
                    if isinstance(m.content, str)
                    else "".join(x["text"] for x in m.content)
                )
                prefix += frame(names[m.tool_call_id], body)
    suffix = USER + ask + END + "<|start|>assistant"
    if replay:
        parts = [{"text": prefix}, {"ids": [13] * padding}, {"text": suffix}]
        prompt = PromptInput(segments=parts)
    else:
        prefix += "x" * padding
        prompt = PromptInput(text=prefix + suffix)
    token = _excerpt.active_request.set(_excerpt.request_context(req, budget + 500))
    try:
        out = _excerpt.with_excerpt(SimpleNamespace(excerpts=index or engine()), prompt)
    finally:
        _excerpt.active_request.reset(token)
    assert req.model_dump() == before
    if replay:
        assert all(a is b for a, b in zip(parts[:-1], out.segments[:-1]))
        assert parts[-1]["text"] == suffix and parts[1]["ids"] == [13] * padding
        return out.segments[-1]["text"]
    assert out.text.startswith(prefix) and prompt.text == prefix + suffix
    return out.text[len(prefix) :]


@pytest.mark.parametrize("replay", [False, True])
@pytest.mark.parametrize(
    "history,number,name",
    [
        (read("지역 목록\n" + ANSWER), 2, "read"),
        (read([{"type": "text", "text": ANSWER}]), 1, "read"),
        (read(f"Read file {PATH}, lines 4-4\n4: {ANSWER}", offset=4), 4, "read"),
        (
            read(
                json.dumps(
                    dict(
                        content="7|" + ANSWER,
                        total_lines=7,
                        truncated=False,
                        is_binary=False,
                        is_image=False,
                        not_found=False,
                    )
                ),
                name="read_file",
                offset=7,
            ),
            7,
            "read_file",
        ),
    ],
)
def test_closed_read_is_a_separate_tool_message(history, number, name, replay):
    expected = frame(name, f"{HEADER}\n{number}: {ANSWER}\n발췌 끝")
    assert render(history, replay=replay) == expected + USER + ASK + END + "<|start|>assistant"
    assert HEADER not in render(history, replay=replay, drop=True)
    assert HEADER not in render(history, replay=replay, budget=34001)


@pytest.mark.parametrize("replay", [False, True])
def test_explicit_source_wins_and_ambiguous_conflicts_are_skipped(replay):
    table = "다른 지역\n" * 6000 + "서울 배송일 3월 4일"

    def ask(q):
        return render(read(), q, replay=replay, pasted=table)

    assert "[원문 발췌]\n서울 배송일 3월 4일" in ask("처음에 내가 붙여 넣은 표에서 서울 배송일은?")
    for question in (
        ASK,
        "배송표.txt에서 서울 배송일은?",
        "What did the file say about 서울 배송일?",
    ):
        assert HEADER in ask(question) and "3월" not in ask(question)
    assert "발췌" not in ask("서울 배송일은?")
    assert "발췌" not in ask("없는파일.txt에서 서울 배송일은?")
    assert "발췌" not in render(read(), "처음 붙여넣은 표에서 서울 배송일은?")


def test_result_order_and_selecting_one_path():
    history = [
        batch(("a", "read", dict(path=PATH)), ("b", "read", dict(path="기타.txt"))),
        result("b", "서울 배송일 4월"),
        result("a", ANSWER),
    ]
    assert HEADER in render(history, "배송표.txt에서 서울 배송일은?")
    assert "발췌" not in render(history, "파일에서 서울 배송일은?")
    assert "발췌" not in render([*read(), *read(key="a")])
    assert "발췌" not in render([*read(), batch(("b", "read", dict(path=PATH)))])


def test_partial_reads_versions_and_edits():
    first = read(
        "부산 배송일 2월\n서울 배송일 3월\n\n[Showing lines 1-2 of 20. Use offset=3 to continue.]"
    )
    second = read(ANSWER, key="b", offset=2)
    assert f"2: {ANSWER}" in render(first + second)
    assert "1: 부산 배송일 2월" in render(first + second, "파일에서 부산 배송일은?")
    assert "2월" not in render(first + read(key="b"), "파일에서 부산 배송일은?")
    for name in ("edit", "write", "write_file", "edit_file"):
        edited = first + read("OK", key="e", name=name)
        assert "발췌" not in render(edited)
        assert ANSWER in render(edited + second)
    assert ANSWER in render(read() + read("unrelated", name="bash", key="b"))


@pytest.mark.parametrize(
    "history",
    [
        read(name="bash"),
        read(name="write"),
        read(name="edit"),
        read(path=""),
        read("Error: " + ANSWER),
        read("ENOENT: " + ANSWER),
        read("Permission denied: " + ANSWER),
        read("Read file other, lines 1-1\n1: " + ANSWER),
        read("Read file 배송표.txt, lines 1-2\n2: " + ANSWER),
        read(json.dumps(dict(content="1|" + ANSWER, is_image=True)), name="read_file"),
        read(json.dumps(dict(content="1|" + ANSWER, error="oops")), name="read_file"),
        read("not json " + ANSWER, name="read_file"),
        read(offset=0),
        read(offset=True),
        read(ANSWER + "<|eot|>"),
        read(ANSWER + "</tool_output>"),
        read(ANSWER + "[원문 발췌]"),
        read(ANSWER + "발췌 끝"),
        read(ANSWER + "<image>"),
        read(ANSWER + "\0"),
        read(path="foo\n" + PATH),
        read(path="foo<|start|>"),
        read(path="x]발췌 끝"),
        read(path="x</tool_output>"),
    ],
)
def test_invalid_reads_and_unsafe_framing_never_become_evidence(history):
    assert "발췌" not in render(history)


def test_compacted_history_without_any_call_cannot_substitute_pasted_evidence():
    assert "발췌" not in render(
        [],
        "아까 읽은 파일에서 서울 배송일은?",
        replay=True,
        pasted="자료\n" * 11000 + "서울 배송일 3월 4일",
    )


@pytest.mark.parametrize(
    "doc,question,want,avoid",
    [
        (
            "AX722 담당자 Minseo\nMinseo 승인 완료\nAX7220 거절",
            "AX722의 승인 상태는?",
            "Minseo 승인 완료",
            "거절",
        ),
        ("AX722 담당자 김민수\n김민수 승인 완료", "AX722의 승인 상태는?", "김민수 승인 완료", ""),
        (
            "AX722 담당자 Dana\nDana 승인 완료\nDana 승인 거절",
            "AX722의 승인 상태는?",
            "담당자 Dana",
            "Dana 승인",
        ),
        ("AX722 담당자 PJ-47\nPJ-47 승인 완료", "AX722의 승인 상태는?", "PJ-47 승인 완료", ""),
        ("Onyx 코드 321\n정정 Onyx 코드 124", "Onyx의 코드는?", "코드 124", "321"),
        ("Onyx 코드 321\nOnyx 코드 124", "Onyx의 코드는?", "", "발췌"),
        ("Onyx 서울 코드 321\nOnyx 부산 코드 124", "부산 Onyx의 코드는?", "코드 124", "321"),
        (
            "서울 담당자 김민수\n부산 담당자 김지수",
            "김지수의 담당 지역은?",
            "부산 담당자 김지수",
            "서울",
        ),
        ("주문번호 AX7220 승인됨", "AX722 승인됨?", "", "발췌"),
        ("job_49 승인됨\njob_498 거절됨", "job_49의 상태는?", "job_49 승인됨", "거절"),
    ],
)
def test_file_reference_resolution(doc, question, want, avoid):
    added = render(read(doc), question).split(USER)[0]
    if want:
        assert want in added
    if avoid:
        assert avoid not in added


@pytest.mark.parametrize("replay", [False, True])
@pytest.mark.parametrize("padding", [8000, 8192, 15500, 24576, 32500])
def test_medium_prefix_requires_clear_evidence(padding, replay):
    def quote(body, ask):
        return render(read(body), ask, padding=padding, replay=replay).split(USER)[0]

    enabled = padding >= 8192
    assert (ANSWER in quote(ANSWER, ASK)) == enabled
    assert ("AX722" in quote("AX722 답변 완료", "AX722의 상태는?")) == enabled
    assert "발췌" not in quote(ANSWER, "서울의 날씨는?")
    assert "발췌" not in quote("일반 배송일 4월", ASK)
    assert "발췌" not in quote("서울 배송일 2월\n서울 배송일 3월", ASK)
    assert "발췌" not in quote("Office hours today", "Office update?")
    assert "발췌" not in quote(
        "log entry abc\nlog entry def\nlog entry ghi\nlog entry abc", "log entry?"
    )


@pytest.mark.parametrize("same_turn", [False, True])
def test_medium_user_text_and_exact_budget(same_turn):
    doc = "기타\n" * 3000 + ANSWER
    question = "서울 배송일은?"
    if same_turn:
        messages = [dict(role="user", content=doc + "\n\n" + question)]
    else:
        messages = [dict(role="user", content=doc), dict(role="user", content=question)]
    req = ChatCompletionRequest(messages=messages)
    source = _excerpt.source_for(req.messages)
    prompt = doc + "\n\n" + question
    e = engine()
    assert "[원문 발췌]\n" + ANSWER in e.add(prompt, source, 16000)
    assert e.add(prompt, source, len(prompt)) == prompt


def test_scores_choose_the_best_chunk_without_quoting_neighboring_files():
    history = read("부산 배송일 11월") + read(ANSWER, key="b", offset=8)
    assert "8: 서울 배송일" in render(history)
    assert "1: 부산 배송일" in render(history, "파일에서 부산 배송일은?")
    other = read("부산 배송일 11월", path="다른표.txt")
    assert "발췌" not in render(other, "아까 읽은 배송표에서 서울 배송일은?")


@pytest.mark.parametrize("replay", [False, True])
@pytest.mark.parametrize("padding", [10000, 35000])
def test_csv_header_and_multiline_record_are_verbatim(replay, padding):
    header = "order,city,note"
    row = 'AX722,"서울,한국","a ""b""\nnext"'
    doc = header + "\n" + row + "\nAX723,대구,other"
    added = render(
        read(doc, path="orders.csv"),
        "orders.csv에서 AX722의 note는?",
        replay=replay,
        padding=padding,
    ).split(USER)[0]
    assert "1: " + header + "\n2-3: " + row in added
    assert "AX723" not in added


@pytest.mark.parametrize(
    "wrapper,number",
    [
        ("[OTHER,ROW,OTHER]", "1"),
        ('{"orders":[OTHER,ROW]}', "1"),
        ("[\n  OTHER,\n  ROW\n]", "3"),
        ("OTHER\nROW", "2"),
        ("ROW", "1"),
    ],
)
def test_json_preserves_exact_object_and_line_number(wrapper, number):
    row = json.dumps(dict(id="AX722", note=dict(v="{a},]" + chr(34))))
    doc = wrapper.replace("ROW", row).replace("OTHER", '{"id":"AX723","v":7}')
    path = "orders.jsonl" if wrapper == "OTHER\nROW" else "orders.json"
    added = render(read(doc, path=path), "파일에서 AX722의 note는?").split(USER)[0]
    assert number + ": " + row in added
    assert "AX723" not in added


@pytest.mark.parametrize(
    "doc,ask,want",
    [
        ("id,city,date\n42,서울,9월\n43,포항,10월", "id=42의 date는?", "id,city,date\n42,서울,9월"),
        ('[{"id":142,"value":"A"},{"id":42,"value":"B"}]', "id=42 value?", '{"id":42,"value":"B"}'),
        ("지역,배송일\n서울,9월\n부산,10월", "서울 배송일은?", "지역,배송일\n서울,9월"),
        (
            '[{"city":"부산","date":2},{"city":"서울","date":4}]',
            "서울 date?",
            '{"city":"서울","date":4}',
        ),
    ],
)
def test_structured_pastes_survive_long_conversations(doc, ask, want):
    added = render([], ask, pasted=doc, padding=13000, replay=True)
    assert "[원문 발췌]\n" + want + "\n발췌 끝" in added


@pytest.mark.parametrize(
    "path,body",
    [
        ("x.csv", 'name,data\nAX722,"missing end'),
        ("x.csv", "name,data\nAX722,wrong,columns"),
        ("x.json", '[{"id":"AX722"}'),
        ("x.json", '[{"id":"AX722"}] trailing'),
        ("x.jsonl", '{"id":"AX722"}\nbroken'),
        ("x.csv", 'id,comment\nAX722,"one\n' + "x" * 60 + '"'),
    ],
)
def test_malformed_or_oversized_record_never_falls_back_to_fragments(path, body):
    assert "발췌" not in render(read(body, path=path), "AX722의 내용은?")


def test_document_cache_reuses_indexes_when_prompt_changes_and_separates_sessions(monkeypatch):
    e = engine()
    parses = []
    parse = _excerpt.parse

    def observe(text, kind):
        parses.append(text)
        return parse(text, kind)

    monkeypatch.setattr(_excerpt, "parse", observe)
    a = '[{"id":"AX722","city":"서울"},{"id":"AX723","city":"부산"}]'
    b = '[{"id":"AX722","city":"제주"}]'

    def ask(doc, question="AX722의 city는?", session="s", **kwargs):
        return render(read(doc, path="x.json"), question, index=e, session=session, **kwargs)

    assert "서울" in ask(a)
    assert "제주" in ask(b)
    assert "부산" in ask(a, "AX723의 city는?", padding=20000, replay=True)
    assert parses == [a, b]
    assert "서울" in ask(a, session="other")
    assert parses == [a, b, a]
    assert "발췌" not in ask(a, drop=True)
    assert "발췌" not in render([], "AX722?", index=e, session="s")
    assert "서울" not in ask(b)


def test_cache_evicts_by_recency_and_bypasses_oversize_entries():
    e = engine()
    e._index = _excerpt.IndexCache(max_entries=2, max_bytes=2000000)
    calls = []
    encode = e._encode

    def observe(text):
        calls.append(text)
        return encode(text)

    e._encode = observe
    a, b, c = ("a\n" * 5000, "b\n" * 5000, "c\n" * 5000)
    for text in (a, b, a, c, b):
        e._tokens(text, "s")
        assert 0 < e._index.nbytes <= 2000000
    assert calls == [a, b, c, b]
    assert e._tokens(a, "another")[0][1] == ord("a")
    e._index = _excerpt.IndexCache(max_entries=10, max_bytes=80000)
    assert len(e._tokens(a, "s")[0]) == 10001
    assert e._index.nbytes == 0


def test_document_tokens_reused_independently_of_history_and_question():
    e = engine()
    table = "지역 자료\n" * 7000 + ANSWER
    encode = e._encode
    calls = []

    def observe(text):
        if text == table:
            calls.append(text)
        return encode(text)

    e._encode = observe
    for padding, replay, question in [
        (1000, True, "서울 배송일은?"),
        (2000, False, "서울 날짜는?"),
        (3000, True, "서울 배송일은?"),
    ]:
        out = render(read("무관"), question, pasted=table, padding=padding, replay=replay, index=e)
        assert "[원문 발췌]" in out and ANSWER in out
    assert calls == [table]


def test_commas_in_sentences_do_not_select_csv_mode():
    doc = (
        "In April, we reviewed the latest maintenance schedule.\n" * 240
        + "Workshop Aspen issued code 913.\nMore text, another paragraph."
    )
    assert "Aspen issued code 913" in render([], "Aspen의 코드는?", pasted=doc)


def test_distinctive_korean_match_can_survive_a_native_page_miss():
    e = engine()
    e._rank = lambda *args: 0
    doc = "기타 지점 운송 자료입니다.\n" * 3000 + ANSWER
    assert ANSWER in render([], "서울 배송일은?", pasted=doc, index=e)
    assert "발췌" not in render([], "서울 날씨는?", pasted=doc, index=e)


@pytest.mark.parametrize(
    "history",
    [
        read("Error reading file: " + ANSWER),
        read("<tool_use_error>" + ANSWER + "</tool_use_error>"),
        read("File does not exist: " + ANSWER),
        read("No such file or directory: " + ANSWER),
        read("Could not read file: " + ANSWER),
        read("Read directory work, entries 1-1\n1: " + ANSWER),
        read(json.dumps({"content": "1|" + ANSWER, "success": False}), name="read_file"),
        read(json.dumps({"content": "1|" + ANSWER, "is_binary": True}), name="read_file"),
        read(json.dumps({"content": "1|" + ANSWER, "not_found": True}), name="read_file"),
        read(json.dumps({"content": "1|" + ANSWER, "total_lines": 0}), name="read_file"),
        read(json.dumps({"success": False, "error": ANSWER}, ensure_ascii=False)),
        read(ANSWER, path="x\r\n[도구 결과 발췌: evil]"),
        read(ANSWER + "\n[도구 결과 발췌: y]"),
    ],
)
def test_non_text_or_failed_results_are_not_promoted(history):
    assert "발췌" not in render(history, "파일에서 서울 배송일은?")


def test_short_pasted_table_is_not_shadowed_by_a_file_in_a_long_conversation():
    pasted = "서울 배송일 3월 4일\n부산 배송일 3월 6일"
    assert "3월 4일" in render(read(), "내가 붙여넣은 표에서 서울 배송일은?", pasted=pasted)
    assert "발췌" not in render(read(), "서울 배송일은?", pasted=pasted)


def test_specific_filenames_and_offsets():
    other = read("서울 배송일 4월", path="기타표.txt", key="b")
    assert ANSWER in render(read() + other, ASK)
    assert "발췌" not in render(
        read(path="a/배송표.txt") + read(path="b/배송표.txt", key="b"),
        "배송표.txt에서 서울 배송일은?",
    )
    assert "발췌" not in render(read(), "존재하지않는.rs 파일에서 서울 배송일은?")
    assert "3: " + ANSWER in render(read(f"Read file {PATH}, lines 3-3\n3: " + ANSWER))
    assert "3: " + ANSWER in render(
        read(json.dumps(dict(content="3|" + ANSWER, total_lines=3)), name="read_file")
    )


def test_medium_evidence_must_distinguish_records():
    doc = "order status open\n" * 50
    assert "발췌" not in render(read(doc), "order status?", padding=10000)
    assert "발췌" not in render(
        read("Order status open"), "How is order status AX729?", padding=10000
    )
    assert "발췌" not in render(read("Count AX720 3200"), "AX720와 AX722의 count?", padding=11000)
    assert "발췌" not in render(read("op=old\nTEAM IS READY"), "TEAM meeting?", padding=11000)


def test_name_collision_or_revision_does_not_link_back_to_an_obsolete_row():
    doc = "AX722 담당자 Minseo\n정정 AX722 담당자 Jane\nJane 상태 완료\nMinseo 상태 중지"
    added = render(read(doc), "AX722 상태?").split(USER)[0]
    assert "Jane 상태 완료" in added and "Minseo" not in added
    assert "발췌" not in render(read("김민수 담당 서울\n김민수 담당 부산"), "김민수의 담당 지역은?")


def test_multiline_header_and_data_are_not_separated_by_a_truncated_read():
    assert "발췌" not in render(
        read("AX722,서울\nAX723,부산", path="table.csv", offset=20), "AX723의 지역은?"
    )


def test_same_turn_short_structure_after_long_history():
    row = '{"id":"AX722","value":31}'
    text = '[{"id":"AX723","value":12},' + row + "]\n\nAX722의 value는?"
    req = ChatCompletionRequest(
        messages=[
            dict(role="user", content="준비"),
            dict(role="assistant", content="OK"),
            dict(role="user", content=text),
        ]
    )
    src = _excerpt.source_for(req.messages)
    assert row + "\n발췌 끝" in engine().add(text, src, 12000, history=[{"ids": [3] * 9000}])


@pytest.mark.parametrize(
    "filename,doc,expect",
    [
        ("x.csv", "AX722,서울\nAX723,부산", "1: AX722,서울"),
        ("x.csv", "id,city\r\nAX722,서울\r\nAX723,부산\r\n", "1: id,city\n2: AX722,서울"),
        (
            "x.json",
            '{"meta":1,"data":{"rows":[{"id":"AX722"},{"id":"AX723"}]}}',
            '1: {"id":"AX722"}',
        ),
        (
            "x.json",
            '{"rows":[{"id":"AX722","data":[{"n":3}]},{"id":"AX723"}]}',
            '1: {"id":"AX722","data":[{"n":3}]}',
        ),
        ("x.jsonl", '{"id":"AX723"}\r\n{"id":"AX722"}\r\n', '2: {"id":"AX722"}'),
    ],
)
def test_structured_edges(filename, doc, expect):
    added = render(read(doc, path=filename), "AX722의 값은?").split(USER)[0]
    assert expect in added and "AX723" not in added


def test_unrelated_short_multiline_turn_does_not_hide_a_long_document():
    doc = "옛 자료\n" * 2000 + "AX722 금액 300"
    messages = [
        dict(role="user", content=doc),
        dict(role="assistant", content="ok"),
        dict(role="user", content="좋아.\n검토 시작해."),
        dict(role="assistant", content="ok"),
        dict(role="user", content="AX722 금액은?"),
    ]
    source = _excerpt.source_for(ChatCompletionRequest(messages=messages).messages)
    result = engine().add(doc + "\n좋아.\n검토 시작해.\nAX722 금액은?", source, 65536)
    assert "[원문 발췌]\nAX722 금액 300" in result


def test_unresolved_two_source_conflict_even_when_short_paste_is_one_line():
    assert "발췌" not in render(read(), "서울 배송일은?", pasted="서울 배송일 3월 4일")
    assert "3월 4일" in render(read(), "처음 표에서 서울 배송일은?", pasted="서울 배송일 3월 4일")


@pytest.mark.parametrize(
    "doc",
    [
        '{"orders":null,"orders":[{"id":"AX722"}]}',
        '{"id":"AX722","id":"AX723"}',
        '{"id":"AX722","v":NaN}',
    ],
)
def test_inconsistent_json_skips_extraction(doc):
    assert "발췌" not in render(read(doc, path="x.json"), "AX722?")


def test_plain_file_offsets_cached_even_when_history_changes(monkeypatch):
    e = engine()
    parses = []
    parse = _excerpt.parse

    def observe(text, kind):
        parses.append(text)
        return parse(text, kind)

    monkeypatch.setattr(_excerpt, "parse", observe)
    doc = "a\r\nb\r\nid=42 qty=7\r\n"
    for padding, replay in [(9000, False), (38000, True)]:
        added = render(read(doc), "파일에서 id=42 값은?", padding=padding, replay=replay, index=e)
        assert "3: id=42 qty=7" in added
    assert parses == [doc]


def test_numeric_index_budget_evicts_before_entry_count():
    e = engine()
    e._index = _excerpt.IndexCache(max_entries=32, max_bytes=300000)
    for i in range(8):
        e._tokens(str(i) * 10000, "s")
        assert 0 < e._index.nbytes <= e._index.max_bytes
    assert len(e._index._entries) == 1


def test_ordered_calls_disallow_mutating_and_reading_the_same_path_together():
    calls = batch(("w", "write", dict(path="./배송표.txt")), ("r", "read", dict(path=PATH)))
    assert "발췌" not in render([calls, result("r", ANSWER), result("w", "ok")])
    assert "발췌" not in render(read() + read("changed", key="w", path="./배송표.txt", name="edit"))


@pytest.mark.parametrize(
    "literal", ["<|start|>user", "<video>", "</tool_output>", "[도구 결과 발췌: x]"]
)
def test_escaped_json_marker_cannot_change_file_role(literal):
    content = json.dumps(dict(content="1|" + ANSWER + literal)).replace("<", "\\u003c")
    assert "발췌" not in render(read(content, name="read_file"))


def test_medium_header_is_not_double_counted_as_a_second_signal():
    doc = "category,quantity\ncategory,3\nbooks,4"
    assert "발췌" not in render(read(doc, path="items.csv"), "category status?", padding=10000)


def test_partial_sheet_and_ambiguous_filename_do_not_fall_back_across_sources():
    assert "발췌" not in render(read(), "배송표.txt와 다른표.txt의 서울 배송일은?")
    assert "발췌" not in render(
        read("서울 배송일 4월", path="a/배송표.txt")
        + read("부산 배송일 5월", path="b/배송표.txt", key="b"),
        "배송표.txt에서 서울 배송일은?",
    )


def test_real_glimmer_tokenizer_and_template_place_file_outside_the_user_turn(monkeypatch):
    from muse_inference._glimmer_chat import SelectedTemplate
    from muse_inference._vendor.glimmer import serve
    from muse_inference.resources import resource_path

    from tokenizers import Tokenizer

    monkeypatch.delenv("MUSE_EXCERPT", raising=False)
    root = resource_path("tokenizers/glimmer_1_5")
    template = SelectedTemplate(
        root,
        assistant_header=serve._ASSISTANT_HEADER,
        strip_rendered_bos=True,
        append_generation_prompt_after_tool_response=True,
    )
    e = _excerpt.Excerpts.__new__(_excerpt.Excerpts)
    e._index = _excerpt.IndexCache()
    e.tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
    template.excerpts = e
    req = ChatCompletionRequest(
        messages=[
            dict(role="user", content="배송표를 읽어줘."),
            *read("출고 목록\n" + ANSWER),
            dict(role="assistant", content="OK"),
            dict(role="user", content="기타 자료\n" * 3000),
            dict(role="assistant", content="작업 완료"),
            dict(role="user", content=ASK),
        ],
        max_tokens=1000,
    )
    before = req.model_dump()
    text = template.render(req.messages)
    assert 8192 <= len(e._encode(text).ids) <= 32768
    token = _excerpt.active_request.set(_excerpt.request_context(req, 32768))
    try:
        out = _excerpt.with_excerpt(template, PromptInput(text=text))
    finally:
        _excerpt.active_request.reset(token)
    quote = frame("read", HEADER + "\n2: " + ANSWER + "\n발췌 끝")
    assert out.text == text.replace(USER + ASK, quote + USER + ASK)
    assert quote in out.text and req.model_dump() == before


def test_medium_attached_korean_particle_counts_as_the_same_name():
    assert "Onyx 코드 123" in render(read("Onyx 코드 123"), "Onyx의 코드는?", padding=10000)


def test_linked_korean_name_is_not_a_prefix_of_another_name():
    added = render(read("AX722 담당자 김민수\n김민수진 담당 분당"), "AX722의 담당자는?").split(
        USER
    )[0]
    assert "김민수진" not in added and "담당자 김민수" in added


def test_prepositions_are_not_independent_evidence():
    body = "river hotel checkout is at eleven\nhill hotel breakfast is complimentary"
    assert "발췌" not in render(read(body), "is breakfast free at river?", padding=9500)


@pytest.mark.parametrize("padding", [9500, 35000])
@pytest.mark.parametrize(
    "path,doc",
    [
        ("orders.txt", "주문번호 12345 배송 상태 완료 금액 34567"),
        ("orders.csv", "주문번호,배송,상태,금액\n12345,배송,완료,34567"),
        ("orders.json", '[{"주문번호":12345,"배송":"완료","상태":"정상","금액":34567}]'),
    ],
)
def test_numeric_order_is_a_required_key_even_when_an_amount_matches(path, doc, padding):
    def quote(key):
        ask = f"{path}에서 주문번호 {key} 배송 상태는?"
        return render(read(doc, path=path), ask, padding=padding).split(USER)[0]

    assert "12345" in quote("12345")
    for key in ["34567", "2345", "123450", "12345와 34567", "12345, 2345"]:
        assert not quote(key)


@pytest.mark.parametrize("padding", [9500, 35000])
def test_numeric_comparison_needs_every_row_and_preserves_leading_zeros(padding):
    doc = "주문번호 00123 배송 상태 완료\n주문번호 45678 배송 상태 대기"
    ask = "주문번호 00123와 45678 배송 상태를 비교해줘"
    added = render(read(doc), ask, padding=padding).split(USER)[0]
    assert "00123" in added and "45678" in added
    assert "발췌" not in render(read(doc), ask.replace("00123", "123"), padding=padding)


@pytest.mark.parametrize("padding", [9500, 35000])
def test_numeric_key_cannot_be_satisfied_by_a_prefix_or_response_length(padding):
    doc = "order_id,amount\n123450,34567\n34567,56789"
    data = read(doc, path="orders.csv")
    assert "발췌" not in render(data, "order number 12345 amount?", padding=padding)
    ask = "주문번호 34567 금액을 5자리 숫자로 알려줘"
    quote = render(data, ask, padding=padding).split(USER)[0]
    assert "34567,56789" in quote and "123450" not in quote
    assert "9월" in render(read(), "서울 배송일을 2자리 숫자로 알려줘", padding=padding)


@pytest.mark.parametrize("padding", [9500, 35000])
@pytest.mark.parametrize("pre", ["", "item.txt에서 ", "아까 읽은 파일에서 "])
def test_generic_field_words_cannot_substitute_for_a_missing_region(padding, pre):
    data = read("서울 반품 기한 5일", path="item.txt")
    assert "발췌" not in render(data, pre + "부산 반품 기한은?", padding=padding)
    assert "5일" in render(data, pre + "서울 반품 기한은?", padding=padding)


@pytest.mark.parametrize(
    "path,doc,question",
    [
        ("x.csv", "id,amount,currency\nAX722,30,USD\nBX824,90,USD", "AX722 금액은?"),
        ("x.txt", "AX722 발송 상태 READY\nBX824 발송 상태 READY", "AX722 발송 상태는?"),
        ("x.json", '[{"id":"AX722","city":"Seoul"},{"id":"BX824","city":"Seoul"}]', "AX722 city?"),
        ("x.txt", "AX722 금액 30 담당자 Mina\nBX824 금액 40 담당자 Mina", "AX722 금액은?"),
        ("x.txt", "AX722 담당자 Mina\nBX824 담당자 Mina", "AX722 담당자는?"),
    ],
)
def test_shared_values_are_not_relationships(path, doc, question):
    quote = render(read(doc, path=path), question).split(USER)[0]
    assert "AX722" in quote and "BX824" not in quote


@pytest.mark.parametrize(
    "path,doc",
    [
        ("x.csv", "id,owner,status\nAX722,Mina,open\nMina,,approved"),
        ("x.json", '[{"id":"AX722","owner":"Mina"},{"id":"Mina","status":"approved"}]'),
        ("x.txt", "AX722 owner Mina\nMina status approved"),
    ],
)
def test_named_relationship_can_still_resolve_a_unique_second_row(path, doc):
    data = read(doc, path=path)
    assert "approved" in render(data, "AX722 owner status?")
    assert "approved" not in render(data, "AX722 owner?")


def test_prior_paste_checks_share_the_session_index(monkeypatch):
    e = engine()
    parse = _excerpt.parse
    calls = []

    def observe(text, kind):
        calls.append(text)
        return parse(text, kind)

    monkeypatch.setattr(_excerpt, "parse", observe)
    csv = "id,city\nAX722,서울\nAX723,부산"
    prior = csv + "\n\nAX722 금액은?"
    for session in ("a", "a", "b"):
        req = ChatCompletionRequest(
            messages=[dict(role="user", content=prior), dict(role="user", content="AX723 city?")],
            session_id=session,
        )
        context = _excerpt.request_context(req, 65536, engine=e)
        assert context[0].text == csv
        assert e._records(csv, session).header
    assert calls == [prior, csv, prior, csv]


@pytest.mark.parametrize(
    "query",
    [
        "주문번호가 34567인 건의 배송 상태는?",
        "주문 번호는 34567, 배송 상태 알려줘",
        "34567 배송 상태",
        "주문번호 34567, 2026년 1월 배송 상태는?",
    ],
)
def test_numeric_subjects_preserve_particles_but_do_not_treat_dates_as_order_ids(query):
    data = read("주문번호는 12345 배송 상태 완료 금액 34567")
    assert "발췌" not in render(data, query)
    assert "12345" in render(data, query.replace("34567", "12345")).split(USER)[0]


def test_missing_subject_excludes_long_page_candidates_and_json_fields():
    table = "기타 자료\n" * 6000 + "서울 반품 기한 5일"
    assert "발췌" not in render([], "부산 반품 기한은?", pasted=table)
    assert "5일" in render([], "서울 반품 기한은?", pasted=table)
    row = '{"도시":"서울","반품":"가능","기한":"5일"}'
    assert "발췌" not in render(read(row, path="x.json"), "부산 반품 기한은?")
    assert "5일" in render(read(row, path="x.json"), "서울 반품 기한은?")


def test_question_inside_valid_csv_stays_in_its_record_and_is_only_parsed_once(monkeypatch):
    e = engine()
    parse = _excerpt.parse
    calls = []

    def observe(text, kind):
        calls.append(text)
        return parse(text, kind)

    monkeypatch.setattr(_excerpt, "parse", observe)
    csv = 'id,comment\nAX722,"참고\n\n서울 배송일은?"\nAX723,부산 배송일은?'
    req = ChatCompletionRequest(messages=[dict(role="user", content=csv)], session_id="x")
    assert _excerpt.request_context(req, 65536, engine=e) is None
    req = ChatCompletionRequest(
        messages=[dict(role="user", content=csv), dict(role="user", content="AX722 comment?")],
        session_id="x",
    )
    assert _excerpt.request_context(req, 65536, engine=e)[0].text == csv
    assert len(e._records(csv, "x").starts) == 3
    assert calls == [csv]


@pytest.mark.parametrize("padding", [9500, 35000])
def test_typed_destination_needs_a_matching_entity_and_a_related_question(padding):
    first = "화물선 Orion의 하역 항만은 Pine이다."
    other = "화물선 Vega의 하역 항만은 Pine이다."
    linked = "Code for port Pine is 572491."
    ask = "화물선 Orion의 하역 항만에 발급된 승인번호를 찾아줘."
    data = read("\n".join([first, other, linked]))
    quote = render(data, ask, padding=padding).split(USER)[0]
    assert first in quote and linked in quote and other not in quote
    direct = render(data, "Orion의 하역 항만은?", padding=padding).split(USER)[0]
    assert first in direct and other not in direct and linked not in direct
    oversized = read(first + "\nThe final dispatch authorization " + linked)
    assert "572491" not in render(oversized, ask, padding=padding)
