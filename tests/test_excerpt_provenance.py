"""Regression coverage for pasted records and explicit source selection across turns."""

import pytest
import test_excerpt_comparison as comparison
from muse_inference import _excerpt
from muse_inference._vendor.llm_server.protocol import ChatCompletionRequest
from muse_inference._vendor.llm_server.session_runtime import PromptInput

template = comparison.template
DOC = "기타\n" * 3000 + comparison.OLD
COMPARE = "붙여 넣은 표와 수정.txt의 서울 배송일을 비교해줘."
CSV = "도시,항목,상태,주문번호\n서울,배송,완료,12345\n부산,배송,완료,23456"
JSONL = (
    '{"도시":"서울","항목":"배송","상태":"완료","번호":12345}\n'
    '{"도시":"부산","항목":"배송","상태":"완료","번호":23456}'
)


def current_turn(template, content, *, replay, history=()):
    """Unlike comparisons of previous turns, the final user text can contain data."""
    request = ChatCompletionRequest(
        messages=[
            {"role": "system", "content": " background" * 8500},
            {"role": "user", "content": "확인해 줘."},
            *history,
            {"role": "assistant", "content": "OK"},
            {"role": "user", "content": content},
        ],
        max_tokens=512,
    )
    original = request.model_dump()
    prefix, suffix = template.render(request.messages).rsplit(_excerpt.USER_HEADER, 1)
    last = _excerpt.USER_HEADER + suffix
    previous = [{"text": prefix}, {"ids": [14, 134, 808, 40]}]
    prompt = (
        PromptInput(segments=[*previous, {"text": last}])
        if replay
        else PromptInput(text=prefix + last)
    )
    token = _excerpt.active_request.set(_excerpt.request_context(request, 65536))
    try:
        enriched = _excerpt.with_excerpt(template, prompt)
    finally:
        _excerpt.active_request.reset(token)
    assert request.model_dump() == original
    if replay:
        assert enriched.segments[:-1] == previous
        return last, enriched.segments[-1]["text"]
    assert enriched.text.startswith(prefix)
    return last, enriched.text[len(prefix) :]


@pytest.mark.parametrize("replay", [False, True])
@pytest.mark.parametrize(
    "query",
    [
        "수정.txt에서 서울 배송일은?",
        "누락.txt에서 서울 배송일은?",
        "누락.txt와 수정.txt의 서울 배송일을 비교해줘.",
        COMPARE,
    ],
)
def test_inline_material_must_not_override_a_named_file(template, replay, query):
    history = comparison.exchange("수정.txt", comparison.NEW, "b")
    before, after = current_turn(template, DOC + "\n\n" + query, replay=replay, history=history)
    if after == before:
        # If the tool quote cannot be kept separate, abstain from the whole lookup.
        return
    assert "누락.txt" not in query
    tool, user = after.split(_excerpt.USER_HEADER)
    assert "[도구 결과 발췌: 수정.txt]" in tool and "9월 21일" in tool
    assert "9월 21일" not in user
    if query == COMPARE:
        assert "[원문 발췌]" in user and user.count("9월 18일") == 2
    else:
        assert _excerpt.USER_HEADER + user == before


@pytest.mark.parametrize("replay", [False, True])
@pytest.mark.parametrize("old_request", ["서울 배송일은?", "서울 배송일 알려줘"])
def test_previous_inline_request_does_not_hide_either_source(template, replay, old_request):
    history = comparison.paste(DOC + "\n\n" + old_request)
    mixed = history + comparison.exchange("수정.txt", comparison.NEW, "b")
    tools, user = comparison.add(template, mixed, COMPARE, replay=replay)
    assert "9월 21일" in tools and "9월 18일" in user and old_request not in user
    both = history + comparison.paste(comparison.NEW)
    tools, user = comparison.add(template, both, "두 표에서 서울 배송일 비교해줘.", replay=replay)
    assert not tools and "9월 18일" in user and "9월 21일" in user


def test_replayed_copy_in_a_tool_cannot_replace_a_missing_inline_paste(template):
    history = comparison.paste(DOC + "\n\n서울 배송일은?")
    history += comparison.exchange("수정.txt", DOC, "b")
    assert comparison.add(
        template, history, COMPARE, replay=True, remove=_excerpt.USER_HEADER + DOC
    ) == ("", "")


@pytest.mark.parametrize("replay", [False, True])
@pytest.mark.parametrize("records", [CSV, JSONL])
def test_complete_paste_is_not_a_request_but_an_appended_query_is(template, replay, records):
    before, after = current_turn(template, records, replay=replay)
    assert after == before
    question = "부산 배송 상태는?"
    _, answer = current_turn(template, records + "\n\n" + question, replay=replay)
    assert records in answer
    _, marker, quoted = answer.partition("[원문 발췌]")
    assert marker and "23456" in quoted and "12345" not in quoted
