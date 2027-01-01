"""Source-aware comparisons using real Glimmer token counts and message boundaries."""

import json

import pytest
from muse_inference import _excerpt
from muse_inference._glimmer_chat import SelectedTemplate
from muse_inference._vendor.glimmer import serve
from muse_inference._vendor.llm_server.protocol import ChatCompletionRequest
from muse_inference._vendor.llm_server.session_runtime import PromptInput
from muse_inference.resources import resource_path

from tokenizers import Tokenizer

OLD = "서울 배송일 9월 18일\n부산 배송일 10월 2일"
NEW = "서울 배송일 9월 21일\n부산 배송일 10월 9일"
ASK = "기존.txt와 수정.txt에서 서울 배송일이 며칠 변경됐어?"
USER = _excerpt.USER_HEADER


def exchange(path, body, key, name="read", **args):
    return [
        dict(
            role="assistant",
            content=None,
            tool_calls=[
                dict(
                    id=key, function=dict(name=name, arguments=json.dumps(dict(path=path, **args)))
                )
            ],
        ),
        dict(role="tool", tool_call_id=key, content=body),
    ]


def pair():
    return exchange("기존.txt", OLD, "a") + exchange("수정.txt", NEW, "b")


def paste(body):
    return [dict(role="user", content=body), dict(role="assistant", content="OK")]


@pytest.fixture(scope="module")
def template():
    root = resource_path("tokenizers/glimmer_1_5")
    with pytest.MonkeyPatch.context() as mp:
        mp.delenv("MUSE_EXCERPT", raising=False)
        tmpl = SelectedTemplate(
            root,
            assistant_header=serve._ASSISTANT_HEADER,
            strip_rendered_bos=True,
            append_generation_prompt_after_tool_response=True,
        )
    engine = _excerpt.Excerpts.__new__(_excerpt.Excerpts)
    engine._index = _excerpt.IndexCache()
    engine.tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
    tmpl.excerpts = engine
    return tmpl


def add(template, messages, question, *, replay=False, padding=8600, budget=65536, remove=None):
    request = ChatCompletionRequest(
        messages=[
            dict(role="system", content=" background" * padding),
            dict(role="user", content="자료 확인해줘."),
            *messages,
            dict(role="assistant", content="확인했습니다."),
            dict(role="user", content=question),
        ],
        session_id="comparisons",
        max_tokens=512,
    )
    before = request.model_dump()
    original = template.render(request.messages)
    prefix, suffix = original.rsplit(USER, 1)
    if remove:
        prefix = prefix.replace(remove, "removed", 1)
    ids = [14, 134, 808, 40]
    parts = [{"text": prefix}, {"ids": ids}, {"text": USER + suffix}]
    prompt = PromptInput(segments=parts) if replay else PromptInput(text=prefix + USER + suffix)
    token = _excerpt.active_request.set(_excerpt.request_context(request, budget + 512))
    try:
        out = _excerpt.with_excerpt(template, prompt)
    finally:
        _excerpt.active_request.reset(token)
    assert request.model_dump() == before
    if replay:
        assert out.segments[0] is parts[0] and out.segments[1]["ids"] is ids
        assert parts[-1]["text"] == USER + suffix
        result = out.segments[-1]["text"]
    else:
        assert out.text.startswith(prefix)
        result = out.text[len(prefix) :]
    assert result.endswith(suffix)
    if out is prompt:
        return "", ""
    assert len(template.excerpts._encode(result).ids) <= _excerpt._MAX_TAIL
    tools, user = result.removesuffix(suffix).split(USER)
    return tools, user


@pytest.mark.parametrize("replay", [False, True])
@pytest.mark.parametrize(
    "question",
    [
        ASK,
        "기존 배송표와 수정 배송표에서 서울 배송일이 며칠 변경됐어?",
        "두 파일의 서울 배송일을 비교해 줘.",
        "Compare 서울 배송일 in 기존.txt and 수정.txt.",
        "기존.txt와 수정.txt의 서울 배송일은?",
    ],
)
def test_two_reads_keep_original_framing_and_labels(template, replay, question):
    tools, user = add(template, pair(), question, replay=replay)
    assert not user
    assert tools.count("<|start|>tool read.read<|message|>") == 2
    assert tools.count("</tool_output><|eot|>") == 2
    assert "[도구 결과 발췌: 기존.txt]\n1: 서울 배송일 9월 18일" in tools
    assert "[도구 결과 발췌: 수정.txt]\n1: 서울 배송일 9월 21일" in tools
    assert "부산" not in tools


@pytest.mark.parametrize("replay", [False, True])
def test_comparison_across_roles_keeps_tool_data_out_of_user_text(template, replay):
    tools, user = add(
        template,
        paste(OLD) + exchange("수정.txt", NEW, "b"),
        "붙여 넣은 표와 수정.txt의 서울 배송일을 비교해줘.",
        replay=replay,
    )
    assert "9월 18일" in user and "[원문 발췌]" in user and "9월 21일" not in user
    assert "9월 21일" in tools and "수정.txt" in tools and "9월 18일" not in tools


def test_separate_pastes_have_two_distinct_sources(template):
    tools, user = add(template, paste(OLD) + paste(NEW), "두 표에서 서울 배송일을 비교해줘.")
    assert not tools and user.count("[원문 발췌]") == 2
    assert "사용자 자료 1" in user and "사용자 자료 2" in user
    assert user.index("9월 18일") < user.index("9월 21일")


def test_per_file_subquestions_do_not_leak_between_sources(template):
    tools, _ = add(
        template, pair(), "수정.txt의 부산 배송일과 기존.txt의 서울 배송일은 각각 언제야?"
    )
    assert tools.index("10월 9일") < tools.index("9월 18일")
    assert "10월 2일" not in tools and "9월 21일" not in tools
    reads = exchange("A.csv", "id,amount\nAX722,31\nBX824,19", "a") + exchange(
        "B.json", '[{"id":"AX722","amount":7},{"id":"BX824","amount":13}]', "b"
    )
    tools, _ = add(template, reads, "A.csv에서 AX722 금액과 B.json의 BX824 금액을 비교해줘")
    assert "id,amount" in tools and "AX722,31" in tools and '"amount":13' in tools
    assert "BX824,19" not in tools and '"amount":7' not in tools


def test_three_named_sources_with_unrelated_history(template):
    history = pair() + exchange("extra.txt", "서울 배송일 12월", "c")
    history += exchange("final.txt", "서울 배송일 11월", "d")
    tools, user = add(template, history, "기존.txt, 수정.txt, final.txt의 서울 배송일은 각각?")
    assert tools.count("[도구 결과 발췌: ") == 3
    assert "11월" in tools and "12월" not in tools and not user


def test_no_half_answers_or_surprise_comparisons(template):
    assert add(template, pair(), "서울 배송일은?") == ("", "")
    assert add(template, pair(), ASK, remove=NEW, replay=True) == ("", "")
    assert add(template, pair(), ASK, budget=8750) == ("", "")
    assert add(template, pair(), ASK, padding=1000) == ("", "")
    assert add(template, pair(), ASK + " 정말" * 180) == ("", "")
    assert add(template, pair(), "기존.txt와 missing.txt의 서울 배송일 비교") == ("", "")
    stale = pair() + exchange("수정.txt", "ok", "edit", name="edit")
    assert add(template, stale, ASK) == ("", "")
    three = pair() + exchange("extra.txt", "서울 배송일 12월", "c")
    assert add(template, three, "두 파일에서 서울 배송일 비교해줘") == ("", "")
    wrong = exchange("기존.txt", OLD, "a") + exchange("수정.txt", "부산 배송일 5월", "b")
    assert add(template, wrong, ASK) == ("", "")
    assert add(template, pair(), "붙여넣은 표와 수정.txt의 서울 배송일을 비교해줘.") == ("", "")
    tools, _ = add(template, three, "수정.txt에서 서울 배송일은?")
    assert "9월 21일" in tools and tools.count("[도구 결과 발췌: ") == 1


@pytest.mark.parametrize(
    "question",
    [
        "기존 배송표와 수정 배송표에서 서울 배송일이 며칠 바뀌었어?",
        "Compare the 서울 배송일 in both documents.",
    ],
)
def test_compare_unnamed_pasted_tables(template, question):
    tools, user = add(template, paste(OLD) + paste(NEW), question)
    assert not tools and user.count("[원문 발췌]") == 2
    assert user.index("9월 18일") < user.index("9월 21일")


def test_subjects_before_filenames(template):
    reads = exchange("A.csv", "id,amount\nAX722,31\nBX824,19", "a") + exchange(
        "B.json", '[{"id":"AX722","amount":7},{"id":"BX824","amount":13}]', "b"
    )
    for question in (
        "Compare AX722 in A.csv and BX824 in B.json.",
        "Compare the amount for AX722 from A.csv with BX824 from B.json",
    ):
        tools, _ = add(template, reads, question)
        assert "AX722,31" in tools and '"amount":13' in tools
        assert "BX824,19" not in tools and '"amount":7' not in tools
    no_second = reads[:-1] + [
        dict(role="tool", tool_call_id="b", content='[{"id":"AX722","amount":7}]')
    ]
    assert add(template, no_second, question) == ("", "")


def test_share_the_final_field_across_short_clauses(template):
    tools, _ = add(template, pair(), "기존.txt의 서울과 수정.txt의 부산 배송일을 비교해 줘")
    assert "9월 18일" in tools and "10월 9일" in tools
    assert "10월 2일" not in tools and "9월 21일" not in tools


def test_two_subjects_in_one_source(template):
    for origin in [exchange("수정.txt", NEW, "b"), paste(NEW)]:
        tools, user = add(template, origin, "서울과 부산 배송일은 각각 언제야?")
        assert "9월 21일" in tools + user and "10월 9일" in tools + user
        assert add(template, origin, "서울과 대전 배송일은 각각 언제야?") == ("", "")


def test_comparison_requires_all_requested_provenance(template):
    assert add(template, pair()[:2], "두 파일의 서울 배송일은 각각 언제야?") == ("", "")
    assert add(template, pair(), "세 파일의 서울 배송일 비교") == ("", "")
    assert add(template, pair(), "3개 파일의 서울 배송일 비교") == ("", "")
    assert add(template, pair(), "기존.txt와 수정.txt와 기존.txt의 서울 배송일 비교") == ("", "")
    assert add(template, pair(), "수정.txt와 없는.txt에서 서울 배송일은?") == ("", "")
    assert add(template, paste(OLD) + paste(NEW), "두 파일의 서울 배송일 비교") == ("", "")
    both = paste(OLD) + exchange("수정.txt", NEW, "b")
    assert add(template, both, "두 파일에서 서울 배송일 비교") == ("", "")
    tools, user = add(template, both, "붙여넣은 표와 읽은 파일의 서울 배송일을 비교해줘")
    assert "9월 18일" in user and "9월 21일" in tools
    assert add(template, both, "수정.txt에서 서울과 대전 배송일은 각각 언제야?") == ("", "")


def test_ambiguous_source_or_multiple_versions(template):
    same = exchange("/left/a.txt", OLD, "a") + exchange("/right/a.txt", NEW, "b")
    assert add(template, same, "a.txt와 /right/a.txt에서 서울 배송일 비교") == ("", "")
    tools, _ = add(template, same, "/left/a.txt와 /right/a.txt에서 서울 배송일 비교")
    assert "9월 18일" in tools and "9월 21일" in tools


def test_other_subject_with_more_field_words_is_not_the_answer(template):
    read = exchange("기존.txt", "서울 반품 기한 10월 2일\n부산 도착 예정일 9월 21일", "a")
    assert add(template, read, "부산 반품 기한은 언제야?") == ("", "")
    changed = exchange("수정.txt", "부산 반품 기한 10월 3일", "b")
    assert add(template, read + changed, "기존.txt와 수정.txt의 부산 반품 기한을 비교해줘") == (
        "",
        "",
    )
    # Even with one line per file, sharing a field name cannot change the requested subject.
    other = exchange("기존.txt", "서울 반품 기한 10월 2일", "a")
    assert add(template, other + changed, "기존.txt와 수정.txt의 부산 반품 기한을 비교해줘") == (
        "",
        "",
    )


def test_unrelated_copy_cannot_restore_a_missing_source_in_replay(template):
    question = "붙여 넣은 표와 수정.txt의 서울 배송일을 비교해줘."
    history = paste(NEW) + exchange("수정.txt", NEW, "b")
    assert add(template, history, question, remove=USER + NEW, replay=True) == ("", "")
    tools, user = add(template, history, question, replay=True)
    assert "9월 21일" in tools and "9월 21일" in user


def test_only_answer_when_each_comparison_source_is_present(template):
    reads = exchange("기존.txt", OLD, "a") + exchange("수정.txt", OLD, "b")
    assert add(template, reads, ASK, remove=OLD, replay=True) == ("", "")
    tools, _ = add(template, reads, ASK, replay=True)
    assert tools.count("9월 18일") == 2


def test_same_pasted_source_needs_two_user_messages(template):
    question = "두 표에서 서울 배송일 비교해줘"
    history = paste(OLD) + paste(OLD)
    assert add(template, history, question, remove=OLD, replay=True) == ("", "")
    _, user = add(template, history, question)
    assert user.count("9월 18일") == 2


@pytest.mark.parametrize("replay", [False, True])
def test_requested_subject_must_match_each_distinct_file_clause(template, replay):
    reads = exchange("기존.txt", "서울 반품 기한 10월 2일", "a") + exchange(
        "수정.txt", "부산 반품 기한 10월 3일", "b"
    )
    for question in (
        "기존.txt의 서울 반품 기한과 수정.txt의 광주 반품 기한은 각각 언제야?",
        "기존.txt의 광주 반품 기한과 수정.txt의 부산 반품 기한은 각각 언제야?",
        "기존.txt와 수정.txt에서 광주 반품 기한을 비교해줘.",
    ):
        assert add(template, reads, question, replay=replay) == ("", "")
    tools, _ = add(
        template,
        reads,
        "기존.txt의 서울 반품 기한과 수정.txt의 부산 반품 기한은 각각 언제야?",
        replay=replay,
    )
    assert "서울 반품 기한 10월 2일" in tools and "부산 반품 기한 10월 3일" in tools
