import json

import pytest
from muse_inference._vendor.glimmer.tool_parsers.atem import AtemToolCallDetector
from muse_inference._vendor.glimmer.tool_parsers.schema import (
    ToolOutputBudget,
    ToolOutputError,
    ToolSchema,
    _ToolWorkLimit,
)


@pytest.fixture(autouse=True)
def default_mode(monkeypatch):
    monkeypatch.delenv("MUSE_STRICT_TOOL_SCHEMA", raising=False)


@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize(
    "constraint",
    [
        {
            "oneOf": [
                {"required": ["user_id"], "properties": {"user_id": {"type": "string"}}},
                {"required": ["userId"]},
            ]
        },
        {"patternProperties": {"^user_id$": {"type": "string"}}, "required": ["user_id"]},
    ],
    ids=["oneOf", "patternProperties"],
)
def test_valid_original_key_precedes_alias(monkeypatch, strict, constraint):
    if strict:
        monkeypatch.setenv("MUSE_STRICT_TOOL_SCHEMA", "1")
    schema = ToolSchema({"properties": {"userId": {"type": "integer"}}, **constraint})
    assert schema.coerce_arguments("edit", {"user_id": "003"}) == {"user_id": "003"}


def test_keys_normalized_before_coercion(monkeypatch):
    monkeypatch.setenv("MUSE_STRICT_TOOL_SCHEMA", "1")
    properties = {
        "oldText": {"type": "string"},
        "newText": {"type": "string"},
        "line_count": {"type": "integer"},
    }
    schema = ToolSchema({"properties": properties, "required": list(properties)})
    raw = {"old_text": "123", "new_text": "false", "lineCount": "03"}
    assert schema.coerce_arguments("edit", raw) == {
        "oldText": "123",
        "newText": "false",
        "line_count": 3,
    }
    assert list(raw) == ["old_text", "new_text", "lineCount"]


@pytest.mark.parametrize(
    ("properties", "raw"),
    [
        (["oldText"], {"old_text": "a", "oldText": "b"}),
        (["oldText", "old_text"], {"old_text": "a"}),
        (["userId", "userID"], {"user_id": "a"}),
        (["user_id"], {"userId": "a", "userID": "b"}),
        (["oldText"], {"old-text": "a", "old__text": "b", "oldtext": "c"}),
    ],
)
def test_preserve_ambiguous_or_unmatched_keys(properties, raw):
    schema = ToolSchema({"properties": dict.fromkeys(properties, {})})
    assert schema.coerce_arguments("edit", raw) == raw


@pytest.mark.parametrize(
    "constraint",
    [
        {"required": ["missing"]},
        {"properties": {"count": {"type": "boolean"}}},
        {"properties": {"count": {"enum": [3]}}},
    ],
)
def test_schema_feedback_and_strict_mode(monkeypatch, constraint):
    schema = ToolSchema(constraint)
    assert schema.coerce_arguments("edit", {"count": "2"}) == {"count": 2}
    monkeypatch.setenv("MUSE_STRICT_TOOL_SCHEMA", "true")
    assert schema.coerce_arguments("edit", {"count": "2"}) == {"count": 2}
    monkeypatch.setenv("MUSE_STRICT_TOOL_SCHEMA", "1")
    with pytest.raises(ToolOutputError) as exc:
        schema.coerce_arguments("edit", {"count": "2"})
    assert (exc.value.status, exc.value.code) == (502, "invalid_tool_output")


def test_validation_work_limit():
    budget = ToolOutputBudget()
    budget.remaining = 0
    with pytest.raises(_ToolWorkLimit):
        ToolSchema({}).coerce_arguments("edit", {}, budget=budget)


@pytest.mark.parametrize("value", ["[" * 10000 + "]" * 10000, "[NaN]"])
def test_invalid_json_still_blocked(value):
    with pytest.raises(ToolOutputError):
        ToolSchema({}).coerce_arguments("edit", {"items": value})


def test_broken_atem_still_blocked():
    with pytest.raises(ToolOutputError, match="no complete invocation"):
        AtemToolCallDetector().detect_and_parse(
            "<atem:function_calls></atem:function_calls>", {"edit": ToolSchema({})}
        )


def test_atem_returns_only_supplied_arguments():
    schema = ToolSchema({"properties": {"oldText": {"type": "string"}}, "required": ["newText"]})
    result = AtemToolCallDetector().detect_and_parse(
        '<atem:function_calls><atem:invoke name="edit">'
        '<atem:parameter name="old_text">123</atem:parameter>'
        "</atem:invoke></atem:function_calls>",
        {"edit": schema},
    )
    assert json.loads(result.calls[0].arguments) == {"oldText": "123"}


def test_try_valid_schema_variant_before_passing_through():
    schema = ToolSchema(
        {
            "oneOf": [
                {"properties": {"kind": {"const": "text"}, "value": {"type": "string"}}},
                {"properties": {"kind": {"const": "count"}, "value": {"type": "integer"}}},
            ]
        }
    )
    assert schema.coerce_arguments("edit", {"kind": "count", "value": "3"}) == {
        "kind": "count",
        "value": 3,
    }
