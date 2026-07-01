"""Tests for src/transformation/json_repair.py"""
import pytest
from src.transformation.json_repair import repair_and_parse_json, JsonRepairError


def test_valid_json_passes_through():
    raw = '{"key": "value", "num": 42}'
    result = repair_and_parse_json(raw)
    assert result == {"key": "value", "num": 42}


def test_strips_markdown_code_fence():
    raw = '```json\n{"key": "value"}\n```'
    result = repair_and_parse_json(raw)
    assert result == {"key": "value"}


def test_strips_unterminated_code_fence():
    raw = '```json\n{"key": "value"}'
    result = repair_and_parse_json(raw)
    assert result["key"] == "value"


def test_fixes_trailing_comma_in_object():
    raw = '{"a": 1, "b": 2,}'
    result = repair_and_parse_json(raw)
    assert result == {"a": 1, "b": 2}


def test_fixes_trailing_comma_in_array():
    raw = '{"items": [1, 2, 3,]}'
    result = repair_and_parse_json(raw)
    assert result["items"] == [1, 2, 3]


def test_fixes_smart_quotes():
    raw = '\u201ckey\u201d: \u201cvalue\u201d'
    # Wrap in braces first since it becomes { "key": "value" }
    raw = '{\u201ckey\u201d: \u201cvalue\u201d}'
    result = repair_and_parse_json(raw)
    assert result == {"key": "value"}


def test_balances_missing_closing_brace():
    raw = '{"name": "Alice", "age": 30'
    result = repair_and_parse_json(raw)
    assert result["name"] == "Alice"
    assert result["age"] == 30


def test_extracts_json_from_prose():
    raw = 'Here is your result:\n{"total": 100.0}\nHope that helps!'
    result = repair_and_parse_json(raw)
    assert result["total"] == 100.0


def test_raises_on_completely_invalid():
    with pytest.raises(JsonRepairError):
        repair_and_parse_json("This is just prose with no JSON at all.")


def test_nested_object():
    raw = '{"invoice": {"number": "INV-001", "total": 500.0}}'
    result = repair_and_parse_json(raw)
    assert result["invoice"]["total"] == 500.0


def test_array_of_objects():
    raw = '{"items": [{"name": "Widget", "price": 9.99}, {"name": "Gadget", "price": 14.99}]}'
    result = repair_and_parse_json(raw)
    assert len(result["items"]) == 2


def test_removes_control_characters():
    raw = '{"key": "val\x00ue"}'
    result = repair_and_parse_json(raw)
    assert "key" in result
