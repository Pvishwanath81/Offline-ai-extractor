"""Tests for src/transformation/schema.py"""
import json
import tempfile
from pathlib import Path

import pytest

from src.transformation.schema import SchemaRegistry, validate_against_schema


@pytest.fixture
def tmp_schemas_dir(tmp_path: Path) -> Path:
    """Write minimal test schemas into a temp directory."""
    schema = {
        "title": "Invoice",
        "type": "object",
        "required": ["invoice_number", "total_amount", "vendor_name", "line_items", "invoice_date"],
        "properties": {
            "invoice_number": {"type": "string"},
            "invoice_date": {"type": "string"},
            "vendor_name": {"type": "string"},
            "total_amount": {"type": "number"},
            "line_items": {"type": "array", "items": {"type": "object"}},
        },
    }
    (tmp_path / "invoice.json").write_text(json.dumps(schema))
    (tmp_path / "receipt.json").write_text(json.dumps({
        "title": "Receipt", "type": "object",
        "required": ["merchant_name", "transaction_date", "total_amount", "items"],
        "properties": {
            "merchant_name": {"type": "string"},
            "transaction_date": {"type": "string"},
            "total_amount": {"type": "number"},
            "items": {"type": "array", "items": {"type": "object"}},
        }
    }))
    (tmp_path / "resume.json").write_text(json.dumps({
        "title": "Resume", "type": "object",
        "required": ["full_name", "skills", "work_experience"],
        "properties": {
            "full_name": {"type": "string"},
            "skills": {"type": "array", "items": {"type": "string"}},
            "work_experience": {"type": "array", "items": {"type": "object"}},
        }
    }))
    (tmp_path / "generic.json").write_text(json.dumps({
        "title": "Generic", "type": "object",
        "required": ["title", "summary", "key_entities"],
        "properties": {
            "title": {"type": "string"},
            "summary": {"type": "string"},
            "key_entities": {"type": "array", "items": {"type": "string"}},
        }
    }))
    return tmp_path


def test_schema_registry_loads_invoice(tmp_schemas_dir):
    reg = SchemaRegistry(tmp_schemas_dir)
    schema = reg.get_schema("invoice")
    assert schema["title"] == "Invoice"


def test_schema_registry_caches(tmp_schemas_dir):
    reg = SchemaRegistry(tmp_schemas_dir)
    s1 = reg.get_schema("invoice")
    s2 = reg.get_schema("invoice")
    assert s1 is s2  # same object = cached


def test_schema_registry_raises_unknown(tmp_schemas_dir):
    reg = SchemaRegistry(tmp_schemas_dir)
    with pytest.raises(ValueError):
        reg.get_schema("foobar")


def test_validate_valid_invoice(tmp_schemas_dir):
    reg = SchemaRegistry(tmp_schemas_dir)
    schema = reg.get_schema("invoice")
    data = {
        "invoice_number": "INV-001",
        "invoice_date": "2024-01-15",
        "vendor_name": "Acme Corp",
        "total_amount": 500.00,
        "line_items": [{"description": "Widget", "quantity": 10, "unit_price": 50.0, "amount": 500.0}],
    }
    errors = validate_against_schema(data, schema)
    assert errors == []


def test_validate_missing_required_field(tmp_schemas_dir):
    reg = SchemaRegistry(tmp_schemas_dir)
    schema = reg.get_schema("invoice")
    data = {
        "invoice_number": "INV-001",
        # missing total_amount, vendor_name, line_items, invoice_date
    }
    errors = validate_against_schema(data, schema)
    assert len(errors) > 0


def test_validate_wrong_type(tmp_schemas_dir):
    reg = SchemaRegistry(tmp_schemas_dir)
    schema = reg.get_schema("invoice")
    data = {
        "invoice_number": "INV-001",
        "invoice_date": "2024-01-15",
        "vendor_name": "Acme",
        "total_amount": "five hundred",  # should be number
        "line_items": [],
    }
    errors = validate_against_schema(data, schema)
    assert any("total_amount" in e for e in errors)
