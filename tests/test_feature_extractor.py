"""Tests for src/processing/feature_extractor.py"""
import pytest
from src.processing.feature_extractor import extract_features


def test_extracts_emails():
    text = "Contact us at support@example.com or sales@company.org"
    features = extract_features(text)
    assert "support@example.com" in features.emails
    assert "sales@company.org" in features.emails


def test_extracts_currency_amounts():
    text = "Total: $1,234.56  Tax: $98.00  EUR 200.00"
    features = extract_features(text)
    assert len(features.currency_amounts) >= 1


def test_extracts_dates():
    text = "Invoice Date: 2024-01-15 and due January 31, 2024"
    features = extract_features(text)
    assert len(features.dates) >= 1


def test_detects_invoice_keywords():
    text = "INVOICE\nInvoice Number: INV-001\nBill To: Customer\nDue Date: 2024-02-01"
    features = extract_features(text)
    hits = features.keyword_hits.get("invoice", [])
    assert len(hits) > 0


def test_detects_receipt_keywords():
    text = "RECEIPT\nSubtotal $10.00\nThank you for shopping with us!"
    features = extract_features(text)
    hits = features.keyword_hits.get("receipt", [])
    assert len(hits) > 0


def test_detects_resume_keywords():
    text = "Resume\nSkills: Python, SQL\nEducation: B.Sc. Computer Science\nWork Experience: Engineer"
    features = extract_features(text)
    hits = features.keyword_hits.get("resume", [])
    assert len(hits) > 0


def test_counts_words_and_lines():
    text = "Hello World\nFoo Bar\nBaz"
    features = extract_features(text)
    assert features.word_count == 5
    assert features.line_count == 3


def test_empty_text():
    features = extract_features("")
    assert features.emails == []
    assert features.currency_amounts == []
    assert features.dates == []
    assert features.word_count == 0


def test_to_dict_serializable():
    import json
    features = extract_features("Invoice $100.00 test@example.com 2024-01-01")
    d = features.to_dict()
    # Should be JSON-serializable without errors
    json.dumps(d)
    assert "emails" in d
    assert "currency_amounts" in d
