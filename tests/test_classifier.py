"""Tests for src/processing/doc_classifier.py"""
import pytest
from src.processing.doc_classifier import classify_document
from src.processing.feature_extractor import extract_features


def test_classifies_invoice():
    text = (
        "INVOICE\nInvoice Number: INV-2024-001\nBill To: Acme Corp\n"
        "Invoice Date: 2024-01-15\nDue Date: 2024-02-15\n"
        "Description   Qty   Unit Price   Amount\n"
        "Widget        10    $50.00       $500.00\n"
        "Total: $500.00"
    )
    features = extract_features(text)
    doc_type = classify_document(text, features)
    assert doc_type == "invoice"


def test_classifies_receipt():
    text = (
        "RECEIPT\nMerchant: Quick Mart\nDate: 2024-01-20\n"
        "Coffee       $3.50\nSandwich     $7.99\n"
        "Subtotal     $11.49\nTax          $1.03\n"
        "Total        $12.52\nCash Tender  $20.00\nChange Due   $7.48\n"
        "Thank you for shopping with us!"
    )
    features = extract_features(text)
    doc_type = classify_document(text, features)
    assert doc_type == "receipt"


def test_classifies_resume():
    text = (
        "Jane Smith\njane@example.com | (555) 123-4567\n\n"
        "PROFESSIONAL SUMMARY\nExperienced software engineer with 5 years in Python.\n\n"
        "SKILLS\nPython, Django, REST APIs, Docker\n\n"
        "WORK EXPERIENCE\nSenior Engineer — TechCorp (2020-Present)\n"
        "Built scalable microservices.\n\n"
        "EDUCATION\nB.Sc. Computer Science — State University (2019)"
    )
    features = extract_features(text)
    doc_type = classify_document(text, features)
    assert doc_type == "resume"


def test_classifies_generic_for_ambiguous_text():
    text = "The quick brown fox jumps over the lazy dog. This is a sample document."
    features = extract_features(text)
    doc_type = classify_document(text, features)
    assert doc_type == "generic"


def test_returns_one_of_valid_types():
    from src.processing.doc_classifier import VALID_DOC_TYPES
    for text in ["INVOICE", "RECEIPT", "Resume", "Random text"]:
        features = extract_features(text)
        doc_type = classify_document(text, features)
        assert doc_type in VALID_DOC_TYPES
