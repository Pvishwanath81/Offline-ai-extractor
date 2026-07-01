"""Rule-based document type detection.

Uses keyword hit counts from `feature_extractor.extract_features` plus a few
structural signals (presence of currency amounts + dates => invoice/receipt
family; presence of "education"/"experience" headers => resume) to pick the
most likely schema. Falls back to "generic" when no strong signal is found.

This is intentionally a fast, deterministic, zero-inference step — the LLM
is reserved for the structured extraction itself, not classification, to
keep CPU inference time minimal.
"""
from __future__ import annotations

from src.processing.feature_extractor import ExtractedFeatures

VALID_DOC_TYPES = ("invoice", "receipt", "resume", "generic")


def classify_document(text: str, features: ExtractedFeatures) -> str:
    """Return one of 'invoice', 'receipt', 'resume', 'generic'."""
    lowered = text.lower()
    scores = {"invoice": 0, "receipt": 0, "resume": 0, "generic": 0}

    scores["invoice"] += len(features.keyword_hits.get("invoice", [])) * 2
    scores["receipt"] += len(features.keyword_hits.get("receipt", [])) * 2
    scores["resume"] += len(features.keyword_hits.get("resume", [])) * 2

    if "invoice number" in lowered or "invoice no" in lowered:
        scores["invoice"] += 3
    if "subtotal" in lowered and "tender" in lowered:
        scores["receipt"] += 3
    if "work experience" in lowered or "professional experience" in lowered:
        scores["resume"] += 3
    if features.emails and features.phone_numbers and (
        "skills" in lowered or "education" in lowered
    ):
        scores["resume"] += 2

    if features.currency_amounts:
        scores["invoice"] += 1
        scores["receipt"] += 1

    best_type = max(scores, key=lambda k: scores[k])
    if scores[best_type] == 0:
        return "generic"
    return best_type
