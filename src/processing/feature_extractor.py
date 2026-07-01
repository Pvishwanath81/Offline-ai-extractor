"""Lightweight, regex/heuristic-based feature extraction over cleaned text.

These features are cheap (no LLM call) and serve two purposes:
  1. Feed the rule-based document-type classifier.
  2. Provide quick-glance metadata in the UI without waiting for inference.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

EMAIL_RE = re.compile(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}")
PHONE_RE = re.compile(r"(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{2,4}\)?[\s.-]?){2,4}\d{2,4}")
CURRENCY_AMOUNT_RE = re.compile(
    r"(?:[$€£₹]\s?\d[\d,]*\.?\d{0,2})|(?:\d[\d,]*\.\d{2}\s?(?:USD|EUR|GBP|INR))"
)
DATE_RE = re.compile(
    r"\b(\d{1,4}[/-]\d{1,2}[/-]\d{1,4}|"
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|"
    r"Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+\d{1,2},?\s+\d{2,4})\b",
    re.IGNORECASE,
)
INVOICE_KEYWORDS = {"invoice", "bill to", "invoice number", "invoice no", "due date"}
RECEIPT_KEYWORDS = {"receipt", "subtotal", "cash tender", "change due", "thank you for shopping"}
RESUME_KEYWORDS = {
    "curriculum vitae",
    "resume",
    "work experience",
    "education",
    "skills",
    "objective",
    "professional summary",
}


@dataclass
class ExtractedFeatures:
    emails: list[str] = field(default_factory=list)
    phone_numbers: list[str] = field(default_factory=list)
    currency_amounts: list[str] = field(default_factory=list)
    dates: list[str] = field(default_factory=list)
    keyword_hits: dict[str, list[str]] = field(default_factory=dict)
    line_count: int = 0
    word_count: int = 0
    char_count: int = 0

    def to_dict(self) -> dict:
        return {
            "emails": self.emails,
            "phone_numbers": self.phone_numbers,
            "currency_amounts": self.currency_amounts,
            "dates": self.dates,
            "keyword_hits": self.keyword_hits,
            "line_count": self.line_count,
            "word_count": self.word_count,
            "char_count": self.char_count,
        }


def extract_features(text: str) -> ExtractedFeatures:
    """Run all heuristic extractors over cleaned text and return aggregated features."""
    lowered = text.lower()

    emails = sorted(set(EMAIL_RE.findall(text)))
    phones = sorted(set(m.strip() for m in PHONE_RE.findall(text) if len(m.strip()) >= 7))
    amounts = sorted(set(CURRENCY_AMOUNT_RE.findall(text)))
    dates = sorted(set(DATE_RE.findall(text)))

    keyword_hits: dict[str, list[str]] = {
        "invoice": [kw for kw in INVOICE_KEYWORDS if kw in lowered],
        "receipt": [kw for kw in RECEIPT_KEYWORDS if kw in lowered],
        "resume": [kw for kw in RESUME_KEYWORDS if kw in lowered],
    }

    return ExtractedFeatures(
        emails=emails,
        phone_numbers=phones,
        currency_amounts=amounts,
        dates=dates,
        keyword_hits=keyword_hits,
        line_count=text.count("\n") + 1 if text else 0,
        word_count=len(text.split()),
        char_count=len(text),
    )
