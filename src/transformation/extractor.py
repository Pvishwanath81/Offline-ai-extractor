"""Orchestrates: prompt construction -> local LLM call -> JSON parse/repair
-> schema validation -> retry-with-correction loop.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

from src.transformation.json_repair import JsonRepairError, repair_and_parse_json
from src.transformation.ollama_client import (
    OllamaClient,
    OllamaModelNotFoundError,
    OllamaResponse,
    OllamaUnavailableError,
)
from src.transformation.schema import SchemaRegistry, validate_against_schema
from src.utils.logger import get_logger

logger = get_logger("transformation.extractor")

SYSTEM_PROMPT = (
    "You are a precise information-extraction engine. You read raw document "
    "text and output ONLY a single valid JSON object matching the user's "
    "schema exactly. Never include markdown formatting, code fences, or any "
    "explanatory prose before or after the JSON. If a field's value is not "
    "present in the text, use null (or an empty array for list fields). Do "
    "not invent information that is not supported by the text."
)


@dataclass
class ExtractionResult:
    success: bool
    json_data: dict = field(default_factory=dict)
    validation_errors: list[str] = field(default_factory=list)
    model_used: str = ""
    inference_seconds: float = 0.0
    attempts: int = 0
    error_message: str | None = None


def _build_prompt(document_text: str, schema: dict, schema_name: str) -> str:
    schema_str = json.dumps(schema, indent=2)
    return (
        f"Extract a '{schema_name}' record from the document text below and "
        f"return JSON that strictly matches this JSON Schema:\n\n"
        f"{schema_str}\n\n"
        f"Document text:\n"
        f"-----\n"
        f"{document_text}\n"
        f"-----\n\n"
        f"Return ONLY the JSON object, nothing else."
    )


def _build_retry_prompt(
    document_text: str, schema: dict, schema_name: str, prior_errors: list[str]
) -> str:
    base = _build_prompt(document_text, schema, schema_name)
    errors_str = "\n".join(f"- {e}" for e in prior_errors)
    return (
        f"{base}\n\n"
        f"Your previous attempt had these validation errors:\n{errors_str}\n"
        f"Fix them and return ONLY the corrected JSON object."
    )


class StructuredExtractor:
    """High-level entry point: text + schema_name -> validated JSON dict."""

    def __init__(
        self,
        ollama_client: OllamaClient,
        schema_registry: SchemaRegistry,
        model: str,
        fallback_model: str,
        temperature: float = 0.0,
        num_ctx: int = 4096,
        max_retries: int = 2,
    ) -> None:
        self._client = ollama_client
        self._schemas = schema_registry
        self._model = model
        self._fallback_model = fallback_model
        self._temperature = temperature
        self._num_ctx = num_ctx
        self._max_retries = max_retries

    def extract(
        self,
        document_text: str,
        schema_name: str,
        active_model: str | None = None,
    ) -> ExtractionResult:
        """Extract structured data from document_text using schema_name.

        Args:
            document_text: Cleaned, truncated source text.
            schema_name:   One of the JSON Schema keys (invoice/receipt/resume/generic).
            active_model:  When provided, use this exact model name and skip the
                           normal primary->fallback resolution logic.  This is the
                           value coming from the UI session-state dropdown so the
                           user choice always takes precedence over config.yaml.
        """
        schema = self._schemas.get_schema(schema_name)
        model_to_use = active_model if active_model else self._resolve_model()

        if model_to_use is None:
            return ExtractionResult(
                success=False,
                error_message=(
                    "No Ollama model is available locally. Run "
                    f"`ollama pull {self._model}` and ensure `ollama serve` is running."
                ),
            )

        prompt = _build_prompt(document_text, schema, schema_name)
        total_inference_seconds = 0.0
        last_errors: list[str] = []

        for attempt in range(1, self._max_retries + 2):  # initial try + retries
            try:
                response: OllamaResponse = self._client.generate(
                    model=model_to_use,
                    prompt=prompt,
                    system=SYSTEM_PROMPT,
                    temperature=self._temperature,
                    num_ctx=self._num_ctx,
                    format_json=True,
                )
            except (OllamaUnavailableError, OllamaModelNotFoundError) as exc:
                logger.error("Ollama call failed: %s", exc)
                return ExtractionResult(
                    success=False,
                    attempts=attempt,
                    error_message=str(exc),
                    model_used=model_to_use,
                )

            total_inference_seconds += response.inference_seconds

            try:
                parsed = repair_and_parse_json(response.text)
            except JsonRepairError as exc:
                logger.warning("JSON repair failed on attempt %s: %s", attempt, exc)
                last_errors = [f"Output was not valid JSON: {exc}"]
                prompt = _build_retry_prompt(
                    document_text, schema, schema_name, last_errors
                )
                continue

            errors = validate_against_schema(parsed, schema)
            if not errors:
                return ExtractionResult(
                    success=True,
                    json_data=parsed,
                    validation_errors=[],
                    model_used=model_to_use,
                    inference_seconds=total_inference_seconds,
                    attempts=attempt,
                )

            last_errors = errors
            logger.info(
                "Validation failed on attempt %s (%s errors); retrying if budget allows.",
                attempt,
                len(errors),
            )
            prompt = _build_retry_prompt(document_text, schema, schema_name, errors)

        # Exhausted retries: return the best-effort parsed data, flagged.
        parsed_fallback: dict = {}
        try:
            parsed_fallback = repair_and_parse_json(response.text)  # type: ignore[possibly-undefined]
        except Exception:
            parsed_fallback = {}
        parsed_fallback["_validation_errors"] = last_errors

        return ExtractionResult(
            success=False,
            json_data=parsed_fallback,
            validation_errors=last_errors,
            model_used=model_to_use,
            inference_seconds=total_inference_seconds,
            attempts=self._max_retries + 1,
            error_message="Schema validation failed after all retries; returning best-effort JSON.",
        )

    def _resolve_model(self) -> str | None:
        """Prefer the configured model; fall back to the fallback model if the
        primary isn't pulled locally; return None if neither is available."""
        if not self._client.is_server_reachable():
            return None
        if self._client.is_model_available(self._model):
            return self._model
        logger.warning(
            "Primary model '%s' not available locally; trying fallback '%s'.",
            self._model,
            self._fallback_model,
        )
        if self._client.is_model_available(self._fallback_model):
            return self._fallback_model
        return None
