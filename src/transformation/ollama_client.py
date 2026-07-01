"""Thin HTTP client for a locally running Ollama server.

Only ever talks to `host` (default `http://localhost:11434`), which is the
local Ollama daemon — no external network calls are made anywhere in this
module, satisfying the "100% offline" requirement.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import requests

from src.utils.logger import get_logger

logger = get_logger("transformation.ollama_client")


class OllamaUnavailableError(RuntimeError):
    """Raised when the local Ollama server cannot be reached."""


class OllamaModelNotFoundError(RuntimeError):
    """Raised when the configured model has not been pulled locally."""


@dataclass
class OllamaResponse:
    text: str
    inference_seconds: float
    model_used: str


@dataclass
class LocalModel:
    """Metadata for one locally installed Ollama model."""

    name: str                  # e.g. "qwen2.5:3b-instruct-q4_K_M"
    size_gb: float = 0.0       # disk size in GB (0 if unknown)
    parameter_size: str = ""   # e.g. "3.1B"
    quantization: str = ""     # e.g. "Q4_K_M"
    family: str = ""           # e.g. "qwen2"

    @property
    def display_label(self) -> str:
        """Human-friendly label shown in the UI dropdown."""
        extras: list[str] = []
        if self.parameter_size:
            extras.append(self.parameter_size)
        if self.quantization:
            extras.append(self.quantization)
        if self.size_gb:
            extras.append(f"{self.size_gb:.1f} GB")
        suffix = f" ({', '.join(extras)})" if extras else ""
        return f"{self.name}{suffix}"


def discover_models(host: str, timeout: int = 5) -> list[LocalModel]:
    """Query the local Ollama server and return every installed model.

    Returns an empty list — never raises — so callers can always handle the
    no-server / no-models case gracefully without try/except boilerplate.

    All communication is to ``host`` (localhost by default); completely offline.
    """
    host = host.rstrip("/")
    try:
        resp = requests.get(f"{host}/api/tags", timeout=timeout)
        resp.raise_for_status()
        raw_models = resp.json().get("models", [])
    except requests.RequestException as exc:
        logger.warning("discover_models: could not reach Ollama at %s — %s", host, exc)
        return []

    results: list[LocalModel] = []
    for m in raw_models:
        name = m.get("name", "")
        if not name:
            continue
        size_bytes = m.get("size", 0)
        details = m.get("details", {})
        results.append(
            LocalModel(
                name=name,
                size_gb=round(size_bytes / 1_073_741_824, 2) if size_bytes else 0.0,
                parameter_size=details.get("parameter_size", ""),
                quantization=details.get("quantization_level", ""),
                family=details.get("family", ""),
            )
        )

    results.sort(key=lambda m: m.name)
    logger.info(
        "discover_models: found %d local model(s): %s",
        len(results),
        [m.name for m in results],
    )
    return results


class OllamaClient:
    """Minimal client around Ollama's /api/generate and /api/tags endpoints."""

    def __init__(self, host: str, timeout_seconds: int = 120) -> None:
        self._host = host.rstrip("/")
        self._timeout = timeout_seconds

    def is_server_reachable(self) -> bool:
        try:
            resp = requests.get(f"{self._host}/api/tags", timeout=5)
            return resp.status_code == 200
        except requests.RequestException:
            return False

    def list_local_models(self) -> list[str]:
        """Return just the name strings of installed models."""
        return [m.name for m in discover_models(self._host)]

    def is_model_available(self, model_name: str) -> bool:
        local_models = self.list_local_models()
        normalized_target = model_name.split(":")[0]
        return any(
            m.split(":")[0] == normalized_target or m == model_name
            for m in local_models
        )

    def generate(
        self,
        model: str,
        prompt: str,
        system: str | None = None,
        temperature: float = 0.0,
        num_ctx: int = 4096,
        format_json: bool = True,
    ) -> OllamaResponse:
        """Call the local Ollama /api/generate endpoint (non-streaming)."""
        if not self.is_server_reachable():
            raise OllamaUnavailableError(
                f"Cannot reach local Ollama server at {self._host}. "
                "Start it with `ollama serve`."
            )

        payload: dict = {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": temperature, "num_ctx": num_ctx},
        }
        if system:
            payload["system"] = system
        if format_json:
            payload["format"] = "json"

        start = time.perf_counter()
        try:
            resp = requests.post(
                f"{self._host}/api/generate", json=payload, timeout=self._timeout
            )
        except requests.RequestException as exc:
            raise OllamaUnavailableError(f"Ollama request failed: {exc}") from exc
        elapsed = time.perf_counter() - start

        if resp.status_code == 404:
            raise OllamaModelNotFoundError(
                f"Model '{model}' not found locally. Run `ollama pull {model}`."
            )
        resp.raise_for_status()

        data = resp.json()
        text = data.get("response", "")
        return OllamaResponse(text=text, inference_seconds=elapsed, model_used=model)
