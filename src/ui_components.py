"""Reusable Streamlit UI component helpers."""
from __future__ import annotations

import json
from datetime import datetime
from typing import Any

import streamlit as st


# ── Colour tokens ────────────────────────────────────────────────────────────

SUCCESS_COLOR = "#22c55e"
FAIL_COLOR = "#ef4444"
WARN_COLOR = "#f59e0b"
INFO_COLOR = "#3b82f6"
MUTED_COLOR = "#6b7280"


# ── Status badges ────────────────────────────────────────────────────────────

def status_badge(label: str, ok: bool) -> str:
    colour = SUCCESS_COLOR if ok else FAIL_COLOR
    icon = "✅" if ok else "❌"
    return f'<span style="color:{colour};font-weight:700;">{icon} {label}</span>'


def doc_type_badge(doc_type: str) -> str:
    colours = {
        "invoice": "#8b5cf6",
        "receipt": "#06b6d4",
        "resume": "#f97316",
        "generic": MUTED_COLOR,
    }
    c = colours.get(doc_type, MUTED_COLOR)
    return (
        f'<span style="background:{c};color:#fff;border-radius:4px;'
        f'padding:2px 8px;font-size:0.78rem;font-weight:600;">{doc_type.upper()}</span>'
    )


# ── Metric cards ─────────────────────────────────────────────────────────────

def metric_row(
    labels_values: list[tuple[str, str]],
    num_cols: int = 4,
) -> None:
    """Render a horizontal row of simple metric cards."""
    cols = st.columns(num_cols)
    for i, (label, value) in enumerate(labels_values):
        cols[i % num_cols].metric(label=label, value=value)


# ── JSON viewer ──────────────────────────────────────────────────────────────

def json_viewer(data: dict | list | None, label: str = "JSON Result") -> None:
    """Render a syntax-highlighted, scrollable JSON viewer."""
    if data is None:
        st.info("No JSON data available.")
        return
    pretty = json.dumps(data, indent=2, ensure_ascii=False)
    # Use Streamlit's built-in json display
    with st.expander(label, expanded=True):
        st.json(data)


# ── Error card ───────────────────────────────────────────────────────────────

def error_card(message: str, title: str = "Error") -> None:
    st.error(f"**{title}:** {message}")


def warn_card(message: str) -> None:
    st.warning(message)


# ── Ollama status panel ──────────────────────────────────────────────────────

def ollama_status_panel(status: dict) -> None:
    if status["server_reachable"]:
        st.success(f"✅ Ollama server reachable at localhost")
    else:
        st.error(
            "❌ **Ollama server not reachable.**  \n"
            "Start it in a terminal with: `ollama serve`"
        )
        return

    model = status["configured_model"]
    if status["model_available"]:
        st.success(f"✅ Model `{model}` is available locally")
    else:
        st.error(
            f"❌ Model `{model}` not found locally.  \n"
            f"Pull it with: `ollama pull {model}`"
        )

    if status["local_models"]:
        with st.expander("All locally available models", expanded=False):
            for m in status["local_models"]:
                st.code(m, language=None)


# ── Validation errors panel ──────────────────────────────────────────────────

def validation_errors_panel(errors: list[str]) -> None:
    if not errors:
        st.success("✅ JSON output is schema-valid.")
        return
    st.warning(f"⚠️ {len(errors)} schema validation warning(s):")
    for e in errors:
        st.markdown(f"- `{e}`")


# ── Features summary ─────────────────────────────────────────────────────────

def features_panel(features_dict: dict) -> None:
    with st.expander("📊 Extracted features (heuristic)", expanded=False):
        col1, col2 = st.columns(2)
        col1.metric("Words", features_dict.get("word_count", 0))
        col1.metric("Lines", features_dict.get("line_count", 0))
        col2.metric("Chars", features_dict.get("char_count", 0))
        col2.metric("Emails found", len(features_dict.get("emails", [])))
        if features_dict.get("emails"):
            st.caption("Emails: " + ", ".join(features_dict["emails"][:5]))
        if features_dict.get("currency_amounts"):
            st.caption("Amounts: " + ", ".join(features_dict["currency_amounts"][:8]))
        if features_dict.get("dates"):
            st.caption("Dates: " + ", ".join(str(d) for d in features_dict["dates"][:5]))


# ── Timing breakdown ─────────────────────────────────────────────────────────

def timing_panel(stage_timings: list[dict] | dict) -> None:
    """Render pipeline stage timings as a small table."""
    if not stage_timings:
        return
    with st.expander("⏱ Stage timings", expanded=False):
        if isinstance(stage_timings, dict):
            rows = [{"Stage": k, "Time (s)": f"{v:.3f}"} for k, v in stage_timings.items()]
        else:
            rows = [{"Stage": t["stage"], "Time (s)": f"{t['elapsed_seconds']:.3f}"} for t in stage_timings]
        import pandas as pd
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)


# ── Format helpers ───────────────────────────────────────────────────────────

def fmt_secs(seconds: float | None) -> str:
    if seconds is None:
        return "—"
    return f"{seconds:.2f}s"


def fmt_mb(mb: float | None) -> str:
    if mb is None:
        return "—"
    return f"{mb:.0f} MB"


def fmt_dt(dt: datetime | None) -> str:
    if dt is None:
        return "—"
    return dt.strftime("%Y-%m-%d %H:%M")
