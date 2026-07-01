"""Offline AI Structured Data Extractor — Streamlit UI.

Run with:
    streamlit run app.py

Tabs:
    1. 📤 Upload & Extract   — drag-and-drop, single + batch, live progress
    2. 🔍 Search & Browse    — search/filter history, JSON viewer, delete
    3. 📊 Dashboard          — aggregate stats, resource metrics, cache stats
    4. 🗄  Database Browser  — read-only SQL console against the local SQLite DB
    5. ⚙️  Settings          — system status, model info, dependency checker
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd
import streamlit as st

# ── Project-level imports ────────────────────────────────────────────────────
from src.config import get_config
from src.db.database import Database
from src.export import records_to_csv_bytes, records_to_json_bytes, single_record_json_bytes
from src.pipeline import DocumentPipeline, PipelineResult
from src.transformation.ollama_client import LocalModel, discover_models
from src.ui_components import (
    doc_type_badge,
    error_card,
    features_panel,
    fmt_dt,
    fmt_mb,
    fmt_secs,
    json_viewer,
    metric_row,
    timing_panel,
    validation_errors_panel,
)
from src.utils.logger import get_logger

# ── Page config (must be first Streamlit call) ────────────────────────────────
st.set_page_config(
    page_title="Offline AI Extractor",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

logger = get_logger("app")

# ── Session-level singletons (cached across reruns) ──────────────────────────

@st.cache_resource(show_spinner=False)
def _load_config():
    return get_config()


@st.cache_resource(show_spinner=False)
def _load_db(db_path: str):
    return Database(Path(db_path))


@st.cache_resource(show_spinner=False)
def _load_pipeline(_config):
    db = _load_db(str(_config.paths.db_path))
    return DocumentPipeline(config=_config, db=db)


cfg = _load_config()
db: Database = _load_db(str(cfg.paths.db_path))
pipeline: DocumentPipeline = _load_pipeline(cfg)

# ── Model discovery (cached for this session, refresh button available) ───────

@st.cache_data(show_spinner=False, ttl=None)
def _fetch_models(host: str) -> list[LocalModel]:
    """Query Ollama once per session and cache the result.

    ``ttl=None`` means the value never auto-expires; the user clicks
    "Refresh models" to bust the cache manually.  This is intentional:
    we want zero network calls on every Streamlit rerun.
    """
    return discover_models(host)


def _resolve_active_model(
    models: list[LocalModel],
    configured: str,
) -> tuple[str, str | None]:
    """Return (active_model_name, warning_message_or_None).

    Resolution order:
      1. Whatever the user already chose this session (st.session_state).
      2. The model name from config.yaml/env if it appears in the local list.
      3. The first model in the local list (automatic fallback).
      4. The configured name verbatim if the list is empty (offline setup
         hasn't happened yet — the pipeline will surface a clear error).
    """
    names = [m.name for m in models]

    # Respect an explicit session choice if it's still available.
    session_choice = st.session_state.get("selected_model", "")
    if session_choice and session_choice in names:
        return session_choice, None

    # Try the configured model (loose match: ignore :latest suffix differences).
    for name in names:
        if name == configured or name.split(":")[0] == configured.split(":")[0]:
            return name, None

    # Automatic fallback to the first available model.
    if names:
        warning = (
            f"Configured model `{configured}` is not installed locally. "
            f"Automatically using `{names[0]}` instead. "
            f"To use `{configured}` run: `ollama pull {configured}`"
        )
        return names[0], warning

    # Nothing available at all.
    return configured, (
        f"⚠️ No models found in Ollama. "
        f"Pull at least one model, e.g.: `ollama pull {configured}`"
    )


# ── Sidebar ──────────────────────────────────────────────────────────────────

with st.sidebar:
    st.title("🤖 Offline AI Extractor")
    st.divider()

    # ── Model discovery & selection ───────────────────────────────────────────
    st.markdown("**🧠 Active model**")

    if st.button("🔄 Refresh models", help="Re-query Ollama for installed models"):
        _fetch_models.clear()
        # Clear the session choice so resolution runs fresh.
        st.session_state.pop("selected_model", None)
        st.rerun()

    local_models: list[LocalModel] = _fetch_models(cfg.ollama.host)
    active_model, fallback_warning = _resolve_active_model(local_models, cfg.ollama.model)

    if fallback_warning:
        st.warning(fallback_warning)

    if local_models:
        model_names = [m.name for m in local_models]
        # Build display labels that show size/quantization info.
        label_map = {m.name: m.display_label for m in local_models}

        current_index = model_names.index(active_model) if active_model in model_names else 0

        selected_name = st.selectbox(
            "Choose model",
            options=model_names,
            index=current_index,
            format_func=lambda n: label_map.get(n, n),
            help=(
                "All models shown are installed locally — no download happens here. "
                "Pull additional models offline with `ollama pull <name>`."
            ),
        )
        # Persist the choice in session state so it survives reruns.
        st.session_state["selected_model"] = selected_name
        active_model = selected_name
    else:
        st.error(
            "No local models found. Start Ollama and pull a model:\n\n"
            "```\nollama serve\nollama pull qwen2.5:3b-instruct-q4_K_M\n```"
        )
        # Keep active_model as resolved above (configured name, used only to
        # show a meaningful error when extraction is attempted).
        st.session_state["selected_model"] = active_model

    st.caption(f"Config default: `{cfg.ollama.model}`")

    st.divider()

    # ── Live resource snapshot ─────────────────────────────────────────────
    try:
        import psutil
        vm = psutil.virtual_memory()
        cpu = psutil.cpu_percent(interval=None)
        ram_used = vm.used / 1024 / 1024
        ram_total = vm.total / 1024 / 1024
        st.markdown("**Resource monitor**")
        st.progress(int(cpu), text=f"CPU {cpu:.0f}%")
        st.progress(int(vm.percent), text=f"RAM {ram_used:.0f} / {ram_total:.0f} MB")
    except Exception:
        pass

    st.divider()

    cache_stats = db.cache_stats()
    st.markdown("**Cache**")
    col_a, col_b = st.columns(2)
    col_a.metric("Hits", cache_stats.hits)
    col_b.metric("Misses", cache_stats.misses)
    st.caption(f"Entries: {cache_stats.total_entries} | Rate: {cache_stats.hit_rate:.0%}")

    st.divider()
    agg = db.aggregate_stats()
    st.markdown("**Database**")
    st.metric("Total extractions", agg["total"])

# ── Main tab layout ──────────────────────────────────────────────────────────

tab_upload, tab_search, tab_dashboard, tab_db, tab_settings = st.tabs(
    ["📤 Upload & Extract", "🔍 Search & Browse", "📊 Dashboard", "🗄 DB Browser", "⚙️ Settings"]
)

# ════════════════════════════════════════════════════════════════════════════
# TAB 1 — Upload & Extract
# ════════════════════════════════════════════════════════════════════════════

with tab_upload:
    st.header("Upload & Extract")
    st.caption(
        f"Using model: **`{active_model}`** — "
        "Supported types: PDF, PNG/JPG/TIFF, WAV/MP3 (audio), MP4/MKV (video)."
    )

    with st.expander("⚙️ Extraction options", expanded=False):
        schema_names = list(cfg.paths.schemas_dir.glob("*.json"))
        schema_options = ["auto-detect"] + [s.stem for s in sorted(schema_names)]
        forced_schema = st.selectbox("Force document schema", schema_options)
        if forced_schema == "auto-detect":
            forced_schema = None

    uploaded_files = st.file_uploader(
        "Drag & drop or click to browse",
        type=["pdf", "png", "jpg", "jpeg", "bmp", "tiff", "tif", "webp",
              "wav", "mp3", "m4a", "flac", "ogg", "mp4", "mov", "mkv", "avi", "webm"],
        accept_multiple_files=True,
    )

    if not uploaded_files:
        st.info("Upload one or more files to begin.")
    else:
        n = len(uploaded_files)
        st.success(f"{n} file(s) selected.")

        if st.button(f"▶ Extract {n} file(s) with `{active_model}`", type="primary"):
            results: list[PipelineResult] = []
            overall_bar = st.progress(0, text="Starting…")
            log_placeholder = st.empty()

            for idx, uf in enumerate(uploaded_files, start=1):
                upload_dir = cfg.paths.uploads_dir
                dest = upload_dir / uf.name
                counter = 1
                while dest.exists():
                    dest = upload_dir / f"{dest.stem}_{counter}{dest.suffix}"
                    counter += 1
                with open(dest, "wb") as fh:
                    fh.write(uf.getbuffer())

                def _cb(msg: str) -> None:
                    log_placeholder.info(f"[{idx}/{n}] {msg}")

                result = pipeline.process_file(
                    dest,
                    force_schema=forced_schema,
                    progress_cb=_cb,
                    active_model=active_model,
                )
                results.append(result)
                overall_bar.progress(idx / n, text=f"{idx}/{n} processed")

            overall_bar.empty()
            log_placeholder.empty()

            # ── Results cards ────────────────────────────────────────────────
            st.divider()
            success_count = sum(1 for r in results if r.success)
            st.markdown(f"### Results — {success_count}/{n} succeeded")

            for r in results:
                status_icon = "✅" if r.success else "❌"
                with st.expander(
                    f"{status_icon} {r.file_name}  |  {r.doc_type or '—'}  |  {fmt_secs(r.total_seconds)}",
                    expanded=r.success,
                ):
                    if not r.success:
                        error_card(r.error_message or "Unknown error")
                        continue

                    c1, c2, c3, c4 = st.columns(4)
                    c1.metric("Source type", r.source_type)
                    c2.metric("Doc type", r.doc_type)
                    c3.metric("Model", r.model_used)
                    c4.metric("Cache hit", "Yes" if r.cache_hit else "No")

                    c5, c6, c7, c8 = st.columns(4)
                    c5.metric("Inference", fmt_secs(r.inference_seconds))
                    c6.metric("Total", fmt_secs(r.total_seconds))
                    c7.metric("CPU%", f"{r.cpu_percent:.0f}%")
                    c8.metric("RAM", fmt_mb(r.ram_used_mb))

                    validation_errors_panel(r.validation_errors)

                    if r.features:
                        features_panel(r.features.to_dict())

                    stage_timings = {s.name: s.seconds for s in r.metrics.stage_timings}
                    timing_panel(stage_timings)

                    json_viewer(r.json_result, label="📄 Extracted JSON")

                    dl_json = json.dumps(r.json_result, indent=2, ensure_ascii=False).encode()
                    st.download_button(
                        "⬇ Download JSON",
                        data=dl_json,
                        file_name=f"{Path(r.file_name).stem}_extracted.json",
                        mime="application/json",
                        key=f"dl_{r.file_name}_{r.extraction_id}",
                    )

            # Batch export
            if len(results) > 1:
                st.divider()
                success_results = [r for r in results if r.success]
                if success_results:
                    batch_records = [
                        db.get_extraction(r.extraction_id)
                        for r in success_results
                        if r.extraction_id
                    ]
                    batch_records = [rec for rec in batch_records if rec]
                    col_dl1, col_dl2 = st.columns(2)
                    col_dl1.download_button(
                        "⬇ Export all as JSON",
                        data=records_to_json_bytes(batch_records),
                        file_name="batch_export.json",
                        mime="application/json",
                    )
                    col_dl2.download_button(
                        "⬇ Export all as CSV",
                        data=records_to_csv_bytes(batch_records),
                        file_name="batch_export.csv",
                        mime="text/csv",
                    )

# ════════════════════════════════════════════════════════════════════════════
# TAB 2 — Search & Browse
# ════════════════════════════════════════════════════════════════════════════

with tab_search:
    st.header("Search & Browse Extractions")

    with st.form("search_form"):
        fc1, fc2, fc3 = st.columns(3)
        search_text = fc1.text_input("Search text (filename, JSON, raw text)", "")
        doc_type_filter = fc2.selectbox("Document type", ["all", "invoice", "receipt", "resume", "generic"])
        source_type_filter = fc3.selectbox("Source type", ["all", "pdf", "image", "audio", "video"])

        fc4, fc5, fc6 = st.columns(3)
        date_from = fc4.date_input("From date", value=None)
        date_to = fc5.date_input("To date", value=None)
        success_only = fc6.checkbox("Success only", value=False)
        submitted = st.form_submit_button("🔍 Search")

    records = db.list_extractions(
        doc_type=None if doc_type_filter == "all" else doc_type_filter,
        source_type=None if source_type_filter == "all" else source_type_filter,
        search_text=search_text or None,
        date_from=str(date_from) if date_from else None,
        date_to=str(date_to) if date_to else None,
        success_only=success_only,
        limit=300,
    )

    st.caption(f"{len(records)} records found")

    if not records:
        st.info("No records match your filters.")
    else:
        table_data = [
            {
                "ID": r.id,
                "File": r.file_name,
                "Type": r.doc_type,
                "Source": r.source_type,
                "Model": r.model_used,
                "✓": "✅" if r.success else "❌",
                "Cache": "🗄" if r.cache_hit else "—",
                "Inference": fmt_secs(r.inference_seconds),
                "Total": fmt_secs(r.total_seconds),
                "Created": fmt_dt(r.created_at),
            }
            for r in records
        ]
        st.dataframe(pd.DataFrame(table_data), hide_index=True, use_container_width=True)

        col1, col2 = st.columns(2)
        col1.download_button(
            "⬇ Export filtered as JSON",
            data=records_to_json_bytes(records),
            file_name="filtered_export.json",
            mime="application/json",
        )
        col2.download_button(
            "⬇ Export filtered as CSV",
            data=records_to_csv_bytes(records),
            file_name="filtered_export.csv",
            mime="text/csv",
        )

        st.divider()
        st.subheader("Record detail viewer")
        record_ids = [r.id for r in records if r.id]
        if record_ids:
            selected_id = st.selectbox("Select record ID", record_ids)
            sel = db.get_extraction(selected_id)
            if sel:
                st.markdown(
                    f"**{sel.file_name}** — " + doc_type_badge(sel.doc_type),
                    unsafe_allow_html=True,
                )
                mc1, mc2, mc3, mc4 = st.columns(4)
                mc1.metric("Status", "Success" if sel.success else "Failed")
                mc2.metric("Model", sel.model_used)
                mc3.metric("Inference", fmt_secs(sel.inference_seconds))
                mc4.metric("Total", fmt_secs(sel.total_seconds))

                mc5, mc6, mc7, mc8 = st.columns(4)
                mc5.metric("CPU%", f"{sel.cpu_percent:.0f}%")
                mc6.metric("RAM", fmt_mb(sel.ram_used_mb))
                mc7.metric("Retries", sel.attempts)
                mc8.metric("Cache hit", "Yes" if sel.cache_hit else "No")

                validation_errors_panel(sel.validation_errors)
                json_viewer(sel.json_result, label="Extracted JSON")

                stage_timings = db.get_stage_timings(selected_id)
                timing_panel(stage_timings)

                with st.expander("📃 Raw extracted text", expanded=False):
                    st.text_area("", value=sel.raw_text[:5000], height=250, disabled=True)

                dl_col1, dl_col2, dl_col3 = st.columns(3)
                dl_col1.download_button(
                    "⬇ JSON result",
                    data=single_record_json_bytes(sel),
                    file_name=f"{Path(sel.file_name).stem}_result.json",
                    mime="application/json",
                )
                dl_col2.download_button(
                    "⬇ Full record JSON",
                    data=records_to_json_bytes([sel]),
                    file_name=f"record_{sel.id}.json",
                    mime="application/json",
                )
                if dl_col3.button("🗑 Delete this record", key=f"del_{sel.id}"):
                    db.delete_extraction(sel.id)
                    st.success("Record deleted. Refresh to update the list.")
                    st.rerun()

# ════════════════════════════════════════════════════════════════════════════
# TAB 3 — Dashboard
# ════════════════════════════════════════════════════════════════════════════

with tab_dashboard:
    st.header("📊 Dashboard")

    if st.button("🔄 Refresh metrics"):
        st.rerun()

    agg2 = db.aggregate_stats()
    cache_stats2 = db.cache_stats()

    st.subheader("Overall")
    metric_row([
        ("Total extractions", str(agg2["total"])),
        ("Successes", str(agg2["total_success"])),
        ("Failures", str(agg2["total_failure"])),
        ("Cache hits", str(agg2["cache_hits"])),
    ], num_cols=4)

    st.subheader("Performance averages")
    metric_row([
        ("Avg total time", fmt_secs(agg2["avg_total_secs"])),
        ("Avg inference time", fmt_secs(agg2["avg_inference_secs"])),
        ("Avg CPU%", f"{agg2['avg_cpu']:.1f}%"),
        ("Avg RAM", fmt_mb(agg2["avg_ram_mb"])),
    ], num_cols=4)

    st.subheader("Cache statistics")
    metric_row([
        ("Cache hits", str(cache_stats2.hits)),
        ("Cache misses", str(cache_stats2.misses)),
        ("Hit rate", f"{cache_stats2.hit_rate:.0%}"),
        ("Cached entries", str(cache_stats2.total_entries)),
    ], num_cols=4)

    if st.button("🗑 Clear cache", key="clear_cache_btn"):
        n_cleared = db.clear_cache()
        st.success(f"Cleared {n_cleared} cache entries.")
        st.rerun()

    st.divider()
    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("By document type")
        if agg2["doc_type_counts"]:
            dt_df = pd.DataFrame(
                list(agg2["doc_type_counts"].items()), columns=["Type", "Count"]
            )
            st.bar_chart(dt_df.set_index("Type"))
        else:
            st.info("No data yet.")

    with col_right:
        st.subheader("By source type")
        if agg2["source_type_counts"]:
            st_df = pd.DataFrame(
                list(agg2["source_type_counts"].items()), columns=["Type", "Count"]
            )
            st.bar_chart(st_df.set_index("Type"))
        else:
            st.info("No data yet.")

    st.divider()
    st.subheader("Recent activity (last 50)")
    recent = db.list_extractions(limit=50)
    if recent:
        timeline_data = pd.DataFrame([
            {
                "Created": r.created_at.strftime("%Y-%m-%d %H:%M"),
                "File": r.file_name,
                "Type": r.doc_type,
                "Model": r.model_used,
                "Status": "✅" if r.success else "❌",
                "Total (s)": round(r.total_seconds, 2),
                "Inference (s)": round(r.inference_seconds, 2),
                "RAM (MB)": round(r.ram_used_mb, 0),
            }
            for r in recent
        ])
        st.dataframe(timeline_data, hide_index=True, use_container_width=True)
    else:
        st.info("No extractions yet.")

# ════════════════════════════════════════════════════════════════════════════
# TAB 4 — Database Browser
# ════════════════════════════════════════════════════════════════════════════

with tab_db:
    st.header("🗄 SQLite Database Browser")
    st.caption(f"DB path: `{cfg.paths.db_path}`")
    st.info(
        "Run any **read-only** SELECT or PRAGMA statement against the local database. "
        "Write operations (INSERT, UPDATE, DELETE, DROP) are blocked."
    )

    quick_queries = {
        "All extractions (last 20)": "SELECT id, file_name, doc_type, source_type, model_used, success, total_seconds, created_at FROM extractions ORDER BY created_at DESC LIMIT 20",
        "Models used": "SELECT model_used, COUNT(*) as runs, AVG(inference_seconds) as avg_inference FROM extractions GROUP BY model_used ORDER BY runs DESC",
        "Cache entries": "SELECT cache_key, schema_name, model_used, created_at FROM result_cache ORDER BY created_at DESC LIMIT 30",
        "Stage timings for ID 1": "SELECT * FROM processing_history WHERE extraction_id = 1",
        "Aggregate by doc_type": "SELECT doc_type, COUNT(*) as n, AVG(total_seconds) as avg_secs FROM extractions GROUP BY doc_type",
        "Schema info": "PRAGMA table_info(extractions)",
    }
    quick = st.selectbox("Quick queries", ["-- custom --"] + list(quick_queries.keys()))
    default_sql = quick_queries.get(quick, "SELECT * FROM extractions LIMIT 10")

    sql_input = st.text_area("SQL", value=default_sql, height=100)

    if st.button("▶ Run query"):
        try:
            cols, rows = db.run_safe_query(sql_input)
            if rows:
                st.dataframe(
                    pd.DataFrame(rows, columns=cols),
                    hide_index=True,
                    use_container_width=True,
                )
                st.caption(f"{len(rows)} rows returned.")
            else:
                st.info("Query returned no rows.")
        except ValueError as exc:
            st.error(str(exc))
        except Exception as exc:
            st.error(f"SQL error: {exc}")

# ════════════════════════════════════════════════════════════════════════════
# TAB 5 — Settings
# ════════════════════════════════════════════════════════════════════════════

with tab_settings:
    st.header("⚙️ Settings & System Status")

    # ── Model status ──────────────────────────────────────────────────────────
    st.subheader("🧠 Ollama model status")

    col_s1, col_s2 = st.columns([2, 1])
    with col_s1:
        if local_models:
            st.success(f"✅ Ollama server reachable — {len(local_models)} model(s) installed")
        else:
            st.error(
                "❌ **No local models found.**  \n"
                "Ensure Ollama is running (`ollama serve`) and at least one "
                "model is installed (`ollama pull qwen2.5:3b-instruct-q4_K_M`)."
            )
    with col_s2:
        if st.button("🔄 Re-discover models"):
            _fetch_models.clear()
            st.session_state.pop("selected_model", None)
            st.rerun()

    if local_models:
        model_rows = [
            {
                "Model": m.name,
                "Family": m.family or "—",
                "Parameters": m.parameter_size or "—",
                "Quantization": m.quantization or "—",
                "Size (GB)": f"{m.size_gb:.2f}" if m.size_gb else "—",
                "Active": "✅" if m.name == active_model else "",
            }
            for m in local_models
        ]
        st.dataframe(pd.DataFrame(model_rows), hide_index=True, use_container_width=True)
        st.caption(f"Currently active: **`{active_model}`** — change via the sidebar dropdown.")

    st.divider()

    # ── Active configuration ──────────────────────────────────────────────────
    st.subheader("Active configuration")
    st.json({
        "active_model (session)": active_model,
        "configured_model (config.yaml)": cfg.ollama.model,
        "fallback_model": cfg.ollama.fallback_model,
        "host": cfg.ollama.host,
        "temperature": cfg.ollama.temperature,
        "num_ctx": cfg.ollama.num_ctx,
        "max_retries": cfg.ollama.max_retries,
        "max_text_chars_for_llm": cfg.processing.max_text_chars_for_llm,
        "cache_enabled": cfg.cache.enabled,
        "db_path": str(cfg.paths.db_path),
    })

    st.divider()

    # ── System dependencies ───────────────────────────────────────────────────
    st.subheader("System dependencies")

    def _check_cmd(cmd: str) -> bool:
        return shutil.which(cmd) is not None

    deps = [
        ("tesseract", _check_cmd("tesseract"), "sudo apt install tesseract-ocr"),
        ("ffmpeg", _check_cmd("ffmpeg"), "sudo apt install ffmpeg"),
        ("whisper.cpp binary", Path(cfg.whisper.binary_path).exists(),
         "Run: python setup.py  (or click 'Install whisper.cpp now' below)"),
        ("whisper model", Path(cfg.whisper.model_path).exists(),
         "Run: python setup.py  (or click 'Install whisper.cpp now' below)"),
    ]
    for dep_name, available, fix_hint in deps:
        if available:
            st.markdown(f"✅ **{dep_name}**: available")
        else:
            st.markdown(f"⚠️ **{dep_name}**: NOT found — _{fix_hint}_")

    whisper_ready = Path(cfg.whisper.binary_path).exists() and Path(cfg.whisper.model_path).exists()
    if not whisper_ready:
        st.warning(
            "Audio/video transcription is disabled until whisper.cpp is set up. "
            "You can install everything automatically instead of running commands "
            "by hand:"
        )
        if st.button("🔧 Install whisper.cpp now (clone, build, download model)"):
            from src.utils.dependency_setup import (
                SetupError,
                setup_whisper_cpp,
                update_whisper_config,
            )
            from src.config import PROJECT_ROOT, reset_config_singleton

            log_box = st.expander("Setup log", expanded=True)
            binary_path = model_path = None
            try:
                with log_box:
                    for line in setup_whisper_cpp(PROJECT_ROOT):
                        if line.startswith("DONE:"):
                            b, m = line[len("DONE:"):].split("|", 1)
                            binary_path, model_path = Path(b), Path(m)
                        else:
                            st.text(line)
                if binary_path and model_path:
                    update_whisper_config(PROJECT_ROOT / "config.yaml", binary_path, model_path)
                    st.success(
                        "✅ whisper.cpp installed and config.yaml updated. "
                        "Restart the app (or click below) to pick up the change."
                    )
                    reset_config_singleton()
                    _load_config.clear()
                    if st.button("Reload app now"):
                        st.rerun()
            except SetupError as exc:
                st.error(
                    f"Automatic install failed: {exc}\n\n"
                    "You can also run `python setup.py` from a terminal "
                    "for the same install with full logs."
                )

    st.divider()
    st.subheader("Danger zone")
    if st.button("🗑 Clear ALL cache entries", key="danger_clear_cache"):
        n = db.clear_cache()
        st.success(f"Cleared {n} cache entries.")
