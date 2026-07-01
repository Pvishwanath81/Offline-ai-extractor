# Offline AI Structured Data Extractor

A 100% offline, production-quality pipeline that ingests PDFs, images, audio,
and video, extracts text, classifies the document, and uses a **local**
quantized LLM served by [Ollama](https://ollama.com) to transform unstructured
text into validated, predefined JSON schemas (invoices, receipts, resumes,
generic documents). All inference, OCR, and speech-to-text run locally with
no calls to OpenAI, Gemini, Claude-API, Groq, or any other external service.

---

## 1. Why this architecture

| Stage | Tool | Reason |
|---|---|---|
| PDF text | PyMuPDF (`fitz`) | Fastest pure-C PDF parser available in Python, works fully offline, handles text + embedded images. |
| Image OCR | Tesseract (`pytesseract`) | Mature, CPU-only OCR engine, no GPU/network needed. |
| Audio/Video transcription | `whisper.cpp` (via `pywhispercpp` or CLI binary) | A C++ re-implementation of OpenAI Whisper that runs quantized models efficiently on CPU — dramatically faster and lighter than the PyTorch Whisper. |
| Video → Audio | FFmpeg | Industry standard, offline, used only to extract/transcode the audio track before whisper.cpp. |
| Text → JSON | **Ollama + local SLM** | See section 2. |
| Storage | SQLite | Zero-config, file-based, fully offline, ACID, ships with Python (`sqlite3`). |
| UI | Streamlit | Fast to build a polished local web UI, no external CDN dependency required for core function. |

## 2. Choice of local model (configurable)

**Default recommended model: `qwen2.5:3b-instruct-q4_K_M`**

Reasoning:

* **Instruction-tuned + strong JSON/structured-output behavior** — Qwen2.5-Instruct
  models are explicitly trained with function-calling/structured-output data,
  which makes them noticeably more reliable than generic base models at
  emitting syntactically valid JSON that matches a schema.
* **3B parameters at Q4_K_M quantization** runs comfortably on a 4–8 GB RAM
  CPU-only laptop at usable tokens/sec (typically 10-25 tok/s on a modern
  4-core CPU), which is the target hackathon environment (no GPU assumed).
* **Good multilingual + numeric reasoning** for extracting amounts, dates,
  totals from invoices/receipts.
* Smaller alternatives (`qwen2.5:0.5b`, `phi3:mini`) are even faster but lose
  reliability on multi-field schema extraction; larger ones (`qwen2.5:7b`,
  `llama3.1:8b`) are more accurate but roughly 2-3x slower on CPU — a poor
  fit for an interactive, "every document is a fresh request" pipeline.

The model is **never hard-coded** — it is read from `config.yaml` /
`OLLAMA_MODEL` env var, so any locally pulled Ollama model can be swapped in:

```yaml
ollama:
  model: "qwen2.5:3b-instruct-q4_K_M"   # default / config-file preference
  fallback_model: "qwen2.5:1.5b-instruct-q4_K_M"
  host: "http://localhost:11434"
  temperature: 0.0
  num_ctx: 4096
  timeout_seconds: 120
```

### Automatic model discovery (no config editing required)

On every startup the app queries `ollama list` (via the local REST API at
`http://localhost:11434/api/tags`) and **populates a dropdown in the
sidebar** with every model currently installed on your machine.

* **No internet access is needed at runtime** — discovery is a local HTTP
  call to the Ollama daemon.
* **The sidebar dropdown is the primary way to switch models.** Select any
  installed model and it takes effect for the next extraction without
  restarting the app or editing any file.
* The list is **cached for the session**. Click **"🔄 Refresh models"** in
  the sidebar to re-query Ollama after pulling a new model.
* Each entry in the dropdown shows the model name plus size, parameter
  count, and quantization level (e.g. `qwen2.5:3b-instruct-q4_K_M
  (3.1B, Q4_K_M, 2.0 GB)`) so you can make an informed choice without
  leaving the app.
* The selected model is stored in **Streamlit session state** and used for
  every pipeline call (ingestion → LLM extraction → cache key) in that
  browser session. Closing and re-opening the tab resets to the auto-
  resolved default.

**Fallback behaviour when the configured model is unavailable:**

| Situation | What happens |
|-----------|-------------|
| Configured model (`config.yaml`) is installed | It is pre-selected; no warning shown. |
| Configured model is **not** installed but other models are | First installed model is selected automatically; a **yellow warning banner** explains what happened and shows the `ollama pull` command to fix it. |
| **No models installed at all** | A red error banner is shown; the extraction button is still rendered but the pipeline surfaces a clear error message rather than crashing. |
| Ollama server is not running | Same red banner; no crash. |

**To change the default** that config resolution prefers, either:

```bash
# Option A: env var (no file edit needed)
OLLAMA_MODEL=llama3.2:3b streamlit run app.py

# Option B: edit config.yaml
ollama:
  model: "llama3.2:3b"
```

Either way, if the specified model is not installed the app falls back
gracefully instead of crashing.

## 3. Pipeline overview

```
File ─▶ Ingestion ─▶ Cleaning/Normalization ─▶ Feature Extraction
                                                     │
                                          Document Type Detection
                                                     │
                                     Schema Selection (invoice/receipt/
                                       resume/generic)
                                                     │
                              Ollama LLM (local) ──▶ Raw JSON
                                                     │
                              JSON Validation + Auto-Repair
                                                     │
                                   SQLite Storage (metadata,
                                  JSON result, history, cache)
                                                     │
                                       Streamlit UI (view/
                                  search/filter/export/monitor)
```

Every document is hashed (SHA-256) before processing; if the same file (by
hash) was already processed with the same model/schema, the cached JSON
result is returned instantly instead of re-running OCR/LLM inference.

## 4. Project layout

```
offline_ai_extractor/
├── app.py                       # Streamlit entrypoint
├── setup.py                     # One-command automated setup (whisper.cpp etc.)
├── setup.sh                     # Thin shell wrapper around setup.py
├── config.yaml                  # All tunables (model, paths, limits)
├── requirements.txt
├── README.md
├── data/                        # SQLite DB + raw uploaded files live here
├── cache/                       # Cached intermediate text / json
├── logs/                        # Rotating log files
├── exports/                     # CSV / JSON exports written here
├── schemas/                     # JSON Schema definitions per doc type
│   ├── invoice.json
│   ├── receipt.json
│   ├── resume.json
│   └── generic.json
├── samples/                     # Sample input files for quick testing
├── tests/                       # Pytest unit tests
└── src/
    ├── config.py                 # Loads/validates config.yaml
    ├── db/
    │   ├── models.py              # Dataclasses for DB rows
    │   └── database.py            # SQLite access layer
    ├── ingestion/
    │   ├── base.py                # IngestionResult dataclass + interface
    │   ├── pdf_ingest.py
    │   ├── image_ingest.py
    │   ├── audio_ingest.py
    │   └── video_ingest.py
    ├── processing/
    │   ├── cleaner.py             # Text normalization
    │   ├── feature_extractor.py   # Heuristic feature extraction
    │   └── doc_classifier.py      # Rule-based + keyword doc-type detector
    ├── transformation/
    │   ├── ollama_client.py       # Thin local Ollama HTTP client
    │   ├── schema.py              # Schema loading + jsonschema validation
    │   ├── json_repair.py         # Best-effort malformed-JSON repair
    │   └── extractor.py           # Orchestrates LLM call + validation + repair
    └── utils/
        ├── hashing.py             # SHA-256 file hashing + cache keys
        ├── logger.py              # Centralized rotating logger
        ├── monitor.py             # CPU/RAM/timing instrumentation
        └── dependency_setup.py    # Auto-installs whisper.cpp (used by setup.py
                                    # and the Settings tab's "Install now" button)
```

## 5. Setup (one-time, requires internet)

### Quick start (recommended) — fully automatic

On a fresh Debian/Ubuntu clone, this is the entire setup:

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python setup.py    # or: ./setup.sh
```

`python setup.py` does everything by itself:

1. Installs any missing system packages via `apt-get`
   (`git`, `cmake`, `build-essential`, `ffmpeg`, `tesseract-ocr`) — asking
   for `sudo` only if it isn't already running as root.
2. Clones and builds **whisper.cpp** from source into `./whisper.cpp/`
   (CMake build, produces `whisper.cpp/build/bin/whisper-cli`).
3. Downloads the default `base.en` Whisper ggml model (~140MB) into
   `whisper.cpp/models/`.
4. Rewrites `config.yaml` so `whisper.binary_path` / `whisper.model_path`
   point at exactly what was just built/downloaded — **no manual path
   editing required**.
5. Checks whether Ollama is installed and prints the install/pull commands
   if it isn't (Ollama has its own installer and a multi-GB model pull, so
   it's reported rather than silently auto-run).
6. Prints a ✅/❌ checklist summary so you know exactly what's ready.

It's idempotent — safe to re-run any time (`python setup.py`); it only
redoes whatever is missing. Useful flags:

```bash
python setup.py --model small.en        # use a different Whisper model size
python setup.py --skip-system-packages  # don't touch apt (already installed)
python setup.py --force-rebuild-whisper # rebuild whisper.cpp from scratch
```

If whisper.cpp still isn't set up when you launch the app (e.g. you skipped
`setup.py`), open the **⚙️ Settings** tab in the running app — it detects
the missing binary/model and shows an **"🔧 Install whisper.cpp now"**
button that runs the same automated install in the background with a live
log, instead of just failing silently.

Once Ollama is installed, pull a model:

```bash
ollama pull qwen2.5:3b-instruct-q4_K_M
```

### Manual setup (alternative)

If you'd rather do each step by hand, or you're on a non-Debian system:

```bash
# 1. Install system dependencies
sudo apt-get install -y tesseract-ocr ffmpeg git cmake build-essential

# 2. Install Ollama (https://ollama.com/download) and pull the model
curl -fsSL https://ollama.com/install.sh | sh
ollama pull qwen2.5:3b-instruct-q4_K_M

# 3. Install whisper.cpp (one-time, builds a local CLI binary)
git clone https://github.com/ggml-org/whisper.cpp
cd whisper.cpp
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j --config Release
bash ./models/download-ggml-model.sh base.en
cd ..
# Current whisper.cpp produces `whisper.cpp/build/bin/whisper-cli` (older
# releases produced a binary named `main` instead). Put whichever path you
# get into config.yaml under `whisper.binary_path` / `whisper.model_path`.

# 4. Python dependencies
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

After this one-time setup, **disconnect from the internet** — every
subsequent run (`streamlit run app.py`) works fully offline, because Ollama,
Tesseract, FFmpeg and whisper.cpp all run as local processes.

## 6. Running

```bash
ollama serve &           # local inference server (offline, localhost only)
streamlit run app.py
```

Open the printed local URL (e.g. `http://localhost:8501`).

## 7. Running tests

```bash
pytest -v
```

Tests cover text cleaning, hashing/caching, JSON repair, schema validation,
and the SQLite storage layer. Tests that would require a running Ollama
server or binary OCR tools are mocked so `pytest` works without any external
services.

## 8. Features

* Drag-and-drop **and** batch multi-file upload in the Streamlit UI.
* Automatic document-type detection (invoice / receipt / resume / generic)
  with manual override.
* Live JSON viewer with syntax highlighting + schema validation badge.
* Search & filter across all historical extractions (by filename, doc type,
  date range, free-text JSON search).
* Export results as JSON or CSV (single record or full filtered table).
* Built-in SQLite browser tab (run ad-hoc read-only SQL against the local DB).
* SHA-256 file-hash based caching — identical files are never reprocessed.
* Resource dashboard: CPU%, RAM (MB), per-stage wall-clock time, LLM
  inference time, cache hit/miss counters — all visible in the UI sidebar.
* Graceful, user-visible error handling at every pipeline stage (a failure
  in OCR/whisper/Ollama never crashes the whole app — it is logged and
  surfaced as a friendly error card).
* Rotating file + console logging (`logs/app.log`).

## 9. Offline resiliency notes

* The app checks at startup whether `ollama serve` is reachable and whether
  the configured model is pulled; if not, it shows clear, actionable
  instructions in the UI rather than crashing.
* If `whisper.cpp` binary / model is missing, audio/video ingestion is
  disabled gracefully with an explanatory message, while PDF/image
  extraction continue to work. Run `python setup.py`, or click
  **"🔧 Install whisper.cpp now"** in the Settings tab, to install it
  without editing any config by hand.
* All network calls in the app are restricted to `localhost` (the Ollama
  server) — no other hostnames are ever contacted at runtime.

## 10. Data schema alignment

Each document type has a strict JSON Schema (`schemas/*.json`). The LLM
prompt embeds the target schema and a one-shot example. After generation,
`src/transformation/schema.py` validates the output against the JSON Schema
using `jsonschema`; on failure, `src/transformation/json_repair.py` attempts
structural repair (fixing trailing commas, unquoted keys, truncated braces,
type coercion for numbers/dates) and re-validates, retrying the LLM call
with an error-correction prompt up to `max_retries` times before falling
back to a partially-filled, clearly-flagged record (`"_validation_errors"`).
