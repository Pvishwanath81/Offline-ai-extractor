#!/usr/bin/env python3
"""One-command setup for the Offline AI Structured Data Extractor.

Run this once after `pip install -r requirements.txt`:

    python setup.py

It will, on Debian/Ubuntu:
  1. Install missing system packages (git, cmake, build-essential, ffmpeg,
     tesseract-ocr) via apt-get, prompting for sudo if needed.
  2. Clone and build whisper.cpp (CPU speech-to-text engine) into
     ./whisper.cpp/
  3. Download the default Whisper ggml model (base.en, ~140MB) if missing.
  4. Rewrite config.yaml so `whisper.binary_path` / `whisper.model_path`
     point at the binary/model that were just built/downloaded.
  5. Check whether Ollama is installed and print a hint if not (Ollama
     itself is left to the user, since it needs its own install script and
     a model pull that can be several GB).
  6. Print a final summary of what is / isn't ready.

Safe to re-run: every step is skipped if its output already exists, unless
you pass --force-rebuild-whisper.

Options:
    --model NAME            Whisper ggml model to fetch (default: base.en)
                             e.g. tiny.en, base.en, small.en, medium.en
    --skip-system-packages  Don't attempt `apt-get install` (assume already
                             installed / installed via another method)
    --force-rebuild-whisper Rebuild whisper.cpp even if a binary exists
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.dependency_setup import (  # noqa: E402
    DEFAULT_WHISPER_MODEL,
    SetupError,
    check_ollama,
    install_system_packages,
    missing_system_commands,
    os_summary,
    setup_whisper_cpp,
    update_whisper_config,
    whisper_paths,
    which,
)


def _hr(title: str) -> None:
    print()
    print(f"── {title} " + "─" * max(0, 60 - len(title)))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", default=DEFAULT_WHISPER_MODEL)
    parser.add_argument("--skip-system-packages", action="store_true")
    parser.add_argument("--force-rebuild-whisper", action="store_true")
    args = parser.parse_args()

    print("Offline AI Structured Data Extractor — setup")
    print(f"Detected OS: {os_summary()}")
    print(f"Project root: {PROJECT_ROOT}")

    # ── 1. System packages (ffmpeg / tesseract, plus whisper.cpp build deps) ─
    _hr("System packages")
    missing = missing_system_commands()
    if missing:
        print(f"Missing commands: {', '.join(missing)}")
        if args.skip_system_packages:
            print("Skipping install (--skip-system-packages). "
                  "Make sure these are available before running the app.")
        else:
            try:
                for line in install_system_packages(missing):
                    print(line)
            except SetupError as exc:
                print(f"ERROR installing system packages: {exc}")
                print("You can install manually and re-run with "
                      "--skip-system-packages.")
    else:
        print("All required system commands already present "
              "(git, cmake, make, g++, ffmpeg, tesseract, curl).")

    # ── 2-4. whisper.cpp: clone, build, model, config.yaml ───────────────────
    _hr("whisper.cpp (speech-to-text engine)")
    binary_path = model_path = None
    try:
        for line in setup_whisper_cpp(
            PROJECT_ROOT, model=args.model, force_rebuild=args.force_rebuild_whisper
        ):
            if line.startswith("DONE:"):
                binary_str, model_str = line[len("DONE:"):].split("|", 1)
                binary_path, model_path = Path(binary_str), Path(model_str)
            else:
                print(line)
    except SetupError as exc:
        print(f"ERROR setting up whisper.cpp: {exc}")
        print("Audio/video transcription will remain disabled until this "
              "is resolved. PDF/image extraction will still work.")

    if binary_path and model_path:
        _hr("Updating config.yaml")
        config_path = PROJECT_ROOT / "config.yaml"
        try:
            update_whisper_config(config_path, binary_path, model_path)
            print(f"✅ config.yaml whisper.binary_path -> "
                  f"{binary_path.relative_to(PROJECT_ROOT)}")
            print(f"✅ config.yaml whisper.model_path  -> "
                  f"{model_path.relative_to(PROJECT_ROOT)}")
        except SetupError as exc:
            print(f"⚠️  Could not update config.yaml automatically: {exc}")
            print(f"    Please set these by hand:\n"
                  f"    whisper.binary_path: \"{binary_path}\"\n"
                  f"    whisper.model_path: \"{model_path}\"")

    # ── 5. Ollama check (not auto-installed: needs curl|sh + a model pull) ──
    _hr("Ollama (local LLM server)")
    ok, msg = check_ollama()
    print(("✅ " if ok else "⚠️  ") + msg)
    if not ok:
        print("  Install with:  curl -fsSL https://ollama.com/install.sh | sh")
    print("  Then pull the default model with:")
    print("    ollama pull qwen2.5:3b-instruct-q4_K_M")

    # ── Summary ───────────────────────────────────────────────────────────
    _hr("Summary")
    expected_binary, expected_model = whisper_paths(PROJECT_ROOT, args.model)
    checklist = [
        ("git/cmake/build tools", all(which(c) for c in ("git", "cmake", "make", "g++"))),
        ("ffmpeg", which("ffmpeg")),
        ("tesseract", which("tesseract")),
        ("whisper.cpp binary", expected_binary.exists()),
        ("whisper.cpp model", expected_model.exists()),
        ("ollama CLI", which("ollama")),
    ]
    for name, ok in checklist:
        print(("✅ " if ok else "❌ ") + name)

    print()
    if all(ok for _, ok in checklist):
        print("Everything is ready. Start the app with:")
        print("  ollama serve &")
        print("  streamlit run app.py")
        return 0
    else:
        print("Some components still need attention (see ❌ above).")
        print("You can re-run `python setup.py` any time — it's safe to "
              "re-run and will only redo what's missing.")
        print("The app will still start and work for whatever pipeline "
              "stages are ready (e.g. PDFs/images even without whisper.cpp).")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
