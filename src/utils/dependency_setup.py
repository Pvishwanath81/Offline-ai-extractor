"""Automatic dependency installer for whisper.cpp (and a couple of system
packages), so that a fresh clone of this project is fully self-contained.

This module is intentionally standalone (no Streamlit / project-config
imports at module scope) so it can be:
  * called from the standalone `setup.py` CLI script, and
  * called from the Streamlit "Settings" tab ("Install whisper.cpp now"
    button) to satisfy requirement #5 — detect missing deps and offer to
    install them instead of just failing.

Every public function is a *generator* that yields human-readable progress
lines as it works, so callers (CLI print loop, or `st.write` in a live
expander) can show real-time progress for what are sometimes multi-minute
build/download steps.
"""
from __future__ import annotations

import platform
import re
import shutil
import subprocess
import urllib.request
from pathlib import Path
from typing import Iterator, Optional

WHISPER_REPO_URL = "https://github.com/ggml-org/whisper.cpp.git"

# Direct HF download URLs used as a fallback if the repo's own
# `models/download-ggml-model.sh` script can't run (e.g. no bash/wget/curl).
# Mirrors the mapping in whisper.cpp's models/download-ggml-model.sh.
_MODEL_BASE_URL = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main"

DEFAULT_WHISPER_MODEL = "base.en"

# System packages this project needs, keyed by the command used to detect
# whether they're already present.
APT_PACKAGE_FOR_CMD = {
    "git": "git",
    "cmake": "cmake",
    "make": "build-essential",
    "g++": "build-essential",
    "ffmpeg": "ffmpeg",
    "tesseract": "tesseract-ocr",
    "curl": "curl",
}


class SetupError(RuntimeError):
    """Raised when an automatic-setup step fails in a non-recoverable way."""


# ── helpers ──────────────────────────────────────────────────────────────────

def _run_streaming(cmd: list[str], cwd: Optional[Path] = None) -> Iterator[str]:
    """Run a command, yielding combined stdout/stderr line by line.

    Raises SetupError with the tail of the output if the command exits
    non-zero.
    """
    yield f"$ {' '.join(cmd)}"
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd) if cwd else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    tail: list[str] = []
    assert proc.stdout is not None
    for line in proc.stdout:
        line = line.rstrip("\n")
        tail.append(line)
        tail = tail[-40:]
        yield line
    proc.wait()
    if proc.returncode != 0:
        raise SetupError(
            f"Command failed ({proc.returncode}): {' '.join(cmd)}\n"
            + "\n".join(tail)
        )


def is_debian_like() -> bool:
    return shutil.which("apt-get") is not None


def which(cmd: str) -> bool:
    return shutil.which(cmd) is not None


def missing_system_commands() -> list[str]:
    """Return the list of required system commands not currently on PATH."""
    return [cmd for cmd in APT_PACKAGE_FOR_CMD if not which(cmd)]


# ── system packages ─────────────────────────────────────────────────────────

def install_system_packages(commands: list[str]) -> Iterator[str]:
    """Install the apt packages backing `commands` (Debian/Ubuntu only).

    Uses `sudo` unless already running as root. If apt-get isn't available
    (non-Debian system) this yields an explanatory message and returns
    without raising, since the caller may still be able to proceed if the
    tools are installed via another package manager.
    """
    if not commands:
        yield "All required system commands already present."
        return

    if not is_debian_like():
        yield (
            "⚠️  apt-get not found — this doesn't look like Debian/Ubuntu. "
            f"Please install manually: {', '.join(sorted(set(commands)))}"
        )
        return

    packages = sorted({APT_PACKAGE_FOR_CMD[c] for c in commands if c in APT_PACKAGE_FOR_CMD})
    if not packages:
        return

    use_sudo = shutil.which("sudo") is not None and not _running_as_root()
    prefix = ["sudo"] if use_sudo else []

    yield f"Installing system packages via apt: {', '.join(packages)}"
    try:
        yield from _run_streaming(prefix + ["apt-get", "update"])
    except SetupError as exc:
        # `apt-get update` returns a non-zero exit code if *any* configured
        # source fails/warns (duplicate entries, an unreachable third-party
        # repo, etc.), even when the repos we actually need updated fine.
        # Don't treat that as fatal — fall through to `apt-get install` and
        # let it fail on its own if the needed packages truly aren't
        # available.
        yield (
            "⚠️  'apt-get update' reported problems with one or more sources "
            "(see above) — continuing anyway, since the packages we need "
            "may still be installable from sources that updated fine."
        )
        yield f"   ({exc})"
    yield from _run_streaming(prefix + ["apt-get", "install", "-y", *packages])
    yield "✅ System packages installed."


def _running_as_root() -> bool:
    try:
        import os

        return os.geteuid() == 0
    except AttributeError:
        return False


# ── whisper.cpp ──────────────────────────────────────────────────────────────

# Approximate minimum expected file sizes (bytes) for known ggml models —
# used to detect truncated/corrupted downloads (e.g. from a dropped
# connection) so they get deleted and re-fetched instead of silently used.
# Real sizes are slightly larger; thresholds are set a bit below actual size
# to tolerate minor version differences without false-flagging good files.
_MODEL_MIN_SIZE_BYTES = {
    "tiny": 70_000_000,
    "tiny.en": 70_000_000,
    "base": 140_000_000,
    "base.en": 140_000_000,
    "small": 460_000_000,
    "small.en": 460_000_000,
    "medium": 1_400_000_000,
    "medium.en": 1_400_000_000,
    "large-v1": 2_900_000_000,
    "large-v2": 2_900_000_000,
    "large-v3": 2_900_000_000,
}
_DEFAULT_MIN_MODEL_SIZE_BYTES = 1_000_000  # fallback for unlisted model names


def whisper_paths(
    project_root: Path, model: str = DEFAULT_WHISPER_MODEL
) -> tuple[Path, Path]:
    """Return (binary_path, model_path) whisper.cpp is expected to produce
    for the given ggml model name (e.g. "base.en", "tiny.en", "small.en")."""
    whisper_dir = project_root / "whisper.cpp"
    binary_path = whisper_dir / "build" / "bin" / "whisper-cli"
    model_path = whisper_dir / "models" / f"ggml-{model}.bin"
    return binary_path, model_path


def _is_valid_model_file(path: Path, model: str) -> bool:
    """Best-effort corruption check: a model file that's suspiciously small
    almost certainly came from an interrupted/dropped download."""
    if not path.exists():
        return False
    min_size = _MODEL_MIN_SIZE_BYTES.get(model, _DEFAULT_MIN_MODEL_SIZE_BYTES)
    return path.stat().st_size >= min_size


def setup_whisper_cpp(
    project_root: Path,
    model: str = DEFAULT_WHISPER_MODEL,
    force_rebuild: bool = False,
) -> Iterator[str]:
    """Clone (or update), build, and provision a model for whisper.cpp.

    Idempotent: safe to re-run. Skips steps whose output already exists,
    unless force_rebuild=True.

    Yields progress lines. On success the final yielded line starts with
    "DONE:" followed by "<binary_path>|<model_path>". Raises SetupError on
    unrecoverable failure.
    """
    whisper_dir = project_root / "whisper.cpp"
    binary_path, model_path = whisper_paths(project_root, model)

    # 1. Required build tools
    missing = [c for c in ("git", "cmake", "make", "g++") if not which(c)]
    if missing:
        yield f"Missing build tools: {', '.join(missing)} — attempting install."
        yield from install_system_packages(missing)
        still_missing = [c for c in ("git", "cmake", "make", "g++") if not which(c)]
        if still_missing:
            raise SetupError(
                "Could not install required build tools: "
                f"{', '.join(still_missing)}. Install them manually "
                "(e.g. `sudo apt-get install -y git cmake build-essential`) "
                "and re-run setup."
            )

    # 2. Clone or update the repo
    if not whisper_dir.exists():
        yield f"Cloning whisper.cpp into {whisper_dir} ..."
        yield from _run_streaming(
            ["git", "clone", "--depth", "1", WHISPER_REPO_URL, str(whisper_dir)]
        )
    else:
        yield f"whisper.cpp already present at {whisper_dir}, pulling latest ..."
        try:
            yield from _run_streaming(["git", "pull", "--ff-only"], cwd=whisper_dir)
        except SetupError as exc:
            yield f"⚠️  git pull failed (continuing with existing checkout): {exc}"

    # 3. Build with CMake (skip if binary already built)
    if binary_path.exists() and not force_rebuild:
        yield f"✅ whisper-cli binary already built at {binary_path}"
    else:
        yield "Building whisper.cpp with CMake (this can take a few minutes) ..."
        yield from _run_streaming(
            ["cmake", "-B", "build", "-DCMAKE_BUILD_TYPE=Release"], cwd=whisper_dir
        )
        yield from _run_streaming(
            ["cmake", "--build", "build", "-j", "--config", "Release"],
            cwd=whisper_dir,
        )
        if not binary_path.exists():
            # Some older/newer layouts put the binary straight in build/ or
            # name it `main` instead of `whisper-cli`; search for it.
            found = _find_built_binary(whisper_dir)
            if found is None:
                raise SetupError(
                    f"Build finished but no whisper-cli/main binary was found "
                    f"under {whisper_dir / 'build'}."
                )
            binary_path = found
        yield f"✅ Built {binary_path}"

    # 4. Model download (skip only if a file of plausible size is present —
    #    a truncated/corrupted download from a dropped connection is treated
    #    as missing and re-fetched, not silently trusted).
    if model_path.exists() and not _is_valid_model_file(model_path, model):
        size_mb = model_path.stat().st_size // (1024 * 1024)
        yield (
            f"⚠️  {model_path} exists but is only {size_mb}MB — looks like a "
            "truncated/corrupted download (e.g. from a dropped connection). "
            "Deleting and re-downloading."
        )
        model_path.unlink()

    if model_path.exists():
        yield f"✅ Model already present at {model_path}"
    else:
        yield f"Downloading ggml model '{model}' ..."
        yield from _download_model(whisper_dir, model, model_path)
        if not _is_valid_model_file(model_path, model):
            size_mb = model_path.stat().st_size // (1024 * 1024) if model_path.exists() else 0
            raise SetupError(
                f"Downloaded model file at {model_path} is only {size_mb}MB, "
                "which looks truncated/corrupted. Re-run setup to retry the "
                "download, or download it manually (see README)."
            )
        yield f"✅ Model downloaded to {model_path}"

    binary_path.chmod(binary_path.stat().st_mode | 0o111)  # ensure +x
    yield f"DONE:{binary_path}|{model_path}"


def _find_built_binary(whisper_dir: Path) -> Optional[Path]:
    for name in ("whisper-cli", "main"):
        for candidate in whisper_dir.rglob(name):
            if candidate.is_file():
                return candidate
    return None


def _download_model(whisper_dir: Path, model: str, dest: Path) -> Iterator[str]:
    """Download a ggml model, preferring the repo's own script (handles
    checksum verification) and falling back to a direct HTTPS download.
    """
    script = whisper_dir / "models" / "download-ggml-model.sh"
    if script.exists() and (which("bash")):
        try:
            yield from _run_streaming(["bash", str(script), model], cwd=whisper_dir)
            if dest.exists():
                return
        except SetupError as exc:
            yield f"⚠️  download-ggml-model.sh failed, falling back to direct download: {exc}"

    # Fallback: direct HTTPS download via urllib (no external tool needed).
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = f"{_MODEL_BASE_URL}/ggml-{model}.bin"
    yield f"Fetching {url} ..."
    tmp_dest = dest.with_suffix(".part")
    try:
        with urllib.request.urlopen(url, timeout=60) as resp, open(tmp_dest, "wb") as fh:
            total = int(resp.headers.get("Content-Length", 0))
            downloaded = 0
            chunk_size = 1024 * 1024
            last_reported = 0
            while True:
                chunk = resp.read(chunk_size)
                if not chunk:
                    break
                fh.write(chunk)
                downloaded += len(chunk)
                if total and downloaded - last_reported > 20 * chunk_size:
                    last_reported = downloaded
                    yield f"  {downloaded // (1024 * 1024)}MB / {total // (1024 * 1024)}MB"
        tmp_dest.rename(dest)
    except Exception as exc:  # noqa: BLE001 - surface any download failure clearly
        tmp_dest.unlink(missing_ok=True)
        raise SetupError(f"Failed to download model from {url}: {exc}") from exc


# ── config.yaml patching ────────────────────────────────────────────────────

def update_whisper_config(config_path: Path, binary_path: Path, model_path: Path) -> None:
    """Rewrite only the whisper.binary_path / whisper.model_path lines in
    config.yaml, in place, preserving everything else (comments, ordering,
    other sections) exactly as-is.
    """
    text = config_path.read_text(encoding="utf-8")

    def _rel(p: Path) -> str:
        try:
            return str(p.resolve().relative_to(config_path.parent.resolve()))
        except ValueError:
            return str(p.resolve())

    new_text, n1 = re.subn(
        r'(?m)^(\s*binary_path:\s*).*$',
        lambda m: m.group(1) + f'"{_rel(binary_path)}"',
        text,
        count=1,
    )
    new_text, n2 = re.subn(
        r'(?m)^(\s*model_path:\s*).*$',
        lambda m: m.group(1) + f'"{_rel(model_path)}"',
        new_text,
        count=1,
    )
    if n1 == 0 or n2 == 0:
        raise SetupError(
            "Could not find whisper.binary_path / whisper.model_path lines "
            f"in {config_path} to update."
        )
    config_path.write_text(new_text, encoding="utf-8")


# ── misc environment checks (used by setup.py summary + app.py) ────────────

def check_ollama() -> tuple[bool, str]:
    """Best-effort check for whether the `ollama` CLI is installed."""
    if which("ollama"):
        return True, "ollama CLI found on PATH"
    return False, "ollama not found — install from https://ollama.com/download"


def os_summary() -> str:
    return f"{platform.system()} {platform.release()} ({platform.machine()})"
