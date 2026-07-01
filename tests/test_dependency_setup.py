"""Tests for src.utils.dependency_setup — the automatic whisper.cpp
installer used by setup.py and the Settings-tab 'Install now' button.
"""
from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from src.utils.dependency_setup import (
    SetupError,
    install_system_packages,
    setup_whisper_cpp,
    update_whisper_config,
    whisper_paths,
)


# ── update_whisper_config ───────────────────────────────────────────────────

def test_update_whisper_config_rewrites_only_whisper_paths(tmp_path):
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "paths:\n"
        '  data_dir: "data"\n'
        "\n"
        "whisper:\n"
        '  binary_path: "whisper.cpp/main"\n'
        '  model_path: "whisper.cpp/models/ggml-base.en.bin"\n'
        '  language: "en"\n'
        "\n"
        "tesseract:\n"
        '  cmd_path: "tesseract"\n',
        encoding="utf-8",
    )

    binary = tmp_path / "whisper.cpp" / "build" / "bin" / "whisper-cli"
    model = tmp_path / "whisper.cpp" / "models" / "ggml-base.en.bin"

    update_whisper_config(config_path, binary, model)

    new_text = config_path.read_text(encoding="utf-8")
    assert 'binary_path: "whisper.cpp/build/bin/whisper-cli"' in new_text
    assert 'model_path: "whisper.cpp/models/ggml-base.en.bin"' in new_text
    # Unrelated lines must be untouched.
    assert 'data_dir: "data"' in new_text
    assert 'cmd_path: "tesseract"' in new_text
    assert 'language: "en"' in new_text


def test_update_whisper_config_raises_if_lines_missing(tmp_path):
    config_path = tmp_path / "config.yaml"
    config_path.write_text("paths:\n  data_dir: \"data\"\n", encoding="utf-8")

    with pytest.raises(SetupError):
        update_whisper_config(config_path, Path("/tmp/bin"), Path("/tmp/model.bin"))


# ── whisper_paths ────────────────────────────────────────────────────────────

def test_whisper_paths_layout(tmp_path):
    binary, model = whisper_paths(tmp_path)
    assert binary == tmp_path / "whisper.cpp" / "build" / "bin" / "whisper-cli"
    assert model == tmp_path / "whisper.cpp" / "models" / "ggml-base.en.bin"


def test_whisper_paths_honors_requested_model_name(tmp_path):
    """Regression test: whisper_paths() used to always resolve to
    ggml-base.en.bin regardless of the requested model, silently ignoring
    --model tiny.en (etc.)."""
    binary, model = whisper_paths(tmp_path, "tiny.en")
    assert model == tmp_path / "whisper.cpp" / "models" / "ggml-tiny.en.bin"

    binary2, model2 = whisper_paths(tmp_path, "small.en")
    assert model2 == tmp_path / "whisper.cpp" / "models" / "ggml-small.en.bin"


# ── corrupted / truncated model detection ───────────────────────────────────

def test_setup_whisper_cpp_redownloads_truncated_model_file(tmp_path):
    """Regression test: a model file left behind by a dropped download (e.g.
    curl 'stream not closed cleanly') must not be silently trusted as
    'already present' — it should be detected as too small and re-fetched."""
    binary, model = whisper_paths(tmp_path)
    binary.parent.mkdir(parents=True)
    binary.write_text("#!/bin/sh\necho fake\n")
    binary.chmod(0o755)
    model.parent.mkdir(parents=True)
    # Simulate a truncated download: real ggml-base.en.bin is ~148MB.
    model.write_bytes(b"x" * 1024)

    (tmp_path / "whisper.cpp" / ".git").mkdir(parents=True, exist_ok=True)

    def fake_download(whisper_dir, model_name, dest):
        dest.write_bytes(b"y" * 200_000_000)  # simulate a valid re-download
        yield "  fetched"

    with patch("src.utils.dependency_setup.which", return_value=True), \
         patch("src.utils.dependency_setup._run_streaming", return_value=iter(["Already up to date."])), \
         patch("src.utils.dependency_setup._download_model", side_effect=fake_download) as mock_dl:
        lines = list(setup_whisper_cpp(tmp_path))

    mock_dl.assert_called_once()
    assert any("truncated/corrupted" in line for line in lines)
    assert lines[-1] == f"DONE:{binary}|{model}"
    assert model.stat().st_size == 200_000_000


# ── setup_whisper_cpp idempotency ───────────────────────────────────────────

def test_setup_whisper_cpp_skips_when_already_built(tmp_path):
    """If the binary and model already exist, no clone/build/download should
    be attempted — setup_whisper_cpp should just report success."""
    binary, model = whisper_paths(tmp_path)
    binary.parent.mkdir(parents=True)
    binary.write_text("#!/bin/sh\necho fake\n")
    binary.chmod(0o755)
    model.parent.mkdir(parents=True)
    model.write_bytes(b"0" * 150_000_000)  # large enough to pass the integrity check

    (tmp_path / "whisper.cpp" / ".git").mkdir(parents=True, exist_ok=True)

    with patch("src.utils.dependency_setup.which", return_value=True), \
         patch("src.utils.dependency_setup._run_streaming") as mock_run:
        # git pull is still attempted since the dir exists; make it a no-op.
        mock_run.return_value = iter(["Already up to date."])
        lines = list(setup_whisper_cpp(tmp_path))

    assert any("already built" in line for line in lines)
    assert any("already present" in line for line in lines)
    assert lines[-1] == f"DONE:{binary}|{model}"


def test_setup_whisper_cpp_raises_when_build_tools_missing_and_uninstallable(tmp_path):
    with patch("src.utils.dependency_setup.which", return_value=False), \
         patch("src.utils.dependency_setup.is_debian_like", return_value=False):
        with pytest.raises(SetupError):
            list(setup_whisper_cpp(tmp_path))


# ── install_system_packages: apt-get update failures shouldn't be fatal ────

def test_apt_update_failure_does_not_block_install(tmp_path):
    """A broken/duplicate third-party apt source can make `apt-get update`
    exit non-zero even though the repos we need updated fine. Installation
    should still be attempted rather than aborting outright."""
    calls = []

    def fake_run_streaming(cmd, cwd=None):
        calls.append(cmd)
        if "update" in cmd:
            raise SetupError("Command failed (100): apt-get update")
        yield "Setting up git ..."

    with patch("src.utils.dependency_setup.is_debian_like", return_value=True), \
         patch("src.utils.dependency_setup.shutil.which", return_value=None), \
         patch("src.utils.dependency_setup._run_streaming", side_effect=fake_run_streaming):
        lines = list(install_system_packages(["git"]))

    assert any("update" in " ".join(c) for c in calls)
    assert any("install" in " ".join(c) for c in calls), (
        "apt-get install should still be attempted after a failed update"
    )
    assert any("continuing anyway" in line for line in lines)
    assert any("System packages installed" in line for line in lines)
