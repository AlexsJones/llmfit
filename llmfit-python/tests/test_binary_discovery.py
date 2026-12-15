"""Regression tests for binaries installed outside the interpreter's scripts directory."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

import llmfit


@pytest.fixture
def installed_binary(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest) -> Path:
    """Create an installed distribution with a real RECORD pointing to its binary."""
    platform = request.param
    monkeypatch.setattr(llmfit.sys, "platform", platform)
    bin_name = "llmfit.exe" if platform == "win32" else "llmfit"
    site_packages = tmp_path / "prefix" / "lib" / "site-packages"
    metadata = site_packages / "llmfit-1.0.0.dist-info"
    metadata.mkdir(parents=True)
    (metadata / "METADATA").write_text("Metadata-Version: 2.1\nName: llmfit\nVersion: 1.0.0\n", encoding="utf-8")
    binary = tmp_path / "prefix" / "bin" / bin_name
    binary.parent.mkdir()
    binary.write_bytes(b"installed binary")
    relative_binary = os.path.relpath(binary, site_packages).replace(os.sep, "/")
    (metadata / "RECORD").write_text(f"{relative_binary},,\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(site_packages))
    default_scripts = tmp_path / "default-scripts"
    default_scripts.mkdir()
    monkeypatch.setattr(llmfit.sysconfig, "get_path", lambda _: str(default_scripts))
    return binary


@pytest.mark.parametrize("installed_binary", ["win32", "linux", "darwin"], indirect=True)
def test_find_binary_from_installed_record(installed_binary: Path) -> None:
    """Find a prefix or user installation even when default scripts has no binary."""
    assert llmfit.find_llmfit_bin().resolve() == installed_binary.resolve()


@pytest.mark.parametrize("installed_binary", ["win32", "linux", "darwin"], indirect=True)
def test_installed_binary_takes_precedence(installed_binary: Path) -> None:
    """Avoid running an unrelated binary from the interpreter's default scripts directory."""
    other_binary = Path(llmfit.sysconfig.get_path("scripts")) / installed_binary.name
    other_binary.write_bytes(b"unrelated binary")
    assert llmfit.find_llmfit_bin().resolve() == installed_binary.resolve()


@pytest.mark.parametrize("installed_binary", ["win32", "linux", "darwin"], indirect=True)
def test_missing_recorded_binary_raises(installed_binary: Path) -> None:
    """Report a broken installation instead of running a different installation's binary."""
    other_binary = Path(llmfit.sysconfig.get_path("scripts")) / installed_binary.name
    other_binary.write_bytes(b"unrelated binary")
    installed_binary.unlink()
    with pytest.raises(llmfit.BinaryNotFoundError, match="binary not found"):
        llmfit.find_llmfit_bin()


@pytest.mark.parametrize("metadata_missing", [False, True])
def test_default_scripts_without_file_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, metadata_missing: bool
) -> None:
    """Preserve default scripts discovery when installed file metadata is unavailable."""

    def unavailable_files(_: str) -> None:
        if metadata_missing:
            raise llmfit.PackageNotFoundError

    monkeypatch.setattr(llmfit, "files", unavailable_files)
    monkeypatch.setattr(llmfit.sysconfig, "get_path", lambda _: str(tmp_path))
    bin_name = "llmfit.exe" if llmfit.sys.platform == "win32" else "llmfit"
    binary = tmp_path / bin_name
    binary.write_bytes(b"default binary")
    assert llmfit.find_llmfit_bin() == binary
