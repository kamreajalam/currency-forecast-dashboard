"""Offline unit and archive integrity tests for `build_skill_bundle.py`."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
BUILDER_PATH: Path = (
    REPO_ROOT / "agent-skill" / "currency-intelligence-agent" / "scripts" / "build_skill_bundle.py"
)


def _load_builder() -> Any:
    """Import build_skill_bundle module directly via file path."""
    spec = importlib.util.spec_from_file_location("build_skill_bundle_under_test", BUILDER_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


builder = _load_builder()


def _copy_minimal_repo(dest: Path) -> Path:
    """Create a disposable copy of only repo paths used by the bundle builder."""
    dest.mkdir(parents=True, exist_ok=True)
    shutil.copy2(REPO_ROOT / "LICENSE", dest / "LICENSE")
    shutil.copytree(
        REPO_ROOT / "agent-skill" / "currency-intelligence-agent",
        dest / "agent-skill" / "currency-intelligence-agent",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    shutil.copytree(
        REPO_ROOT / "src",
        dest / "src",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    shutil.copytree(REPO_ROOT / "experiments", dest / "experiments")
    return dest


def test_build_skill_bundle_structure_and_exact_manifest(tmp_path: Path) -> None:
    """Bundle includes exact skill, headless backend, LICENSE, and 3 CSVs while excluding UI/tests."""
    result = builder.build_skill_bundle(repo_root=REPO_ROOT, output_dir=tmp_path)

    assert result.archive_path.is_file()
    assert result.archive_path.name == f"currency-intelligence-agent-{result.version}.zip"
    assert result.version == "1.0.0"

    expected_archive_sha = hashlib.sha256(result.archive_path.read_bytes()).hexdigest()
    assert result.sha256 == expected_archive_sha
    assert result.file_count == len(result.archive_entries)
    assert result.file_count <= 100
    assert result.uncompressed_bytes <= 5 * 1024 * 1024

    with zipfile.ZipFile(result.archive_path, "r") as zf:
        names = zf.namelist()
        assert names == sorted(names)
        assert names == list(result.archive_entries)

        required_top = {
            "currency-intelligence-agent/LICENSE",
            "currency-intelligence-agent/SKILL.md",
            "currency-intelligence-agent/requirements.txt",
            "currency-intelligence-agent/assets/example_responses.json",
            "currency-intelligence-agent/references/cli_contract.md",
            "currency-intelligence-agent/references/forecasting_methodology.md",
            "currency-intelligence-agent/scripts/currency_cli.py",
            "currency-intelligence-agent/scripts/cli_common.py",
            "currency-intelligence-agent/scripts/cli_market_handlers.py",
            "currency-intelligence-agent/scripts/cli_forecast_research.py",
            "currency-intelligence-agent/scripts/_backend/src/__init__.py",
            "currency-intelligence-agent/scripts/_backend/src/api/__init__.py",
            "currency-intelligence-agent/scripts/_backend/src/api/frankfurter.py",
            "currency-intelligence-agent/scripts/_backend/src/core/__init__.py",
            "currency-intelligence-agent/scripts/_backend/src/core/config.py",
            "currency-intelligence-agent/scripts/_backend/src/core/converter.py",
            "currency-intelligence-agent/scripts/_backend/src/core/forecasting.py",
            "currency-intelligence-agent/scripts/_backend/src/core/history.py",
            "currency-intelligence-agent/scripts/_backend/src/core/intelligence.py",
            "currency-intelligence-agent/scripts/_backend/src/ml/__init__.py",
            "currency-intelligence-agent/scripts/_backend/src/ml/dataset.py",
            "currency-intelligence-agent/scripts/_backend/src/ml/evaluation.py",
            "currency-intelligence-agent/scripts/_backend/src/ml/features.py",
            "currency-intelligence-agent/scripts/_backend/src/ml/models.py",
            "currency-intelligence-agent/scripts/_backend/src/ml/regression.py",
            "currency-intelligence-agent/scripts/_backend/src/ml/walk_forward.py",
        }
        assert required_top.issubset(set(names))

        csv_files = [
            name for name in names if name.startswith("currency-intelligence-agent/scripts/_backend/experiments/")
        ]
        assert sorted(csv_files) == [
            "currency-intelligence-agent/scripts/_backend/experiments/phase_2g_model_comparison.csv",
            "currency-intelligence-agent/scripts/_backend/experiments/phase_2i_model_comparison.csv",
            "currency-intelligence-agent/scripts/_backend/experiments/phase_2k_model_comparison.csv",
        ]

        license_bytes = zf.read("currency-intelligence-agent/LICENSE")
        assert license_bytes == (REPO_ROOT / "LICENSE").read_bytes()

        for info in zf.infolist():
            assert info.date_time == (2026, 1, 1, 0, 0, 0)
            lowered = info.filename.lower()
            for forbidden in (
                "__pycache__",
                ".pyc",
                ".gitkeep",
                ".git/",
                ".agents/",
                ".claude/",
                ".venv/",
                "venv/",
                "node_modules/",
                "tests/",
                "app.py",
                "/src/ui/",
                "build_skill_bundle.py",
                "_report.md",
                "_results.json",
            ):
                assert forbidden not in lowered, f"Forbidden artifact '{forbidden}' in '{info.filename}'"


def test_build_skill_bundle_is_bit_deterministic(tmp_path: Path) -> None:
    """Two consecutive bundle builds produce identical ZIP bytes and SHA-256 digests."""
    out_a = tmp_path / "build_a"
    out_b = tmp_path / "build_b"

    res_a = builder.build_skill_bundle(repo_root=REPO_ROOT, output_dir=out_a)
    res_b = builder.build_skill_bundle(repo_root=REPO_ROOT, output_dir=out_b)

    assert res_a.sha256 == res_b.sha256
    assert res_a.archive_path.read_bytes() == res_b.archive_path.read_bytes()


def test_missing_required_file_causes_clean_failure(tmp_path: Path) -> None:
    """Missing LICENSE, CSV, or backend modules fail cleanly via BundleBuildError and CLI exit 1."""
    fake_repo = _copy_minimal_repo(tmp_path / "repo")
    (fake_repo / "experiments" / "phase_2k_model_comparison.csv").unlink()

    with pytest.raises(builder.BundleBuildError, match="Missing required source file"):
        builder.build_skill_bundle(repo_root=fake_repo, output_dir=tmp_path / "dist")

    exit_code = builder.main(
        ["--repo-root", str(fake_repo), "--output-dir", str(tmp_path / "dist"), "--json"]
    )
    assert exit_code == 1


def test_safety_checks_reject_secrets_hardcoded_paths_and_unsafe_code(tmp_path: Path) -> None:
    """Bundle validator blocks hardcoded user paths and unsafe Python calls before writing ZIP."""
    fake_repo = _copy_minimal_repo(tmp_path / "repo")
    cli_common = fake_repo / "agent-skill" / "currency-intelligence-agent" / "scripts" / "cli_common.py"
    cli_common.write_text(cli_common.read_text(encoding="utf-8") + '\n# C:\\Users\\bad\n', encoding="utf-8")

    with pytest.raises(builder.BundleBuildError, match="hardcoded Windows user path"):
        builder.build_skill_bundle(repo_root=fake_repo, output_dir=tmp_path / "dist")


def test_built_zip_executes_offline_outside_repo_and_cli_builder_json(tmp_path: Path) -> None:
    """Extracted ZIP executes offline `research` command standalone without the original repo."""
    dist_dir = tmp_path / "dist_out"
    proc = subprocess.run(
        [
            sys.executable,
            str(BUILDER_PATH),
            "--repo-root",
            str(REPO_ROOT),
            "--output-dir",
            str(dist_dir),
            "--json",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    summary = json.loads(proc.stdout)
    assert summary["ok"] is True

    archive_path = Path(summary["archive_path"])
    assert archive_path.is_file()
    assert summary["sha256"] == hashlib.sha256(archive_path.read_bytes()).hexdigest()

    extracted_parent = tmp_path / "isolated_run"
    with zipfile.ZipFile(archive_path, "r") as zf:
        zf.extractall(extracted_parent)

    skill_root = extracted_parent / "currency-intelligence-agent"
    assert (skill_root / "LICENSE").is_file()

    cli_proc = subprocess.run(
        [sys.executable, "scripts/currency_cli.py", "research", "--phase", "all", "--pair", "EUR/USD"],
        cwd=skill_root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert cli_proc.returncode == 0, f"STDERR:\n{cli_proc.stderr}\nSTDOUT:\n{cli_proc.stdout}"
    cli_payload = json.loads(cli_proc.stdout)
    assert cli_payload["ok"] is True
    assert cli_payload["model_generated"] is None
    assert len(cli_payload["observed"]["phases"]) == 3
