"""Deterministic standalone ZIP bundle builder for the Currency Intelligence Agent Skill.

Assembles `dist/currency-intelligence-agent-<version>.zip` from the single source of truth
in the repository (`agent-skill/currency-intelligence-agent/`, `src/{api,core,ml}/`, the
three runtime `experiments/*.csv` benchmarks, and root `LICENSE`) while excluding UI code,
caches, tests, and non-runtime research reports.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path

SKILL_PACKAGE_NAME: str = "currency-intelligence-agent"
FIXED_ZIP_TIMESTAMP: tuple[int, int, int, int, int, int] = (2026, 1, 1, 0, 0, 0)
POSIX_REGULAR_FILE_ATTR: int = 0o100644 << 16
ZIP_SYSTEM_UNIX: int = 3

AGENSI_MAX_FILE_COUNT: int = 100
AGENSI_MAX_UNCOMPRESSED_BYTES: int = 5 * 1024 * 1024

RUNTIME_CLI_SCRIPTS: tuple[str, ...] = (
    "currency_cli.py",
    "cli_common.py",
    "cli_market_handlers.py",
    "cli_forecast_research.py",
)

RUNTIME_EXPERIMENT_CSVS: tuple[str, ...] = (
    "phase_2g_model_comparison.csv",
    "phase_2i_model_comparison.csv",
    "phase_2k_model_comparison.csv",
)

BACKEND_PACKAGES: tuple[str, ...] = ("api", "core", "ml")

FORBIDDEN_PATH_SEGMENTS: frozenset[str] = frozenset(
    {
        ".git",
        ".agents",
        ".claude",
        "__pycache__",
        ".pytest_cache",
        ".ruff_cache",
        ".mypy_cache",
        ".venv",
        "venv",
        "node_modules",
        "tests",
    }
)

FORBIDDEN_FILENAMES: frozenset[str] = frozenset({"app.py", ".gitkeep", "build_skill_bundle.py"})

FORBIDDEN_BINARY_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".app",
        ".bin",
        ".class",
        ".deb",
        ".dll",
        ".dmg",
        ".dylib",
        ".exe",
        ".jar",
        ".msi",
        ".pyc",
        ".pyd",
        ".pyo",
        ".rpm",
        ".so",
        ".war",
        ".wasm",
    }
)

FORBIDDEN_TEXT_PATTERNS: tuple[tuple[str, str], ...] = (
    ("hardcoded Windows user path", r"(?i)[A-Za-z]:\\Users\\"),
    ("hardcoded Windows user path", r"(?i)[A-Za-z]:/Users/"),
    ("hardcoded macOS user path", r"/Users/[A-Za-z0-9._-]+"),
    ("hardcoded Linux home path", r"/home/[A-Za-z0-9._-]+"),
    ("private key material", r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    ("API secret prefix", r"\bsk-[A-Za-z0-9]{20,}\b"),
    ("API key literal", r"\bAIza[0-9A-Za-z_-]{35}\b"),
    ("GitHub token literal", r"\bghp_[A-Za-z0-9]{20,}\b"),
    ("AWS key literal", r"\bAKIA[0-9A-Z]{16}\b"),
    (".env loader call", r"load_dotenv\s*\("),
)

FORBIDDEN_PYTHON_IMPORTS: frozenset[str] = frozenset(
    {"os", "subprocess", "dotenv", "ctypes", "pickle", "shutil", "socket", "streamlit"}
)
FORBIDDEN_PYTHON_CALLS: frozenset[str] = frozenset(
    {"eval", "exec", "compile", "__import__", "getenv", "load_dotenv"}
)


class BundleBuildError(ValueError):
    """Raised when bundle pre-checks, validation gates, or safety rules fail."""


@dataclass(frozen=True)
class BundleBuildResult:
    """Immutable metadata describing a completed deterministic skill ZIP build."""

    archive_path: Path
    version: str
    file_count: int
    uncompressed_bytes: int
    compressed_bytes: int
    sha256: str
    archive_entries: tuple[str, ...]
    backend_files: tuple[str, ...]
    research_csv_files: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        """Return JSON-serializable summary of build outputs."""
        return {
            "archive_path": str(self.archive_path),
            "version": self.version,
            "file_count": self.file_count,
            "uncompressed_bytes": self.uncompressed_bytes,
            "compressed_bytes": self.compressed_bytes,
            "sha256": self.sha256,
            "backend_files": list(self.backend_files),
            "research_csv_files": list(self.research_csv_files),
            "archive_entries": list(self.archive_entries),
        }


def extract_skill_version(skill_md_path: Path) -> str:
    """Read `metadata.version` safely from SKILL.md YAML frontmatter."""
    if not skill_md_path.is_file():
        raise BundleBuildError(f"Missing SKILL.md file: {skill_md_path}")

    normalized = skill_md_path.read_text(encoding="utf-8").replace("\r\n", "\n")
    if not normalized.startswith("---\n"):
        raise BundleBuildError("SKILL.md must start with YAML frontmatter delimiter '---'.")
    closing_idx = normalized.find("\n---\n", 4)
    if closing_idx == -1:
        raise BundleBuildError("SKILL.md must close YAML frontmatter with '---'.")

    yaml_block = normalized[4:closing_idx]
    in_metadata = False
    for raw_line in yaml_block.splitlines():
        if not raw_line.strip() or raw_line.lstrip().startswith("#"):
            continue
        if not raw_line.startswith(" "):
            in_metadata = raw_line.split(":", 1)[0].strip() == "metadata"
            continue
        if in_metadata and raw_line.startswith("  "):
            key_part, sep, val_part = raw_line.strip().partition(":")
            if sep == ":" and key_part.strip() == "version":
                version = val_part.strip().strip('"').strip("'")
                if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", version):
                    raise BundleBuildError(f"Unsafe skill version string '{version}' in SKILL.md.")
                return version

    raise BundleBuildError("Could not find `metadata.version` inside SKILL.md frontmatter.")


def collect_bundle_manifest(repo_root: Path) -> tuple[tuple[str, Path], ...]:
    """Build sorted `(archive_relative_path, source_path)` pairs for standalone packaging."""
    skill_dir = repo_root / "agent-skill" / SKILL_PACKAGE_NAME
    manifest: list[tuple[str, Path]] = [
        (f"{SKILL_PACKAGE_NAME}/LICENSE", repo_root / "LICENSE"),
        (f"{SKILL_PACKAGE_NAME}/SKILL.md", skill_dir / "SKILL.md"),
        (f"{SKILL_PACKAGE_NAME}/requirements.txt", skill_dir / "requirements.txt"),
        (f"{SKILL_PACKAGE_NAME}/assets/example_responses.json", skill_dir / "assets" / "example_responses.json"),
        (f"{SKILL_PACKAGE_NAME}/references/cli_contract.md", skill_dir / "references" / "cli_contract.md"),
        (
            f"{SKILL_PACKAGE_NAME}/references/forecasting_methodology.md",
            skill_dir / "references" / "forecasting_methodology.md",
        ),
    ]

    for script_name in RUNTIME_CLI_SCRIPTS:
        manifest.append((f"{SKILL_PACKAGE_NAME}/scripts/{script_name}", skill_dir / "scripts" / script_name))

    backend_src_dir = repo_root / "src"
    manifest.append(
        (
            f"{SKILL_PACKAGE_NAME}/scripts/_backend/src/__init__.py",
            backend_src_dir / "__init__.py",
        )
    )
    for subpkg in BACKEND_PACKAGES:
        pkg_dir = backend_src_dir / subpkg
        if not pkg_dir.is_dir():
            raise BundleBuildError(f"Required backend package directory missing: {pkg_dir}")
        for py_file in sorted(pkg_dir.glob("*.py")):
            manifest.append(
                (
                    f"{SKILL_PACKAGE_NAME}/scripts/_backend/src/{subpkg}/{py_file.name}",
                    py_file,
                )
            )

    experiments_dir = repo_root / "experiments"
    for csv_name in RUNTIME_EXPERIMENT_CSVS:
        manifest.append(
            (
                f"{SKILL_PACKAGE_NAME}/scripts/_backend/experiments/{csv_name}",
                experiments_dir / csv_name,
            )
        )

    return tuple(sorted(manifest, key=lambda item: item[0]))


def _validate_manifest_entry(archive_path: str, source_path: Path) -> bytes:
    """Validate existence, path hygiene, binary/exclusion rules, secrets, and Python AST."""
    if not source_path.is_file():
        raise BundleBuildError(f"Missing required source file for '{archive_path}': {source_path}")

    parts = Path(archive_path).parts
    if parts[0] != SKILL_PACKAGE_NAME:
        raise BundleBuildError(f"Archive entry must sit under '{SKILL_PACKAGE_NAME}/', got '{archive_path}'.")

    for forbidden_seg in FORBIDDEN_PATH_SEGMENTS:
        if forbidden_seg in parts:
            raise BundleBuildError(f"Forbidden directory segment '{forbidden_seg}' in '{archive_path}'.")

    if "ui" in parts and "src" in parts:
        raise BundleBuildError(f"Streamlit UI path must never be packaged: '{archive_path}'.")

    filename = parts[-1]
    if filename in FORBIDDEN_FILENAMES:
        raise BundleBuildError(f"Forbidden filename '{filename}' in '{archive_path}'.")

    suffix = Path(archive_path).suffix.lower()
    if suffix in FORBIDDEN_BINARY_EXTENSIONS:
        raise BundleBuildError(f"Forbidden binary or bytecode suffix '{suffix}' in '{archive_path}'.")

    if "_backend/experiments/" in archive_path and suffix != ".csv":
        raise BundleBuildError(f"Only runtime CSVs belong in _backend/experiments/: '{archive_path}'.")

    raw_bytes = source_path.read_bytes()
    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise BundleBuildError(f"Non-UTF-8 binary payload rejected at '{archive_path}'.") from exc

    for label, pattern in FORBIDDEN_TEXT_PATTERNS:
        match = re.search(pattern, text)
        if match is not None:
            raise BundleBuildError(f"Detected {label} ({match.group(0)!r}) in '{archive_path}'.")

    if suffix == ".py":
        tree = ast.parse(text, filename=archive_path)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.split(".")[0] in FORBIDDEN_PYTHON_IMPORTS:
                        raise BundleBuildError(
                            f"Forbidden Python import '{alias.name}' detected in '{archive_path}'."
                        )
            elif isinstance(node, ast.ImportFrom) and node.module:
                if node.module.split(".")[0] in FORBIDDEN_PYTHON_IMPORTS:
                    raise BundleBuildError(
                        f"Forbidden Python import '{node.module}' detected in '{archive_path}'."
                    )
            elif isinstance(node, ast.Attribute) and node.attr == "environ":
                raise BundleBuildError(f"Environment access '.environ' detected in '{archive_path}'.")
            elif isinstance(node, ast.Call):
                func_name = (
                    node.func.id
                    if isinstance(node.func, ast.Name)
                    else (node.func.attr if isinstance(node.func, ast.Attribute) else None)
                )
                if func_name in FORBIDDEN_PYTHON_CALLS:
                    raise BundleBuildError(
                        f"Forbidden call '{func_name}' detected in '{archive_path}'."
                    )
                for kw in node.keywords:
                    if kw.arg == "shell" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                        raise BundleBuildError(f"Forbidden shell=True detected in '{archive_path}'.")

    return raw_bytes


def build_skill_bundle(
    *,
    repo_root: Path | None = None,
    output_dir: Path | None = None,
) -> BundleBuildResult:
    """Validate sources and build deterministic `currency-intelligence-agent-<version>.zip`."""
    resolved_repo_root = (
        repo_root.resolve() if repo_root is not None else Path(__file__).resolve().parents[3]
    )
    skill_md_path = resolved_repo_root / "agent-skill" / SKILL_PACKAGE_NAME / "SKILL.md"
    version = extract_skill_version(skill_md_path)
    manifest = collect_bundle_manifest(resolved_repo_root)

    if len(manifest) > AGENSI_MAX_FILE_COUNT:
        raise BundleBuildError(
            f"Bundle file count ({len(manifest)}) exceeds maximum limit ({AGENSI_MAX_FILE_COUNT})."
        )

    validated_payloads: list[tuple[str, bytes]] = []
    uncompressed_bytes = 0
    for archive_path, source_path in manifest:
        payload = _validate_manifest_entry(archive_path, source_path)
        uncompressed_bytes += len(payload)
        validated_payloads.append((archive_path, payload))

    if uncompressed_bytes > AGENSI_MAX_UNCOMPRESSED_BYTES:
        raise BundleBuildError(
            f"Bundle size ({uncompressed_bytes} B) exceeds maximum limit ({AGENSI_MAX_UNCOMPRESSED_BYTES} B)."
        )

    csv_entries = tuple(
        path for path, _ in validated_payloads if path.startswith(f"{SKILL_PACKAGE_NAME}/scripts/_backend/experiments/")
    )
    if len(csv_entries) != len(RUNTIME_EXPERIMENT_CSVS):
        raise BundleBuildError(
            f"Expected {len(RUNTIME_EXPERIMENT_CSVS)} runtime CSVs, got {len(csv_entries)}."
        )

    target_dir = output_dir.resolve() if output_dir is not None else (resolved_repo_root / "dist")
    target_dir.mkdir(parents=True, exist_ok=True)
    archive_file = target_dir / f"{SKILL_PACKAGE_NAME}-{version}.zip"

    with zipfile.ZipFile(
        archive_file,
        mode="w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=9,
    ) as zf:
        for archive_path, payload in validated_payloads:
            zinfo = zipfile.ZipInfo(filename=archive_path, date_time=FIXED_ZIP_TIMESTAMP)
            zinfo.compress_type = zipfile.ZIP_DEFLATED
            zinfo.create_system = ZIP_SYSTEM_UNIX
            zinfo.external_attr = POSIX_REGULAR_FILE_ATTR
            zf.writestr(zinfo, payload)

    archive_bytes = archive_file.read_bytes()
    sha256_digest = hashlib.sha256(archive_bytes).hexdigest()

    backend_entries = tuple(
        path for path, _ in validated_payloads if path.startswith(f"{SKILL_PACKAGE_NAME}/scripts/_backend/src/")
    )

    return BundleBuildResult(
        archive_path=archive_file,
        version=version,
        file_count=len(validated_payloads),
        uncompressed_bytes=uncompressed_bytes,
        compressed_bytes=len(archive_bytes),
        sha256=sha256_digest,
        archive_entries=tuple(path for path, _ in validated_payloads),
        backend_files=backend_entries,
        research_csv_files=csv_entries,
    )


def _format_summary(result: BundleBuildResult) -> str:
    """Format human-readable build report."""
    lines = [
        f"Archive path: {result.archive_path}",
        f"Skill version: {result.version}",
        f"File count: {result.file_count}",
        f"Uncompressed size: {result.uncompressed_bytes} bytes",
        f"Compressed size: {result.compressed_bytes} bytes",
        f"SHA-256: {result.sha256}",
        f"Included backend files ({len(result.backend_files)}):",
        *(f"  - {entry}" for entry in result.backend_files),
        f"Included research CSV files ({len(result.research_csv_files)}):",
        *(f"  - {entry}" for entry in result.research_csv_files),
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """Run bundle builder CLI."""
    parser = argparse.ArgumentParser(
        prog="build_skill_bundle.py",
        description="Build deterministic standalone release ZIP for Currency Intelligence Agent.",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=None,
        help="Repository root directory (defaults to enclosing workspace root).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory for generated ZIP archive (defaults to <repo-root>/dist).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit build summary as structured JSON.",
    )
    args = parser.parse_args(argv)

    try:
        result = build_skill_bundle(repo_root=args.repo_root, output_dir=args.output_dir)
    except BundleBuildError as exc:
        if args.json:
            print(json.dumps({"ok": False, "error": str(exc)}, indent=2))
        else:
            print(f"ERROR: {exc}")
        return 1

    if args.json:
        print(json.dumps({"ok": True, **result.to_dict()}, indent=2))
    else:
        print(_format_summary(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
