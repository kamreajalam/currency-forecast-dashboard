"""Specification compliance and static/AST security tests for the Agent Skill package."""

from __future__ import annotations

import ast
import importlib.util
import json
import re
import shlex
from pathlib import Path
from typing import Any

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
SKILL_DIR: Path = REPO_ROOT / "agent-skill" / "currency-intelligence-agent"
SKILL_MD_PATH: Path = SKILL_DIR / "SKILL.md"
CLI_PATH: Path = SKILL_DIR / "scripts" / "currency_cli.py"

ALLOWED_FRONTMATTER_KEYS: frozenset[str] = frozenset(
    {"name", "description", "license", "compatibility", "metadata", "allowed-tools"}
)

REQUIRED_METADATA_KEYS: tuple[str, ...] = (
    "version",
    "author",
    "category",
    "tags",
    "schema_version",
    "data_source",
    "production_default_model",
    "repository",
)

EXPECTED_COMMANDS: tuple[str, ...] = ("convert", "history", "compare", "forecast", "research")


def _strip_quotes(raw: str) -> str:
    """Remove matching surrounding YAML scalar quotes."""
    val = raw.strip()
    if len(val) >= 2 and val[0] == val[-1] and val[0] in {'"', "'"}:
        return val[1:-1]
    return val


def _parse_frontmatter(markdown_text: str) -> tuple[dict[str, Any], str]:
    """Deterministically parse YAML frontmatter without third-party YAML packages."""
    normalized = markdown_text.replace("\r\n", "\n")
    assert normalized.startswith("---\n"), "SKILL.md must begin with YAML frontmatter delimiter '---'."
    closing_idx = normalized.find("\n---\n", 4)
    assert closing_idx != -1, "SKILL.md must close YAML frontmatter with '---'."

    yaml_block = normalized[4:closing_idx]
    body = normalized[closing_idx + 5 :]
    assert "\t" not in yaml_block, "YAML frontmatter must not contain tab indentation."

    data: dict[str, Any] = {}
    current_map_key: str | None = None

    for line_no, raw_line in enumerate(yaml_block.splitlines(), start=2):
        if not raw_line.strip() or raw_line.lstrip().startswith("#"):
            continue
        if raw_line.startswith("  "):
            assert current_map_key is not None, f"Unexpected indented YAML line {line_no}: {raw_line}"
            key_part, sep, val_part = raw_line.strip().partition(":")
            assert sep == ":", f"Expected key:value inside '{current_map_key}' at line {line_no}"
            subkey = key_part.strip()
            assert subkey not in data[current_map_key], f"Duplicate metadata key '{subkey}'"
            data[current_map_key][subkey] = _strip_quotes(val_part)
            continue

        assert not raw_line.startswith(" "), f"Unexpected indentation at line {line_no}"
        key_part, sep, val_part = raw_line.partition(":")
        assert sep == ":", f"Expected top-level key:value at line {line_no}: {raw_line}"
        key = key_part.strip()
        assert key not in data, f"Duplicate frontmatter key '{key}'"
        if not val_part.strip():
            data[key] = {}
            current_map_key = key
        else:
            data[key] = _strip_quotes(val_part)
            current_map_key = None

    return data, body


def _iter_skill_text_files() -> list[Path]:
    """Enumerate all authored files under agent-skill/currency-intelligence-agent excluding caches."""
    files: list[Path] = []
    for path in sorted(SKILL_DIR.rglob("*")):
        if not path.is_file():
            continue
        if "__pycache__" in path.parts or path.suffix == ".pyc" or path.name == ".gitkeep":
            continue
        files.append(path)
    return files


def _load_cli_parser() -> Any:
    """Import currency_cli module cleanly and return build_parser()."""
    spec = importlib.util.spec_from_file_location("currency_cli_spec_check", CLI_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.build_parser()


def test_skill_frontmatter_meets_agentskills_and_agensi_specs() -> None:
    """SKILL.md frontmatter satisfies agentskills.io constraints and metadata completeness."""
    text = SKILL_MD_PATH.read_text(encoding="utf-8")
    frontmatter, body = _parse_frontmatter(text)

    assert set(frontmatter).issubset(ALLOWED_FRONTMATTER_KEYS)

    skill_name = frontmatter["name"]
    assert isinstance(skill_name, str)
    assert skill_name == "currency-intelligence-agent"
    assert skill_name == SKILL_DIR.name
    assert 1 <= len(skill_name) <= 64
    assert re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", skill_name) is not None

    description = frontmatter["description"]
    assert isinstance(description, str)
    assert 40 <= len(description) <= 1024
    for kw in ("convert", "exchange", "forecast"):
        assert kw in description.lower()

    assert frontmatter.get("license") == "MIT"
    root_license = (REPO_ROOT / "LICENSE").read_text(encoding="utf-8")
    assert "MIT License" in root_license

    compatibility = frontmatter.get("compatibility")
    assert isinstance(compatibility, str)
    assert 20 <= len(compatibility) <= 500
    assert "3.11" in compatibility
    assert "No API key required" in compatibility

    metadata = frontmatter.get("metadata")
    assert isinstance(metadata, dict)
    for req_key in REQUIRED_METADATA_KEYS:
        assert req_key in metadata
        assert isinstance(metadata[req_key], str)
        assert metadata[req_key].strip() != ""

    assert metadata["production_default_model"] == "PersistenceForecaster"
    assert len(text.splitlines()) < 300
    assert len(text) < 20000
    assert len(body.strip()) > 200


def test_required_skill_files_references_and_limitations_present() -> None:
    """All required supporting files exist and SKILL.md accurately documents limitations."""
    required_paths = (
        SKILL_DIR / "SKILL.md",
        SKILL_DIR / "requirements.txt",
        SKILL_DIR / "scripts" / "currency_cli.py",
        SKILL_DIR / "references" / "cli_contract.md",
        SKILL_DIR / "references" / "forecasting_methodology.md",
        SKILL_DIR / "assets" / "example_responses.json",
    )
    for path in required_paths:
        assert path.is_file(), f"Missing required skill artifact: {path}"

    json.loads((SKILL_DIR / "assets" / "example_responses.json").read_text(encoding="utf-8"))

    skill_text = SKILL_MD_PATH.read_text(encoding="utf-8")
    for rel_ref in (
        "scripts/currency_cli.py",
        "references/cli_contract.md",
        "references/forecasting_methodology.md",
        "assets/example_responses.json",
        "requirements.txt",
    ):
        assert rel_ref in skill_text
        assert (SKILL_DIR / rel_ref).is_file()

    assert "ECB daily reference" in skill_text
    assert "PersistenceForecaster" in skill_text
    assert "--experimental-best" in skill_text
    assert "target_date" in skill_text
    assert "not independently executable" in skill_text.lower()


def test_cli_examples_in_skill_md_match_actual_parser() -> None:
    """Every concrete CLI example inside SKILL.md parses validly via currency_cli.build_parser()."""
    skill_text = SKILL_MD_PATH.read_text(encoding="utf-8")
    parser = _load_cli_parser()

    seen_commands: set[str] = set()
    prefix = "python agent-skill/currency-intelligence-agent/scripts/currency_cli.py "
    for line in skill_text.splitlines():
        stripped = line.strip()
        if not stripped.startswith(prefix):
            continue
        argv = shlex.split(stripped[len(prefix) :])
        args = parser.parse_args(argv)
        seen_commands.add(args.command)

    assert seen_commands == set(EXPECTED_COMMANDS)


def test_no_hardcoded_local_paths_or_credentials_in_skill_package() -> None:
    """Skill artifacts contain zero hardcoded user paths, secrets, or .env readers."""
    forbidden_patterns = (
        re.compile(r"[A-Za-z]:\\Users\\", re.IGNORECASE),
        re.compile(r"[A-Za-z]:/Users/", re.IGNORECASE),
        re.compile(r"/Users/[A-Za-z0-9._-]+"),
        re.compile(r"/home/[A-Za-z0-9._-]+"),
        re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
        re.compile(r"\bsk-[A-Za-z0-9]{20,}\b"),
        re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b"),
        re.compile(r"\bghp_[A-Za-z0-9]{20,}\b"),
        re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
        re.compile(r"load_dotenv\s*\("),
    )

    for file_path in _iter_skill_text_files():
        content = file_path.read_text(encoding="utf-8")
        for pattern in forbidden_patterns:
            match = pattern.search(content)
            assert match is None, f"Forbidden match {match.group(0)!r} found in {file_path}"


def test_python_scripts_pass_ast_security_audit() -> None:
    """Skill Python scripts contain zero eval/exec, shell=True, os.environ, or unsafe imports."""
    forbidden_imports = frozenset(
        {"os", "subprocess", "dotenv", "ctypes", "pickle", "shutil", "socket", "streamlit"}
    )
    forbidden_calls = frozenset({"eval", "exec", "compile", "__import__", "getenv", "load_dotenv"})

    python_files = [p for p in _iter_skill_text_files() if p.suffix == ".py"]
    assert python_files, "Expected at least one Python script inside skill package."

    for py_file in python_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top_pkg = alias.name.split(".")[0]
                    assert top_pkg not in forbidden_imports, f"Forbidden import '{alias.name}' in {py_file}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                top_pkg = node.module.split(".")[0]
                assert top_pkg not in forbidden_imports, f"Forbidden import '{node.module}' in {py_file}"
            elif isinstance(node, ast.Attribute):
                assert node.attr != "environ", f"Environment harvesting '.environ' detected in {py_file}"
            elif isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name):
                    assert node.func.id not in forbidden_calls, (
                        f"Forbidden call '{node.func.id}' in {py_file}"
                    )
                elif isinstance(node.func, ast.Attribute):
                    assert node.func.attr not in forbidden_calls, (
                        f"Forbidden method call '{node.func.attr}' in {py_file}"
                    )
                for kw in node.keywords:
                    if kw.arg == "shell" and isinstance(kw.value, ast.Constant):
                        assert kw.value.value is not True, f"shell=True detected in {py_file}"


def test_markdown_code_blocks_contain_no_destructive_commands() -> None:
    """Fenced code blocks in skill documentation contain no destructive shell instructions."""
    destructive_patterns = (
        re.compile(r"\brm\s+-[A-Za-z]*r[A-Za-z]*f|\brm\s+-rf\b"),
        re.compile(r"\bRemove-Item\b.*-Recurse", re.IGNORECASE),
        re.compile(r"\bgit\s+reset\s+--hard\b"),
        re.compile(r"\bgit\s+push\s+(?:--force|-f)\b"),
        re.compile(r"\|\s*(?:ba)?sh\b"),
        re.compile(r"\bInvoke-Expression\b|\biex\b", re.IGNORECASE),
        re.compile(r"\beval\s+", re.IGNORECASE),
    )

    fence_re = re.compile(r"```(?:bash|sh|powershell|zsh)?\n(.*?)```", re.DOTALL)
    for md_file in [p for p in _iter_skill_text_files() if p.suffix == ".md"]:
        content = md_file.read_text(encoding="utf-8")
        for block_match in fence_re.finditer(content):
            snippet = block_match.group(1)
            for pattern in destructive_patterns:
                assert pattern.search(snippet) is None, (
                    f"Destructive instruction matched {pattern.pattern} in {md_file}"
                )
