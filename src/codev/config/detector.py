"""Polyglot repository toolchain auto-detector with .codev.yml override merging."""

from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path

from codev.config.schema import ToolchainConfig


@dataclass(slots=True)
class ResolvedToolchain:
    language: str
    secondary_languages: list[str] = field(default_factory=list)
    package_manager: str = "unknown"
    build_cmd: str | None = None
    test_cmd: str | None = None
    lint_cmd: str | None = None
    format_cmd: str | None = None
    typecheck_cmd: str | None = None
    scip_index_path: str | None = "index.scip"


def _pick_override(configured: str | None, detected: str | None) -> str | None:
    if configured is None:
        return None
    if configured.strip().lower() == "auto":
        return detected
    return configured


def detect_toolchain(repo_root: Path, overrides: ToolchainConfig | None = None) -> ResolvedToolchain:
    """Auto-detect language, build system, test runner, linter, and formatter from manifests."""
    cfg = overrides or ToolchainConfig()
    detected = _detect_raw(repo_root)

    return ResolvedToolchain(
        language=_pick_override(cfg.language, detected.language) or "unknown",
        secondary_languages=detected.secondary_languages,
        package_manager=_pick_override(cfg.package_manager, detected.package_manager) or "unknown",
        build_cmd=_pick_override(cfg.build_cmd, detected.build_cmd),
        test_cmd=_pick_override(cfg.test_cmd, detected.test_cmd),
        lint_cmd=_pick_override(cfg.lint_cmd, detected.lint_cmd),
        format_cmd=_pick_override(cfg.format_cmd, detected.format_cmd),
        typecheck_cmd=_pick_override(cfg.typecheck_cmd, detected.typecheck_cmd),
        scip_index_path=cfg.scip_index_path,
    )


def _detect_raw(repo_root: Path) -> ResolvedToolchain:
    found_langs: list[str] = []

    has_pyproject = (repo_root / "pyproject.toml").is_file()
    has_req = (repo_root / "requirements.txt").is_file() or (repo_root / "setup.py").is_file()
    has_pkg_json = (repo_root / "package.json").is_file()
    has_go_mod = (repo_root / "go.mod").is_file()
    has_cargo = (repo_root / "Cargo.toml").is_file()
    has_pom = (repo_root / "pom.xml").is_file()
    has_gradle = (repo_root / "build.gradle").is_file() or (repo_root / "build.gradle.kts").is_file()

    if has_pyproject or has_req:
        found_langs.append("python")
    if has_pkg_json:
        is_ts = (repo_root / "tsconfig.json").is_file()
        found_langs.append("typescript" if is_ts else "javascript")
    if has_go_mod:
        found_langs.append("go")
    if has_cargo:
        found_langs.append("rust")
    if has_pom or has_gradle:
        found_langs.append("java")

    if not found_langs:
        found_langs.append(_guess_by_extensions(repo_root))

    primary = found_langs[0]
    secondary = [lang for lang in found_langs[1:] if lang != "unknown"]

    if primary == "python":
        return _detect_python(repo_root, secondary)
    if primary in ("typescript", "javascript"):
        return _detect_node(repo_root, primary, secondary)
    if primary == "go":
        return ResolvedToolchain(
            language="go",
            secondary_languages=secondary,
            package_manager="go",
            build_cmd="go build ./...",
            test_cmd="go test ./...",
            lint_cmd="golangci-lint run" if (repo_root / ".golangci.yml").is_file() else "go vet ./...",
            format_cmd="gofmt -l .",
            typecheck_cmd=None,
        )
    if primary == "rust":
        return ResolvedToolchain(
            language="rust",
            secondary_languages=secondary,
            package_manager="cargo",
            build_cmd="cargo build",
            test_cmd="cargo test",
            lint_cmd="cargo clippy -- -D warnings",
            format_cmd="cargo fmt --check",
            typecheck_cmd="cargo check",
        )
    if primary == "java":
        if has_pom:
            if os.name == "nt" and (repo_root / "mvnw.cmd").is_file():
                mvn_bin = ".\\mvnw.cmd"
            elif os.name != "nt" and (repo_root / "mvnw").is_file():
                mvn_bin = "./mvnw"
            elif shutil.which("mvn"):
                mvn_bin = "mvn"
            else:
                mvn_bin = None
            return ResolvedToolchain(
                language="java",
                secondary_languages=secondary,
                package_manager="maven",
                build_cmd=f"{mvn_bin} -B clean test-compile" if mvn_bin else None,
                test_cmd=f"{mvn_bin} -B test" if mvn_bin else None,
            )
        if os.name == "nt" and (repo_root / "gradlew.bat").is_file():
            gradle_bin: str | None = ".\\gradlew.bat"
        elif os.name != "nt" and (repo_root / "gradlew").is_file():
            gradle_bin = "./gradlew"
        elif shutil.which("gradle"):
            gradle_bin = "gradle"
        else:
            gradle_bin = None
        return ResolvedToolchain(
            language="java",
            secondary_languages=secondary,
            package_manager="gradle",
            build_cmd=f"{gradle_bin} clean classes" if gradle_bin else None,
            test_cmd=f"{gradle_bin} test" if gradle_bin else None,
        )

    return ResolvedToolchain(language=primary, secondary_languages=secondary)


def _detect_python(repo_root: Path, secondary: list[str]) -> ResolvedToolchain:
    pyproject_text = ""
    if (repo_root / "pyproject.toml").is_file():
        pyproject_text = (repo_root / "pyproject.toml").read_text(encoding="utf-8", errors="ignore")

    if (repo_root / "uv.lock").is_file():
        pkg_mgr = "uv"
        runner = "uv run "
    elif (repo_root / "poetry.lock").is_file() or "[tool.poetry]" in pyproject_text:
        pkg_mgr = "poetry"
        runner = "poetry run "
    else:
        pkg_mgr = "pip"
        runner = ""

    has_pytest = "pytest" in pyproject_text or (repo_root / "pytest.ini").is_file() or (repo_root / "tests").is_dir()
    test_cmd = f"{runner}pytest" if has_pytest else "python -m unittest discover"

    has_ruff = "ruff" in pyproject_text or (repo_root / "ruff.toml").is_file()
    has_flake8 = (repo_root / ".flake8").is_file()
    lint_cmd = f"{runner}ruff check ." if has_ruff else (f"{runner}flake8" if has_flake8 else None)
    format_cmd = f"{runner}ruff format --check ." if has_ruff else None

    has_mypy = "mypy" in pyproject_text or (repo_root / "mypy.ini").is_file()
    typecheck_cmd = f"{runner}mypy ." if has_mypy else None

    return ResolvedToolchain(
        language="python",
        secondary_languages=secondary,
        package_manager=pkg_mgr,
        build_cmd=None,
        test_cmd=test_cmd,
        lint_cmd=lint_cmd,
        format_cmd=format_cmd,
        typecheck_cmd=typecheck_cmd,
    )


def _detect_node(repo_root: Path, primary: str, secondary: list[str]) -> ResolvedToolchain:
    if (repo_root / "pnpm-lock.yaml").is_file():
        pm = "pnpm"
    elif (repo_root / "yarn.lock").is_file():
        pm = "yarn"
    elif (repo_root / "bun.lockb").is_file() or (repo_root / "bun.lock").is_file():
        pm = "bun"
    else:
        pm = "npm"

    run_prefix = "npm run" if pm == "npm" else pm
    scripts: dict[str, str] = {}
    try:
        pkg_data = json.loads((repo_root / "package.json").read_text(encoding="utf-8"))
        if isinstance(pkg_data.get("scripts"), dict):
            scripts = {k: str(v) for k, v in pkg_data["scripts"].items()}
    except (OSError, json.JSONDecodeError):
        scripts = {}

    build_cmd = f"{run_prefix} build" if "build" in scripts else None
    test_cmd = ("npm test" if pm == "npm" else f"{pm} test") if "test" in scripts else None
    lint_cmd = f"{run_prefix} lint" if "lint" in scripts else None
    format_cmd = (
        f"{run_prefix} format:check"
        if "format:check" in scripts
        else (f"{run_prefix} format" if "format" in scripts else None)
    )
    typecheck_cmd = (
        f"{run_prefix} typecheck"
        if "typecheck" in scripts
        else ("npx tsc --noEmit" if primary == "typescript" else None)
    )

    return ResolvedToolchain(
        language=primary,
        secondary_languages=secondary,
        package_manager=pm,
        build_cmd=build_cmd,
        test_cmd=test_cmd,
        lint_cmd=lint_cmd,
        format_cmd=format_cmd,
        typecheck_cmd=typecheck_cmd,
    )


def _guess_by_extensions(repo_root: Path) -> str:
    ext_map = {
        ".py": "python",
        ".ts": "typescript",
        ".tsx": "typescript",
        ".js": "javascript",
        ".go": "go",
        ".rs": "rust",
        ".java": "java",
        ".rb": "ruby",
        ".cs": "csharp",
        ".cpp": "cpp",
        ".c": "c",
    }
    counts: dict[str, int] = {}
    for path in repo_root.rglob("*"):
        if not path.is_file() or any(part.startswith(".") or part == "node_modules" for part in path.parts):
            continue
        lang = ext_map.get(path.suffix.lower())
        if lang:
            counts[lang] = counts.get(lang, 0) + 1
    if not counts:
        return "unknown"
    return max(counts.items(), key=lambda kv: kv[1])[0]
