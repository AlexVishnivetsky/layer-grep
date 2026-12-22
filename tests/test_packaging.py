from __future__ import annotations

import re
import tomllib
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent


def test_py_modules_lists_every_top_level_module():
    # secrets_filter.py was added to the repo without being added to pyproject.toml's
    # py-modules list - every test still passed (tests run with the repo root on sys.path,
    # same as any script invoked as `python cli.py`), but the installed console scripts
    # (layergrep/layergrep-mcp-server) broke with ModuleNotFoundError, since setuptools'
    # py-modules packaging (flat single-file modules, no package directory) only ships
    # modules explicitly listed here - there's no auto-discovery to fall back on.
    with (_REPO_ROOT / "pyproject.toml").open("rb") as f:
        raw = tomllib.load(f)
    declared = set(raw["tool"]["setuptools"]["py-modules"])

    actual = {p.stem for p in _REPO_ROOT.glob("*.py")}
    assert actual == declared


def _requirement_lines(filename):
    lines = (_REPO_ROOT / filename).read_text(encoding="utf-8").splitlines()
    requirements = (re.sub(r"\s*#.*", "", line).strip() for line in lines)
    return {r for r in requirements if r and not r.startswith("-r ")}


def test_requirements_files_match_pyproject():
    with (_REPO_ROOT / "pyproject.toml").open("rb") as f:
        project = tomllib.load(f)["project"]
    assert _requirement_lines("requirements.txt") == set(project["dependencies"])
    assert _requirement_lines("requirements-dev.txt") == set(project["optional-dependencies"]["dev"])
