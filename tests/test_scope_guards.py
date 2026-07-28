"""Mechanical enforcement of the project's constraints.

These exist because the repo is public and the constraints are easy to
violate accidentally -- especially the credential one.

Every path here is anchored to the repository root via
Path(__file__).resolve().parent.parent, not the process's current working
directory. Path("src") etc. would resolve against cwd, which breaks under an
IDE test runner or a CI step that cd's elsewhere before invoking pytest.
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
DASHBOARD = ROOT / "dashboard"

SUSPECT_SECRET = re.compile(
    r"""(api_?key|api_?token|secret)\s*=\s*["'][A-Za-z0-9._-]{15,}["']""",
    re.IGNORECASE,
)


def python_files():
    return list(SRC.rglob("*.py")) + list(DASHBOARD.rglob("*.py"))


def test_no_hardcoded_credentials():
    offenders = []
    for path in python_files():
        for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if SUSPECT_SECRET.search(line):
                offenders.append(f"{path}:{i}")
    assert not offenders, f"possible hardcoded secret at {offenders}"


def test_no_absolute_windows_paths():
    # A negative lookbehind keeps this from tripping on a URL scheme --
    # "https://" ends in "s:/", which matches a bare [A-Za-z]:/ check even
    # though it is not a drive letter. Requiring the letter before the colon
    # to not be preceded by another word character rules that out while
    # still catching a real "C:\..." or "V:/..." path.
    offenders = []
    windows_path = re.compile(r"(?<![A-Za-z0-9_])[A-Za-z]:(?:\\\\|/)")
    for path in python_files():
        text = path.read_text(encoding="utf-8")
        if windows_path.search(text):
            offenders.append(str(path))
    assert not offenders, f"absolute path in {offenders}"


def test_pandas_is_not_imported():
    # polars' .to_pandas() is fine -- plotly needs it. A direct import is not.
    direct = re.compile(r"^\s*(import pandas|from pandas)", re.MULTILINE)
    offenders = [
        str(p) for p in python_files()
        if direct.search(p.read_text(encoding="utf-8"))
    ]
    assert not offenders, f"direct pandas import in {offenders}"


def test_settings_toml_is_gitignored():
    assert "settings.toml" in (ROOT / ".gitignore").read_text(encoding="utf-8")


def test_example_settings_exists_and_has_no_real_key():
    text = (ROOT / "settings.example.toml").read_text(encoding="utf-8")
    assert "your-eodhd-token-here" in text
    assert "your-fmp-key-here" in text


def test_readme_documents_setup():
    text = (ROOT / "README.md").read_text(encoding="utf-8").lower()
    for topic in ("settings.example.toml", "pip install", "investunity fetch", "streamlit"):
        assert topic.lower() in text
