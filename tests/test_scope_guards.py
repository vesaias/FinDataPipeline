"""Mechanical enforcement of the project's constraints.

These exist because the repo is public and the constraints are easy to
violate accidentally -- especially the credential one.

Every path here is anchored to the repository root via
Path(__file__).resolve().parent.parent, not the process's current working
directory. Path("src") etc. would resolve against cwd, which breaks under an
IDE test runner or a CI step that cd's elsewhere before invoking pytest.

Two scopes are enforced. The Python-source scans cover src/, dashboard/ and
tests/ -- tests/ was previously exempt, and CONTRIBUTING.md claims mechanical
enforcement without qualification, so a private absolute path sat in
test_config.py unnoticed. The credential and absolute-path scans additionally
run over *every tracked file*, because what leaks when the repository is
published is whatever git is carrying, not whatever happens to end in .py.
"""
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
DASHBOARD = ROOT / "dashboard"
TESTS = ROOT / "tests"

SUSPECT_SECRET = re.compile(
    r"""(api_?key|api_?token|secret)\s*=\s*["'][A-Za-z0-9._-]{15,}["']""",
    re.IGNORECASE,
)

# settings.example.toml deliberately assigns placeholder credentials -- that
# is how it shows the shape of a key. They are the only assignments allowed
# to look like secrets, and test_example_settings_exists_and_has_no_real_key
# below asserts they are still the values actually present.
_PLACEHOLDERS = ("your-eodhd-token-here", "your-fmp-key-here")

# A drive-letter path: a single letter, a colon, then a separator. The
# alternation accepts one backslash as well as a forward slash. Requiring a
# doubled backslash meant the pattern matched only the escaped form that
# appears inside an ordinary Python string, and missed the raw-string form --
# which was the one real violation in the repository. A guard that misses its
# own motivating example is worse than no guard.
#
# The negative lookbehind keeps it from tripping on a URL scheme, which also
# ends in a letter, a colon and a slash. Requiring the letter before the
# colon not to be preceded by another word character rules that out.
#
# Note for maintainers: this module is scanned by its own tests, so do not
# write a literal drive-letter path anywhere in it, comments included.
# Assemble one from chr(92) instead, as the tests below do.
WINDOWS_PATH = re.compile(r"(?<![A-Za-z0-9_])[A-Za-z]:(?:\\|/)")

# Extensions that are not text and cannot meaningfully be grepped.
_BINARY_SUFFIXES = {
    ".parquet", ".duckdb", ".png", ".jpg", ".jpeg", ".gif", ".ico",
    ".pdf", ".zip", ".gz", ".xlsx", ".pyc", ".woff", ".woff2",
}


def python_files():
    """Every Python file the project owns -- tests included."""
    return (
        list(SRC.rglob("*.py"))
        + list(DASHBOARD.rglob("*.py"))
        + list(TESTS.rglob("*.py"))
    )


def tracked_text_files():
    """Every tracked file that can be read as text.

    Tracked, not merely present: a developer's own settings.toml is
    gitignored and holds real keys, and scanning it would fail the suite for
    doing exactly what the project tells them to do. What matters here is
    what git would publish.
    """
    try:
        out = subprocess.run(
            ["git", "-C", str(ROOT), "ls-files", "-z"],
            capture_output=True, text=True, check=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError) as exc:  # pragma: no cover
        pytest.skip(f"git is unavailable, cannot enumerate tracked files: {exc}")

    files = []
    for name in filter(None, out.split("\0")):
        path = ROOT / name
        if path.suffix.lower() in _BINARY_SUFFIXES or not path.is_file():
            continue
        files.append(path)
    return files


def _read(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8")
    except (UnicodeDecodeError, OSError):
        return None


def _secret_offenders(paths) -> list[str]:
    offenders = []
    for path in paths:
        text = _read(path)
        if text is None:
            continue
        for i, line in enumerate(text.splitlines(), 1):
            if any(placeholder in line for placeholder in _PLACEHOLDERS):
                continue
            if SUSPECT_SECRET.search(line):
                offenders.append(f"{path}:{i}")
    return offenders


# --- the patterns themselves must work -----------------------------------


def test_windows_path_pattern_catches_a_single_backslash_path():
    # Every example here is assembled from chr(92) rather than written out,
    # so that this module does not trip the scan that reads every tracked
    # file below. The first one is the guard's motivating example: the
    # absolute output path the original screener script carried, which the
    # previous pattern silently failed to match.
    bs = chr(92)
    offender = f"V:{bs}InvestProj{bs}data{bs}gold"
    assert WINDOWS_PATH.search(offender), "the guard must catch its own example"

    # The doubled form, as it appears inside an ordinary Python string.
    assert WINDOWS_PATH.search(f"V:{bs}{bs}InvestProj")
    # And the forward-slash form.
    assert WINDOWS_PATH.search("C" + ":/Users/someone")


def test_windows_path_pattern_does_not_trip_on_urls():
    for benign in (
        "https:" + "//eodhd.com/api",
        "http:" + "//example.test",
        "data/output/sample",
        "$env:FINDATAPIPELINE_OUTPUT_DIR",
        "see the docs at line 3",
    ):
        assert not WINDOWS_PATH.search(benign), benign


def test_secret_pattern_catches_a_hardcoded_key():
    offender = 'api_key = "' + "A" * 24 + '"'
    assert SUSPECT_SECRET.search(offender)
    assert not SUSPECT_SECRET.search("api_key = settings.fmp_api_key")


# --- python source scans (src/, dashboard/, tests/) ------------------------


def test_python_files_includes_tests():
    # tests/ was outside every scan while CONTRIBUTING.md claimed otherwise.
    scanned = {p.resolve() for p in python_files()}
    assert Path(__file__).resolve() in scanned


def test_no_hardcoded_credentials():
    offenders = _secret_offenders(python_files())
    assert not offenders, f"possible hardcoded secret at {offenders}"


def test_no_absolute_windows_paths():
    offenders = []
    for path in python_files():
        text = _read(path)
        if text is not None and WINDOWS_PATH.search(text):
            offenders.append(str(path))
    assert not offenders, f"absolute path in {offenders}"


def test_pandas_is_not_imported():
    # polars' .to_pandas() is fine -- plotly needs it. A direct import is not.
    direct = re.compile(r"^\s*(import pandas|from pandas)", re.MULTILINE)
    offenders = [str(p) for p in python_files() if direct.search(_read(p) or "")]
    assert not offenders, f"direct pandas import in {offenders}"


# --- every tracked file, whatever its extension ---------------------------


def test_no_credentials_in_any_tracked_file():
    offenders = _secret_offenders(tracked_text_files())
    assert not offenders, f"possible hardcoded secret at {offenders}"


def test_no_absolute_paths_in_any_tracked_file():
    offenders = []
    for path in tracked_text_files():
        text = _read(path)
        if text is None:
            continue
        for i, line in enumerate(text.splitlines(), 1):
            if WINDOWS_PATH.search(line):
                offenders.append(f"{path.relative_to(ROOT)}:{i}")
    assert not offenders, f"absolute path in {offenders}"


def test_the_sdd_working_notes_are_not_tracked():
    # They carried private-repo paths, account details and a stale copy of
    # the grain. Untracking them is only durable if it stays that way.
    tracked = {p.relative_to(ROOT).as_posix() for p in tracked_text_files()}
    assert not [p for p in tracked if p.startswith(("docs/superpowers/", ".superpowers/"))]


# --- repository hygiene ---------------------------------------------------


def test_settings_toml_is_gitignored():
    assert "settings.toml" in (ROOT / ".gitignore").read_text(encoding="utf-8")


def test_settings_toml_is_not_tracked():
    tracked = {p.relative_to(ROOT).as_posix() for p in tracked_text_files()}
    assert "settings.toml" not in tracked


def test_example_settings_exists_and_has_no_real_key():
    text = (ROOT / "settings.example.toml").read_text(encoding="utf-8")
    assert "your-eodhd-token-here" in text
    assert "your-fmp-key-here" in text


def test_readme_documents_setup():
    text = (ROOT / "README.md").read_text(encoding="utf-8").lower()
    for topic in ("settings.example.toml", "pip install", "findatapipeline fetch", "streamlit"):
        assert topic.lower() in text


def test_scope_is_fundamentals_only():
    # Prices, dividends, splits and ESG belong to a different project. The
    # vendor clients are where they would creep in first.
    from findatapipeline.vendors import eodhd, fmp

    assert eodhd.ENDPOINTS == ("fundamentals",)
    assert set(fmp.ENDPOINTS) == {
        "income-statement", "balance-sheet-statement", "cash-flow-statement",
    }
