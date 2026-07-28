# ProjectInvestUnity Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A public Python library and dashboard that fetches company fundamentals from EODHD and FMP, harmonizes both vendors into one schema via `mapping.csv`, and reports where the vendors disagree.

**Architecture:** Four layers with one direction of dependency: `config` → `vendors` (fetch) → `normalize` (vendor JSON to long-form tables) → `unify` (harmonize and merge to wide) and `reconcile` (vendor comparison). The dashboard is a read-only Streamlit renderer over `unify` and `reconcile` output; it contains no computation. Every layer takes an explicit `Settings` object — nothing reads configuration at import time.

**Tech Stack:** Python 3.12, polars 1.39, requests, rapidfuzz, streamlit, plotly, pytest. No pandas, no openpyxl.

## Global Constraints

- **No configurable value as a literal in code.** Precedence: CLI flag → environment variable → `settings.toml` → built-in default.
- **Secrets have no default.** A missing API key raises at startup with a clear message; it never silently yields empty results.
- **No import-time side effects.** No module-level file reads, network calls, `mkdir`, or `logging.basicConfig`. This is what makes the original `01_collect_raw.py` un-importable.
- **Scope is fundamentals only** — income statement, balance sheet, cash flow. No prices, dividends, splits, ESG, insider transactions, or analyst ratings.
- **No derived indicators.** Raw vendor fields only. Nothing from InvestProj's `basic_catalog.py` or other catalogs may appear.
- **No vendor data committed** except hand-trimmed test fixtures with credentials stripped.
- **Polars only** for dataframes. Never add pandas.
- **Package name:** `investunity`. Source lives in `src/investunity/`.

## Canonical data model

Locked here because every task depends on it.

**Long-form vendor table** — output of `normalize`, one row per fact:

| Column | Type | Meaning |
|---|---|---|
| `ticker` | Utf8 | vendor's own ticker string |
| `vendor` | Utf8 | `"eodhd"` or `"fmp"` |
| `period_level` | Utf8 | `"annual"` or `"quarterly"` |
| `fiscal_year` | Int32 | fiscal year |
| `report_end_date` | Date | period end |
| `field` | Utf8 | the **vendor's** field name, verbatim |
| `value` | Float64 | parsed numeric value, nullable |

**Wide silver table** — output of `unify`, one row per company-period:

`ticker, period_level, fiscal_year, report_end_date`, then one Float64 column per `internal_name` from `mapping.csv`.

**Provenance table** — emitted alongside the silver table, same grain as long-form but with `internal_name` and a `source_vendor` column recording which vendor supplied the winning value.

**Reconcile table** — see Task 8.

## File structure

| File | Responsibility |
|---|---|
| `src/investunity/config.py` | `Settings` dataclass, load + validate, precedence chain |
| `src/investunity/parse.py` | `to_float`, `to_date`, `to_int` — pure value coercion |
| `src/investunity/mapping.py` | load `mapping.csv`, resolve vendor field → internal name |
| `src/investunity/vendors/base.py` | `fetch_json` with retry and rate limit |
| `src/investunity/vendors/eodhd.py` | EODHD URL construction and fetch |
| `src/investunity/vendors/fmp.py` | FMP URL construction and fetch |
| `src/investunity/normalize.py` | vendor JSON → long-form table |
| `src/investunity/tickers.py` | cross-vendor ticker mapping + fuzzy fallback |
| `src/investunity/unify.py` | harmonize via mapping, merge vendors, emit wide + provenance |
| `src/investunity/reconcile.py` | vendor agreement/disagreement table |
| `src/investunity/cli.py` | `fetch` / `normalize` / `unify` / `reconcile` subcommands |
| `dashboard/app.py` | Streamlit entry, page routing |
| `dashboard/views.py` | the five views, each a pure `(df) -> None` renderer |
| `data/mapping.csv` | 71-row field mapping, copied from InvestProj |
| `settings.example.toml` | every setting documented with dummy values |

---

### Task 1: Project scaffolding and configuration

**Files:**
- Create: `pyproject.toml`, `.gitignore`, `settings.example.toml`, `src/investunity/__init__.py`, `src/investunity/config.py`
- Test: `tests/test_config.py`

**Interfaces:**
- Consumes: nothing
- Produces: `Settings` frozen dataclass with fields `eodhd_api_token: str`, `eodhd_prices_token: str`, `fmp_api_key: str`, `data_dir: Path`, `raw_dir: Path`, `normalized_dir: Path`, `output_dir: Path`, `mapping_file: Path`, `ticker_file: Path`, `sleep_between_calls: float`, `retries: int`, `max_workers: int`, `timeout_seconds: float`, `eodhd_base_url: str`, `fmp_base_url: str`, `rel_diff_threshold: float`, `vendor_priority: tuple[str, ...]`, `fuzzy_threshold: int`, `log_level: str`. Plus `load_settings(config_path: Path | None = None, overrides: dict | None = None) -> Settings` and `class MissingCredentialError(RuntimeError)`.

- [ ] **Step 1: Create the package skeleton and gitignore**

`.gitignore`:

```
__pycache__/
*.py[cod]
.venv/
venv/
settings.toml
data/raw/
data/normalized/
data/output/
*.parquet
*.duckdb
.pytest_cache/
.idea/
.vscode/
```

`pyproject.toml`:

```toml
[project]
name = "investunity"
version = "0.1.0"
description = "Reconcile company fundamentals from EODHD and FMP into one schema"
requires-python = ">=3.12"
dependencies = [
    "polars>=1.39",
    "requests>=2.32",
    "rapidfuzz>=3.9",
]

[project.optional-dependencies]
dashboard = ["streamlit>=1.40", "plotly>=5.24"]
dev = ["pytest>=8.3"]

[project.scripts]
investunity = "investunity.cli:main"

[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[tool.setuptools.packages.find]
where = ["src"]

[tool.pytest.ini_options]
testpaths = ["tests"]
```

Create empty `src/investunity/__init__.py` and `tests/__init__.py`.

- [ ] **Step 2: Write the failing config tests**

`tests/test_config.py`:

```python
import os
import pytest
from pathlib import Path
from investunity.config import load_settings, Settings, MissingCredentialError


def write_config(tmp_path: Path, body: str) -> Path:
    p = tmp_path / "settings.toml"
    p.write_text(body, encoding="utf-8")
    return p


def test_loads_credentials_from_file(tmp_path):
    cfg = write_config(tmp_path, """
[credentials]
eodhd_api_token = "eod-token"
fmp_api_key = "fmp-key"
""")
    s = load_settings(cfg)
    assert s.eodhd_api_token == "eod-token"
    assert s.fmp_api_key == "fmp-key"


def test_prices_token_defaults_to_api_token(tmp_path):
    cfg = write_config(tmp_path, """
[credentials]
eodhd_api_token = "eod-token"
fmp_api_key = "fmp-key"
""")
    assert load_settings(cfg).eodhd_prices_token == "eod-token"


def test_missing_credential_raises(tmp_path):
    cfg = write_config(tmp_path, """
[credentials]
eodhd_api_token = "eod-token"
""")
    with pytest.raises(MissingCredentialError) as exc:
        load_settings(cfg)
    assert "fmp_api_key" in str(exc.value)


def test_env_var_overrides_file(tmp_path, monkeypatch):
    cfg = write_config(tmp_path, """
[credentials]
eodhd_api_token = "from-file"
fmp_api_key = "fmp-key"
""")
    monkeypatch.setenv("INVESTUNITY_EODHD_API_TOKEN", "from-env")
    assert load_settings(cfg).eodhd_api_token == "from-env"


def test_explicit_override_beats_env(tmp_path, monkeypatch):
    cfg = write_config(tmp_path, """
[credentials]
eodhd_api_token = "from-file"
fmp_api_key = "fmp-key"
""")
    monkeypatch.setenv("INVESTUNITY_EODHD_API_TOKEN", "from-env")
    s = load_settings(cfg, overrides={"eodhd_api_token": "from-cli"})
    assert s.eodhd_api_token == "from-cli"


def test_non_secret_defaults_apply(tmp_path):
    cfg = write_config(tmp_path, """
[credentials]
eodhd_api_token = "t"
fmp_api_key = "k"
""")
    s = load_settings(cfg)
    assert s.retries == 3
    assert s.max_workers == 4
    assert s.sleep_between_calls == 0.05
    assert s.rel_diff_threshold == 0.01
    assert s.fuzzy_threshold == 70
    assert s.vendor_priority == ("eodhd", "fmp")


def test_paths_derive_from_project_root(tmp_path):
    # Guards against a hardcoded absolute path like the original
    # 13_screener_app.py's `Path(r"V:\InvestProj\data\gold")`. The source
    # scan in test_scope_guards.py catches the literal; this pins the shape.
    from investunity.config import PROJECT_ROOT
    cfg = write_config(tmp_path, """
[credentials]
eodhd_api_token = "t"
fmp_api_key = "k"
""")
    s = load_settings(cfg)
    assert s.data_dir == PROJECT_ROOT / "data"
    assert s.raw_dir == s.data_dir / "raw"
    assert s.output_dir == s.data_dir / "output"


def test_settings_is_frozen(tmp_path):
    cfg = write_config(tmp_path, """
[credentials]
eodhd_api_token = "t"
fmp_api_key = "k"
""")
    s = load_settings(cfg)
    with pytest.raises(Exception):
        s.retries = 99
```

- [ ] **Step 3: Run the tests and verify they fail**

Run: `pytest tests/test_config.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'investunity.config'`

- [ ] **Step 4: Implement `config.py`**

```python
"""Configuration loading. No value that a user might change lives in code."""
from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

ENV_PREFIX = "INVESTUNITY_"
PROJECT_ROOT = Path(__file__).resolve().parents[2]


class MissingCredentialError(RuntimeError):
    """Raised at startup when a required secret is absent."""


@dataclass(frozen=True)
class Settings:
    # credentials -- no defaults, absence is fatal
    eodhd_api_token: str
    fmp_api_key: str
    eodhd_prices_token: str

    # paths
    data_dir: Path
    raw_dir: Path
    normalized_dir: Path
    output_dir: Path
    mapping_file: Path
    ticker_file: Path

    # network
    sleep_between_calls: float = 0.05
    retries: int = 3
    max_workers: int = 4
    timeout_seconds: float = 30.0
    eodhd_base_url: str = "https://eodhd.com/api"
    fmp_base_url: str = "https://financialmodelingprep.com/stable"

    # behaviour
    rel_diff_threshold: float = 0.01
    vendor_priority: tuple[str, ...] = ("eodhd", "fmp")
    fuzzy_threshold: int = 70
    log_level: str = "INFO"


_SECTIONS = ("credentials", "paths", "network", "behaviour", "logging")

_COERCE: dict[str, Any] = {
    "data_dir": Path, "raw_dir": Path, "normalized_dir": Path,
    "output_dir": Path, "mapping_file": Path, "ticker_file": Path,
    "sleep_between_calls": float, "retries": int, "max_workers": int,
    "timeout_seconds": float, "rel_diff_threshold": float,
    "fuzzy_threshold": int,
}


def _flatten(raw: dict) -> dict:
    """Collapse the TOML sections into one flat key space."""
    flat: dict[str, Any] = {}
    for section in _SECTIONS:
        flat.update(raw.get(section, {}))
    return flat


def _from_env() -> dict:
    known = {f.name for f in fields(Settings)}
    out = {}
    for name in known:
        val = os.environ.get(ENV_PREFIX + name.upper())
        if val is not None:
            out[name] = val
    return out


def load_settings(
    config_path: Path | None = None,
    overrides: dict | None = None,
) -> Settings:
    """Load settings. Precedence: overrides (CLI) > env > file > defaults."""
    raw: dict = {}
    if config_path is not None and Path(config_path).exists():
        raw = tomllib.loads(Path(config_path).read_text(encoding="utf-8"))

    values = _flatten(raw)
    values.update(_from_env())
    values.update(overrides or {})

    for key, caster in _COERCE.items():
        if key in values and values[key] is not None:
            values[key] = caster(values[key])

    if "vendor_priority" in values and isinstance(values["vendor_priority"], list):
        values["vendor_priority"] = tuple(values["vendor_priority"])

    for secret in ("eodhd_api_token", "fmp_api_key"):
        if not values.get(secret):
            raise MissingCredentialError(
                f"{secret} is not set. Add it to settings.toml under [credentials], "
                f"or set {ENV_PREFIX}{secret.upper()}. "
                f"Copy settings.example.toml to settings.toml to start."
            )

    values.setdefault("eodhd_prices_token", values["eodhd_api_token"])

    data_dir = Path(values.get("data_dir") or PROJECT_ROOT / "data")
    values["data_dir"] = data_dir
    values.setdefault("raw_dir", data_dir / "raw")
    values.setdefault("normalized_dir", data_dir / "normalized")
    values.setdefault("output_dir", data_dir / "output")
    values.setdefault("mapping_file", data_dir / "mapping.csv")
    values.setdefault("ticker_file", data_dir / "tickers.csv")

    known = {f.name for f in fields(Settings)}
    return Settings(**{k: v for k, v in values.items() if k in known})
```

- [ ] **Step 5: Run the tests and verify they pass**

Run: `pytest tests/test_config.py -v`
Expected: PASS, 8 tests

- [ ] **Step 6: Write `settings.example.toml`**

```toml
# Copy this file to settings.toml and fill in your keys.
# settings.toml is gitignored -- never commit it.
#
# Every value here can also be set as an environment variable with the
# INVESTUNITY_ prefix, e.g. INVESTUNITY_RETRIES=5, which takes precedence
# over this file. CLI flags take precedence over both.

[credentials]
# Required. Get one at https://eodhd.com
eodhd_api_token = "your-eodhd-token-here"
# Optional. Defaults to eodhd_api_token if omitted.
# eodhd_prices_token = "separate-token-if-you-have-one"
# Required. Get one at https://site.financialmodelingprep.com
fmp_api_key = "your-fmp-key-here"

[paths]
# All default to directories under the project root.
# data_dir = "data"
# raw_dir = "data/raw"
# normalized_dir = "data/normalized"
# output_dir = "data/output"
# mapping_file = "data/mapping.csv"
# ticker_file = "data/tickers.csv"

[network]
sleep_between_calls = 0.05   # seconds between requests, per worker
retries = 3                  # attempts per request before giving up
max_workers = 4              # parallel fetch workers
timeout_seconds = 30.0
# eodhd_base_url = "https://eodhd.com/api"
# fmp_base_url = "https://financialmodelingprep.com/stable"

[behaviour]
rel_diff_threshold = 0.01    # relative difference above which vendors "disagree"
vendor_priority = ["eodhd", "fmp"]  # which vendor wins when both have a value
fuzzy_threshold = 70         # rapidfuzz score floor for company-name matching

[logging]
log_level = "INFO"
```

- [ ] **Step 7: Commit**

```bash
git add pyproject.toml .gitignore settings.example.toml src tests
git commit -m "feat: project scaffolding and configuration layer"
```

---

### Task 2: Value parsers

**Files:**
- Create: `src/investunity/parse.py`
- Test: `tests/test_parse.py`

**Interfaces:**
- Consumes: nothing
- Produces: `to_float(x: Any) -> float | None`, `to_date(x: Any) -> str | None` returning ISO `YYYY-MM-DD`, `to_int(x: Any) -> int | None`

Logic ported from `InvestProj/02_bronze_normalize.py:42-95`.

- [ ] **Step 1: Write the failing tests**

`tests/test_parse.py`:

```python
import datetime as dt
from investunity.parse import to_float, to_date, to_int


def test_float_passthrough():
    assert to_float(1.5) == 1.5
    assert to_float(2) == 2.0


def test_float_european_decimal_comma():
    assert to_float("1.234,56") == 1234.56
    assert to_float("1234,56") == 1234.56


def test_float_us_thousands_separator():
    assert to_float("1,234.56") == 1234.56
    assert to_float("1234.56") == 1234.56


def test_float_plain_string():
    assert to_float("42") == 42.0


def test_float_rejects_junk():
    assert to_float("") is None
    assert to_float("  ") is None
    assert to_float(None) is None
    assert to_float("n/a") is None
    assert to_float([1]) is None


def test_date_iso_passthrough():
    assert to_date("2024-03-31") == "2024-03-31"


def test_date_strips_time():
    assert to_date("2024-03-31T00:00:00") == "2024-03-31"
    assert to_date("2024-03-31 12:34:56") == "2024-03-31"


def test_date_slash_format():
    assert to_date("2024/03/31") == "2024-03-31"


def test_date_accepts_date_objects():
    assert to_date(dt.date(2024, 3, 31)) == "2024-03-31"
    assert to_date(dt.datetime(2024, 3, 31, 9, 0)) == "2024-03-31"


def test_date_never_invents_precision():
    # A bare year is not a date. Inventing 2021-01-01 here would be a
    # silent data error, so it must stay None.
    assert to_date("2021") is None
    assert to_date("") is None
    assert to_date(None) is None
    assert to_date("not a date") is None


def test_int_basics():
    assert to_int("42") == 42
    assert to_int(42.9) == 42
    assert to_int("") is None
    assert to_int(None) is None
```

- [ ] **Step 2: Run the tests and verify they fail**

Run: `pytest tests/test_parse.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'investunity.parse'`

- [ ] **Step 3: Implement `parse.py`**

```python
"""Value coercion for messy vendor JSON.

Ported from InvestProj/02_bronze_normalize.py. The guiding rule: return None
rather than guess. A wrong number is worse than a missing one.
"""
from __future__ import annotations

import datetime as dt
from typing import Any

_DATE_FORMATS = (
    "%Y-%m-%d",
    "%Y/%m/%d",
    "%Y-%m-%d %H:%M:%S",
    "%Y/%m/%d %H:%M:%S",
)


def to_date(s: Any) -> str | None:
    """Return an ISO date string, or None if it cannot be parsed.

    A bare year like "2021" returns None -- we never invent a month and day.
    """
    if s is None:
        return None
    if isinstance(s, dt.datetime):
        return s.date().isoformat()
    if isinstance(s, dt.date):
        return s.isoformat()
    if not isinstance(s, str):
        return None
    t = s.strip().replace("T00:00:00", "")
    for fmt in _DATE_FORMATS:
        try:
            return dt.datetime.strptime(t[:19], fmt).date().isoformat()
        except ValueError:
            continue
    return None


def to_float(x: Any) -> float | None:
    """Parse a number, tolerating both European and US thousand separators."""
    if x is None or isinstance(x, bool):
        return None
    if isinstance(x, (int, float)):
        return float(x)
    if not isinstance(x, str):
        return None
    t = x.strip()
    if not t:
        return None
    # Whichever separator appears last is the decimal point:
    # "1.234,56" is European (comma last), "1,234.56" is US (dot last).
    # The original InvestProj code tested `count(",") > 0 and count(".") == 0`,
    # which sent "1.234,56" down the US branch and returned 1.23456.
    if t.rfind(",") > t.rfind("."):
        t = t.replace(".", "").replace(",", ".")
    else:
        t = t.replace(",", "")
    try:
        return float(t)
    except ValueError:
        return None


def to_int(x: Any) -> int | None:
    """Parse an integer via to_float, truncating toward zero."""
    f = to_float(x)
    return None if f is None else int(f)
```

- [ ] **Step 4: Run the tests and verify they pass**

Run: `pytest tests/test_parse.py -v`
Expected: PASS, 11 tests

- [ ] **Step 5: Commit**

```bash
git add src/investunity/parse.py tests/test_parse.py
git commit -m "feat: value parsers for vendor JSON coercion"
```

---

### Task 3: Field mapping

**Files:**
- Create: `src/investunity/mapping.py`, `data/mapping.csv`
- Test: `tests/test_mapping.py`

**Interfaces:**
- Consumes: `Settings.mapping_file`
- Produces: `FieldMap` class with `.rows: list[MappingRow]`, `.internal_for(vendor: str, field: str) -> str | None`, `.vendor_field(vendor: str, internal: str) -> str | None`, `.internal_names() -> list[str]`, `.vendor_only(vendor: str) -> list[str]`; `MappingRow` dataclass with `internal_name`, `eod_field`, `fmp_field`; `load_field_map(path: Path) -> FieldMap`.

- [ ] **Step 1: Copy the mapping file**

```bash
cp "V:/InvestProj/mapping.csv" "V:/ProjectInvestUnity/data/mapping.csv"
```

Confirm it is semicolon-delimited with header `internal_name;eod_field;fmp_field` and 71 data rows.

- [ ] **Step 2: Write the failing tests**

`tests/test_mapping.py`:

```python
import pytest
from pathlib import Path
from investunity.mapping import load_field_map, FieldMap

FIXTURE = """internal_name;eod_field;fmp_field
cfo;totalCashFromOperatingActivities;netCashProvidedByOperatingActivities
accountsPayable;accountsPayable;accountPayables
equity;;totalEquity
cpltd;shortLongTermDebt;
"""


@pytest.fixture
def fm(tmp_path) -> FieldMap:
    p = tmp_path / "mapping.csv"
    p.write_text(FIXTURE, encoding="utf-8")
    return load_field_map(p)


def test_resolves_eodhd_field_to_internal(fm):
    assert fm.internal_for("eodhd", "totalCashFromOperatingActivities") == "cfo"


def test_resolves_fmp_field_to_internal(fm):
    assert fm.internal_for("fmp", "netCashProvidedByOperatingActivities") == "cfo"


def test_differing_vendor_names_collapse_to_one_internal(fm):
    assert fm.internal_for("eodhd", "accountsPayable") == "accountsPayable"
    assert fm.internal_for("fmp", "accountPayables") == "accountsPayable"


def test_unknown_field_returns_none(fm):
    assert fm.internal_for("eodhd", "somethingElse") is None


def test_reverse_lookup(fm):
    assert fm.vendor_field("fmp", "cfo") == "netCashProvidedByOperatingActivities"
    assert fm.vendor_field("eodhd", "cfo") == "totalCashFromOperatingActivities"


def test_blank_means_vendor_lacks_the_field(fm):
    assert fm.vendor_field("eodhd", "equity") is None
    assert fm.vendor_field("fmp", "cpltd") is None


def test_vendor_only_lists_single_source_fields(fm):
    assert fm.vendor_only("fmp") == ["equity"]
    assert fm.vendor_only("eodhd") == ["cpltd"]


def test_internal_names_preserve_file_order(fm):
    assert fm.internal_names() == ["cfo", "accountsPayable", "equity", "cpltd"]


def test_rejects_unknown_vendor(fm):
    with pytest.raises(ValueError):
        fm.internal_for("bloomberg", "anything")


def test_handles_utf8_bom(tmp_path):
    p = tmp_path / "bom.csv"
    p.write_text(FIXTURE, encoding="utf-8-sig")
    assert load_field_map(p).internal_for("eodhd", "accountsPayable") == "accountsPayable"


def test_real_mapping_file_loads():
    fm = load_field_map(Path("data/mapping.csv"))
    assert len(fm.rows) >= 70
    assert fm.internal_for("eodhd", "totalCashFromOperatingActivities") == "cfo"
```

- [ ] **Step 3: Run the tests and verify they fail**

Run: `pytest tests/test_mapping.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'investunity.mapping'`

- [ ] **Step 4: Implement `mapping.py`**

```python
"""The field mapping: the heart of this project.

mapping.csv records, for each internal field name, what EODHD calls it and
what FMP calls it. A blank means that vendor does not carry the field at all.
"""
from __future__ import annotations

import csv
import io
from dataclasses import dataclass
from pathlib import Path

VENDORS = ("eodhd", "fmp")
_COLUMN = {"eodhd": "eod_field", "fmp": "fmp_field"}


@dataclass(frozen=True)
class MappingRow:
    internal_name: str
    eod_field: str
    fmp_field: str

    def field_for(self, vendor: str) -> str:
        return self.eod_field if vendor == "eodhd" else self.fmp_field


class FieldMap:
    def __init__(self, rows: list[MappingRow]) -> None:
        self.rows = rows
        self._to_internal: dict[str, dict[str, str]] = {v: {} for v in VENDORS}
        for row in rows:
            for vendor in VENDORS:
                field = row.field_for(vendor)
                if field:
                    self._to_internal[vendor][field] = row.internal_name

    @staticmethod
    def _check_vendor(vendor: str) -> None:
        if vendor not in VENDORS:
            raise ValueError(f"unknown vendor {vendor!r}; expected one of {VENDORS}")

    def internal_for(self, vendor: str, field: str) -> str | None:
        self._check_vendor(vendor)
        return self._to_internal[vendor].get(field)

    def vendor_field(self, vendor: str, internal: str) -> str | None:
        self._check_vendor(vendor)
        for row in self.rows:
            if row.internal_name == internal:
                return row.field_for(vendor) or None
        return None

    def internal_names(self) -> list[str]:
        return [r.internal_name for r in self.rows]

    def vendor_only(self, vendor: str) -> list[str]:
        """Internal names this vendor carries and the other does not."""
        self._check_vendor(vendor)
        other = [v for v in VENDORS if v != vendor][0]
        return [
            r.internal_name for r in self.rows
            if r.field_for(vendor) and not r.field_for(other)
        ]


def load_field_map(path: Path) -> FieldMap:
    text = Path(path).read_text(encoding="utf-8-sig", errors="ignore")
    reader = csv.DictReader(io.StringIO(text), delimiter=";")
    rows = []
    for r in reader:
        name = (r.get("internal_name") or "").strip()
        if not name:
            continue
        rows.append(MappingRow(
            internal_name=name,
            eod_field=(r.get("eod_field") or "").strip(),
            fmp_field=(r.get("fmp_field") or "").strip(),
        ))
    if not rows:
        raise ValueError(f"no mapping rows found in {path}")
    return FieldMap(rows)
```

- [ ] **Step 5: Run the tests and verify they pass**

Run: `pytest tests/test_mapping.py -v`
Expected: PASS, 11 tests

- [ ] **Step 6: Commit**

```bash
git add src/investunity/mapping.py tests/test_mapping.py data/mapping.csv
git commit -m "feat: field mapping between EODHD and FMP schemas"
```

---

### Task 4: Vendor clients

**Files:**
- Create: `src/investunity/vendors/__init__.py`, `src/investunity/vendors/base.py`, `src/investunity/vendors/eodhd.py`, `src/investunity/vendors/fmp.py`
- Test: `tests/test_vendors.py`

**Interfaces:**
- Consumes: `Settings`
- Produces: `build_url(settings, endpoint, ticker) -> tuple[str, dict]` in each vendor module; `ENDPOINTS: tuple[str, ...]` in each; `fetch_json(url, params, settings) -> tuple[bool, Any, int | None]`; `fetch_ticker(settings, ticker) -> dict[str, Any]`.

Per the spec, network behaviour is not tested — only URL and parameter construction, which is where the bugs actually live.

- [ ] **Step 1: Write the failing tests**

`tests/test_vendors.py`:

```python
import pytest
from pathlib import Path
from investunity.config import Settings
from investunity.vendors import eodhd, fmp


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(
        eodhd_api_token="EOD_TOKEN",
        fmp_api_key="FMP_KEY",
        eodhd_prices_token="EOD_PRICES",
        data_dir=tmp_path,
        raw_dir=tmp_path / "raw",
        normalized_dir=tmp_path / "normalized",
        output_dir=tmp_path / "output",
        mapping_file=tmp_path / "mapping.csv",
        ticker_file=tmp_path / "tickers.csv",
    )


def test_eodhd_fundamentals_url(settings):
    url, params = eodhd.build_url(settings, "fundamentals", "AAPL.US")
    assert url == "https://eodhd.com/api/fundamentals/AAPL.US"
    assert params["api_token"] == "EOD_TOKEN"
    assert params["fmt"] == "json"


def test_eodhd_url_honours_configured_base(settings):
    s = dataclass_replace(settings, eodhd_base_url="https://example.test/api")
    url, _ = eodhd.build_url(s, "fundamentals", "AAPL.US")
    assert url.startswith("https://example.test/api")


def test_fmp_statement_urls(settings):
    url, params = fmp.build_url(settings, "income-statement", "AAPL")
    assert url == "https://financialmodelingprep.com/stable/income-statement"
    assert params["symbol"] == "AAPL"
    assert params["apikey"] == "FMP_KEY"


def test_endpoints_are_fundamentals_only():
    # Scope guard: prices, dividends, splits, ESG must not creep in.
    assert eodhd.ENDPOINTS == ("fundamentals",)
    assert set(fmp.ENDPOINTS) == {
        "income-statement", "balance-sheet-statement", "cash-flow-statement",
    }


def test_no_token_appears_in_url_itself(settings):
    url, _ = eodhd.build_url(settings, "fundamentals", "AAPL.US")
    assert "EOD_TOKEN" not in url


def dataclass_replace(s: Settings, **kw) -> Settings:
    import dataclasses
    return dataclasses.replace(s, **kw)
```

- [ ] **Step 2: Run the tests and verify they fail**

Run: `pytest tests/test_vendors.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'investunity.vendors'`

- [ ] **Step 3: Implement `vendors/base.py`**

```python
"""Shared HTTP fetching with retry and rate limiting."""
from __future__ import annotations

import logging
import time
from typing import Any

import requests

from investunity.config import Settings

log = logging.getLogger(__name__)


def fetch_json(
    url: str,
    params: dict[str, Any],
    settings: Settings,
) -> tuple[bool, Any, int | None]:
    """GET a JSON payload. Returns (ok, payload, status_code).

    Retries on transport errors and 5xx. A 4xx is not retried -- the request
    is wrong and repeating it will not help.
    """
    last_status: int | None = None
    for attempt in range(1, settings.retries + 1):
        try:
            resp = requests.get(url, params=params, timeout=settings.timeout_seconds)
            last_status = resp.status_code
            if resp.status_code == 200:
                return True, resp.json(), 200
            if 400 <= resp.status_code < 500:
                log.warning("%s returned %s; not retrying", url, resp.status_code)
                return False, None, resp.status_code
            log.warning(
                "%s returned %s (attempt %s/%s)",
                url, resp.status_code, attempt, settings.retries,
            )
        except (requests.RequestException, ValueError) as exc:
            log.warning("%s failed: %s (attempt %s/%s)", url, exc, attempt, settings.retries)
        if attempt < settings.retries:
            time.sleep(settings.sleep_between_calls * attempt)
    return False, None, last_status
```

- [ ] **Step 4: Implement `vendors/eodhd.py`**

```python
"""EODHD client. Fundamentals only -- see the scope constraint."""
from __future__ import annotations

from typing import Any

from investunity.config import Settings
from investunity.vendors.base import fetch_json

ENDPOINTS: tuple[str, ...] = ("fundamentals",)


def build_url(settings: Settings, endpoint: str, ticker: str) -> tuple[str, dict[str, Any]]:
    if endpoint not in ENDPOINTS:
        raise ValueError(f"unsupported EODHD endpoint {endpoint!r}")
    url = f"{settings.eodhd_base_url}/{endpoint}/{ticker}"
    params = {"api_token": settings.eodhd_api_token, "fmt": "json"}
    return url, params


def fetch_ticker(settings: Settings, ticker: str) -> dict[str, Any]:
    """Fetch every supported endpoint for one ticker."""
    out: dict[str, Any] = {}
    for endpoint in ENDPOINTS:
        url, params = build_url(settings, endpoint, ticker)
        ok, payload, _ = fetch_json(url, params, settings)
        if ok:
            out[endpoint] = payload
    return out
```

- [ ] **Step 5: Implement `vendors/fmp.py`**

```python
"""FMP client. The three fundamental statements only."""
from __future__ import annotations

from typing import Any

from investunity.config import Settings
from investunity.vendors.base import fetch_json

ENDPOINTS: tuple[str, ...] = (
    "income-statement",
    "balance-sheet-statement",
    "cash-flow-statement",
)


def build_url(settings: Settings, endpoint: str, ticker: str) -> tuple[str, dict[str, Any]]:
    if endpoint not in ENDPOINTS:
        raise ValueError(f"unsupported FMP endpoint {endpoint!r}")
    url = f"{settings.fmp_base_url}/{endpoint}"
    params = {"symbol": ticker, "apikey": settings.fmp_api_key}
    return url, params


def fetch_ticker(settings: Settings, ticker: str, period: str = "annual") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for endpoint in ENDPOINTS:
        url, params = build_url(settings, endpoint, ticker)
        params["period"] = period
        ok, payload, _ = fetch_json(url, params, settings)
        if ok:
            out[endpoint] = payload
    return out
```

Create an empty `src/investunity/vendors/__init__.py`.

- [ ] **Step 6: Run the tests and verify they pass**

Run: `pytest tests/test_vendors.py -v`
Expected: PASS, 5 tests

- [ ] **Step 7: Commit**

```bash
git add src/investunity/vendors tests/test_vendors.py
git commit -m "feat: EODHD and FMP fetch clients"
```

---

### Task 5: Normalize vendor JSON to long form

**Files:**
- Create: `src/investunity/normalize.py`
- Test: `tests/test_normalize.py`, `tests/fixtures/eodhd_fundamentals.json`, `tests/fixtures/fmp_income_statement.json`

**Interfaces:**
- Consumes: `parse.to_float`, `parse.to_date`
- Produces: `normalize_eodhd(payload: dict, ticker: str) -> pl.DataFrame`, `normalize_fmp(payload: list, ticker: str) -> pl.DataFrame`, `LONG_SCHEMA: dict[str, pl.DataType]`. Both return the long-form schema from the data-model section.

EODHD nests statements as `Financials.Income_Statement.yearly.{date}.{field}`; FMP returns a flat list of period records. Ported from `InvestProj/02_bronze_normalize.py:105-183` and `:487-522`.

- [ ] **Step 1: Create the fixtures**

`tests/fixtures/eodhd_fundamentals.json` — hand-trimmed, no credentials:

```json
{
  "General": {"Code": "AAPL", "Name": "Apple Inc"},
  "Financials": {
    "Income_Statement": {
      "yearly": {
        "2023-09-30": {
          "date": "2023-09-30",
          "totalRevenue": "383285000000",
          "costOfRevenue": "214137000000",
          "netIncome": "96995000000"
        },
        "2022-09-30": {
          "date": "2022-09-30",
          "totalRevenue": "394328000000",
          "costOfRevenue": "223546000000",
          "netIncome": "99803000000"
        }
      }
    },
    "Cash_Flow": {
      "yearly": {
        "2023-09-30": {
          "date": "2023-09-30",
          "totalCashFromOperatingActivities": "110543000000"
        }
      }
    }
  }
}
```

`tests/fixtures/fmp_income_statement.json`:

```json
[
  {
    "symbol": "AAPL",
    "date": "2023-09-30",
    "fiscalYear": "2023",
    "period": "FY",
    "revenue": 383285000000,
    "costOfRevenue": 214137000000,
    "netIncome": 96995000000
  },
  {
    "symbol": "AAPL",
    "date": "2022-09-30",
    "fiscalYear": "2022",
    "period": "FY",
    "revenue": 394328000000,
    "costOfRevenue": 223546000000,
    "netIncome": 99803000000
  }
]
```

- [ ] **Step 2: Write the failing tests**

`tests/test_normalize.py`:

```python
import json
from pathlib import Path

import polars as pl
import pytest

from investunity.normalize import normalize_eodhd, normalize_fmp, LONG_SCHEMA

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def eodhd_payload():
    return json.loads((FIXTURES / "eodhd_fundamentals.json").read_text(encoding="utf-8"))


@pytest.fixture
def fmp_payload():
    return json.loads((FIXTURES / "fmp_income_statement.json").read_text(encoding="utf-8"))


def test_eodhd_produces_long_schema(eodhd_payload):
    df = normalize_eodhd(eodhd_payload, "AAPL.US")
    assert set(df.columns) == set(LONG_SCHEMA)
    assert df.height > 0


def test_eodhd_unnests_yearly_statements(eodhd_payload):
    df = normalize_eodhd(eodhd_payload, "AAPL.US")
    rev = df.filter(
        (pl.col("field") == "totalRevenue") & (pl.col("fiscal_year") == 2023)
    )
    assert rev.height == 1
    assert rev["value"][0] == 383285000000.0


def test_eodhd_string_numbers_become_floats(eodhd_payload):
    df = normalize_eodhd(eodhd_payload, "AAPL.US")
    assert df.schema["value"] == pl.Float64


def test_eodhd_covers_multiple_statements(eodhd_payload):
    df = normalize_eodhd(eodhd_payload, "AAPL.US")
    fields = set(df["field"].to_list())
    assert "totalRevenue" in fields
    assert "totalCashFromOperatingActivities" in fields


def test_eodhd_drops_the_date_field_itself(eodhd_payload):
    # "date" is metadata, not a fact -- it must not become a row.
    df = normalize_eodhd(eodhd_payload, "AAPL.US")
    assert "date" not in set(df["field"].to_list())


def test_eodhd_tags_vendor_and_ticker(eodhd_payload):
    df = normalize_eodhd(eodhd_payload, "AAPL.US")
    assert df["vendor"].unique().to_list() == ["eodhd"]
    assert df["ticker"].unique().to_list() == ["AAPL.US"]


def test_fmp_produces_long_schema(fmp_payload):
    df = normalize_fmp(fmp_payload, "AAPL")
    assert set(df.columns) == set(LONG_SCHEMA)
    assert df.height > 0


def test_fmp_extracts_values(fmp_payload):
    df = normalize_fmp(fmp_payload, "AAPL")
    rev = df.filter((pl.col("field") == "revenue") & (pl.col("fiscal_year") == 2023))
    assert rev["value"][0] == 383285000000.0


def test_fmp_drops_non_numeric_metadata(fmp_payload):
    df = normalize_fmp(fmp_payload, "AAPL")
    fields = set(df["field"].to_list())
    for meta in ("symbol", "date", "period", "fiscalYear"):
        assert meta not in fields


def test_fmp_tags_vendor(fmp_payload):
    df = normalize_fmp(fmp_payload, "AAPL")
    assert df["vendor"].unique().to_list() == ["fmp"]


def test_empty_payloads_return_empty_frame_not_error():
    assert normalize_eodhd({}, "AAPL.US").height == 0
    assert normalize_fmp([], "AAPL").height == 0
    assert set(normalize_eodhd({}, "AAPL.US").columns) == set(LONG_SCHEMA)


def test_both_vendors_are_concatenable(eodhd_payload, fmp_payload):
    a = normalize_eodhd(eodhd_payload, "AAPL.US")
    b = normalize_fmp(fmp_payload, "AAPL")
    combined = pl.concat([a, b.select(a.columns)])
    assert combined.height == a.height + b.height
```

- [ ] **Step 3: Run the tests and verify they fail**

Run: `pytest tests/test_normalize.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'investunity.normalize'`

- [ ] **Step 4: Implement `normalize.py`**

```python
"""Turn vendor JSON into one long-form table.

EODHD nests statements under Financials.<Statement>.yearly.<date>.<field>.
FMP returns a flat list of period records. Both collapse to one row per fact.
"""
from __future__ import annotations

from typing import Any

import polars as pl

from investunity.parse import to_date, to_float

LONG_SCHEMA: dict[str, Any] = {
    "ticker": pl.Utf8,
    "vendor": pl.Utf8,
    "period_level": pl.Utf8,
    "fiscal_year": pl.Int32,
    "report_end_date": pl.Utf8,
    "field": pl.Utf8,
    "value": pl.Float64,
}

# Keys that describe the period rather than report a fact.
_METADATA_KEYS = {
    "date", "symbol", "period", "fiscalYear", "calendarYear", "cik",
    "link", "finalLink", "reportedCurrency", "currency", "currency_symbol",
    "acceptedDate", "filingDate", "filing_date", "reportDate", "endDate",
}

_EODHD_STATEMENTS = ("Income_Statement", "Balance_Sheet", "Cash_Flow")
_PERIOD_KEYS = {"yearly": "annual", "quarterly": "quarterly"}


def _empty() -> pl.DataFrame:
    return pl.DataFrame(schema=LONG_SCHEMA)


def _rows_to_frame(rows: list[dict]) -> pl.DataFrame:
    if not rows:
        return _empty()
    return pl.DataFrame(rows, schema=LONG_SCHEMA)


def normalize_eodhd(payload: dict, ticker: str) -> pl.DataFrame:
    """Flatten an EODHD fundamentals payload into long form."""
    financials = (payload or {}).get("Financials") or {}
    rows: list[dict] = []
    for statement in _EODHD_STATEMENTS:
        block = financials.get(statement) or {}
        for period_key, period_level in _PERIOD_KEYS.items():
            periods = block.get(period_key) or {}
            for raw_date, record in periods.items():
                if not isinstance(record, dict):
                    continue
                end_date = to_date(record.get("date")) or to_date(raw_date)
                if end_date is None:
                    continue
                year = int(end_date[:4])
                for field, raw_value in record.items():
                    if field in _METADATA_KEYS:
                        continue
                    value = to_float(raw_value)
                    if value is None:
                        continue
                    rows.append({
                        "ticker": ticker,
                        "vendor": "eodhd",
                        "period_level": period_level,
                        "fiscal_year": year,
                        "report_end_date": end_date,
                        "field": field,
                        "value": value,
                    })
    return _rows_to_frame(rows)


def normalize_fmp(payload: list, ticker: str) -> pl.DataFrame:
    """Flatten one FMP statement response into long form."""
    rows: list[dict] = []
    for record in payload or []:
        if not isinstance(record, dict):
            continue
        end_date = to_date(record.get("date"))
        if end_date is None:
            continue
        period = str(record.get("period") or "FY").upper()
        period_level = "annual" if period == "FY" else "quarterly"
        year = int(record.get("fiscalYear") or end_date[:4])
        for field, raw_value in record.items():
            if field in _METADATA_KEYS:
                continue
            value = to_float(raw_value)
            if value is None:
                continue
            rows.append({
                "ticker": ticker,
                "vendor": "fmp",
                "period_level": period_level,
                "fiscal_year": year,
                "report_end_date": end_date,
                "field": field,
                "value": value,
            })
    return _rows_to_frame(rows)
```

- [ ] **Step 5: Run the tests and verify they pass**

Run: `pytest tests/test_normalize.py -v`
Expected: PASS, 12 tests

- [ ] **Step 6: Commit**

```bash
git add src/investunity/normalize.py tests/test_normalize.py tests/fixtures
git commit -m "feat: normalize vendor JSON to long-form tables"
```

---

### Task 6: Cross-vendor ticker mapping

**Files:**
- Create: `src/investunity/tickers.py`, `data/tickers.example.csv`
- Test: `tests/test_tickers.py`

**Interfaces:**
- Consumes: `Settings.ticker_file`, `Settings.fuzzy_threshold`
- Produces: `TickerMap` with `.pairs: list[TickerPair]`, `.fmp_to_eodhd(fmp: str) -> str | None`, `.eodhd_to_fmp(eodhd: str) -> str | None`, `.unified(eodhd: str | None, fmp: str | None) -> str`; `TickerPair` dataclass with `eodhd_ticker`, `fmp_ticker`, `name`; `load_ticker_map(path: Path) -> TickerMap`; `match_by_name(left: list[str], right: list[str], threshold: int) -> list[tuple[str, str, float]]`.

The `.xlsx` mapping of the original becomes CSV, which removes the pandas and openpyxl dependencies. EODHD tickers carry an exchange suffix (`AAPL.US`); FMP does not (`AAPL`).

- [ ] **Step 1: Write the failing tests**

`tests/test_tickers.py`:

```python
import pytest
from investunity.tickers import load_ticker_map, match_by_name

FIXTURE = """eodhd_ticker,fmp_ticker,name
AAPL.US,AAPL,Apple Inc
SAP.XETRA,SAP,SAP SE
NESN.SW,NESN.SW,Nestle SA
"""


@pytest.fixture
def tm(tmp_path):
    p = tmp_path / "tickers.csv"
    p.write_text(FIXTURE, encoding="utf-8")
    return load_ticker_map(p)


def test_maps_fmp_to_eodhd(tm):
    assert tm.fmp_to_eodhd("AAPL") == "AAPL.US"
    assert tm.fmp_to_eodhd("SAP") == "SAP.XETRA"


def test_maps_eodhd_to_fmp(tm):
    assert tm.eodhd_to_fmp("SAP.XETRA") == "SAP"


def test_unknown_ticker_returns_none(tm):
    assert tm.fmp_to_eodhd("NOSUCH") is None
    assert tm.eodhd_to_fmp("NOSUCH.US") is None


def test_unified_prefers_eodhd_form(tm):
    assert tm.unified("AAPL.US", "AAPL") == "AAPL.US"


def test_unified_falls_back_when_eodhd_absent(tm):
    assert tm.unified(None, "AAPL") == "AAPL.US"


def test_unified_uses_raw_fmp_when_unmapped(tm):
    assert tm.unified(None, "UNMAPPED") == "UNMAPPED"


def test_pairs_count(tm):
    assert len(tm.pairs) == 3


def test_fuzzy_matches_close_company_names():
    result = match_by_name(["Apple Inc"], ["Apple Inc."], threshold=70)
    assert len(result) == 1
    assert result[0][0] == "Apple Inc"
    assert result[0][1] == "Apple Inc."
    assert result[0][2] >= 70


def test_fuzzy_rejects_unrelated_names():
    assert match_by_name(["Apple Inc"], ["Zurich Insurance"], threshold=70) == []


def test_fuzzy_threshold_is_respected():
    loose = match_by_name(["Apple Inc"], ["Apple Computer"], threshold=50)
    strict = match_by_name(["Apple Inc"], ["Apple Computer"], threshold=99)
    assert len(loose) >= len(strict)
```

- [ ] **Step 2: Run the tests and verify they fail**

Run: `pytest tests/test_tickers.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'investunity.tickers'`

- [ ] **Step 3: Implement `tickers.py`**

```python
"""Cross-vendor ticker mapping.

EODHD tickers carry an exchange suffix (AAPL.US); FMP usually does not (AAPL).
The unified ticker is the EODHD form, because the suffix disambiguates dual
listings that FMP's bare symbol cannot.
"""
from __future__ import annotations

import csv
import io
from dataclasses import dataclass
from pathlib import Path

from rapidfuzz import fuzz


@dataclass(frozen=True)
class TickerPair:
    eodhd_ticker: str
    fmp_ticker: str
    name: str = ""


class TickerMap:
    def __init__(self, pairs: list[TickerPair]) -> None:
        self.pairs = pairs
        self._fmp_to_eod = {p.fmp_ticker: p.eodhd_ticker for p in pairs if p.fmp_ticker}
        self._eod_to_fmp = {p.eodhd_ticker: p.fmp_ticker for p in pairs if p.eodhd_ticker}

    def fmp_to_eodhd(self, fmp: str) -> str | None:
        return self._fmp_to_eod.get(fmp)

    def eodhd_to_fmp(self, eodhd: str) -> str | None:
        return self._eod_to_fmp.get(eodhd)

    def unified(self, eodhd: str | None, fmp: str | None) -> str:
        """The canonical ticker for a company seen under either vendor's name."""
        if eodhd:
            return eodhd
        if fmp:
            return self.fmp_to_eodhd(fmp) or fmp
        raise ValueError("at least one of eodhd or fmp ticker is required")


def load_ticker_map(path: Path) -> TickerMap:
    text = Path(path).read_text(encoding="utf-8-sig", errors="ignore")
    reader = csv.DictReader(io.StringIO(text))
    pairs = []
    for r in reader:
        eod = (r.get("eodhd_ticker") or "").strip()
        fmp = (r.get("fmp_ticker") or "").strip()
        if not eod and not fmp:
            continue
        pairs.append(TickerPair(eod, fmp, (r.get("name") or "").strip()))
    return TickerMap(pairs)


def match_by_name(
    left: list[str],
    right: list[str],
    threshold: int,
) -> list[tuple[str, str, float]]:
    """Fuzzy-match company names, best right-hand candidate per left name.

    Used only when the ticker file has no entry -- a fallback, not the
    primary path, because name matching is inherently uncertain.
    """
    out: list[tuple[str, str, float]] = []
    for a in left:
        best: tuple[str, float] | None = None
        for b in right:
            score = fuzz.token_sort_ratio(a, b)
            if score >= threshold and (best is None or score > best[1]):
                best = (b, score)
        if best is not None:
            out.append((a, best[0], best[1]))
    return out
```

- [ ] **Step 4: Write `data/tickers.example.csv`**

```csv
eodhd_ticker,fmp_ticker,name
AAPL.US,AAPL,Apple Inc
MSFT.US,MSFT,Microsoft Corporation
SAP.XETRA,SAP,SAP SE
```

- [ ] **Step 5: Run the tests and verify they pass**

Run: `pytest tests/test_tickers.py -v`
Expected: PASS, 10 tests

- [ ] **Step 6: Commit**

```bash
git add src/investunity/tickers.py tests/test_tickers.py data/tickers.example.csv
git commit -m "feat: cross-vendor ticker mapping with fuzzy name fallback"
```

---

### Task 7: Unify

**Files:**
- Create: `src/investunity/unify.py`
- Test: `tests/test_unify.py`

**Interfaces:**
- Consumes: `FieldMap`, `TickerMap`, long-form frames from `normalize`, `Settings.vendor_priority`
- Produces: `harmonize(long_df: pl.DataFrame, field_map: FieldMap) -> pl.DataFrame` adding an `internal_name` column and dropping unmapped fields; `unify(eodhd_long, fmp_long, field_map, ticker_map, vendor_priority) -> tuple[pl.DataFrame, pl.DataFrame]` returning `(wide_silver, provenance)`.

Ported in spirit from `InvestProj/03_silver_unify.py:694-720`, rewritten as a data-driven join rather than a per-field loop.

- [ ] **Step 1: Write the failing tests**

`tests/test_unify.py`:

```python
import polars as pl
import pytest

from investunity.mapping import FieldMap, MappingRow
from investunity.tickers import TickerMap, TickerPair
from investunity.unify import harmonize, unify
from investunity.normalize import LONG_SCHEMA


@pytest.fixture
def field_map():
    return FieldMap([
        MappingRow("cfo", "totalCashFromOperatingActivities", "netCashProvidedByOperatingActivities"),
        MappingRow("revenue", "totalRevenue", "revenue"),
        MappingRow("equity", "", "totalEquity"),
    ])


@pytest.fixture
def ticker_map():
    return TickerMap([TickerPair("AAPL.US", "AAPL", "Apple Inc")])


def long_frame(rows):
    return pl.DataFrame(rows, schema=LONG_SCHEMA)


@pytest.fixture
def eodhd_long():
    return long_frame([
        {"ticker": "AAPL.US", "vendor": "eodhd", "period_level": "annual",
         "fiscal_year": 2023, "report_end_date": "2023-09-30",
         "field": "totalRevenue", "value": 383285.0},
        {"ticker": "AAPL.US", "vendor": "eodhd", "period_level": "annual",
         "fiscal_year": 2023, "report_end_date": "2023-09-30",
         "field": "unmappedThing", "value": 1.0},
    ])


@pytest.fixture
def fmp_long():
    return long_frame([
        {"ticker": "AAPL", "vendor": "fmp", "period_level": "annual",
         "fiscal_year": 2023, "report_end_date": "2023-09-30",
         "field": "revenue", "value": 383285.0},
        {"ticker": "AAPL", "vendor": "fmp", "period_level": "annual",
         "fiscal_year": 2023, "report_end_date": "2023-09-30",
         "field": "totalEquity", "value": 62146.0},
    ])


def test_harmonize_adds_internal_name(eodhd_long, field_map):
    out = harmonize(eodhd_long, field_map)
    assert "internal_name" in out.columns
    assert set(out["internal_name"].to_list()) == {"revenue"}


def test_harmonize_drops_unmapped_fields(eodhd_long, field_map):
    out = harmonize(eodhd_long, field_map)
    assert "unmappedThing" not in set(out["field"].to_list())


def test_harmonize_collapses_vendor_names(eodhd_long, fmp_long, field_map):
    a = harmonize(eodhd_long, field_map)
    b = harmonize(fmp_long, field_map)
    assert "revenue" in a["internal_name"].to_list()
    assert "revenue" in b["internal_name"].to_list()


def test_unify_produces_one_row_per_company_period(eodhd_long, fmp_long, field_map, ticker_map):
    wide, _ = unify(eodhd_long, fmp_long, field_map, ticker_map, ("eodhd", "fmp"))
    assert wide.height == 1
    assert wide["ticker"][0] == "AAPL.US"
    assert wide["fiscal_year"][0] == 2023


def test_unify_maps_fmp_ticker_to_eodhd_form(eodhd_long, fmp_long, field_map, ticker_map):
    wide, _ = unify(eodhd_long, fmp_long, field_map, ticker_map, ("eodhd", "fmp"))
    assert wide["ticker"].unique().to_list() == ["AAPL.US"]


def test_unify_fills_gaps_from_secondary_vendor(eodhd_long, fmp_long, field_map, ticker_map):
    # equity exists only at FMP -- it must survive into the unified table.
    wide, _ = unify(eodhd_long, fmp_long, field_map, ticker_map, ("eodhd", "fmp"))
    assert wide["equity"][0] == 62146.0


def test_vendor_priority_decides_the_winner(field_map, ticker_map):
    eod = long_frame([{"ticker": "AAPL.US", "vendor": "eodhd", "period_level": "annual",
                       "fiscal_year": 2023, "report_end_date": "2023-09-30",
                       "field": "totalRevenue", "value": 100.0}])
    fmp = long_frame([{"ticker": "AAPL", "vendor": "fmp", "period_level": "annual",
                       "fiscal_year": 2023, "report_end_date": "2023-09-30",
                       "field": "revenue", "value": 200.0}])
    eod_first, _ = unify(eod, fmp, field_map, ticker_map, ("eodhd", "fmp"))
    fmp_first, _ = unify(eod, fmp, field_map, ticker_map, ("fmp", "eodhd"))
    assert eod_first["revenue"][0] == 100.0
    assert fmp_first["revenue"][0] == 200.0


def test_provenance_records_the_source_vendor(eodhd_long, fmp_long, field_map, ticker_map):
    _, prov = unify(eodhd_long, fmp_long, field_map, ticker_map, ("eodhd", "fmp"))
    rev = prov.filter(pl.col("internal_name") == "revenue")
    assert rev["source_vendor"][0] == "eodhd"
    eq = prov.filter(pl.col("internal_name") == "equity")
    assert eq["source_vendor"][0] == "fmp"


def test_unify_handles_one_empty_vendor(eodhd_long, field_map, ticker_map):
    empty = pl.DataFrame(schema=LONG_SCHEMA)
    wide, _ = unify(eodhd_long, empty, field_map, ticker_map, ("eodhd", "fmp"))
    assert wide.height == 1
    assert wide["revenue"][0] == 383285.0


def test_unify_handles_both_empty(field_map, ticker_map):
    empty = pl.DataFrame(schema=LONG_SCHEMA)
    wide, prov = unify(empty, empty, field_map, ticker_map, ("eodhd", "fmp"))
    assert wide.height == 0
    assert prov.height == 0
```

- [ ] **Step 2: Run the tests and verify they fail**

Run: `pytest tests/test_unify.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'investunity.unify'`

- [ ] **Step 3: Implement `unify.py`**

```python
"""Harmonize both vendors into one schema and merge them.

Two steps that are worth keeping separate: harmonize renames vendor fields to
internal names; unify picks a winner per fact and pivots to a wide table.
"""
from __future__ import annotations

import polars as pl

from investunity.mapping import FieldMap
from investunity.normalize import LONG_SCHEMA
from investunity.tickers import TickerMap

GRAIN = ["ticker", "period_level", "fiscal_year", "report_end_date"]

PROVENANCE_SCHEMA = {
    "ticker": pl.Utf8,
    "period_level": pl.Utf8,
    "fiscal_year": pl.Int32,
    "report_end_date": pl.Utf8,
    "internal_name": pl.Utf8,
    "value": pl.Float64,
    "source_vendor": pl.Utf8,
}


def harmonize(long_df: pl.DataFrame, field_map: FieldMap) -> pl.DataFrame:
    """Add internal_name; drop rows whose vendor field is not in the mapping."""
    if long_df.height == 0:
        return long_df.with_columns(pl.lit(None, dtype=pl.Utf8).alias("internal_name"))

    lookup = pl.DataFrame(
        [
            {"vendor": vendor, "field": row.field_for(vendor), "internal_name": row.internal_name}
            for row in field_map.rows
            for vendor in ("eodhd", "fmp")
            if row.field_for(vendor)
        ],
        schema={"vendor": pl.Utf8, "field": pl.Utf8, "internal_name": pl.Utf8},
    )
    return long_df.join(lookup, on=["vendor", "field"], how="inner")


def canonical_ticker(df: pl.DataFrame, ticker_map: TickerMap) -> pl.DataFrame:
    """Rewrite FMP tickers into the EODHD form so both vendors align."""
    if df.height == 0:
        return df
    remap = {p.fmp_ticker: p.eodhd_ticker for p in ticker_map.pairs if p.fmp_ticker}
    return df.with_columns(
        pl.when(pl.col("vendor") == "fmp")
        .then(pl.col("ticker").replace(remap, default=pl.col("ticker")))
        .otherwise(pl.col("ticker"))
        .alias("ticker")
    )


def unify(
    eodhd_long: pl.DataFrame,
    fmp_long: pl.DataFrame,
    field_map: FieldMap,
    ticker_map: TickerMap,
    vendor_priority: tuple[str, ...] = ("eodhd", "fmp"),
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Return (wide silver table, provenance table)."""
    frames = [f for f in (eodhd_long, fmp_long) if f.height > 0]
    if not frames:
        return (
            pl.DataFrame(schema={c: LONG_SCHEMA[c] for c in GRAIN}),
            pl.DataFrame(schema=PROVENANCE_SCHEMA),
        )

    combined = pl.concat([f.select(list(LONG_SCHEMA)) for f in frames])
    combined = canonical_ticker(combined, ticker_map)
    harmonized = harmonize(combined, field_map)

    if harmonized.height == 0:
        return (
            pl.DataFrame(schema={c: LONG_SCHEMA[c] for c in GRAIN}),
            pl.DataFrame(schema=PROVENANCE_SCHEMA),
        )

    # Lower rank wins. Sorting by rank and taking the first row per fact
    # implements "EODHD primary, FMP fallback" without special-casing either.
    rank = {vendor: i for i, vendor in enumerate(vendor_priority)}
    provenance = (
        harmonized
        .with_columns(pl.col("vendor").replace_strict(rank, default=99).alias("_rank"))
        .sort("_rank")
        .group_by(GRAIN + ["internal_name"], maintain_order=True)
        .agg([
            pl.col("value").first().alias("value"),
            pl.col("vendor").first().alias("source_vendor"),
        ])
        .select(list(PROVENANCE_SCHEMA))
    )

    wide = provenance.pivot(
        values="value", index=GRAIN, on="internal_name", aggregate_function="first"
    ).sort(GRAIN)

    return wide, provenance
```

- [ ] **Step 4: Run the tests and verify they pass**

Run: `pytest tests/test_unify.py -v`
Expected: PASS, 10 tests

- [ ] **Step 5: Commit**

```bash
git add src/investunity/unify.py tests/test_unify.py
git commit -m "feat: harmonize and merge both vendors into a wide silver table"
```

---

### Task 8: Reconcile

**Files:**
- Create: `src/investunity/reconcile.py`
- Test: `tests/test_reconcile.py`

**Interfaces:**
- Consumes: harmonized long frames, `Settings.rel_diff_threshold`
- Produces: `reconcile(eodhd_long, fmp_long, field_map, ticker_map, rel_diff_threshold) -> pl.DataFrame` with columns `ticker, period_level, fiscal_year, internal_name, eod_value, fmp_value, status, rel_diff`; `summarize_coverage(recon) -> pl.DataFrame`; `summarize_disagreements(recon, top_n) -> pl.DataFrame`; `RECONCILE_SCHEMA`.

`status` is one of `agree`, `disagree`, `eod_only`, `fmp_only`. `both_missing` cannot occur, since a fact absent from both vendors produces no row at all — noted here so nobody looks for it.

- [ ] **Step 1: Write the failing tests**

`tests/test_reconcile.py`:

```python
import polars as pl
import pytest

from investunity.mapping import FieldMap, MappingRow
from investunity.normalize import LONG_SCHEMA
from investunity.reconcile import reconcile, summarize_coverage, summarize_disagreements
from investunity.tickers import TickerMap, TickerPair


@pytest.fixture
def field_map():
    return FieldMap([
        MappingRow("revenue", "totalRevenue", "revenue"),
        MappingRow("equity", "", "totalEquity"),
        MappingRow("cpltd", "shortLongTermDebt", ""),
    ])


@pytest.fixture
def ticker_map():
    return TickerMap([TickerPair("AAPL.US", "AAPL", "Apple Inc")])


def row(vendor, ticker, field, value, year=2023):
    return {"ticker": ticker, "vendor": vendor, "period_level": "annual",
            "fiscal_year": year, "report_end_date": f"{year}-09-30",
            "field": field, "value": value}


def frame(rows):
    return pl.DataFrame(rows, schema=LONG_SCHEMA)


def test_identical_values_agree(field_map, ticker_map):
    eod = frame([row("eodhd", "AAPL.US", "totalRevenue", 100.0)])
    fmp = frame([row("fmp", "AAPL", "revenue", 100.0)])
    out = reconcile(eod, fmp, field_map, ticker_map, 0.01)
    assert out["status"][0] == "agree"
    assert out["rel_diff"][0] == 0.0


def test_small_difference_within_tolerance_agrees(field_map, ticker_map):
    eod = frame([row("eodhd", "AAPL.US", "totalRevenue", 1000.0)])
    fmp = frame([row("fmp", "AAPL", "revenue", 1005.0)])
    out = reconcile(eod, fmp, field_map, ticker_map, 0.01)
    assert out["status"][0] == "agree"


def test_large_difference_disagrees(field_map, ticker_map):
    eod = frame([row("eodhd", "AAPL.US", "totalRevenue", 1000.0)])
    fmp = frame([row("fmp", "AAPL", "revenue", 2000.0)])
    out = reconcile(eod, fmp, field_map, ticker_map, 0.01)
    assert out["status"][0] == "disagree"
    assert out["rel_diff"][0] == pytest.approx(1.0)


def test_threshold_is_configurable(field_map, ticker_map):
    eod = frame([row("eodhd", "AAPL.US", "totalRevenue", 1000.0)])
    fmp = frame([row("fmp", "AAPL", "revenue", 1050.0)])
    tight = reconcile(eod, fmp, field_map, ticker_map, 0.01)
    loose = reconcile(eod, fmp, field_map, ticker_map, 0.10)
    assert tight["status"][0] == "disagree"
    assert loose["status"][0] == "agree"


def test_eod_only_status(field_map, ticker_map):
    eod = frame([row("eodhd", "AAPL.US", "shortLongTermDebt", 50.0)])
    fmp = frame([])
    out = reconcile(eod, fmp, field_map, ticker_map, 0.01)
    assert out["status"][0] == "eod_only"
    assert out["fmp_value"][0] is None


def test_fmp_only_status(field_map, ticker_map):
    eod = frame([])
    fmp = frame([row("fmp", "AAPL", "totalEquity", 62.0)])
    out = reconcile(eod, fmp, field_map, ticker_map, 0.01)
    assert out["status"][0] == "fmp_only"
    assert out["eod_value"][0] is None


def test_rel_diff_null_when_only_one_vendor(field_map, ticker_map):
    eod = frame([row("eodhd", "AAPL.US", "shortLongTermDebt", 50.0)])
    out = reconcile(eod, frame([]), field_map, ticker_map, 0.01)
    assert out["rel_diff"][0] is None


def test_zero_versus_nonzero_does_not_divide_by_zero(field_map, ticker_map):
    eod = frame([row("eodhd", "AAPL.US", "totalRevenue", 0.0)])
    fmp = frame([row("fmp", "AAPL", "revenue", 100.0)])
    out = reconcile(eod, fmp, field_map, ticker_map, 0.01)
    assert out["status"][0] == "disagree"
    assert out["rel_diff"][0] is not None


def test_both_zero_agrees(field_map, ticker_map):
    eod = frame([row("eodhd", "AAPL.US", "totalRevenue", 0.0)])
    fmp = frame([row("fmp", "AAPL", "revenue", 0.0)])
    out = reconcile(eod, fmp, field_map, ticker_map, 0.01)
    assert out["status"][0] == "agree"


def test_empty_inputs_return_empty_frame(field_map, ticker_map):
    out = reconcile(frame([]), frame([]), field_map, ticker_map, 0.01)
    assert out.height == 0
    assert "status" in out.columns


def test_coverage_summary_counts_by_field_and_status(field_map, ticker_map):
    eod = frame([
        row("eodhd", "AAPL.US", "totalRevenue", 100.0),
        row("eodhd", "AAPL.US", "shortLongTermDebt", 50.0),
    ])
    fmp = frame([row("fmp", "AAPL", "revenue", 100.0)])
    cov = summarize_coverage(reconcile(eod, fmp, field_map, ticker_map, 0.01))
    assert "internal_name" in cov.columns
    assert "status" in cov.columns
    assert "n" in cov.columns
    assert cov["n"].sum() == 2


def test_disagreements_sorted_by_magnitude(field_map, ticker_map):
    eod = frame([
        row("eodhd", "AAPL.US", "totalRevenue", 1000.0),
        row("eodhd", "AAPL.US", "totalRevenue", 1000.0, year=2022),
    ])
    fmp = frame([
        row("fmp", "AAPL", "revenue", 1100.0),
        row("fmp", "AAPL", "revenue", 5000.0, year=2022),
    ])
    top = summarize_disagreements(reconcile(eod, fmp, field_map, ticker_map, 0.01), top_n=10)
    assert top.height == 2
    assert top["rel_diff"][0] >= top["rel_diff"][1]
```

- [ ] **Step 2: Run the tests and verify they fail**

Run: `pytest tests/test_reconcile.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'investunity.reconcile'`

- [ ] **Step 3: Implement `reconcile.py`**

```python
"""Compare the two vendors fact by fact.

This is the module that justifies the project: given the same company, year,
and field from two independent sources, do they agree?
"""
from __future__ import annotations

import polars as pl

from investunity.mapping import FieldMap
from investunity.normalize import LONG_SCHEMA
from investunity.tickers import TickerMap
from investunity.unify import canonical_ticker, harmonize

KEY = ["ticker", "period_level", "fiscal_year", "internal_name"]

RECONCILE_SCHEMA = {
    "ticker": pl.Utf8,
    "period_level": pl.Utf8,
    "fiscal_year": pl.Int32,
    "internal_name": pl.Utf8,
    "eod_value": pl.Float64,
    "fmp_value": pl.Float64,
    "status": pl.Utf8,
    "rel_diff": pl.Float64,
}


def _side(df: pl.DataFrame, field_map: FieldMap, ticker_map: TickerMap, alias: str) -> pl.DataFrame:
    if df.height == 0:
        return pl.DataFrame(schema={**{k: RECONCILE_SCHEMA[k] for k in KEY}, alias: pl.Float64})
    out = harmonize(canonical_ticker(df.select(list(LONG_SCHEMA)), ticker_map), field_map)
    if out.height == 0:
        return pl.DataFrame(schema={**{k: RECONCILE_SCHEMA[k] for k in KEY}, alias: pl.Float64})
    return (
        out.group_by(KEY, maintain_order=True)
        .agg(pl.col("value").first().alias(alias))
    )


def reconcile(
    eodhd_long: pl.DataFrame,
    fmp_long: pl.DataFrame,
    field_map: FieldMap,
    ticker_map: TickerMap,
    rel_diff_threshold: float = 0.01,
) -> pl.DataFrame:
    """One row per (ticker, period, field) seen by at least one vendor."""
    left = _side(eodhd_long, field_map, ticker_map, "eod_value")
    right = _side(fmp_long, field_map, ticker_map, "fmp_value")

    if left.height == 0 and right.height == 0:
        return pl.DataFrame(schema=RECONCILE_SCHEMA)

    joined = left.join(right, on=KEY, how="full", coalesce=True)

    # Relative difference against the larger magnitude, so it is symmetric and
    # safe when one side is zero. Both zero yields 0.0, not a division error.
    denom = pl.max_horizontal(pl.col("eod_value").abs(), pl.col("fmp_value").abs())
    rel_diff = (
        pl.when(denom == 0)
        .then(pl.lit(0.0))
        .otherwise((pl.col("eod_value") - pl.col("fmp_value")).abs() / denom)
    )

    return (
        joined
        .with_columns(
            pl.when(pl.col("eod_value").is_not_null() & pl.col("fmp_value").is_not_null())
            .then(rel_diff)
            .otherwise(None)
            .alias("rel_diff")
        )
        .with_columns(
            pl.when(pl.col("eod_value").is_null())
            .then(pl.lit("fmp_only"))
            .when(pl.col("fmp_value").is_null())
            .then(pl.lit("eod_only"))
            .when(pl.col("rel_diff") <= rel_diff_threshold)
            .then(pl.lit("agree"))
            .otherwise(pl.lit("disagree"))
            .alias("status")
        )
        .select(list(RECONCILE_SCHEMA))
        .sort(KEY)
    )


def summarize_coverage(recon: pl.DataFrame) -> pl.DataFrame:
    """Row count per field per status -- the coverage view's source."""
    if recon.height == 0:
        return pl.DataFrame(schema={"internal_name": pl.Utf8, "status": pl.Utf8, "n": pl.UInt32})
    return (
        recon.group_by(["internal_name", "status"])
        .agg(pl.len().alias("n"))
        .sort(["internal_name", "status"])
    )


def summarize_disagreements(recon: pl.DataFrame, top_n: int = 100) -> pl.DataFrame:
    """The worst vendor disagreements, largest relative difference first."""
    if recon.height == 0:
        return pl.DataFrame(schema=RECONCILE_SCHEMA)
    return (
        recon.filter(pl.col("status") == "disagree")
        .sort("rel_diff", descending=True)
        .head(top_n)
    )
```

- [ ] **Step 4: Run the tests and verify they pass**

Run: `pytest tests/test_reconcile.py -v`
Expected: PASS, 12 tests

- [ ] **Step 5: Commit**

```bash
git add src/investunity/reconcile.py tests/test_reconcile.py
git commit -m "feat: vendor reconciliation with configurable tolerance"
```

---

### Task 9: Pipeline orchestration and CLI

**Files:**
- Create: `src/investunity/pipeline.py`, `src/investunity/cli.py`
- Test: `tests/test_cli.py`

**Interfaces:**
- Consumes: everything above
- Produces: `run_fetch(settings, tickers) -> None`, `run_normalize(settings) -> None`, `run_unify(settings) -> None`, `run_reconcile(settings) -> None`, `load_long(settings, vendor) -> pl.DataFrame`; `build_parser() -> argparse.ArgumentParser`, `main(argv: list[str] | None = None) -> int`.

- [ ] **Step 1: Write the failing tests**

`tests/test_cli.py`:

```python
import pytest
from investunity.cli import build_parser, main


def test_parser_exposes_all_subcommands():
    parser = build_parser()
    for cmd in ("fetch", "normalize", "unify", "reconcile"):
        args = parser.parse_args([cmd])
        assert args.command == cmd


def test_config_flag_is_global():
    args = build_parser().parse_args(["--config", "custom.toml", "unify"])
    assert args.config == "custom.toml"


def test_settings_overridable_from_cli():
    args = build_parser().parse_args(["--set", "retries=9", "--set", "max_workers=1", "fetch"])
    assert args.set == ["retries=9", "max_workers=1"]


def test_missing_credentials_exits_with_clear_message(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("INVESTUNITY_EODHD_API_TOKEN", raising=False)
    monkeypatch.delenv("INVESTUNITY_FMP_API_KEY", raising=False)
    empty = tmp_path / "settings.toml"
    empty.write_text("", encoding="utf-8")
    code = main(["--config", str(empty), "unify"])
    assert code != 0
    assert "settings.example.toml" in capsys.readouterr().err


def test_no_command_shows_help_and_fails():
    assert main([]) != 0
```

- [ ] **Step 2: Run the tests and verify they fail**

Run: `pytest tests/test_cli.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'investunity.cli'`

- [ ] **Step 3: Implement `pipeline.py`**

```python
"""Stage orchestration. Each stage reads from disk and writes to disk, so
stages can be run independently and re-run without refetching."""
from __future__ import annotations

import json
import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import polars as pl

from investunity.config import Settings
from investunity.mapping import load_field_map
from investunity.normalize import LONG_SCHEMA, normalize_eodhd, normalize_fmp
from investunity.reconcile import reconcile
from investunity.tickers import load_ticker_map
from investunity.unify import unify
from investunity.vendors import eodhd, fmp

log = logging.getLogger(__name__)


def _write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def run_fetch(settings: Settings, tickers: list[str] | None = None) -> None:
    """Download raw vendor JSON for every ticker in the ticker file."""
    tmap = load_ticker_map(settings.ticker_file)
    pairs = tmap.pairs
    if tickers:
        wanted = set(tickers)
        pairs = [p for p in pairs if p.eodhd_ticker in wanted or p.fmp_ticker in wanted]

    def one(pair) -> None:
        if pair.eodhd_ticker:
            payload = eodhd.fetch_ticker(settings, pair.eodhd_ticker)
            for endpoint, body in payload.items():
                _write_json(settings.raw_dir / "eodhd" / endpoint / f"{pair.eodhd_ticker}.json", body)
        if pair.fmp_ticker:
            payload = fmp.fetch_ticker(settings, pair.fmp_ticker)
            for endpoint, body in payload.items():
                _write_json(settings.raw_dir / "fmp" / endpoint / f"{pair.fmp_ticker}.json", body)

    with ThreadPoolExecutor(max_workers=settings.max_workers) as pool:
        list(pool.map(one, pairs))
    log.info("fetched %s tickers", len(pairs))


def run_normalize(settings: Settings) -> None:
    """Convert every raw JSON file into long-form parquet, one file per vendor."""
    settings.normalized_dir.mkdir(parents=True, exist_ok=True)

    eod_frames = []
    for path in sorted((settings.raw_dir / "eodhd" / "fundamentals").glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        eod_frames.append(normalize_eodhd(payload, path.stem))

    fmp_frames = []
    for endpoint in fmp.ENDPOINTS:
        for path in sorted((settings.raw_dir / "fmp" / endpoint).glob("*.json")):
            payload = json.loads(path.read_text(encoding="utf-8"))
            fmp_frames.append(normalize_fmp(payload, path.stem))

    for vendor, frames in (("eodhd", eod_frames), ("fmp", fmp_frames)):
        df = pl.concat(frames) if frames else pl.DataFrame(schema=LONG_SCHEMA)
        df.write_parquet(settings.normalized_dir / f"{vendor}_long.parquet")
        log.info("normalized %s: %s rows", vendor, df.height)


def load_long(settings: Settings, vendor: str) -> pl.DataFrame:
    path = settings.normalized_dir / f"{vendor}_long.parquet"
    if not path.exists():
        return pl.DataFrame(schema=LONG_SCHEMA)
    return pl.read_parquet(path)


def run_unify(settings: Settings) -> None:
    field_map = load_field_map(settings.mapping_file)
    ticker_map = load_ticker_map(settings.ticker_file)
    wide, provenance = unify(
        load_long(settings, "eodhd"),
        load_long(settings, "fmp"),
        field_map,
        ticker_map,
        settings.vendor_priority,
    )
    settings.output_dir.mkdir(parents=True, exist_ok=True)
    wide.write_parquet(settings.output_dir / "silver.parquet")
    provenance.write_parquet(settings.output_dir / "provenance.parquet")
    log.info("unified %s company-periods", wide.height)


def run_reconcile(settings: Settings) -> None:
    field_map = load_field_map(settings.mapping_file)
    ticker_map = load_ticker_map(settings.ticker_file)
    recon = reconcile(
        load_long(settings, "eodhd"),
        load_long(settings, "fmp"),
        field_map,
        ticker_map,
        settings.rel_diff_threshold,
    )
    settings.output_dir.mkdir(parents=True, exist_ok=True)
    recon.write_parquet(settings.output_dir / "reconcile.parquet")
    log.info("reconciled %s facts", recon.height)
```

- [ ] **Step 4: Implement `cli.py`**

```python
"""Command line entry point."""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from investunity.config import MissingCredentialError, load_settings
from investunity.pipeline import run_fetch, run_normalize, run_reconcile, run_unify

COMMANDS = {
    "fetch": run_fetch,
    "normalize": run_normalize,
    "unify": run_unify,
    "reconcile": run_reconcile,
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="investunity",
        description="Reconcile company fundamentals from EODHD and FMP.",
    )
    parser.add_argument("--config", default="settings.toml", help="path to settings.toml")
    parser.add_argument(
        "--set", action="append", default=[], metavar="KEY=VALUE",
        help="override any setting; repeatable",
    )
    sub = parser.add_subparsers(dest="command")
    sub.add_parser("fetch", help="download raw vendor JSON")
    sub.add_parser("normalize", help="convert raw JSON to long-form parquet")
    sub.add_parser("unify", help="harmonize and merge both vendors")
    sub.add_parser("reconcile", help="compare the vendors and write the report")
    return parser


def _parse_overrides(pairs: list[str]) -> dict:
    out = {}
    for item in pairs:
        if "=" not in item:
            raise SystemExit(f"--set expects KEY=VALUE, got {item!r}")
        key, value = item.split("=", 1)
        out[key.strip()] = value.strip()
    return out


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if not args.command:
        parser.print_help(sys.stderr)
        return 2

    try:
        settings = load_settings(Path(args.config), _parse_overrides(args.set))
    except MissingCredentialError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    logging.basicConfig(
        level=settings.log_level,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )
    COMMANDS[args.command](settings)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 5: Run the tests and verify they pass**

Run: `pytest tests/test_cli.py -v`
Expected: PASS, 5 tests

- [ ] **Step 6: Run the whole suite**

Run: `pytest -v`
Expected: PASS, all tests from Tasks 1-9

- [ ] **Step 7: Commit**

```bash
git add src/investunity/pipeline.py src/investunity/cli.py tests/test_cli.py
git commit -m "feat: pipeline stages and CLI"
```

---

### Task 10: Dashboard

**Files:**
- Create: `dashboard/app.py`, `dashboard/views.py`
- Test: `tests/test_views.py`

**Interfaces:**
- Consumes: `silver.parquet`, `reconcile.parquet`, `provenance.parquet`
- Produces: `apply_filters(df: pl.DataFrame, filters: list[Filter]) -> pl.DataFrame` and `Filter` dataclass with `field: str`, `op: str`, `value: float`, `value2: float | None`. Views are `render_coverage`, `render_disagreements`, `render_fallback`, `render_ticker_mapping`, `render_screener`.

Only `apply_filters` is tested — it is the one piece of real logic. The renderers are Streamlit calls with no return value, deliberately kept thin.

- [ ] **Step 1: Write the failing tests**

`tests/test_views.py`:

```python
import polars as pl
import pytest

from dashboard.views import Filter, apply_filters


@pytest.fixture
def silver():
    return pl.DataFrame({
        "ticker": ["A.US", "B.US", "C.US", "D.US"],
        "fiscal_year": [2023, 2023, 2023, 2023],
        "revenue": [100.0, 200.0, 300.0, None],
        "equity": [10.0, 20.0, 30.0, 40.0],
    })


def test_no_filters_returns_everything(silver):
    assert apply_filters(silver, []).height == 4


def test_greater_than(silver):
    out = apply_filters(silver, [Filter("revenue", "gt", 150.0)])
    assert out["ticker"].to_list() == ["B.US", "C.US"]


def test_less_than(silver):
    out = apply_filters(silver, [Filter("revenue", "lt", 250.0)])
    assert out["ticker"].to_list() == ["A.US", "B.US"]


def test_between_is_inclusive(silver):
    out = apply_filters(silver, [Filter("revenue", "between", 100.0, 200.0)])
    assert out["ticker"].to_list() == ["A.US", "B.US"]


def test_top_n(silver):
    out = apply_filters(silver, [Filter("revenue", "top_n", 2)])
    assert out["ticker"].to_list() == ["C.US", "B.US"]


def test_filters_combine_with_and(silver):
    out = apply_filters(silver, [
        Filter("revenue", "gt", 150.0),
        Filter("equity", "lt", 25.0),
    ])
    assert out["ticker"].to_list() == ["B.US"]


def test_nulls_are_excluded_not_treated_as_zero(silver):
    out = apply_filters(silver, [Filter("revenue", "lt", 1000.0)])
    assert "D.US" not in out["ticker"].to_list()


def test_unknown_field_raises(silver):
    with pytest.raises(ValueError):
        apply_filters(silver, [Filter("noSuchField", "gt", 1.0)])


def test_unknown_operator_raises(silver):
    with pytest.raises(ValueError):
        apply_filters(silver, [Filter("revenue", "approximately", 1.0)])


def test_between_requires_second_value(silver):
    with pytest.raises(ValueError):
        apply_filters(silver, [Filter("revenue", "between", 100.0)])
```

- [ ] **Step 2: Run the tests and verify they fail**

Run: `pytest tests/test_views.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'dashboard'`

- [ ] **Step 3: Implement `dashboard/views.py`**

```python
"""Dashboard views. All computation lives in apply_filters and the
investunity package -- the render functions only draw."""
from __future__ import annotations

from dataclasses import dataclass

import plotly.express as px
import polars as pl
import streamlit as st

OPERATORS = ("gt", "lt", "between", "top_n")


@dataclass(frozen=True)
class Filter:
    field: str
    op: str
    value: float
    value2: float | None = None


def apply_filters(df: pl.DataFrame, filters: list[Filter]) -> pl.DataFrame:
    """Apply screener filters in order, combined with AND.

    Nulls never pass a filter: a missing value is unknown, not zero.
    """
    out = df
    for f in filters:
        if f.field not in df.columns:
            raise ValueError(f"unknown field {f.field!r}")
        if f.op not in OPERATORS:
            raise ValueError(f"unknown operator {f.op!r}; expected one of {OPERATORS}")
        col = pl.col(f.field)
        if f.op == "gt":
            out = out.filter(col.is_not_null() & (col > f.value))
        elif f.op == "lt":
            out = out.filter(col.is_not_null() & (col < f.value))
        elif f.op == "between":
            if f.value2 is None:
                raise ValueError("'between' requires value2")
            out = out.filter(col.is_not_null() & (col >= f.value) & (col <= f.value2))
        elif f.op == "top_n":
            out = out.filter(col.is_not_null()).sort(f.field, descending=True).head(int(f.value))
    return out


def render_coverage(coverage: pl.DataFrame) -> None:
    st.subheader("Field coverage by vendor")
    st.caption("How many facts each vendor supplies, per field.")
    if coverage.height == 0:
        st.info("No reconciliation data yet. Run `investunity reconcile`.")
        return
    fig = px.bar(
        coverage.to_pandas(), x="internal_name", y="n", color="status",
        title="Facts per field, by reconciliation status",
    )
    fig.update_layout(xaxis_tickangle=-60, height=600)
    st.plotly_chart(fig, use_container_width=True)


def render_disagreements(disagreements: pl.DataFrame) -> None:
    st.subheader("Where the vendors disagree")
    st.caption("Largest relative differences first.")
    if disagreements.height == 0:
        st.success("No disagreements above the configured tolerance.")
        return
    st.dataframe(disagreements, use_container_width=True)


def render_fallback(provenance: pl.DataFrame) -> None:
    st.subheader("Which vendor supplied each value")
    st.caption("How often the fallback vendor fills a gap left by the primary.")
    if provenance.height == 0:
        st.info("No provenance data yet. Run `investunity unify`.")
        return
    counts = provenance.group_by("source_vendor").agg(pl.len().alias("n"))
    fig = px.pie(counts.to_pandas(), names="source_vendor", values="n")
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(
        provenance.group_by(["internal_name", "source_vendor"]).agg(pl.len().alias("n")).sort("internal_name"),
        use_container_width=True,
    )


def render_ticker_mapping(pairs: pl.DataFrame) -> None:
    st.subheader("Ticker mapping")
    st.caption("EODHD carries an exchange suffix; FMP usually does not.")
    st.dataframe(pairs, use_container_width=True)


def render_screener(silver: pl.DataFrame, numeric_fields: list[str]) -> None:
    st.subheader("Screener")
    st.caption("Filter on raw vendor fields. No derived indicators.")
    if silver.height == 0:
        st.info("No unified data yet. Run `investunity unify`.")
        return

    n = st.number_input("Number of rules", min_value=0, max_value=5, value=1)
    filters: list[Filter] = []
    for i in range(int(n)):
        c1, c2, c3, c4 = st.columns([3, 2, 2, 2])
        field = c1.selectbox("Field", numeric_fields, key=f"f{i}")
        op = c2.selectbox("Operator", OPERATORS, key=f"o{i}")
        value = c3.number_input("Value", value=0.0, key=f"v{i}")
        value2 = c4.number_input("Upper", value=0.0, key=f"w{i}") if op == "between" else None
        filters.append(Filter(field, op, value, value2))

    result = apply_filters(silver, filters)
    st.write(f"{result.height} of {silver.height} companies match")
    st.dataframe(result, use_container_width=True)
```

- [ ] **Step 4: Implement `dashboard/app.py`**

```python
"""Streamlit entry point. Read-only: it renders what the CLI has produced."""
from __future__ import annotations

import sys
from pathlib import Path

import polars as pl
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from investunity.config import MissingCredentialError, load_settings  # noqa: E402
from investunity.reconcile import summarize_coverage, summarize_disagreements  # noqa: E402
from investunity.tickers import load_ticker_map  # noqa: E402
from dashboard import views  # noqa: E402

st.set_page_config(page_title="InvestUnity", layout="wide")


@st.cache_data
def _read(path_str: str) -> pl.DataFrame:
    path = Path(path_str)
    return pl.read_parquet(path) if path.exists() else pl.DataFrame()


def main() -> None:
    st.title("InvestUnity")
    st.caption("EODHD and FMP fundamentals, reconciled into one schema.")

    try:
        settings = load_settings(Path("settings.toml"))
    except MissingCredentialError as exc:
        st.error(str(exc))
        st.stop()

    silver = _read(str(settings.output_dir / "silver.parquet"))
    recon = _read(str(settings.output_dir / "reconcile.parquet"))
    provenance = _read(str(settings.output_dir / "provenance.parquet"))

    page = st.sidebar.radio(
        "View",
        ["Coverage", "Disagreements", "Vendor fallback", "Ticker mapping", "Screener"],
    )

    if page == "Coverage":
        views.render_coverage(summarize_coverage(recon) if recon.height else recon)
    elif page == "Disagreements":
        views.render_disagreements(summarize_disagreements(recon, 200) if recon.height else recon)
    elif page == "Vendor fallback":
        views.render_fallback(provenance)
    elif page == "Ticker mapping":
        pairs = load_ticker_map(settings.ticker_file)
        views.render_ticker_mapping(pl.DataFrame([vars(p) for p in pairs.pairs]))
    else:
        grain = {"ticker", "period_level", "fiscal_year", "report_end_date"}
        numeric = [c for c in silver.columns if c not in grain]
        views.render_screener(silver, numeric)


main()
```

Create an empty `dashboard/__init__.py` so `tests/test_views.py` can import it.

- [ ] **Step 5: Run the tests and verify they pass**

Run: `pytest tests/test_views.py -v`
Expected: PASS, 10 tests

- [ ] **Step 6: Commit**

```bash
git add dashboard tests/test_views.py
git commit -m "feat: Streamlit dashboard with coverage, disagreement, and screener views"
```

---

### Task 11: Documentation and release readiness

**Files:**
- Create: `README.md`, `LICENSE`, `CONTRIBUTING.md`
- Test: `tests/test_scope_guards.py`

**Interfaces:**
- Consumes: nothing
- Produces: nothing importable. The tests here are guards that enforce the Global Constraints mechanically, so a future change cannot quietly violate them.

- [ ] **Step 1: Write the scope-guard tests**

`tests/test_scope_guards.py`:

```python
"""Mechanical enforcement of the project's constraints.

These exist because the repo is public and the constraints are easy to
violate accidentally -- especially the credential one.
"""
import re
from pathlib import Path

import pytest

SRC = Path("src")
ROOT = Path(".")

SUSPECT_SECRET = re.compile(
    r"""(api_?key|api_?token|secret)\s*=\s*["'][A-Za-z0-9._-]{15,}["']""",
    re.IGNORECASE,
)


def python_files():
    return list(SRC.rglob("*.py")) + list(Path("dashboard").rglob("*.py"))


def test_no_hardcoded_credentials():
    offenders = []
    for path in python_files():
        for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if SUSPECT_SECRET.search(line):
                offenders.append(f"{path}:{i}")
    assert not offenders, f"possible hardcoded secret at {offenders}"


def test_no_absolute_windows_paths():
    offenders = []
    for path in python_files():
        text = path.read_text(encoding="utf-8")
        if re.search(r"[A-Za-z]:\\\\|[A-Za-z]:/", text):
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
    assert "settings.toml" in Path(".gitignore").read_text(encoding="utf-8")


def test_example_settings_exists_and_has_no_real_key():
    text = Path("settings.example.toml").read_text(encoding="utf-8")
    assert "your-eodhd-token-here" in text
    assert "your-fmp-key-here" in text


def test_readme_documents_setup():
    text = Path("README.md").read_text(encoding="utf-8").lower()
    for topic in ("settings.example.toml", "pip install", "investunity fetch", "streamlit"):
        assert topic.lower() in text
```

- [ ] **Step 2: Run the tests and verify they fail**

Run: `pytest tests/test_scope_guards.py -v`
Expected: FAIL on `test_readme_documents_setup` — README.md does not exist

- [ ] **Step 3: Write `README.md`**

````markdown
# InvestUnity

Company fundamentals from two vendors — [EODHD](https://eodhd.com) and
[FMP](https://site.financialmodelingprep.com) — reconciled into a single schema,
with the disagreements made visible.

Two vendors describe the same balance sheet with different field names, different
ticker conventions, and different gaps. Anyone using both ends up writing this
translation layer. This is that layer, extracted and tested.

## What it does

- Fetches fundamentals from both vendors
- Harmonizes their field names through a 71-row mapping (`data/mapping.csv`)
- Matches tickers across vendors (`AAPL.US` ↔ `AAPL`), with fuzzy name fallback
- Merges into one table, primary vendor first, secondary filling gaps
- Reports where the vendors disagree, what each is missing, and which one
  supplied every value
- Serves all of that in a Streamlit dashboard, including a screener

## The mapping file

The core asset. Each row says what one financial concept is called at each vendor:

```csv
internal_name;eod_field;fmp_field
cfo;totalCashFromOperatingActivities;netCashProvidedByOperatingActivities
accountsPayable;accountsPayable;accountPayables
equity;;totalEquity
```

A blank means that vendor does not carry the field.

## Install

```bash
git clone https://github.com/vesaias/ProjectInvestUnity
cd ProjectInvestUnity
python -m venv .venv
.venv/Scripts/activate      # Windows
# source .venv/bin/activate # macOS / Linux
pip install -e ".[dashboard,dev]"
```

## Configure

You need your own API keys — this repo ships no vendor data.

```bash
cp settings.example.toml settings.toml
```

Edit `settings.toml` and fill in `eodhd_api_token` and `fmp_api_key`. Every
setting can also be given as an environment variable (`INVESTUNITY_RETRIES=5`)
or a CLI flag (`--set retries=5`), which take precedence in that order.

List the companies you want in `data/tickers.csv` — see
`data/tickers.example.csv` for the format.

## Run

```bash
investunity fetch       # download raw vendor JSON
investunity normalize   # convert to long-form parquet
investunity unify       # harmonize and merge
investunity reconcile   # compare the vendors
streamlit run dashboard/app.py
```

Each stage writes to disk, so you can re-run any of them without refetching.

## Scope

Fundamentals only — income statement, balance sheet, cash flow. No prices,
dividends, splits, or ESG. No derived indicators or ratios: this project unifies
vendor data, it does not analyze it.

## Tests

```bash
pytest
```

The suite runs with no API keys. Vendor behaviour is covered by small trimmed
JSON fixtures in `tests/fixtures/`; the network layer is deliberately untested.

## License

MIT
````

- [ ] **Step 4: Write `LICENSE`**

Standard MIT license text, copyright holder `vesaias`, year 2026.

- [ ] **Step 5: Write `CONTRIBUTING.md`**

```markdown
# Contributing

## Adding a field to the mapping

Most useful contributions are rows in `data/mapping.csv`. Add one row:

```csv
internal_name;eod_field;fmp_field
```

Leave a vendor column blank if that vendor does not carry the field. Pick an
`internal_name` in the existing camelCase style. Then run `pytest`.

## Ground rules

- Polars only. Do not add pandas.
- No configurable value as a literal in code — it goes in `settings.example.toml`.
- No credentials in code, ever. `tests/test_scope_guards.py` enforces this.
- Scope is fundamentals. Prices, dividends, and ESG belong in a different project.
```

- [ ] **Step 6: Run the full suite**

Run: `pytest -v`
Expected: PASS, every test from Tasks 1-11

- [ ] **Step 7: Commit**

```bash
git add README.md LICENSE CONTRIBUTING.md tests/test_scope_guards.py
git commit -m "docs: README, license, contributing guide, and scope guard tests"
```

---

## Publishing checklist

Not tasks — steps for the repo owner, after implementation is reviewed.

- [ ] Rotate the EODHD and FMP keys exposed in InvestProj's history
- [ ] Confirm `git log -p | grep -iE "api_?key|token"` in this repo returns nothing
- [ ] Confirm `data/raw/`, `data/output/`, `settings.toml` are absent from `git ls-files`
- [ ] Fix the global git email (`git config --global user.email "276257273+vesaias@users.noreply.github.com"` — the current value has a trailing dot, so GitHub does not attribute the commits)
- [ ] Take dashboard screenshots and add them to the README — most visitors will never obtain API keys, so the screenshots do the persuading
- [ ] `gh repo create vesaias/ProjectInvestUnity --public --source . --remote origin`
- [ ] `git push -u origin main`
