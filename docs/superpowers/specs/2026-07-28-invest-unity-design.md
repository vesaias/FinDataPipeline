# ProjectInvestUnity — Design

**Date:** 2026-07-28
**Status:** Approved, pending implementation plan

## Purpose

A public, open-source library that reconciles company fundamentals from two vendors —
EODHD and FMP — into a single unified table, and reports where the vendors disagree.

Extracted from the private InvestProj pipeline. Published under the `vesaias` GitHub
account as a portfolio piece: evidence of clean multi-source data engineering.

The pitch, in one line: *two vendor feeds, one schema, with the disagreements made visible.*

## Why this is worth publishing

`mapping.csv` is the core asset — 71 hand-curated rows mapping each vendor's field name
to a shared internal name:

```
internal_name;eod_field;fmp_field
cfo;totalCashFromOperatingActivities;netCashProvidedByOperatingActivities
accountsPayable;accountsPayable;accountPayables
equity;;totalEquity
```

A blank column means only one vendor carries that field. This is tedious institutional
knowledge that everyone working with both vendors rebuilds from scratch and nobody
publishes.

## Scope

### Ships

- `01_collect_raw.py` → vendor fetch clients
- `02_bronze_normalize.py` → vendor JSON to typed tables
- `03_silver_unify.py` → ticker mapping, field harmonization, vendor merge
- `mapping.csv` → the 71-row field mapping
- `fuzzy_name_matcher.py` → company-name matching for hard ticker cases
- New: settings layer, reconciliation report, Streamlit dashboard

### Stays private (remains in InvestProj)

Everything from `04_gold_basic.py` onward: indicator catalogs, gold layers,
`11_backtester.py`, `13_screener_app.py`. The cut is at the silver/gold boundary, which
is an existing seam in the pipeline rather than an arbitrary line.

### Non-goals

- No indicators or derived ratios
- No backtesting, equity curves, or rebalancing
- No point-in-time correctness layer (considered and deliberately deferred — see below)
- No shipped vendor data beyond trimmed test fixtures

## Architecture

| Module | Source | Responsibility |
|---|---|---|
| `config` | new | `settings.example.toml` + env override; no key in code |
| `vendors/eodhd.py` | `01` | fetch, retry, rate-limit, failure tracking |
| `vendors/fmp.py` | `01` | same, for FMP |
| `normalize` | `02` | vendor JSON to typed tables; `to_float` / `to_date` parsing |
| `unify` | `03` | ticker mapping, `mapping.csv` harmonization, EOD-primary/FMP-fallback |
| `reconcile` | new | vendor agreement/disagreement as a dataframe |
| `dashboard` | new | thin Streamlit viewer over `reconcile` and `unify` |

**Key architectural rule:** `reconcile` returns data; the dashboard is a dumb renderer.
Interesting logic stays testable and importable, the UI stays disposable.
`13_screener_app.py` currently mixes computation into the Streamlit layer — this repo
does not repeat that.

**Known rewrite cost:** `01_collect_raw.py` reads config at import time (module-level
`pd.read_excel`, module-level API key literals). That must become explicit function calls
before any of it is importable as a library.

## Data flow

```
EODHD API ─┐
           ├─> normalize ─> bronze tables ─┬─> unify ─> silver table ─> dashboard
FMP API ───┘                               └─> reconcile ─> report ───┘
```

## The reconcile report

`reconcile` takes the unified silver table plus both vendor-normalized tables and emits
one long dataframe:

| Column | Meaning |
|---|---|
| `ticker` | unified ticker |
| `fiscal_year` | fiscal year |
| `internal_name` | field name from `mapping.csv` |
| `eod_value` | EODHD's value, nullable |
| `fmp_value` | FMP's value, nullable |
| `status` | `agree` / `disagree` / `eod_only` / `fmp_only` / `both_missing` |
| `rel_diff` | relative difference, null unless both present |

Vendor floats rarely match exactly, so `agree` vs `disagree` is decided by relative
difference against a configurable threshold, defaulting to 1%.

Every dashboard view is a groupby on this one dataframe.

## Dashboard

Streamlit, read-only, no computation in the UI layer. Five views:

1. **Coverage** — heatmap of field × vendor completeness
2. **Disagreements** — ranked by magnitude
3. **Fallback rate** — how often the FMP fallback actually fires
4. **Ticker mapping** — fuzzy-matcher confidence, flagging uncertain matches
5. **Screener** — filter companies on raw unified fields

### Screener boundary

The screener filters on the ~71 **raw** fields in `mapping.csv` only — revenue, cfo,
equity, and so on. Operators: greater than, less than, range, top N. Results show which
vendor supplied each value, tying the feature back to the repo's purpose.

It must not compute derived indicators from `basic_catalog.py` or the other catalogs.
Raw fields are public knowledge; the indicator formulas are private research. "Raw fields
only" is a clean boundary that requires no case-by-case judgment.

## Configuration

**Rule: no configurable value appears as a literal in code.** Not just secrets — paths,
tunables, thresholds, and behaviour flags all live in configuration.

Precedence, highest first: CLI flag → environment variable → `settings.toml` →
built-in default. `settings.example.toml` is committed with every key documented and
dummy values; `settings.toml` is gitignored.

Secrets are the one exception to "has a default": they have none, and a missing key
fails loudly at startup rather than silently producing empty results.

### What moves out of code

| Category | Examples | Currently hardcoded in |
|---|---|---|
| Credentials | `eodhd.api_token`, `eodhd.prices_token`, `fmp.api_key` | `01_collect_raw.py:16-18`, `test_fmp_screener.py:60` |
| Paths | data root, bronze/silver dirs, mapping file, output dir | `13_screener_app.py:34` (`V:\InvestProj\data\gold`), `02_bronze_normalize.py:10-11`, `03_silver_unify.py:19-22` |
| Network | `sleep_between_calls`, `retries`, `max_workers`, timeouts, base URLs | `01_collect_raw.py:20-22` |
| Universe | ticker list / mapping source | `01_collect_raw.py:13`, `28` |
| Reconciliation | `rel_diff_threshold` (default 0.01) | new |
| Unify | vendor priority order (default EOD then FMP) | `03_silver_unify.py` |
| Matching | fuzzy-match score threshold (default 70) | `fuzzy_name_matcher.py:60` |
| Logging | level, format | `03_silver_unify.py:24` |

Absolute Windows paths are the most important of these: `V:\InvestProj\...` makes the
repo unrunnable for anyone else. Defaults become relative to the project root.

### Implementation

A single `config` module loads and validates once at startup, returning a typed settings
object that is passed explicitly to the functions that need it. No module reads config at
import time — that is what currently makes `01_collect_raw.py` impossible to import as a
library, and no module reaches for a global.

## Testing

Runs with no API keys and no vendor account.

- **Unit tests on pure functions** — `to_float("1.234,56")`, `to_date` on junk input,
  `mapping.csv` resolution, `reconcile` status logic on hand-built frames
- **Fixture tests on `normalize`** — two or three small saved vendor JSON responses,
  hand-trimmed to a few fields, keys stripped. Catches vendor schema drift and documents
  what raw vendor data looks like.
- **No tests on the fetch layer** — network retry logic would need recorded HTTP fixtures,
  which is more machinery than this repo justifies.

## Security

1. **Rotate both API keys before publishing.** Live EODHD and FMP keys are committed in
   InvestProj's history (`01_collect_raw.py`, `test_fmp_screener.py:60`). InvestProj was
   never pushed public, so exposure is currently local — but the keys must be rotated
   regardless.
2. **Fresh git history.** ProjectInvestUnity is a new repo with no history carried from
   InvestProj, so the leaked keys cannot travel to the public repo. Files are copied in,
   not filtered from history.
3. **No vendor data committed** beyond trimmed test fixtures. `data/`, `*.parquet`,
   `*.xlsx` gitignored from the first commit.

## Repository setup

- Location: `V:\ProjectInvestUnity` — a sibling of InvestProj, not nested inside it, so
  the public repo never sits within the private one.
- Git identity: `vesaias` / `276257273+vesaias@users.noreply.github.com`, set locally.
  Note the global config has a trailing dot on the email, which prevents GitHub from
  attributing commits to the profile. The local config here corrects it; fixing the
  global config is a separate manual step.
- Own `requirements.txt`; does not assume InvestProj's `.venv`.

## Deferred: point-in-time correctness

A point-in-time layer — filing-lag rules, as-of price joins, estimate cutoffs — was
considered and deferred. It is the strongest available portfolio signal, but the logic
currently lives scattered across five indicator plugins and `07_gold_complex2.py`, making
it a rewrite rather than an extraction.

If this repo lands well, that is the natural second phase.
