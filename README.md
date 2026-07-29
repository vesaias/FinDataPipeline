# FinDataPipeline

Company fundamentals from two vendors — [EODHD](https://eodhd.com) and
[FMP](https://site.financialmodelingprep.com) — reconciled into a single schema,
with the disagreements made visible.

Two vendors describe the same balance sheet with different field names, different
ticker conventions, and different gaps. Anyone using both ends up writing this
translation layer. This is that layer, extracted and tested.

## What it does

- Fetches fundamentals from both vendors
- Harmonizes their field names through a 71-row mapping (`data/mapping.csv`)
- Matches tickers across vendors (`AAPL.US` ↔ `AAPL`) through `data/tickers.csv`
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
git clone https://github.com/vesaias/FinDataPipeline
cd FinDataPipeline
python -m venv .venv
.venv/Scripts/activate      # Windows
# source .venv/bin/activate # macOS / Linux
pip install -e ".[dashboard,dev]"
```

## Configure

You need your own API keys to fetch data — this repo ships no vendor data.

```bash
cp settings.example.toml settings.toml
```

Edit `settings.toml` and fill in `eodhd_api_token` and `fmp_api_key`. Every
setting can also be given as an environment variable (`FINDATAPIPELINE_RETRIES=5`)
or a CLI flag (`--set retries=5`), which take precedence in that order. An
unknown key or a malformed `--set` argument is rejected immediately (exit
code 2) rather than silently ignored.

List the companies you want in `data/tickers.csv` — see
`data/tickers.example.csv` for the format.

## Run

```bash
findatapipeline fetch       # download raw vendor JSON
findatapipeline normalize   # convert to long-form parquet
findatapipeline unify       # harmonize and merge
findatapipeline reconcile   # compare the vendors
streamlit run dashboard/app.py
```

Each stage writes to disk, so you can re-run any of them without refetching.
`fetch` accepts a repeatable `--ticker` flag to refresh a single symbol
instead of the whole ticker file, e.g. `findatapipeline fetch --ticker AAPL.US`.
A `--ticker` that matches nothing in the ticker file is an error, not an
empty run.

## Trying it without API keys

The dashboard is read-only: it only renders parquet files an earlier CLI run
already produced and never calls a vendor API itself, so **it needs no API
keys**.

A small sample is committed at `data/output/sample/` — one company, two
fiscal years and three quarters, built from the test fixtures — so you can
explore the UI before fetching anything. Point the dashboard at it:

```bash
FINDATAPIPELINE_OUTPUT_DIR=data/output/sample streamlit run dashboard/app.py
```

```powershell
$env:FINDATAPIPELINE_OUTPUT_DIR = "data/output/sample"   # Windows PowerShell
streamlit run dashboard/app.py
```

It is generated from `tests/fixtures/`, and a test regenerates it and
compares, so it cannot quietly fall out of step with the code.

## Scope

Fundamentals only — income statement, balance sheet, cash flow. No prices,
dividends, splits, or ESG. No derived indicators or ratios: this project unifies
vendor data, it does not analyze it.

## Known limitations

Quarter labels are derived from the report end month (`fiscal_period_for` in
`normalize.py`), which assumes a quarter ends inside its own calendar
quarter. Companies on a 52/53-week fiscal calendar, or that changed their
fiscal year end, can have two genuinely distinct periods land on the same
label — AMD's FY2022 Q4 candidates, 2022-10-01 and 2022-12-31, are a real
example. When that happens, `unify()` and `reconcile()` keep one period and
discard the other, but the collapse is logged as a `WARNING`, naming the
ticker, period, and competing dates, rather than applied silently.

## Tests

```bash
pytest
```

The suite runs with no API keys. Vendor behaviour is covered by small trimmed
JSON fixtures in `tests/fixtures/`; the network layer is deliberately untested.

## License

MIT
