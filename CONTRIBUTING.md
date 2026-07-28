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
  Required arguments over defaulted ones where a caller should be forced to
  decide (`reconcile`'s threshold, `unify`'s vendor priority).
- No credentials in code, ever.
- No absolute paths. Everything resolves from `PROJECT_ROOT` or a setting.
- Scope is fundamentals. Prices, dividends, and ESG belong in a different project.

`tests/test_scope_guards.py` enforces all of the above mechanically. The
credential and absolute-path scans run over **every tracked file**, not only
Python sources, because what leaks on publication is whatever git carries.
An unknown key or section in `settings.toml` is likewise a hard error rather
than a silent default.
