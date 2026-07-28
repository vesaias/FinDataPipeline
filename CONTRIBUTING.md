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
