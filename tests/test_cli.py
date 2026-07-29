import pytest
from findatapipeline.cli import build_parser, main
from findatapipeline.vendors import eodhd, fmp


def test_parser_exposes_all_subcommands():
    parser = build_parser()
    for cmd in ("fetch", "normalize", "unify", "reconcile"):
        args = parser.parse_args([cmd])
        assert args.command == cmd


def test_config_flag_is_global():
    args = build_parser().parse_args(["--config", "custom.toml", "unify"])
    assert args.config == "custom.toml"


def test_config_flag_has_no_argparse_default():
    # I8: "the user did not pass --config" has to stay distinguishable from
    # "the user passed a path", or a typo cannot be told from the fallback.
    assert build_parser().parse_args(["unify"]).config is None


def test_settings_overridable_from_cli():
    args = build_parser().parse_args(["--set", "retries=9", "--set", "max_workers=1", "fetch"])
    assert args.set == ["retries=9", "max_workers=1"]


def test_missing_credentials_exits_with_clear_message(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("FINDATAPIPELINE_EODHD_API_TOKEN", raising=False)
    monkeypatch.delenv("FINDATAPIPELINE_FMP_API_KEY", raising=False)
    empty = tmp_path / "settings.toml"
    empty.write_text("", encoding="utf-8")
    code = main(["--config", str(empty), "unify"])
    assert code != 0
    assert "settings.example.toml" in capsys.readouterr().err


def test_no_command_shows_help_and_fails():
    assert main([]) != 0


# --- Fix round 1: findings from code review --------------------------------


def test_ticker_flag_is_repeatable():
    # Finding 9: --ticker must be reachable from the CLI and repeatable, so
    # a single symbol can be fetched without touching the whole ticker file.
    args = build_parser().parse_args(["fetch", "--ticker", "AAPL.US", "--ticker", "MSFT.US"])
    assert args.ticker == ["AAPL.US", "MSFT.US"]


def test_malformed_set_returns_2_and_names_the_argument(capsys):
    # Finding 3: a malformed --set must return an int (main()'s -> int
    # contract), not raise a bare SystemExit.
    code = main(["--set", "nonsense", "unify"])
    err = capsys.readouterr().err
    assert code == 2
    assert "nonsense" in err


def test_unknown_set_key_returns_2_and_names_it(capsys):
    # Finding 4: an unrecognized --set key must fail loudly, not be silently
    # dropped by load_settings' own key filtering.
    code = main(["--set", "bogus_key=42", "unify"])
    err = capsys.readouterr().err
    assert code == 2
    assert "bogus_key" in err


def _write_minimal_project(tmp_path, *, empty_tickers=False):
    """A minimal on-disk project: a valid mapping.csv and a tickers.csv
    (optionally header-only), plus a settings.toml pointing at both."""
    data_dir = tmp_path / "data"
    mapping_file = tmp_path / "mapping.csv"
    mapping_file.write_text(
        "internal_name;eod_field;fmp_field\nrevenue;totalRevenue;revenue\n",
        encoding="utf-8",
    )
    ticker_file = tmp_path / "tickers.csv"
    if empty_tickers:
        ticker_file.write_text("eodhd_ticker,fmp_ticker,name\n", encoding="utf-8")
    else:
        ticker_file.write_text(
            "eodhd_ticker,fmp_ticker,name\nAAPL.US,AAPL,Apple Inc\n", encoding="utf-8"
        )

    cfg = tmp_path / "settings.toml"
    cfg.write_text(
        f"""
[paths]
data_dir = "{data_dir.as_posix()}"
mapping_file = "{mapping_file.as_posix()}"
ticker_file = "{ticker_file.as_posix()}"
""",
        encoding="utf-8",
    )
    return cfg, data_dir, ticker_file


def test_corrupt_raw_json_exits_nonzero_and_names_the_file(tmp_path, capsys, monkeypatch):
    # Finding 2: a corrupt raw JSON file must not escape as a bare traceback,
    # and the message must name the offending file.
    monkeypatch.setenv("FINDATAPIPELINE_EODHD_API_TOKEN", "t")
    monkeypatch.setenv("FINDATAPIPELINE_FMP_API_KEY", "k")
    cfg, data_dir, _ = _write_minimal_project(tmp_path)

    bad = data_dir / "raw" / "eodhd" / "fundamentals" / "AAPL.US.json"
    bad.parent.mkdir(parents=True, exist_ok=True)
    bad.write_text("{not valid json", encoding="utf-8")

    code = main(["--config", str(cfg), "normalize"])
    err = capsys.readouterr().err
    assert code != 0
    assert str(bad) in err


def test_nonexistent_explicit_config_exits_nonzero_naming_that_path(tmp_path, capsys, monkeypatch):
    # I8: previously this loaded defaults and then complained that
    # eodhd_api_token was missing from settings.toml -- a file the user
    # never named. The error must name the path they actually typed.
    monkeypatch.delenv("FINDATAPIPELINE_EODHD_API_TOKEN", raising=False)
    monkeypatch.delenv("FINDATAPIPELINE_FMP_API_KEY", raising=False)
    missing = tmp_path / "typo.toml"

    code = main(["--config", str(missing), "unify"])
    err = capsys.readouterr().err
    assert code != 0
    assert str(missing) in err
    assert "eodhd_api_token" not in err


def test_mistyped_config_key_exits_nonzero_naming_the_key(tmp_path, capsys, monkeypatch):
    # C4 end to end: the file layer must reject what --set already rejects.
    monkeypatch.setenv("FINDATAPIPELINE_EODHD_API_TOKEN", "t")
    monkeypatch.setenv("FINDATAPIPELINE_FMP_API_KEY", "k")
    cfg = tmp_path / "settings.toml"
    cfg.write_text("[network]\nretires = 9\n", encoding="utf-8")

    code = main(["--config", str(cfg), "unify"])
    err = capsys.readouterr().err
    assert code != 0
    assert "retires" in err


def test_invalid_log_level_exits_nonzero_instead_of_raising(tmp_path, capsys, monkeypatch):
    # logging.basicConfig raises ValueError on an unknown level, and it was
    # being called outside the error handling.
    monkeypatch.setenv("FINDATAPIPELINE_EODHD_API_TOKEN", "t")
    monkeypatch.setenv("FINDATAPIPELINE_FMP_API_KEY", "k")
    cfg, _, _ = _write_minimal_project(tmp_path)

    code = main(["--config", str(cfg), "--set", "log_level=NOISY", "unify"])
    err = capsys.readouterr().err
    assert code == 1
    assert "NOISY" in err


# --- F3: run_fetch must not exit 0 when every ticker fails -----------------


def test_fetch_all_tickers_failing_exits_nonzero(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("FINDATAPIPELINE_EODHD_API_TOKEN", "t")
    monkeypatch.setenv("FINDATAPIPELINE_FMP_API_KEY", "k")
    cfg, _, _ = _write_minimal_project(tmp_path)

    monkeypatch.setattr(
        eodhd, "fetch_ticker", lambda s, t: ({}, ["fundamentals (status 500)"])
    )
    monkeypatch.setattr(
        fmp, "fetch_ticker", lambda s, t: ({}, ["income-statement/annual (status 500)"])
    )

    code = main(["--config", str(cfg), "fetch"])
    err = capsys.readouterr().err
    assert code != 0
    assert "AAPL" in err


def test_empty_ticker_file_exits_nonzero_with_clear_message(tmp_path, capsys, monkeypatch):
    # Finding 2: a ValueError from load_ticker_map (empty file) must not
    # escape as a bare traceback either.
    monkeypatch.setenv("FINDATAPIPELINE_EODHD_API_TOKEN", "t")
    monkeypatch.setenv("FINDATAPIPELINE_FMP_API_KEY", "k")
    cfg, _, ticker_file = _write_minimal_project(tmp_path, empty_tickers=True)

    code = main(["--config", str(cfg), "unify"])
    err = capsys.readouterr().err
    assert code != 0
    assert str(ticker_file) in err
