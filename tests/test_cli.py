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
