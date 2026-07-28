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
