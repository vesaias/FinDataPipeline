import dataclasses

import pytest
from pathlib import Path
from findatapipeline.config import load_settings, Settings, MissingCredentialError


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
    monkeypatch.setenv("FINDATAPIPELINE_EODHD_API_TOKEN", "from-env")
    assert load_settings(cfg).eodhd_api_token == "from-env"


def test_explicit_override_beats_env(tmp_path, monkeypatch):
    cfg = write_config(tmp_path, """
[credentials]
eodhd_api_token = "from-file"
fmp_api_key = "fmp-key"
""")
    monkeypatch.setenv("FINDATAPIPELINE_EODHD_API_TOKEN", "from-env")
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
    assert s.dashboard_top_disagreements == 200
    assert s.vendor_priority == ("eodhd", "fmp")
    assert s.fuzzy_threshold == 70


# --- G2: fuzzy_threshold, restored alongside match_by_name -----------------


def test_fuzzy_threshold_from_file(tmp_path):
    cfg = write_config(tmp_path, """
[credentials]
eodhd_api_token = "t"
fmp_api_key = "k"

[behaviour]
fuzzy_threshold = 85
""")
    assert load_settings(cfg).fuzzy_threshold == 85


def test_fuzzy_threshold_from_env(tmp_path, monkeypatch):
    cfg = write_config(tmp_path, """
[credentials]
eodhd_api_token = "t"
fmp_api_key = "k"
""")
    monkeypatch.setenv("FINDATAPIPELINE_FUZZY_THRESHOLD", "55")
    assert load_settings(cfg).fuzzy_threshold == 55
    assert isinstance(load_settings(cfg).fuzzy_threshold, int)


def test_file_value_beats_default(tmp_path):
    cfg = write_config(tmp_path, """
[credentials]
eodhd_api_token = "t"
fmp_api_key = "k"

[network]
retries = 9
""")
    assert load_settings(cfg).retries == 9


def test_env_var_vendor_priority_becomes_tuple(tmp_path, monkeypatch):
    cfg = write_config(tmp_path, """
[credentials]
eodhd_api_token = "t"
fmp_api_key = "k"
""")
    monkeypatch.setenv("FINDATAPIPELINE_VENDOR_PRIORITY", "fmp,eodhd")
    s = load_settings(cfg)
    assert s.vendor_priority == ("fmp", "eodhd")
    assert isinstance(s.vendor_priority, tuple)


def test_toml_vendor_priority_becomes_tuple(tmp_path):
    cfg = write_config(tmp_path, """
[credentials]
eodhd_api_token = "t"
fmp_api_key = "k"

[behaviour]
vendor_priority = ["fmp", "eodhd"]
""")
    s = load_settings(cfg)
    assert s.vendor_priority == ("fmp", "eodhd")
    assert isinstance(s.vendor_priority, tuple)


def test_env_var_vendor_priority_tolerates_whitespace(tmp_path, monkeypatch):
    cfg = write_config(tmp_path, """
[credentials]
eodhd_api_token = "t"
fmp_api_key = "k"
""")
    monkeypatch.setenv("FINDATAPIPELINE_VENDOR_PRIORITY", "fmp, eodhd")
    assert load_settings(cfg).vendor_priority == ("fmp", "eodhd")


def test_paths_derive_from_project_root(tmp_path):
    # Guards against the hardcoded absolute output path the original
    # screener script carried. test_scope_guards.py scans every tracked file
    # for such a literal; this pins the shape settings must produce instead.
    from findatapipeline.config import PROJECT_ROOT
    cfg = write_config(tmp_path, """
[credentials]
eodhd_api_token = "t"
fmp_api_key = "k"
""")
    s = load_settings(cfg)
    assert s.data_dir == PROJECT_ROOT / "data"
    assert s.raw_dir == s.data_dir / "raw"
    assert s.output_dir == s.data_dir / "output"


def test_require_credentials_false_succeeds_with_no_keys(tmp_path):
    cfg = write_config(tmp_path, "")
    s = load_settings(cfg, require_credentials=False)
    assert s.eodhd_api_token == ""
    assert s.fmp_api_key == ""


def test_require_credentials_default_still_raises(tmp_path):
    cfg = write_config(tmp_path, "")
    with pytest.raises(MissingCredentialError):
        load_settings(cfg)


# --- C4: a mistyped key or section must fail, not vanish -------------------


def test_unknown_key_raises_and_names_it(tmp_path):
    # Reproduces the reported case exactly: "retires" for "retries" left
    # retries at its default of 3 and exited 0.
    cfg = write_config(tmp_path, """
[credentials]
eodhd_api_token = "t"
fmp_api_key = "k"

[network]
retires = 9
""")
    with pytest.raises(ValueError) as exc:
        load_settings(cfg)
    assert "retires" in str(exc.value)
    # The message must list the valid names, or the user cannot self-correct.
    assert "retries" in str(exc.value)


def test_unknown_section_raises_and_names_it(tmp_path):
    # "[behavior]" for "[behaviour]" silently discarded the whole section.
    cfg = write_config(tmp_path, """
[credentials]
eodhd_api_token = "t"
fmp_api_key = "k"

[behavior]
rel_diff_threshold = 0.5
""")
    with pytest.raises(ValueError) as exc:
        load_settings(cfg)
    assert "behavior" in str(exc.value)
    assert "behaviour" in str(exc.value)


def test_key_outside_any_section_raises(tmp_path):
    cfg = write_config(tmp_path, 'retries = 9\n')
    with pytest.raises(ValueError) as exc:
        load_settings(cfg)
    assert "retries" in str(exc.value)


def test_a_correctly_spelled_key_still_loads(tmp_path):
    # The validation must not be so eager that it rejects valid files.
    cfg = write_config(tmp_path, """
[credentials]
eodhd_api_token = "t"
fmp_api_key = "k"

[network]
retries = 9

[behaviour]
rel_diff_threshold = 0.5
fmp_periods = ["annual"]

[logging]
log_level = "DEBUG"
""")
    s = load_settings(cfg)
    assert s.retries == 9
    assert s.rel_diff_threshold == 0.5
    assert s.fmp_periods == ("annual",)
    assert s.log_level == "DEBUG"


def test_the_shipped_example_settings_file_is_valid(tmp_path):
    # settings.example.toml is what every user copies. If the validator
    # rejected it, the documented first step would fail.
    from findatapipeline.config import PROJECT_ROOT
    example = (PROJECT_ROOT / "settings.example.toml").read_text(encoding="utf-8")
    cfg = write_config(tmp_path, example)
    s = load_settings(cfg)
    assert s.vendor_priority == ("eodhd", "fmp")
    assert s.fmp_periods == ("annual", "quarterly")
    assert s.fuzzy_threshold == 70


# --- I8: an explicit --config path that does not exist is an error ---------


def test_missing_explicit_config_path_raises_naming_that_path(tmp_path):
    missing = tmp_path / "no-such-settings.toml"
    with pytest.raises(ValueError) as exc:
        load_settings(missing, must_exist=True)
    assert str(missing) in str(exc.value)


def test_missing_default_config_path_is_tolerated(tmp_path, monkeypatch):
    # The argparse fallback is allowed not to exist: every value can come
    # from the environment instead.
    monkeypatch.setenv("FINDATAPIPELINE_EODHD_API_TOKEN", "t")
    monkeypatch.setenv("FINDATAPIPELINE_FMP_API_KEY", "k")
    s = load_settings(tmp_path / "absent.toml")
    assert s.eodhd_api_token == "t"


# --- I3: fmp_periods is configuration, not a default argument -------------


def test_fmp_periods_defaults_to_both(tmp_path):
    cfg = write_config(tmp_path, """
[credentials]
eodhd_api_token = "t"
fmp_api_key = "k"
""")
    assert load_settings(cfg).fmp_periods == ("annual", "quarterly")


def test_fmp_periods_from_env_becomes_a_tuple(tmp_path, monkeypatch):
    cfg = write_config(tmp_path, """
[credentials]
eodhd_api_token = "t"
fmp_api_key = "k"
""")
    monkeypatch.setenv("FINDATAPIPELINE_FMP_PERIODS", "quarterly, annual")
    assert load_settings(cfg).fmp_periods == ("quarterly", "annual")


def test_settings_is_frozen(tmp_path):
    cfg = write_config(tmp_path, """
[credentials]
eodhd_api_token = "t"
fmp_api_key = "k"
""")
    s = load_settings(cfg)
    with pytest.raises(Exception):
        s.retries = 99


# --- F2: repr(settings) must never render a live credential -----------------


def test_repr_does_not_contain_credential_values(tmp_path):
    # Values kept short (<15 chars) so this line itself does not trip
    # test_scope_guards.py's hardcoded-secret scan, which -- correctly --
    # cannot tell a real key from a fixture one and flags both by shape.
    cfg = write_config(tmp_path, """
[credentials]
eodhd_api_token = "eod-tok-999"
fmp_api_key = "fmp-key-999"
""")
    s = load_settings(cfg)
    assert "eod-tok-999" not in repr(s)
    assert "fmp-key-999" not in repr(s)
    assert "eod-tok-999" not in str(s)
    assert "fmp-key-999" not in str(s)


def test_repr_still_shows_non_secret_fields(tmp_path):
    cfg = write_config(tmp_path, """
[credentials]
eodhd_api_token = "t"
fmp_api_key = "k"

[network]
retries = 9
""")
    s = load_settings(cfg)
    text = repr(s)
    # The repr must still be useful for debugging: non-secret fields survive.
    assert "retries=9" in text
    assert "max_workers=" in text
    assert "eodhd_api_token" not in text
    assert "fmp_api_key" not in text


def test_every_credential_shaped_field_has_repr_disabled():
    # A guard against reintroducing this: any future field whose name looks
    # like a secret (token/key/secret) must carry repr=False, not just the
    # two known today.
    for f in dataclasses.fields(Settings):
        if any(word in f.name for word in ("token", "key", "secret")):
            assert f.repr is False, (
                f"Settings.{f.name} looks like a credential but is not "
                "repr=False -- it would leak through repr(settings)"
            )
