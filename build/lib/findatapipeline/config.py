"""Configuration loading. No value that a user might change lives in code."""
from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

ENV_PREFIX = "FINDATAPIPELINE_"
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# The file load_settings reads when the caller does not name one. Kept here
# rather than as an argparse literal so the CLI and the dashboard agree.
DEFAULT_CONFIG_FILENAME = "settings.toml"


class MissingCredentialError(RuntimeError):
    """Raised at startup when a required secret is absent."""


@dataclass(frozen=True)
class Settings:
    # credentials -- no defaults, absence is fatal. repr=False keeps them out
    # of repr(settings)/str(settings): a log.debug(f"{settings}"), an
    # unhandled exception rendering locals, or a stray print would otherwise
    # write live keys to a log. The scope guards in test_scope_guards.py scan
    # tracked *source text* and cannot catch this -- it is a runtime-object
    # leak, not a literal in a file.
    eodhd_api_token: str = field(repr=False)
    fmp_api_key: str = field(repr=False)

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
    # rapidfuzz score floor (0-100) for the company-name fallback that pairs
    # a vendor ticker with no explicit tickers.csv entry to its counterpart.
    fuzzy_threshold: int = 70
    # Which period granularities to request from FMP. EODHD returns both in
    # one payload; FMP needs one request per period, so this is a list. Both
    # are fetched by default: requesting only annual made every quarterly
    # fact look like an EODHD-only fact it had never asked FMP for.
    fmp_periods: tuple[str, ...] = ("annual", "quarterly")
    dashboard_top_disagreements: int = 200
    log_level: str = "INFO"


_SECTIONS = ("credentials", "paths", "network", "behaviour", "logging")

_COERCE: dict[str, Any] = {
    "data_dir": Path, "raw_dir": Path, "normalized_dir": Path,
    "output_dir": Path, "mapping_file": Path, "ticker_file": Path,
    "sleep_between_calls": float, "retries": int, "max_workers": int,
    "timeout_seconds": float, "rel_diff_threshold": float,
    "dashboard_top_disagreements": int, "fuzzy_threshold": int,
}

# Settings whose value is a sequence of strings from any of three sources.
_STR_TUPLES = ("vendor_priority", "fmp_periods")


def _coerce_str_tuple(value: Any) -> tuple[str, ...]:
    """Normalize a list-valued setting to tuple[str, ...] regardless of source.

    TOML gives a list, an override may pass a tuple or list, and an env var
    is always a raw comma-separated string -- all three must land on the
    same shape, with whitespace around each element tolerated.
    """
    if isinstance(value, str):
        parts = value.split(",")
    else:
        parts = list(value)
    return tuple(str(part).strip() for part in parts if str(part).strip())


def _field_names() -> set[str]:
    return {f.name for f in fields(Settings)}


def _flatten(raw: dict) -> dict:
    """Collapse the TOML sections into one flat key space.

    An unrecognised section or key is an error naming the offender and
    listing the valid names, never a silence. Dropping them quietly is the
    worst possible behaviour for a config file: `retires = 9` left retries
    at 3 and `[behavior]` discarded an entire section, both exiting 0 and
    both looking exactly like a successful run. The --set path already
    refused to do this; the file is the primary surface and now matches.
    """
    known = _field_names()
    for section, body in raw.items():
        if not isinstance(body, dict):
            raise ValueError(
                f"config key {section!r} is not inside a section. Every setting "
                f"belongs to one of: {', '.join(_SECTIONS)}."
            )
        if section not in _SECTIONS:
            raise ValueError(
                f"unknown config section [{section}]; valid sections are: "
                f"{', '.join(_SECTIONS)}"
            )
        for key in body:
            if key not in known:
                raise ValueError(
                    f"unknown setting {key!r} in section [{section}]; valid "
                    f"settings are: {', '.join(sorted(known))}"
                )

    # Flattened in _SECTIONS order, not file order, so a key that appears in
    # two sections resolves the same way whatever order they were written in.
    flat: dict[str, Any] = {}
    for section in _SECTIONS:
        flat.update(raw.get(section, {}))
    return flat


def _from_env() -> dict:
    known = _field_names()
    out = {}
    for name in known:
        val = os.environ.get(ENV_PREFIX + name.upper())
        if val is not None:
            out[name] = val
    return out


def load_settings(
    config_path: Path | None = None,
    overrides: dict | None = None,
    require_credentials: bool = True,
    must_exist: bool = False,
) -> Settings:
    """Load settings. Precedence: overrides (CLI) > env > file > defaults.

    require_credentials=False skips the missing-secret check below and lets
    the credential fields default to empty strings. Everything else (paths,
    precedence, coercion) behaves identically. Intended for read-only
    consumers, such as the dashboard, that never call a vendor API and so
    have no business demanding API keys just to view already-fetched data.

    must_exist distinguishes a path the user typed from the fallback the CLI
    supplies when they typed nothing. A missing settings.toml is normal and
    tolerable -- every value can come from the environment. A missing
    `--config /wrong/path.toml` is a typo, and silently loading defaults
    from it produced the worst possible diagnostic: a complaint that a
    credential was absent from settings.toml, a file the user never named.
    """
    raw: dict = {}
    if config_path is not None:
        path = Path(config_path)
        if path.exists():
            raw = tomllib.loads(path.read_text(encoding="utf-8"))
        elif must_exist:
            raise ValueError(f"config file not found: {path}")

    values = _flatten(raw)
    values.update(_from_env())
    values.update(overrides or {})

    for key, caster in _COERCE.items():
        if key in values and values[key] is not None:
            values[key] = caster(values[key])

    for key in _STR_TUPLES:
        if key in values and values[key] is not None:
            values[key] = _coerce_str_tuple(values[key])

    for secret in ("eodhd_api_token", "fmp_api_key"):
        if not values.get(secret):
            if require_credentials:
                raise MissingCredentialError(
                    f"{secret} is not set. Add it to settings.toml under [credentials], "
                    f"or set {ENV_PREFIX}{secret.upper()}. "
                    f"Copy settings.example.toml to settings.toml to start."
                )
            values.setdefault(secret, "")

    data_dir = Path(values.get("data_dir") or PROJECT_ROOT / "data")
    values["data_dir"] = data_dir
    values.setdefault("raw_dir", data_dir / "raw")
    values.setdefault("normalized_dir", data_dir / "normalized")
    values.setdefault("output_dir", data_dir / "output")
    values.setdefault("mapping_file", data_dir / "mapping.csv")
    values.setdefault("ticker_file", data_dir / "tickers.csv")

    return Settings(**{k: v for k, v in values.items() if k in _field_names()})
