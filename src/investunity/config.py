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
    dashboard_top_disagreements: int = 200
    log_level: str = "INFO"


_SECTIONS = ("credentials", "paths", "network", "behaviour", "logging")

_COERCE: dict[str, Any] = {
    "data_dir": Path, "raw_dir": Path, "normalized_dir": Path,
    "output_dir": Path, "mapping_file": Path, "ticker_file": Path,
    "sleep_between_calls": float, "retries": int, "max_workers": int,
    "timeout_seconds": float, "rel_diff_threshold": float,
    "fuzzy_threshold": int, "dashboard_top_disagreements": int,
}


def _coerce_vendor_priority(value: Any) -> tuple[str, ...]:
    """Normalize vendor_priority to a tuple[str, ...] regardless of source.

    TOML gives a list, an override may pass a tuple or list, and an env var
    is always a raw comma-separated string -- all three must land on the
    same shape, with whitespace around each element tolerated.
    """
    if isinstance(value, str):
        parts = value.split(",")
    else:
        parts = list(value)
    return tuple(str(part).strip() for part in parts if str(part).strip())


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
    require_credentials: bool = True,
) -> Settings:
    """Load settings. Precedence: overrides (CLI) > env > file > defaults.

    require_credentials=False skips the missing-secret check below and lets
    the credential fields default to empty strings. Everything else (paths,
    precedence, coercion) behaves identically. Intended for read-only
    consumers, such as the dashboard, that never call a vendor API and so
    have no business demanding API keys just to view already-fetched data.
    """
    raw: dict = {}
    if config_path is not None and Path(config_path).exists():
        raw = tomllib.loads(Path(config_path).read_text(encoding="utf-8"))

    values = _flatten(raw)
    values.update(_from_env())
    values.update(overrides or {})

    for key, caster in _COERCE.items():
        if key in values and values[key] is not None:
            values[key] = caster(values[key])

    if "vendor_priority" in values and values["vendor_priority"] is not None:
        values["vendor_priority"] = _coerce_vendor_priority(values["vendor_priority"])

    for secret in ("eodhd_api_token", "fmp_api_key"):
        if not values.get(secret):
            if require_credentials:
                raise MissingCredentialError(
                    f"{secret} is not set. Add it to settings.toml under [credentials], "
                    f"or set {ENV_PREFIX}{secret.upper()}. "
                    f"Copy settings.example.toml to settings.toml to start."
                )
            values.setdefault(secret, "")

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
