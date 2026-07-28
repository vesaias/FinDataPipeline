"""Command line entry point."""
from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import fields
from pathlib import Path

from investunity.config import MissingCredentialError, Settings, load_settings
from investunity.pipeline import run_fetch, run_normalize, run_reconcile, run_unify

COMMANDS = {
    "fetch": run_fetch,
    "normalize": run_normalize,
    "unify": run_unify,
    "reconcile": run_reconcile,
}


class OverrideError(ValueError):
    """Raised for a malformed or unknown --set override -- always exits 2,
    the same code as the no-command path, never a bare SystemExit."""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="investunity",
        description="Reconcile company fundamentals from EODHD and FMP.",
    )
    parser.add_argument("--config", default="settings.toml", help="path to settings.toml")
    parser.add_argument(
        "--set", action="append", default=[], metavar="KEY=VALUE",
        help="override any setting; repeatable",
    )
    sub = parser.add_subparsers(dest="command")
    fetch_parser = sub.add_parser("fetch", help="download raw vendor JSON")
    fetch_parser.add_argument(
        "--ticker", action="append", default=[], metavar="TICKER",
        help="restrict the fetch to this ticker (eodhd or fmp form); repeatable",
    )
    sub.add_parser("normalize", help="convert raw JSON to long-form parquet")
    sub.add_parser("unify", help="harmonize and merge both vendors")
    sub.add_parser("reconcile", help="compare the vendors and write the report")
    return parser


def _parse_overrides(pairs: list[str]) -> dict:
    """Turn ["key=value", ...] into a dict, validated against Settings'
    actual field names so a mistyped override fails loudly instead of being
    silently dropped by load_settings' own filtering."""
    valid_keys = {f.name for f in fields(Settings)}
    out = {}
    for item in pairs:
        if "=" not in item:
            raise OverrideError(f"--set expects KEY=VALUE, got {item!r}")
        key, value = item.split("=", 1)
        key = key.strip()
        if key not in valid_keys:
            raise OverrideError(
                f"--set: unknown setting {key!r}; valid settings are: "
                f"{', '.join(sorted(valid_keys))}"
            )
        out[key] = value.strip()
    return out


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if not args.command:
        parser.print_help(sys.stderr)
        return 2

    try:
        overrides = _parse_overrides(args.set)
        settings = load_settings(Path(args.config), overrides)
    except OverrideError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except MissingCredentialError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    logging.basicConfig(
        level=settings.log_level,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    try:
        if args.command == "fetch":
            run_fetch(settings, args.ticker)
        else:
            COMMANDS[args.command](settings)
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
