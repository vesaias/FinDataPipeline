"""Command line entry point."""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from investunity.config import MissingCredentialError, load_settings
from investunity.pipeline import run_fetch, run_normalize, run_reconcile, run_unify

COMMANDS = {
    "fetch": run_fetch,
    "normalize": run_normalize,
    "unify": run_unify,
    "reconcile": run_reconcile,
}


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
    sub.add_parser("fetch", help="download raw vendor JSON")
    sub.add_parser("normalize", help="convert raw JSON to long-form parquet")
    sub.add_parser("unify", help="harmonize and merge both vendors")
    sub.add_parser("reconcile", help="compare the vendors and write the report")
    return parser


def _parse_overrides(pairs: list[str]) -> dict:
    out = {}
    for item in pairs:
        if "=" not in item:
            raise SystemExit(f"--set expects KEY=VALUE, got {item!r}")
        key, value = item.split("=", 1)
        out[key.strip()] = value.strip()
    return out


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if not args.command:
        parser.print_help(sys.stderr)
        return 2

    try:
        settings = load_settings(Path(args.config), _parse_overrides(args.set))
    except MissingCredentialError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    logging.basicConfig(
        level=settings.log_level,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )
    COMMANDS[args.command](settings)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
