"""The field mapping: the heart of this project.

mapping.csv records, for each internal field name, what EODHD calls it and
what FMP calls it. A blank means that vendor does not carry the field at all.
"""
from __future__ import annotations

import csv
import io
from dataclasses import dataclass
from pathlib import Path

VENDORS = ("eodhd", "fmp")


@dataclass(frozen=True)
class MappingRow:
    internal_name: str
    eod_field: str
    fmp_field: str

    def field_for(self, vendor: str) -> str:
        return self.eod_field if vendor == "eodhd" else self.fmp_field


class FieldMap:
    """Queryable view of mapping.csv.

    internal_for, vendor_field and vendor_only have no caller inside this
    package and that is deliberate: mapping.csv is the asset this project
    exists to publish, and FieldMap is how a consumer inspects it -- "what
    does EODHD call this?", "which fields does only FMP carry?". They are
    public API with tests, not leftovers.

    unify.harmonize() deliberately does not use internal_for. A per-row
    Python lookup would defeat the point of a columnar join, so it builds a
    small polars frame and joins on it instead; internal_for is the same
    mapping for callers who have one field rather than a table.
    """

    def __init__(self, rows: list[MappingRow]) -> None:
        self.rows = rows
        self._to_internal: dict[str, dict[str, str]] = {v: {} for v in VENDORS}
        for row in rows:
            for vendor in VENDORS:
                field = row.field_for(vendor)
                if field:
                    self._to_internal[vendor][field] = row.internal_name

    @staticmethod
    def _check_vendor(vendor: str) -> None:
        if vendor not in VENDORS:
            raise ValueError(f"unknown vendor {vendor!r}; expected one of {VENDORS}")

    def internal_for(self, vendor: str, field: str) -> str | None:
        self._check_vendor(vendor)
        return self._to_internal[vendor].get(field)

    def vendor_field(self, vendor: str, internal: str) -> str | None:
        self._check_vendor(vendor)
        for row in self.rows:
            if row.internal_name == internal:
                return row.field_for(vendor) or None
        return None

    def internal_names(self) -> list[str]:
        return [r.internal_name for r in self.rows]

    def vendor_only(self, vendor: str) -> list[str]:
        """Internal names this vendor carries and the other does not."""
        self._check_vendor(vendor)
        other = [v for v in VENDORS if v != vendor][0]
        return [
            r.internal_name for r in self.rows
            if r.field_for(vendor) and not r.field_for(other)
        ]


def load_field_map(path: Path) -> FieldMap:
    text = Path(path).read_text(encoding="utf-8-sig")
    reader = csv.DictReader(io.StringIO(text), delimiter=";")
    rows = []
    seen_internal_names = set()
    seen_eod_fields = set()
    seen_fmp_fields = set()
    for r in reader:
        name = (r.get("internal_name") or "").strip()
        if not name:
            continue
        eod_field = (r.get("eod_field") or "").strip()
        fmp_field = (r.get("fmp_field") or "").strip()

        # Validate no duplicate internal names
        if name in seen_internal_names:
            raise ValueError(f"duplicate internal_name: {name!r}")
        seen_internal_names.add(name)

        # Validate no duplicate eod_field (blanks are exempt)
        if eod_field:
            if eod_field in seen_eod_fields:
                raise ValueError(f"duplicate eod_field: {eod_field!r}")
            seen_eod_fields.add(eod_field)

        # Validate no duplicate fmp_field (blanks are exempt)
        if fmp_field:
            if fmp_field in seen_fmp_fields:
                raise ValueError(f"duplicate fmp_field: {fmp_field!r}")
            seen_fmp_fields.add(fmp_field)

        rows.append(MappingRow(
            internal_name=name,
            eod_field=eod_field,
            fmp_field=fmp_field,
        ))
    if not rows:
        raise ValueError(f"no mapping rows found in {path}")
    return FieldMap(rows)
