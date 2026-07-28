import pytest
from pathlib import Path
from investunity.mapping import load_field_map, FieldMap

FIXTURE = """internal_name;eod_field;fmp_field
cfo;totalCashFromOperatingActivities;netCashProvidedByOperatingActivities
accountsPayable;accountsPayable;accountPayables
equity;;totalEquity
cpltd;shortLongTermDebt;
"""


@pytest.fixture
def fm(tmp_path) -> FieldMap:
    p = tmp_path / "mapping.csv"
    p.write_text(FIXTURE, encoding="utf-8")
    return load_field_map(p)


def test_resolves_eodhd_field_to_internal(fm):
    assert fm.internal_for("eodhd", "totalCashFromOperatingActivities") == "cfo"


def test_resolves_fmp_field_to_internal(fm):
    assert fm.internal_for("fmp", "netCashProvidedByOperatingActivities") == "cfo"


def test_differing_vendor_names_collapse_to_one_internal(fm):
    assert fm.internal_for("eodhd", "accountsPayable") == "accountsPayable"
    assert fm.internal_for("fmp", "accountPayables") == "accountsPayable"


def test_unknown_field_returns_none(fm):
    assert fm.internal_for("eodhd", "somethingElse") is None


def test_reverse_lookup(fm):
    assert fm.vendor_field("fmp", "cfo") == "netCashProvidedByOperatingActivities"
    assert fm.vendor_field("eodhd", "cfo") == "totalCashFromOperatingActivities"


def test_blank_means_vendor_lacks_the_field(fm):
    assert fm.vendor_field("eodhd", "equity") is None
    assert fm.vendor_field("fmp", "cpltd") is None


def test_vendor_only_lists_single_source_fields(fm):
    assert fm.vendor_only("fmp") == ["equity"]
    assert fm.vendor_only("eodhd") == ["cpltd"]


def test_internal_names_preserve_file_order(fm):
    assert fm.internal_names() == ["cfo", "accountsPayable", "equity", "cpltd"]


def test_rejects_unknown_vendor(fm):
    with pytest.raises(ValueError):
        fm.internal_for("bloomberg", "anything")


def test_handles_utf8_bom(tmp_path):
    p = tmp_path / "bom.csv"
    p.write_text(FIXTURE, encoding="utf-8-sig")
    assert load_field_map(p).internal_for("eodhd", "accountsPayable") == "accountsPayable"


def test_real_mapping_file_loads():
    fm = load_field_map(Path("data/mapping.csv"))
    assert len(fm.rows) >= 70
    assert fm.internal_for("eodhd", "totalCashFromOperatingActivities") == "cfo"
