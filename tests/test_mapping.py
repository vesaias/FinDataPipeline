import pytest
from pathlib import Path
from findatapipeline.mapping import load_field_map, FieldMap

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
    fm = load_field_map(Path(__file__).resolve().parent.parent / "data" / "mapping.csv")
    assert len(fm.rows) >= 70
    assert fm.internal_for("eodhd", "totalCashFromOperatingActivities") == "cfo"


def test_rejects_duplicate_internal_name(tmp_path):
    p = tmp_path / "dup_internal.csv"
    p.write_text("""internal_name;eod_field;fmp_field
field1;eod1;fmp1
field1;eod2;fmp2
""", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate internal_name: 'field1'"):
        load_field_map(p)


def test_rejects_duplicate_eod_field(tmp_path):
    p = tmp_path / "dup_eod.csv"
    p.write_text("""internal_name;eod_field;fmp_field
field1;eod_shared;fmp1
field2;eod_shared;fmp2
""", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate eod_field: 'eod_shared'"):
        load_field_map(p)


def test_rejects_duplicate_fmp_field(tmp_path):
    p = tmp_path / "dup_fmp.csv"
    p.write_text("""internal_name;eod_field;fmp_field
field1;eod1;fmp_shared
field2;eod2;fmp_shared
""", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate fmp_field: 'fmp_shared'"):
        load_field_map(p)


def test_allows_multiple_blanks_on_same_side(tmp_path):
    p = tmp_path / "multi_blank.csv"
    p.write_text("""internal_name;eod_field;fmp_field
field1;;fmp1
field2;;fmp2
field3;eod3;
field4;eod4;
""", encoding="utf-8")
    fm = load_field_map(p)
    assert len(fm.rows) == 4
    assert fm.vendor_only("eodhd") == ["field3", "field4"]
    assert fm.vendor_only("fmp") == ["field1", "field2"]
