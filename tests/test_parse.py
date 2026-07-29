import datetime as dt
from findatapipeline.parse import to_float, to_date, to_int


def test_float_passthrough():
    assert to_float(1.5) == 1.5
    assert to_float(2) == 2.0


def test_float_european_decimal_comma():
    assert to_float("1.234,56") == 1234.56
    assert to_float("1234,56") == 1234.56
    assert to_float("-1.234,56") == -1234.56


def test_float_us_thousands_separator():
    assert to_float("1,234.56") == 1234.56
    assert to_float("1234.56") == 1234.56


def test_float_plain_string():
    assert to_float("42") == 42.0


def test_float_rejects_junk():
    assert to_float("") is None
    assert to_float("  ") is None
    assert to_float(None) is None
    assert to_float("n/a") is None
    assert to_float([1]) is None
    assert to_float(True) is None
    assert to_float(False) is None


def test_date_iso_passthrough():
    assert to_date("2024-03-31") == "2024-03-31"


def test_date_strips_time():
    assert to_date("2024-03-31T00:00:00") == "2024-03-31"
    assert to_date("2024-03-31 12:34:56") == "2024-03-31"
    assert to_date("2024-03-31T14:22:10") == "2024-03-31"


def test_date_slash_format():
    assert to_date("2024/03/31") == "2024-03-31"


def test_date_accepts_date_objects():
    assert to_date(dt.date(2024, 3, 31)) == "2024-03-31"
    assert to_date(dt.datetime(2024, 3, 31, 9, 0)) == "2024-03-31"


def test_date_never_invents_precision():
    # A bare year is not a date. Inventing 2021-01-01 here would be a
    # silent data error, so it must stay None.
    assert to_date("2021") is None
    assert to_date("") is None
    assert to_date(None) is None
    assert to_date("not a date") is None


def test_int_basics():
    assert to_int("42") == 42
    assert to_int(42.9) == 42
    assert to_int(-2.9) == -2
    assert to_int("") is None
    assert to_int(None) is None
    assert to_int(True) is None
    assert to_int(False) is None
