import polars as pl
import pytest

from dashboard.views import Filter, apply_filters


@pytest.fixture
def silver():
    return pl.DataFrame({
        "ticker": ["A.US", "B.US", "C.US", "D.US"],
        "fiscal_year": [2023, 2023, 2023, 2023],
        "revenue": [100.0, 200.0, 300.0, None],
        "equity": [10.0, 20.0, 30.0, 40.0],
    })


def test_no_filters_returns_everything(silver):
    assert apply_filters(silver, []).height == 4


def test_greater_than(silver):
    out = apply_filters(silver, [Filter("revenue", "gt", 150.0)])
    assert out["ticker"].to_list() == ["B.US", "C.US"]


def test_less_than(silver):
    out = apply_filters(silver, [Filter("revenue", "lt", 250.0)])
    assert out["ticker"].to_list() == ["A.US", "B.US"]


def test_between_is_inclusive(silver):
    out = apply_filters(silver, [Filter("revenue", "between", 100.0, 200.0)])
    assert out["ticker"].to_list() == ["A.US", "B.US"]


def test_top_n(silver):
    out = apply_filters(silver, [Filter("revenue", "top_n", 2)])
    assert out["ticker"].to_list() == ["C.US", "B.US"]


def test_filters_combine_with_and(silver):
    out = apply_filters(silver, [
        Filter("revenue", "gt", 150.0),
        Filter("equity", "lt", 25.0),
    ])
    assert out["ticker"].to_list() == ["B.US"]


def test_nulls_are_excluded_not_treated_as_zero(silver):
    out = apply_filters(silver, [Filter("revenue", "lt", 1000.0)])
    assert "D.US" not in out["ticker"].to_list()


def test_unknown_field_raises(silver):
    with pytest.raises(ValueError):
        apply_filters(silver, [Filter("noSuchField", "gt", 1.0)])


def test_unknown_operator_raises(silver):
    with pytest.raises(ValueError):
        apply_filters(silver, [Filter("revenue", "approximately", 1.0)])


def test_between_requires_second_value(silver):
    with pytest.raises(ValueError):
        apply_filters(silver, [Filter("revenue", "between", 100.0)])
