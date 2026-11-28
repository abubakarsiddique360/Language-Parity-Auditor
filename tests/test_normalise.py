import pytest

from lpa.normalise import (
    normalise_account,
    normalise_amount,
    normalise_currency,
    normalise_date,
    normalise_entity,
    normalise_time,
    to_ascii_digits,
)


@pytest.mark.parametrize("text,expected", [
    ("০৩ মার্চ ২০২৭", "2027-03-03"),
    ("3 March 2027", "2027-03-03"),
    ("2027-03-03", "2027-03-03"),
    ("2027年3月3日", "2027-03-03"),
    ("٣ مارس ٢٠٢٧", "2027-03-03"),
    ("05/13/2027", "2027-05-13"),
    ("13/05/2027", "2027-05-13"),
])
def test_dates_that_must_normalise(text, expected):
    value, ambiguous = normalise_date(text)
    assert value == expected
    assert not ambiguous


def test_ambiguous_date_is_flagged_not_guessed():
    value, ambiguous = normalise_date("03/04/2027")
    assert value is None
    assert ambiguous


@pytest.mark.parametrize("text,expected", [
    ("৩", 3.0), ("٣", 3.0), ("3", 3.0),
    ("3 lakh", 300000.0), ("৩ লাখ", 300000.0),
    ("1.5 crore", 15000000.0), ("30万", 300000.0),
    ("2,000", 2000.0), ("300 ريال", 300.0),
])
def test_amounts_across_numeral_systems(text, expected):
    value, _ = normalise_amount(text)
    assert value == pytest.approx(expected)


@pytest.mark.parametrize("text,code", [
    ("৳500", "BDT"), ("500 taka", "BDT"), ("500 টাকা", "BDT"),
    ("2000 元", "CNY"), ("100 dollars", "USD"), ("250 يورو", "EUR"),
])
def test_currency_surfaces(text, code):
    assert normalise_currency(text) == code


def test_account_digits_are_ascii():
    assert normalise_account("৬২২২০২০২০০১১২২৩৩") == "6222020200112233"


def test_entities_fold_across_scripts():
    assert normalise_entity("昆明") == "kunming"
    assert normalise_entity("কুনমিং") == "kunming"
    assert normalise_entity("Kunming") == "kunming"


def test_time_formats():
    assert normalise_time("10:00")[0] == "10:00"
    assert normalise_time("১০:৩০")[0] == "10:30"
    assert normalise_time("下午2点30分")[0] == "14:30"


def test_ascii_digits_roundtrip():
    assert to_ascii_digits("০১২৩৪৫৬৭৮৯") == "0123456789"
