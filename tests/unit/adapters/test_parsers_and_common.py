"""Tests for common ingestion utilities and currency parsers."""

from decimal import Decimal
import io
from pathlib import Path
import pytest

from src.adapters.ingestion.common import read_source_text
from src.adapters.ingestion.parsers import parse_currency_decimal
from src.domain.exceptions import ParsingException


def test_parse_currency_decimal_standard_brazilian():
    assert parse_currency_decimal("1.234,56") == Decimal("1234.56")
    assert parse_currency_decimal("R$ 45,90") == Decimal("45.90")
    assert parse_currency_decimal("  -12,50 ") == Decimal("-12.50")
    assert parse_currency_decimal("+100,00") == Decimal("100.00")


def test_parse_currency_decimal_us_format():
    assert parse_currency_decimal("1,234.56") == Decimal("1234.56")
    assert parse_currency_decimal("10.50") == Decimal("10.50")


def test_parse_currency_decimal_parentheses_negative():
    assert parse_currency_decimal("(45.50)") == Decimal("-45.50")
    assert parse_currency_decimal("( 1.250,00 )") == Decimal("-1250.00")


def test_parse_currency_decimal_invalids():
    assert parse_currency_decimal("") is None
    assert parse_currency_decimal("   ") is None
    assert parse_currency_decimal(None) is None
    assert parse_currency_decimal("invalid-text") is None
    assert parse_currency_decimal("NaN") is None
    assert parse_currency_decimal("Infinity") is None


def test_read_source_text_from_string_content():
    content = "date,amount,desc\n2023-01-01,10.0,coffee\n"
    assert read_source_text(content) == content


def test_read_source_text_from_stringio():
    content = "header1;header2\nval1;val2"
    stream = io.StringIO(content)
    assert read_source_text(stream) == content


def test_read_source_text_from_bytesio():
    content = "header1,header2\nval1,val2"
    stream = io.BytesIO(content.encode("utf-8-sig"))
    assert read_source_text(stream) == content


def test_read_source_text_from_latin1_bytesio():
    content = "Data,Descrição\n01/01/2023,Café"
    stream = io.BytesIO(content.encode("latin-1"))
    assert read_source_text(stream) == content


def test_read_source_text_from_path(tmp_path):
    csv_file = tmp_path / "sample.csv"
    csv_file.write_text("a,b,c\n1,2,3\n", encoding="utf-8")
    assert read_source_text(csv_file) == "a,b,c\n1,2,3\n"


def test_read_source_text_file_not_found(tmp_path):
    missing_file = tmp_path / "non_existent.csv"
    with pytest.raises(ParsingException, match="File not found"):
        read_source_text(missing_file)


def test_read_source_text_directory_error(tmp_path):
    with pytest.raises(ParsingException, match="not a regular file"):
        read_source_text(tmp_path)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("1.234", "1234"),
        ("R$ 1.234.567", "1234567"),
        ("-1,234", "-1234"),
        ("0.125", "0.125"),
        ("1234.56", "1234.56"),
        ("12.34", "12.34"),
        ("1.234,56", "1234.56"),
    ],
)
def test_parse_currency_thousands_without_decimals(raw, expected):
    assert parse_currency_decimal(raw) == Decimal(expected)
