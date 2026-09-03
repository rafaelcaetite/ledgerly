from datetime import datetime, timezone
from decimal import Decimal
import io
from pathlib import Path
import pytest

from src.adapters.ingestion.csv_source import CsvTransactionSource
from src.domain.entities import TransactionType
from src.domain.exceptions import ParsingException
from src.ports.transaction_source import TransactionSourcePort


def test_csv_source_implements_port():
    source = CsvTransactionSource()
    assert isinstance(source, TransactionSourcePort)


def test_load_sample_nubank_csv():
    source = CsvTransactionSource()
    fixture_path = Path("tests/fixtures/sample_nubank.csv")
    txs = source.load_transactions(fixture_path, source_account="nubank_test")

    assert len(txs) == 10
    first = txs[0]
    assert first.source_account == "nubank_test"
    assert first.amount == Decimal("24.50")
    assert first.raw_description == "PAG*Padaria Estrela"
    assert first.posted_at.year == 2023
    assert first.posted_at.month == 10
    assert first.posted_at.day == 1
    assert first.posted_at.tzinfo == timezone.utc
    assert len(first.id) == 64


def test_load_corrupted_sample_skips_invalid_lines_without_crashing(caplog):
    source = CsvTransactionSource()
    fixture_path = Path("tests/fixtures/corrupted_sample.csv")

    # In corrupted_sample.csv:
    # 01/10/2023;25,50;PADARIA CENTRAL -> valid
    # corrupted_line_without_delimiter -> corrupted (skipped)
    # 02/10/2023;invalid_amount;FARMACIA POPULAR -> corrupted (skipped)
    # 03/10/2023;30,00;UBER TRIP -> valid
    # 99/99/9999;10,00;POSTO IPIRANGA -> corrupted date (skipped)
    # 04/10/2023;-15,00;CAFE DA MANHA -> valid (amount 15.00, DEBIT)
    txs = source.load_transactions(fixture_path, source_account="test_acc")

    assert len(txs) == 3
    assert txs[0].amount == Decimal("25.50")
    assert txs[0].raw_description == "PADARIA CENTRAL"
    assert txs[1].amount == Decimal("30.00")
    assert txs[1].raw_description == "UBER TRIP"
    assert txs[2].amount == Decimal("15.00")
    assert txs[2].raw_description == "CAFE DA MANHA"

    # Verify structured warning logged for skipped lines
    warnings = [record for record in caplog.records if record.levelname == "WARNING"]
    assert len(warnings) >= 3


def test_load_from_stringio():
    csv_content = """date,amount,description
2023-11-01,100.50,MERCADO SUPER
2023-11-02,-50.00,RESTAURANTE BOA MESA
"""
    source = CsvTransactionSource()
    stream = io.StringIO(csv_content)
    txs = source.load_transactions(stream, source_account="string_acc")

    assert len(txs) == 2
    assert txs[0].amount == Decimal("100.50")
    assert txs[0].type in (TransactionType.DEBIT, TransactionType.CREDIT)
    assert txs[1].amount == Decimal("50.00")
    assert txs[1].type == TransactionType.DEBIT


def test_header_variations_brazilian_bank():
    csv_content = """Data do Lancamento;Valor (R$);Historico da Transacao;Tipo
15/10/2023;1.250,50;Salario Mensal;Credito
16/10/2023;-85,90;Supermercado Extra;Debito
"""
    source = CsvTransactionSource()
    txs = source.load_transactions(io.StringIO(csv_content), source_account="br_acc")

    assert len(txs) == 2
    assert txs[0].amount == Decimal("1250.50")
    assert txs[0].type == TransactionType.CREDIT
    assert txs[0].raw_description == "Salario Mensal"

    assert txs[1].amount == Decimal("85.90")
    assert txs[1].type == TransactionType.DEBIT
    assert txs[1].raw_description == "Supermercado Extra"


def test_empty_csv_returns_empty_sequence():
    source = CsvTransactionSource()
    txs = source.load_transactions(io.StringIO("date,amount,description\n"), source_account="acc")
    assert len(txs) == 0


def test_file_not_found_raises_parsing_exception():
    source = CsvTransactionSource()
    with pytest.raises(ParsingException):
        source.load_transactions("non_existent_file_xyz_123.csv", source_account="acc")


def test_missing_essential_columns_raises_parsing_exception():
    csv_content = "col_a,col_b,col_c\n1,2,3\n"
    source = CsvTransactionSource()
    with pytest.raises(ParsingException, match="Could not detect required columns"):
        source.load_transactions(io.StringIO(csv_content), source_account="acc")


def test_tab_delimited_csv():
    tsv_content = "date\tamount\tdescription\n2023-10-01\t50.00\tUBER TRIP\n"
    source = CsvTransactionSource()
    txs = source.load_transactions(io.StringIO(tsv_content), source_account="tsv_acc")
    assert len(txs) == 1
    assert txs[0].amount == Decimal("50.00")


def test_parentheses_negative_amount():
    csv_content = "date,amount,description\n2023-10-01,(45.50),STORE PURCHASE\n"
    source = CsvTransactionSource()
    txs = source.load_transactions(io.StringIO(csv_content), source_account="acc")
    assert len(txs) == 1
    assert txs[0].amount == Decimal("45.50")
    assert txs[0].type == TransactionType.DEBIT


def test_latin1_encoded_file(tmp_path):
    latin1_file = tmp_path / "latin1.csv"
    # Write bytes encoded in latin-1 with accents: "Padaria São Paulo"
    content = "date,amount,description\n2023-10-01,15.00,Padaria São Paulo\n"
    latin1_file.write_bytes(content.encode("latin-1"))

    source = CsvTransactionSource()
    txs = source.load_transactions(latin1_file, source_account="latin_acc")
    assert len(txs) == 1
    assert "S" in txs[0].raw_description


def test_unsupported_source_type():
    source = CsvTransactionSource()
    with pytest.raises(ParsingException, match="Unsupported source type"):
        source.load_transactions(12345, source_account="acc")  # type: ignore


def test_whitespace_only_csv():
    source = CsvTransactionSource()
    txs = source.load_transactions(io.StringIO("   \n\n  \t  \n"), source_account="acc")
    assert len(txs) == 0


def test_csv_row_with_empty_description_skipped(caplog):
    csv_content = "date,amount,description\n2023-10-01,20.00,   \n2023-10-02,30.00,Padaria\n"
    source = CsvTransactionSource()
    txs = source.load_transactions(io.StringIO(csv_content), source_account="acc")
    assert len(txs) == 1
    assert txs[0].amount == Decimal("30.00")


def test_csv_row_with_invalid_amount_symbols_only(caplog):
    csv_content = "date,amount,description\n2023-10-01,R$  ,Padaria\n2023-10-02,30.00,Farmacia\n"
    source = CsvTransactionSource()
    txs = source.load_transactions(io.StringIO(csv_content), source_account="acc")
    assert len(txs) == 1
    assert txs[0].amount == Decimal("30.00")

