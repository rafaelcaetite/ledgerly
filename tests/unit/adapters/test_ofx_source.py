"""Unit tests for OFX transaction source adapter."""

from datetime import datetime, timezone
from decimal import Decimal
import io
from pathlib import Path
import pytest

from src.adapters.ingestion.ofx_source import OfxTransactionSource
from src.adapters.persistence.sqlite_repository import SqliteTransactionRepository
from src.domain.entities import CleanMerchant, EnrichedTransaction, SpendCategory, TransactionType
from src.domain.exceptions import ParsingException
from src.ports.transaction_source import TransactionSourcePort


def test_ofx_source_implements_port():
    source = OfxTransactionSource()
    assert isinstance(source, TransactionSourcePort)


def test_load_sample_statement_ofx():
    source = OfxTransactionSource()
    fixture_path = Path("tests/fixtures/sample_statement.ofx")
    txs = source.load_transactions(fixture_path, source_account="itau_checking")

    assert len(txs) == 10

    # First transaction: DEBIT, 24.50, PADARIA ESTRELA, 2023-10-01 12:00:00[-03:BRT] -> 15:00:00 UTC
    first = txs[0]
    assert first.source_account == "itau_checking"
    assert first.amount == Decimal("24.50")
    assert first.type == TransactionType.DEBIT
    assert first.raw_description == "PADARIA ESTRELA"
    assert first.posted_at.year == 2023
    assert first.posted_at.month == 10
    assert first.posted_at.day == 1
    assert first.posted_at.hour == 15
    assert first.posted_at.minute == 0
    assert first.posted_at.tzinfo == timezone.utc
    assert len(first.id) == 64

    # Fourth transaction: CREDIT, 3500.00, SALARIO EMPRESA XYZ (from <NAME> tag)
    salary_tx = txs[3]
    assert salary_tx.amount == Decimal("3500.00")
    assert salary_tx.type == TransactionType.CREDIT
    assert salary_tx.raw_description == "SALARIO EMPRESA XYZ"
    assert salary_tx.posted_at.hour == 12  # 09:00:00[-03:BRT] -> 12:00:00 UTC


def test_ofx_2x_xml_format():
    xml_content = """<?xml version="1.0" encoding="utf-8"?>
<?OFX OFXHEADER="200" VERSION="202" SECURITY="NONE" OLDFILEUID="NONE" NEWFILEUID="NONE"?>
<OFX>
  <BANKMSGSRSV1>
    <STMTTRNRS>
      <STMTRS>
        <CURDEF>BRL</CURDEF>
        <BANKTRANLIST>
          <STMTTRN>
            <TRNTYPE>DEBIT</TRNTYPE>
            <DTPOSTED>20231015120000</DTPOSTED>
            <TRNAMT>-45.50</TRNAMT>
            <MEMO>PADARIA REAL &amp; CIA</MEMO>
          </STMTTRN>
          <STMTTRN>
            <TRNTYPE>CREDIT</TRNTYPE>
            <DTPOSTED>20231016140000[+00:UTC]</DTPOSTED>
            <TRNAMT>1200.00</TRNAMT>
            <NAME>TED RECEBIDA CLIENTE</NAME>
          </STMTTRN>
        </BANKTRANLIST>
      </STMTRS>
    </STMTTRNRS>
  </BANKMSGSRSV1>
</OFX>
"""
    source = OfxTransactionSource()
    txs = source.load_transactions(io.StringIO(xml_content), source_account="xml_acc")

    assert len(txs) == 2
    assert txs[0].amount == Decimal("45.50")
    assert txs[0].type == TransactionType.DEBIT
    assert txs[0].raw_description == "PADARIA REAL & CIA"
    assert txs[0].posted_at.hour == 12

    assert txs[1].amount == Decimal("1200.00")
    assert txs[1].type == TransactionType.CREDIT
    assert txs[1].raw_description == "TED RECEBIDA CLIENTE"
    assert txs[1].posted_at.hour == 14


def test_ofx_sgml_without_closing_stmttrn_tags():
    sgml_content = """OFXHEADER:100
DATA:OFXSGML
VERSION:102

<OFX>
<BANKMSGSRSV1>
<STMTTRNRS>
<STMTRS>
<BANKTRANLIST>
<STMTTRN>
<TRNTYPE>DEBIT
<DTPOSTED>20231005
<TRNAMT>-19.90
<MEMO>UBER TRIP
<STMTTRN>
<TRNTYPE>CREDIT
<DTPOSTED>20231006
<TRNAMT>50.00
<MEMO>REEMBOLSO
</BANKTRANLIST>
</STMTRS>
</STMTTRNRS>
</BANKMSGSRSV1>
</OFX>
"""
    source = OfxTransactionSource()
    txs = source.load_transactions(io.StringIO(sgml_content), source_account="sgml_acc")

    assert len(txs) == 2
    assert txs[0].amount == Decimal("19.90")
    assert txs[0].type == TransactionType.DEBIT
    assert txs[0].raw_description == "UBER TRIP"
    assert txs[0].posted_at == datetime(2023, 10, 5, 0, 0, tzinfo=timezone.utc)

    assert txs[1].amount == Decimal("50.00")
    assert txs[1].type == TransactionType.CREDIT
    assert txs[1].raw_description == "REEMBOLSO"


def test_datetime_parsing_variations():
    cases = [
        ("20231015", datetime(2023, 10, 15, 0, 0, 0, tzinfo=timezone.utc)),
        ("20231015123045", datetime(2023, 10, 15, 12, 30, 45, tzinfo=timezone.utc)),
        ("20231015120000[-03:BRT]", datetime(2023, 10, 15, 15, 0, 0, tzinfo=timezone.utc)),
        ("20231015120000[-3:BRT]", datetime(2023, 10, 15, 15, 0, 0, tzinfo=timezone.utc)),
        ("20231015120000[-0300]", datetime(2023, 10, 15, 15, 0, 0, tzinfo=timezone.utc)),
        ("20231015120000[0:GMT]", datetime(2023, 10, 15, 12, 0, 0, tzinfo=timezone.utc)),
        ("20231015120000[+02:CET]", datetime(2023, 10, 15, 10, 0, 0, tzinfo=timezone.utc)),
        ("20231015120000.123[-03:BRT]", datetime(2023, 10, 15, 15, 0, 0, tzinfo=timezone.utc)),
    ]

    source = OfxTransactionSource()
    for dt_str, expected_utc in cases:
        content = f"""<OFX><BANKTRANLIST>
        <STMTTRN>
        <TRNTYPE>DEBIT</TRNTYPE>
        <DTPOSTED>{dt_str}</DTPOSTED>
        <TRNAMT>-10.00</TRNAMT>
        <MEMO>TEST DATE</MEMO>
        </STMTTRN>
        </BANKTRANLIST></OFX>"""
        txs = source.load_transactions(io.StringIO(content), source_account="dt_acc")
        assert len(txs) == 1
        assert txs[0].posted_at == expected_utc


def test_amount_parsing_with_commas_and_dots():
    content = """<OFX><BANKTRANLIST>
    <STMTTRN>
    <TRNTYPE>DEBIT</TRNTYPE>
    <DTPOSTED>20231015</DTPOSTED>
    <TRNAMT>-1.234,56</TRNAMT>
    <MEMO>BRAZILIAN NOTATION</MEMO>
    </STMTTRN>
    <STMTTRN>
    <TRNTYPE>DEBIT</TRNTYPE>
    <DTPOSTED>20231015</DTPOSTED>
    <TRNAMT>-50,90</TRNAMT>
    <MEMO>COMMA DECIMAL</MEMO>
    </STMTTRN>
    <STMTTRN>
    <TRNTYPE>CREDIT</TRNTYPE>
    <DTPOSTED>20231015</DTPOSTED>
    <TRNAMT>2500.00</TRNAMT>
    <MEMO>DOT DECIMAL</MEMO>
    </STMTTRN>
    </BANKTRANLIST></OFX>"""

    source = OfxTransactionSource()
    txs = source.load_transactions(io.StringIO(content), source_account="amt_acc")

    assert len(txs) == 3
    assert txs[0].amount == Decimal("1234.56")
    assert txs[0].type == TransactionType.DEBIT

    assert txs[1].amount == Decimal("50.90")
    assert txs[1].type == TransactionType.DEBIT

    assert txs[2].amount == Decimal("2500.00")
    assert txs[2].type == TransactionType.CREDIT


def test_memo_and_name_fallback_precedence():
    content = """<OFX><BANKTRANLIST>
    <STMTTRN>
    <TRNTYPE>DEBIT</TRNTYPE>
    <DTPOSTED>20231015</DTPOSTED>
    <TRNAMT>-10.00</TRNAMT>
    <MEMO>MEMO ONLY</MEMO>
    </STMTTRN>
    <STMTTRN>
    <TRNTYPE>DEBIT</TRNTYPE>
    <DTPOSTED>20231015</DTPOSTED>
    <TRNAMT>-20.00</TRNAMT>
    <NAME>NAME ONLY</NAME>
    </STMTTRN>
    <STMTTRN>
    <TRNTYPE>DEBIT</TRNTYPE>
    <DTPOSTED>20231015</DTPOSTED>
    <TRNAMT>-30.00</TRNAMT>
    <NAME>NAME PREFERRED FALLBACK</NAME>
    <MEMO>MEMO PRIMARY</MEMO>
    </STMTTRN>
    </BANKTRANLIST></OFX>"""

    source = OfxTransactionSource()
    txs = source.load_transactions(io.StringIO(content), source_account="memo_acc")

    assert len(txs) == 3
    assert txs[0].raw_description == "MEMO ONLY"
    assert txs[1].raw_description == "NAME ONLY"
    assert txs[2].raw_description == "MEMO PRIMARY"


def test_skips_corrupted_stmttrn_blocks_without_crashing(caplog):
    content = """<OFX><BANKTRANLIST>
    <STMTTRN>
    <TRNTYPE>DEBIT</TRNTYPE>
    <DTPOSTED>20231015</DTPOSTED>
    <TRNAMT>-10.00</TRNAMT>
    <MEMO>VALID ONE</MEMO>
    </STMTTRN>
    <STMTTRN>
    <TRNTYPE>DEBIT</TRNTYPE>
    <DTPOSTED>INVALID_DATE_XYZ</DTPOSTED>
    <TRNAMT>-20.00</TRNAMT>
    <MEMO>CORRUPTED DATE</MEMO>
    </STMTTRN>
    <STMTTRN>
    <TRNTYPE>DEBIT</TRNTYPE>
    <DTPOSTED>20231015</DTPOSTED>
    <TRNAMT>INVALID_AMT</TRNAMT>
    <MEMO>CORRUPTED AMOUNT</MEMO>
    </STMTTRN>
    <STMTTRN>
    <TRNTYPE>DEBIT</TRNTYPE>
    <DTPOSTED>20231015</DTPOSTED>
    <TRNAMT>0.00</TRNAMT>
    <MEMO>ZERO AMOUNT</MEMO>
    </STMTTRN>
    <STMTTRN>
    <TRNTYPE>DEBIT</TRNTYPE>
    <DTPOSTED>20231015</DTPOSTED>
    <TRNAMT>-30.00</TRNAMT>
    </STMTTRN>
    <STMTTRN>
    <TRNTYPE>DEBIT</TRNTYPE>
    <DTPOSTED>20231015</DTPOSTED>
    <TRNAMT>-50.00</TRNAMT>
    <MEMO>VALID TWO</MEMO>
    </STMTTRN>
    </BANKTRANLIST></OFX>"""

    source = OfxTransactionSource()
    txs = source.load_transactions(io.StringIO(content), source_account="skip_acc")

    assert len(txs) == 2
    assert txs[0].raw_description == "VALID ONE"
    assert txs[1].raw_description == "VALID TWO"

    warnings = [rec for rec in caplog.records if rec.levelname == "WARNING"]
    assert len(warnings) >= 4


def test_invalid_and_corrupted_ofx_raises_parsing_exception():
    source = OfxTransactionSource()

    # Non-existent file
    with pytest.raises(ParsingException, match="File not found"):
        source.load_transactions("non_existent_ofx_file.ofx", source_account="acc")

    # Empty content
    with pytest.raises(ParsingException, match="Empty OFX content"):
        source.load_transactions(io.StringIO("   \n  \t "), source_account="acc")

    # HTML / Non-OFX text
    with pytest.raises(ParsingException, match="valid OFX"):
        source.load_transactions(
            io.StringIO("<html><body>Hello world</body></html>"), source_account="acc"
        )

    # Truncated header without OFX structure
    with pytest.raises(ParsingException, match="valid bank statement"):
        source.load_transactions(
            io.StringIO("OFXHEADER:100\nDATA:OFXSGML\nVERSION:102\n"), source_account="acc"
        )


def test_latin1_encoded_ofx_file(tmp_path):
    latin1_file = tmp_path / "itau_latin1.ofx"
    content = """OFXHEADER:100
DATA:OFXSGML
VERSION:102
CHARSET:1252

<OFX>
<BANKTRANLIST>
<STMTTRN>
<TRNTYPE>DEBIT
<DTPOSTED>20231001120000[-03:BRT]
<TRNAMT>-50.00
<MEMO>PADARIA SÃO PAULO - CAFÉ
</STMTTRN>
</BANKTRANLIST>
</OFX>
"""
    latin1_file.write_bytes(content.encode("latin-1"))

    source = OfxTransactionSource()
    txs = source.load_transactions(latin1_file, source_account="latin_acc")
    assert len(txs) == 1
    assert "SÃO PAULO" in txs[0].raw_description
    assert "CAFÉ" in txs[0].raw_description


def test_idempotency_deterministic_sha256_in_sqlite(tmp_path):
    db_file = tmp_path / "test_idempotency.db"
    fixture_path = Path("tests/fixtures/sample_statement.ofx")

    source = OfxTransactionSource()
    repo = SqliteTransactionRepository(database_path=db_file)

    txs = source.load_transactions(fixture_path, source_account="idempotent_acc")
    assert len(txs) == 10

    # Enrich transactions
    now = datetime(2023, 10, 31, 12, 0, 0, tzinfo=timezone.utc)
    enriched = [
        EnrichedTransaction(
            raw=tx,
            merchant=CleanMerchant(name="Test Merchant", category=SpendCategory.UNCATEGORIZED, confidence=0.5),
            category=SpendCategory.UNCATEGORIZED,
            processed_at=now,
        )
        for tx in txs
    ]

    # First save: all 10 persisted
    persisted_first = repo.save_batch(enriched)
    assert persisted_first == 10

    # Second load from same source: exact same IDs generated
    txs_second = source.load_transactions(fixture_path, source_account="idempotent_acc")
    for tx1, tx2 in zip(txs, txs_second):
        assert tx1.id == tx2.id

    enriched_second = [
        EnrichedTransaction(
            raw=tx,
            merchant=CleanMerchant(name="Test Merchant", category=SpendCategory.UNCATEGORIZED, confidence=0.5),
            category=SpendCategory.UNCATEGORIZED,
            processed_at=now,
        )
        for tx in txs_second
    ]

    # Second save: exactly 0 duplicates inserted
    persisted_second = repo.save_batch(enriched_second)
    assert persisted_second == 0


def test_unsupported_source_type():
    source = OfxTransactionSource()
    with pytest.raises(ParsingException, match="Unsupported source type"):
        source.load_transactions(12345, source_account="acc")  # type: ignore


def test_string_path_nonexistent():
    source = OfxTransactionSource()
    with pytest.raises(ParsingException, match="File not found"):
        source.load_transactions("non_existent_statement.ofx", source_account="acc")


def test_bytes_io_source():
    content = b"<OFX><BANKTRANLIST></BANKTRANLIST></OFX>"
    source = OfxTransactionSource()
    txs = source.load_transactions(io.BytesIO(content), source_account="bytes_acc")
    assert txs == []


def test_bytes_io_latin1():
    content = (
        "<OFX><BANKTRANLIST><STMTTRN>"
        "<TRNTYPE>DEBIT</TRNTYPE>"
        "<DTPOSTED>20231015</DTPOSTED>"
        "<TRNAMT>-10.00</TRNAMT>"
        "<MEMO>CAF\xc9 COM A\xc7\xdaCAR</MEMO>"
        "</STMTTRN></BANKTRANLIST></OFX>"
    ).encode("latin-1")
    source = OfxTransactionSource()
    txs = source.load_transactions(io.BytesIO(content), source_account="bytes_latin")
    assert len(txs) == 1
    assert "CAFÉ" in txs[0].raw_description


def test_missing_dtposted_and_trnamt_skipped(caplog):
    content = """<OFX><BANKTRANLIST>
    <STMTTRN>
    <TRNTYPE>DEBIT</TRNTYPE>
    <TRNAMT>-10.00</TRNAMT>
    <MEMO>NO DATE</MEMO>
    </STMTTRN>
    <STMTTRN>
    <TRNTYPE>DEBIT</TRNTYPE>
    <DTPOSTED>20231015</DTPOSTED>
    <MEMO>NO AMOUNT</MEMO>
    </STMTTRN>
    <STMTTRN>
    <TRNTYPE>DEBIT</TRNTYPE>
    <DTPOSTED>20231015</DTPOSTED>
    <TRNAMT>-15.00</TRNAMT>
    <MEMO>VALID ONE</MEMO>
    </STMTTRN>
    </BANKTRANLIST></OFX>"""
    source = OfxTransactionSource()
    txs = source.load_transactions(io.StringIO(content), source_account="missing_acc")
    assert len(txs) == 1
    assert txs[0].raw_description == "VALID ONE"
    warnings = [rec for rec in caplog.records if rec.levelname == "WARNING"]
    assert len(warnings) >= 2


def test_amount_parentheses_and_us_notation():
    content = """<OFX><BANKTRANLIST>
    <STMTTRN>
    <TRNTYPE>DEBIT</TRNTYPE>
    <DTPOSTED>20231015</DTPOSTED>
    <TRNAMT>(45.50)</TRNAMT>
    <MEMO>PARENS DEBIT</MEMO>
    </STMTTRN>
    <STMTTRN>
    <TRNTYPE>CREDIT</TRNTYPE>
    <DTPOSTED>20231015</DTPOSTED>
    <TRNAMT>1,234.56</TRNAMT>
    <MEMO>US NOTATION CREDIT</MEMO>
    </STMTTRN>
    </BANKTRANLIST></OFX>"""
    source = OfxTransactionSource()
    txs = source.load_transactions(io.StringIO(content), source_account="amt_acc")
    assert len(txs) == 2
    assert txs[0].amount == Decimal("45.50")
    assert txs[0].type == TransactionType.DEBIT
    assert txs[1].amount == Decimal("1234.56")
    assert txs[1].type == TransactionType.CREDIT


def test_datetime_12_digits_and_iso():
    content = """<OFX><BANKTRANLIST>
    <STMTTRN>
    <TRNTYPE>DEBIT</TRNTYPE>
    <DTPOSTED>202310151430</DTPOSTED>
    <TRNAMT>-10.00</TRNAMT>
    <MEMO>12 DIGITS</MEMO>
    </STMTTRN>
    <STMTTRN>
    <TRNTYPE>DEBIT</TRNTYPE>
    <DTPOSTED>2023-10-15T18:00:00+00:00</DTPOSTED>
    <TRNAMT>-20.00</TRNAMT>
    <MEMO>ISO DATETIME</MEMO>
    </STMTTRN>
    </BANKTRANLIST></OFX>"""
    source = OfxTransactionSource()
    txs = source.load_transactions(io.StringIO(content), source_account="dt_acc")
    assert len(txs) == 2
    assert txs[0].posted_at == datetime(2023, 10, 15, 14, 30, tzinfo=timezone.utc)
    assert txs[1].posted_at == datetime(2023, 10, 15, 18, 0, tzinfo=timezone.utc)


def test_timezone_variations_coverage():
    content = """<OFX><BANKTRANLIST>
    <STMTTRN>
    <TRNTYPE>DEBIT</TRNTYPE>
    <DTPOSTED>20231015120000[-03:30:BRT]</DTPOSTED>
    <TRNAMT>-10.00</TRNAMT>
    <MEMO>30 MIN OFFSET</MEMO>
    </STMTTRN>
    <STMTTRN>
    <TRNTYPE>CREDIT</TRNTYPE>
    <DTPOSTED>20231015120000[+00]</DTPOSTED>
    <TRNAMT>50.00</TRNAMT>
    <MEMO>PLUS ZERO</MEMO>
    </STMTTRN>
    </BANKTRANLIST></OFX>"""
    source = OfxTransactionSource()
    txs = source.load_transactions(io.StringIO(content), source_account="tz_acc")
    assert len(txs) == 2
    assert txs[0].posted_at == datetime(2023, 10, 15, 15, 30, tzinfo=timezone.utc)
    assert txs[1].posted_at == datetime(2023, 10, 15, 12, 0, tzinfo=timezone.utc)


def test_missing_bank_statement_structure_raises():
    content = "<OFX><SIGNONMSGSRSV1><SONRS></SONRS></SIGNONMSGSRSV1></OFX>"
    source = OfxTransactionSource()
    with pytest.raises(ParsingException, match="valid bank statement"):
        source.load_transactions(io.StringIO(content), source_account="acc")


def test_domain_validation_error_skipped(caplog, monkeypatch):
    from src.domain.entities import RawTransaction
    from src.domain.exceptions import DomainValidationError

    content = """<OFX><BANKTRANLIST>
    <STMTTRN>
    <TRNTYPE>DEBIT</TRNTYPE>
    <DTPOSTED>20231015</DTPOSTED>
    <TRNAMT>-10.00</TRNAMT>
    <MEMO>FAIL VALIDATION</MEMO>
    </STMTTRN>
    <STMTTRN>
    <TRNTYPE>DEBIT</TRNTYPE>
    <DTPOSTED>20231015</DTPOSTED>
    <TRNAMT>-20.00</TRNAMT>
    <MEMO>VALID ROW</MEMO>
    </STMTTRN>
    </BANKTRANLIST></OFX>"""

    orig_create = RawTransaction.create
    call_count = 0

    def mock_create(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            raise DomainValidationError("Simulated validation error")
        return orig_create(*args, **kwargs)

    monkeypatch.setattr(RawTransaction, "create", mock_create)

    source = OfxTransactionSource()
    txs = source.load_transactions(io.StringIO(content), source_account="err_acc")
    assert len(txs) == 1
    assert txs[0].raw_description == "VALID ROW"
    warnings = [rec for rec in caplog.records if rec.levelname == "WARNING"]
    assert any("domain validation error" in rec.message for rec in warnings)


def test_path_object_nonexistent():
    source = OfxTransactionSource()
    with pytest.raises(ParsingException, match="File not found"):
        source.load_transactions(Path("non_existent_path.ofx"), source_account="acc")


def test_string_path_pointing_to_latin1_file(tmp_path):
    latin1_file = tmp_path / "str_latin.ofx"
    content = "<OFX><BANKTRANLIST><STMTTRN><TRNTYPE>DEBIT</TRNTYPE><DTPOSTED>20231015</DTPOSTED><TRNAMT>-10.00</TRNAMT><MEMO>PADARIA SÃO JOSÉ</MEMO></STMTTRN></BANKTRANLIST></OFX>"
    latin1_file.write_bytes(content.encode("latin-1"))

    source = OfxTransactionSource()
    txs = source.load_transactions(str(latin1_file), source_account="acc")
    assert len(txs) == 1
    assert "SÃO JOSÉ" in txs[0].raw_description


def test_empty_block_skipped():
    content = """<OFX><BANKTRANLIST>
    <STMTTRN>   </STMTTRN>
    <STMTTRN>
    <TRNTYPE>CREDIT</TRNTYPE>
    <DTPOSTED>20231015</DTPOSTED>
    <TRNAMT>150.00</TRNAMT>
    <MEMO>VALID CREDIT</MEMO>
    </STMTTRN>
    </BANKTRANLIST></OFX>"""
    source = OfxTransactionSource()
    txs = source.load_transactions(io.StringIO(content), source_account="acc")
    assert len(txs) == 1
    assert txs[0].raw_description == "VALID CREDIT"
    assert txs[0].type == TransactionType.CREDIT


def test_credit_and_dep_trntypes():
    content = """<OFX><BANKTRANLIST>
    <STMTTRN>
    <TRNTYPE>DEP</TRNTYPE>
    <DTPOSTED>20231015</DTPOSTED>
    <TRNAMT>300.00</TRNAMT>
    <MEMO>DEPOSIT</MEMO>
    </STMTTRN>
    <STMTTRN>
    <TRNTYPE>OTHER</TRNTYPE>
    <DTPOSTED>20231015</DTPOSTED>
    <TRNAMT>50.00</TRNAMT>
    <MEMO>OTHER POSITIVE</MEMO>
    </STMTTRN>
    </BANKTRANLIST></OFX>"""
    source = OfxTransactionSource()
    txs = source.load_transactions(io.StringIO(content), source_account="acc")
    assert len(txs) == 2
    assert txs[0].type == TransactionType.CREDIT
    assert txs[1].type == TransactionType.CREDIT


def test_parse_tz_empty_bracket():
    content = """<OFX><BANKTRANLIST>
    <STMTTRN>
    <TRNTYPE>DEBIT</TRNTYPE>
    <DTPOSTED>20231015120000[]</DTPOSTED>
    <TRNAMT>-10.00</TRNAMT>
    <MEMO>EMPTY BRACKET</MEMO>
    </STMTTRN>
    </BANKTRANLIST></OFX>"""
    source = OfxTransactionSource()
    txs = source.load_transactions(io.StringIO(content), source_account="acc")
    assert len(txs) == 1
    assert txs[0].posted_at.hour == 12


def test_raw_string_content_source():
    raw_content = "<OFX><BANKTRANLIST><STMTTRN><TRNTYPE>DEBIT</TRNTYPE><DTPOSTED>20231015</DTPOSTED><TRNAMT>-10.00</TRNAMT><MEMO>RAW STRING</MEMO></STMTTRN></BANKTRANLIST></OFX>"
    source = OfxTransactionSource()
    txs = source.load_transactions(raw_content, source_account="raw_str_acc")
    assert len(txs) == 1
    assert txs[0].raw_description == "RAW STRING"


def test_positive_amount_with_debit_trntype():
    content = """<OFX><BANKTRANLIST>
    <STMTTRN>
    <TRNTYPE>DEBIT</TRNTYPE>
    <DTPOSTED>20231015</DTPOSTED>
    <TRNAMT>45.00</TRNAMT>
    <MEMO>DEBIT WITH POSITIVE AMT</MEMO>
    </STMTTRN>
    </BANKTRANLIST></OFX>"""
    source = OfxTransactionSource()
    txs = source.load_transactions(io.StringIO(content), source_account="acc")
    assert len(txs) == 1
    assert txs[0].amount == Decimal("45.00")
    assert txs[0].type == TransactionType.DEBIT



