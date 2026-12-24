from decimal import Decimal
from pathlib import Path
import pytest

from src.adapters.classification.heuristic_classifier import HeuristicMerchantClassifier
from src.adapters.ingestion.csv_source import CsvTransactionSource
from src.adapters.persistence.sqlite_repository import SqliteTransactionRepository
from src.domain.entities import SpendCategory
from src.services.pipeline_service import PipelineService


def test_e2e_pipeline_nubank_csv(tmp_path):
    db_path = tmp_path / "test_ledgerly.db"
    source = CsvTransactionSource()
    classifier = HeuristicMerchantClassifier()
    repo = SqliteTransactionRepository(db_path)
    service = PipelineService(source, classifier, repo)

    csv_file = Path("tests/fixtures/sample_nubank.csv")
    result = service.run(csv_file, source_account="nubank_user_1")

    assert result.total_read == 10
    assert result.total_persisted == 10
    assert result.total_duplicates == 0
    assert len(result.transactions) == 10

    # Verify categories and merchants
    food_txs = [t for t in result.transactions if t.category == SpendCategory.FOOD_AND_DINING]
    assert len(food_txs) >= 2  # Padaria Estrela, iFood

    # Check persistence in SQLite directly
    with repo.get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM transactions")
        count = cursor.fetchone()[0]
        assert count == 10

    # Test Idempotency: re-run pipeline with same file and account
    second_result = service.run(csv_file, source_account="nubank_user_1")
    assert second_result.total_read == 10
    assert second_result.total_persisted == 0
    assert second_result.total_duplicates == 10

    # Ensure count in SQLite remains 10
    with repo.get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM transactions")
        assert cursor.fetchone()[0] == 10


def test_e2e_pipeline_with_corrupted_csv(tmp_path):
    db_path = tmp_path / "test_corrupted.db"
    source = CsvTransactionSource()
    classifier = HeuristicMerchantClassifier()
    repo = SqliteTransactionRepository(db_path)
    service = PipelineService(source, classifier, repo)

    csv_file = Path("tests/fixtures/corrupted_sample.csv")
    result = service.run(csv_file, source_account="account_corrupt")

    # In corrupted_sample.csv, 3 rows are valid
    assert result.total_read == 3
    assert result.total_persisted == 3
    assert result.total_duplicates == 0

    with repo.get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM transactions")
        assert cursor.fetchone()[0] == 3


def test_identical_lines_are_kept_and_reimport_is_idempotent(tmp_path):
    """Two equal bus fares on the same day are two expenses, not one."""
    csv_file = tmp_path / "bus.csv"
    csv_file.write_text(
        "date,description,amount\n"
        "2024-01-02,ONIBUS,5.00\n"
        "2024-01-02,ONIBUS,5.00\n"
        "2024-01-03,ONIBUS,5.00\n"
    )
    pipeline = PipelineService(
        source=CsvTransactionSource(),
        classifier=HeuristicMerchantClassifier(),
        repository=SqliteTransactionRepository(tmp_path / "test.db"),
    )

    first = pipeline.run(csv_file, "checking")
    second = pipeline.run(csv_file, "checking")

    assert (first.total_persisted, first.total_duplicates) == (3, 0)
    assert (second.total_persisted, second.total_duplicates) == (0, 3)
