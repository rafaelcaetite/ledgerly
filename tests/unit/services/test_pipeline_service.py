from datetime import datetime, timezone
from decimal import Decimal
from unittest.mock import MagicMock
import pytest

from src.domain.entities import (
    CleanMerchant,
    ClassificationResult,
    RawTransaction,
    SpendCategory,
    TransactionType,
)
from src.ports.merchant_classifier import MerchantClassifierPort
from src.ports.transaction_repo import TransactionRepositoryPort
from src.ports.transaction_source import TransactionSourcePort
from src.services.pipeline_service import PipelineResult, PipelineService


def test_pipeline_service_orchestration():
    mock_source = MagicMock(spec=TransactionSourcePort)
    mock_classifier = MagicMock(spec=MerchantClassifierPort)
    mock_repo = MagicMock(spec=TransactionRepositoryPort)

    dt = datetime(2023, 10, 1, 10, 0, 0, tzinfo=timezone.utc)
    raw1 = RawTransaction.create(
        source_account="acc_1",
        posted_at=dt,
        amount=Decimal("25.00"),
        type=TransactionType.DEBIT,
        raw_description="PADARIA",
    )
    raw2 = RawTransaction.create(
        source_account="acc_1",
        posted_at=dt,
        amount=Decimal("50.00"),
        type=TransactionType.DEBIT,
        raw_description="UBER",
    )

    mock_source.load_transactions.return_value = [raw1, raw2]

    class1 = ClassificationResult(
        merchant=CleanMerchant(name="Padaria", category=SpendCategory.FOOD_AND_DINING, confidence=0.9),
        category=SpendCategory.FOOD_AND_DINING,
    )
    class2 = ClassificationResult(
        merchant=CleanMerchant(name="Uber", category=SpendCategory.TRANSPORTATION, confidence=0.95),
        category=SpendCategory.TRANSPORTATION,
    )
    mock_classifier.classify_batch.return_value = [class1, class2]
    mock_repo.save_batch.return_value = 2

    service = PipelineService(
        source=mock_source,
        classifier=mock_classifier,
        repository=mock_repo,
    )

    result = service.run(source="dummy.csv", source_account="acc_1")

    assert isinstance(result, PipelineResult)
    assert result.total_read == 2
    assert result.total_persisted == 2
    assert result.total_duplicates == 0
    assert len(result.transactions) == 2
    assert result.transactions[0].raw == raw1
    assert result.transactions[0].merchant.name == "Padaria"
    assert result.transactions[1].raw == raw2
    assert result.transactions[1].merchant.name == "Uber"

    mock_source.load_transactions.assert_called_once_with("dummy.csv", "acc_1")
    mock_classifier.classify_batch.assert_called_once_with(["PADARIA", "UBER"])
    mock_repo.save_batch.assert_called_once()


def test_pipeline_service_with_duplicates():
    mock_source = MagicMock(spec=TransactionSourcePort)
    mock_classifier = MagicMock(spec=MerchantClassifierPort)
    mock_repo = MagicMock(spec=TransactionRepositoryPort)

    dt = datetime(2023, 10, 1, 10, 0, 0, tzinfo=timezone.utc)
    raw = RawTransaction.create(
        source_account="acc_1",
        posted_at=dt,
        amount=Decimal("25.00"),
        type=TransactionType.DEBIT,
        raw_description="PADARIA",
    )
    mock_source.load_transactions.return_value = [raw]
    mock_classifier.classify_batch.return_value = [
        ClassificationResult(
            merchant=CleanMerchant(name="Padaria", category=SpendCategory.FOOD_AND_DINING, confidence=0.9),
            category=SpendCategory.FOOD_AND_DINING,
        )
    ]
    # Repository reports 0 new rows saved because it's a duplicate
    mock_repo.save_batch.return_value = 0

    service = PipelineService(mock_source, mock_classifier, mock_repo)
    result = service.run("file.csv", "acc_1")

    assert result.total_read == 1
    assert result.total_persisted == 0
    assert result.total_duplicates == 1


def test_pipeline_service_empty_source():
    mock_source = MagicMock(spec=TransactionSourcePort)
    mock_classifier = MagicMock(spec=MerchantClassifierPort)
    mock_repo = MagicMock(spec=TransactionRepositoryPort)

    mock_source.load_transactions.return_value = []

    service = PipelineService(mock_source, mock_classifier, mock_repo)
    result = service.run("empty.csv", "acc_1")

    assert result.total_read == 0
    assert result.total_persisted == 0
    assert result.total_duplicates == 0
    assert len(result.transactions) == 0
    mock_classifier.classify_batch.assert_not_called()
    mock_repo.save_batch.assert_not_called()


def test_pipeline_service_classification_count_mismatch():
    """Verify ClassificationException is raised if classifier returns truncated batch."""
    from src.domain.exceptions import ClassificationException

    mock_source = MagicMock(spec=TransactionSourcePort)
    mock_classifier = MagicMock(spec=MerchantClassifierPort)
    mock_repo = MagicMock(spec=TransactionRepositoryPort)

    dt = datetime(2023, 10, 1, 10, 0, 0, tzinfo=timezone.utc)
    raw1 = RawTransaction.create(
        source_account="acc_1",
        posted_at=dt,
        amount=Decimal("25.00"),
        type=TransactionType.DEBIT,
        raw_description="PADARIA",
    )
    raw2 = RawTransaction.create(
        source_account="acc_1",
        posted_at=dt,
        amount=Decimal("50.00"),
        type=TransactionType.DEBIT,
        raw_description="UBER",
    )

    mock_source.load_transactions.return_value = [raw1, raw2]
    # Classifier returns only 1 classification instead of 2!
    mock_classifier.classify_batch.return_value = [
        ClassificationResult(
            merchant=CleanMerchant(name="Padaria", category=SpendCategory.FOOD_AND_DINING, confidence=0.9),
            category=SpendCategory.FOOD_AND_DINING,
        )
    ]

    service = PipelineService(mock_source, mock_classifier, mock_repo)
    with pytest.raises(ClassificationException, match="Classification result count mismatch"):
        service.run("file.csv", "acc_1")

    mock_repo.save_batch.assert_not_called()

