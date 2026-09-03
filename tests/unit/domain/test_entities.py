from datetime import datetime, timezone
from decimal import Decimal
import pytest

from src.domain.entities import (
    CleanMerchant,
    ClassificationResult,
    EnrichedTransaction,
    RawTransaction,
    RecurringExpense,
    SpendCategory,
    SyntheticTransaction,
    TransactionType,
)
from src.domain.exceptions import DomainValidationError


def test_transaction_type_values():
    assert TransactionType.DEBIT.value == "DEBIT"
    assert TransactionType.CREDIT.value == "CREDIT"


def test_spend_category_canonical_values():
    expected = {
        "HOUSING",
        "FOOD_AND_DINING",
        "TRANSPORTATION",
        "UTILITIES",
        "HEALTH",
        "ENTERTAINMENT",
        "SHOPPING",
        "SERVICES",
        "INCOME",
        "UNCATEGORIZED",
    }
    actual = {cat.value for cat in SpendCategory}
    assert actual == expected


def test_clean_merchant_valid():
    merchant = CleanMerchant(
        name="Padaria Estrela",
        category=SpendCategory.FOOD_AND_DINING,
        confidence=0.95,
    )
    assert merchant.name == "Padaria Estrela"
    assert merchant.category == SpendCategory.FOOD_AND_DINING
    assert merchant.confidence == 0.95


def test_clean_merchant_invalid_confidence():
    with pytest.raises(DomainValidationError):
        CleanMerchant(name="Store", category=SpendCategory.SHOPPING, confidence=-0.1)

    with pytest.raises(DomainValidationError):
        CleanMerchant(name="Store", category=SpendCategory.SHOPPING, confidence=1.1)


def test_clean_merchant_empty_name():
    with pytest.raises(DomainValidationError):
        CleanMerchant(name="   ", category=SpendCategory.SHOPPING, confidence=0.8)


def test_clean_merchant_immutable():
    merchant = CleanMerchant(
        name="Padaria Estrela",
        category=SpendCategory.FOOD_AND_DINING,
        confidence=0.95,
    )
    with pytest.raises((AttributeError, TypeError)):
        merchant.name = "Outro"  # type: ignore


def test_classification_result():
    merchant = CleanMerchant(
        name="Uber",
        category=SpendCategory.TRANSPORTATION,
        confidence=0.99,
    )
    result = ClassificationResult(
        merchant=merchant,
        category=SpendCategory.TRANSPORTATION,
    )
    assert result.merchant == merchant
    assert result.category == SpendCategory.TRANSPORTATION


def test_raw_transaction_create_deterministic_id():
    dt1 = datetime(2023, 10, 1, 14, 30, 0, tzinfo=timezone.utc)
    tx1 = RawTransaction.create(
        source_account="acc_nubank_123",
        posted_at=dt1,
        amount=Decimal("45.50"),
        type=TransactionType.DEBIT,
        raw_description="PAG*Padaria Estrela",
    )
    tx2 = RawTransaction.create(
        source_account="acc_nubank_123",
        posted_at=dt1,
        amount=Decimal("45.50"),
        type=TransactionType.DEBIT,
        raw_description="  pag*padaria estrela  ",
    )

    assert tx1.id == tx2.id
    assert len(tx1.id) == 64  # SHA-256 hexdigest length
    assert tx1.amount == Decimal("45.50")
    assert tx1.type == TransactionType.DEBIT


def test_raw_transaction_different_inputs_produce_different_ids():
    dt1 = datetime(2023, 10, 1, 14, 30, 0, tzinfo=timezone.utc)
    tx1 = RawTransaction.create(
        source_account="acc_1",
        posted_at=dt1,
        amount=Decimal("45.50"),
        type=TransactionType.DEBIT,
        raw_description="Merchant A",
    )
    tx2 = RawTransaction.create(
        source_account="acc_2",
        posted_at=dt1,
        amount=Decimal("45.50"),
        type=TransactionType.DEBIT,
        raw_description="Merchant A",
    )
    assert tx1.id != tx2.id


def test_raw_transaction_amount_must_be_strictly_positive():
    dt = datetime(2023, 10, 1, 12, 0, 0, tzinfo=timezone.utc)
    with pytest.raises(DomainValidationError, match="positive"):
        RawTransaction.create(
            source_account="acc_1",
            posted_at=dt,
            amount=Decimal("0.00"),
            type=TransactionType.DEBIT,
            raw_description="Zero tx",
        )

    with pytest.raises(DomainValidationError, match="positive"):
        RawTransaction.create(
            source_account="acc_1",
            posted_at=dt,
            amount=Decimal("-10.00"),
            type=TransactionType.DEBIT,
            raw_description="Negative tx",
        )


def test_raw_transaction_empty_description_or_account():
    dt = datetime(2023, 10, 1, 12, 0, 0, tzinfo=timezone.utc)
    with pytest.raises(DomainValidationError):
        RawTransaction.create(
            source_account="",
            posted_at=dt,
            amount=Decimal("10.00"),
            type=TransactionType.DEBIT,
            raw_description="Store",
        )

    with pytest.raises(DomainValidationError):
        RawTransaction.create(
            source_account="acc_1",
            posted_at=dt,
            amount=Decimal("10.00"),
            type=TransactionType.DEBIT,
            raw_description="",
        )


def test_raw_transaction_naive_datetime_normalized_to_utc():
    naive_dt = datetime(2023, 10, 1, 12, 0, 0)
    tx = RawTransaction.create(
        source_account="acc_1",
        posted_at=naive_dt,
        amount=Decimal("10.00"),
        type=TransactionType.DEBIT,
        raw_description="Store",
    )
    assert tx.posted_at.tzinfo == timezone.utc


def test_raw_transaction_immutable():
    dt = datetime(2023, 10, 1, 12, 0, 0, tzinfo=timezone.utc)
    tx = RawTransaction.create(
        source_account="acc_1",
        posted_at=dt,
        amount=Decimal("10.00"),
        type=TransactionType.DEBIT,
        raw_description="Store",
    )
    with pytest.raises((AttributeError, TypeError)):
        tx.amount = Decimal("20.00")  # type: ignore


def test_enriched_transaction_delegations_and_immutability():
    dt = datetime(2023, 10, 1, 12, 0, 0, tzinfo=timezone.utc)
    raw = RawTransaction.create(
        source_account="acc_1",
        posted_at=dt,
        amount=Decimal("10.00"),
        type=TransactionType.DEBIT,
        raw_description="UBER*TRIP",
    )
    merchant = CleanMerchant(
        name="Uber",
        category=SpendCategory.TRANSPORTATION,
        confidence=0.95,
    )
    processed_at = datetime(2023, 10, 1, 12, 5, 0, tzinfo=timezone.utc)

    enriched = EnrichedTransaction(
        raw=raw,
        merchant=merchant,
        category=SpendCategory.TRANSPORTATION,
        processed_at=processed_at,
    )

    assert enriched.raw == raw
    assert enriched.merchant == merchant
    assert enriched.category == SpendCategory.TRANSPORTATION
    assert enriched.processed_at == processed_at
    assert enriched.id == raw.id
    assert enriched.amount == raw.amount
    assert enriched.source_account == raw.source_account
    assert enriched.posted_at == raw.posted_at
    assert enriched.type == raw.type
    assert enriched.raw_description == raw.raw_description

    with pytest.raises((AttributeError, TypeError)):
        enriched.category = SpendCategory.FOOD_AND_DINING  # type: ignore


def test_enriched_transaction_post_init_with_naive_datetime():
    dt = datetime(2023, 10, 1, 12, 0, 0, tzinfo=timezone.utc)
    raw = RawTransaction.create(
        source_account="acc_1",
        posted_at=dt,
        amount=Decimal("10.00"),
        type=TransactionType.DEBIT,
        raw_description="UBER",
    )
    merchant = CleanMerchant(
        name="Uber",
        category=SpendCategory.TRANSPORTATION,
        confidence=0.9,
    )
    naive_processed = datetime(2023, 10, 1, 12, 5, 0)
    enriched = EnrichedTransaction(
        raw=raw,
        merchant=merchant,
        category=SpendCategory.TRANSPORTATION,
        processed_at=naive_processed,
    )
    assert enriched.processed_at.tzinfo == timezone.utc


def test_synthetic_transaction():
    dt = datetime(2023, 10, 1, 12, 0, 0, tzinfo=timezone.utc)
    raw = RawTransaction.create(
        source_account="acc_synth",
        posted_at=dt,
        amount=Decimal("35.00"),
        type=TransactionType.DEBIT,
        raw_description="PAG*PADARIA ESTRELA",
    )
    synth = SyntheticTransaction(
        raw=raw,
        ground_truth_merchant="Padaria Estrela",
        ground_truth_category=SpendCategory.FOOD_AND_DINING,
    )
    assert synth.raw == raw
    assert synth.ground_truth_merchant == "Padaria Estrela"
    assert synth.ground_truth_category == SpendCategory.FOOD_AND_DINING

    with pytest.raises(DomainValidationError):
        SyntheticTransaction(
            raw=raw,
            ground_truth_merchant="",
            ground_truth_category=SpendCategory.FOOD_AND_DINING,
        )


def test_recurring_expense_valid_and_validations():
    rec = RecurringExpense(
        merchant_name="Netflix",
        category=SpendCategory.ENTERTAINMENT,
        average_amount=Decimal("55.90"),
        occurrences=3,
        average_interval_days=30.2,
        confidence=0.98,
    )
    assert rec.merchant_name == "Netflix"
    assert rec.category == SpendCategory.ENTERTAINMENT
    assert rec.average_amount == Decimal("55.90")
    assert rec.occurrences == 3
    assert rec.average_interval_days == 30.2
    assert rec.confidence == 0.98

    # Empty merchant name
    with pytest.raises(DomainValidationError):
        RecurringExpense(
            merchant_name="  ",
            category=SpendCategory.ENTERTAINMENT,
            average_amount=Decimal("55.90"),
            occurrences=2,
            average_interval_days=30.0,
            confidence=0.9,
        )

    # Invalid amount
    with pytest.raises(DomainValidationError):
        RecurringExpense(
            merchant_name="Netflix",
            category=SpendCategory.ENTERTAINMENT,
            average_amount=Decimal("0.00"),
            occurrences=2,
            average_interval_days=30.0,
            confidence=0.9,
        )

    # Less than 2 occurrences
    with pytest.raises(DomainValidationError):
        RecurringExpense(
            merchant_name="Netflix",
            category=SpendCategory.ENTERTAINMENT,
            average_amount=Decimal("55.90"),
            occurrences=1,
            average_interval_days=30.0,
            confidence=0.9,
        )

    # Invalid confidence
    with pytest.raises(DomainValidationError):
        RecurringExpense(
            merchant_name="Netflix",
            category=SpendCategory.ENTERTAINMENT,
            average_amount=Decimal("55.90"),
            occurrences=2,
            average_interval_days=30.0,
            confidence=-0.1,
        )


