"""Tests for domain entity invariants, quantization, and security robustness."""

from datetime import datetime, timezone
from decimal import Decimal
import pytest

from src.adapters.classification.claude_classifier import ClaudeMerchantClassifier, _sanitize_message
from src.domain.entities import (
    CleanMerchant,
    RawTransaction,
    RecurringExpense,
    SpendCategory,
    TransactionType,
)
from src.domain.exceptions import DomainValidationError


def test_raw_transaction_quantization_consistency():
    """Verify amount is quantized to 2 decimals on instance creation per ADR-0004."""
    dt = datetime(2023, 10, 1, 12, 0, 0, tzinfo=timezone.utc)
    tx = RawTransaction.create(
        source_account="checking_1",
        posted_at=dt,
        amount=Decimal("19.999"),
        type=TransactionType.DEBIT,
        raw_description="TEST PURCHASE",
    )
    # 19.999 quantizes to 20.00
    assert tx.amount == Decimal("20.00")


def test_raw_transaction_rejects_nan_and_infinity():
    """Verify NaN and Infinity raise DomainValidationError."""
    dt = datetime(2023, 10, 1, 12, 0, 0, tzinfo=timezone.utc)
    with pytest.raises(DomainValidationError, match="strictly positive and finite"):
        RawTransaction.create(
            source_account="acc",
            posted_at=dt,
            amount=Decimal("NaN"),
            type=TransactionType.DEBIT,
            raw_description="DESC",
        )

    with pytest.raises(DomainValidationError, match="strictly positive and finite"):
        RawTransaction.create(
            source_account="acc",
            posted_at=dt,
            amount=Decimal("Infinity"),
            type=TransactionType.DEBIT,
            raw_description="DESC",
        )


def test_recurring_expense_rejects_non_positive_interval():
    with pytest.raises(DomainValidationError, match="average_interval_days must be strictly positive"):
        RecurringExpense(
            merchant_name="Netflix",
            category=SpendCategory.ENTERTAINMENT,
            average_amount=Decimal("55.90"),
            occurrences=3,
            average_interval_days=0.0,
            confidence=0.9,
        )


def test_claude_classifier_repr_and_sanitize():
    clf = ClaudeMerchantClassifier(api_key="sk-ant-api03-1234567890abcdef12345678")
    repr_str = repr(clf)
    assert "sk-ant-api03-1234567890abcdef12345678" not in repr_str
    assert "sk-ant-a..." in repr_str

    sanitized = _sanitize_message("Error occurred with key sk-ant-api03-secretkeyhere999 in payload")
    assert "sk-ant-***REDACTED***" in sanitized
    assert "secretkeyhere999" not in sanitized
