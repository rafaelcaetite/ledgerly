"""Unit tests for domain RecurringExpenseDetector service."""

from datetime import date
from decimal import Decimal
import pytest

from src.domain.entities import SpendCategory
from src.domain.services.recurring_detector import ExpenseCandidate, RecurringExpenseDetector


def test_detector_empty_or_low_occurrences():
    detector = RecurringExpenseDetector()
    assert detector.detect([]) == []
    assert detector.detect([], min_occurrences=1) == []


def test_detector_single_recurring_expense():
    detector = RecurringExpenseDetector()
    candidates = [
        ExpenseCandidate(date(2023, 1, 15), Decimal("55.90"), "Netflix", SpendCategory.ENTERTAINMENT),
        ExpenseCandidate(date(2023, 2, 15), Decimal("55.90"), "Netflix", SpendCategory.ENTERTAINMENT),
        ExpenseCandidate(date(2023, 3, 16), Decimal("55.90"), "Netflix", SpendCategory.ENTERTAINMENT),
    ]

    results = detector.detect(candidates, min_occurrences=3)
    assert len(results) == 1
    rec = results[0]
    assert rec.merchant_name == "Netflix"
    assert rec.occurrences == 3
    assert rec.average_amount == Decimal("55.90")
    assert rec.category == SpendCategory.ENTERTAINMENT
    assert 28.0 <= rec.average_interval_days <= 31.0
    assert rec.confidence >= 0.85


def test_detector_multiple_subscriptions_same_merchant():
    """Verify distinct recurring chains for the same merchant (e.g. Amazon Prime + Amazon Music)."""
    detector = RecurringExpenseDetector()
    candidates = [
        # Prime plan ~14.90
        ExpenseCandidate(date(2023, 1, 10), Decimal("14.90"), "Amazon", SpendCategory.SERVICES),
        ExpenseCandidate(date(2023, 2, 10), Decimal("14.90"), "Amazon", SpendCategory.SERVICES),
        ExpenseCandidate(date(2023, 3, 10), Decimal("14.90"), "Amazon", SpendCategory.SERVICES),
        # Music plan ~34.90
        ExpenseCandidate(date(2023, 1, 20), Decimal("34.90"), "Amazon", SpendCategory.ENTERTAINMENT),
        ExpenseCandidate(date(2023, 2, 20), Decimal("34.90"), "Amazon", SpendCategory.ENTERTAINMENT),
        ExpenseCandidate(date(2023, 3, 20), Decimal("34.90"), "Amazon", SpendCategory.ENTERTAINMENT),
    ]

    results = detector.detect(candidates, min_occurrences=3)
    assert len(results) == 2
    amounts = sorted([r.average_amount for r in results])
    assert amounts == [Decimal("14.90"), Decimal("34.90")]


def test_detector_rejects_irregular_intervals():
    detector = RecurringExpenseDetector()
    candidates = [
        # 10 days apart, not monthly (~30 days)
        ExpenseCandidate(date(2023, 1, 1), Decimal("50.00"), "Padaria", SpendCategory.FOOD_AND_DINING),
        ExpenseCandidate(date(2023, 1, 11), Decimal("50.00"), "Padaria", SpendCategory.FOOD_AND_DINING),
        ExpenseCandidate(date(2023, 1, 21), Decimal("50.00"), "Padaria", SpendCategory.FOOD_AND_DINING),
    ]

    results = detector.detect(candidates, min_occurrences=2)
    assert len(results) == 0
