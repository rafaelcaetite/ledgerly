"""Unit tests for BenchmarkService."""

from datetime import datetime, timezone
from decimal import Decimal
import time
from typing import List, Sequence
import pytest

from src.adapters.classification.heuristic_classifier import HeuristicMerchantClassifier
from src.adapters.synthesis.synthetic_financial_generator import SyntheticFinancialGenerator
from src.domain.entities import (
    ClassificationResult,
    CleanMerchant,
    RawTransaction,
    SpendCategory,
    SyntheticTransaction,
    TransactionType,
)
from src.ports.merchant_classifier import MerchantClassifierPort
from src.ports.synthetic_generator import SyntheticGeneratorPort
from src.services.benchmark_service import BenchmarkReport, BenchmarkService


class DummyClassifier(MerchantClassifierPort):
    """Stub classifier for testing with deterministic mapping."""

    def __init__(self, mapping: dict[str, ClassificationResult] | None = None) -> None:
        self._mapping = mapping or {}

    def classify(self, raw_description: str) -> ClassificationResult:
        if raw_description in self._mapping:
            return self._mapping[raw_description]
        return ClassificationResult(
            merchant=CleanMerchant(name="Unknown", category=SpendCategory.UNCATEGORIZED, confidence=0.0),
            category=SpendCategory.UNCATEGORIZED,
        )

    def classify_batch(self, raw_descriptions: Sequence[str]) -> Sequence[ClassificationResult]:
        return [self.classify(d) for d in raw_descriptions]


class GroundTruthClassifier(MerchantClassifierPort):
    """Mock classifier that simulates 100% accuracy based on description matching."""

    def __init__(self, synthetic_txs: Sequence[SyntheticTransaction]) -> None:
        self._lookup = {
            tx.raw.raw_description: ClassificationResult(
                merchant=CleanMerchant(name=tx.ground_truth_merchant, category=tx.ground_truth_category, confidence=1.0),
                category=tx.ground_truth_category,
            )
            for tx in synthetic_txs
        }

    def classify(self, raw_description: str) -> ClassificationResult:
        return self._lookup[raw_description]

    def classify_batch(self, raw_descriptions: Sequence[str]) -> Sequence[ClassificationResult]:
        return [self.classify(d) for d in raw_descriptions]


class FixedSyntheticGenerator(SyntheticGeneratorPort):
    """Stub generator returning predefined synthetic transactions."""

    def __init__(self, transactions: Sequence[SyntheticTransaction]) -> None:
        self._transactions = transactions

    def generate(self, count: int, noise_level: float = 0.2) -> Sequence[SyntheticTransaction]:
        return self._transactions[:count]


def _make_synth_tx(
    raw_desc: str,
    gt_merchant: str,
    gt_category: SpendCategory,
    amount: str = "10.00",
) -> SyntheticTransaction:
    raw = RawTransaction.create(
        source_account="test_acc",
        posted_at=datetime(2026, 1, 15, 12, 0, 0, tzinfo=timezone.utc),
        amount=Decimal(amount),
        type=TransactionType.DEBIT,
        raw_description=raw_desc,
    )
    return SyntheticTransaction(
        raw=raw,
        ground_truth_merchant=gt_merchant,
        ground_truth_category=gt_category,
    )


def test_benchmark_service_perfect_classifier():
    """Verify benchmark metrics when classifier gets 100% correct."""
    txs = [
        _make_synth_tx("IFOOD *123", "iFood", SpendCategory.FOOD_AND_DINING),
        _make_synth_tx("UBER *TRIP", "Uber", SpendCategory.TRANSPORTATION),
        _make_synth_tx("NETFLIX", "Netflix", SpendCategory.ENTERTAINMENT),
    ]
    generator = FixedSyntheticGenerator(txs)
    classifier = GroundTruthClassifier(txs)

    service = BenchmarkService(generator=generator, classifier=classifier)
    report = service.run_benchmark(count=3, noise_level=0.1)

    assert isinstance(report, BenchmarkReport)
    assert report.total_samples == 3
    assert report.accuracy == 1.0
    for cat in [SpendCategory.FOOD_AND_DINING, SpendCategory.TRANSPORTATION, SpendCategory.ENTERTAINMENT]:
        assert report.precision_by_category[cat] == 1.0
        assert report.recall_by_category[cat] == 1.0
    assert report.average_latency_ms >= 0.0


def test_benchmark_service_zero_accuracy():
    """Verify benchmark metrics when classifier gets 0% correct."""
    txs = [
        _make_synth_tx("IFOOD *123", "iFood", SpendCategory.FOOD_AND_DINING),
        _make_synth_tx("UBER *TRIP", "Uber", SpendCategory.TRANSPORTATION),
    ]
    generator = FixedSyntheticGenerator(txs)
    # Always classifies as HOUSING
    dummy_classifier = DummyClassifier(
        mapping={
            "IFOOD *123": ClassificationResult(
                merchant=CleanMerchant("Rent", SpendCategory.HOUSING, 0.5),
                category=SpendCategory.HOUSING,
            ),
            "UBER *TRIP": ClassificationResult(
                merchant=CleanMerchant("Rent", SpendCategory.HOUSING, 0.5),
                category=SpendCategory.HOUSING,
            ),
        }
    )

    service = BenchmarkService(generator=generator, classifier=dummy_classifier)
    report = service.run_benchmark(count=2)

    assert report.total_samples == 2
    assert report.accuracy == 0.0
    assert report.recall_by_category[SpendCategory.FOOD_AND_DINING] == 0.0
    assert report.recall_by_category[SpendCategory.TRANSPORTATION] == 0.0
    assert report.precision_by_category[SpendCategory.HOUSING] == 0.0


def test_benchmark_service_exact_metric_formulas():
    """Verify exact precision, recall, and accuracy mathematical formulas on a multi-class confusion matrix.

    Setup:
    - tx1: Ground Truth FOOD_AND_DINING -> Predicted FOOD_AND_DINING (TP_food)
    - tx2: Ground Truth FOOD_AND_DINING -> Predicted TRANSPORTATION   (FN_food, FP_trans)
    - tx3: Ground Truth TRANSPORTATION   -> Predicted TRANSPORTATION   (TP_trans)
    - tx4: Ground Truth SHOPPING         -> Predicted FOOD_AND_DINING (FN_shop, FP_food)

    Expected metrics:
    - Accuracy = 2 / 4 = 0.5
    - FOOD_AND_DINING: TP=1, FP=1, FN=1 -> Precision = 1/(1+1)=0.5, Recall = 1/(1+1)=0.5
    - TRANSPORTATION:   TP=1, FP=1, FN=0 -> Precision = 1/(1+1)=0.5, Recall = 1/(1+0)=1.0
    - SHOPPING:         TP=0, FP=0, FN=1 -> Precision = 0.0,         Recall = 0/(0+1)=0.0
    """
    tx1 = _make_synth_tx("DESC1", "Merchant 1", SpendCategory.FOOD_AND_DINING)
    tx2 = _make_synth_tx("DESC2", "Merchant 2", SpendCategory.FOOD_AND_DINING)
    tx3 = _make_synth_tx("DESC3", "Merchant 3", SpendCategory.TRANSPORTATION)
    tx4 = _make_synth_tx("DESC4", "Merchant 4", SpendCategory.SHOPPING)

    txs = [tx1, tx2, tx3, tx4]
    generator = FixedSyntheticGenerator(txs)

    mapping = {
        "DESC1": ClassificationResult(CleanMerchant("M1", SpendCategory.FOOD_AND_DINING, 1.0), SpendCategory.FOOD_AND_DINING),
        "DESC2": ClassificationResult(CleanMerchant("M2", SpendCategory.TRANSPORTATION, 1.0), SpendCategory.TRANSPORTATION),
        "DESC3": ClassificationResult(CleanMerchant("M3", SpendCategory.TRANSPORTATION, 1.0), SpendCategory.TRANSPORTATION),
        "DESC4": ClassificationResult(CleanMerchant("M4", SpendCategory.FOOD_AND_DINING, 1.0), SpendCategory.FOOD_AND_DINING),
    }
    classifier = DummyClassifier(mapping=mapping)

    service = BenchmarkService(generator=generator, classifier=classifier)
    report = service.run_benchmark(count=4)

    assert report.total_samples == 4
    assert report.accuracy == 0.5
    assert report.precision_by_category[SpendCategory.FOOD_AND_DINING] == 0.5
    assert report.recall_by_category[SpendCategory.FOOD_AND_DINING] == 0.5
    assert report.precision_by_category[SpendCategory.TRANSPORTATION] == 0.5
    assert report.recall_by_category[SpendCategory.TRANSPORTATION] == 1.0
    assert report.precision_by_category[SpendCategory.SHOPPING] == 0.0
    assert report.recall_by_category[SpendCategory.SHOPPING] == 0.0


def test_benchmark_service_zero_samples():
    """Verify handling when count is 0."""
    generator = FixedSyntheticGenerator([])
    classifier = DummyClassifier()

    service = BenchmarkService(generator=generator, classifier=classifier)
    report = service.run_benchmark(count=0)

    assert report.total_samples == 0
    assert report.accuracy == 0.0
    assert report.precision_by_category == {}
    assert report.recall_by_category == {}
    assert report.average_latency_ms == 0.0


def test_benchmark_service_invalid_arguments():
    """Verify validation of count and noise_level arguments."""
    generator = FixedSyntheticGenerator([])
    classifier = DummyClassifier()
    service = BenchmarkService(generator=generator, classifier=classifier)

    with pytest.raises(ValueError, match="count must be non-negative"):
        service.run_benchmark(count=-1)

    with pytest.raises(ValueError, match="noise_level must be between 0.0 and 1.0"):
        service.run_benchmark(count=10, noise_level=-0.5)

    with pytest.raises(ValueError, match="noise_level must be between 0.0 and 1.0"):
        service.run_benchmark(count=10, noise_level=1.2)


def test_benchmark_service_latency_measurement():
    """Verify latency is measured accurately."""
    class SleepingClassifier(MerchantClassifierPort):
        def classify(self, raw_description: str) -> ClassificationResult:
            time.sleep(0.005)  # 5ms
            return ClassificationResult(
                merchant=CleanMerchant("M", SpendCategory.FOOD_AND_DINING, 1.0),
                category=SpendCategory.FOOD_AND_DINING,
            )

        def classify_batch(self, raw_descriptions: Sequence[str]) -> Sequence[ClassificationResult]:
            return [self.classify(d) for d in raw_descriptions]

    txs = [_make_synth_tx(f"DESC_{i}", f"Merchant {i}", SpendCategory.FOOD_AND_DINING) for i in range(5)]
    generator = FixedSyntheticGenerator(txs)
    service = BenchmarkService(generator=generator, classifier=SleepingClassifier())

    report = service.run_benchmark(count=5)
    assert report.total_samples == 5
    assert report.average_latency_ms >= 4.0  # at least ~5ms


def test_benchmark_service_integration_with_synthetic_generator_and_heuristic():
    """End-to-end service test with SyntheticFinancialGenerator and HeuristicMerchantClassifier."""
    generator = SyntheticFinancialGenerator(seed=42)
    classifier = HeuristicMerchantClassifier()
    service = BenchmarkService(generator=generator, classifier=classifier)

    report = service.run_benchmark(count=50, noise_level=0.1)

    assert report.total_samples == 50
    assert 0.0 <= report.accuracy <= 1.0
    assert report.average_latency_ms >= 0.0
    assert len(report.precision_by_category) > 0
    assert len(report.recall_by_category) > 0
