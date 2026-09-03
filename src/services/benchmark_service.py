"""Benchmark service for evaluating financial transaction classifiers with synthetic data."""

from collections import Counter
from dataclasses import dataclass
import time
from typing import Dict, Sequence

from src.domain.entities import SpendCategory
from src.ports.merchant_classifier import MerchantClassifierPort
from src.ports.synthetic_generator import SyntheticGeneratorPort


@dataclass(frozen=True)
class BenchmarkReport:
    """Analytical benchmark report containing accuracy, category metrics, and latency."""

    total_samples: int
    accuracy: float
    precision_by_category: Dict[SpendCategory, float]
    recall_by_category: Dict[SpendCategory, float]
    average_latency_ms: float


class BenchmarkService:
    """Orchestrates synthetic dataset generation and classifier evaluation."""

    def __init__(
        self,
        generator: SyntheticGeneratorPort,
        classifier: MerchantClassifierPort,
    ) -> None:
        """Initialize service with generator and classifier ports.

        Args:
            generator: Adapter producing synthetic transactions with ground truth.
            classifier: Classifier to evaluate.
        """
        self._generator = generator
        self._classifier = classifier

    def run_benchmark(
        self, count: int, noise_level: float = 0.2
    ) -> BenchmarkReport:
        """Execute benchmark over generated synthetic transactions.

        Args:
            count: Number of synthetic transactions to evaluate. Must be >= 0.
            noise_level: Noise injection probability (0.0 to 1.0).

        Returns:
            BenchmarkReport with detailed classification metrics and latency.

        Raises:
            ValueError: If count < 0 or noise_level not in [0.0, 1.0].
        """
        if count < 0:
            raise ValueError(f"count must be non-negative, got {count}")
        if not (0.0 <= noise_level <= 1.0):
            raise ValueError(
                f"noise_level must be between 0.0 and 1.0, got {noise_level}"
            )

        if count == 0:
            return BenchmarkReport(
                total_samples=0,
                accuracy=0.0,
                precision_by_category={},
                recall_by_category={},
                average_latency_ms=0.0,
            )

        transactions = self._generator.generate(count=count, noise_level=noise_level)

        total_latency_seconds = 0.0
        true_positives: Counter[SpendCategory] = Counter()
        false_positives: Counter[SpendCategory] = Counter()
        false_negatives: Counter[SpendCategory] = Counter()

        all_categories: set[SpendCategory] = set()

        for tx in transactions:
            gt_category = tx.ground_truth_category
            all_categories.add(gt_category)

            t0 = time.perf_counter()
            result = self._classifier.classify(tx.raw.raw_description)
            t1 = time.perf_counter()
            total_latency_seconds += (t1 - t0)

            pred_category = result.category
            all_categories.add(pred_category)

            if pred_category == gt_category:
                true_positives[gt_category] += 1
            else:
                false_positives[pred_category] += 1
                false_negatives[gt_category] += 1

        actual_count = len(transactions)
        total_correct = sum(true_positives.values())
        accuracy = total_correct / actual_count if actual_count > 0 else 0.0

        precision_by_category: Dict[SpendCategory, float] = {}
        recall_by_category: Dict[SpendCategory, float] = {}

        for cat in sorted(all_categories, key=lambda c: c.value):
            tp = true_positives[cat]
            fp = false_positives[cat]
            fn = false_negatives[cat]

            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

            precision_by_category[cat] = precision
            recall_by_category[cat] = recall

        average_latency_ms = (
            (total_latency_seconds / actual_count) * 1000.0 if actual_count > 0 else 0.0
        )

        return BenchmarkReport(
            total_samples=actual_count,
            accuracy=accuracy,
            precision_by_category=precision_by_category,
            recall_by_category=recall_by_category,
            average_latency_ms=average_latency_ms,
        )
