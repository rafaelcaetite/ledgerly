"""Port contract for merchant normalization and category classification."""

from typing import Protocol, Sequence, runtime_checkable

from src.domain.entities import ClassificationResult


@runtime_checkable
class MerchantClassifierPort(Protocol):
    """Abstract port for classifying transaction descriptions."""

    def classify(self, raw_description: str) -> ClassificationResult:
        """Classify a single raw transaction description into CleanMerchant and SpendCategory.

        Args:
            raw_description: Raw descriptive text from statement.

        Returns:
            ClassificationResult containing CleanMerchant and SpendCategory.

        Raises:
            ClassificationException: If the classification service cannot complete.
        """
        ...

    def classify_batch(
        self, raw_descriptions: Sequence[str]
    ) -> Sequence[ClassificationResult]:
        """Classify a batch of raw transaction descriptions.

        Args:
            raw_descriptions: Ordered sequence of raw descriptions.

        Returns:
            Ordered sequence of ClassificationResult instances matching input sequence.

        Raises:
            ClassificationException: If batch classification fails.
        """
        ...
