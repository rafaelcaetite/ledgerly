"""Pipeline orchestration service executing the end-to-end transaction pipeline."""

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence, TextIO, Union

from src.domain.entities import EnrichedTransaction
from src.ports.merchant_classifier import MerchantClassifierPort
from src.ports.transaction_repo import TransactionRepositoryPort
from src.ports.transaction_source import TransactionSourcePort


@dataclass(frozen=True)
class PipelineResult:
    """Summary of pipeline execution."""

    total_read: int
    total_persisted: int
    total_duplicates: int
    transactions: Sequence[EnrichedTransaction]


class PipelineService:
    """Orchestrates statement ingestion, semantic classification, and persistent storage."""

    def __init__(
        self,
        source: TransactionSourcePort,
        classifier: MerchantClassifierPort,
        repository: TransactionRepositoryPort,
    ) -> None:
        self.source = source
        self.classifier = classifier
        self.repository = repository

    def run(
        self,
        source: Union[Path, TextIO, str],
        source_account: str,
    ) -> PipelineResult:
        """Execute end-to-end processing for a given source and account.

        Args:
            source: Path, stream, or content of statement.
            source_account: Financial account identifier.

        Returns:
            PipelineResult containing summary counts and enriched transaction objects.
        """
        raw_transactions = self.source.load_transactions(source, source_account)
        if not raw_transactions:
            return PipelineResult(
                total_read=0,
                total_persisted=0,
                total_duplicates=0,
                transactions=[],
            )

        descriptions = [tx.raw_description for tx in raw_transactions]
        classifications = self.classifier.classify_batch(descriptions)

        if len(classifications) != len(raw_transactions):
            from src.domain.exceptions import ClassificationException

            raise ClassificationException(
                f"Classification result count mismatch: expected {len(raw_transactions)} items, "
                f"got {len(classifications)}."
            )

        now_utc = datetime.now(timezone.utc)
        enriched_transactions = [
            EnrichedTransaction(
                raw=raw,
                merchant=cls_res.merchant,
                category=cls_res.category,
                processed_at=now_utc,
            )
            for raw, cls_res in zip(raw_transactions, classifications)
        ]

        persisted_count = self.repository.save_batch(enriched_transactions)
        duplicates_count = len(enriched_transactions) - persisted_count

        return PipelineResult(
            total_read=len(raw_transactions),
            total_persisted=persisted_count,
            total_duplicates=duplicates_count,
            transactions=enriched_transactions,
        )
