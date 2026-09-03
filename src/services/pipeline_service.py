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

        from src.domain.entities import CleanMerchant, ClassificationResult

        classifications: list[ClassificationResult] = [None] * len(raw_transactions)  # type: ignore
        unmatched_indices: list[int] = []
        unmatched_descriptions: list[str] = []

        for idx, tx in enumerate(raw_transactions):
            memory_rule = None
            if hasattr(self.repository, "find_memory_match"):
                memory_rule = self.repository.find_memory_match(tx.raw_description)

            if memory_rule is not None:
                clean_merchant = CleanMerchant(
                    name=memory_rule.canonical_merchant,
                    category=memory_rule.category,
                    confidence=1.0,
                )
                classifications[idx] = ClassificationResult(
                    merchant=clean_merchant,
                    category=memory_rule.category,
                )
            else:
                unmatched_indices.append(idx)
                unmatched_descriptions.append(tx.raw_description)

        if unmatched_descriptions:
            unmatched_results = self.classifier.classify_batch(unmatched_descriptions)
            if len(unmatched_results) != len(unmatched_descriptions):
                from src.domain.exceptions import ClassificationException

                raise ClassificationException(
                    f"Classification result count mismatch: expected {len(unmatched_descriptions)} items, "
                    f"got {len(unmatched_results)}."
                )
            for idx, res in zip(unmatched_indices, unmatched_results):
                classifications[idx] = res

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
