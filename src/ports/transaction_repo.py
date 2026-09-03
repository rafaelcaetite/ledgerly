"""Port contract for transaction persistence."""

from typing import Optional, Protocol, Sequence, runtime_checkable

from src.domain.entities import EnrichedTransaction


@runtime_checkable
class TransactionRepositoryPort(Protocol):
    """Abstract port defining repository persistence for enriched transactions."""

    def save(self, transaction: EnrichedTransaction) -> bool:
        """Persist a single enriched transaction idempotently.

        Args:
            transaction: The enriched transaction to persist.

        Returns:
            True if the transaction was newly inserted, False if it was ignored as duplicate.

        Raises:
            RepositoryException: If a database error occurs.
        """
        ...

    def save_batch(
        self, transactions: Sequence[EnrichedTransaction]
    ) -> int:
        """Persist multiple enriched transactions idempotently.

        Args:
            transactions: The enriched transactions to persist.

        Returns:
            The number of newly inserted transactions (excluding ignored duplicates).

        Raises:
            RepositoryException: If a database error occurs.
        """
        ...

    def get_by_id(self, transaction_id: str) -> Optional[EnrichedTransaction]:
        """Retrieve an enriched transaction by its deterministic unique identifier.

        Args:
            transaction_id: Hexadecimal SHA-256 transaction identifier.

        Returns:
            The EnrichedTransaction if found, otherwise None.

        Raises:
            RepositoryException: If a database error occurs.
        """
        ...
