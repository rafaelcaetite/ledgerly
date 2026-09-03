"""Port contract for transaction persistence."""

from decimal import Decimal
from typing import Optional, Protocol, Sequence, runtime_checkable

from src.domain.entities import EnrichedTransaction, RecurringExpense, SpendCategory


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

    def get_spending_by_category(
        self, month: int, year: int
    ) -> dict[SpendCategory, Decimal]:
        """Aggregate spending per SpendCategory for a specific month and year in UTC.

        Args:
            month: Calendar month (1-12).
            year: Calendar year (positive integer).

        Returns:
            Dictionary mapping each SpendCategory to exact total Decimal spending.

        Raises:
            ValueError: If month or year is invalid.
            RepositoryException: If a database error occurs.
        """
        ...

    def get_recurring_expenses(
        self,
        min_occurrences: int = 2,
        interval_tolerance_days: int = 5,
        amount_tolerance_pct: float = 0.05,
    ) -> Sequence[RecurringExpense]:
        """Detect recurring monthly expenses and subscriptions (~30 days).

        Args:
            min_occurrences: Minimum number of occurrences required to classify as recurring.
            interval_tolerance_days: Allowed deviation in days from standard 30-day interval.
            amount_tolerance_pct: Allowed relative price variation (e.g. 0.05 for ±5%).

        Returns:
            Sequence of detected RecurringExpense entities.

        Raises:
            RepositoryException: If a database error occurs.
        """
        ...
