"""SQLite repository adapter for transactional persistence."""

from collections import Counter, defaultdict
from contextlib import contextmanager
from datetime import date, datetime, timezone
from decimal import Decimal
import itertools
from pathlib import Path
import sqlite3
from typing import Generator, Optional, Sequence, Union

from src.domain.entities import (
    CleanMerchant,
    EnrichedTransaction,
    RawTransaction,
    RecurringExpense,
    SpendCategory,
    TransactionType,
)
from src.domain.exceptions import RepositoryException
from src.ports.transaction_repo import TransactionRepositoryPort

_SCHEMA = """
CREATE TABLE IF NOT EXISTS transactions (
    id TEXT PRIMARY KEY,
    source_account TEXT NOT NULL,
    posted_at TEXT NOT NULL,
    amount TEXT NOT NULL,
    type TEXT NOT NULL,
    raw_description TEXT NOT NULL,
    merchant_name TEXT NOT NULL,
    merchant_category TEXT NOT NULL,
    merchant_confidence REAL NOT NULL,
    category TEXT NOT NULL,
    processed_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_transactions_posted_at ON transactions(posted_at);
CREATE INDEX IF NOT EXISTS idx_transactions_category ON transactions(category);
CREATE INDEX IF NOT EXISTS idx_transactions_merchant_name ON transactions(merchant_name);
CREATE INDEX IF NOT EXISTS idx_transactions_merchant_posted ON transactions(merchant_name, posted_at, amount, category, type);
"""

_INSERT_QUERY = """
INSERT OR IGNORE INTO transactions (
    id,
    source_account,
    posted_at,
    amount,
    type,
    raw_description,
    merchant_name,
    merchant_category,
    merchant_confidence,
    category,
    processed_at
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
"""


def _to_iso_utc(dt: datetime) -> str:
    """Serialize datetime to ISO-8601 UTC string per ADR-0004."""
    if dt.tzinfo is None:
        utc_dt = dt.replace(tzinfo=timezone.utc)
    else:
        utc_dt = dt.astimezone(timezone.utc)
    return utc_dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _parse_iso_utc(text: str) -> datetime:
    """Parse ISO-8601 UTC string to timezone-aware datetime."""
    # Handle trailing Z
    clean_text = text.replace("Z", "+00:00")
    dt = datetime.fromisoformat(clean_text)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


class SqliteTransactionRepository(TransactionRepositoryPort):
    """SQLite implementation of TransactionRepositoryPort with deterministic idempotency."""

    def __init__(self, database_path: Union[Path, str] = "ledgerly.db") -> None:
        self.db_path = str(database_path)
        self._is_memory = self.db_path == ":memory:"
        self._memory_conn: Optional[sqlite3.Connection] = None

        if self._is_memory:
            self._memory_conn = sqlite3.connect(":memory:")
            self._memory_conn.row_factory = sqlite3.Row

        self._init_schema()

    @contextmanager
    def get_connection(self) -> Generator[sqlite3.Connection, None, None]:
        """Context manager providing an active database connection."""
        if self._is_memory and self._memory_conn is not None:
            yield self._memory_conn
        else:
            conn = sqlite3.connect(self.db_path)
            conn.row_factory = sqlite3.Row
            try:
                yield conn
            finally:
                conn.close()

    def _init_schema(self) -> None:
        """Initialize database tables and indices if not already present."""
        try:
            with self.get_connection() as conn:
                conn.executescript(_SCHEMA)
                conn.commit()
        except sqlite3.Error as e:
            raise RepositoryException(f"Failed to initialize SQLite schema: {e}") from e

    def save(self, transaction: EnrichedTransaction) -> bool:
        """Persist a single enriched transaction idempotently."""
        try:
            with self.get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute(
                    _INSERT_QUERY,
                    (
                        transaction.id,
                        transaction.source_account,
                        _to_iso_utc(transaction.posted_at),
                        f"{transaction.amount.quantize(Decimal('0.01')):.2f}",
                        transaction.type.value,
                        transaction.raw_description,
                        transaction.merchant.name,
                        transaction.merchant.category.value,
                        transaction.merchant.confidence,
                        transaction.category.value,
                        _to_iso_utc(transaction.processed_at),
                    ),
                )
                conn.commit()
                return cursor.rowcount > 0
        except sqlite3.Error as e:
            raise RepositoryException(f"Failed to save transaction {transaction.id}: {e}") from e

    def save_batch(
        self, transactions: Sequence[EnrichedTransaction]
    ) -> int:
        """Persist multiple enriched transactions idempotently."""
        if not transactions:
            return 0

        inserted_count = 0
        try:
            with self.get_connection() as conn:
                cursor = conn.cursor()
                for tx in transactions:
                    cursor.execute(
                        _INSERT_QUERY,
                        (
                            tx.id,
                            tx.source_account,
                            _to_iso_utc(tx.posted_at),
                            f"{tx.amount.quantize(Decimal('0.01')):.2f}",
                            tx.type.value,
                            tx.raw_description,
                            tx.merchant.name,
                            tx.merchant.category.value,
                            tx.merchant.confidence,
                            tx.category.value,
                            _to_iso_utc(tx.processed_at),
                        ),
                    )
                    if cursor.rowcount > 0:
                        inserted_count += 1
                conn.commit()
                return inserted_count
        except sqlite3.Error as e:
            raise RepositoryException(f"Failed to save transaction batch: {e}") from e

    def get_by_id(self, transaction_id: str) -> Optional[EnrichedTransaction]:
        """Retrieve an enriched transaction by deterministic unique ID."""
        try:
            with self.get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute(
                    "SELECT * FROM transactions WHERE id = ?",
                    (transaction_id,),
                )
                row = cursor.fetchone()
                if row is None:
                    return None

                raw = RawTransaction(
                    id=row["id"],
                    source_account=row["source_account"],
                    posted_at=_parse_iso_utc(row["posted_at"]),
                    amount=Decimal(row["amount"]),
                    type=TransactionType(row["type"]),
                    raw_description=row["raw_description"],
                )

                merchant = CleanMerchant(
                    name=row["merchant_name"],
                    category=SpendCategory(row["merchant_category"]),
                    confidence=float(row["merchant_confidence"]),
                )

                return EnrichedTransaction(
                    raw=raw,
                    merchant=merchant,
                    category=SpendCategory(row["category"]),
                    processed_at=_parse_iso_utc(row["processed_at"]),
                )
        except (sqlite3.Error, ValueError) as e:
            raise RepositoryException(f"Failed to retrieve transaction {transaction_id}: {e}") from e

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
        if not (1 <= month <= 12):
            raise ValueError(f"Month must be between 1 and 12, got {month}")
        if year < 1:
            raise ValueError(f"Year must be positive, got {year}")

        start_dt = datetime(year, month, 1, 0, 0, 0, 0, tzinfo=timezone.utc)
        if month == 12:
            end_dt = datetime(year + 1, 1, 1, 0, 0, 0, 0, tzinfo=timezone.utc)
        else:
            end_dt = datetime(year, month + 1, 1, 0, 0, 0, 0, tzinfo=timezone.utc)

        start_iso = _to_iso_utc(start_dt)
        end_iso = _to_iso_utc(end_dt)

        try:
            with self.get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute(
                    """
                    SELECT category, amount
                    FROM transactions
                    WHERE posted_at >= ? AND posted_at < ? AND type = 'DEBIT'
                    """,
                    (start_iso, end_iso),
                )
                result: dict[SpendCategory, Decimal] = {}
                for row in cursor.fetchall():
                    cat = SpendCategory(row["category"])
                    amt = Decimal(row["amount"])
                    result[cat] = result.get(cat, Decimal("0.00")) + amt
                return result
        except sqlite3.Error as e:
            raise RepositoryException(f"Failed to query spending by category: {e}") from e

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
        try:
            with self.get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute(
                    """
                    SELECT merchant_name, category, posted_at, amount
                    FROM transactions
                    WHERE type = 'DEBIT'
                    ORDER BY merchant_name ASC, posted_at ASC
                    """
                )
                rows = cursor.fetchall()
        except sqlite3.Error as e:
            raise RepositoryException(
                f"Failed to retrieve transactions for recurring analysis: {e}"
            ) from e

        if not rows:
            return []

        min_interval = 30 - interval_tolerance_days
        max_interval = 30 + interval_tolerance_days

        results: list[RecurringExpense] = []

        for merchant_name, tx_group in itertools.groupby(rows, key=lambda r: r[0]):
            raw_txs = list(tx_group)
            if len(raw_txs) < min_occurrences:
                continue

            # Fast candidate check: verify if at least one pair of amounts is within amount_tolerance_pct
            amts = sorted(float(r[3]) for r in raw_txs)
            has_amount_pair = False
            for i in range(len(amts) - 1):
                if (amts[i + 1] - amts[i]) / amts[i] <= amount_tolerance_pct:
                    has_amount_pair = True
                    break
            if not has_amount_pair:
                continue

            # Parse lightweight tuples: (date, float_amount, category_str, amount_str)
            tx_list = [
                (
                    date.fromisoformat(r[2][:10]),
                    float(r[3]),
                    r[1],
                    r[3],
                )
                for r in raw_txs
            ]

            active_chains: list[list[tuple[date, float, str, str]]] = []
            completed_chains: list[list[tuple[date, float, str, str]]] = []

            for tx in tx_list:
                tx_date, tx_amt = tx[0], tx[1]
                still_active: list[list[tuple[date, float, str, str]]] = []
                extended = False

                for chain in active_chains:
                    delta_days = (tx_date - chain[-1][0]).days

                    if delta_days > max_interval:
                        if len(chain) >= min_occurrences:
                            completed_chains.append(chain)
                        continue

                    still_active.append(chain)

                    if not extended:
                        base_amt = chain[0][1]
                        if abs(tx_amt - base_amt) / base_amt <= amount_tolerance_pct:
                            if min_interval <= delta_days <= max_interval:
                                chain.append(tx)
                                extended = True

                active_chains = still_active
                if not extended and len(active_chains) < 5:
                    active_chains.append([tx])

            for chain in active_chains:
                if len(chain) >= min_occurrences:
                    completed_chains.append(chain)

            if not completed_chains:
                continue

            # Pick the longest / most representative chain for this merchant
            best_chain = max(completed_chains, key=lambda c: (len(c), c[-1][0]))

            occurrences = len(best_chain)
            exact_amounts = [Decimal(t[3]) for t in best_chain]
            total_amount = sum(exact_amounts)
            avg_amount = (total_amount / Decimal(occurrences)).quantize(Decimal("0.01"))

            intervals = [
                (best_chain[i][0] - best_chain[i - 1][0]).days
                for i in range(1, occurrences)
            ]
            avg_interval = round(sum(intervals) / len(intervals), 1)

            category_counts = Counter(SpendCategory(t[2]) for t in best_chain)
            category = category_counts.most_common(1)[0][0]

            if occurrences >= 4:
                base_conf = 0.98
            elif occurrences == 3:
                base_conf = 0.93
            else:
                base_conf = 0.88

            interval_dev = abs(avg_interval - 30.0) / 30.0
            amount_dev = float((max(exact_amounts) - min(exact_amounts)) / avg_amount) if avg_amount > 0 else 0.0

            conf = base_conf - (0.1 * interval_dev) - (0.1 * amount_dev)
            confidence = round(min(1.0, max(0.50, conf)), 2)

            results.append(
                RecurringExpense(
                    merchant_name=merchant_name,
                    category=category,
                    average_amount=avg_amount,
                    occurrences=occurrences,
                    average_interval_days=avg_interval,
                    confidence=confidence,
                )
            )

        return results
