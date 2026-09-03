"""SQLite repository adapter for transactional persistence."""

from contextlib import contextmanager
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
import sqlite3
from typing import Generator, Optional, Sequence, Union

from src.domain.entities import (
    CleanMerchant,
    EnrichedTransaction,
    RawTransaction,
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
