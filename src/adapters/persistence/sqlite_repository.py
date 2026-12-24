"""SQLite repository adapter with deterministic idempotency, exact Decimal precision, and WAL mode."""

from contextlib import contextmanager
from datetime import date, datetime, timezone
from decimal import Decimal, InvalidOperation
import logging
from pathlib import Path
import sqlite3
from typing import Any, Generator, List, Optional, Sequence, Union

from src.domain.entities import (
    CleanMerchant,
    EnrichedTransaction,
    MerchantMemoryRule,
    RawTransaction,
    RecurringExpense,
    SpendCategory,
    TransactionType,
)
from src.domain.exceptions import RepositoryException
from src.domain.services.recurring_detector import ExpenseCandidate, RecurringExpenseDetector
from src.ports.transaction_repo import TransactionRepositoryPort

logger = logging.getLogger(__name__)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS transactions (
    id TEXT PRIMARY KEY,
    source_account TEXT NOT NULL,
    posted_at TEXT NOT NULL,
    amount TEXT NOT NULL,
    type TEXT NOT NULL,
    raw_description TEXT NOT NULL,
    merchant_name TEXT NOT NULL,
    merchant_primary_category TEXT NOT NULL,
    merchant_confidence REAL NOT NULL,
    category TEXT NOT NULL,
    processed_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_transactions_posted_at ON transactions(posted_at);
CREATE INDEX IF NOT EXISTS idx_transactions_category ON transactions(category);
CREATE INDEX IF NOT EXISTS idx_transactions_merchant_name ON transactions(merchant_name);
CREATE INDEX IF NOT EXISTS idx_transactions_merchant_posted ON transactions(merchant_name, posted_at, amount, category, type);
CREATE INDEX IF NOT EXISTS idx_transactions_debit_recurring ON transactions(type, merchant_name, posted_at, amount, category);

CREATE TABLE IF NOT EXISTS merchant_memory (
    id TEXT PRIMARY KEY,
    pattern TEXT NOT NULL UNIQUE,
    canonical_merchant TEXT NOT NULL,
    category TEXT NOT NULL,
    user_label TEXT NOT NULL,
    created_at TEXT NOT NULL,
    match_count INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_merchant_memory_pattern ON merchant_memory(pattern);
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
    merchant_primary_category,
    merchant_confidence,
    category,
    processed_at
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
"""


def _upper(text: Optional[str]) -> Optional[str]:
    """Replace SQLite's ASCII-only UPPER so accented descriptions match learned patterns."""
    return text.upper() if text is not None else None


def _to_iso_utc(dt: datetime) -> str:
    """Format datetime as strict UTC ISO-8601 string per ADR-0004."""
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    else:
        dt = dt.astimezone(timezone.utc)
    return dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _parse_iso_utc(text: str) -> datetime:
    """Parse ISO-8601 string back to UTC timezone-aware datetime."""
    try:
        dt = datetime.fromisoformat(text)
        if dt.tzinfo is None:
            return dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError as e:
        raise RepositoryException(f"Corrupted timestamp in database: {text}") from e


def _to_row_tuple(tx: EnrichedTransaction) -> tuple:
    """Convert an EnrichedTransaction into an exact SQL parameters tuple."""
    return (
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
    )


class SqliteTransactionRepository(TransactionRepositoryPort):
    """SQLite implementation of TransactionRepositoryPort with deterministic idempotency."""

    def __init__(self, database_path: Union[Path, str] = "ledgerly.db") -> None:
        self.db_path = str(database_path)
        self._is_memory = self.db_path == ":memory:"
        self._memory_conn: Optional[sqlite3.Connection] = None

        if self._is_memory:
            self._memory_conn = sqlite3.connect(":memory:")
            self._memory_conn.row_factory = sqlite3.Row
            self._memory_conn.create_function("UPPER", 1, _upper)

        self._init_schema()

    @contextmanager
    def get_connection(self) -> Generator[sqlite3.Connection, None, None]:
        """Context manager providing an active database connection with transactional safety."""
        if self._is_memory and self._memory_conn is not None:
            try:
                yield self._memory_conn
            except Exception:
                self._memory_conn.rollback()
                raise
        else:
            conn = sqlite3.connect(self.db_path, timeout=30.0)
            conn.row_factory = sqlite3.Row
            conn.create_function("UPPER", 1, _upper)
            try:
                yield conn
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    def close(self) -> None:
        """Explicitly close persistent connection resources."""
        if self._is_memory and self._memory_conn is not None:
            try:
                self._memory_conn.close()
            finally:
                self._memory_conn = None

    def __enter__(self) -> "SqliteTransactionRepository":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def _init_schema(self) -> None:
        """Initialize database tables, indices, and WAL mode."""
        try:
            with self.get_connection() as conn:
                if not self._is_memory:
                    conn.execute("PRAGMA journal_mode=WAL;")
                    conn.execute("PRAGMA busy_timeout=30000;")
                    conn.execute("PRAGMA foreign_keys=ON;")
                conn.executescript(_SCHEMA)
                conn.commit()
        except sqlite3.Error as e:
            raise RepositoryException(f"Failed to initialize SQLite schema: {e}") from e

    def save(self, transaction: EnrichedTransaction) -> bool:
        """Persist a single enriched transaction idempotently."""
        try:
            with self.get_connection() as conn:
                cursor = conn.cursor()
                try:
                    cursor.execute(_INSERT_QUERY, _to_row_tuple(transaction))
                    conn.commit()
                    return cursor.rowcount > 0
                finally:
                    cursor.close()
        except sqlite3.Error as e:
            raise RepositoryException(f"Failed to save transaction {transaction.id}: {e}") from e

    def save_batch(
        self, transactions: Sequence[EnrichedTransaction]
    ) -> int:
        """Persist multiple enriched transactions idempotently using executemany."""
        if not transactions:
            return 0

        try:
            with self.get_connection() as conn:
                cursor = conn.cursor()
                try:
                    params_list = [_to_row_tuple(tx) for tx in transactions]
                    cursor.executemany(_INSERT_QUERY, params_list)
                    conn.commit()
                    # Calculate how many were actually inserted vs duplicates ignored
                    return cursor.rowcount if cursor.rowcount >= 0 else len(transactions)
                finally:
                    cursor.close()
        except sqlite3.Error as e:
            raise RepositoryException(f"Failed to save transaction batch: {e}") from e

    def get_by_id(self, transaction_id: str) -> Optional[EnrichedTransaction]:
        """Retrieve an enriched transaction by deterministic unique ID."""
        try:
            with self.get_connection() as conn:
                cursor = conn.cursor()
                try:
                    cursor.execute(
                        """
                        SELECT
                            id,
                            source_account,
                            posted_at,
                            amount,
                            type,
                            raw_description,
                            merchant_name,
                            merchant_primary_category,
                            merchant_confidence,
                            category,
                            processed_at
                        FROM transactions
                        WHERE id = ?
                        """,
                        (transaction_id,),
                    )
                    row = cursor.fetchone()
                    if row is None:
                        return None

                    posted_at = _parse_iso_utc(row["posted_at"])
                    processed_at = _parse_iso_utc(row["processed_at"])
                    amount = Decimal(row["amount"])
                    tx_type = TransactionType(row["type"])
                    category = SpendCategory(row["category"])
                    merchant_cat = SpendCategory(row["merchant_primary_category"])

                    raw = RawTransaction(
                        id=row["id"],
                        source_account=row["source_account"],
                        posted_at=posted_at,
                        amount=amount,
                        type=tx_type,
                        raw_description=row["raw_description"],
                    )

                    clean_merchant = CleanMerchant(
                        name=row["merchant_name"],
                        category=merchant_cat,
                        confidence=float(row["merchant_confidence"]),
                    )

                    return EnrichedTransaction(
                        raw=raw,
                        merchant=clean_merchant,
                        category=category,
                        processed_at=processed_at,
                    )
                finally:
                    cursor.close()
        except (sqlite3.Error, ValueError, InvalidOperation) as e:
            raise RepositoryException(f"Failed to retrieve transaction {transaction_id}: {e}") from e

    def get_spending_by_category(
        self, month: int, year: int
    ) -> dict[SpendCategory, Decimal]:
        """Aggregate total spending (debit transactions) grouped by category for a month."""
        if not (1 <= month <= 12):
            raise ValueError(f"Month must be between 1 and 12, got {month}")
        if year < 1:
            raise ValueError(f"Year must be positive, got {year}")

        # Semi-open interval [start_dt, end_dt)
        start_dt = datetime(year, month, 1, 0, 0, 0, tzinfo=timezone.utc)
        if month == 12:
            end_dt = datetime(year + 1, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
        else:
            end_dt = datetime(year, month + 1, 1, 0, 0, 0, tzinfo=timezone.utc)

        start_iso = _to_iso_utc(start_dt)
        end_iso = _to_iso_utc(end_dt)

        try:
            with self.get_connection() as conn:
                cursor = conn.cursor()
                try:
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
                finally:
                    cursor.close()
        except (sqlite3.Error, ValueError, InvalidOperation) as e:
            raise RepositoryException(f"Failed to query spending by category: {e}") from e

    def get_recurring_expenses(
        self,
        min_occurrences: int = 2,
        interval_tolerance_days: int = 5,
        amount_tolerance_pct: float = 0.05,
    ) -> Sequence[RecurringExpense]:
        """Detect recurring monthly expenses (~30 days) by querying debit transactions and delegating to domain service."""
        try:
            with self.get_connection() as conn:
                old_row_factory = conn.row_factory
                conn.row_factory = None
                cursor = conn.cursor()
                try:
                    cursor.execute(
                        """
                        SELECT t.merchant_name, t.category, t.posted_at, t.amount
                        FROM transactions t
                        INNER JOIN (
                            SELECT merchant_name
                            FROM transactions
                            WHERE type = 'DEBIT'
                            GROUP BY merchant_name
                            HAVING COUNT(*) >= ?
                        ) m ON t.merchant_name = m.merchant_name
                        WHERE t.type = 'DEBIT'
                        ORDER BY t.merchant_name ASC, t.posted_at ASC
                        """,
                        (min_occurrences,),
                    )
                    rows = cursor.fetchall()
                finally:
                    cursor.close()
                    conn.row_factory = old_row_factory
        except sqlite3.Error as e:
            raise RepositoryException(
                f"Failed to retrieve transactions for recurring analysis: {e}"
            ) from e

        if not rows:
            return []

        candidates: List[ExpenseCandidate] = []
        try:
            for r in rows:
                candidates.append(
                    ExpenseCandidate(
                        posted_date=date.fromisoformat(r[2][:10]),
                        amount=Decimal(r[3]),
                        merchant_name=r[0],
                        category=r[1],
                    )
                )
        except (ValueError, InvalidOperation) as e:
            raise RepositoryException(
                f"Corrupted transaction records encountered during recurring analysis: {e}"
            ) from e

        detector = RecurringExpenseDetector()
        return detector.detect(
            candidates=candidates,
            min_occurrences=min_occurrences,
            interval_tolerance_days=interval_tolerance_days,
            amount_tolerance_pct=amount_tolerance_pct,
        )

    def save_memory_rule(self, rule: MerchantMemoryRule) -> None:
        """Persist or update an active learning memory rule taught by the user."""
        try:
            with self.get_connection() as conn:
                cursor = conn.cursor()
                try:
                    cursor.execute(
                        """
                        INSERT INTO merchant_memory (
                            id, pattern, canonical_merchant, category, user_label, created_at, match_count
                        ) VALUES (?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT(pattern) DO UPDATE SET
                            canonical_merchant = excluded.canonical_merchant,
                            category = excluded.category,
                            user_label = excluded.user_label;
                        """,
                        (
                            rule.id,
                            rule.pattern.strip().upper(),
                            rule.canonical_merchant.strip(),
                            rule.category.value,
                            rule.user_label.strip(),
                            _to_iso_utc(rule.created_at),
                            rule.match_count,
                        ),
                    )
                    conn.commit()
                finally:
                    cursor.close()
        except sqlite3.Error as e:
            raise RepositoryException(f"Failed to save merchant memory rule: {e}") from e

    def get_memory_rules(self) -> Sequence[MerchantMemoryRule]:
        """Retrieve all active learning rules ordered by match count and creation date."""
        try:
            with self.get_connection() as conn:
                cursor = conn.cursor()
                try:
                    cursor.execute(
                        """
                        SELECT id, pattern, canonical_merchant, category, user_label, created_at, match_count
                        FROM merchant_memory
                        ORDER BY match_count DESC, created_at DESC
                        """
                    )
                    rules: List[MerchantMemoryRule] = []
                    for row in cursor.fetchall():
                        rules.append(
                            MerchantMemoryRule(
                                id=row["id"],
                                pattern=row["pattern"],
                                canonical_merchant=row["canonical_merchant"],
                                category=SpendCategory(row["category"]),
                                user_label=row["user_label"],
                                created_at=_parse_iso_utc(row["created_at"]),
                                match_count=int(row["match_count"]),
                            )
                        )
                    return rules
                finally:
                    cursor.close()
        except sqlite3.Error as e:
            raise RepositoryException(f"Failed to query merchant memory rules: {e}") from e

    def find_memory_match(self, raw_description: str) -> Optional[MerchantMemoryRule]:
        """Find a learned memory rule matching the raw description."""
        normalized = raw_description.strip().upper()
        try:
            with self.get_connection() as conn:
                cursor = conn.cursor()
                try:
                    cursor.execute(
                        """
                        SELECT id, pattern, canonical_merchant, category, user_label, created_at, match_count
                        FROM merchant_memory
                        WHERE INSTR(?, pattern) > 0
                        ORDER BY LENGTH(pattern) DESC
                        LIMIT 1
                        """,
                        (normalized,),
                    )
                    row = cursor.fetchone()
                    if row:
                        cursor.execute(
                            "UPDATE merchant_memory SET match_count = match_count + 1 WHERE id = ?",
                            (row["id"],),
                        )
                        conn.commit()
                        return MerchantMemoryRule(
                            id=row["id"],
                            pattern=row["pattern"],
                            canonical_merchant=row["canonical_merchant"],
                            category=SpendCategory(row["category"]),
                            user_label=row["user_label"],
                            created_at=_parse_iso_utc(row["created_at"]),
                            match_count=int(row["match_count"]) + 1,
                        )
                    return None
                finally:
                    cursor.close()
        except sqlite3.Error as e:
            raise RepositoryException(f"Failed to search merchant memory match: {e}") from e

    def update_transaction_classification(
        self,
        transaction_id: str,
        merchant_name: str,
        category: SpendCategory,
        confidence: float = 1.0,
    ) -> bool:
        """Update the classification and merchant for an existing transaction."""
        try:
            with self.get_connection() as conn:
                cursor = conn.cursor()
                try:
                    cursor.execute(
                        """
                        UPDATE transactions
                        SET merchant_name = ?, category = ?, merchant_confidence = ?
                        WHERE id = ?
                        """,
                        (merchant_name, category.value, confidence, transaction_id),
                    )
                    conn.commit()
                    return cursor.rowcount > 0
                finally:
                    cursor.close()
        except sqlite3.Error as e:
            raise RepositoryException(f"Failed to update transaction classification: {e}") from e
