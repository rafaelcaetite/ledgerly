"""Unit tests for SQLite analytics: spending by category and recurring expense detection."""

from datetime import datetime, timezone
from decimal import Decimal
import time
import pytest

from src.adapters.persistence.sqlite_repository import SqliteTransactionRepository
from src.domain.entities import (
    CleanMerchant,
    EnrichedTransaction,
    RawTransaction,
    RecurringExpense,
    SpendCategory,
    TransactionType,
)
from src.domain.exceptions import RepositoryException


@pytest.fixture
def repo() -> SqliteTransactionRepository:
    """In-memory SQLite repository fixture."""
    return SqliteTransactionRepository(":memory:")


def _make_tx(
    posted_at: datetime,
    amount: Decimal,
    category: SpendCategory,
    merchant_name: str,
    tx_type: TransactionType = TransactionType.DEBIT,
    source_account: str = "acc_test",
    raw_desc: str = "TX DESC",
) -> EnrichedTransaction:
    """Helper to create an EnrichedTransaction with consistent defaults."""
    raw = RawTransaction.create(
        source_account=source_account,
        posted_at=posted_at,
        amount=amount,
        type=tx_type,
        raw_description=raw_desc,
    )
    merchant = CleanMerchant(
        name=merchant_name,
        category=category,
        confidence=0.9,
    )
    return EnrichedTransaction(
        raw=raw,
        merchant=merchant,
        category=category,
        processed_at=posted_at,
    )


# ==============================================================================
# 1. Tests for get_spending_by_category
# ==============================================================================


def test_spending_by_category_empty_db(repo: SqliteTransactionRepository) -> None:
    """Querying an empty database returns an empty dictionary."""
    spending = repo.get_spending_by_category(month=10, year=2023)
    assert spending == {}


def test_spending_by_category_month_without_expenses(repo: SqliteTransactionRepository) -> None:
    """Querying a month with no expenses returns an empty dictionary."""
    tx = _make_tx(
        posted_at=datetime(2023, 10, 15, 12, 0, 0, tzinfo=timezone.utc),
        amount=Decimal("150.00"),
        category=SpendCategory.FOOD_AND_DINING,
        merchant_name="Supermarket",
    )
    repo.save(tx)

    # Query September (empty) and November (empty)
    assert repo.get_spending_by_category(month=9, year=2023) == {}
    assert repo.get_spending_by_category(month=11, year=2023) == {}


def test_spending_by_category_exact_decimal_arithmetic(repo: SqliteTransactionRepository) -> None:
    """Decimal values are summed with exact financial precision without float errors."""
    # 0.10 + 0.20 would equal 0.30000000000000004 in IEEE-754 float
    tx1 = _make_tx(
        posted_at=datetime(2023, 10, 1, 10, 0, 0, tzinfo=timezone.utc),
        amount=Decimal("0.10"),
        category=SpendCategory.UTILITIES,
        merchant_name="Utility Co",
    )
    tx2 = _make_tx(
        posted_at=datetime(2023, 10, 2, 10, 0, 0, tzinfo=timezone.utc),
        amount=Decimal("0.20"),
        category=SpendCategory.UTILITIES,
        merchant_name="Utility Co",
    )
    repo.save_batch([tx1, tx2])

    spending = repo.get_spending_by_category(month=10, year=2023)
    assert spending[SpendCategory.UTILITIES] == Decimal("0.30")
    assert isinstance(spending[SpendCategory.UTILITIES], Decimal)


def test_spending_by_category_multiple_categories(repo: SqliteTransactionRepository) -> None:
    """Multiple categories are aggregated properly for the specified month."""
    txs = [
        _make_tx(
            posted_at=datetime(2023, 10, 5, 8, 0, tzinfo=timezone.utc),
            amount=Decimal("25.50"),
            category=SpendCategory.FOOD_AND_DINING,
            merchant_name="Bakery",
        ),
        _make_tx(
            posted_at=datetime(2023, 10, 10, 12, 0, tzinfo=timezone.utc),
            amount=Decimal("74.50"),
            category=SpendCategory.FOOD_AND_DINING,
            merchant_name="Restaurant",
        ),
        _make_tx(
            posted_at=datetime(2023, 10, 12, 15, 0, tzinfo=timezone.utc),
            amount=Decimal("35.00"),
            category=SpendCategory.TRANSPORTATION,
            merchant_name="Uber",
        ),
        _make_tx(
            posted_at=datetime(2023, 10, 20, 9, 0, tzinfo=timezone.utc),
            amount=Decimal("1200.00"),
            category=SpendCategory.HOUSING,
            merchant_name="Rent Co",
        ),
    ]
    repo.save_batch(txs)

    spending = repo.get_spending_by_category(month=10, year=2023)
    assert len(spending) == 3
    assert spending[SpendCategory.FOOD_AND_DINING] == Decimal("100.00")
    assert spending[SpendCategory.TRANSPORTATION] == Decimal("35.00")
    assert spending[SpendCategory.HOUSING] == Decimal("1200.00")


def test_spending_by_category_boundary_utc_timestamps(repo: SqliteTransactionRepository) -> None:
    """Transactions on exact month boundaries (first and last microsecond) are included."""
    first_sec = _make_tx(
        posted_at=datetime(2023, 10, 1, 0, 0, 0, 0, tzinfo=timezone.utc),
        amount=Decimal("10.00"),
        category=SpendCategory.SERVICES,
        merchant_name="Midnight Service",
    )
    last_sec = _make_tx(
        posted_at=datetime(2023, 10, 31, 23, 59, 59, 999999, tzinfo=timezone.utc),
        amount=Decimal("20.00"),
        category=SpendCategory.SERVICES,
        merchant_name="EndOfMonth Service",
    )
    before_month = _make_tx(
        posted_at=datetime(2023, 9, 30, 23, 59, 59, 999999, tzinfo=timezone.utc),
        amount=Decimal("99.00"),
        category=SpendCategory.SERVICES,
        merchant_name="September Service",
    )
    after_month = _make_tx(
        posted_at=datetime(2023, 11, 1, 0, 0, 0, 0, tzinfo=timezone.utc),
        amount=Decimal("88.00"),
        category=SpendCategory.SERVICES,
        merchant_name="November Service",
    )
    repo.save_batch([first_sec, last_sec, before_month, after_month])

    spending = repo.get_spending_by_category(month=10, year=2023)
    assert spending[SpendCategory.SERVICES] == Decimal("30.00")


def test_spending_by_category_december_cross_year_boundary(repo: SqliteTransactionRepository) -> None:
    """December transactions correctly boundary against January of next year."""
    dec_tx = _make_tx(
        posted_at=datetime(2023, 12, 31, 22, 0, tzinfo=timezone.utc),
        amount=Decimal("50.00"),
        category=SpendCategory.ENTERTAINMENT,
        merchant_name="Cinema",
    )
    jan_tx = _make_tx(
        posted_at=datetime(2024, 1, 1, 1, 0, tzinfo=timezone.utc),
        amount=Decimal("75.00"),
        category=SpendCategory.ENTERTAINMENT,
        merchant_name="New Year Event",
    )
    repo.save_batch([dec_tx, jan_tx])

    spending_dec = repo.get_spending_by_category(month=12, year=2023)
    assert spending_dec[SpendCategory.ENTERTAINMENT] == Decimal("50.00")

    spending_jan = repo.get_spending_by_category(month=1, year=2024)
    assert spending_jan[SpendCategory.ENTERTAINMENT] == Decimal("75.00")


def test_spending_by_category_excludes_credits(repo: SqliteTransactionRepository) -> None:
    """Credit transactions (e.g. salary, refunds) are excluded from spending aggregations."""
    debit_tx = _make_tx(
        posted_at=datetime(2023, 10, 5, 10, 0, tzinfo=timezone.utc),
        amount=Decimal("150.00"),
        category=SpendCategory.SHOPPING,
        merchant_name="Clothes Store",
        tx_type=TransactionType.DEBIT,
    )
    credit_tx = _make_tx(
        posted_at=datetime(2023, 10, 6, 10, 0, tzinfo=timezone.utc),
        amount=Decimal("5000.00"),
        category=SpendCategory.INCOME,
        merchant_name="Employer",
        tx_type=TransactionType.CREDIT,
    )
    repo.save_batch([debit_tx, credit_tx])

    spending = repo.get_spending_by_category(month=10, year=2023)
    assert spending.get(SpendCategory.INCOME) is None
    assert spending[SpendCategory.SHOPPING] == Decimal("150.00")


def test_spending_by_category_invalid_parameters(repo: SqliteTransactionRepository) -> None:
    """Invalid month or year raises ValueError."""
    with pytest.raises(ValueError, match="Month must be between 1 and 12"):
        repo.get_spending_by_category(month=0, year=2023)

    with pytest.raises(ValueError, match="Month must be between 1 and 12"):
        repo.get_spending_by_category(month=13, year=2023)

    with pytest.raises(ValueError, match="Year must be positive"):
        repo.get_spending_by_category(month=10, year=-1)


def test_spending_by_category_db_error_raises_repository_exception(repo: SqliteTransactionRepository) -> None:
    """Database query failure raises RepositoryException."""
    with repo.get_connection() as conn:
        conn.execute("DROP TABLE transactions")
        conn.commit()

    with pytest.raises(RepositoryException):
        repo.get_spending_by_category(month=10, year=2023)


# ==============================================================================
# 2. Tests for get_recurring_expenses
# ==============================================================================


def test_recurring_expenses_empty_db(repo: SqliteTransactionRepository) -> None:
    """Empty database returns empty sequence."""
    recurring = repo.get_recurring_expenses()
    assert list(recurring) == []


def test_recurring_expenses_detects_regular_subscription(repo: SqliteTransactionRepository) -> None:
    """Detects monthly subscription with identical amounts and ~30 days intervals."""
    txs = [
        _make_tx(
            posted_at=datetime(2023, 1, 10, 10, 0, tzinfo=timezone.utc),
            amount=Decimal("55.90"),
            category=SpendCategory.ENTERTAINMENT,
            merchant_name="Netflix",
        ),
        _make_tx(
            posted_at=datetime(2023, 2, 10, 10, 0, tzinfo=timezone.utc),
            amount=Decimal("55.90"),
            category=SpendCategory.ENTERTAINMENT,
            merchant_name="Netflix",
        ),
        _make_tx(
            posted_at=datetime(2023, 3, 10, 10, 0, tzinfo=timezone.utc),
            amount=Decimal("55.90"),
            category=SpendCategory.ENTERTAINMENT,
            merchant_name="Netflix",
        ),
    ]
    repo.save_batch(txs)

    recurring = repo.get_recurring_expenses()
    assert len(recurring) == 1
    rec = recurring[0]
    assert isinstance(rec, RecurringExpense)
    assert rec.merchant_name == "Netflix"
    assert rec.category == SpendCategory.ENTERTAINMENT
    assert rec.average_amount == Decimal("55.90")
    assert rec.occurrences == 3
    assert 28.0 <= rec.average_interval_days <= 32.0
    assert 0.8 <= rec.confidence <= 1.0


def test_recurring_expenses_tolerates_amount_variation_up_to_5_pct(repo: SqliteTransactionRepository) -> None:
    """Detects expenses with minor price variations within ±5% tolerance."""
    # Base: 100.00. 104.00 is +4%, 97.00 is -3%
    txs = [
        _make_tx(
            posted_at=datetime(2023, 1, 5, tzinfo=timezone.utc),
            amount=Decimal("100.00"),
            category=SpendCategory.UTILITIES,
            merchant_name="Enel",
        ),
        _make_tx(
            posted_at=datetime(2023, 2, 5, tzinfo=timezone.utc),
            amount=Decimal("104.00"),
            category=SpendCategory.UTILITIES,
            merchant_name="Enel",
        ),
        _make_tx(
            posted_at=datetime(2023, 3, 7, tzinfo=timezone.utc),
            amount=Decimal("97.00"),
            category=SpendCategory.UTILITIES,
            merchant_name="Enel",
        ),
    ]
    repo.save_batch(txs)

    recurring = repo.get_recurring_expenses(amount_tolerance_pct=0.05)
    assert len(recurring) == 1
    rec = recurring[0]
    assert rec.merchant_name == "Enel"
    assert rec.occurrences == 3
    # Average: (100 + 104 + 97) / 3 = 100.33
    assert rec.average_amount == Decimal("100.33")


def test_recurring_expenses_discards_amount_variation_exceeding_tolerance(
    repo: SqliteTransactionRepository,
) -> None:
    """Discards repeated purchases where amount variation exceeds amount_tolerance_pct."""
    # 100.00 -> 110.00 (+10% > 5%)
    txs = [
        _make_tx(
            posted_at=datetime(2023, 1, 5, tzinfo=timezone.utc),
            amount=Decimal("100.00"),
            category=SpendCategory.SHOPPING,
            merchant_name="Variable Store",
        ),
        _make_tx(
            posted_at=datetime(2023, 2, 5, tzinfo=timezone.utc),
            amount=Decimal("110.00"),
            category=SpendCategory.SHOPPING,
            merchant_name="Variable Store",
        ),
    ]
    repo.save_batch(txs)

    recurring = repo.get_recurring_expenses(amount_tolerance_pct=0.05)
    assert len(recurring) == 0


def test_recurring_expenses_discards_isolated_transaction(repo: SqliteTransactionRepository) -> None:
    """Discards single isolated transactions where occurrences < min_occurrences."""
    tx = _make_tx(
        posted_at=datetime(2023, 1, 5, tzinfo=timezone.utc),
        amount=Decimal("50.00"),
        category=SpendCategory.SERVICES,
        merchant_name="One-Time Service",
    )
    repo.save(tx)

    recurring = repo.get_recurring_expenses(min_occurrences=2)
    assert len(recurring) == 0


def test_recurring_expenses_discards_non_monthly_intervals(repo: SqliteTransactionRepository) -> None:
    """Discards daily, weekly, or bi-monthly transactions outside the 25-35 day window."""
    # Weekly purchases (7 days interval)
    weekly_txs = [
        _make_tx(
            posted_at=datetime(2023, 1, 1, tzinfo=timezone.utc),
            amount=Decimal("50.00"),
            category=SpendCategory.FOOD_AND_DINING,
            merchant_name="Weekly Groceries",
        ),
        _make_tx(
            posted_at=datetime(2023, 1, 8, tzinfo=timezone.utc),
            amount=Decimal("50.00"),
            category=SpendCategory.FOOD_AND_DINING,
            merchant_name="Weekly Groceries",
        ),
        _make_tx(
            posted_at=datetime(2023, 1, 15, tzinfo=timezone.utc),
            amount=Decimal("50.00"),
            category=SpendCategory.FOOD_AND_DINING,
            merchant_name="Weekly Groceries",
        ),
    ]
    # Bi-monthly purchases (60 days interval)
    bimonthly_txs = [
        _make_tx(
            posted_at=datetime(2023, 1, 1, tzinfo=timezone.utc),
            amount=Decimal("80.00"),
            category=SpendCategory.HEALTH,
            merchant_name="Dentist",
        ),
        _make_tx(
            posted_at=datetime(2023, 3, 2, tzinfo=timezone.utc),
            amount=Decimal("80.00"),
            category=SpendCategory.HEALTH,
            merchant_name="Dentist",
        ),
    ]
    repo.save_batch(weekly_txs + bimonthly_txs)

    recurring = repo.get_recurring_expenses()
    assert len(recurring) == 0


def test_recurring_expenses_interval_boundary_tolerance(repo: SqliteTransactionRepository) -> None:
    """Interval window boundaries: 25 days (accepted), 35 days (accepted), 24 days (rejected)."""
    # Exactly 25 days
    tx_25d_1 = _make_tx(
        posted_at=datetime(2023, 1, 1, tzinfo=timezone.utc),
        amount=Decimal("30.00"),
        category=SpendCategory.SERVICES,
        merchant_name="Gym 25d",
    )
    tx_25d_2 = _make_tx(
        posted_at=datetime(2023, 1, 26, tzinfo=timezone.utc),
        amount=Decimal("30.00"),
        category=SpendCategory.SERVICES,
        merchant_name="Gym 25d",
    )

    # Exactly 35 days
    tx_35d_1 = _make_tx(
        posted_at=datetime(2023, 1, 1, tzinfo=timezone.utc),
        amount=Decimal("40.00"),
        category=SpendCategory.SERVICES,
        merchant_name="Gym 35d",
    )
    tx_35d_2 = _make_tx(
        posted_at=datetime(2023, 2, 5, tzinfo=timezone.utc),
        amount=Decimal("40.00"),
        category=SpendCategory.SERVICES,
        merchant_name="Gym 35d",
    )

    # 24 days (too short for 5-day tolerance)
    tx_24d_1 = _make_tx(
        posted_at=datetime(2023, 1, 1, tzinfo=timezone.utc),
        amount=Decimal("50.00"),
        category=SpendCategory.SERVICES,
        merchant_name="Gym 24d",
    )
    tx_24d_2 = _make_tx(
        posted_at=datetime(2023, 1, 25, tzinfo=timezone.utc),
        amount=Decimal("50.00"),
        category=SpendCategory.SERVICES,
        merchant_name="Gym 24d",
    )

    repo.save_batch([tx_25d_1, tx_25d_2, tx_35d_1, tx_35d_2, tx_24d_1, tx_24d_2])

    recurring = repo.get_recurring_expenses(interval_tolerance_days=5)
    names = {r.merchant_name for r in recurring}
    assert "Gym 25d" in names
    assert "Gym 35d" in names
    assert "Gym 24d" not in names


def test_recurring_expenses_custom_tolerances(repo: SqliteTransactionRepository) -> None:
    """Custom interval_tolerance_days and amount_tolerance_pct are respected."""
    # Interval is 27 days (30 - 3). If interval_tolerance_days=2, window is [28, 32] -> rejected.
    # Amount diff is 2%. If amount_tolerance_pct=0.01 (1%) -> rejected.
    tx1 = _make_tx(
        posted_at=datetime(2023, 1, 1, tzinfo=timezone.utc),
        amount=Decimal("100.00"),
        category=SpendCategory.SERVICES,
        merchant_name="Custom Tolerances",
    )
    tx2 = _make_tx(
        posted_at=datetime(2023, 1, 28, tzinfo=timezone.utc),  # 27 days
        amount=Decimal("102.00"),  # 2% diff
        category=SpendCategory.SERVICES,
        merchant_name="Custom Tolerances",
    )
    repo.save_batch([tx1, tx2])

    # Strict interval tolerance (2 days) -> rejected
    assert len(repo.get_recurring_expenses(interval_tolerance_days=2)) == 0

    # Strict amount tolerance (1%) -> rejected
    assert len(repo.get_recurring_expenses(interval_tolerance_days=5, amount_tolerance_pct=0.01)) == 0

    # Relaxed tolerances -> accepted
    res = repo.get_recurring_expenses(interval_tolerance_days=5, amount_tolerance_pct=0.03)
    assert len(res) == 1
    assert res[0].merchant_name == "Custom Tolerances"


def test_recurring_expenses_noise_resilience(repo: SqliteTransactionRepository) -> None:
    """Interspersed sporadic purchases at the same merchant do not disrupt recurring detection."""
    txs = [
        _make_tx(
            posted_at=datetime(2023, 1, 5, tzinfo=timezone.utc),
            amount=Decimal("19.90"),
            category=SpendCategory.ENTERTAINMENT,
            merchant_name="Amazon",
        ),
        # Sporadic purchase 10 days later with divergent amount
        _make_tx(
            posted_at=datetime(2023, 1, 15, tzinfo=timezone.utc),
            amount=Decimal("159.90"),
            category=SpendCategory.SHOPPING,
            merchant_name="Amazon",
        ),
        _make_tx(
            posted_at=datetime(2023, 2, 5, tzinfo=timezone.utc),
            amount=Decimal("19.90"),
            category=SpendCategory.ENTERTAINMENT,
            merchant_name="Amazon",
        ),
        _make_tx(
            posted_at=datetime(2023, 3, 5, tzinfo=timezone.utc),
            amount=Decimal("19.90"),
            category=SpendCategory.ENTERTAINMENT,
            merchant_name="Amazon",
        ),
    ]
    repo.save_batch(txs)

    recurring = repo.get_recurring_expenses()
    assert len(recurring) == 1
    rec = recurring[0]
    assert rec.merchant_name == "Amazon"
    assert rec.average_amount == Decimal("19.90")
    assert rec.occurrences == 3


def test_recurring_expenses_multiple_merchants(repo: SqliteTransactionRepository) -> None:
    """Correctly separates multiple merchants and detects only the recurring ones."""
    # Merchant 1: Recurring (Spotify)
    spotify_txs = [
        _make_tx(
            posted_at=datetime(2023, 1, 15, tzinfo=timezone.utc),
            amount=Decimal("21.90"),
            category=SpendCategory.ENTERTAINMENT,
            merchant_name="Spotify",
        ),
        _make_tx(
            posted_at=datetime(2023, 2, 15, tzinfo=timezone.utc),
            amount=Decimal("21.90"),
            category=SpendCategory.ENTERTAINMENT,
            merchant_name="Spotify",
        ),
    ]
    # Merchant 2: Recurring (Gym)
    gym_txs = [
        _make_tx(
            posted_at=datetime(2023, 1, 1, tzinfo=timezone.utc),
            amount=Decimal("110.00"),
            category=SpendCategory.HEALTH,
            merchant_name="Smart Fit",
        ),
        _make_tx(
            posted_at=datetime(2023, 2, 1, tzinfo=timezone.utc),
            amount=Decimal("110.00"),
            category=SpendCategory.HEALTH,
            merchant_name="Smart Fit",
        ),
    ]
    # Merchant 3: Irregular (Uber)
    uber_txs = [
        _make_tx(
            posted_at=datetime(2023, 1, 2, tzinfo=timezone.utc),
            amount=Decimal("22.50"),
            category=SpendCategory.TRANSPORTATION,
            merchant_name="Uber",
        ),
        _make_tx(
            posted_at=datetime(2023, 1, 3, tzinfo=timezone.utc),
            amount=Decimal("45.00"),
            category=SpendCategory.TRANSPORTATION,
            merchant_name="Uber",
        ),
    ]
    repo.save_batch(spotify_txs + gym_txs + uber_txs)

    recurring = repo.get_recurring_expenses()
    assert len(recurring) == 2
    merchant_names = {r.merchant_name for r in recurring}
    assert merchant_names == {"Spotify", "Smart Fit"}


def test_recurring_expenses_db_error_raises_repository_exception(repo: SqliteTransactionRepository) -> None:
    """Database query failure raises RepositoryException."""
    with repo.get_connection() as conn:
        conn.execute("DROP TABLE transactions")
        conn.commit()

    with pytest.raises(RepositoryException):
        repo.get_recurring_expenses()


# ==============================================================================
# 3. Performance Test (< 15ms over 2,000 transactions)
# ==============================================================================


def test_performance_sla_under_15ms_with_2000_transactions(repo: SqliteTransactionRepository) -> None:
    """All analytical queries execute strictly under 15ms over 2,000 transactions in SQLite."""
    # Generate 2,000 transactions distributed across 20 merchants over 6 months
    batch: list[EnrichedTransaction] = []
    base_date = datetime(2023, 1, 1, 10, 0, 0, tzinfo=timezone.utc)

    # 10 recurring merchants (e.g. Sub_0 .. Sub_9)
    for m_idx in range(10):
        for month in range(1, 7):
            dt = datetime(2023, month, 5 + (m_idx % 20), 10, 0, tzinfo=timezone.utc)
            batch.append(
                _make_tx(
                    posted_at=dt,
                    amount=Decimal("49.90"),
                    category=SpendCategory.SERVICES,
                    merchant_name=f"RecurringVendor_{m_idx}",
                )
            )

    # Fill remaining transactions up to 2,000 with irregular transactions
    needed = 2000 - len(batch)
    for i in range(needed):
        # Vary days, categories, amounts
        day = (i % 28) + 1
        month = (i % 6) + 1
        dt = datetime(2023, month, day, 14, (i % 60), tzinfo=timezone.utc)
        batch.append(
            _make_tx(
                posted_at=dt,
                amount=Decimal(f"{(i % 200) + 10}.50"),
                category=list(SpendCategory)[i % len(SpendCategory)],
                merchant_name=f"IrregularMerchant_{i % 50}",
            )
        )

    # Persist the 2,000 transactions
    inserted = repo.save_batch(batch)
    assert inserted == 2000

    import gc
    import sys

    gc.collect()
    tracer = sys.gettrace()
    gc_was_enabled = gc.isenabled()
    try:
        # Pause GC and tracing hooks so the timer measures pure production latency
        gc.disable()
        sys.settrace(None)

        # 1. Benchmark get_spending_by_category (< 15ms)
        start = time.perf_counter()
        spending = repo.get_spending_by_category(month=3, year=2023)
        duration_spending_ms = (time.perf_counter() - start) * 1000.0

        assert isinstance(spending, dict)
        assert len(spending) > 0
        assert duration_spending_ms < 15.0, f"get_spending_by_category took {duration_spending_ms:.2f}ms (SLA: < 15ms)"

        # 2. Benchmark get_recurring_expenses (< 15ms)
        start = time.perf_counter()
        recurring = repo.get_recurring_expenses()
        duration_recurring_ms = (time.perf_counter() - start) * 1000.0

        assert len(recurring) >= 10
        assert duration_recurring_ms < 15.0, f"get_recurring_expenses took {duration_recurring_ms:.2f}ms (SLA: < 15ms)"
    finally:
        sys.settrace(tracer)
        if gc_was_enabled:
            gc.enable()
