from datetime import datetime, timezone
from decimal import Decimal
import pytest

from src.adapters.persistence.sqlite_repository import SqliteTransactionRepository
from src.domain.entities import (
    CleanMerchant,
    EnrichedTransaction,
    MerchantMemoryRule,
    RawTransaction,
    SpendCategory,
    TransactionType,
)
from src.ports.transaction_repo import TransactionRepositoryPort


@pytest.fixture
def repo():
    return SqliteTransactionRepository(":memory:")


@pytest.fixture
def sample_transaction():
    dt = datetime(2023, 10, 1, 14, 30, 0, tzinfo=timezone.utc)
    raw = RawTransaction.create(
        source_account="nubank_123",
        posted_at=dt,
        amount=Decimal("125.75"),
        type=TransactionType.DEBIT,
        raw_description="PAG*PADARIA ESTRELA",
    )
    merchant = CleanMerchant(
        name="Padaria Estrela",
        category=SpendCategory.FOOD_AND_DINING,
        confidence=0.95,
    )
    processed_at = datetime(2023, 10, 1, 14, 35, 0, tzinfo=timezone.utc)
    return EnrichedTransaction(
        raw=raw,
        merchant=merchant,
        category=SpendCategory.FOOD_AND_DINING,
        processed_at=processed_at,
    )


def test_repo_implements_port(repo):
    assert isinstance(repo, TransactionRepositoryPort)


def test_save_and_get_by_id(repo, sample_transaction):
    inserted = repo.save(sample_transaction)
    assert inserted is True

    fetched = repo.get_by_id(sample_transaction.id)
    assert fetched is not None
    assert fetched.id == sample_transaction.id
    assert fetched.source_account == "nubank_123"
    assert fetched.amount == Decimal("125.75")
    assert isinstance(fetched.amount, Decimal)
    assert fetched.type == TransactionType.DEBIT
    assert fetched.raw_description == "PAG*PADARIA ESTRELA"
    assert fetched.merchant.name == "Padaria Estrela"
    assert fetched.merchant.category == SpendCategory.FOOD_AND_DINING
    assert fetched.merchant.confidence == 0.95
    assert fetched.category == SpendCategory.FOOD_AND_DINING
    assert fetched.posted_at == sample_transaction.posted_at
    assert fetched.processed_at == sample_transaction.processed_at


def test_idempotency_duplicate_save(repo, sample_transaction):
    inserted_first = repo.save(sample_transaction)
    assert inserted_first is True

    inserted_second = repo.save(sample_transaction)
    assert inserted_second is False


def test_save_batch_with_duplicates(repo, sample_transaction):
    dt2 = datetime(2023, 10, 2, 10, 0, 0, tzinfo=timezone.utc)
    raw2 = RawTransaction.create(
        source_account="nubank_123",
        posted_at=dt2,
        amount=Decimal("40.00"),
        type=TransactionType.DEBIT,
        raw_description="UBER TRIP",
    )
    tx2 = EnrichedTransaction(
        raw=raw2,
        merchant=CleanMerchant(name="Uber", category=SpendCategory.TRANSPORTATION, confidence=0.9),
        category=SpendCategory.TRANSPORTATION,
        processed_at=dt2,
    )

    count_first = repo.save_batch([sample_transaction, tx2])
    assert count_first == 2

    # Re-inserting the same batch must insert 0 new rows
    count_second = repo.save_batch([sample_transaction, tx2])
    assert count_second == 0


def test_get_by_id_nonexistent(repo):
    res = repo.get_by_id("non_existent_id_123")
    assert res is None


def test_monetary_precision_sqlite_storage(repo, sample_transaction):
    repo.save(sample_transaction)
    # Check directly via raw connection that amount is TEXT
    with repo.get_connection() as conn:
        row = conn.execute("SELECT amount FROM transactions WHERE id = ?", (sample_transaction.id,)).fetchone()
        assert row is not None
        assert row[0] == "125.75"
        assert isinstance(row[0], str)


def test_save_batch_empty(repo):
    count = repo.save_batch([])
    assert count == 0


def test_sqlite_error_raises_repository_exception(repo, sample_transaction):
    from src.domain.exceptions import RepositoryException

    # Drop the table to simulate database error on save
    with repo.get_connection() as conn:
        conn.execute("DROP TABLE transactions")
        conn.commit()

    with pytest.raises(RepositoryException):
        repo.save(sample_transaction)

    with pytest.raises(RepositoryException):
        repo.save_batch([sample_transaction])

    with pytest.raises(RepositoryException):
        repo.get_by_id("some_id")



def _rule(pattern: str) -> MerchantMemoryRule:
    return MerchantMemoryRule(
        id=f"rule_{pattern}",
        pattern=pattern,
        canonical_merchant="Padaria São João",
        category=SpendCategory.FOOD_AND_DINING,
        user_label="padaria",
        created_at=datetime(2024, 1, 1, tzinfo=timezone.utc),
    )


def test_memory_rule_round_trip_and_match(repo):
    repo.save_memory_rule(_rule("PADARIA SÃO"))

    assert repo.get_memory_rules()[0].canonical_merchant == "Padaria São João"
    match = repo.find_memory_match("pix enviado padaria são joão")
    assert match is not None
    assert match.match_count == 1
    assert repo.find_memory_match("POSTO SHELL") is None


def test_memory_rule_does_not_treat_percent_as_wildcard(repo):
    repo.save_memory_rule(_rule("100% FIT"))

    assert repo.find_memory_match("1000 COISAS FIT") is None
    assert repo.find_memory_match("ACADEMIA 100% FIT") is not None
