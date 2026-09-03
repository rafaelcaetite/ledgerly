"""Unit tests for synthetic financial transaction generator adapter."""

from datetime import datetime, timezone
from decimal import Decimal
import time
import pytest

from src.domain.entities import RawTransaction, SpendCategory, SyntheticTransaction, TransactionType
from src.ports.synthetic_generator import SyntheticGeneratorPort
from src.adapters.synthesis.synthetic_financial_generator import SyntheticFinancialGenerator


def test_generator_implements_port():
    """Verify SyntheticFinancialGenerator implements SyntheticGeneratorPort."""
    generator = SyntheticFinancialGenerator()
    assert isinstance(generator, SyntheticGeneratorPort)


def test_generate_count_and_domain_invariants():
    """Verify count matches and all domain invariants are preserved."""
    generator = SyntheticFinancialGenerator(seed=42)
    count = 100
    transactions = generator.generate(count=count, noise_level=0.2)

    assert len(transactions) == count
    for tx in transactions:
        assert isinstance(tx, SyntheticTransaction)
        assert isinstance(tx.raw, RawTransaction)
        assert tx.raw.amount > Decimal("0")
        assert tx.raw.posted_at.tzinfo == timezone.utc
        assert isinstance(tx.ground_truth_merchant, str)
        assert len(tx.ground_truth_merchant.strip()) > 0
        assert isinstance(tx.ground_truth_category, SpendCategory)
        assert isinstance(tx.raw.type, TransactionType)
        assert len(tx.raw.raw_description.strip()) > 0
        assert len(tx.raw.source_account.strip()) > 0
        assert len(tx.raw.id) == 64  # SHA-256 hex string


def test_generate_zero_count():
    """Verify generating 0 items returns an empty sequence."""
    generator = SyntheticFinancialGenerator(seed=42)
    result = generator.generate(count=0)
    assert len(result) == 0


def test_generate_negative_count_raises_value_error():
    """Verify negative count raises ValueError."""
    generator = SyntheticFinancialGenerator()
    with pytest.raises(ValueError, match="count must be non-negative"):
        generator.generate(count=-5)


def test_generate_invalid_noise_level_raises_value_error():
    """Verify noise level outside [0.0, 1.0] raises ValueError."""
    generator = SyntheticFinancialGenerator()
    with pytest.raises(ValueError, match="noise_level must be between 0.0 and 1.0"):
        generator.generate(count=10, noise_level=-0.1)
    with pytest.raises(ValueError, match="noise_level must be between 0.0 and 1.0"):
        generator.generate(count=10, noise_level=1.5)


def test_performance_1000_transactions_under_one_second():
    """Requirement: The generator produces 1,000 transactions in < 1 second in memory."""
    generator = SyntheticFinancialGenerator(seed=123)
    start_time = time.perf_counter()
    transactions = generator.generate(count=1000, noise_level=0.3)
    duration = time.perf_counter() - start_time

    assert len(transactions) == 1000
    assert duration < 1.0, f"Generating 1,000 transactions took {duration:.3f}s, expected < 1.0s"


def test_noise_level_zero_generates_clean_descriptions():
    """Verify that noise_level=0 produces canonical merchant patterns without noise artifacts."""
    generator = SyntheticFinancialGenerator(seed=42)
    transactions = generator.generate(count=50, noise_level=0.0)

    for tx in transactions:
        desc = tx.raw.raw_description
        # At noise_level 0, terminal noise like -TERM01 or acquirer prefixes like PAG* should not be injected
        assert not desc.endswith("-TERM01")
        assert not desc.endswith("*POS04")


def test_noise_level_one_injects_noise():
    """Verify that noise_level=1.0 injects noise (prefixes, typos, or suffixes) while keeping invariants."""
    generator = SyntheticFinancialGenerator(seed=42)
    transactions = generator.generate(count=100, noise_level=1.0)

    # Some transactions should have prefixes, suffixes, or typos
    has_noise = False
    for tx in transactions:
        desc = tx.raw.raw_description
        # Invariants must still hold
        assert tx.raw.amount > Decimal("0")
        assert tx.raw.posted_at.tzinfo is not None
        if (
            any(desc.startswith(p) for p in ["PAG*", "SQ *", "MP*", "IFOOD*", "UBR*"])
            or any(s in desc for s in ["-TERM", "*POS", " BR", " SAO PAULO"])
            or desc != tx.ground_truth_merchant.upper()
        ):
            has_noise = True

    assert has_noise, "Expected noise to be injected when noise_level=1.0"


def test_log_normal_distribution_amounts():
    """Verify log-normal distribution generates strictly positive amounts with realistic scales."""
    generator = SyntheticFinancialGenerator(seed=999)
    transactions = generator.generate(count=500, noise_level=0.1)

    amounts_by_cat: dict[SpendCategory, list[Decimal]] = {}
    for tx in transactions:
        amounts_by_cat.setdefault(tx.ground_truth_category, []).append(tx.raw.amount)
        # All amounts strictly > 0 and formatted with 2 decimal places
        assert tx.raw.amount > Decimal("0")
        assert tx.raw.amount == tx.raw.amount.quantize(Decimal("0.01"))

    # If HOUSING is present, its average should generally exceed FOOD_AND_DINING
    if SpendCategory.HOUSING in amounts_by_cat and SpendCategory.FOOD_AND_DINING in amounts_by_cat:
        avg_housing = sum(amounts_by_cat[SpendCategory.HOUSING]) / len(amounts_by_cat[SpendCategory.HOUSING])
        avg_food = sum(amounts_by_cat[SpendCategory.FOOD_AND_DINING]) / len(amounts_by_cat[SpendCategory.FOOD_AND_DINING])
        assert avg_housing > avg_food


def test_reproducibility_with_same_seed():
    """Verify identical transactions are produced with identical seeds."""
    gen1 = SyntheticFinancialGenerator(seed=777)
    gen2 = SyntheticFinancialGenerator(seed=777)

    txs1 = gen1.generate(count=50, noise_level=0.3)
    txs2 = gen2.generate(count=50, noise_level=0.3)

    assert len(txs1) == len(txs2)
    for t1, t2 in zip(txs1, txs2):
        assert t1.raw.id == t2.raw.id
        assert t1.raw.amount == t2.raw.amount
        assert t1.raw.raw_description == t2.raw.raw_description
        assert t1.ground_truth_merchant == t2.ground_truth_merchant
        assert t1.ground_truth_category == t2.ground_truth_category
