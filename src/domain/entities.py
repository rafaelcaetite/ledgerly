"""Domain entities and value objects for Ledgerly.

Strictly pure domain model with zero external I/O or framework dependencies.
"""

from dataclasses import dataclass, replace
from datetime import datetime, timezone
from decimal import Decimal
from enum import Enum
import hashlib

from src.domain.exceptions import DomainValidationError


class TransactionType(str, Enum):
    """Direction of financial flow."""

    DEBIT = "DEBIT"
    CREDIT = "CREDIT"


class SpendCategory(str, Enum):
    """Canonical personal finance spending categories."""

    HOUSING = "HOUSING"
    FOOD_AND_DINING = "FOOD_AND_DINING"
    TRANSPORTATION = "TRANSPORTATION"
    UTILITIES = "UTILITIES"
    HEALTH = "HEALTH"
    ENTERTAINMENT = "ENTERTAINMENT"
    SHOPPING = "SHOPPING"
    SERVICES = "SERVICES"
    INCOME = "INCOME"
    UNCATEGORIZED = "UNCATEGORIZED"


@dataclass(frozen=True)
class CleanMerchant:
    """Canonical merchant identification with associated confidence level."""

    name: str
    category: SpendCategory
    confidence: float

    def __post_init__(self) -> None:
        if not self.name or not self.name.strip():
            raise DomainValidationError("CleanMerchant name must not be empty.")
        if not (0.0 <= self.confidence <= 1.0):
            raise DomainValidationError(
                f"CleanMerchant confidence must be between 0.0 and 1.0, got {self.confidence}"
            )


@dataclass(frozen=True)
class ClassificationResult:
    """Canonical classification result containing normalized merchant and category."""

    merchant: CleanMerchant
    category: SpendCategory


@dataclass(frozen=True)
class RawTransaction:
    """Raw financial transaction extracted from statements prior to semantic enrichment."""

    id: str
    source_account: str
    posted_at: datetime
    amount: Decimal
    type: TransactionType
    raw_description: str

    @classmethod
    def create(
        cls,
        source_account: str,
        posted_at: datetime,
        amount: Decimal,
        type: TransactionType,
        raw_description: str,
    ) -> "RawTransaction":
        """Factory method computing deterministic SHA-256 ID per ADR-0001."""
        if not source_account or not source_account.strip():
            raise DomainValidationError("source_account must not be empty.")
        if not raw_description or not raw_description.strip():
            raise DomainValidationError("raw_description must not be empty.")
        if not isinstance(amount, Decimal) or amount.is_nan() or amount.is_infinite() or amount <= Decimal("0"):
            raise DomainValidationError(
                f"Transaction amount must be strictly positive and finite (> 0), got {amount}."
            )

        quantized_amount = amount.quantize(Decimal("0.01"))

        # Standardize posted_at to timezone-aware UTC
        if posted_at.tzinfo is None:
            utc_posted_at = posted_at.replace(tzinfo=timezone.utc)
        else:
            utc_posted_at = posted_at.astimezone(timezone.utc)

        # Build canonical representation per ADR-0001 & Ticket 01:
        # source_account, ISO-8601 UTC timestamp, 2-decimal quantized amount, normalized uppercase type and description.
        source_account_clean = source_account.strip()
        timestamp_str = utc_posted_at.strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        amount_str = f"{quantized_amount:.2f}"
        type_str = type.value.upper()
        norm_desc = raw_description.strip().upper()

        canonical_string = f"{source_account_clean}|{timestamp_str}|{amount_str}|{type_str}|{norm_desc}"
        deterministic_id = hashlib.sha256(canonical_string.encode("utf-8")).hexdigest()

        return cls(
            id=deterministic_id,
            source_account=source_account_clean,
            posted_at=utc_posted_at,
            amount=quantized_amount,
            type=type,
            raw_description=raw_description.strip(),
        )

    def with_occurrence(self, index: int) -> "RawTransaction":
        """Return a copy whose ID identifies the index-th repeat of an identical statement line."""
        repeat_id = hashlib.sha256(f"{self.id}#{index}".encode("utf-8")).hexdigest()
        return replace(self, id=repeat_id)


@dataclass(frozen=True)
class EnrichedTransaction:
    """Financial transaction enriched with canonical merchant, category, and audit metadata."""

    raw: RawTransaction
    merchant: CleanMerchant
    category: SpendCategory
    processed_at: datetime

    def __post_init__(self) -> None:
        if self.processed_at.tzinfo is None:
            object.__setattr__(
                self,
                "processed_at",
                self.processed_at.replace(tzinfo=timezone.utc),
            )
        else:
            object.__setattr__(
                self,
                "processed_at",
                self.processed_at.astimezone(timezone.utc),
            )

    @property
    def id(self) -> str:
        return self.raw.id

    @property
    def source_account(self) -> str:
        return self.raw.source_account

    @property
    def posted_at(self) -> datetime:
        return self.raw.posted_at

    @property
    def amount(self) -> Decimal:
        return self.raw.amount

    @property
    def type(self) -> TransactionType:
        return self.raw.type

    @property
    def raw_description(self) -> str:
        return self.raw.raw_description


@dataclass(frozen=True)
class SyntheticTransaction:
    """Transaction generated artificially with realistic noise and ground truth labels."""

    raw: RawTransaction
    ground_truth_merchant: str
    ground_truth_category: SpendCategory

    def __post_init__(self) -> None:
        if not self.ground_truth_merchant or not self.ground_truth_merchant.strip():
            raise DomainValidationError("ground_truth_merchant must not be empty.")


@dataclass(frozen=True)
class RecurringExpense:
    """Expense identified with approximate monthly regularity (~30 days) and regular value."""

    merchant_name: str
    category: SpendCategory
    average_amount: Decimal
    occurrences: int
    average_interval_days: float
    confidence: float

    def __post_init__(self) -> None:
        if not self.merchant_name or not self.merchant_name.strip():
            raise DomainValidationError("merchant_name must not be empty.")
        if self.average_amount <= Decimal("0"):
            raise DomainValidationError("average_amount must be strictly positive (> 0).")
        if self.occurrences < 2:
            raise DomainValidationError("occurrences must be at least 2.")
        if self.average_interval_days <= 0.0:
            raise DomainValidationError(
                f"average_interval_days must be strictly positive, got {self.average_interval_days}"
            )
        if not (0.0 <= self.confidence <= 1.0):
            raise DomainValidationError(
                f"confidence must be between 0.0 and 1.0, got {self.confidence}"
            )


@dataclass(frozen=True)
class MerchantMemoryRule:
    """Persistent active learning memory rule taught by the user.

    Enables the AI to memorize ambiguous merchants, personal Pix transfers, and
    custom labels, achieving 100% confidence for recurring occurrences.
    """

    id: str
    pattern: str
    canonical_merchant: str
    category: SpendCategory
    user_label: str
    created_at: datetime
    match_count: int = 0

    def __post_init__(self) -> None:
        if not self.pattern or not self.pattern.strip():
            raise DomainValidationError("pattern must not be empty.")
        if not self.canonical_merchant or not self.canonical_merchant.strip():
            raise DomainValidationError("canonical_merchant must not be empty.")
        if self.match_count < 0:
            raise DomainValidationError(f"match_count must be non-negative, got {self.match_count}")


