"""Domain service for detecting recurring monthly expenses and subscriptions.

Decoupled from persistence and infrastructure layers, operating purely
on domain objects and Decimal financial arithmetic.
"""

from collections import Counter
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal
from typing import Dict, List, Sequence

from src.domain.entities import RecurringExpense, SpendCategory

_NOMINAL_MONTHLY_DAYS = 30
_MAX_CHAINS_PER_MERCHANT = 5


@dataclass(frozen=True)
class ExpenseCandidate:
    """Internal candidate representation for recurrence analysis."""

    posted_date: date
    amount: Decimal
    merchant_name: str
    category: SpendCategory | str


class RecurringExpenseDetector:
    """Pure domain service for identifying recurring expense patterns.

    Detects periodic transactions (~30 days) with consistent amounts (within tolerance)
    for each merchant. Supports multiple recurring subscriptions per merchant.
    """

    def detect(
        self,
        candidates: Sequence[ExpenseCandidate],
        min_occurrences: int = 2,
        interval_tolerance_days: int = 5,
        amount_tolerance_pct: float = 0.05,
    ) -> List[RecurringExpense]:
        """Analyze candidates and return detected recurring expenses."""
        if not candidates or min_occurrences < 2:
            return []

        # Group candidates by merchant
        merchant_groups: Dict[str, List[ExpenseCandidate]] = {}
        for c in candidates:
            merchant_groups.setdefault(c.merchant_name, []).append(c)

        min_interval = _NOMINAL_MONTHLY_DAYS - interval_tolerance_days
        max_interval = _NOMINAL_MONTHLY_DAYS + interval_tolerance_days
        decimal_tolerance = Decimal(str(amount_tolerance_pct))

        detected_recurring: List[RecurringExpense] = []

        for merchant_name, group in merchant_groups.items():
            if len(group) < min_occurrences:
                continue

            # Check if group is already sorted chronologically
            is_sorted = True
            for i in range(len(group) - 1):
                if group[i].posted_date > group[i + 1].posted_date:
                    is_sorted = False
                    break
            sorted_txs = group if is_sorted else sorted(group, key=lambda c: c.posted_date)

            # Fast check: are there at least two transactions with similar amounts?
            sorted_amounts = sorted(t.amount for t in sorted_txs)
            has_amount_pair = False
            for i in range(len(sorted_amounts) - 1):
                cur_amt = sorted_amounts[i]
                next_amt = sorted_amounts[i + 1]
                if cur_amt <= Decimal("0.00"):
                    continue
                if (next_amt - cur_amt) <= cur_amt * decimal_tolerance:
                    has_amount_pair = True
                    break

            if not has_amount_pair:
                continue

            # Find recurrence chains
            completed_chains = self._find_recurrence_chains(
                sorted_txs=sorted_txs,
                min_occurrences=min_occurrences,
                min_interval=min_interval,
                max_interval=max_interval,
                decimal_tolerance=decimal_tolerance,
            )

            if not completed_chains:
                continue

            # Deduplicate or select distinct chains for this merchant (e.g. Amazon Prime vs Music)
            selected_chains = self._select_distinct_chains(completed_chains, min_occurrences)

            for chain in selected_chains:
                recurring_item = self._build_recurring_expense(
                    merchant_name=merchant_name,
                    chain=chain,
                )
                if recurring_item is not None:
                    detected_recurring.append(recurring_item)

        # Sort by occurrences desc, then average amount desc
        return sorted(
            detected_recurring,
            key=lambda r: (r.occurrences, r.average_amount),
            reverse=True,
        )

    def _find_recurrence_chains(
        self,
        sorted_txs: List[ExpenseCandidate],
        min_occurrences: int,
        min_interval: int,
        max_interval: int,
        decimal_tolerance: Decimal,
    ) -> List[List[ExpenseCandidate]]:
        """Find valid recurrence chains within a merchant's transaction history."""
        completed_chains: List[List[ExpenseCandidate]] = []
        # Stores tuples of (chain, base_amt, max_delta)
        active_chains: List[tuple[List[ExpenseCandidate], Decimal, Decimal]] = []

        for tx in sorted_txs:
            matched_any = False
            for chain_entry in active_chains:
                chain, base_amt, max_delta = chain_entry
                last_tx = chain[-1]
                days_diff = (tx.posted_date - last_tx.posted_date).days

                if days_diff < 0:
                    continue

                if min_interval <= days_diff <= max_interval:
                    if abs(tx.amount - base_amt) <= max_delta:
                        chain.append(tx)
                        matched_any = True
                        break

            if not matched_any:
                if len(active_chains) < _MAX_CHAINS_PER_MERCHANT and tx.amount > Decimal("0.00"):
                    max_delta = tx.amount * decimal_tolerance
                    active_chains.append(([tx], tx.amount, max_delta))

        for chain, _, _ in active_chains:
            if len(chain) >= min_occurrences:
                completed_chains.append(chain)

        return completed_chains

    def _select_distinct_chains(
        self,
        chains: List[List[ExpenseCandidate]],
        min_occurrences: int,
    ) -> List[List[ExpenseCandidate]]:
        """Select distinct non-overlapping or different-amount chains."""
        if not chains:
            return []

        # Sort by chain length descending
        sorted_chains = sorted(chains, key=lambda c: len(c), reverse=True)
        selected: List[List[ExpenseCandidate]] = []

        for chain in sorted_chains:
            # Check if this chain represents a distinct subscription (e.g. different average amount)
            avg_amount = sum((c.amount for c in chain), Decimal("0")) / Decimal(len(chain))
            is_duplicate = False
            for sel in selected:
                sel_avg = sum((c.amount for c in sel), Decimal("0")) / Decimal(len(sel))
                if abs(avg_amount - sel_avg) / sel_avg <= Decimal("0.05"):
                    # Similar amount, treat as overlapping
                    is_duplicate = True
                    break
            if not is_duplicate:
                selected.append(chain)

        return selected

    def _build_recurring_expense(
        self,
        merchant_name: str,
        chain: List[ExpenseCandidate],
    ) -> RecurringExpense:
        """Calculate metrics and instantiate RecurringExpense domain entity."""
        occurrences = len(chain)
        amounts = [c.amount for c in chain]
        avg_amount = (sum(amounts, Decimal("0")) / Decimal(occurrences)).quantize(Decimal("0.01"))

        # Calculate average interval in days
        intervals: List[int] = []
        for i in range(len(chain) - 1):
            diff = (chain[i + 1].posted_date - chain[i].posted_date).days
            intervals.append(diff)

        avg_interval = sum(intervals) / len(intervals) if intervals else float(_NOMINAL_MONTHLY_DAYS)

        # Most common category in chain
        categories = [c.category for c in chain]
        category_counts = Counter(categories)
        cat_val = category_counts.most_common(1)[0][0]
        dominant_category = cat_val if isinstance(cat_val, SpendCategory) else SpendCategory(cat_val)

        # Calculate confidence
        if avg_amount > Decimal("0.00"):
            amount_deviations = [abs(amt - avg_amount) / avg_amount for amt in amounts]
            avg_amount_dev = float(sum(amount_deviations) / Decimal(len(amount_deviations)))
        else:
            avg_amount_dev = 0.0

        interval_deviations = [abs(iv - 30.0) / 30.0 for iv in intervals]
        avg_interval_dev = sum(interval_deviations) / len(interval_deviations) if interval_deviations else 0.0

        if occurrences >= 4:
            base_conf = 0.98
        elif occurrences == 3:
            base_conf = 0.93
        else:
            base_conf = 0.88

        confidence = max(0.50, min(1.0, base_conf - (avg_amount_dev * 0.5) - (avg_interval_dev * 0.1)))

        return RecurringExpense(
            merchant_name=merchant_name,
            category=dominant_category,
            average_amount=avg_amount,
            occurrences=occurrences,
            average_interval_days=round(avg_interval, 1),
            confidence=round(confidence, 2),
        )
