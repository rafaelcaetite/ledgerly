"""Common financial text and currency parsing utilities.

Zero external dependencies; adheres strictly to Decimal monetary precision.
"""

from decimal import Decimal, InvalidOperation
import re
from typing import Optional

_CLEAN_CURRENCY_REGEX = re.compile(r"[R$\s\xa0]")
_THOUSANDS_ONLY_REGEX = re.compile(r"[1-9]\d{0,2}(?:([.,])\d{3})(?:\1\d{3})*")
_PARENTHESES_NEGATIVE_REGEX = re.compile(r"^\((.+)\)$")


def parse_currency_decimal(raw_value: str) -> Optional[Decimal]:
    """Parse string representation of currency into a Decimal.

    Handles Brazilian (1.234,56), US (1,234.56), currency symbols (R$),
    and accounting parentheses for negative numbers: (45.50) -> -45.50.

    Returns:
        Decimal or None if parsing is impossible.
    """
    if raw_value is None:
        return None

    cleaned = _CLEAN_CURRENCY_REGEX.sub("", str(raw_value).strip())
    if not cleaned:
        return None

    # Handle accounting parentheses: (123.45) -> -123.45
    is_negative = False
    paren_match = _PARENTHESES_NEGATIVE_REGEX.match(cleaned)
    if paren_match:
        is_negative = True
        cleaned = paren_match.group(1).strip()
    elif cleaned.startswith("-"):
        is_negative = True
        cleaned = cleaned[1:].strip()
    elif cleaned.startswith("+"):
        cleaned = cleaned[1:].strip()

    if not cleaned:
        return None

    # Heuristic for thousands and decimal separators
    if _THOUSANDS_ONLY_REGEX.fullmatch(cleaned):
        # Money has two decimals at most, so 1.234 and 1,234 are thousands
        normalized = re.sub(r"[.,]", "", cleaned)
    elif "," in cleaned and "." in cleaned:
        last_comma = cleaned.rfind(",")
        last_dot = cleaned.rfind(".")
        if last_comma > last_dot:
            # Brazilian format: 1.234,56 -> 1234.56
            normalized = cleaned.replace(".", "").replace(",", ".")
        else:
            # US format: 1,234.56 -> 1234.56
            normalized = cleaned.replace(",", "")
    elif "," in cleaned:
        # Single comma: assume decimal separator (e.g. 45,50)
        normalized = cleaned.replace(",", ".")
    else:
        # Standard decimal point or integer
        normalized = cleaned

    try:
        amount = Decimal(normalized)
        if amount.is_nan() or amount.is_infinite():
            return None
        return -amount if is_negative else amount
    except (InvalidOperation, ValueError):
        return None
