"""OFX banking statement ingestion adapter (OFX 1.x SGML and OFX 2.x XML).

Extracts and validates <STMTTRN> blocks into domain RawTransaction instances.
"""

from datetime import datetime, timedelta, timezone
from decimal import Decimal
import html
import logging
from pathlib import Path
import re
from typing import BinaryIO, List, Optional, Sequence, TextIO, Tuple, Union

from src.adapters.ingestion.common import read_source_text
from src.adapters.ingestion.parsers import parse_currency_decimal
from src.domain.entities import RawTransaction, TransactionType
from src.domain.exceptions import DomainValidationError, ParsingException
from src.ports.transaction_source import TransactionSourcePort

logger = logging.getLogger(__name__)

_STMTTRN_PATTERN = re.compile(
    r"<STMTTRN(?:\s+[^>]*)?>(.*?)(?:</STMTTRN>|(?=<STMTTRN)|(?=</BANKTRANLIST>)|$)",
    re.IGNORECASE | re.DOTALL,
)


def _parse_timezone(tz_str: str) -> Optional[timezone]:
    """Parse timezone offset specification from OFX date bracket [offset:tz_name].

    Safely rejects offsets >= 24 hours or minutes >= 60 to prevent ValueError.
    """
    tz_str = tz_str.strip()
    if not tz_str:
        return None

    parts = tz_str.split(":")
    first = parts[0].strip()
    sign = -1 if first.startswith("-") else 1
    clean_first = first.lstrip("+-")

    hours = 0
    minutes = 0

    if len(clean_first) in (1, 2) and clean_first.isdigit():
        hours = int(clean_first)
        if len(parts) > 1 and parts[1].strip().isdigit():
            minutes = int(parts[1].strip())
    elif len(clean_first) in (3, 4) and clean_first.isdigit():
        hours = int(clean_first[:-2])
        minutes = int(clean_first[-2:])
    elif clean_first.isdigit():
        hours = int(clean_first)

    if hours >= 24 or minutes >= 60 or hours < 0 or minutes < 0:
        logger.warning(
            "Invalid timezone offset in OFX [%s]: hours=%d, minutes=%d. Ignoring.",
            tz_str,
            hours,
            minutes,
        )
        return None

    try:
        return timezone(sign * timedelta(hours=hours, minutes=minutes))
    except ValueError:
        return None


def _parse_ofx_date(raw_str: str) -> Optional[datetime]:
    """Parse OFX date/time string with optional bracketed timezone into UTC datetime."""
    raw_str = raw_str.strip()
    if not raw_str:
        return None

    tz: Optional[timezone] = None
    date_portion = raw_str

    if "[" in raw_str and "]" in raw_str:
        open_bracket = raw_str.index("[")
        close_bracket = raw_str.index("]")
        tz_str = raw_str[open_bracket + 1 : close_bracket]
        date_portion = raw_str[:open_bracket].strip()
        tz = _parse_timezone(tz_str)

    # Strip subseconds if present
    if "." in date_portion:
        date_portion = date_portion.split(".")[0]

    numeric_digits = re.sub(r"[^\d]", "", date_portion)

    dt: Optional[datetime] = None
    if len(numeric_digits) >= 14:
        try:
            dt = datetime.strptime(numeric_digits[:14], "%Y%m%d%H%M%S")
        except ValueError:
            pass
    elif len(numeric_digits) >= 12:
        try:
            dt = datetime.strptime(numeric_digits[:12], "%Y%m%d%H%M")
        except ValueError:
            pass
    elif len(numeric_digits) >= 8:
        try:
            dt = datetime.strptime(numeric_digits[:8], "%Y%m%d")
        except ValueError:
            pass

    if dt is None:
        try:
            iso_dt = datetime.fromisoformat(raw_str)
            if iso_dt.tzinfo is not None:
                return iso_dt.astimezone(timezone.utc)
            return iso_dt.replace(tzinfo=timezone.utc)
        except ValueError:
            return None

    if tz is not None:
        dt = dt.replace(tzinfo=tz)
        return dt.astimezone(timezone.utc)

    return dt.replace(tzinfo=timezone.utc)


def _determine_transaction_type(
    raw_amount: Decimal, trntype_str: Optional[str]
) -> Tuple[Decimal, TransactionType]:
    """Determine strictly positive Decimal amount and TransactionType."""
    abs_amount = abs(raw_amount)

    if raw_amount < Decimal("0"):
        return abs_amount, TransactionType.DEBIT

    if trntype_str:
        clean = trntype_str.strip().upper()
        if clean in ("DEBIT", "POS", "FEE", "SRVCHG", "ATM", "CHECK", "PAYMENT", "DIRECTDEBIT"):
            return abs_amount, TransactionType.DEBIT
        if clean in ("CREDIT", "DEP", "DIRECTDEP", "INT", "DIV"):
            return abs_amount, TransactionType.CREDIT

    return abs_amount, TransactionType.CREDIT


def _extract_tag(block: str, tag_name: str) -> Optional[str]:
    """Extract tag value supporting both closed XML and unclosed SGML syntax."""
    # Try closed tag first e.g. <TAG>val</TAG>
    closed_pattern = rf"<{tag_name}(?:\s+[^>]*)?>(.*?)</{tag_name}>"
    match = re.search(closed_pattern, block, re.IGNORECASE | re.DOTALL)
    if match:
        val = match.group(1).strip()
        return html.unescape(val) if val else None

    # Fall back to unclosed SGML tag e.g. <TAG>val\n or <TAG>val<NEXTTAG>
    unclosed_pattern = rf"<{tag_name}(?:\s+[^>]*)?>([^<\r\n]*)"
    match = re.search(unclosed_pattern, block, re.IGNORECASE)
    if match:
        val = match.group(1).strip()
        return html.unescape(val) if val else None

    return None


class OfxTransactionSource(TransactionSourcePort):
    """Adapter for ingesting bank statements in OFX 1.x (SGML) and 2.x (XML) formats."""

    def _validate_ofx_envelope(self, text_content: str) -> None:
        """Validate presence of OFX headers and statement blocks."""
        if not text_content.strip():
            raise ParsingException("Empty OFX content.")

        upper_content = text_content.upper()
        if (
            "<OFX" not in upper_content
            and "OFXHEADER:" not in upper_content
            and "<?OFX" not in upper_content
        ):
            raise ParsingException("Source content does not contain valid OFX header or structure.")

        if (
            "<BANKTRANLIST" not in upper_content
            and "<STMTRS" not in upper_content
            and "<STMTTRN" not in upper_content
        ):
            raise ParsingException(
                "OFX document does not contain a valid bank statement (<STMTRS>, <BANKTRANLIST> or <STMTTRN>)."
            )

    def _parse_stmttrn_block(
        self,
        block_idx: int,
        block: str,
        source_account: str,
    ) -> Optional[RawTransaction]:
        """Parse individual <STMTTRN> block into RawTransaction or None if invalid."""
        if not block.strip():
            return None

        raw_date_str = _extract_tag(block, "DTPOSTED")
        raw_amt_str = _extract_tag(block, "TRNAMT")
        trntype_str = _extract_tag(block, "TRNTYPE")
        memo = _extract_tag(block, "MEMO")
        name = _extract_tag(block, "NAME")

        # Fall back to NAME if MEMO is absent
        raw_desc_str = memo if memo else name

        if not raw_desc_str or not raw_desc_str.strip():
            logger.warning(
                "Skipping STMTTRN block %d: missing description (MEMO/NAME).", block_idx
            )
            return None

        if not raw_date_str:
            logger.warning("Skipping STMTTRN block %d: missing DTPOSTED.", block_idx)
            return None

        parsed_date = _parse_ofx_date(raw_date_str)
        if parsed_date is None:
            logger.warning(
                "Skipping STMTTRN block %d: invalid date '%s'.", block_idx, raw_date_str
            )
            return None

        if not raw_amt_str:
            logger.warning("Skipping STMTTRN block %d: missing TRNAMT.", block_idx)
            return None

        raw_amount = parse_currency_decimal(raw_amt_str)
        if raw_amount is None or raw_amount == Decimal("0"):
            logger.warning(
                "Skipping STMTTRN block %d: invalid or zero amount '%s'.",
                block_idx,
                raw_amt_str,
            )
            return None

        amount, tx_type = _determine_transaction_type(raw_amount, trntype_str)

        try:
            return RawTransaction.create(
                source_account=source_account,
                posted_at=parsed_date,
                amount=amount,
                type=tx_type,
                raw_description=raw_desc_str.strip(),
            )
        except DomainValidationError as e:
            logger.warning(
                "Skipping STMTTRN block %d due to domain validation error: %s",
                block_idx,
                e,
            )
            return None

    def load_transactions(
        self,
        source: Union[Path, TextIO, BinaryIO, str],
        source_account: str,
    ) -> Sequence[RawTransaction]:
        """Extract and parse raw transactions from an OFX source."""
        text_content = read_source_text(source, expected_extension=".ofx")
        self._validate_ofx_envelope(text_content)

        stmttrn_blocks = _STMTTRN_PATTERN.findall(text_content)
        if not stmttrn_blocks:
            return []

        transactions: List[RawTransaction] = []
        for block_idx, block in enumerate(stmttrn_blocks, start=1):
            tx = self._parse_stmttrn_block(block_idx, block, source_account)
            if tx is not None:
                transactions.append(tx)

        return transactions
