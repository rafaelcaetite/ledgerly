"""OFX transaction source adapter supporting OFX 1.x (SGML) and 2.x (XML)."""

from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
import html
import logging
from pathlib import Path
import re
from typing import List, Optional, Sequence, TextIO, Tuple, Union

from src.domain.entities import RawTransaction, TransactionType
from src.domain.exceptions import DomainValidationError, ParsingException
from src.ports.transaction_source import TransactionSourcePort

logger = logging.getLogger(__name__)

_STMTTRN_PATTERN = re.compile(
    r"<STMTTRN(?:\s+[^>]*)?>(.*?)(?:</STMTTRN>|(?=<STMTTRN>)|(?=</BANKTRANLIST>)|(?=</STMTRS>)|$)",
    re.IGNORECASE | re.DOTALL,
)


def _parse_timezone(tz_str: str) -> Optional[timezone]:
    """Parse timezone offset specification from OFX date bracket [offset:tz_name].

    Supports:
    - "-03:BRT", "-3:BRT"
    - "-0300:BRT", "-0300"
    - "-03:00", "-03:00:BRT"
    - "0:GMT", "+00:UTC"
    - "+02:CET"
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

    return timezone(sign * timedelta(hours=hours, minutes=minutes))


def _parse_ofx_date(raw_str: str) -> Optional[datetime]:
    """Parse OFX date/time string with optional bracketed timezone into UTC datetime.

    Supported formats:
    - YYYYMMDD
    - YYYYMMDDHHMMSS
    - YYYYMMDDHHMMSS[offset:tz]
    - YYYYMMDDHHMMSS.xxx[offset:tz]
    """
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


def _parse_amount(raw_str: str) -> Optional[Decimal]:
    """Parse monetary amount handling Brazilian comma and standard period notations."""
    text = raw_str.strip()
    text = re.sub(r"[R$\s]", "", text)

    is_negative_parens = False
    if text.startswith("(") and text.endswith(")"):
        is_negative_parens = True
        text = text[1:-1].strip()

    if not text:
        return None

    if "," in text and "." in text:
        comma_idx = text.rfind(",")
        dot_idx = text.rfind(".")
        if comma_idx > dot_idx:
            # Brazilian format: 1.234,56 -> 1234.56
            text = text.replace(".", "").replace(",", ".")
        else:
            # US format: 1,234.56 -> 1234.56
            text = text.replace(",", "")
    elif "," in text:
        text = text.replace(",", ".")

    try:
        val = Decimal(text)
        if is_negative_parens:
            val = -abs(val)
        return val
    except InvalidOperation:
        return None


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

    def load_transactions(
        self,
        source: Union[Path, TextIO, str],
        source_account: str,
    ) -> Sequence[RawTransaction]:
        """Extract and parse raw transactions from an OFX source."""
        text_content: str
        if isinstance(source, Path):
            if not source.exists():
                raise ParsingException(f"File not found: {source}")
            try:
                text_content = source.read_text(encoding="utf-8-sig")
            except UnicodeDecodeError:
                text_content = source.read_text(encoding="latin-1")
        elif isinstance(source, str):
            potential_path = Path(source)
            if potential_path.suffix.lower() == ".ofx" or (
                len(source) < 260 and "\n" not in source and potential_path.exists()
            ):
                if not potential_path.exists():
                    raise ParsingException(f"File not found: {source}")
                try:
                    text_content = potential_path.read_text(encoding="utf-8-sig")
                except UnicodeDecodeError:
                    text_content = potential_path.read_text(encoding="latin-1")
            else:
                text_content = source
        elif hasattr(source, "read"):
            content = source.read()
            if isinstance(content, bytes):
                try:
                    text_content = content.decode("utf-8-sig")
                except UnicodeDecodeError:
                    text_content = content.decode("latin-1")
            else:
                text_content = content
        else:
            raise ParsingException(f"Unsupported source type: {type(source)}")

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

        stmttrn_blocks = _STMTTRN_PATTERN.findall(text_content)
        if not stmttrn_blocks:
            return []

        transactions: List[RawTransaction] = []

        for block_idx, block in enumerate(stmttrn_blocks, start=1):
            if not block.strip():
                continue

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
                continue

            if not raw_date_str:
                logger.warning("Skipping STMTTRN block %d: missing DTPOSTED.", block_idx)
                continue

            parsed_date = _parse_ofx_date(raw_date_str)
            if parsed_date is None:
                logger.warning(
                    "Skipping STMTTRN block %d: invalid date '%s'.", block_idx, raw_date_str
                )
                continue

            if not raw_amt_str:
                logger.warning("Skipping STMTTRN block %d: missing TRNAMT.", block_idx)
                continue

            raw_amount = _parse_amount(raw_amt_str)
            if raw_amount is None or raw_amount == Decimal("0"):
                logger.warning(
                    "Skipping STMTTRN block %d: invalid or zero amount '%s'.",
                    block_idx,
                    raw_amt_str,
                )
                continue

            amount, tx_type = _determine_transaction_type(raw_amount, trntype_str)

            try:
                tx = RawTransaction.create(
                    source_account=source_account,
                    posted_at=parsed_date,
                    amount=amount,
                    type=tx_type,
                    raw_description=raw_desc_str.strip(),
                )
                transactions.append(tx)
            except DomainValidationError as e:
                logger.warning(
                    "Skipping STMTTRN block %d due to domain validation error: %s",
                    block_idx,
                    e,
                )
                continue

        return transactions
