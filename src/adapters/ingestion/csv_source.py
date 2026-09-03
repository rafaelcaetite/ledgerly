"""CSV transaction source adapter with flexible schema mapping and resilient parsing."""

import csv
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
import io
import logging
from pathlib import Path
import re
from typing import List, Optional, Sequence, TextIO, Tuple, Union
import unicodedata

from src.domain.entities import RawTransaction, TransactionType
from src.domain.exceptions import DomainValidationError, ParsingException
from src.ports.transaction_source import TransactionSourcePort

logger = logging.getLogger(__name__)

# Known column header aliases
_DATE_ALIASES = {
    "date",
    "data",
    "dtposted",
    "datatransacao",
    "datamovimento",
    "datadolancamento",
    "datalancamento",
    "dia",
}

_AMOUNT_ALIASES = {
    "amount",
    "valor",
    "vlr",
    "trnamt",
    "valortransacao",
    "valormovimento",
    "valorr",
    "valorreais",
}

_DESC_ALIASES = {
    "description",
    "descricao",
    "title",
    "memo",
    "historico",
    "identificacao",
    "identificador",
    "estabelecimento",
    "titulo",
    "historicodatransacao",
}

_TYPE_ALIASES = {
    "type",
    "tipo",
    "natureza",
    "operacao",
}

_DATE_FORMATS = [
    "%Y-%m-%d",
    "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%dT%H:%M:%S",
    "%Y-%m-%dT%H:%M:%S.%f",
    "%d/%m/%Y",
    "%d/%m/%Y %H:%M:%S",
    "%d-%m-%Y",
    "%d-%m-%Y %H:%M:%S",
]

_CREDIT_DESC_KEYWORDS = {
    "SALARIO",
    "SALÁRIO",
    "RENDIMENTO",
    "TED RECEBIDA",
    "PIX RECEBIDO",
    "TRANSFERENCIA RECEBIDA",
    "TRANSFERÊNCIA RECEBIDA",
    "ESTORNO",
    "PAGAMENTO RECEBIDO",
    "DEPOSITO",
    "DEPÓSITO",
}


def _normalize_header(header: str) -> str:
    """Normalize header by stripping accents, symbols, spaces and converting to lowercase."""
    text = unicodedata.normalize("NFKD", header)
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = re.sub(r"[^a-zA-Z0-9]", "", text)
    return text.lower()


class CsvTransactionSource(TransactionSourcePort):
    """Flexible CSV source supporting variable headers, formats, and resilient error handling."""

    def _detect_delimiter(self, sample_line: str) -> str:
        """Detect whether delimiter is comma, semicolon, or tab."""
        semicolons = sample_line.count(";")
        commas = sample_line.count(",")
        tabs = sample_line.count("\t")
        if semicolons > commas and semicolons > tabs:
            return ";"
        if tabs > commas and tabs > semicolons:
            return "\t"
        return ","

    def _parse_date(self, raw_str: str) -> Optional[datetime]:
        """Parse datetime from various supported date formats."""
        raw_str = raw_str.strip()
        for fmt in _DATE_FORMATS:
            try:
                parsed = datetime.strptime(raw_str, fmt)
                if parsed.tzinfo is None:
                    return parsed.replace(tzinfo=timezone.utc)
                return parsed.astimezone(timezone.utc)
            except ValueError:
                continue

        # Try ISO format directly
        try:
            parsed = datetime.fromisoformat(raw_str)
            if parsed.tzinfo is None:
                return parsed.replace(tzinfo=timezone.utc)
            return parsed.astimezone(timezone.utc)
        except ValueError:
            return None

    def _parse_amount(self, raw_str: str) -> Optional[Decimal]:
        """Parse decimal amount handling Brazilian (1.234,56) and US (1234.56) notations."""
        text = raw_str.strip()
        text = re.sub(r"[R$\s]", "", text)

        # Handle parentheses format for negative numbers e.g. (10.50) -> -10.50
        is_negative_parens = False
        if text.startswith("(") and text.endswith(")"):
            is_negative_parens = True
            text = text[1:-1].strip()

        if not text:
            return None

        # Determine comma/period roles
        if "," in text and "." in text:
            comma_idx = text.rfind(",")
            dot_idx = text.rfind(".")
            if comma_idx > dot_idx:
                # Brazilian: 1.234,56 -> 1234.56
                text = text.replace(".", "").replace(",", ".")
            else:
                # US: 1,234.56 -> 1234.56
                text = text.replace(",", "")
        elif "," in text:
            # Brazilian decimal separator: 25,50 -> 25.50
            text = text.replace(",", ".")

        try:
            val = Decimal(text)
            if is_negative_parens:
                val = -abs(val)
            return val
        except InvalidOperation:
            return None

    def _determine_transaction_type(
        self,
        raw_decimal: Decimal,
        type_str: Optional[str],
        description: str,
    ) -> Tuple[Decimal, TransactionType]:
        """Determine transaction type and strictly positive Decimal amount."""
        abs_amount = abs(raw_decimal)

        if type_str:
            clean_type = _normalize_header(type_str)
            if clean_type in ("credito", "credit", "c", "entrada", "receita", "deposito"):
                return abs_amount, TransactionType.CREDIT
            if clean_type in ("debito", "debit", "d", "saida", "despesa", "compra"):
                return abs_amount, TransactionType.DEBIT

        if raw_decimal < Decimal("0"):
            return abs_amount, TransactionType.DEBIT

        upper_desc = description.upper()
        if any(kw in upper_desc for kw in _CREDIT_DESC_KEYWORDS):
            return abs_amount, TransactionType.CREDIT

        return abs_amount, TransactionType.DEBIT

    def load_transactions(
        self,
        source: Union[Path, TextIO, str],
        source_account: str,
    ) -> Sequence[RawTransaction]:
        """Load and extract raw transactions from CSV."""
        text_content: str
        if isinstance(source, Path):
            if not source.exists():
                raise ParsingException(f"File not found: {source}")
            try:
                text_content = source.read_text(encoding="utf-8-sig")
            except UnicodeDecodeError:
                text_content = source.read_text(encoding="latin-1")
        elif isinstance(source, str):
            # Check if source is a path to a file
            potential_path = Path(source)
            if potential_path.suffix.lower() == ".csv" or potential_path.exists():
                if not potential_path.exists():
                    raise ParsingException(f"File not found: {source}")
                try:
                    text_content = potential_path.read_text(encoding="utf-8-sig")
                except UnicodeDecodeError:
                    text_content = potential_path.read_text(encoding="latin-1")
            else:
                text_content = source
        elif hasattr(source, "read"):
            text_content = source.read()
        else:
            raise ParsingException(f"Unsupported source type: {type(source)}")

        if not text_content.strip():
            return []

        lines = [line for line in text_content.splitlines() if line.strip()]
        if not lines:
            return []

        delimiter = self._detect_delimiter(lines[0])
        reader = csv.reader(lines, delimiter=delimiter)

        try:
            header_row = next(reader)
        except StopIteration:
            return []

        date_col_idx: Optional[int] = None
        amount_col_idx: Optional[int] = None
        desc_col_idx: Optional[int] = None
        type_col_idx: Optional[int] = None

        for idx, col in enumerate(header_row):
            norm = _normalize_header(col)
            if norm in _DATE_ALIASES and date_col_idx is None:
                date_col_idx = idx
            elif norm in _AMOUNT_ALIASES and amount_col_idx is None:
                amount_col_idx = idx
            elif norm in _DESC_ALIASES and desc_col_idx is None:
                desc_col_idx = idx
            elif norm in _TYPE_ALIASES and type_col_idx is None:
                type_col_idx = idx

        if date_col_idx is None or amount_col_idx is None or desc_col_idx is None:
            raise ParsingException(
                "Could not detect required columns (date, amount, description) in CSV header."
            )

        transactions: List[RawTransaction] = []
        max_idx = max(date_col_idx, amount_col_idx, desc_col_idx, type_col_idx or 0)

        for row_idx, row in enumerate(reader, start=2):
            if not row or all(not cell.strip() for cell in row):
                continue

            if len(row) <= max_idx:
                logger.warning(
                    "Skipping corrupted CSV row %d: expected at least %d columns, got %d. Row: %s",
                    row_idx,
                    max_idx + 1,
                    len(row),
                    row,
                )
                continue

            raw_date_str = row[date_col_idx].strip()
            raw_amount_str = row[amount_col_idx].strip()
            raw_desc_str = row[desc_col_idx].strip()
            raw_type_str = row[type_col_idx].strip() if type_col_idx is not None and len(row) > type_col_idx else None

            if not raw_desc_str:
                logger.warning("Skipping CSV row %d: empty description.", row_idx)
                continue

            parsed_date = self._parse_date(raw_date_str)
            if parsed_date is None:
                logger.warning(
                    "Skipping CSV row %d: invalid date format '%s'.",
                    row_idx,
                    raw_date_str,
                )
                continue

            raw_amount = self._parse_amount(raw_amount_str)
            if raw_amount is None or raw_amount == Decimal("0"):
                logger.warning(
                    "Skipping CSV row %d: invalid or zero amount '%s'.",
                    row_idx,
                    raw_amount_str,
                )
                continue

            amount, tx_type = self._determine_transaction_type(
                raw_amount, raw_type_str, raw_desc_str
            )

            try:
                tx = RawTransaction.create(
                    source_account=source_account,
                    posted_at=parsed_date,
                    amount=amount,
                    type=tx_type,
                    raw_description=raw_desc_str,
                )
                transactions.append(tx)
            except DomainValidationError as e:
                logger.warning(
                    "Skipping CSV row %d due to domain validation error: %s",
                    row_idx,
                    e,
                )
                continue

        return transactions
