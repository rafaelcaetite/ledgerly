"""CSV transaction source adapter with flexible schema mapping and resilient parsing."""

import csv
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal
import logging
from pathlib import Path
import re
from typing import BinaryIO, List, Optional, Sequence, TextIO, Tuple, Union
import unicodedata

from src.adapters.ingestion.common import read_source_text
from src.adapters.ingestion.parsers import parse_currency_decimal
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


@dataclass(frozen=True)
class _CsvColumnMapping:
    """Resolved indices of essential and optional CSV columns."""

    date_idx: int
    amount_idx: int
    desc_idx: int
    type_idx: Optional[int]

    @property
    def max_required_idx(self) -> int:
        return max(self.date_idx, self.amount_idx, self.desc_idx, self.type_idx or 0)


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

        try:
            parsed = datetime.fromisoformat(raw_str)
            if parsed.tzinfo is None:
                return parsed.replace(tzinfo=timezone.utc)
            return parsed.astimezone(timezone.utc)
        except ValueError:
            return None

    def _parse_amount(self, raw_str: str) -> Optional[Decimal]:
        """Delegate currency parsing to unified robust parser."""
        return parse_currency_decimal(raw_str)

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
            if clean_type in ("credito", "credit", "c", "cr", "entrada", "receita", "deposito"):
                return abs_amount, TransactionType.CREDIT
            if clean_type in ("debito", "debit", "d", "db", "saida", "despesa", "compra"):
                return abs_amount, TransactionType.DEBIT

        if raw_decimal < Decimal("0"):
            return abs_amount, TransactionType.DEBIT

        upper_desc = description.upper()
        if any(kw in upper_desc for kw in _CREDIT_DESC_KEYWORDS):
            return abs_amount, TransactionType.CREDIT

        return abs_amount, TransactionType.DEBIT

    def _resolve_column_indices(self, header_row: Sequence[str]) -> _CsvColumnMapping:
        """Identify column positions from normalized header names."""
        date_idx: Optional[int] = None
        amount_idx: Optional[int] = None
        desc_idx: Optional[int] = None
        type_idx: Optional[int] = None

        for idx, col in enumerate(header_row):
            norm = _normalize_header(col)
            if norm in _DATE_ALIASES and date_idx is None:
                date_idx = idx
            elif norm in _AMOUNT_ALIASES and amount_idx is None:
                amount_idx = idx
            elif norm in _DESC_ALIASES and desc_idx is None:
                desc_idx = idx
            elif norm in _TYPE_ALIASES and type_idx is None:
                type_idx = idx

        if date_idx is None or amount_idx is None or desc_idx is None:
            raise ParsingException(
                "Could not detect required columns (date, amount, description) in CSV header."
            )

        return _CsvColumnMapping(
            date_idx=date_idx,
            amount_idx=amount_idx,
            desc_idx=desc_idx,
            type_idx=type_idx,
        )

    def _parse_row(
        self,
        row_idx: int,
        row: Sequence[str],
        mapping: _CsvColumnMapping,
        source_account: str,
    ) -> Optional[RawTransaction]:
        """Parse an individual row into a RawTransaction or None if row is corrupt/ignorable."""
        if not row or all(not cell.strip() for cell in row):
            return None

        if len(row) <= mapping.max_required_idx:
            logger.warning(
                "Skipping corrupted CSV row %d: expected at least %d columns, got %d. Row: %s",
                row_idx,
                mapping.max_required_idx + 1,
                len(row),
                row,
            )
            return None

        raw_date_str = row[mapping.date_idx].strip()
        raw_amount_str = row[mapping.amount_idx].strip()
        raw_desc_str = row[mapping.desc_idx].strip()
        raw_type_str = (
            row[mapping.type_idx].strip()
            if mapping.type_idx is not None and len(row) > mapping.type_idx
            else None
        )

        if not raw_desc_str:
            logger.warning("Skipping CSV row %d: empty description.", row_idx)
            return None

        parsed_date = self._parse_date(raw_date_str)
        if parsed_date is None:
            logger.warning(
                "Skipping CSV row %d: invalid date format '%s'.",
                row_idx,
                raw_date_str,
            )
            return None

        raw_amount = self._parse_amount(raw_amount_str)
        if raw_amount is None or raw_amount == Decimal("0"):
            logger.warning(
                "Skipping CSV row %d: invalid or zero amount '%s'.",
                row_idx,
                raw_amount_str,
            )
            return None

        amount, tx_type = self._determine_transaction_type(
            raw_amount, raw_type_str, raw_desc_str
        )

        try:
            return RawTransaction.create(
                source_account=source_account,
                posted_at=parsed_date,
                amount=amount,
                type=tx_type,
                raw_description=raw_desc_str,
            )
        except DomainValidationError as e:
            logger.warning(
                "Skipping CSV row %d due to domain validation error: %s",
                row_idx,
                e,
            )
            return None

    def load_transactions(
        self,
        source: Union[Path, TextIO, BinaryIO, str],
        source_account: str,
    ) -> Sequence[RawTransaction]:
        """Load and extract raw transactions from CSV safely and resiliently."""
        text_content = read_source_text(source, expected_extension=".csv")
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

        mapping = self._resolve_column_indices(header_row)

        transactions: List[RawTransaction] = []
        for row_idx, row in enumerate(reader, start=2):
            tx = self._parse_row(row_idx, row, mapping, source_account)
            if tx is not None:
                transactions.append(tx)

        return transactions
