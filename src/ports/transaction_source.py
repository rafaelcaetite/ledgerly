"""Port contract for financial transaction source ingestion."""

from pathlib import Path
from typing import Protocol, Sequence, TextIO, Union, runtime_checkable

from src.domain.entities import RawTransaction


@runtime_checkable
class TransactionSourcePort(Protocol):
    """Abstract port defining transaction extraction from files, streams or paths."""

    def load_transactions(
        self,
        source: Union[Path, TextIO, str],
        source_account: str,
    ) -> Sequence[RawTransaction]:
        """Extract and parse raw transactions from a source.

        Args:
            source: A filesystem path, an open text stream, or raw string content.
            source_account: Identifier of the financial account.

        Returns:
            A sequence of immutable RawTransaction domain instances.

        Raises:
            ParsingException: If the source format is unrecognized or unreadable.
        """
        ...
