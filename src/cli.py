"""Command-line interface (CLI) for Ledgerly."""

import argparse
from collections import Counter
from decimal import Decimal
import logging
from pathlib import Path
import sys
from typing import List, Optional

from src.adapters.classification.heuristic_classifier import HeuristicMerchantClassifier
from src.adapters.ingestion.csv_source import CsvTransactionSource
from src.adapters.persistence.sqlite_repository import SqliteTransactionRepository
from src.domain.exceptions import LedgerlyDomainException
from src.services.pipeline_service import PipelineResult, PipelineService

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("ledgerly.cli")


def _format_summary(result: PipelineResult, account: str, file_path: Path) -> str:
    """Format human-readable summary of ingestion results."""
    lines = [
        "",
        "==================================================",
        "          LEDGERLY INGESTION SUMMARY              ",
        "==================================================",
        f" Account ID:           {account}",
        f" Source File:          {file_path.name}",
        f" Total Ingested:       {result.total_read}",
        f" Newly Persisted:      {result.total_persisted}",
        f" Duplicates Ignored:   {result.total_duplicates}",
        "--------------------------------------------------",
    ]

    if result.transactions:
        # Category breakdown
        category_counts: Counter[str] = Counter()
        category_amounts: dict[str, Decimal] = {}
        for tx in result.transactions:
            cat = tx.category.value
            category_counts[cat] += 1
            category_amounts[cat] = category_amounts.get(cat, Decimal("0.00")) + tx.amount

        lines.append(" Category Breakdown:")
        for cat, count in sorted(category_counts.items(), key=lambda x: x[0]):
            amt = category_amounts[cat]
            lines.append(f"   - {cat:<20}: {count:>2} txs | R$ {amt:>10.2f}")

    lines.append("==================================================")
    return "\n".join(lines)


def handle_ingest(args: argparse.Namespace) -> int:
    """Handle ingest command."""
    file_path = Path(args.file)
    if not file_path.exists():
        sys.stderr.write(f"Error: File not found: {args.file}\n")
        return 1

    classifier_type = getattr(args, "classifier", "heuristic")
    if classifier_type != "heuristic":
        sys.stderr.write(
            f"Classifier '{classifier_type}' is not yet configured. Falling back to 'heuristic'.\n"
        )

    db_path = getattr(args, "db", "ledgerly.db")

    source = CsvTransactionSource()
    classifier = HeuristicMerchantClassifier()
    repo = SqliteTransactionRepository(database_path=db_path)
    service = PipelineService(source=source, classifier=classifier, repository=repo)

    try:
        result = service.run(source=file_path, source_account=args.account)
        summary = _format_summary(result, args.account, file_path)
        print(summary)
        return 0
    except LedgerlyDomainException as e:
        sys.stderr.write(f"Domain error during ingestion: {e}\n")
        return 1
    except Exception as e:
        logger.exception("Unexpected error during pipeline execution")
        sys.stderr.write(f"Unexpected error: {e}\n")
        return 1


def build_parser() -> argparse.ArgumentParser:
    """Construct command-line argument parser."""
    parser = argparse.ArgumentParser(
        prog="ledgerly",
        description="Ledgerly - Financial Transaction Intelligence & Analytics Engine",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # Ingest subcommand
    ingest_parser = subparsers.add_parser(
        "ingest",
        help="Ingest and enrich a financial statement CSV file into SQLite",
    )
    ingest_parser.add_argument(
        "--file",
        required=True,
        type=str,
        help="Path to statement file (CSV)",
    )
    ingest_parser.add_argument(
        "--account",
        required=True,
        type=str,
        help="Account identifier (e.g. nubank_checking)",
    )
    ingest_parser.add_argument(
        "--db",
        default="ledgerly.db",
        type=str,
        help="Path to SQLite database file (default: ledgerly.db)",
    )
    ingest_parser.add_argument(
        "--classifier",
        default="heuristic",
        choices=["heuristic", "claude", "fallback"],
        help="Classification engine to use (default: heuristic)",
    )

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    """Main CLI entrypoint."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "ingest":
        return handle_ingest(args)

    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
