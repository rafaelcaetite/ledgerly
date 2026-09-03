"""Command-line interface (CLI) for Ledgerly."""

import argparse
from collections import Counter
from decimal import Decimal
import logging
from pathlib import Path
import sys
from typing import List, Optional, Sequence

from src.adapters.classification.claude_classifier import ClaudeMerchantClassifier
from src.adapters.classification.fallback_classifier import FallbackMerchantClassifier
from src.adapters.classification.heuristic_classifier import HeuristicMerchantClassifier
from src.adapters.ingestion.csv_source import CsvTransactionSource
from src.adapters.ingestion.ofx_source import OfxTransactionSource
from src.adapters.persistence.sqlite_repository import SqliteTransactionRepository
from src.adapters.synthesis.synthetic_financial_generator import SyntheticFinancialGenerator
from src.domain.entities import RecurringExpense, SpendCategory
from src.domain.exceptions import LedgerlyDomainException
from src.ports.merchant_classifier import MerchantClassifierPort
from src.ports.transaction_source import TransactionSourcePort
from src.services.benchmark_service import BenchmarkReport, BenchmarkService
from src.services.pipeline_service import PipelineResult, PipelineService

DEFAULT_DATABASE_PATH = "ledgerly.db"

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


def _format_benchmark_report(
    report: BenchmarkReport, classifier_name: str, noise_level: float
) -> str:
    """Format human-readable summary of benchmark results."""
    lines = [
        "",
        "==================================================",
        "           LEDGERLY AI BENCHMARK REPORT           ",
        "==================================================",
        f" Classifier:           {classifier_name}",
        f" Total Samples:        {report.total_samples}",
        f" Noise Level:          {noise_level:.2f}",
        f" Global Accuracy:      {report.accuracy * 100:.2f}%",
        f" Average Latency:      {report.average_latency_ms:.2f} ms",
        "--------------------------------------------------",
    ]

    if report.precision_by_category or report.recall_by_category:
        lines.append(" Category Breakdown:")
        lines.append(f"   {'Category':<22} {'Precision':>10} {'Recall':>10}")
        lines.append(f"   {'-'*22} {'-'*10} {'-'*10}")
        all_cats = sorted(
            set(report.precision_by_category.keys())
            | set(report.recall_by_category.keys()),
            key=lambda c: c.value,
        )
        for cat in all_cats:
            prec = report.precision_by_category.get(cat, 0.0) * 100
            rec = report.recall_by_category.get(cat, 0.0) * 100
            lines.append(f"   {cat.value:<22} {prec:>9.1f}% {rec:>9.1f}%")

    lines.append("==================================================")
    return "\n".join(lines)


def _get_classifier(classifier_type: str) -> MerchantClassifierPort:
    """Factory helper to instantiate classifier based on CLI selection."""
    if classifier_type == "heuristic":
        return HeuristicMerchantClassifier()
    elif classifier_type == "claude":
        return ClaudeMerchantClassifier()
    elif classifier_type == "fallback":
        return FallbackMerchantClassifier(
            primary=ClaudeMerchantClassifier(),
            fallback=HeuristicMerchantClassifier(),
        )
    return HeuristicMerchantClassifier()


def handle_ingest(args: argparse.Namespace) -> int:
    """Handle ingest command."""
    file_path = Path(args.file)
    if not file_path.exists():
        sys.stderr.write(f"Error: File not found: {args.file}\n")
        return 1
    if not file_path.is_file():
        sys.stderr.write(f"Error: Path is not a regular file: {args.file}\n")
        return 1

    classifier_type = getattr(args, "classifier", "fallback")
    classifier = _get_classifier(classifier_type)
    db_path = getattr(args, "db", DEFAULT_DATABASE_PATH)

    source: TransactionSourcePort
    if file_path.suffix.lower() == ".ofx":
        source = OfxTransactionSource()
    else:
        source = CsvTransactionSource()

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


def handle_benchmark(args: argparse.Namespace) -> int:
    """Handle benchmark command."""
    count = args.count
    if count < 0:
        sys.stderr.write(f"Error: --count must be non-negative, got {count}\n")
        return 1

    noise = getattr(args, "noise", 0.2)
    if not (0.0 <= noise <= 1.0):
        sys.stderr.write(f"Error: --noise must be between 0.0 and 1.0, got {noise}\n")
        return 1

    classifier_type = getattr(args, "classifier", "heuristic")
    if classifier_type == "claude":
        import os

        if not os.environ.get("ANTHROPIC_API_KEY", "").strip():
            sys.stderr.write(
                "ANTHROPIC_API_KEY not configured. Falling back to 'heuristic'.\n"
            )
            classifier = HeuristicMerchantClassifier()
        else:
            classifier = ClaudeMerchantClassifier()
    elif classifier_type == "fallback":
        classifier = _get_classifier("fallback")
    else:
        classifier = HeuristicMerchantClassifier()
    generator = SyntheticFinancialGenerator()
    service = BenchmarkService(generator=generator, classifier=classifier)

    try:
        report = service.run_benchmark(count=count, noise_level=noise)
        summary = _format_benchmark_report(
            report, classifier.__class__.__name__, noise
        )
        print(summary)
        return 0
    except LedgerlyDomainException as e:
        sys.stderr.write(f"Domain error during benchmark: {e}\n")
        return 1
    except Exception as e:
        logger.exception("Unexpected error during benchmark execution")
        sys.stderr.write(f"Unexpected error: {e}\n")
        return 1


def _format_report(
    spending: dict[SpendCategory, Decimal], month: int, year: int, db_path: str
) -> str:
    """Format aggregated monthly spending report."""
    total = sum(spending.values(), Decimal("0.00"))
    lines = [
        "",
        "==================================================",
        "             LEDGERLY SPENDING REPORT             ",
        "==================================================",
        f" Period:               {month:02d}/{year}",
        f" Database:             {db_path}",
        "--------------------------------------------------",
    ]
    if not spending:
        lines.append(" No expenses recorded for this period.")
    else:
        lines.append(" Category Breakdown:")
        for cat in sorted(spending.keys(), key=lambda c: c.value):
            amt = spending[cat]
            lines.append(f"   - {cat.value:<20}: R$ {amt:>10.2f}")
    lines.extend([
        "--------------------------------------------------",
        f" Consolidated Total:   R$ {total:>10.2f}",
        "==================================================",
    ])
    return "\n".join(lines)


def _format_recurring(recurring: Sequence[RecurringExpense], db_path: str) -> str:
    """Format recurring expenses report adhering to ubiquitous language."""
    lines = [
        "",
        "==================================================",
        "             RECURRING EXPENSES REPORT            ",
        "==================================================",
        f" Database:             {db_path}",
        "--------------------------------------------------",
    ]
    if not recurring:
        lines.append(" No recurring expenses detected.")
    else:
        lines.append(
            f" {'Merchant':<18} {'Category':<16} {'Avg Amount':>12}  {'Occur':>5}  {'Interval':>10}  {'Conf':>5}"
        )
        lines.append(" " + "-" * 72)
        total_monthly = Decimal("0.00")
        for rec in recurring:
            total_monthly += rec.average_amount
            conf_pct = f"{int(round(rec.confidence * 100))}%"
            interval_str = f"{rec.average_interval_days:.1f}d"
            lines.append(
                f" {rec.merchant_name:<18} {rec.category.value:<16} R$ {rec.average_amount:>9.2f}  "
                f"{rec.occurrences:>5}  {interval_str:>10}  {conf_pct:>5}"
            )
        lines.extend([
            "--------------------------------------------------",
            f" Total Recurring Expenses:  {len(recurring)} active",
            f" Estimated Monthly:         R$ {total_monthly:>10.2f}",
        ])
    lines.append("==================================================")
    return "\n".join(lines)


def handle_report(args: argparse.Namespace) -> int:
    """Handle report command."""
    db_path = getattr(args, "db", DEFAULT_DATABASE_PATH)
    repo = SqliteTransactionRepository(database_path=db_path)
    try:
        spending = repo.get_spending_by_category(month=args.month, year=args.year)
        report_text = _format_report(spending, month=args.month, year=args.year, db_path=db_path)
        print(report_text)
        return 0
    except (ValueError, LedgerlyDomainException) as e:
        sys.stderr.write(f"Error generating report: {e}\n")
        return 1
    except Exception as e:
        logger.exception("Unexpected error during report generation")
        sys.stderr.write(f"Unexpected error: {e}\n")
        return 1


def handle_recurring(args: argparse.Namespace) -> int:
    """Handle recurring command."""
    db_path = getattr(args, "db", DEFAULT_DATABASE_PATH)
    min_occurrences = getattr(args, "min_occurrences", 2)
    interval_tolerance_days = getattr(args, "tolerance_days", 5)
    amount_tolerance_pct = getattr(args, "tolerance_pct", 0.05)

    repo = SqliteTransactionRepository(database_path=db_path)
    try:
        recurring = repo.get_recurring_expenses(
            min_occurrences=min_occurrences,
            interval_tolerance_days=interval_tolerance_days,
            amount_tolerance_pct=amount_tolerance_pct,
        )
        report_text = _format_recurring(recurring, db_path=db_path)
        print(report_text)
        return 0
    except LedgerlyDomainException as e:
        sys.stderr.write(f"Error detecting recurring expenses: {e}\n")
        return 1
    except Exception as e:
        logger.exception("Unexpected error during recurring detection")
        sys.stderr.write(f"Unexpected error: {e}\n")
        return 1


def handle_serve(args: argparse.Namespace) -> int:
    """Handle serve command to launch mobile frontend server."""
    from src.web_server import run_server

    port = getattr(args, "port", 8000)
    db_path = getattr(args, "db", DEFAULT_DATABASE_PATH)
    run_server(port=port, db_path=db_path)
    return 0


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
        help="Ingest and enrich a financial statement file (CSV, OFX) into SQLite",
    )
    ingest_parser.add_argument(
        "--file",
        required=True,
        type=str,
        help="Path to statement file (CSV, OFX)",
    )
    ingest_parser.add_argument(
        "--account",
        required=True,
        type=str,
        help="Account identifier (e.g. nubank_checking)",
    )
    ingest_parser.add_argument(
        "--db",
        default=DEFAULT_DATABASE_PATH,
        type=str,
        help=f"Path to SQLite database file (default: {DEFAULT_DATABASE_PATH})",
    )
    ingest_parser.add_argument(
        "--classifier",
        default="fallback",
        choices=["heuristic", "claude", "fallback"],
        help="Classification engine to use (default: fallback)",
    )

    # Benchmark subcommand
    benchmark_parser = subparsers.add_parser(
        "benchmark",
        help="Run AI benchmark evaluation on transaction classifiers using synthetic data",
    )
    benchmark_parser.add_argument(
        "--count",
        required=True,
        type=int,
        help="Number of synthetic transactions to generate and evaluate",
    )
    benchmark_parser.add_argument(
        "--noise",
        default=0.2,
        type=float,
        help="Probability of noise injection (0.0 to 1.0, default: 0.2)",
    )
    benchmark_parser.add_argument(
        "--classifier",
        default="heuristic",
        choices=["heuristic", "claude", "fallback"],
        help="Classification engine to benchmark (default: heuristic)",
    )

    # Report subcommand
    report_parser = subparsers.add_parser(
        "report",
        help="Generate consolidated monthly spending report by category",
    )
    report_parser.add_argument(
        "--month",
        required=True,
        type=int,
        help="Month of report (1-12)",
    )
    report_parser.add_argument(
        "--year",
        required=True,
        type=int,
        help="Year of report (e.g. 2023)",
    )
    report_parser.add_argument(
        "--db",
        default=DEFAULT_DATABASE_PATH,
        type=str,
        help=f"Path to SQLite database file (default: {DEFAULT_DATABASE_PATH})",
    )

    # Recurring subcommand
    recurring_parser = subparsers.add_parser(
        "recurring",
        help="Detect and display recurring monthly expenses",
    )
    recurring_parser.add_argument(
        "--db",
        default=DEFAULT_DATABASE_PATH,
        type=str,
        help=f"Path to SQLite database file (default: {DEFAULT_DATABASE_PATH})",
    )
    recurring_parser.add_argument(
        "--min-occurrences",
        default=2,
        type=int,
        help="Minimum occurrences required (default: 2)",
    )
    recurring_parser.add_argument(
        "--tolerance-days",
        default=5,
        type=int,
        help="Allowed interval variation in days from ~30 days (default: 5)",
    )
    recurring_parser.add_argument(
        "--tolerance-pct",
        default=0.05,
        type=float,
        help="Allowed amount variation percentage (default: 0.05 for 5%)",
    )

    # Serve subcommand (Mobile Frontend)
    serve_parser = subparsers.add_parser(
        "serve",
        help="Launch local web server with mobile glassmorphism UI",
    )
    serve_parser.add_argument(
        "--port",
        default=8000,
        type=int,
        help="Port to bind server (default: 8000)",
    )
    serve_parser.add_argument(
        "--db",
        default=DEFAULT_DATABASE_PATH,
        type=str,
        help=f"Path to SQLite database file (default: {DEFAULT_DATABASE_PATH})",
    )

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    """Main CLI entrypoint."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "ingest":
        return handle_ingest(args)
    elif args.command == "benchmark":
        return handle_benchmark(args)
    elif args.command == "report":
        return handle_report(args)
    elif args.command == "recurring":
        return handle_recurring(args)
    elif args.command == "serve":
        return handle_serve(args)

    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
