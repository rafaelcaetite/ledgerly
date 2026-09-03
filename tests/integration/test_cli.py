import subprocess
import sys
from pathlib import Path
import pytest


def test_cli_ingest_success(tmp_path):
    db_file = tmp_path / "cli_test.db"
    csv_file = Path("tests/fixtures/sample_nubank.csv").resolve()

    cmd = [
        sys.executable,
        "-m",
        "src.cli",
        "ingest",
        "--file",
        str(csv_file),
        "--account",
        "cli_account_01",
        "--db",
        str(db_file),
    ]

    result = subprocess.run(cmd, capture_output=True, text=True)
    assert result.returncode == 0, f"CLI failed with stderr: {result.stderr}"
    assert "Ingested" in result.stdout or "ingested" in result.stdout.lower()
    assert "10" in result.stdout

    # Re-run same command to verify idempotency output
    result_repeat = subprocess.run(cmd, capture_output=True, text=True)
    assert result_repeat.returncode == 0
    assert "0" in result_repeat.stdout  # 0 new transactions persisted
    assert "10" in result_repeat.stdout  # 10 duplicates


def test_cli_missing_required_arguments():
    cmd = [sys.executable, "-m", "src.cli", "ingest"]
    result = subprocess.run(cmd, capture_output=True, text=True)
    assert result.returncode != 0


def test_cli_nonexistent_file(tmp_path):
    db_file = tmp_path / "cli_test.db"
    cmd = [
        sys.executable,
        "-m",
        "src.cli",
        "ingest",
        "--file",
        "nonexistent_file_xyz.csv",
        "--account",
        "cli_account_01",
        "--db",
        str(db_file),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    assert result.returncode != 0


def test_cli_main_in_process_success(tmp_path, capsys):
    from src.cli import main

    db_file = tmp_path / "cli_in_process.db"
    csv_file = Path("tests/fixtures/sample_nubank.csv").resolve()

    exit_code = main(
        [
            "ingest",
            "--file",
            str(csv_file),
            "--account",
            "in_proc_acc",
            "--db",
            str(db_file),
        ]
    )
    assert exit_code == 0
    captured = capsys.readouterr()
    assert "LEDGERLY INGESTION SUMMARY" in captured.out
    assert "Total Ingested:       10" in captured.out
    assert "Newly Persisted:      10" in captured.out


def test_cli_main_in_process_nonexistent_file(capsys):
    from src.cli import main

    exit_code = main(["ingest", "--file", "does_not_exist.csv", "--account", "acc1"])
    assert exit_code == 1
    captured = capsys.readouterr()
    assert "File not found" in captured.err


def test_cli_main_in_process_fallback_classifier_succeeds_without_api_key(tmp_path, capsys, monkeypatch):
    from src.cli import main

    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    db_file = tmp_path / "cli_fallback.db"
    csv_file = Path("tests/fixtures/sample_nubank.csv").resolve()

    exit_code = main(
        [
            "ingest",
            "--file",
            str(csv_file),
            "--account",
            "fallback_acc",
            "--db",
            str(db_file),
            "--classifier",
            "fallback",
        ]
    )
    assert exit_code == 0
    captured = capsys.readouterr()
    assert "LEDGERLY INGESTION SUMMARY" in captured.out
    assert "Total Ingested:       10" in captured.out


def test_cli_main_in_process_claude_classifier_without_api_key_fails(tmp_path, capsys, monkeypatch):
    from src.cli import main

    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    db_file = tmp_path / "cli_claude_fail.db"
    csv_file = Path("tests/fixtures/sample_nubank.csv").resolve()

    exit_code = main(
        [
            "ingest",
            "--file",
            str(csv_file),
            "--account",
            "claude_acc",
            "--db",
            str(db_file),
            "--classifier",
            "claude",
        ]
    )
    assert exit_code == 1
    captured = capsys.readouterr()
    assert "ANTHROPIC_API_KEY" in captured.err


def test_cli_main_in_process_claude_classifier_with_mock_api(tmp_path, capsys, monkeypatch):
    import json
    from unittest.mock import MagicMock, patch
    from src.cli import main

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-123")
    db_file = tmp_path / "cli_claude_ok.db"
    csv_file = Path("tests/fixtures/sample_nubank.csv").resolve()

    # Build response for 10 transactions
    sample_results = [
        {"merchant_name": f"Mock Merchant {i}", "category": "SHOPPING", "confidence": 0.95}
        for i in range(10)
    ]
    resp_body = json.dumps({
        "id": "msg_mock",
        "type": "message",
        "role": "assistant",
        "content": [{"type": "text", "text": json.dumps(sample_results)}],
    }).encode("utf-8")

    mock_resp = MagicMock()
    mock_resp.read.return_value = resp_body
    mock_resp.__enter__.return_value = mock_resp
    mock_resp.__exit__.return_value = None

    with patch("urllib.request.urlopen", return_value=mock_resp):
        exit_code = main(
            [
                "ingest",
                "--file",
                str(csv_file),
                "--account",
                "claude_acc",
                "--db",
                str(db_file),
                "--classifier",
                "claude",
            ]
        )
    assert exit_code == 0
    captured = capsys.readouterr()
    assert "LEDGERLY INGESTION SUMMARY" in captured.out
    assert "Total Ingested:       10" in captured.out


def test_cli_main_domain_error_handling(tmp_path, capsys, monkeypatch):
    from src.cli import main
    from src.domain.exceptions import ParsingException
    from src.services.pipeline_service import PipelineService

    db_file = tmp_path / "cli_err.db"
    csv_file = Path("tests/fixtures/sample_nubank.csv").resolve()

    def mock_run(self, *args, **kwargs):
        raise ParsingException("Simulated domain parsing error")

    monkeypatch.setattr(PipelineService, "run", mock_run)

    exit_code = main(
        [
            "ingest",
            "--file",
            str(csv_file),
            "--account",
            "acc1",
            "--db",
            str(db_file),
        ]
    )
    assert exit_code == 1
    captured = capsys.readouterr()
    assert "Domain error during ingestion" in captured.err


def test_cli_main_unexpected_error_handling(tmp_path, capsys, monkeypatch):
    from src.cli import main
    from src.services.pipeline_service import PipelineService

    db_file = tmp_path / "cli_err2.db"
    csv_file = Path("tests/fixtures/sample_nubank.csv").resolve()

    def mock_run(self, *args, **kwargs):
        raise RuntimeError("Catastrophic disk failure")

    monkeypatch.setattr(PipelineService, "run", mock_run)

    exit_code = main(
        [
            "ingest",
            "--file",
            str(csv_file),
            "--account",
            "acc1",
            "--db",
            str(db_file),
        ]
    )
    assert exit_code == 1
    captured = capsys.readouterr()
    assert "Unexpected error" in captured.err


def test_cli_benchmark_subprocess_success():
    cmd = [
        sys.executable,
        "-m",
        "src.cli",
        "benchmark",
        "--count",
        "20",
        "--noise",
        "0.1",
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    assert result.returncode == 0, f"CLI benchmark failed: {result.stderr}"
    assert "LEDGERLY AI BENCHMARK REPORT" in result.stdout
    assert "Total Samples:        20" in result.stdout
    assert "Global Accuracy:" in result.stdout
    assert "Average Latency:" in result.stdout


def test_cli_benchmark_main_in_process_success(capsys):
    from src.cli import main

    exit_code = main(["benchmark", "--count", "30", "--noise", "0.2"])
    assert exit_code == 0
    captured = capsys.readouterr()
    assert "LEDGERLY AI BENCHMARK REPORT" in captured.out
    assert "Total Samples:        30" in captured.out
    assert "Category Breakdown:" in captured.out


def test_cli_benchmark_negative_count(capsys):
    from src.cli import main

    exit_code = main(["benchmark", "--count", "-5"])
    assert exit_code == 1
    captured = capsys.readouterr()
    assert "Error: --count must be non-negative" in captured.err


def test_cli_benchmark_invalid_noise(capsys):
    from src.cli import main

    exit_code = main(["benchmark", "--count", "10", "--noise", "1.5"])
    assert exit_code == 1
    captured = capsys.readouterr()
    assert "Error: --noise must be between 0.0 and 1.0" in captured.err


def test_cli_benchmark_classifier_fallback(capsys):
    from src.cli import main

    exit_code = main(["benchmark", "--count", "10", "--classifier", "claude"])
    assert exit_code == 0
    captured = capsys.readouterr()
    assert "Falling back to 'heuristic'" in captured.err
    assert "LEDGERLY AI BENCHMARK REPORT" in captured.out


def test_cli_ingest_ofx_success(tmp_path):
    db_file = tmp_path / "cli_ofx_test.db"
    ofx_file = Path("tests/fixtures/sample_statement.ofx").resolve()

    cmd = [
        sys.executable,
        "-m",
        "src.cli",
        "ingest",
        "--file",
        str(ofx_file),
        "--account",
        "itau_cli_account",
        "--db",
        str(db_file),
    ]

    result = subprocess.run(cmd, capture_output=True, text=True)
    assert result.returncode == 0, f"CLI failed with stderr: {result.stderr}"
    assert "LEDGERLY INGESTION SUMMARY" in result.stdout
    assert "Total Ingested:       10" in result.stdout
    assert "Newly Persisted:      10" in result.stdout

    # Verify idempotency upon re-import
    result_repeat = subprocess.run(cmd, capture_output=True, text=True)
    assert result_repeat.returncode == 0
    assert "Total Ingested:       10" in result_repeat.stdout
    assert "Newly Persisted:      0" in result_repeat.stdout
    assert "Duplicates Ignored:   10" in result_repeat.stdout


def test_cli_ingest_ofx_in_process(tmp_path, capsys):
    from src.cli import main

    db_file = tmp_path / "cli_ofx_in_proc.db"
    ofx_file = Path("tests/fixtures/sample_statement.ofx").resolve()

    exit_code = main(
        [
            "ingest",
            "--file",
            str(ofx_file),
            "--account",
            "itau_in_proc",
            "--db",
            str(db_file),
        ]
    )
    assert exit_code == 0
    captured = capsys.readouterr()
    assert "LEDGERLY INGESTION SUMMARY" in captured.out
    assert "Total Ingested:       10" in captured.out
    assert "Newly Persisted:      10" in captured.out


def test_cli_report_subcommand(tmp_path):
    """Test CLI report subcommand end-to-end via subprocess."""
    db_file = tmp_path / "cli_report_test.db"
    csv_file = Path("tests/fixtures/sample_nubank.csv").resolve()

    # Ingest first
    cmd_ingest = [
        sys.executable,
        "-m",
        "src.cli",
        "ingest",
        "--file",
        str(csv_file),
        "--account",
        "cli_acc",
        "--db",
        str(db_file),
    ]
    res_ingest = subprocess.run(cmd_ingest, capture_output=True, text=True)
    assert res_ingest.returncode == 0

    # Query report for October 2023
    cmd_report = [
        sys.executable,
        "-m",
        "src.cli",
        "report",
        "--month",
        "10",
        "--year",
        "2023",
        "--db",
        str(db_file),
    ]
    res_report = subprocess.run(cmd_report, capture_output=True, text=True)
    assert res_report.returncode == 0, f"Report failed: {res_report.stderr}"
    assert "LEDGERLY SPENDING REPORT" in res_report.stdout
    assert "Period:               10/2023" in res_report.stdout
    assert "FOOD_AND_DINING" in res_report.stdout
    assert "HOUSING" in res_report.stdout
    assert "Consolidated Total:" in res_report.stdout
    # Exact sum: 24.50 + 38.90 + 82.00 + 45.30 + 55.90 + 142.15 + 189.90 + 40.00 + 2100.00 = 2718.65
    assert "2718.65" in res_report.stdout


def test_cli_report_in_process_empty_month(tmp_path, capsys):
    """Test CLI report in-process for a month without transactions."""
    from src.cli import main

    db_file = tmp_path / "cli_empty_month.db"
    exit_code = main(
        [
            "report",
            "--month",
            "5",
            "--year",
            "2023",
            "--db",
            str(db_file),
        ]
    )
    assert exit_code == 0
    captured = capsys.readouterr()
    assert "LEDGERLY SPENDING REPORT" in captured.out
    assert "No expenses recorded for this period." in captured.out
    assert "Consolidated Total:   R$       0.00" in captured.out


def test_cli_report_invalid_month(tmp_path, capsys):
    """Test CLI report with invalid month returns error."""
    from src.cli import main

    db_file = tmp_path / "cli_invalid_month.db"
    exit_code = main(
        [
            "report",
            "--month",
            "13",
            "--year",
            "2023",
            "--db",
            str(db_file),
        ]
    )
    assert exit_code == 1
    captured = capsys.readouterr()
    assert "Month must be between 1 and 12" in captured.err


def test_cli_recurring_subcommand(tmp_path):
    """Test CLI recurring subcommand with detected subscriptions."""
    from datetime import datetime, timezone
    from decimal import Decimal
    from src.adapters.persistence.sqlite_repository import SqliteTransactionRepository
    from src.domain.entities import CleanMerchant, EnrichedTransaction, RawTransaction, SpendCategory, TransactionType

    db_file = tmp_path / "cli_recurring_test.db"
    repo = SqliteTransactionRepository(db_file)

    # Insert 3 recurring transactions for Netflix and Spotify
    for month in (1, 2, 3):
        dt = datetime(2023, month, 10, 10, 0, tzinfo=timezone.utc)
        raw = RawTransaction.create("acc", dt, Decimal("55.90"), TransactionType.DEBIT, "NETFLIX")
        tx = EnrichedTransaction(
            raw=raw,
            merchant=CleanMerchant("Netflix", SpendCategory.ENTERTAINMENT, 0.95),
            category=SpendCategory.ENTERTAINMENT,
            processed_at=dt,
        )
        repo.save(tx)

    cmd_recurring = [
        sys.executable,
        "-m",
        "src.cli",
        "recurring",
        "--db",
        str(db_file),
    ]
    res = subprocess.run(cmd_recurring, capture_output=True, text=True)
    assert res.returncode == 0, f"Recurring failed: {res.stderr}"
    assert "RECURRING EXPENSES & SUBSCRIPTIONS" in res.stdout
    assert "Netflix" in res.stdout
    assert "ENTERTAINMENT" in res.stdout
    assert "55.90" in res.stdout
    assert "3" in res.stdout  # 3 occurrences
    assert "Total Subscriptions:  1 active" in res.stdout


def test_cli_recurring_in_process_empty_db(tmp_path, capsys):
    """Test CLI recurring in-process on empty database."""
    from src.cli import main

    db_file = tmp_path / "cli_recurring_empty.db"
    exit_code = main(["recurring", "--db", str(db_file)])
    assert exit_code == 0
    captured = capsys.readouterr()
    assert "RECURRING EXPENSES & SUBSCRIPTIONS" in captured.out
    assert "No recurring expenses detected." in captured.out



