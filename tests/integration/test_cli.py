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


def test_cli_main_in_process_other_classifier_fallback(tmp_path, capsys):
    from src.cli import main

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
            "claude",
        ]
    )
    assert exit_code == 0
    captured = capsys.readouterr()
    assert "Falling back to 'heuristic'" in captured.err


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

