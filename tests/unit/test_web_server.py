"""Tests for Ledgerly Web Server and Mobile Frontend REST endpoints."""

from datetime import datetime, timezone
from decimal import Decimal
import io
import json
from pathlib import Path
import socket
import threading
import time
from urllib.request import Request, urlopen
from urllib.error import HTTPError

import pytest

from src.adapters.persistence.sqlite_repository import SqliteTransactionRepository
from src.domain.entities import CleanMerchant, EnrichedTransaction, RawTransaction, SpendCategory, TransactionType
from src.web_server import create_handler, HTTPServer


@pytest.fixture
def test_db_path(tmp_path: Path) -> str:
    """Create and populate a temporary SQLite database for testing."""
    db_file = str(tmp_path / "test_web.db")
    repo = SqliteTransactionRepository(db_file)

    dt1 = datetime(2023, 10, 5, 10, 0, 0, tzinfo=timezone.utc)
    raw1 = RawTransaction.create("acc1", dt1, Decimal("100.00"), TransactionType.CREDIT, "Salario")
    merchant1 = CleanMerchant("Empresa X", SpendCategory.INCOME, 1.0)
    tx1 = EnrichedTransaction(raw1, merchant1, SpendCategory.INCOME, dt1)

    dt2 = datetime(2023, 10, 10, 12, 0, 0, tzinfo=timezone.utc)
    raw2 = RawTransaction.create("acc1", dt2, Decimal("49.90"), TransactionType.DEBIT, "Netflix")
    merchant2 = CleanMerchant("Netflix", SpendCategory.ENTERTAINMENT, 0.95)
    tx2 = EnrichedTransaction(raw2, merchant2, SpendCategory.ENTERTAINMENT, dt2)

    dt3 = datetime(2023, 11, 10, 12, 0, 0, tzinfo=timezone.utc)
    raw3 = RawTransaction.create("acc1", dt3, Decimal("49.90"), TransactionType.DEBIT, "Netflix")
    tx3 = EnrichedTransaction(raw3, merchant2, SpendCategory.ENTERTAINMENT, dt3)

    repo.save_batch([tx1, tx2, tx3])
    return db_file


@pytest.fixture
def running_server(test_db_path: str):
    """Run an in-process instance of the test server on an ephemeral port."""
    # Find free port
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()

    handler_class = create_handler(db_path=test_db_path)
    server = HTTPServer(("127.0.0.1", port), handler_class)

    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()
    time.sleep(0.1)

    base_url = f"http://127.0.0.1:{port}"
    yield base_url

    server.shutdown()
    server.server_close()


def test_get_api_root(running_server: str) -> None:
    """GET / serves the JSON API status."""
    with urlopen(f"{running_server}/") as res:
        assert res.status == 200
        data = json.loads(res.read().decode("utf-8"))
        assert data["service"] == "Ledgerly REST API Engine"
        assert data["status"] == "online"
        assert "/api/overview" in data["endpoints"]


def test_get_overview(running_server: str) -> None:
    """GET /api/overview returns balance and transactions."""
    with urlopen(f"{running_server}/api/overview") as res:
        assert res.status == 200
        data = json.loads(res.read().decode("utf-8"))
        assert "balance" in data
        assert "transactions" in data
        assert len(data["transactions"]) >= 2
        first_tx = data["transactions"][0]
        assert "merchant_name" in first_tx
        assert "category" in first_tx


def test_get_analytics(running_server: str) -> None:
    """GET /api/analytics returns category spending breakdown."""
    with urlopen(f"{running_server}/api/analytics?month=10&year=2023") as res:
        assert res.status == 200
        data = json.loads(res.read().decode("utf-8"))
        assert data["month"] == 10
        assert data["year"] == 2023
        assert "breakdown" in data
        assert len(data["breakdown"]) > 0


def test_get_recurring(running_server: str) -> None:
    """GET /api/recurring returns detected recurring expenses."""
    with urlopen(f"{running_server}/api/recurring") as res:
        assert res.status == 200
        data = json.loads(res.read().decode("utf-8"))
        assert "items" in data
        assert "total_monthly" in data
        assert len(data["items"]) >= 1
        assert data["items"][0]["merchant_name"] == "Netflix"


def test_post_benchmark(running_server: str) -> None:
    """POST /api/benchmark executes synthetic benchmark and returns accuracy."""
    payload = json.dumps({"count": 20, "noise": 0.1, "classifier": "heuristic"}).encode("utf-8")
    req = Request(
        f"{running_server}/api/benchmark",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urlopen(req) as res:
        assert res.status == 200
        data = json.loads(res.read().decode("utf-8"))
        assert data["total_samples"] == 20
        assert 0.0 <= data["accuracy"] <= 1.0
        assert data["average_latency_ms"] >= 0.0


def test_post_ingest_json(running_server: str) -> None:
    """POST /api/ingest processes raw CSV statement."""
    csv_sample = (
        "date,description,amount\n"
        "2023-10-15,IFOOD *RESTAURANTE,35.00\n"
        "2023-10-16,UBER *TRIP,22.50\n"
    )
    payload = json.dumps({
        "content": csv_sample,
        "filename": "statement.csv",
        "account": "test_account",
    }).encode("utf-8")

    req = Request(
        f"{running_server}/api/ingest",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urlopen(req) as res:
        assert res.status == 200
        data = json.loads(res.read().decode("utf-8"))
        assert data["total_read"] == 2
        assert data["total_persisted"] == 2


def test_not_found_endpoint(running_server: str) -> None:
    """GET /unknown returns 404 JSON."""
    with pytest.raises(HTTPError) as exc_info:
        urlopen(f"{running_server}/api/unknown_route")
    assert exc_info.value.code == 404
