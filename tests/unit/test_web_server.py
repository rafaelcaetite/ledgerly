"""Tests for Ledgerly Web Server and Mobile Frontend REST endpoints."""

from datetime import datetime, timezone
from decimal import Decimal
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


def _status(url: str, body: bytes | None = None, headers: dict[str, str] | None = None) -> int:
    try:
        with urlopen(Request(url, data=body, headers=headers or {})) as res:
            return res.status
    except HTTPError as e:
        return e.code


def test_overview_totals(running_server: str) -> None:
    with urlopen(f"{running_server}/api/overview") as res:
        data = json.load(res)
    assert data["month"] == "2023-11"
    assert data["monthly_spent"] == "49,90"
    assert data["total_spent"] == "99.80"
    assert data["balance"] == "0,20"


def test_overview_of_empty_database_is_zero(tmp_path) -> None:
    server = HTTPServer(("127.0.0.1", 0), create_handler(db_path=str(tmp_path / "empty.db")))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        with urlopen(f"http://127.0.0.1:{server.server_port}/api/overview") as res:
            data = json.load(res)
    finally:
        server.shutdown()
        server.server_close()
    assert data["monthly_spent"] == data["balance"] == "0,00"


@pytest.mark.parametrize(
    "path",
    [
        "/api/analytics?month=13",
        "/api/analytics?month=abc",
        "/api/transactions?limit=-1",
    ],
)
def test_invalid_query_returns_400(running_server: str, path: str) -> None:
    assert _status(running_server + path) == 400


@pytest.mark.parametrize(
    ("path", "body"),
    [
        ("/api/learning/teach", b"not json"),
        ("/api/learning/teach", b"[]"),
        ("/api/learning/teach", b'{"pattern": "X", "category": "NOPE"}'),
        ("/api/learning/teach", b'{"pattern": 5}'),
        ("/api/learning/skip", b"{}"),
        ("/api/benchmark", b'{"count": 1000000}'),
    ],
)
def test_invalid_body_returns_400(running_server: str, path: str, body: bytes) -> None:
    assert _status(running_server + path, body) == 400


def test_ingest_does_not_open_server_files(running_server: str, tmp_path) -> None:
    """Content that looks like a path is parsed as content, never read from disk."""
    secret = tmp_path / "statement.csv"
    secret.write_text("date,description,amount\n2024-01-01,SECRET,10.00\n")
    body = json.dumps({"content": str(secret)}).encode()
    assert _status(f"{running_server}/api/ingest", body) == 400


def test_only_local_pages_may_call_the_api(running_server: str) -> None:
    url = f"{running_server}/api/overview"
    assert _status(url, headers={"Origin": "https://example.com"}) == 403
    request = Request(url, headers={"Origin": "http://localhost:5173"})
    with urlopen(request) as res:
        assert res.headers["Access-Control-Allow-Origin"] == "http://localhost:5173"


def test_teach_updates_past_and_future_transactions(running_server: str) -> None:
    def post(path: str, payload: dict) -> dict:
        with urlopen(Request(running_server + path, data=json.dumps(payload).encode())) as res:
            return json.load(res)

    row = "date,description,amount\n2024-0{}-02,PIX ENVIADO JOÃO SILVA,80.00\n"
    post("/api/ingest", {"content": row.format(1)})
    taught = post(
        "/api/learning/teach",
        {"pattern": "joão silva", "canonical_merchant": "Personal", "category": "HEALTH"},
    )
    assert taught["message"].startswith("Memória aprendida! 1 ")

    post("/api/ingest", {"content": row.format(2)})
    with urlopen(f"{running_server}/api/transactions?category=HEALTH") as res:
        assert [t["merchant_name"] for t in json.load(res)["transactions"]] == ["Personal"] * 2


def test_not_found_endpoint(running_server: str) -> None:
    """GET /unknown returns 404 JSON."""
    with pytest.raises(HTTPError) as exc_info:
        urlopen(f"{running_server}/api/unknown_route")
    assert exc_info.value.code == 404


def test_multipart_ofx_upload_and_skip(running_server: str) -> None:
    ofx = Path("tests/fixtures/sample_statement.ofx").read_bytes()
    body = (
        b'--XX\r\nContent-Disposition: form-data; name="account"\r\n\r\nitau\r\n'
        b'--XX\r\nContent-Disposition: form-data; name="file"; filename="s.ofx"\r\n\r\n' + ofx + b"\r\n--XX--\r\n"
    )
    request = Request(
        f"{running_server}/api/ingest",
        data=body,
        headers={"Content-Type": 'multipart/form-data; boundary="XX"'},
    )
    with urlopen(request) as res:
        assert json.load(res)["total_persisted"] == 10

    with urlopen(f"{running_server}/api/accounts") as res:
        assert "itau" in [a["id"] for a in json.load(res)["accounts"]]

    with urlopen(f"{running_server}/api/transactions") as res:
        tx = json.load(res)["transactions"][0]
    assert _status(f"{running_server}/api/learning/skip", json.dumps({"transaction_id": tx["id"]}).encode()) == 200
    with urlopen(f"{running_server}/api/transactions?category=UNCATEGORIZED") as res:
        assert tx["id"] in [t["id"] for t in json.load(res)["transactions"]]
    with urlopen(f"{running_server}/api/learning/pending") as res:
        assert json.load(res)["total"] >= 1
