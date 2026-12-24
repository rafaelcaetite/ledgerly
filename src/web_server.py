"""JSON API over the ledger, built on the standard library http.server.

It has no authentication, so it only listens on localhost and only answers
browser requests coming from pages served by localhost.
"""

from decimal import Decimal
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, HTTPServer
import io
import json
import logging
import os
import re
import sys
from typing import Any, Callable, Dict, List
import urllib.parse
import uuid
from datetime import datetime, timezone

from src.adapters.classification.claude_classifier import ClaudeMerchantClassifier
from src.adapters.classification.fallback_classifier import FallbackMerchantClassifier
from src.adapters.classification.heuristic_classifier import HeuristicMerchantClassifier
from src.adapters.ingestion.csv_source import CsvTransactionSource
from src.adapters.ingestion.ofx_source import OfxTransactionSource
from src.adapters.persistence.sqlite_repository import SqliteTransactionRepository
from src.adapters.synthesis.synthetic_financial_generator import SyntheticFinancialGenerator
from src.domain.entities import (
    MerchantMemoryRule,
    SpendCategory,
)
from src.ports.merchant_classifier import MerchantClassifierPort
from src.services.benchmark_service import BenchmarkService
from src.services.pipeline_service import PipelineService

logger = logging.getLogger("ledgerly.web")

_MAX_BODY_BYTES = 10 * 1024 * 1024
_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}


class BadRequest(ValueError):
    """Client sent input the API cannot use."""


def _int_param(query: Dict[str, Any], name: str, default: int, low: int, high: int) -> int:
    raw = query.get(name, [str(default)])[0]
    try:
        value = int(raw)
    except ValueError:
        raise BadRequest(f"{name} must be an integer") from None
    if not low <= value <= high:
        raise BadRequest(f"{name} must be between {low} and {high}")
    return value


def _text_field(data: Dict[str, Any], name: str, default: str = "") -> str:
    value = data.get(name, default)
    if not isinstance(value, str):
        raise BadRequest(f"{name} must be a string")
    return value.strip()


def _format_brl(value: Decimal) -> str:
    return f"{value:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")


def create_handler(db_path: str = "ledgerly.db") -> type:
    """Factory creating a request handler bound to the specified SQLite database."""

    class LedgerlyHttpHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            # Suppress noisy standard request logging in test/dev
            pass

        def _has_foreign_origin(self) -> bool:
            origin = self.headers.get("Origin")
            return origin is not None and urllib.parse.urlparse(origin).hostname not in _LOCAL_HOSTS

        def _send_cors_headers(self) -> None:
            origin = self.headers.get("Origin")
            if origin and not self._has_foreign_origin():
                self.send_header("Access-Control-Allow-Origin", origin)
                self.send_header("Vary", "Origin")
                self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
                self.send_header("Access-Control-Allow-Headers", "Content-Type")

        def _dispatch(self, route: Callable[[], None]) -> None:
            """Run a route, turning invalid input into a 400 instead of a dropped connection."""
            if self._has_foreign_origin():
                self._send_json(HTTPStatus.FORBIDDEN, {"error": "Origin not allowed"})
                return
            try:
                route()
            except BadRequest as e:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(e)})

        def _read_body(self) -> bytes:
            try:
                length = int(self.headers.get("Content-Length", 0))
            except ValueError:
                raise BadRequest("Invalid Content-Length") from None
            if not 0 <= length <= _MAX_BODY_BYTES:
                raise BadRequest(f"Body must have at most {_MAX_BODY_BYTES} bytes")
            return self.rfile.read(length)

        def _read_json(self) -> Dict[str, Any]:
            body = self._read_body()
            try:
                data = json.loads(body)
            except ValueError:
                raise BadRequest("Body must be valid JSON") from None
            if not isinstance(data, dict):
                raise BadRequest("Body must be a JSON object")
            return data

        def _send_json(self, status: int, data: Any) -> None:
            """Send serialized JSON response with CORS headers."""
            payload = json.dumps(data, default=str).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self._send_cors_headers()
            self.end_headers()
            self.wfile.write(payload)

        def do_OPTIONS(self) -> None:
            """Handle CORS pre-flight requests."""
            self.send_response(HTTPStatus.NO_CONTENT)
            self._send_cors_headers()
            self.end_headers()

        def do_GET(self) -> None:
            self._dispatch(self._route_get)

        def do_POST(self) -> None:
            self._dispatch(self._route_post)

        def _route_get(self) -> None:
            """Handle GET requests for API status and REST endpoints."""
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            query = urllib.parse.parse_qs(parsed.query)

            if path in ("/", "/api"):
                self._send_json(HTTPStatus.OK, {
                    "service": "Ledgerly REST API Engine",
                    "status": "online",
                    "endpoints": [
                        "/api/overview",
                        "/api/analytics",
                        "/api/recurring",
                        "/api/accounts",
                        "/api/transactions",
                        "/api/learning/pending",
                        "/api/learning/memories",
                        "/api/learning/teach",
                        "/api/learning/skip",
                        "/api/ingest",
                        "/api/benchmark",
                    ],
                })
            elif path == "/api/overview":
                self._handle_get_overview()
            elif path == "/api/analytics":
                self._handle_get_analytics(query)
            elif path == "/api/recurring":
                self._handle_get_recurring()
            elif path == "/api/accounts":
                self._handle_get_accounts()
            elif path == "/api/transactions":
                self._handle_get_transactions(query)
            elif path == "/api/learning/pending":
                self._handle_get_learning_pending()
            elif path == "/api/learning/memories":
                self._handle_get_learning_memories()
            else:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Endpoint not found"})

        def _route_post(self) -> None:
            """Handle POST requests for statement ingestion and AI active learning."""
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path

            if path == "/api/ingest":
                self._handle_post_ingest()
            elif path == "/api/learning/teach":
                self._handle_post_learning_teach()
            elif path == "/api/learning/skip":
                self._handle_post_learning_skip()
            elif path == "/api/benchmark":
                self._handle_post_benchmark()
            else:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Endpoint not found"})

        def _handle_get_overview(self) -> None:
            """Return totals, spending in the latest month with data, and recent transactions."""
            repo = SqliteTransactionRepository(database_path=db_path)
            total_credits = Decimal("0.00")
            total_debits = Decimal("0.00")
            debits_by_month: Dict[str, Decimal] = {}
            recent_txs = []

            try:
                with repo.get_connection() as conn:
                    cursor = conn.cursor()
                    try:
                        cursor.execute("SELECT type, amount, posted_at FROM transactions")
                        for row in cursor.fetchall():
                            amt = Decimal(row["amount"])
                            if row["type"] == "CREDIT":
                                total_credits += amt
                            else:
                                total_debits += amt
                                month = row["posted_at"][:7]
                                debits_by_month[month] = debits_by_month.get(month, Decimal("0.00")) + amt

                        cursor.execute(
                            """
                            SELECT id, source_account, merchant_name, category, posted_at, amount, type, raw_description, merchant_confidence
                            FROM transactions
                            ORDER BY posted_at DESC
                            LIMIT 15
                            """
                        )
                        for r in cursor.fetchall():
                            recent_txs.append({
                                "id": r["id"],
                                "account": r["source_account"],
                                "merchant_name": r["merchant_name"],
                                "raw_description": r["raw_description"],
                                "category": r["category"],
                                "posted_at": r["posted_at"][:10],
                                "amount": f"{Decimal(r['amount']):.2f}",
                                "type": r["type"],
                                "confidence": float(r["merchant_confidence"]),
                            })
                    finally:
                        cursor.close()

                balance = total_credits - total_debits
                latest_month = max(debits_by_month, default=None)
                monthly_spent = debits_by_month[latest_month] if latest_month else Decimal("0.00")

                self._send_json(HTTPStatus.OK, {
                    "month": latest_month,
                    "monthly_spent": _format_brl(monthly_spent),
                    "monthly_spent_short": f"{monthly_spent / 1000:.1f}k",
                    "total_spent": str(total_debits),
                    "balance": _format_brl(balance),
                    "balance_short": f"{balance / 1000:.1f}k",
                    "total_debits": str(total_debits),
                    "total_credits": str(total_credits),
                    "transactions": recent_txs,
                })
            except Exception as e:
                logger.exception("Request to %s failed", self.path)
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(e)})

        def _handle_get_analytics(self, query: Dict[str, Any]) -> None:
            """Retrieve monthly spending aggregated by SpendCategory."""
            today = datetime.now(timezone.utc)
            month = _int_param(query, "month", today.month, 1, 12)
            year = _int_param(query, "year", today.year, 1900, 9998)

            repo = SqliteTransactionRepository(database_path=db_path)
            try:
                spending = repo.get_spending_by_category(month=month, year=year)
                total = sum(spending.values(), Decimal("0.00"))

                breakdown = []
                for cat, amt in sorted(spending.items(), key=lambda item: item[1], reverse=True):
                    pct = float((amt / total) * 100) if total > 0 else 0.0
                    breakdown.append({
                        "category": cat.value,
                        "amount": f"{amt:.2f}",
                        "percentage": round(pct, 1),
                    })

                self._send_json(HTTPStatus.OK, {
                    "month": month,
                    "year": year,
                    "total": _format_brl(total),
                    "breakdown": breakdown,
                })
            except Exception as e:
                logger.exception("Request to %s failed", self.path)
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(e)})

        def _handle_get_recurring(self) -> None:
            """Retrieve detected recurring expenses and subscriptions."""
            repo = SqliteTransactionRepository(database_path=db_path)
            try:
                recurring = repo.get_recurring_expenses(min_occurrences=2)
                total_monthly = sum((r.average_amount for r in recurring), Decimal("0.00"))

                items = [
                    {
                        "merchant_name": r.merchant_name,
                        "category": r.category.value,
                        "average_amount": f"{r.average_amount:.2f}",
                        "occurrences": r.occurrences,
                        "average_interval_days": r.average_interval_days,
                        "confidence": r.confidence,
                    }
                    for r in recurring
                ]

                self._send_json(HTTPStatus.OK, {
                    "total_monthly": _format_brl(total_monthly),
                    "items": items,
                })
            except Exception as e:
                logger.exception("Request to %s failed", self.path)
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(e)})

        def _handle_get_accounts(self) -> None:
            """Retrieve connected bank accounts with balance and transaction counts."""
            repo = SqliteTransactionRepository(database_path=db_path)
            accounts_map: Dict[str, Dict[str, Any]] = {}

            try:
                with repo.get_connection() as conn:
                    cursor = conn.cursor()
                    try:
                        cursor.execute(
                            """
                            SELECT source_account, type, amount, posted_at
                            FROM transactions
                            ORDER BY posted_at ASC
                            """
                        )
                        for r in cursor.fetchall():
                            acc_id = r["source_account"] or "conta_padrao"
                            if acc_id not in accounts_map:
                                name = acc_id.replace("_", " ").title()
                                accounts_map[acc_id] = {
                                    "id": acc_id,
                                    "name": name,
                                    "institution": "Nubank" if "nubank" in acc_id.lower() else "Banco Inter" if "inter" in acc_id.lower() else "Itaú" if "itau" in acc_id.lower() else "Banco Digital",
                                    "balance": Decimal("0.00"),
                                    "tx_count": 0,
                                    "last_activity": r["posted_at"][:10],
                                }
                            acc = accounts_map[acc_id]
                            acc["tx_count"] += 1
                            amt = Decimal(r["amount"])
                            if r["type"] == "CREDIT":
                                acc["balance"] += amt
                            else:
                                acc["balance"] -= amt
                            acc["last_activity"] = r["posted_at"][:10]
                    finally:
                        cursor.close()

                result = []
                for acc in accounts_map.values():
                    bal = acc["balance"]
                    bal_str = _format_brl(bal)
                    result.append({
                        "id": acc["id"],
                        "name": acc["name"],
                        "institution": acc["institution"],
                        "tx_count": acc["tx_count"],
                        "balance": bal_str,
                        "last_activity": acc["last_activity"],
                    })

                self._send_json(HTTPStatus.OK, {"accounts": result})
            except Exception as e:
                logger.exception("Request to %s failed", self.path)
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(e)})

        def _handle_get_transactions(self, query: Dict[str, Any]) -> None:
            """Retrieve full transaction list with search and filters."""
            repo = SqliteTransactionRepository(database_path=db_path)
            limit = _int_param(query, "limit", 100, 1, 1000)
            search = query.get("search", [""])[0].strip().lower()
            category_filter = query.get("category", [""])[0].strip()
            type_filter = query.get("type", [""])[0].strip().upper()

            try:
                with repo.get_connection() as conn:
                    cursor = conn.cursor()
                    try:
                        sql = """
                            SELECT id, source_account, merchant_name, category, posted_at, amount, type, raw_description, merchant_confidence
                            FROM transactions
                            WHERE 1=1
                        """
                        params: List[Any] = []
                        if category_filter:
                            sql += " AND category = ?"
                            params.append(category_filter)
                        if type_filter in ("DEBIT", "CREDIT"):
                            sql += " AND type = ?"
                            params.append(type_filter)
                        if search:
                            sql += " AND (LOWER(merchant_name) LIKE ? OR LOWER(raw_description) LIKE ?)"
                            params.append(f"%{search}%")
                            params.append(f"%{search}%")

                        sql += " ORDER BY posted_at DESC LIMIT ?"
                        params.append(limit)

                        cursor.execute(sql, params)
                        txs = []
                        for r in cursor.fetchall():
                            txs.append({
                                "id": r["id"],
                                "account": r["source_account"],
                                "merchant_name": r["merchant_name"],
                                "raw_description": r["raw_description"],
                                "category": r["category"],
                                "posted_at": r["posted_at"][:10],
                                "amount": f"{Decimal(r['amount']):.2f}",
                                "type": r["type"],
                                "confidence": float(r["merchant_confidence"]),
                            })
                        self._send_json(HTTPStatus.OK, {"transactions": txs})
                    finally:
                        cursor.close()
            except Exception as e:
                logger.exception("Request to %s failed", self.path)
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(e)})

        def _handle_get_learning_pending(self) -> None:
            """Return transactions requiring user guidance/labels (e.g. unmapped Pix or low confidence)."""
            repo = SqliteTransactionRepository(database_path=db_path)
            try:
                with repo.get_connection() as conn:
                    cursor = conn.cursor()
                    try:
                        cursor.execute(
                            """
                            SELECT id, raw_description, merchant_name, category, amount, type, posted_at, merchant_confidence
                            FROM transactions
                            WHERE (merchant_confidence < 0.90 OR category = 'UNCATEGORIZED' OR UPPER(raw_description) LIKE '%PIX%')
                            ORDER BY posted_at DESC
                            LIMIT 15
                            """
                        )
                        pending = []
                        seen_descriptions = set()
                        for r in cursor.fetchall():
                            raw_desc = r["raw_description"]
                            if raw_desc in seen_descriptions:
                                continue
                            seen_descriptions.add(raw_desc)

                            # Extract counterparty from PIX description
                            counterparty = raw_desc
                            upper_desc = raw_desc.upper()
                            if "PIX" in upper_desc:
                                cp = re.sub(
                                    r"^(PIX\s+TRANSF|PIX\s+ENVIADO|PIX\s+RECEBIDO|PIX\s+PAGAMENTO|PIX)\s*",
                                    "",
                                    raw_desc,
                                    flags=re.IGNORECASE,
                                ).strip()
                                if cp:
                                    counterparty = cp

                            # Detect repeating monthly transfer patterns for smart label suggestion
                            cursor.execute(
                                """
                                SELECT posted_at, amount FROM transactions
                                WHERE INSTR(UPPER(raw_description), ?) > 0
                                ORDER BY posted_at DESC
                                LIMIT 5
                                """,
                                (counterparty.upper(),),
                            )
                            history = cursor.fetchall()
                            is_recurring = False
                            pattern_reason = None
                            suggested_label = counterparty
                            suggested_cat = r["category"]

                            if len(history) >= 2:
                                amounts = [float(h["amount"]) for h in history]
                                avg_amt = sum(amounts) / len(amounts)
                                if all(abs(a - avg_amt) / max(avg_amt, 1) < 0.20 for a in amounts):
                                    is_recurring = True
                                    pattern_reason = f"Valor similar (~R$ {avg_amt:.2f}) em {len(amounts)} lançamentos"
                                    if avg_amt >= 800:
                                        suggested_label = "Aluguel / Moradia"
                                        suggested_cat = "HOUSING"
                                    elif avg_amt <= 250:
                                        suggested_label = "Personal / Academia"
                                        suggested_cat = "HEALTH"
                                    else:
                                        suggested_label = "Mensalidade / Parcela"
                                        suggested_cat = "SERVICES"

                            pending.append({
                                "id": r["id"],
                                "raw_description": raw_desc,
                                "counterparty": counterparty,
                                "current_merchant": r["merchant_name"],
                                "suggested_category": suggested_cat,
                                "suggested_label": suggested_label,
                                "is_recurring": is_recurring,
                                "pattern_reason": pattern_reason,
                                "amount": f"{Decimal(r['amount']):.2f}",
                                "type": r["type"],
                                "posted_at": r["posted_at"][:10],
                                "confidence": float(r["merchant_confidence"]),
                            })
                        self._send_json(HTTPStatus.OK, {"pending": pending, "total": len(pending)})
                    finally:
                        cursor.close()
            except Exception as e:
                logger.exception("Request to %s failed", self.path)
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(e)})

        def _handle_get_learning_memories(self) -> None:
            """Return all active learning rules taught to the AI."""
            repo = SqliteTransactionRepository(database_path=db_path)
            try:
                rules = repo.get_memory_rules()
                result = [
                    {
                        "id": r.id,
                        "pattern": r.pattern,
                        "canonical_merchant": r.canonical_merchant,
                        "category": r.category.value,
                        "user_label": r.user_label,
                        "match_count": r.match_count,
                        "created_at": r.created_at.strftime("%Y-%m-%d"),
                    }
                    for r in rules
                ]
                self._send_json(HTTPStatus.OK, {"memories": result, "total": len(result)})
            except Exception as e:
                logger.exception("Request to %s failed", self.path)
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(e)})

        def _handle_post_learning_teach(self) -> None:
            """Learn a new pattern and reclassify matching transactions."""
            data = self._read_json()

            pattern = _text_field(data, "pattern").upper()
            canonical_merchant = _text_field(data, "canonical_merchant")
            category_str = _text_field(data, "category", "SERVICES")
            user_label = _text_field(data, "user_label", canonical_merchant)

            if not pattern:
                raise BadRequest("pattern is required")
            try:
                spend_cat = SpendCategory(category_str)
            except ValueError:
                raise BadRequest(f"Unknown category: {category_str}") from None

            repo = SqliteTransactionRepository(database_path=db_path)
            rule_id = f"rule_{uuid.uuid4().hex[:8]}"
            rule = MerchantMemoryRule(
                id=rule_id,
                pattern=pattern,
                canonical_merchant=canonical_merchant or pattern.title(),
                category=spend_cat,
                user_label=user_label or canonical_merchant or pattern.title(),
                created_at=datetime.now(timezone.utc),
                match_count=1,
            )

            try:
                repo.save_memory_rule(rule)

                with repo.get_connection() as conn:
                    cursor = conn.cursor()
                    try:
                        cursor.execute(
                            """
                            UPDATE transactions
                            SET merchant_name = ?, category = ?, merchant_confidence = 1.0
                            WHERE INSTR(UPPER(raw_description), ?) > 0
                            """,
                            (rule.canonical_merchant, rule.category.value, pattern),
                        )
                        updated_count = cursor.rowcount
                        conn.commit()
                    finally:
                        cursor.close()

                self._send_json(HTTPStatus.OK, {
                    "success": True,
                    "message": f"Memória aprendida! {updated_count} transações atualizadas.",
                    "rule": {
                        "id": rule.id,
                        "pattern": rule.pattern,
                        "canonical_merchant": rule.canonical_merchant,
                        "category": rule.category.value,
                        "user_label": rule.user_label,
                    }
                })
            except Exception as e:
                logger.exception("Request to %s failed", self.path)
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(e)})

        def _handle_post_learning_skip(self) -> None:
            """Mark transaction as 'UNCATEGORIZED' (Sem grupo) when user chooses 'Não lembro'."""
            data = self._read_json()
            transaction_id = _text_field(data, "transaction_id")
            raw_desc = _text_field(data, "raw_description")
            if not transaction_id and not raw_desc:
                raise BadRequest("transaction_id or raw_description is required")

            repo = SqliteTransactionRepository(database_path=db_path)
            try:
                with repo.get_connection() as conn:
                    cursor = conn.cursor()
                    try:
                        if transaction_id:
                            cursor.execute(
                                """
                                UPDATE transactions
                                SET category = 'UNCATEGORIZED', merchant_confidence = 1.0
                                WHERE id = ?
                                """,
                                (transaction_id,),
                            )
                        elif raw_desc:
                            cursor.execute(
                                """
                                UPDATE transactions
                                SET category = 'UNCATEGORIZED', merchant_confidence = 1.0
                                WHERE raw_description = ?
                                """,
                                (raw_desc,),
                            )
                        conn.commit()
                        self._send_json(HTTPStatus.OK, {"success": True, "message": "Lançamento mantido sem grupo."})
                    finally:
                        cursor.close()
            except Exception as e:
                logger.exception("Request to %s failed", self.path)
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(e)})

        def _handle_post_ingest(self) -> None:
            """Process uploaded statement file (CSV or OFX)."""
            raw_body = self._read_body()

            # Simple multipart/form-data parser for single file upload
            content_type = self.headers.get("Content-Type", "")
            file_content = ""
            file_name = "upload.csv"
            account = "default_account"

            if "multipart/form-data" in content_type:
                _, _, boundary = content_type.partition("boundary=")
                boundary = boundary.split(";")[0].strip().strip('"')
                if not boundary:
                    raise BadRequest("multipart body without boundary")
                parts = raw_body.split(b"--" + boundary.encode())
                for part in parts:
                    if b'filename="' in part:
                        header_end = part.find(b"\r\n\r\n")
                        header_data = part[:header_end].decode("utf-8", errors="replace")
                        if 'filename="' in header_data:
                            file_name = header_data.split('filename="')[1].split('"')[0]
                        file_bytes = part[header_end + 4 :].rstrip(b"\r\n")
                        try:
                            file_content = file_bytes.decode("utf-8-sig")
                        except UnicodeDecodeError:
                            file_content = file_bytes.decode("latin-1")
                    elif b'name="account"' in part:
                        header_end = part.find(b"\r\n\r\n")
                        account = part[header_end + 4 :].rstrip(b"\r\n").decode("utf-8").strip()
            else:
                try:
                    payload = json.loads(raw_body)
                    if not isinstance(payload, dict):
                        raise BadRequest("Body must be a JSON object")
                    file_content = _text_field(payload, "content")
                    file_name = _text_field(payload, "filename", "upload.csv")
                    account = _text_field(payload, "account", "default_account")
                except (json.JSONDecodeError, UnicodeDecodeError):
                    file_content = raw_body.decode("utf-8-sig", errors="replace")

            if not file_content.strip():
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Empty or invalid statement content."})
                return

            # Source selection
            source = OfxTransactionSource() if file_name.lower().endswith(".ofx") else CsvTransactionSource()
            classifier = HeuristicMerchantClassifier()
            repo = SqliteTransactionRepository(database_path=db_path)
            pipeline = PipelineService(source=source, classifier=classifier, repository=repo)

            try:
                # A plain string without line breaks would be opened as a file path
                result = pipeline.run(source=io.StringIO(file_content), source_account=account)
                self._send_json(HTTPStatus.OK, {
                    "success": True,
                    "total_read": result.total_read,
                    "total_persisted": result.total_persisted,
                    "total_duplicates": result.total_duplicates,
                })
            except Exception as e:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(e)})

        def _handle_post_benchmark(self) -> None:
            """Run AI benchmark evaluation with synthetic transactions."""
            data = self._read_json()
            try:
                count = int(data.get("count", 50))
                noise = float(data.get("noise", 0.2))
            except (TypeError, ValueError, OverflowError):
                raise BadRequest("count and noise must be numbers") from None
            if not 1 <= count <= 5000 or not 0.0 <= noise <= 1.0:
                raise BadRequest("count must be between 1 and 5000 and noise between 0 and 1")
            classifier_name = data.get("classifier", "heuristic")

            if classifier_name == "claude" and os.environ.get("ANTHROPIC_API_KEY"):
                classifier: MerchantClassifierPort = ClaudeMerchantClassifier()
            elif classifier_name == "fallback" and os.environ.get("ANTHROPIC_API_KEY"):
                classifier = FallbackMerchantClassifier(
                    primary=ClaudeMerchantClassifier(),
                    fallback=HeuristicMerchantClassifier(),
                )
            else:
                classifier = HeuristicMerchantClassifier()

            generator = SyntheticFinancialGenerator(seed=42)
            service = BenchmarkService(generator=generator, classifier=classifier)

            try:
                report = service.run_benchmark(count=count, noise_level=noise)
                self._send_json(HTTPStatus.OK, {
                    "total_samples": report.total_samples,
                    "accuracy": report.accuracy,
                    "average_latency_ms": report.average_latency_ms,
                    "precision_by_category": {k.value: v for k, v in report.precision_by_category.items()},
                    "recall_by_category": {k.value: v for k, v in report.recall_by_category.items()},
                })
            except Exception as e:
                logger.exception("Request to %s failed", self.path)
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(e)})

    return LedgerlyHttpHandler


def run_server(port: int = 8000, db_path: str = "ledgerly.db") -> None:
    """Launch local HTTP server on specified port."""
    handler_class = create_handler(db_path=db_path)
    server = HTTPServer(("127.0.0.1", port), handler_class)
    print(f"Ledgerly API on http://localhost:{port} (database: {db_path}). Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping Ledgerly API...")
        server.server_close()


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
    db_path = sys.argv[2] if len(sys.argv) > 2 else "ledgerly.db"
    run_server(port=port, db_path=db_path)
