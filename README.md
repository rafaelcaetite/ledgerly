# Ledgerly

[![Python Version](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/)
[![Architecture](https://img.shields.io/badge/architecture-Hexagonal%20%2F%20Ports%20%26%20Adapters-green.svg)](#architecture)
[![Coverage](https://img.shields.io/badge/coverage-93%25-brightgreen.svg)](#testing)
[![Tests](https://img.shields.io/badge/tests-182%20passed-success.svg)](#testing)

**Ledgerly** is an open, production-grade financial transaction intelligence and analytics engine. It ingests messy bank statements (CSV and OFX), semantically enriches transactions using Claude LLM with resilient local heuristic fallback, synthesizes realistic noisy datasets for AI benchmarking, and delivers high-performance SQL financial analytics with automatic recurring expense detection.

---

## Key Features

- **Multi-Format Bank Statement Ingestion (CSV & OFX):** Resilient parsing of heterogeneous bank formats (Nubank, Itaú, Bradesco, Inter, Santander) with automatic delimiter detection, Brazilian and ISO date formats, currency signs, and graceful corruption recovery.
- **Deterministic Idempotency (ADR-0001):** SHA-256 canonical hashing across normalized transaction fields guarantees 0 duplicates upon repeated statement imports.
- **Claude LLM & Resilient Fallback (ADR-0002 & ADR-0003):** Semantic classification via Anthropic Messages API using structured JSON outputs, completely decoupled from local heuristic rules via the Composite pattern.
- **Monetary Precision & Relational Storage (ADR-0004):** Exact arithmetic using `decimal.Decimal`, avoiding IEEE-754 floating-point inaccuracies, with millisecond-speed SQLite analytics (< 15ms).
- **Synthetic Data Generator & AI Benchmark:** Realistic consumer spending synthesis with log-normal value distributions, simulated acquirer noise (`PAG*`, `SQ *`, `MP*`, `IFOOD*`), typos, and multi-class accuracy/precision/recall evaluation.
- **Recurring Expense & Subscription Detection:** Time-series clustering algorithms detecting ~30-day recurring bills (e.g., Netflix, electricity, rent) with configurable variance tolerances.

---

## Architecture

Ledgerly strictly adheres to **Hexagonal Architecture (Ports & Adapters)** and **Domain-Driven Design (DDD)** principles:

```
src/
├── domain/                      # Pure business logic (zero I/O dependencies)
│   ├── entities.py              # RawTransaction, EnrichedTransaction, CleanMerchant, etc.
│   └── exceptions.py            # Typed domain error hierarchy
├── ports/                       # Strict protocol contracts (@runtime_checkable)
│   ├── transaction_source.py    # Ingestion interface
│   ├── merchant_classifier.py   # Semantic classification interface
│   ├── synthetic_generator.py   # Benchmark synthesis interface
│   └── transaction_repo.py      # Relational storage & analytics interface
├── adapters/                    # Concrete swappable I/O implementations
│   ├── ingestion/               # csv_source.py, ofx_source.py
│   ├── classification/          # claude_classifier.py, heuristic_classifier.py, fallback_classifier.py
│   ├── synthesis/               # synthetic_financial_generator.py
│   └── persistence/             # sqlite_repository.py
├── services/                    # Application use cases
│   ├── pipeline_service.py      # Ingestion -> Classification -> Persistence orchestrator
│   └── benchmark_service.py     # AI accuracy & latency evaluation orchestrator
└── cli.py                       # Unified command-line interface
```

---

## Architectural Decision Records (ADRs)

| ADR | Title | Decision Summary |
| :--- | :--- | :--- |
| **[ADR-0001](docs/adr/0001-immutable-transactions-and-deterministic-hashing.md)** | Deterministic Hashing for Idempotency | SHA-256 hash computed from canonical normalized fields for immutable deduplication. |
| **[ADR-0002](docs/adr/0002-resilient-classification-with-heuristic-fallback.md)** | Resilient Classification & Offline Fallback | Transparent degradation to local regex heuristics when API keys are absent or offline. |
| **[ADR-0003](docs/adr/0003-composite-fallback-classifier-pattern.md)** | Composite Fallback Pattern | Prevents inter-adapter coupling by orchestrating primary and fallback classifiers via Composite. |
| **[ADR-0004](docs/adr/0004-monetary-precision-and-sqlite-serialization.md)** | Monetary Precision via Decimal | Exact 2-decimal quantized text storage in SQLite and UTC ISO-8601 timestamps. |

---

## Installation

Requires Python 3.12+.

```bash
# Clone the repository
git clone https://github.com/your-username/ledgerly.git
cd ledgerly

# Create and activate virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install testing dependencies
pip install pytest pytest-cov
```

---

## CLI Usage

Ledgerly provides an executable CLI:

### 1. Ingest Bank Statements (CSV or OFX)
```bash
# Ingest CSV statement (uses resilient fallback by default)
python -m src.cli ingest --file tests/fixtures/sample_nubank.csv --account nubank_checking

# Ingest OFX banking statement
python -m src.cli ingest --file tests/fixtures/sample_statement.ofx --account itau_checking

# Ingest using Claude LLM (requires ANTHROPIC_API_KEY)
python -m src.cli ingest --file tests/fixtures/sample_nubank.csv --account nubank_checking --classifier claude
```

### 2. View Monthly Spending Analytics Report
```bash
python -m src.cli report --month 10 --year 2023
```

### 3. Detect Recurring Expenses & Subscriptions
```bash
python -m src.cli recurring --min-occurrences 2 --tolerance-days 5 --tolerance-pct 0.05
```

### 4. Run AI Benchmark on Synthetic Transactions
```bash
python -m src.cli benchmark --count 200 --noise 0.20 --classifier heuristic
```

---

## Testing

The codebase was engineered following strict Test-Driven Development (TDD) across unit, integration, and end-to-end tests:

```bash
# Run the complete test suite with coverage
pytest -v --cov=src --cov-report=term-missing
```

### Verification Results
- **182 passed in 5.7s**
- **Test Coverage:** **93%** across all modules
- Zero external network dependencies required during testing (100% CI/CD friendly).
