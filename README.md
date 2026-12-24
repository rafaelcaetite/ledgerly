# Ledgerly

Imports bank statements (CSV and OFX), assigns a merchant and a category to each transaction, stores everything in SQLite and reports monthly spending and recurring bills.

I built it because Brazilian bank statements are hard to read: each bank exports a different layout, and descriptions arrive as `PAG*PADARIA ESTRELA -102` or `UBR* TRIP`.

The runtime uses only the Python 3.12 standard library.

## Running

```bash
git clone https://github.com/rafaelcaetite/ledgerly.git
cd ledgerly
python3.12 -m venv .venv
source .venv/bin/activate
```

The repository includes two sample statements:

```bash
python -m src.cli ingest --file tests/fixtures/sample_nubank.csv --account nubank --classifier heuristic
python -m src.cli ingest --file tests/fixtures/sample_statement.ofx --account itau --classifier heuristic
python -m src.cli report --month 10 --year 2023
python -m src.cli recurring --min-occurrences 2
```

Each file has 10 transactions, and the October 2023 report adds up to R$ 3,371.45. Importing the same file again stores nothing new. Data goes to `ledgerly.db`; use `--db` to choose another file.

`python -m src.cli serve` starts a JSON API on `http://localhost:8000`. `GET /` lists the endpoints.

### Classifying with Claude

`--classifier` accepts three values:

- `heuristic`: local regex rules, no network access.
- `claude`: sends the descriptions to the Anthropic API in batches of 50. Needs `ANTHROPIC_API_KEY`.
- `fallback` (default): tries Claude and uses the rules if there is no key or the call fails.

With `claude` or `fallback` and a key set, the text of each transaction leaves your machine.

## Tests

```bash
pip install -r requirements-dev.txt
pytest --cov=src
ruff check .
mypy src
```

234 tests pass with 90% line coverage. Calls to the Anthropic API are mocked.

`python -m src.cli benchmark --count 2000` generates labelled transactions with noise and measures the classifier. The rules get 95.0% of the categories right with the default seed. The generator uses merchants the rules already know, so this measures resistance to noise and not accuracy on a real statement.

## Design

```
src/domain/      entities, validation and recurring expense detection
src/ports/       interfaces for source, classifier, generator and repository
src/adapters/    CSV, OFX, Claude, regex rules, SQLite, synthetic data
src/services/    import pipeline and benchmark
src/cli.py       command line
src/web_server.py  JSON API
```

- Transaction IDs are a SHA-256 of account, date, amount, type and description, because CSV exports have no ID. Identical lines in one file are numbered, so two equal bus fares on the same day are both kept.
- Amounts are `Decimal` in Python and text with two decimals in SQLite, so sums do not go through floating point.
- The fallback is a classifier that wraps two others. Neither the Claude adapter nor the rules know about each other.
- The API has no login. It listens only on localhost and refuses browser requests from other sites.

The reasoning is in [docs/adr](docs/adr) (in Portuguese).

## Limitations

- In a CSV without a type column, a positive amount counts as spending unless the description has a word such as `SALARIO` or `PIX RECEBIDO`. That fits card bills; in account statements an unusual credit can be read as a debit.
- If two partial statements each contain one of two identical lines, the second is treated as a duplicate.
- Recurring detection only looks for intervals close to 30 days.
- Learned merchant rules can only be created through the API.
- The Claude path was tested with mocked responses after the last model change, not against the live API.
