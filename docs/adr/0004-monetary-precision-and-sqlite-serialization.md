# 0004 — Precisão Monetária via Decimal e Serialização Relacional no SQLite

## Status: accepted

O SQLite armazena números de ponto flutuante no padrão IEEE-754 (`REAL`), o que introduz imprecisões de arredondamento em somas e agregações contábeis (ex: `0.1 + 0.2 = 0.30000000000000004`).

Para preservar a exatidão financeira:
1. No modelo de domínio, todos os valores monetários (`amount`, `average_amount`) são tipados estritamente como `decimal.Decimal` e devem ser estritamente positivos (`amount > 0`).
2. No schema relacional do SQLite, a coluna `amount` é persistida como `TEXT` fixado em 2 casas decimais (`str(amount.quantize(Decimal('0.01')))`), sendo reconstituída deterministicamente via `Decimal(text)`.
3. Timestamps (`posted_at`, `processed_at`) são persistidos obrigatoriamente como strings ISO-8601 em UTC (`YYYY-MM-DDTHH:MM:SS.ffffffZ`), garantindo que filtros de data, ordenação cronológica e agregações temporais funcionem com precisão léxica e sem desvios de timezone.
