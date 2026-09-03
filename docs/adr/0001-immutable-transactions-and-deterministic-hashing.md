# 0001 — Transações Imutáveis e Geração Determinística de ID para Idempotência

## Status: accepted

Extratos bancários em CSV não possuem identificadores únicos universais. Para garantir idempotência estrita na ingestão sem depender de autoincremento ou UUIDs aleatórios que gerariam duplicatas em reimportações, o sistema calcula o identificador de `RawTransaction` como um hash determinístico SHA-256 dos campos canônicos (`source_account`, `posted_at`, `amount`, `raw_description`).

Além disso, adotamos separação estrita entre `RawTransaction` e `EnrichedTransaction` como estruturas imutáveis independentes, modelando o enriquecimento como uma transformação funcional pura para facilitar auditoria, testes determinísticos e re-classificação offline.
