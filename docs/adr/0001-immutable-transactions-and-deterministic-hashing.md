# 0001 — Transações Imutáveis e Geração Determinística de ID para Idempotência

## Status: accepted

Extratos bancários em CSV não possuem identificadores únicos universais. Para garantir idempotência estrita na ingestão sem depender de autoincremento ou UUIDs aleatórios que gerariam duplicatas em reimportações, o sistema calcula o identificador de `RawTransaction` como um hash determinístico SHA-256 dos campos canônicos (`source_account`, `posted_at`, `amount`, `type`, `raw_description`).

Linhas idênticas dentro do mesmo extrato (duas passagens de ônibus no mesmo dia, por exemplo) são despesas distintas. A partir da segunda ocorrência, o ID é derivado do hash original mais a posição da repetição, o que mantém a reimportação do mesmo arquivo idempotente. Limitação: se dois extratos parciais do mesmo dia trouxerem cada um uma das linhas iguais, a segunda será tratada como duplicata.

Além disso, adotamos separação estrita entre `RawTransaction` e `EnrichedTransaction` como estruturas imutáveis independentes, modelando o enriquecimento como uma transformação funcional pura para facilitar auditoria, testes determinísticos e re-classificação offline.
