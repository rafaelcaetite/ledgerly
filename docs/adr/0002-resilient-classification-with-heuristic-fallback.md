# 0002 — Classificação Resiliente com Fallback Heurístico Local

## Status: accepted

Para garantir testabilidade em ambientes de integração contínua (CI/CD) e onboarding imediato de desenvolvedores sem a exigência de chaves de API pagas da Anthropic (`ANTHROPIC_API_KEY`), o adapter de classificação implementa um mecanismo de fallback transparente para um classificador heurístico local baseado em regras determinísticas.

A pipeline e a interface CLI também suportam seleção explícita do motor (`claude`, `heuristic` ou `fallback`), permitindo benchmarking comparativo e execuções estritas em produção.
