# 0003 — Padrão Composite / Decorator para Fallback de Classificação sem Acoplamento entre Adapters

## Status: accepted

Para atender ao ADR-0002 (fallback resiliente de LLM para regras heurísticas) e ao mesmo tempo satisfazer estritamente o RNF-01 (*"Nenhum adapter pode importar outro adapter diretamente"*), a classificação resiliente é implementada através do padrão Composite / Decorator.

Criamos a classe `FallbackMerchantClassifier` como um adapter que implementa `MerchantClassifierPort` e recebe duas instâncias da mesma porta via injeção de dependência: `primary: MerchantClassifierPort` e `fallback: MerchantClassifierPort`. O adapter primário (`ClaudeMerchantClassifier`) comunica-se exclusivamente com a API externa da Anthropic, enquanto o fallback (`HeuristicMerchantClassifier`) executa regras determinísticas locais. Se o primário falhar por falta de credenciais, timeout ou erro de rede, o composite delega transparentemente a execução ao fallback com log estruturado, garantindo isolamento absoluto entre adapters.
