"""Deterministic rule-based heuristic classifier adapter for Brazilian merchants."""

import re
from typing import List, Sequence, Tuple

from src.domain.entities import CleanMerchant, ClassificationResult, SpendCategory
from src.ports.merchant_classifier import MerchantClassifierPort

# Common payment acquirer prefixes to strip
_PREFIX_PATTERN = re.compile(
    r"^(PAG\*|PAGSEGURO\*|PAG\s+|SQ\s*\*|MP\*|MERCADOPAGO\*|IFOOD\*|UBR\*|STONE\*|CIELO\*|REDE\*)\s*",
    re.IGNORECASE,
)

# Trailing terminal IDs, transaction codes, or store codes to clean (e.g. -102, #4928)
_SUFFIX_PATTERN = re.compile(r"(\s*[-#]\s*\d+|\s+\d{3,})$")

# Rules list: (Pattern, Canonical Merchant Name, Category, Confidence)
_HEURISTIC_RULES: List[Tuple[re.Pattern[str], str, SpendCategory, float]] = [
    # Food & Dining
    (re.compile(r"\bIFOOD\b", re.IGNORECASE), "iFood", SpendCategory.FOOD_AND_DINING, 0.95),
    (re.compile(r"\bRAPPI\b", re.IGNORECASE), "Rappi", SpendCategory.FOOD_AND_DINING, 0.95),
    (re.compile(r"\bUBER\s*EATS\b", re.IGNORECASE), "Uber Eats", SpendCategory.FOOD_AND_DINING, 0.95),
    (re.compile(r"\bPADARIA\b", re.IGNORECASE), "Padaria", SpendCategory.FOOD_AND_DINING, 0.90),
    (re.compile(r"\bRESTAURANTE\b", re.IGNORECASE), "Restaurante", SpendCategory.FOOD_AND_DINING, 0.90),
    (re.compile(r"\bBAR\b", re.IGNORECASE), "Bar", SpendCategory.FOOD_AND_DINING, 0.85),
    (re.compile(r"\b(MC\s*DONALD|MCDONALDS)\b", re.IGNORECASE), "McDonald's", SpendCategory.FOOD_AND_DINING, 0.95),
    (re.compile(r"\bBURGER\s*KING\b", re.IGNORECASE), "Burger King", SpendCategory.FOOD_AND_DINING, 0.95),
    (re.compile(r"\bSTARBUCKS\b", re.IGNORECASE), "Starbucks", SpendCategory.FOOD_AND_DINING, 0.95),
    (re.compile(r"\bOUTBACK\b", re.IGNORECASE), "Outback Steakhouse", SpendCategory.FOOD_AND_DINING, 0.95),
    (re.compile(r"\b(PAO\s+DE\s+ACUCAR|PÃO\s+DE\s+AÇÚCAR)\b", re.IGNORECASE), "Pão de Açúcar", SpendCategory.FOOD_AND_DINING, 0.95),
    (re.compile(r"\bCARREFOUR\b", re.IGNORECASE), "Carrefour", SpendCategory.FOOD_AND_DINING, 0.90),
    (re.compile(r"\bEXTRA\b", re.IGNORECASE), "Extra Supermercados", SpendCategory.FOOD_AND_DINING, 0.85),
    (re.compile(r"\b(SUPERMERCADO|MERCADO)\b", re.IGNORECASE), "Supermercado", SpendCategory.FOOD_AND_DINING, 0.85),

    # Transportation
    (re.compile(r"\bUBER\b", re.IGNORECASE), "Uber", SpendCategory.TRANSPORTATION, 0.95),
    (re.compile(r"\b99\s*(APP|POP|TAXI)?\b", re.IGNORECASE), "99", SpendCategory.TRANSPORTATION, 0.95),
    (re.compile(r"\bCABIFY\b", re.IGNORECASE), "Cabify", SpendCategory.TRANSPORTATION, 0.95),
    (re.compile(r"\b(POSTO|IPIRANGA|SHELL|BR\s+DISTRIBUIDORA|AUTO\s+POSTO)\b", re.IGNORECASE), "Posto de Combustível", SpendCategory.TRANSPORTATION, 0.90),
    (re.compile(r"\b(SEM\s*PARAR|VELOE|CONECTCAR)\b", re.IGNORECASE), "Pedágio / Estacionamento", SpendCategory.TRANSPORTATION, 0.95),
    (re.compile(r"\bESTAPAR\b", re.IGNORECASE), "Estapar", SpendCategory.TRANSPORTATION, 0.90),

    # Utilities
    (re.compile(r"\bENEL\b", re.IGNORECASE), "Enel", SpendCategory.UTILITIES, 0.95),
    (re.compile(r"\bSABESP\b", re.IGNORECASE), "Sabesp", SpendCategory.UTILITIES, 0.95),
    (re.compile(r"\bCOMGAS\b", re.IGNORECASE), "Comgás", SpendCategory.UTILITIES, 0.95),
    (re.compile(r"\bCOPEL\b", re.IGNORECASE), "Copel", SpendCategory.UTILITIES, 0.95),
    (re.compile(r"\bCPFL\b", re.IGNORECASE), "CPFL", SpendCategory.UTILITIES, 0.95),
    (re.compile(r"\bLIGHT\b", re.IGNORECASE), "Light", SpendCategory.UTILITIES, 0.90),
    (re.compile(r"\b(CLARO|VIVO|TIM|OI)\b", re.IGNORECASE), "Telecom", SpendCategory.UTILITIES, 0.90),

    # Health
    (re.compile(r"\b(DROGASIL|DROGA\s*RAIA|RAIA)\b", re.IGNORECASE), "Droga Raia / Drogasil", SpendCategory.HEALTH, 0.95),
    (re.compile(r"\b(FARMACIA|DROGARIA|PAGUE\s*MENOS)\b", re.IGNORECASE), "Farmácia", SpendCategory.HEALTH, 0.90),
    (re.compile(r"\b(HOSPITAL|LABORATORIO|CONSULTORIO|FLEURY|UNIMED)\b", re.IGNORECASE), "Saúde", SpendCategory.HEALTH, 0.90),

    # Entertainment
    (re.compile(r"\bNETFLIX\b", re.IGNORECASE), "Netflix", SpendCategory.ENTERTAINMENT, 0.98),
    (re.compile(r"\bSPOTIFY\b", re.IGNORECASE), "Spotify", SpendCategory.ENTERTAINMENT, 0.98),
    (re.compile(r"\bDISNEY\s*\+?\b", re.IGNORECASE), "Disney+", SpendCategory.ENTERTAINMENT, 0.95),
    (re.compile(r"\bAMAZON\s*PRIME\b", re.IGNORECASE), "Amazon Prime", SpendCategory.ENTERTAINMENT, 0.95),
    (re.compile(r"\b(HBO|MAX)\b", re.IGNORECASE), "HBO Max", SpendCategory.ENTERTAINMENT, 0.95),
    (re.compile(r"\b(CINEMA|CINEMARK|INGRESSO)\b", re.IGNORECASE), "Cinema", SpendCategory.ENTERTAINMENT, 0.90),
    (re.compile(r"\b(STEAM|PLAYSTATION|NINTENDO|XBOX)\b", re.IGNORECASE), "Games", SpendCategory.ENTERTAINMENT, 0.95),

    # Shopping
    (re.compile(r"\b(AMAZON|AMZN)\b", re.IGNORECASE), "Amazon", SpendCategory.SHOPPING, 0.90),
    (re.compile(r"\b(MERCADO\s*LIVRE|MERCADOLIVRE)\b", re.IGNORECASE), "Mercado Livre", SpendCategory.SHOPPING, 0.90),
    (re.compile(r"\b(MAGAZINE\s*LUIZA|MAGALU)\b", re.IGNORECASE), "Magazine Luiza", SpendCategory.SHOPPING, 0.90),
    (re.compile(r"\bSHOPEE\b", re.IGNORECASE), "Shopee", SpendCategory.SHOPPING, 0.90),
    (re.compile(r"\bALIEXPRESS\b", re.IGNORECASE), "AliExpress", SpendCategory.SHOPPING, 0.90),
    (re.compile(r"\b(ZARA|RENNER|C&A|CENTAURO|AMERICANAS)\b", re.IGNORECASE), "Varejo", SpendCategory.SHOPPING, 0.90),

    # Services
    (re.compile(r"\b(BARBEARIA|SALAO|CABELEIREIRO)\b", re.IGNORECASE), "Barbearia / Salão", SpendCategory.SERVICES, 0.90),
    (re.compile(r"\bLAVANDERIA\b", re.IGNORECASE), "Lavanderia", SpendCategory.SERVICES, 0.90),
    (re.compile(r"\b(CARTORIO|ADVOCACIA|CONSULTORIA|OFICINA)\b", re.IGNORECASE), "Serviços", SpendCategory.SERVICES, 0.90),

    # Housing
    (re.compile(r"\b(CONDOMINIO|CONDOMÍNIO)\b", re.IGNORECASE), "Condomínio", SpendCategory.HOUSING, 0.95),
    (re.compile(r"\bALUGUEL\b", re.IGNORECASE), "Aluguel", SpendCategory.HOUSING, 0.95),
    (re.compile(r"\b(QUINTO\s*ANDAR|QUINTOANDAR)\b", re.IGNORECASE), "QuintoAndar", SpendCategory.HOUSING, 0.95),
    (re.compile(r"\bLOFT\b", re.IGNORECASE), "Loft", SpendCategory.HOUSING, 0.90),
    (re.compile(r"\bIMOBILIARIA\b", re.IGNORECASE), "Imobiliária", SpendCategory.HOUSING, 0.90),

    # Income
    (re.compile(r"\b(SALARIO|SALÁRIO|PRO-LABORE|PRÓ-LABORE)\b", re.IGNORECASE), "Salário / Pro-labore", SpendCategory.INCOME, 0.98),
    (re.compile(r"\b(RENDIMENTO|DIVIDENDOS|JCP)\b", re.IGNORECASE), "Rendimento Financeiro", SpendCategory.INCOME, 0.95),
    (re.compile(r"\b(TED\s+RECEBIDA|PIX\s+RECEBIDO|TRANSFERENCIA\s+RECEBIDA|TRANSFERÊNCIA\s+RECEBIDA)\b", re.IGNORECASE), "Transferência Recebida", SpendCategory.INCOME, 0.95),
]


class HeuristicMerchantClassifier(MerchantClassifierPort):
    """Deterministic, rule-based classifier matching common Brazilian transactions."""

    def _clean_description(self, raw_description: str) -> str:
        """Remove common acquirer prefixes and terminal suffixes."""
        cleaned = _PREFIX_PATTERN.sub("", raw_description.strip())
        cleaned = _SUFFIX_PATTERN.sub("", cleaned).strip()
        return cleaned or raw_description.strip()

    def classify(self, raw_description: str) -> ClassificationResult:
        cleaned_text = self._clean_description(raw_description)

        for pattern, canonical_name, category, confidence in _HEURISTIC_RULES:
            if pattern.search(raw_description) or pattern.search(cleaned_text):
                merchant_name = cleaned_text if len(cleaned_text) >= 3 else canonical_name
                clean_merchant = CleanMerchant(
                    name=merchant_name,
                    category=category,
                    confidence=confidence,
                )
                return ClassificationResult(
                    merchant=clean_merchant,
                    category=category,
                )

        # Fallback for unmatched descriptions
        fallback_name = cleaned_text if cleaned_text else "Unknown Merchant"
        clean_merchant = CleanMerchant(
            name=fallback_name,
            category=SpendCategory.UNCATEGORIZED,
            confidence=0.1,
        )
        return ClassificationResult(
            merchant=clean_merchant,
            category=SpendCategory.UNCATEGORIZED,
        )

    def classify_batch(
        self, raw_descriptions: Sequence[str]
    ) -> Sequence[ClassificationResult]:
        return [self.classify(desc) for desc in raw_descriptions]
