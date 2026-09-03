"""Synthetic financial transaction generator adapter simulating realistic Brazilian consumption."""

from datetime import datetime, timedelta, timezone
from decimal import Decimal
import random
from typing import Dict, List, Optional, Sequence, Tuple

from src.domain.entities import (
    RawTransaction,
    SpendCategory,
    SyntheticTransaction,
    TransactionType,
)
from src.ports.synthetic_generator import SyntheticGeneratorPort

# Acquirer and payment processing prefixes common in Brazilian card statements
_PREFIXES: Sequence[str] = (
    "PAG*",
    "PAGSEGURO*",
    "SQ *",
    "MP*",
    "MERCADOPAGO*",
    "IFOOD*",
    "UBR*",
    "STONE*",
    "CIELO*",
    "REDE*",
)

# Acquirer terminal and location suffixes
_SUFFIXES: Sequence[str] = (
    "-TERM01",
    "-TERM02",
    "*POS04",
    " BR",
    " SAO PAULO",
    " RIO DE JANEIR",
    " - 102",
    " #4928",
    " 01/03",
    " SP BR",
)

# Common Brazilian account identifiers
_ACCOUNTS: Sequence[str] = (
    "nubank_checking",
    "itau_credit",
    "bradesco_cc",
    "inter_account",
    "santander_card",
)

# Log-normal distribution parameters (mu, sigma) by category for Brazilian Real (BRL)
_AMOUNT_DISTRIBUTIONS: Dict[SpendCategory, Tuple[float, float]] = {
    SpendCategory.FOOD_AND_DINING: (3.8, 0.6),    # Median ~ R$ 45, 95% ~ R$ 15 - R$ 150
    SpendCategory.TRANSPORTATION: (3.2, 0.5),     # Median ~ R$ 25, 95% ~ R$ 10 - R$ 70
    SpendCategory.HOUSING: (7.2, 0.4),            # Median ~ R$ 1340, 95% ~ R$ 600 - R$ 3000
    SpendCategory.UTILITIES: (4.8, 0.4),          # Median ~ R$ 120, 95% ~ R$ 55 - R$ 260
    SpendCategory.HEALTH: (4.3, 0.6),             # Median ~ R$ 75, 95% ~ R$ 25 - R$ 240
    SpendCategory.ENTERTAINMENT: (3.6, 0.5),      # Median ~ R$ 37, 95% ~ R$ 15 - R$ 100
    SpendCategory.SHOPPING: (4.7, 0.7),           # Median ~ R$ 110, 95% ~ R$ 30 - R$ 440
    SpendCategory.SERVICES: (4.4, 0.5),           # Median ~ R$ 80, 95% ~ R$ 30 - R$ 220
    SpendCategory.INCOME: (8.0, 0.4),             # Median ~ R$ 3000, 95% ~ R$ 1300 - R$ 6500
    SpendCategory.UNCATEGORIZED: (4.0, 0.5),      # Median ~ R$ 55
}

# Templates: mapping from SpendCategory to list of (Canonical Merchant Name, [Raw Templates])
_CATEGORY_TEMPLATES: Dict[SpendCategory, List[Tuple[str, List[str]]]] = {
    SpendCategory.FOOD_AND_DINING: [
        ("iFood", ["IFOOD", "IFOOD *RESTAURANTE", "IFOOD REFEICOES"]),
        ("McDonald's", ["MC DONALDS", "MCDONALDS SHOPPING", "MC DONALD"]),
        ("Burger King", ["BURGER KING", "BURGER KING SHOPPING"]),
        ("Restaurante", ["RESTAURANTE SABOR BRASIL", "RESTAURANTE CENTRAL", "RESTAURANTE SELF SERVICE"]),
        ("Padaria", ["PADARIA CENTRAL", "PADARIA E CONFEITARIA REAL", "PADARIA DO BAIRRO"]),
        ("Bar", ["BAR E LANCHES CENTRAL", "BAR DO ZE", "ESPETINHO E BAR"]),
        ("Carrefour", ["CARREFOUR HIPER", "CARREFOUR EXPRESS", "CARREFOUR BAIRRO"]),
        ("Pão de Açúcar", ["PAO DE ACUCAR", "SUPERMERCADO PAO DE ACUCAR"]),
        ("Supermercado", ["SUPERMERCADO EXTRA", "SUPERMERCADO DIA", "MERCADO DA PRACA"]),
        ("Outback Steakhouse", ["OUTBACK STEAKHOUSE", "OUTBACK"]),
        ("Starbucks", ["STARBUCKS COFFEE", "STARBUCKS SHOPPING"]),
    ],
    SpendCategory.TRANSPORTATION: [
        ("Uber", ["UBER *TRIP", "UBER BR", "UBER PENDING"]),
        ("99", ["99APP", "99POP CORRIDA", "99 TAXI"]),
        ("Posto de Combustível", ["POSTO IPIRANGA", "AUTO POSTO SHELL", "POSTO BR DISTRIBUIDORA"]),
        ("Pedágio / Estacionamento", ["SEM PARAR PEDAGIO", "VELOE PEDAGIO", "CONECTCAR"]),
        ("Estapar", ["ESTAPAR ESTACIONAMENTO", "ESTAPAR GARAGEM"]),
    ],
    SpendCategory.HOUSING: [
        ("QuintoAndar", ["QUINTOANDAR ALUGUEL", "QUINTOANDAR BOLETO"]),
        ("Condomínio", ["CONDOMINIO EDIFICIO SOLAR", "CONDOMINIO RESIDENCIAL"]),
        ("Aluguel", ["ALUGUEL RESIDENCIAL", "PAGTO ALUGUEL APTO"]),
        ("Imobiliária", ["IMOBILIARIA SANTOS", "IMOBILIARIA CENTRAL"]),
        ("Loft", ["LOFT IMOBILIARIA", "LOFT IMOVEIS"]),
    ],
    SpendCategory.UTILITIES: [
        ("Enel", ["ENEL DISTRIBUICAO SP", "ENEL ELETRICIDADE"]),
        ("Sabesp", ["SABESP AGUA E ESGOTO", "SABESP SAO PAULO"]),
        ("Comgás", ["COMGAS GAS ENCANADO", "COMGAS"]),
        ("Telecom", ["CLARO TELECOM", "VIVO FIBRA FIXO", "TIM CELULAR", "OI MOVEL"]),
        ("CPFL", ["CPFL ENERGIA", "CPFL PAULISTA"]),
    ],
    SpendCategory.HEALTH: [
        ("Droga Raia / Drogasil", ["DROGASIL FARMACIA", "DROGA RAIA DROGARIA", "DROGA RAIA 124"]),
        ("Farmácia", ["FARMACIA PAGUE MENOS", "DROGARIA SAO PAULO", "DROGARIA PACHECO"]),
        ("Saúde", ["HOSPITAL EINSTEIN", "LABORATORIO FLEURY", "CONSULTORIO MEDICO", "UNIMED CONSULTA"]),
    ],
    SpendCategory.ENTERTAINMENT: [
        ("Netflix", ["NETFLIX.COM", "NETFLIX ENTRETENIMENTO"]),
        ("Spotify", ["SPOTIFY BRASIL", "SPOTIFY AB"]),
        ("Disney+", ["DISNEY PLUS", "DISNEY PREMIUM"]),
        ("Amazon Prime", ["AMAZON PRIME VIDEO", "AMAZON PRIME CANAL"]),
        ("HBO Max", ["HBO MAX MENSAL", "MAX STREAMING"]),
        ("Cinema", ["CINEMARK CINEMA", "CINEMA UCI", "INGRESSO COM CINEMA"]),
        ("Games", ["STEAM GAMES", "PLAYSTATION NETWORK", "NINTENDO ESHOP", "XBOX LIVE"]),
    ],
    SpendCategory.SHOPPING: [
        ("Amazon", ["AMAZON MARKETPLACE", "AMZN BRASIL", "AMAZON BR"]),
        ("Mercado Livre", ["MERCADO LIVRE COMPRA", "MERCADOLIVRE ELETRONICOS"]),
        ("Magazine Luiza", ["MAGAZINE LUIZA", "MAGALU LOJA ONLINE"]),
        ("Shopee", ["SHOPEE BRASIL", "SHOPEE COMPRAS"]),
        ("AliExpress", ["ALIEXPRESS BRASIL", "ALIEXPRESS SHOP"]),
        ("Varejo", ["ZARA BRASIL", "LOJAS RENNER", "C&A MODAS", "CENTAURO ESPORTES"]),
    ],
    SpendCategory.SERVICES: [
        ("Barbearia / Salão", ["BARBEARIA DOM PEDRO", "SALAO DE BELEZA VIP"]),
        ("Lavanderia", ["LAVANDERIA 5ASEC", "LAVANDERIA EXPRESS"]),
        ("Serviços", ["CARTORIO DE NOTAS", "OFICINA MECANICA AUTO", "CONSULTORIA TECNICA"]),
    ],
    SpendCategory.INCOME: [
        ("Salário / Pro-labore", ["SALARIO MENSAL FOLHA", "PRO-LABORE DIRETORIA", "CREDITO SALARIO"]),
        ("Rendimento Financeiro", ["RENDIMENTO APLICACAO", "DIVIDENDOS ACOES", "JCP CREDITADO"]),
        ("Transferência Recebida", ["PIX RECEBIDO JOAO SILVA", "TED RECEBIDA EMPRESA", "TRANSFERENCIA RECEBIDA"]),
    ],
}


class SyntheticFinancialGenerator(SyntheticGeneratorPort):
    """Adapter generating realistic Brazilian financial transactions with controlled noise."""

    def __init__(self, seed: Optional[int] = None) -> None:
        """Initialize generator with optional random seed for reproducibility."""
        self._rng = random.Random(seed)
        self._categories = list(_CATEGORY_TEMPLATES.keys())

    def _inject_typo(self, text: str) -> str:
        """Introduce a realistic typographical error into text."""
        if len(text) < 4:
            return text

        typo_type = self._rng.choice(["swap", "duplicate", "omit", "substitute"])
        chars = list(text)
        idx = self._rng.randint(1, len(chars) - 2)

        if typo_type == "swap":
            chars[idx], chars[idx + 1] = chars[idx + 1], chars[idx]
        elif typo_type == "duplicate":
            chars.insert(idx, chars[idx])
        elif typo_type == "omit":
            chars.pop(idx)
        elif typo_type == "substitute":
            sub_map = {"O": "0", "I": "1", "E": "3", "A": "4", "S": "5", "B": "8"}
            char_upper = chars[idx].upper()
            if char_upper in sub_map:
                chars[idx] = sub_map[char_upper]
            else:
                chars[idx] = self._rng.choice("ABCDEFGHIJKLMNOPQRSTUVWXYZ")

        result = "".join(chars).strip()
        return result if result else text

    def _apply_noise(self, description: str, noise_level: float) -> str:
        """Apply noise transformations based on configured noise level."""
        if noise_level <= 0.0:
            return description

        # Check whether this transaction receives noise
        if self._rng.random() >= noise_level:
            return description

        desc = description

        # 1. Payment acquirer prefix injection (~65% chance when noise is applied)
        if self._rng.random() < 0.65:
            prefix = self._rng.choice(_PREFIXES)
            desc = f"{prefix}{desc}"

        # 2. Terminal suffix injection (~50% chance when noise is applied)
        if self._rng.random() < 0.50:
            suffix = self._rng.choice(_SUFFIXES)
            desc = f"{desc}{suffix}"

        # 3. Typographical errors (~35% chance when noise is applied)
        if self._rng.random() < 0.35:
            desc = self._inject_typo(desc)

        # 4. Truncation simulation (~20% chance when noise is applied)
        if len(desc) > 18 and self._rng.random() < 0.20:
            cutoff = self._rng.randint(14, len(desc) - 1)
            desc = desc[:cutoff]

        cleaned = desc.strip()
        return cleaned if cleaned else description

    def generate(
        self, count: int, noise_level: float = 0.2
    ) -> Sequence[SyntheticTransaction]:
        """Generate artificial transactions with realistic Brazilian consumption patterns.

        Args:
            count: Number of transactions to generate. Must be >= 0.
            noise_level: Probability of noise injection (0.0 to 1.0).

        Returns:
            Sequence of SyntheticTransaction instances.

        Raises:
            ValueError: If count < 0 or noise_level not in [0.0, 1.0].
        """
        if count < 0:
            raise ValueError(f"count must be non-negative, got {count}")
        if not (0.0 <= noise_level <= 1.0):
            raise ValueError(
                f"noise_level must be between 0.0 and 1.0, got {noise_level}"
            )

        if count == 0:
            return []

        base_date = datetime(2026, 9, 1, 12, 0, 0, tzinfo=timezone.utc)
        results: List[SyntheticTransaction] = []

        for _ in range(count):
            category = self._rng.choice(self._categories)
            merchants = _CATEGORY_TEMPLATES[category]
            canonical_name, templates = self._rng.choice(merchants)
            base_description = self._rng.choice(templates)

            raw_description = self._apply_noise(base_description, noise_level)

            # Amount from log-normal distribution
            mu, sigma = _AMOUNT_DISTRIBUTIONS[category]
            val = self._rng.lognormvariate(mu, sigma)
            amount = Decimal(f"{max(0.01, round(val, 2)):.2f}")

            # Transaction type
            tx_type = (
                TransactionType.CREDIT
                if category == SpendCategory.INCOME
                else TransactionType.DEBIT
            )

            # Timestamp within past 90 days in UTC
            offset_seconds = self._rng.randint(0, 90 * 86400)
            posted_at = base_date - timedelta(seconds=offset_seconds)

            source_account = self._rng.choice(_ACCOUNTS)

            raw = RawTransaction.create(
                source_account=source_account,
                posted_at=posted_at,
                amount=amount,
                type=tx_type,
                raw_description=raw_description,
            )

            results.append(
                SyntheticTransaction(
                    raw=raw,
                    ground_truth_merchant=canonical_name,
                    ground_truth_category=category,
                )
            )

        return results
