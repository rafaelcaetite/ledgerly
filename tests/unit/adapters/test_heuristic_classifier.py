from src.adapters.classification.heuristic_classifier import HeuristicMerchantClassifier
from src.domain.entities import SpendCategory
from src.ports.merchant_classifier import MerchantClassifierPort


def test_heuristic_classifier_implements_port():
    classifier = HeuristicMerchantClassifier()
    assert isinstance(classifier, MerchantClassifierPort)


def test_heuristic_classifier_food():
    classifier = HeuristicMerchantClassifier()
    res = classifier.classify("PAG*Padaria Estrela")
    assert res.category == SpendCategory.FOOD_AND_DINING
    assert "PADARIA ESTRELA" in res.merchant.name.upper()
    assert res.merchant.confidence >= 0.8


def test_heuristic_classifier_transport():
    classifier = HeuristicMerchantClassifier()
    res = classifier.classify("UBER*TRIP SAO PAULO")
    assert res.category == SpendCategory.TRANSPORTATION
    assert "UBER" in res.merchant.name.upper()
    assert res.merchant.confidence >= 0.8


def test_heuristic_classifier_utilities():
    classifier = HeuristicMerchantClassifier()
    res = classifier.classify("ENEL DISTRIB SP")
    assert res.category == SpendCategory.UTILITIES
    assert "ENEL" in res.merchant.name.upper()


def test_heuristic_classifier_health():
    classifier = HeuristicMerchantClassifier()
    res = classifier.classify("DROGASIL 102")
    assert res.category == SpendCategory.HEALTH
    assert "DROGASIL" in res.merchant.name.upper()


def test_heuristic_classifier_entertainment():
    classifier = HeuristicMerchantClassifier()
    res = classifier.classify("NETFLIX.COM")
    assert res.category == SpendCategory.ENTERTAINMENT
    assert "NETFLIX" in res.merchant.name.upper()


def test_heuristic_classifier_shopping():
    classifier = HeuristicMerchantClassifier()
    res = classifier.classify("AMAZON MARKETPLACE")
    assert res.category == SpendCategory.SHOPPING
    assert "AMAZON" in res.merchant.name.upper()


def test_heuristic_classifier_services():
    classifier = HeuristicMerchantClassifier()
    res = classifier.classify("BARBEARIA DO ZE")
    assert res.category == SpendCategory.SERVICES
    assert "BARBEARIA" in res.merchant.name.upper()


def test_heuristic_classifier_housing():
    classifier = HeuristicMerchantClassifier()
    res = classifier.classify("LOFT IMOVEIS ALUGUEL")
    assert res.category == SpendCategory.HOUSING


def test_heuristic_classifier_income():
    classifier = HeuristicMerchantClassifier()
    res = classifier.classify("SALARIO EMPRESA XYZ")
    assert res.category == SpendCategory.INCOME


def test_heuristic_classifier_unknown_defaults_uncategorized():
    classifier = HeuristicMerchantClassifier()
    res = classifier.classify("ESTABELECIMENTO DESCONHECIDO 12345")
    assert res.category == SpendCategory.UNCATEGORIZED
    assert res.merchant.category == SpendCategory.UNCATEGORIZED
    assert res.merchant.confidence <= 0.5


def test_heuristic_classifier_batch():
    classifier = HeuristicMerchantClassifier()
    descriptions = [
        "IFOOD*RESTAURANTE",
        "UBER*TRIP",
        "DESCONHECIDO XYZ",
    ]
    results = classifier.classify_batch(descriptions)
    assert len(results) == 3
    assert results[0].category == SpendCategory.FOOD_AND_DINING
    assert results[1].category == SpendCategory.TRANSPORTATION
    assert results[2].category == SpendCategory.UNCATEGORIZED


def test_heuristic_classifier_cleans_acquirer_prefixes():
    classifier = HeuristicMerchantClassifier()
    res = classifier.classify("SQ *COFFEE SHOP-102")
    # SQ * should be removed, -102 should be cleaned
    assert "SQ *" not in res.merchant.name
    assert "COFFEE SHOP" in res.merchant.name.upper()
