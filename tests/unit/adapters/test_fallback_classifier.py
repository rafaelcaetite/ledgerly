"""Unit tests for FallbackMerchantClassifier adapter."""

import logging
from unittest.mock import MagicMock

import pytest

from src.adapters.classification.fallback_classifier import FallbackMerchantClassifier
from src.domain.entities import CleanMerchant, ClassificationResult, SpendCategory
from src.domain.exceptions import ClassificationException
from src.ports.merchant_classifier import MerchantClassifierPort


@pytest.fixture
def mock_primary():
    return MagicMock(spec=MerchantClassifierPort)


@pytest.fixture
def mock_fallback():
    return MagicMock(spec=MerchantClassifierPort)


def test_fallback_classifier_implements_port(mock_primary, mock_fallback):
    """Verify FallbackMerchantClassifier implements MerchantClassifierPort protocol."""
    classifier = FallbackMerchantClassifier(primary=mock_primary, fallback=mock_fallback)
    assert isinstance(classifier, MerchantClassifierPort)


def test_classify_primary_success(mock_primary, mock_fallback):
    """When primary classifier succeeds, its result is returned and fallback is never called."""
    expected = ClassificationResult(
        merchant=CleanMerchant(name="Netflix", category=SpendCategory.ENTERTAINMENT, confidence=0.99),
        category=SpendCategory.ENTERTAINMENT,
    )
    mock_primary.classify.return_value = expected

    classifier = FallbackMerchantClassifier(primary=mock_primary, fallback=mock_fallback)
    result = classifier.classify("NETFLIX.COM")

    assert result == expected
    mock_primary.classify.assert_called_once_with("NETFLIX.COM")
    mock_fallback.classify.assert_not_called()


def test_classify_primary_fails_with_classification_exception_delegates_to_fallback(
    mock_primary, mock_fallback, caplog
):
    """When primary raises ClassificationException, fallback is called and a warning is logged."""
    mock_primary.classify.side_effect = ClassificationException("Anthropic API 500 error")
    expected_fallback = ClassificationResult(
        merchant=CleanMerchant(name="Netflix", category=SpendCategory.ENTERTAINMENT, confidence=0.85),
        category=SpendCategory.ENTERTAINMENT,
    )
    mock_fallback.classify.return_value = expected_fallback

    classifier = FallbackMerchantClassifier(primary=mock_primary, fallback=mock_fallback)
    with caplog.at_level(logging.WARNING):
        result = classifier.classify("NETFLIX.COM")

    assert result == expected_fallback
    mock_primary.classify.assert_called_once_with("NETFLIX.COM")
    mock_fallback.classify.assert_called_once_with("NETFLIX.COM")
    assert any("Primary classifier failed" in record.message for record in caplog.records)


def test_classify_primary_fails_with_unexpected_error_delegates_to_fallback(
    mock_primary, mock_fallback, caplog
):
    """When primary raises unexpected error (e.g. RuntimeError), fallback is called and warning logged."""
    mock_primary.classify.side_effect = RuntimeError("Unexpected internal crash")
    expected_fallback = ClassificationResult(
        merchant=CleanMerchant(name="Uber", category=SpendCategory.TRANSPORTATION, confidence=0.90),
        category=SpendCategory.TRANSPORTATION,
    )
    mock_fallback.classify.return_value = expected_fallback

    classifier = FallbackMerchantClassifier(primary=mock_primary, fallback=mock_fallback)
    with caplog.at_level(logging.WARNING):
        result = classifier.classify("UBER *TRIP")

    assert result == expected_fallback
    mock_fallback.classify.assert_called_once_with("UBER *TRIP")
    assert any("Primary classifier failed" in record.message for record in caplog.records)


def test_classify_batch_primary_success(mock_primary, mock_fallback):
    """When primary succeeds for batch, fallback is never called."""
    expected_batch = [
        ClassificationResult(
            merchant=CleanMerchant(name="Uber", category=SpendCategory.TRANSPORTATION, confidence=0.95),
            category=SpendCategory.TRANSPORTATION,
        ),
        ClassificationResult(
            merchant=CleanMerchant(name="iFood", category=SpendCategory.FOOD_AND_DINING, confidence=0.90),
            category=SpendCategory.FOOD_AND_DINING,
        ),
    ]
    mock_primary.classify_batch.return_value = expected_batch

    classifier = FallbackMerchantClassifier(primary=mock_primary, fallback=mock_fallback)
    results = classifier.classify_batch(["UBER", "IFOOD"])

    assert results == expected_batch
    mock_primary.classify_batch.assert_called_once_with(["UBER", "IFOOD"])
    mock_fallback.classify_batch.assert_not_called()


def test_classify_batch_primary_fails_delegates_to_fallback(mock_primary, mock_fallback, caplog):
    """When primary fails for batch, fallback processes the full batch and warning is logged."""
    mock_primary.classify_batch.side_effect = ClassificationException("Rate limit exceeded")
    expected_batch = [
        ClassificationResult(
            merchant=CleanMerchant(name="Uber", category=SpendCategory.TRANSPORTATION, confidence=0.85),
            category=SpendCategory.TRANSPORTATION,
        ),
        ClassificationResult(
            merchant=CleanMerchant(name="iFood", category=SpendCategory.FOOD_AND_DINING, confidence=0.85),
            category=SpendCategory.FOOD_AND_DINING,
        ),
    ]
    mock_fallback.classify_batch.return_value = expected_batch

    classifier = FallbackMerchantClassifier(primary=mock_primary, fallback=mock_fallback)
    with caplog.at_level(logging.WARNING):
        results = classifier.classify_batch(["UBER", "IFOOD"])

    assert results == expected_batch
    mock_primary.classify_batch.assert_called_once_with(["UBER", "IFOOD"])
    mock_fallback.classify_batch.assert_called_once_with(["UBER", "IFOOD"])
    assert any("Primary classifier failed for batch" in record.message for record in caplog.records)


def test_classify_batch_empty(mock_primary, mock_fallback):
    """Empty batch returns empty list without calling primary or fallback."""
    classifier = FallbackMerchantClassifier(primary=mock_primary, fallback=mock_fallback)
    results = classifier.classify_batch([])

    assert results == []
    mock_primary.classify_batch.assert_not_called()
    mock_fallback.classify_batch.assert_not_called()


def test_fallback_also_fails_propagates_exception(mock_primary, mock_fallback):
    """If primary fails and fallback also fails, the exception propagates."""
    mock_primary.classify.side_effect = ClassificationException("Primary API down")
    mock_fallback.classify.side_effect = ClassificationException("Fallback rule engine failed")

    classifier = FallbackMerchantClassifier(primary=mock_primary, fallback=mock_fallback)
    with pytest.raises(ClassificationException, match="Fallback rule engine failed"):
        classifier.classify("TEST DESC")


def test_zero_coupling_adapters_architecture():
    """Verify strictly zero direct imports of HeuristicMerchantClassifier in claude or fallback adapters."""
    import ast
    import pathlib

    for filename in ["claude_classifier.py", "fallback_classifier.py"]:
        path = pathlib.Path(f"src/adapters/classification/{filename}")
        assert path.exists(), f"{filename} does not exist"
        tree = ast.parse(path.read_text(encoding="utf-8"))

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert "heuristic_classifier" not in alias.name
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    assert "heuristic_classifier" not in node.module
                for alias in node.names:
                    assert alias.name != "HeuristicMerchantClassifier"
