"""Unit tests for ClaudeMerchantClassifier adapter."""

import io
import json
import os
import socket
import urllib.error
import urllib.request
from unittest.mock import MagicMock, patch

import pytest

from src.adapters.classification.claude_classifier import ClaudeMerchantClassifier
from src.domain.entities import CleanMerchant, ClassificationResult, SpendCategory
from src.domain.exceptions import ClassificationException
from src.ports.merchant_classifier import MerchantClassifierPort


def _build_claude_response(content_text: str, status: int = 200) -> MagicMock:
    """Helper to mock urllib.request.urlopen returning a Claude API response."""
    payload = {
        "id": "msg_test_123",
        "type": "message",
        "role": "assistant",
        "content": [{"type": "text", "text": content_text}],
    }
    body_bytes = json.dumps(payload).encode("utf-8")

    mock_resp = MagicMock()
    mock_resp.read.return_value = body_bytes
    mock_resp.__enter__.return_value = mock_resp
    mock_resp.__exit__.return_value = None
    mock_resp.status = status
    return mock_resp


def test_claude_classifier_implements_port():
    """Verify ClaudeMerchantClassifier implements MerchantClassifierPort protocol."""
    classifier = ClaudeMerchantClassifier(api_key="test-key")
    assert isinstance(classifier, MerchantClassifierPort)


def test_missing_api_key_raises_classification_exception(monkeypatch):
    """Calling classify without API key in env or constructor raises ClassificationException."""
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    classifier = ClaudeMerchantClassifier()

    with pytest.raises(ClassificationException, match="ANTHROPIC_API_KEY"):
        classifier.classify("UBER *TRIP")


def test_empty_api_key_raises_classification_exception(monkeypatch):
    """Calling classify with empty string API key raises ClassificationException."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "   ")
    classifier = ClaudeMerchantClassifier()

    with pytest.raises(ClassificationException, match="ANTHROPIC_API_KEY"):
        classifier.classify("UBER *TRIP")


@patch("urllib.request.urlopen")
def test_classify_single_success(mock_urlopen):
    """Verify single transaction classification with valid JSON response."""
    response_json = json.dumps(
        [
            {
                "merchant_name": "Uber",
                "category": "TRANSPORTATION",
                "confidence": 0.95,
            }
        ]
    )
    mock_urlopen.return_value = _build_claude_response(response_json)

    classifier = ClaudeMerchantClassifier(api_key="valid-key")
    result = classifier.classify("UBR* TRIP SAO PAULO")

    assert isinstance(result, ClassificationResult)
    assert result.merchant.name == "Uber"
    assert result.merchant.category == SpendCategory.TRANSPORTATION
    assert result.merchant.confidence == 0.95
    assert result.category == SpendCategory.TRANSPORTATION

    # Verify request headers and payload
    mock_urlopen.assert_called_once()
    req = mock_urlopen.call_args[0][0]
    assert req.full_url == "https://api.anthropic.com/v1/messages"
    assert req.headers["X-api-key"] == "valid-key"
    assert req.headers["Anthropic-version"] == "2023-06-01"
    assert "application/json" in req.headers["Content-type"]


@patch("urllib.request.urlopen")
def test_classify_batch_success(mock_urlopen):
    """Verify batch classification preserving order and returning all results."""
    response_json = json.dumps(
        [
            {
                "merchant_name": "Uber",
                "category": "TRANSPORTATION",
                "confidence": 0.95,
            },
            {
                "merchant_name": "iFood",
                "category": "FOOD_AND_DINING",
                "confidence": 0.92,
            },
            {
                "merchant_name": "Netflix",
                "category": "ENTERTAINMENT",
                "confidence": 0.99,
            },
        ]
    )
    mock_urlopen.return_value = _build_claude_response(response_json)

    classifier = ClaudeMerchantClassifier(api_key="valid-key")
    results = classifier.classify_batch(
        ["UBR* TRIP", "IFOOD* RESTAURANTE", "NETFLIX.COM"]
    )

    assert len(results) == 3
    assert results[0].merchant.name == "Uber"
    assert results[0].category == SpendCategory.TRANSPORTATION
    assert results[1].merchant.name == "iFood"
    assert results[1].category == SpendCategory.FOOD_AND_DINING
    assert results[2].merchant.name == "Netflix"
    assert results[2].category == SpendCategory.ENTERTAINMENT


def test_classify_batch_empty():
    """Empty batch returns empty list without making any network call."""
    with patch("urllib.request.urlopen") as mock_urlopen:
        classifier = ClaudeMerchantClassifier(api_key="valid-key")
        results = classifier.classify_batch([])
        assert results == []
        mock_urlopen.assert_not_called()


@patch("urllib.request.urlopen")
def test_classify_markdown_code_fenced_json(mock_urlopen):
    """Handle Claude responses wrapped in markdown code fences."""
    raw_markdown = (
        "```json\n"
        '[\n  {"merchant_name": "Starbucks", "category": "FOOD_AND_DINING", "confidence": 0.88}\n]\n'
        "```"
    )
    mock_urlopen.return_value = _build_claude_response(raw_markdown)

    classifier = ClaudeMerchantClassifier(api_key="valid-key")
    result = classifier.classify("STARBUCKS COFFEE")

    assert result.merchant.name == "Starbucks"
    assert result.category == SpendCategory.FOOD_AND_DINING
    assert result.merchant.confidence == 0.88


@patch("urllib.request.urlopen")
def test_classify_single_object_json_fallback(mock_urlopen):
    """If Claude returns a single JSON object instead of a list for single classify, parse it."""
    single_obj = json.dumps(
        {"merchant_name": "Enel SP", "category": "UTILITIES", "confidence": 0.90}
    )
    mock_urlopen.return_value = _build_claude_response(single_obj)

    classifier = ClaudeMerchantClassifier(api_key="valid-key")
    result = classifier.classify("ENEL DISTRIB SP")

    assert result.merchant.name == "Enel SP"
    assert result.category == SpendCategory.UTILITIES


@patch("urllib.request.urlopen")
def test_classify_unknown_category_defaults_to_uncategorized(mock_urlopen):
    """Unrecognized category string gracefully falls back to SpendCategory.UNCATEGORIZED."""
    response_json = json.dumps(
        [
            {
                "merchant_name": "Mystery Shop",
                "category": "CRYPTO_GAMBLING_UNLISTED",
                "confidence": 0.50,
            }
        ]
    )
    mock_urlopen.return_value = _build_claude_response(response_json)

    classifier = ClaudeMerchantClassifier(api_key="valid-key")
    result = classifier.classify("MYSTERY SHOP 123")

    assert result.merchant.name == "Mystery Shop"
    assert result.category == SpendCategory.UNCATEGORIZED
    assert result.merchant.category == SpendCategory.UNCATEGORIZED


@patch("urllib.request.urlopen")
def test_classify_confidence_clamping(mock_urlopen):
    """Confidence out of [0.0, 1.0] range or non-float is safely clamped."""
    response_json = json.dumps(
        [
            {
                "merchant_name": "Super Shop",
                "category": "SHOPPING",
                "confidence": 1.5,
            }
        ]
    )
    mock_urlopen.return_value = _build_claude_response(response_json)

    classifier = ClaudeMerchantClassifier(api_key="valid-key")
    result = classifier.classify("SUPER SHOP")
    assert result.merchant.confidence == 1.0


@patch("urllib.request.urlopen")
def test_classify_batch_chunking(mock_urlopen):
    """Batches larger than batch_size are split into multiple calls and assembled in order."""
    def fake_response(req, *args, **kwargs):
        data = json.loads(req.data.decode("utf-8"))
        prompt_content = data["messages"][0]["content"]
        # Determine items count in prompt
        items_count = prompt_content.count('"description":')
        items = [
            {"merchant_name": f"Merchant_{i}", "category": "SERVICES", "confidence": 0.9}
            for i in range(items_count)
        ]
        return _build_claude_response(json.dumps(items))

    mock_urlopen.side_effect = fake_response

    classifier = ClaudeMerchantClassifier(api_key="valid-key", batch_size=2)
    inputs = ["DESC 1", "DESC 2", "DESC 3", "DESC 4", "DESC 5"]
    results = classifier.classify_batch(inputs)

    assert len(results) == 5
    assert mock_urlopen.call_count == 3  # (2 + 2 + 1)


@patch("urllib.request.urlopen")
def test_classify_http_error_raises_classification_exception(mock_urlopen):
    """urllib HTTPError raises ClassificationException."""
    mock_urlopen.side_effect = urllib.error.HTTPError(
        url="https://api.anthropic.com/v1/messages",
        code=500,
        msg="Internal Server Error",
        hdrs={},
        fp=io.BytesIO(b'{"error": "Internal Server Error"}'),
    )

    classifier = ClaudeMerchantClassifier(api_key="valid-key")
    with pytest.raises(ClassificationException, match="HTTP 500"):
        classifier.classify("TEST DESC")


@patch("urllib.request.urlopen")
def test_classify_url_error_raises_classification_exception(mock_urlopen):
    """urllib URLError raises ClassificationException."""
    mock_urlopen.side_effect = urllib.error.URLError("Connection refused")

    classifier = ClaudeMerchantClassifier(api_key="valid-key")
    with pytest.raises(ClassificationException, match="Network error"):
        classifier.classify("TEST DESC")


@patch("urllib.request.urlopen")
def test_classify_timeout_raises_classification_exception(mock_urlopen):
    """TimeoutError raises ClassificationException."""
    mock_urlopen.side_effect = TimeoutError("Request timed out")

    classifier = ClaudeMerchantClassifier(api_key="valid-key")
    with pytest.raises(ClassificationException, match="timed out"):
        classifier.classify("TEST DESC")


@patch("urllib.request.urlopen")
def test_classify_malformed_json_raises_classification_exception(mock_urlopen):
    """Non-JSON response from model raises ClassificationException."""
    mock_urlopen.return_value = _build_claude_response(
        "I am unable to parse these transactions."
    )

    classifier = ClaudeMerchantClassifier(api_key="valid-key")
    with pytest.raises(ClassificationException, match="Failed to parse JSON"):
        classifier.classify("TEST DESC")


@patch("urllib.request.urlopen")
def test_classify_mismatched_batch_length_raises_classification_exception(mock_urlopen):
    """If Claude returns fewer items than requested, raises ClassificationException."""
    response_json = json.dumps(
        [
            {
                "merchant_name": "Uber",
                "category": "TRANSPORTATION",
                "confidence": 0.95,
            }
        ]
    )
    mock_urlopen.return_value = _build_claude_response(response_json)

    classifier = ClaudeMerchantClassifier(api_key="valid-key")
    with pytest.raises(ClassificationException, match="Mismatched result count"):
        classifier.classify_batch(["DESC 1", "DESC 2"])


@patch("urllib.request.urlopen")
def test_classify_socket_timeout_raises_classification_exception(mock_urlopen):
    """socket.timeout raises ClassificationException."""
    mock_urlopen.side_effect = socket.timeout("Socket timed out")

    classifier = ClaudeMerchantClassifier(api_key="valid-key")
    with pytest.raises(ClassificationException, match="timed out"):
        classifier.classify("TEST DESC")


@patch("urllib.request.urlopen")
def test_classify_envelope_json_decode_error(mock_urlopen):
    """Invalid JSON in HTTP response envelope raises ClassificationException."""
    mock_resp = MagicMock()
    mock_resp.read.return_value = b"<!DOCTYPE html><html>Error</html>"
    mock_resp.__enter__.return_value = mock_resp
    mock_urlopen.return_value = mock_resp

    classifier = ClaudeMerchantClassifier(api_key="valid-key")
    with pytest.raises(ClassificationException, match="Failed to parse JSON response envelope"):
        classifier.classify("TEST DESC")


@patch("urllib.request.urlopen")
def test_classify_missing_content_block_raises_classification_exception(mock_urlopen):
    """Missing or non-list 'content' block in response raises ClassificationException."""
    mock_resp = MagicMock()
    mock_resp.read.return_value = json.dumps({"id": "msg_empty", "content": []}).encode("utf-8")
    mock_resp.__enter__.return_value = mock_resp
    mock_urlopen.return_value = mock_resp

    classifier = ClaudeMerchantClassifier(api_key="valid-key")
    with pytest.raises(ClassificationException, match="'content' block missing"):
        classifier.classify("TEST DESC")


@patch("urllib.request.urlopen")
def test_classify_non_dict_item_raises_classification_exception(mock_urlopen):
    """Non-dict element inside returned JSON list raises ClassificationException."""
    mock_urlopen.return_value = _build_claude_response(json.dumps(["not_a_dict"]))

    classifier = ClaudeMerchantClassifier(api_key="valid-key")
    with pytest.raises(ClassificationException, match="Expected dict item"):
        classifier.classify("TEST DESC")


@patch("urllib.request.urlopen")
def test_classify_non_numeric_confidence_defaults_gracefully(mock_urlopen):
    """Non-numeric string in confidence defaults safely to 0.5."""
    response_json = json.dumps(
        [{"merchant_name": "Shop", "category": "SHOPPING", "confidence": "high"}]
    )
    mock_urlopen.return_value = _build_claude_response(response_json)

    classifier = ClaudeMerchantClassifier(api_key="valid-key")
    result = classifier.classify("SHOP")
    assert result.merchant.confidence == 0.5


@patch("urllib.request.urlopen")
def test_classify_embedded_json_array_extraction(mock_urlopen):
    """JSON array embedded in conversational prefix/suffix is successfully extracted."""
    text = (
        "Here is the classification result:\n"
        '[{"merchant_name": "Padaria", "category": "FOOD_AND_DINING", "confidence": 0.9}]\n'
        "Hope this helps!"
    )
    mock_urlopen.return_value = _build_claude_response(text)

    classifier = ClaudeMerchantClassifier(api_key="valid-key")
    result = classifier.classify("PADARIA")
    assert result.merchant.name == "Padaria"
    assert result.category == SpendCategory.FOOD_AND_DINING


@patch("urllib.request.urlopen")
def test_classify_embedded_json_object_extraction(mock_urlopen):
    """JSON object embedded in conversational text is successfully extracted."""
    text = (
        "Sure, here you go: "
        '{"merchant_name": "Farmacia", "category": "HEALTH", "confidence": 0.95}'
        " - classified."
    )
    mock_urlopen.return_value = _build_claude_response(text)

    classifier = ClaudeMerchantClassifier(api_key="valid-key")
    result = classifier.classify("FARMACIA")
    assert result.merchant.name == "Farmacia"
    assert result.category == SpendCategory.HEALTH


@patch("urllib.request.urlopen")
def test_classify_response_not_list_or_dict_raises_classification_exception(mock_urlopen):
    """Response text returning JSON primitive (e.g. number/boolean) raises ClassificationException."""
    mock_urlopen.return_value = _build_claude_response("12345")

    classifier = ClaudeMerchantClassifier(api_key="valid-key")
    with pytest.raises(ClassificationException, match="Expected list from Claude response"):
        classifier.classify("TEST DESC")


@patch("urllib.request.urlopen")
def test_classify_unexpected_generic_exception(mock_urlopen):
    """Unexpected non-network exception during call_claude_api raises ClassificationException."""
    mock_urlopen.side_effect = RuntimeError("Catastrophic system failure")

    classifier = ClaudeMerchantClassifier(api_key="valid-key")
    with pytest.raises(ClassificationException, match="Unexpected error communicating"):
        classifier.classify("TEST DESC")

