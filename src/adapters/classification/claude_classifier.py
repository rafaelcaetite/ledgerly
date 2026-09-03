"""Anthropic Claude LLM classifier adapter for semantic transaction enrichment."""

import json
import logging
import os
import re
import socket
from typing import Any, List, Optional, Sequence
import urllib.error
import urllib.request

from src.domain.entities import CleanMerchant, ClassificationResult, SpendCategory
from src.domain.exceptions import ClassificationException
from src.ports.merchant_classifier import MerchantClassifierPort

logger = logging.getLogger(__name__)

_DEFAULT_MODEL = "claude-3-5-sonnet-20241022"
_API_URL = "https://api.anthropic.com/v1/messages"
_ANTHROPIC_VERSION = "2023-06-01"

_VALID_CATEGORIES = ", ".join(f'"{c.value}"' for c in SpendCategory)

_SYSTEM_PROMPT = (
    "You are an expert personal finance categorization engine. Your task is to analyze "
    "noisy bank statement transaction descriptions and normalize them into a canonical clean "
    "merchant name, assign a standard personal finance spending category, and provide a "
    "confidence score between 0.0 and 1.0.\n"
    f"Allowed spending categories: {_VALID_CATEGORIES}."
)


class ClaudeMerchantClassifier(MerchantClassifierPort):
    """Semantic transaction classifier using Anthropic Claude API with structured JSON output."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = _DEFAULT_MODEL,
        timeout: float = 30.0,
        batch_size: int = 50,
    ) -> None:
        """Initialize ClaudeMerchantClassifier.

        Args:
            api_key: Optional API key. If omitted, ANTHROPIC_API_KEY environment variable is read.
            model: Anthropic model identifier.
            timeout: Network request timeout in seconds.
            batch_size: Maximum number of transactions per LLM request chunk.
        """
        self._api_key = api_key
        self._model = model
        self._timeout = timeout
        self._batch_size = max(1, batch_size)

    def _resolve_api_key(self) -> str:
        """Retrieve and validate the API key at call time."""
        key = (self._api_key or os.environ.get("ANTHROPIC_API_KEY", "")).strip()
        if not key:
            raise ClassificationException(
                "ANTHROPIC_API_KEY is missing or empty. Please set the environment variable "
                "or pass an explicit key."
            )
        return key

    def _build_batch_prompt(self, descriptions: Sequence[str]) -> str:
        """Construct prompt requesting strict JSON array output for a batch of descriptions."""
        items_json = json.dumps(
            [{"id": i, "description": desc} for i, desc in enumerate(descriptions)],
            ensure_ascii=False,
        )
        return (
            "Analyze the following list of transaction descriptions and return ONLY a JSON array "
            "where each element matches the input item in order:\n"
            "[\n"
            '  {"merchant_name": "Canonical Name", "category": "CATEGORY_NAME", "confidence": 0.95}\n'
            "]\n\n"
            f"Transactions to classify:\n{items_json}\n\n"
            "Return ONLY the valid JSON array. Do not include markdown code block tags or additional commentary."
        )

    def _extract_json(self, raw_text: str) -> Any:
        """Extract and parse JSON payload from Claude response, handling optional markdown fences."""
        cleaned = raw_text.strip()
        if cleaned.startswith("```"):
            # Strip code fences e.g. ```json ... ```
            match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", cleaned, re.IGNORECASE)
            if match:
                cleaned = match.group(1).strip()

        try:
            return json.loads(cleaned)
        except json.JSONDecodeError as e:
            # Attempt to find JSON array or object boundaries
            start_array = cleaned.find("[")
            end_array = cleaned.rfind("]")
            if start_array != -1 and end_array > start_array:
                try:
                    return json.loads(cleaned[start_array : end_array + 1])
                except json.JSONDecodeError:
                    pass

            start_obj = cleaned.find("{")
            end_obj = cleaned.rfind("}")
            if start_obj != -1 and end_obj > start_obj:
                try:
                    return json.loads(cleaned[start_obj : end_obj + 1])
                except json.JSONDecodeError:
                    pass

            raise ClassificationException(
                f"Failed to parse JSON from Claude response: {e}. Raw content: {raw_text[:200]}"
            ) from e

    def _parse_item_result(
        self, item: Any, fallback_description: str
    ) -> ClassificationResult:
        """Parse a single raw dict from Claude into ClassificationResult."""
        if not isinstance(item, dict):
            raise ClassificationException(
                f"Expected dict item in Claude response array, got {type(item).__name__}"
            )

        raw_merchant = str(item.get("merchant_name", "")).strip()
        merchant_name = raw_merchant if raw_merchant else fallback_description.strip() or "Unknown Merchant"

        raw_category = str(item.get("category", "")).strip().upper()
        try:
            category = SpendCategory(raw_category)
        except ValueError:
            logger.warning(
                "Claude returned unrecognized category '%s'; defaulting to UNCATEGORIZED.",
                raw_category,
            )
            category = SpendCategory.UNCATEGORIZED

        try:
            confidence = float(item.get("confidence", 0.8))
        except (ValueError, TypeError):
            confidence = 0.5
        confidence = max(0.0, min(1.0, confidence))

        clean_merchant = CleanMerchant(
            name=merchant_name,
            category=category,
            confidence=confidence,
        )
        return ClassificationResult(
            merchant=clean_merchant,
            category=category,
        )

    def _call_claude_api(self, prompt: str) -> str:
        """Execute HTTP request against the Anthropic Messages API."""
        api_key = self._resolve_api_key()

        payload = {
            "model": self._model,
            "max_tokens": 4096,
            "temperature": 0.0,
            "system": _SYSTEM_PROMPT,
            "messages": [{"role": "user", "content": prompt}],
        }
        body_bytes = json.dumps(payload).encode("utf-8")

        headers = {
            "Content-Type": "application/json",
            "X-Api-Key": api_key,
            "Anthropic-Version": _ANTHROPIC_VERSION,
        }

        req = urllib.request.Request(
            url=_API_URL,
            data=body_bytes,
            headers=headers,
            method="POST",
        )

        try:
            with urllib.request.urlopen(req, timeout=self._timeout) as resp:
                resp_data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            error_msg = e.read().decode("utf-8", errors="replace") if hasattr(e, "read") else ""
            raise ClassificationException(
                f"HTTP {e.code} error from Anthropic API: {e.reason}. Details: {error_msg[:200]}"
            ) from e
        except urllib.error.URLError as e:
            raise ClassificationException(
                f"Network error communicating with Anthropic API: {e.reason}"
            ) from e
        except (TimeoutError, socket.timeout) as e:
            raise ClassificationException(
                f"Request to Anthropic API timed out after {self._timeout}s: {e}"
            ) from e
        except json.JSONDecodeError as e:
            raise ClassificationException(
                f"Failed to parse JSON response envelope from Anthropic API: {e}"
            ) from e
        except Exception as e:
            raise ClassificationException(
                f"Unexpected error communicating with Anthropic API: {e}"
            ) from e

        content = resp_data.get("content", [])
        if not content or not isinstance(content, list):
            raise ClassificationException("Malformed response envelope: 'content' block missing.")

        text_parts = [part.get("text", "") for part in content if part.get("type") == "text"]
        return "".join(text_parts).strip()

    def classify(self, raw_description: str) -> ClassificationResult:
        """Classify a single raw transaction description."""
        results = self.classify_batch([raw_description])
        if not results:
            raise ClassificationException("No result returned for transaction description.")
        return results[0]

    def classify_batch(
        self, raw_descriptions: Sequence[str]
    ) -> Sequence[ClassificationResult]:
        """Classify a sequence of raw transaction descriptions in batch chunks."""
        if not raw_descriptions:
            return []

        all_results: List[ClassificationResult] = []

        # Process in chunks according to batch_size
        for i in range(0, len(raw_descriptions), self._batch_size):
            chunk = raw_descriptions[i : i + self._batch_size]
            prompt = self._build_batch_prompt(chunk)
            response_text = self._call_claude_api(prompt)
            parsed_json = self._extract_json(response_text)

            if isinstance(parsed_json, dict):
                parsed_json = [parsed_json]

            if not isinstance(parsed_json, list):
                raise ClassificationException(
                    f"Expected list from Claude response, got {type(parsed_json).__name__}"
                )

            if len(parsed_json) != len(chunk):
                raise ClassificationException(
                    f"Mismatched result count: expected {len(chunk)} items, got {len(parsed_json)}"
                )

            for item, desc in zip(parsed_json, chunk):
                all_results.append(self._parse_item_result(item, desc))

        return all_results
