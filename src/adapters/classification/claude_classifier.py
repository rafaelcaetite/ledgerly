"""Anthropic Claude LLM classifier adapter for semantic transaction enrichment."""

import json
import logging
import math
import os
import re
import socket
import time
from typing import Any, List, Optional, Sequence
import urllib.error
import urllib.request

from src.domain.entities import CleanMerchant, ClassificationResult, SpendCategory
from src.domain.exceptions import ClassificationException
from src.ports.merchant_classifier import MerchantClassifierPort

logger = logging.getLogger(__name__)

_DEFAULT_MODEL = "claude-sonnet-5-6"
_API_URL = "https://api.anthropic.com/v1/messages"
_ANTHROPIC_VERSION = "2023-06-01"
_MAX_RESPONSE_BYTES = 10 * 1024 * 1024  # 10 MB limit
_MAX_RETRIES = 3
_INITIAL_BACKOFF = 0.5

_API_KEY_MASK_PATTERN = re.compile(r"sk-ant-[a-zA-Z0-9_\-]+", re.IGNORECASE)
_VALID_CATEGORIES = ", ".join(f'"{c.value}"' for c in SpendCategory)

_SYSTEM_PROMPT = (
    "You are an expert personal finance categorization engine. Your task is to analyze "
    "noisy bank statement transaction descriptions and normalize them into a canonical clean "
    "merchant name, assign a standard personal finance spending category, and provide a "
    "confidence score between 0.0 and 1.0.\n"
    f"Allowed spending categories: {_VALID_CATEGORIES}."
)


def _sanitize_message(text: str, secret: Optional[str] = None) -> str:
    """Mask Anthropic API keys and secrets from logs and exception messages."""
    sanitized = _API_KEY_MASK_PATTERN.sub("sk-ant-***REDACTED***", str(text))
    if secret and secret.strip():
        sanitized = sanitized.replace(secret.strip(), "***REDACTED***")
    return sanitized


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

    def __repr__(self) -> str:
        """Safe string representation masking the API key."""
        masked_key = (
            f"{self._api_key[:8]}...{self._api_key[-4:]}"
            if self._api_key
            else "(env/unset)"
        )
        return f"ClaudeMerchantClassifier(model={self._model!r}, api_key={masked_key!r}, timeout={self._timeout})"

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
        # Search for fenced code blocks anywhere in the text
        code_fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", cleaned, re.IGNORECASE)
        if code_fence_match:
            cleaned = code_fence_match.group(1).strip()

        try:
            return json.loads(cleaned)
        except json.JSONDecodeError as e:
            # Attempt to find JSON array boundaries
            start_array = cleaned.find("[")
            end_array = cleaned.rfind("]")
            if start_array != -1 and end_array > start_array:
                try:
                    return json.loads(cleaned[start_array : end_array + 1])
                except json.JSONDecodeError:
                    pass

            # Attempt to find JSON object boundaries
            start_obj = cleaned.find("{")
            end_obj = cleaned.rfind("}")
            if start_obj != -1 and end_obj > start_obj:
                try:
                    return json.loads(cleaned[start_obj : end_obj + 1])
                except json.JSONDecodeError:
                    pass

            sanitized_raw = _sanitize_message(raw_text[:200])
            raise ClassificationException(
                f"Failed to parse JSON from Claude response: {e}. Raw content: {sanitized_raw}"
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
            val = float(item.get("confidence", 0.8))
            if not math.isfinite(val):
                confidence = 0.5
            else:
                confidence = max(0.0, min(1.0, val))
        except (ValueError, TypeError):
            confidence = 0.5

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
        """Execute HTTP request against the Anthropic Messages API with retries for transient errors."""
        api_key = self._resolve_api_key()

        payload = {
            "model": self._model,
            "max_tokens": 16000,
            "output_config": {"effort": "low"},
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

        resp_data: Optional[dict] = None
        for attempt in range(_MAX_RETRIES):
            try:
                with urllib.request.urlopen(req, timeout=self._timeout) as resp:
                    raw_bytes = resp.read(_MAX_RESPONSE_BYTES)
                    resp_data = json.loads(raw_bytes.decode("utf-8"))
                    break
            except urllib.error.HTTPError as e:
                # Retry on 429 Rate Limit and 5xx Server Errors
                if e.code in (429, 500, 502, 503, 504) and attempt < _MAX_RETRIES - 1:
                    sleep_time = _INITIAL_BACKOFF * (2**attempt)
                    logger.warning(
                        "Anthropic API HTTP %d. Retrying in %.2fs (attempt %d/%d)...",
                        e.code,
                        sleep_time,
                        attempt + 1,
                        _MAX_RETRIES,
                    )
                    time.sleep(sleep_time)
                    continue

                error_msg = e.read().decode("utf-8", errors="replace") if hasattr(e, "read") else ""
                clean_msg = _sanitize_message(error_msg[:200], api_key)
                clean_reason = _sanitize_message(str(e.reason), api_key)
                raise ClassificationException(
                    f"HTTP {e.code} error from Anthropic API: {clean_reason}. Details: {clean_msg}"
                ) from None
            except urllib.error.URLError as e:
                if attempt < _MAX_RETRIES - 1:
                    sleep_time = _INITIAL_BACKOFF * (2**attempt)
                    time.sleep(sleep_time)
                    continue
                clean_reason = _sanitize_message(str(e.reason), api_key)
                raise ClassificationException(
                    f"Network error communicating with Anthropic API: {clean_reason}"
                ) from None
            except (TimeoutError, socket.timeout) as e:
                if attempt < _MAX_RETRIES - 1:
                    sleep_time = _INITIAL_BACKOFF * (2**attempt)
                    time.sleep(sleep_time)
                    continue
                raise ClassificationException(
                    f"Request to Anthropic API timed out after {self._timeout}s: {e}"
                ) from None
            except json.JSONDecodeError as e:
                raise ClassificationException(
                    f"Failed to parse JSON response envelope from Anthropic API: {e}"
                ) from e
            except Exception as e:
                clean_e = _sanitize_message(str(e), api_key)
                raise ClassificationException(
                    f"Unexpected error communicating with Anthropic API: {clean_e}"
                ) from None

        if resp_data is None:
            raise ClassificationException("Failed to obtain response from Anthropic API after retries.")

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
