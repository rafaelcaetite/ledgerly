"""Resilient composite fallback classifier adapter adhering to ADR-0003."""

import logging
import re
from typing import Sequence

from src.domain.entities import ClassificationResult
from src.ports.merchant_classifier import MerchantClassifierPort

logger = logging.getLogger(__name__)

_API_KEY_MASK_PATTERN = re.compile(r"sk-ant-[a-zA-Z0-9_\-]+", re.IGNORECASE)


def _mask_secret(text: object) -> str:
    """Mask secret tokens in error messages without importing other adapters."""
    return _API_KEY_MASK_PATTERN.sub("sk-ant-***REDACTED***", str(text))


class FallbackMerchantClassifier(MerchantClassifierPort):
    """Composite / Decorator classifier providing resilient fallback between classifier ports.

    Adheres strictly to ADR-0003 and RNF-01: does not depend directly on concrete adapters,
    relying solely on dependency injection of MerchantClassifierPort instances.
    """

    def __init__(
        self,
        primary: MerchantClassifierPort,
        fallback: MerchantClassifierPort,
    ) -> None:
        """Initialize composite classifier with primary and fallback implementations.

        Args:
            primary: Primary classifier port implementation.
            fallback: Secondary classifier port implementation.
        """
        self._primary = primary
        self._fallback = fallback

    def classify(self, raw_description: str) -> ClassificationResult:
        """Attempt primary classification; transparently fall back on failure."""
        try:
            return self._primary.classify(raw_description)
        except Exception as e:
            clean_error = _mask_secret(e)
            logger.warning(
                "Primary classifier failed for '%s': %s. Falling back to %s.",
                raw_description,
                clean_error,
                type(self._fallback).__name__,
            )
            return self._fallback.classify(raw_description)

    def classify_batch(
        self, raw_descriptions: Sequence[str]
    ) -> Sequence[ClassificationResult]:
        """Attempt batch classification via primary; transparently fall back on failure."""
        if not raw_descriptions:
            return []

        try:
            return self._primary.classify_batch(raw_descriptions)
        except Exception as e:
            clean_error = _mask_secret(e)
            logger.warning(
                "Primary classifier failed for batch of %d items: %s. Falling back to %s.",
                len(raw_descriptions),
                clean_error,
                type(self._fallback).__name__,
            )
            return self._fallback.classify_batch(raw_descriptions)
