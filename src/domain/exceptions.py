"""Domain exceptions for Ledgerly.

Pure domain definitions with zero external framework dependencies.
"""


class LedgerlyDomainException(Exception):
    """Base exception for all Ledgerly domain errors."""


class DomainValidationError(LedgerlyDomainException):
    """Raised when an entity invariant or value constraint is violated."""


class ParsingException(LedgerlyDomainException):
    """Raised when parsing a transaction source fails."""


class ClassificationException(LedgerlyDomainException):
    """Raised when a classifier fails to process transaction descriptions."""


class RepositoryException(LedgerlyDomainException):
    """Raised when persistence operations fail."""
