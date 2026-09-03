import pytest

from src.domain.exceptions import (
    ClassificationException,
    DomainValidationError,
    LedgerlyDomainException,
    ParsingException,
    RepositoryException,
)


def test_exception_hierarchy():
    assert issubclass(DomainValidationError, LedgerlyDomainException)
    assert issubclass(ParsingException, LedgerlyDomainException)
    assert issubclass(ClassificationException, LedgerlyDomainException)
    assert issubclass(RepositoryException, LedgerlyDomainException)
    assert issubclass(LedgerlyDomainException, Exception)


def test_exception_raising():
    with pytest.raises(DomainValidationError, match="Invalid value"):
        raise DomainValidationError("Invalid value")

    with pytest.raises(ParsingException, match="Corrupt file"):
        raise ParsingException("Corrupt file")

    with pytest.raises(ClassificationException, match="Failed"):
        raise ClassificationException("Failed")

    with pytest.raises(RepositoryException, match="DB error"):
        raise RepositoryException("DB error")
