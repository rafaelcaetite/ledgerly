"""Port contract for synthetic financial transaction generation."""

from typing import Protocol, Sequence, runtime_checkable

from src.domain.entities import SyntheticTransaction


@runtime_checkable
class SyntheticGeneratorPort(Protocol):
    """Abstract port for generating synthetic transactions with ground truth labels."""

    def generate(
        self, count: int, noise_level: float = 0.2
    ) -> Sequence[SyntheticTransaction]:
        """Generate artificial transactions with realistic noise and ground truth.

        Args:
            count: Number of transactions to generate. Must be non-negative.
            noise_level: Probability of noise injection (0.0 to 1.0).

        Returns:
            Sequence of SyntheticTransaction objects.

        Raises:
            ValueError: If count is negative or noise_level is outside [0.0, 1.0].
        """
        ...
