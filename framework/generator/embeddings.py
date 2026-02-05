"""Synthetic embedding generator for person re-identification."""

import numpy as np
from numpy.typing import NDArray


class EmbeddingGenerator:
    """Generates synthetic embeddings for person re-identification testing.

    Each identity has a base embedding, and observations add controlled noise
    to simulate real-world variation in appearance.
    """

    def __init__(
        self,
        num_identities: int,
        embedding_dim: int = 512,
        noise_level: float = 0.1,
        drift_rate: float = 0.01,
        seed: int | None = None,
    ):
        """Initialize the embedding generator.

        Args:
            num_identities: Number of unique identities to generate
            embedding_dim: Dimension of embedding vectors
            noise_level: Standard deviation of Gaussian noise (0.0-1.0)
            drift_rate: Rate of appearance change over time
            seed: Random seed for reproducibility
        """
        self.num_identities = num_identities
        self.embedding_dim = embedding_dim
        self.noise_level = noise_level
        self.drift_rate = drift_rate
        self.rng = np.random.default_rng(seed)

        # Generate base embeddings for each identity
        # Use unit vectors for cosine similarity compatibility
        self._base_embeddings = self._generate_base_embeddings()

        # Track drift for each identity over time
        self._drift_offsets: dict[int, NDArray[np.float32]] = {}
        self._observation_counts: dict[int, int] = {i: 0 for i in range(num_identities)}

    def _generate_base_embeddings(self) -> NDArray[np.float32]:
        """Generate well-separated base embeddings for all identities."""
        # Generate random vectors
        embeddings = self.rng.standard_normal((self.num_identities, self.embedding_dim))

        # Normalize to unit vectors
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        embeddings = embeddings / norms

        return embeddings.astype(np.float32)

    def get_embedding(self, identity_id: int, apply_noise: bool = True) -> NDArray[np.float32]:
        """Get an embedding for a specific identity.

        Args:
            identity_id: The identity index (0 to num_identities-1)
            apply_noise: Whether to add observation noise

        Returns:
            Embedding vector (normalized to unit length)
        """
        if identity_id < 0 or identity_id >= self.num_identities:
            raise ValueError(f"Identity ID must be in [0, {self.num_identities - 1}]")

        base = self._base_embeddings[identity_id].copy()

        # Apply drift if enabled (only when applying noise, i.e., generating observations)
        if apply_noise and self.drift_rate > 0:
            if identity_id not in self._drift_offsets:
                self._drift_offsets[identity_id] = np.zeros(self.embedding_dim, dtype=np.float32)

            # Accumulate small random drift (bounded to prevent excessive drift)
            drift_step = self.rng.standard_normal(self.embedding_dim).astype(np.float32)
            self._drift_offsets[identity_id] += drift_step * self.drift_rate

            # Bound the drift magnitude to prevent it from dominating
            drift_norm = np.linalg.norm(self._drift_offsets[identity_id])
            max_drift = 0.3  # Maximum drift magnitude
            if drift_norm > max_drift:
                self._drift_offsets[identity_id] *= max_drift / drift_norm

            base += self._drift_offsets[identity_id]

        # Apply observation noise (scaled to preserve similarity)
        if apply_noise and self.noise_level > 0:
            noise = self.rng.standard_normal(self.embedding_dim).astype(np.float32)
            # Scale noise so that it doesn't dominate the signal
            # With 512-dim vectors, noise magnitude scales as sqrt(512) ~ 22.6
            # We want small perturbations, so scale down significantly
            noise_scale = self.noise_level / np.sqrt(self.embedding_dim)
            base += noise * noise_scale

        # Normalize to unit vector
        norm = np.linalg.norm(base)
        if norm > 0:
            base = base / norm

        self._observation_counts[identity_id] += 1
        return base

    def get_base_embedding(self, identity_id: int) -> NDArray[np.float32]:
        """Get the clean base embedding without noise."""
        if identity_id < 0 or identity_id >= self.num_identities:
            raise ValueError(f"Identity ID must be in [0, {self.num_identities - 1}]")
        return self._base_embeddings[identity_id].copy()

    def compute_similarity(
        self, embedding1: NDArray[np.float32], embedding2: NDArray[np.float32]
    ) -> float:
        """Compute cosine similarity between two embeddings."""
        return float(np.dot(embedding1, embedding2))

    def get_all_base_embeddings(self) -> NDArray[np.float32]:
        """Get all base embeddings (for debugging/analysis)."""
        return self._base_embeddings.copy()

    def reset_drift(self) -> None:
        """Reset all drift offsets."""
        self._drift_offsets.clear()

    def get_observation_count(self, identity_id: int) -> int:
        """Get the number of observations for an identity."""
        return self._observation_counts.get(identity_id, 0)
