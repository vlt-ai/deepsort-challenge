"""Generator module for synthetic camera streams."""

from .embeddings import EmbeddingGenerator
from .ground_truth import GroundTruthManager
from .stream import StreamGenerator

__all__ = ["EmbeddingGenerator", "GroundTruthManager", "StreamGenerator"]
