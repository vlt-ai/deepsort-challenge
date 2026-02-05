"""Tests for the stream generator and related components."""

import numpy as np
import pytest

from framework.config import StreamConfig
from framework.generator.embeddings import EmbeddingGenerator
from framework.generator.ground_truth import GroundTruthManager
from framework.generator.stream import StreamGenerator


class TestEmbeddingGenerator:
    """Tests for EmbeddingGenerator."""

    def test_initialization(self):
        """Test generator initializes correctly."""
        gen = EmbeddingGenerator(num_identities=10, embedding_dim=512, seed=42)
        assert gen.num_identities == 10
        assert gen.embedding_dim == 512

    def test_embedding_shape(self):
        """Test embeddings have correct shape."""
        gen = EmbeddingGenerator(num_identities=5, embedding_dim=256, seed=42)
        embedding = gen.get_embedding(0)
        assert embedding.shape == (256,)
        assert embedding.dtype == np.float32

    def test_embedding_normalized(self):
        """Test embeddings are unit vectors."""
        gen = EmbeddingGenerator(num_identities=5, embedding_dim=512, seed=42)
        for i in range(5):
            embedding = gen.get_embedding(i)
            norm = np.linalg.norm(embedding)
            assert np.isclose(norm, 1.0, atol=1e-5)

    def test_same_identity_similar(self):
        """Test embeddings from same identity are similar."""
        gen = EmbeddingGenerator(num_identities=5, embedding_dim=512, noise_level=0.1, seed=42)

        # Get multiple embeddings for same identity
        embeddings = [gen.get_embedding(0) for _ in range(10)]

        # Check pairwise similarities
        for i in range(len(embeddings)):
            for j in range(i + 1, len(embeddings)):
                similarity = np.dot(embeddings[i], embeddings[j])
                assert similarity > 0.7, "Same identity embeddings should be similar"

    def test_different_identity_dissimilar(self):
        """Test embeddings from different identities are dissimilar."""
        gen = EmbeddingGenerator(num_identities=10, embedding_dim=512, noise_level=0.0, seed=42)

        # Get base embeddings for different identities
        embeddings = [gen.get_base_embedding(i) for i in range(10)]

        # Check that different identities are reasonably separated
        for i in range(len(embeddings)):
            for j in range(i + 1, len(embeddings)):
                similarity = np.dot(embeddings[i], embeddings[j])
                # With random initialization, most pairs should be dissimilar
                # (not a strict test due to random nature)
                assert similarity < 0.9, "Different identities should not be too similar"

    def test_compute_similarity(self):
        """Test similarity computation."""
        gen = EmbeddingGenerator(num_identities=2, embedding_dim=512, seed=42)
        e1 = gen.get_base_embedding(0)
        e2 = gen.get_base_embedding(1)

        # Same embedding should have similarity 1
        assert np.isclose(gen.compute_similarity(e1, e1), 1.0)

        # Different embeddings should have lower similarity
        sim = gen.compute_similarity(e1, e2)
        assert sim < 1.0

    def test_reproducibility(self):
        """Test that seed provides reproducibility."""
        gen1 = EmbeddingGenerator(num_identities=5, seed=42)
        gen2 = EmbeddingGenerator(num_identities=5, seed=42)

        for i in range(5):
            e1 = gen1.get_base_embedding(i)
            e2 = gen2.get_base_embedding(i)
            assert np.allclose(e1, e2)


class TestGroundTruthManager:
    """Tests for GroundTruthManager."""

    def test_initialization(self):
        """Test manager initializes correctly."""
        gt = GroundTruthManager(num_identities=10)
        assert gt.num_identities == 10
        assert gt.total_events == 0

    def test_record_event(self):
        """Test recording events."""
        gt = GroundTruthManager(num_identities=5)

        entry = gt.record_event(
            event_id="evt_001",
            identity_id=2,
            camera_id="camera_01",
            timestamp_ms=1000,
            frame_number=30,
        )

        assert entry.event_id == "evt_001"
        assert entry.true_identity_id == 2
        assert gt.total_events == 1

    def test_get_true_identity(self):
        """Test retrieving true identity."""
        gt = GroundTruthManager(num_identities=5)
        gt.record_event("evt_001", 3, "camera_01", 1000, 30)

        assert gt.get_true_identity("evt_001") == 3
        assert gt.get_true_identity("nonexistent") is None

    def test_cross_camera_events(self):
        """Test cross-camera event detection."""
        gt = GroundTruthManager(num_identities=3)

        # Person 0 appears in camera_01, then camera_02
        gt.record_event("evt_001", 0, "camera_01", 1000, 30)
        gt.record_event("evt_002", 0, "camera_02", 2000, 60)  # Cross-camera
        gt.record_event("evt_003", 0, "camera_02", 3000, 90)  # Same camera

        cross_camera = gt.get_cross_camera_events()
        assert len(cross_camera) == 1
        assert cross_camera[0][0].camera_id == "camera_01"
        assert cross_camera[0][1].camera_id == "camera_02"

    def test_identity_state_tracking(self):
        """Test identity state updates."""
        gt = GroundTruthManager(num_identities=3)

        gt.record_event("evt_001", 1, "camera_01", 1000, 30)
        gt.record_event("evt_002", 1, "camera_02", 2000, 60)

        state = gt.get_identity_state(1)
        assert state is not None
        assert state.current_camera == "camera_02"
        assert state.total_appearances == 2
        assert "camera_01" in state.camera_history
        assert "camera_02" in state.camera_history


class TestStreamGenerator:
    """Tests for StreamGenerator."""

    def test_initialization(self):
        """Test generator initializes correctly."""
        config = StreamConfig(num_people=10, fps=30, num_cameras=4, duration_sec=5, seed=42)
        gen = StreamGenerator(config)
        assert len(gen.camera_ids) == 4

    def test_generate_events(self):
        """Test event generation."""
        config = StreamConfig(num_people=5, fps=10, num_cameras=2, duration_sec=2, seed=42)
        gen = StreamGenerator(config)

        events = gen.generate_batch()

        assert len(events) > 0
        for event in events:
            assert event.event_id.startswith("evt_")
            assert event.camera_id in gen.camera_ids
            assert len(event.embedding) == config.embedding_dim

    def test_ground_truth_recorded(self):
        """Test ground truth is recorded for all events."""
        config = StreamConfig(num_people=5, fps=10, num_cameras=2, duration_sec=1, seed=42)
        gen = StreamGenerator(config)

        events = gen.generate_batch()
        gt = gen.get_ground_truth()

        for event in events:
            true_id = gt.get_true_identity(event.event_id)
            assert true_id is not None
            assert true_id == event._true_identity

    def test_statistics(self):
        """Test statistics generation."""
        config = StreamConfig(num_people=5, fps=10, num_cameras=2, duration_sec=2, seed=42)
        gen = StreamGenerator(config)

        gen.generate_batch()
        stats = gen.get_statistics()

        assert "total_frames" in stats
        assert "total_events" in stats
        assert "events_per_camera" in stats
        assert stats["total_events"] > 0

    def test_reproducibility(self):
        """Test that seed provides reproducibility."""
        config = StreamConfig(num_people=5, fps=10, num_cameras=2, duration_sec=1, seed=42)

        gen1 = StreamGenerator(config)
        events1 = gen1.generate_batch()

        gen2 = StreamGenerator(config)
        events2 = gen2.generate_batch()

        assert len(events1) == len(events2)
        for e1, e2 in zip(events1, events2):
            assert e1.event_id == e2.event_id
            assert e1.camera_id == e2.camera_id
            assert np.allclose(e1.embedding, e2.embedding)


class TestStreamConfig:
    """Tests for StreamConfig validation."""

    def test_default_values(self):
        """Test default configuration values."""
        config = StreamConfig()
        assert config.num_people == 10
        assert config.fps == 30
        assert config.num_cameras == 4
        assert config.duration_sec == 30

    def test_validation_bounds(self):
        """Test configuration validation."""
        # Valid config
        config = StreamConfig(num_people=50, fps=60, num_cameras=10)
        assert config.num_people == 50

        # Invalid values should raise validation errors
        with pytest.raises(ValueError):
            StreamConfig(num_people=0)  # Must be >= 1

        with pytest.raises(ValueError):
            StreamConfig(num_people=101)  # Must be <= 100

        with pytest.raises(ValueError):
            StreamConfig(fps=0)  # Must be >= 1

        with pytest.raises(ValueError):
            StreamConfig(noise_level=1.5)  # Must be <= 1.0
