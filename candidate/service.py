"""Candidate tracking service implementation.

This is the main file you need to implement for the DeepSORT challenge.
Your task is to process detection events from multiple cameras and
maintain consistent track IDs for the same person across cameras.

Key concepts:
- Each DetectionEvent contains an embedding (512-dim vector) representing
  a person's appearance at a specific time and camera
- Your job is to assign a track_id that stays consistent for the same person
- The same person may appear in different cameras at different times
- Use embedding similarity (cosine similarity) to match detections

Tips:
- Store embeddings for known tracks and compare new detections
- Consider using a similarity threshold (e.g., 0.7) for matching
- Handle track creation when no match is found
- Consider temporal information (recent tracks are more likely matches)
"""

import time
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np
from numpy.typing import NDArray


@dataclass
class Detection:
    """A detection event from a camera."""

    event_id: str
    timestamp_ms: int
    camera_id: str
    embedding: NDArray[np.float32]
    frame_number: int


@dataclass
class TrackingResult:
    """Result of processing a detection."""

    event_id: str
    assigned_track_id: str
    processing_time_us: int
    confidence: float


@dataclass
class Track:
    """Represents a tracked identity."""

    track_id: str
    embeddings: list[NDArray[np.float32]] = field(default_factory=list)
    last_seen_ms: int = 0
    camera_history: list[str] = field(default_factory=list)

    def get_representative_embedding(self) -> NDArray[np.float32]:
        """Get a representative embedding for this track.

        You might want to implement different strategies here:
        - Use the most recent embedding
        - Average all embeddings
        - Use a weighted average favoring recent embeddings
        """
        if not self.embeddings:
            raise ValueError("Track has no embeddings")

        # Simple strategy: use the mean of recent embeddings
        recent = self.embeddings[-5:]  # Last 5 embeddings
        mean_embedding = np.mean(recent, axis=0)
        # Normalize to unit vector
        norm = np.linalg.norm(mean_embedding)
        if norm > 0:
            mean_embedding = mean_embedding / norm
        return mean_embedding


class TrackingService:
    """Main tracking service implementation.

    Implement your tracking logic here. The service receives detection
    events one at a time and must return a consistent track ID for
    each person.
    """

    def __init__(self, similarity_threshold: float = 0.7, max_embeddings_per_track: int = 20):
        """Initialize the tracking service.

        Args:
            similarity_threshold: Minimum cosine similarity for matching
            max_embeddings_per_track: Maximum embeddings to store per track
        """
        self.similarity_threshold = similarity_threshold
        self.max_embeddings_per_track = max_embeddings_per_track

        # Track storage: track_id -> Track
        self.tracks: dict[str, Track] = {}

        # Counter for generating new track IDs
        self._next_track_id = 0

    def process_detection(self, detection: Detection) -> TrackingResult:
        """Process a single detection event.

        This is the main method you need to implement.

        Args:
            detection: The detection event to process

        Returns:
            TrackingResult with assigned track ID
        """
        start_time = time.perf_counter_ns()

        # Find best matching track
        best_track_id, best_similarity = self._find_best_match(detection.embedding)

        if best_track_id is not None and best_similarity >= self.similarity_threshold:
            # Match found - update existing track
            track = self.tracks[best_track_id]
            self._update_track(track, detection)
            confidence = best_similarity
        else:
            # No match - create new track
            best_track_id = self._create_track(detection)
            confidence = 1.0  # New track has full confidence

        processing_time_us = (time.perf_counter_ns() - start_time) // 1000

        return TrackingResult(
            event_id=detection.event_id,
            assigned_track_id=best_track_id,
            processing_time_us=processing_time_us,
            confidence=confidence,
        )

    def _find_best_match(self, embedding: NDArray[np.float32]) -> tuple[str | None, float]:
        """Find the best matching track for an embedding.

        Args:
            embedding: The embedding to match

        Returns:
            Tuple of (track_id, similarity) or (None, 0.0) if no match
        """
        best_track_id = None
        best_similarity = 0.0

        for track_id, track in self.tracks.items():
            if not track.embeddings:
                continue

            rep_embedding = track.get_representative_embedding()
            similarity = self._cosine_similarity(embedding, rep_embedding)

            if similarity > best_similarity:
                best_similarity = similarity
                best_track_id = track_id

        return best_track_id, best_similarity

    def _cosine_similarity(
        self, a: NDArray[np.float32], b: NDArray[np.float32]
    ) -> float:
        """Compute cosine similarity between two embeddings."""
        return float(np.dot(a, b))  # Assumes unit vectors

    def _create_track(self, detection: Detection) -> str:
        """Create a new track from a detection."""
        track_id = f"track_{self._next_track_id:06d}"
        self._next_track_id += 1

        track = Track(
            track_id=track_id,
            embeddings=[detection.embedding],
            last_seen_ms=detection.timestamp_ms,
            camera_history=[detection.camera_id],
        )
        self.tracks[track_id] = track

        return track_id

    def _update_track(self, track: Track, detection: Detection) -> None:
        """Update an existing track with a new detection."""
        track.embeddings.append(detection.embedding)
        track.last_seen_ms = detection.timestamp_ms

        if detection.camera_id not in track.camera_history[-3:]:
            track.camera_history.append(detection.camera_id)

        # Limit stored embeddings
        if len(track.embeddings) > self.max_embeddings_per_track:
            track.embeddings = track.embeddings[-self.max_embeddings_per_track:]

    def get_track_count(self) -> int:
        """Get the number of active tracks."""
        return len(self.tracks)

    def reset(self) -> None:
        """Reset the tracking service."""
        self.tracks.clear()
        self._next_track_id = 0
