"""Camera stream simulator for generating detection events."""

import time
import uuid
from dataclasses import dataclass
from typing import Iterator

import numpy as np

from ..config import StreamConfig
from .embeddings import EmbeddingGenerator
from .ground_truth import GroundTruthManager


@dataclass
class DetectionEvent:
    """A detection event from a camera stream."""

    event_id: str
    timestamp_ms: int
    camera_id: str
    embedding: list[float]
    bbox_x: float
    bbox_y: float
    bbox_width: float
    bbox_height: float
    frame_number: int

    # Hidden ground truth (not exposed to candidates)
    _true_identity: int | None = None


@dataclass
class PersonState:
    """Internal state for tracking a person in the simulation."""

    identity_id: int
    current_camera: str | None
    last_appearance_ms: int
    is_occluded: bool
    occlusion_end_ms: int


class StreamGenerator:
    """Generates synthetic camera detection streams.

    Simulates multiple cameras observing people moving through a space,
    with configurable rates of cross-camera appearances and occlusions.
    """

    def __init__(self, config: StreamConfig):
        """Initialize the stream generator.

        Args:
            config: Stream configuration parameters
        """
        self.config = config
        self.rng = np.random.default_rng(config.seed)

        # Initialize components
        self.embedding_generator = EmbeddingGenerator(
            num_identities=config.num_people,
            embedding_dim=config.embedding_dim,
            noise_level=config.noise_level,
            seed=config.seed,
        )
        self.ground_truth = GroundTruthManager(num_identities=config.num_people)

        # Initialize camera IDs
        self.camera_ids = [f"camera_{i:02d}" for i in range(config.num_cameras)]

        # Initialize person states
        self._person_states: dict[int, PersonState] = {}
        self._initialize_person_states()

        # Stream state
        self._frame_count = 0
        self._event_count = 0

    def _initialize_person_states(self) -> None:
        """Initialize state for all people in the simulation."""
        for identity_id in range(self.config.num_people):
            # Randomly assign initial camera (or None if not yet appeared)
            initial_camera = self.rng.choice(self.camera_ids) if self.rng.random() > 0.3 else None
            self._person_states[identity_id] = PersonState(
                identity_id=identity_id,
                current_camera=initial_camera,
                last_appearance_ms=0,
                is_occluded=False,
                occlusion_end_ms=0,
            )

    def _generate_bounding_box(self) -> tuple[float, float, float, float]:
        """Generate a random bounding box (normalized coordinates)."""
        # Random position with reasonable person-sized box
        width = 0.05 + self.rng.random() * 0.1  # 5-15% of frame width
        height = 0.1 + self.rng.random() * 0.2  # 10-30% of frame height
        x = self.rng.random() * (1.0 - width)
        y = self.rng.random() * (1.0 - height)
        return x, y, width, height

    def _update_person_state(self, state: PersonState, current_time_ms: int) -> None:
        """Update person state for potential camera switches and occlusions."""
        # Check if occlusion ended
        if state.is_occluded and current_time_ms >= state.occlusion_end_ms:
            state.is_occluded = False

        # Random chance of occlusion starting
        if not state.is_occluded and self.rng.random() < self.config.occlusion_rate * 0.01:
            state.is_occluded = True
            # Occlusion lasts 0.5-3 seconds
            occlusion_duration = int((0.5 + self.rng.random() * 2.5) * 1000)
            state.occlusion_end_ms = current_time_ms + occlusion_duration

        # Random chance of camera switch (cross-camera appearance)
        if (
            state.current_camera is not None
            and not state.is_occluded
            and self.rng.random() < self.config.cross_camera_rate * 0.01
        ):
            # Switch to a different camera
            other_cameras = [c for c in self.camera_ids if c != state.current_camera]
            if other_cameras:
                state.current_camera = self.rng.choice(other_cameras)

        # Chance for person to appear if not currently visible
        if state.current_camera is None and self.rng.random() < 0.02:
            state.current_camera = self.rng.choice(self.camera_ids)

    def _generate_frame_events(self, frame_number: int, timestamp_ms: int) -> list[DetectionEvent]:
        """Generate detection events for a single frame across all cameras."""
        events = []

        for identity_id, state in self._person_states.items():
            self._update_person_state(state, timestamp_ms)

            # Skip if person is occluded or not in any camera view
            if state.is_occluded or state.current_camera is None:
                continue

            # Generate detection event
            embedding = self.embedding_generator.get_embedding(identity_id)
            bbox = self._generate_bounding_box()

            event_id = f"evt_{self._event_count:08d}"
            self._event_count += 1

            event = DetectionEvent(
                event_id=event_id,
                timestamp_ms=timestamp_ms,
                camera_id=state.current_camera,
                embedding=embedding.tolist(),
                bbox_x=bbox[0],
                bbox_y=bbox[1],
                bbox_width=bbox[2],
                bbox_height=bbox[3],
                frame_number=frame_number,
                _true_identity=identity_id,
            )
            events.append(event)

            # Record ground truth
            self.ground_truth.record_event(
                event_id=event_id,
                identity_id=identity_id,
                camera_id=state.current_camera,
                timestamp_ms=timestamp_ms,
                frame_number=frame_number,
            )

            state.last_appearance_ms = timestamp_ms

        return events

    def generate_stream(self, realtime: bool = False) -> Iterator[DetectionEvent]:
        """Generate a stream of detection events.

        Args:
            realtime: If True, pace events according to FPS timing

        Yields:
            DetectionEvent objects
        """
        frame_interval_ms = 1000 // self.config.fps
        total_frames = self.config.duration_sec * self.config.fps
        start_time = time.time() if realtime else None

        for frame_num in range(total_frames):
            timestamp_ms = frame_num * frame_interval_ms

            # Generate events for this frame
            events = self._generate_frame_events(frame_num, timestamp_ms)

            # Shuffle events within frame (cameras may report at slightly different times)
            self.rng.shuffle(events)

            for event in events:
                if realtime and start_time is not None:
                    # Wait until it's time to emit this event
                    target_time = start_time + (timestamp_ms / 1000.0)
                    sleep_time = target_time - time.time()
                    if sleep_time > 0:
                        time.sleep(sleep_time)

                yield event

            self._frame_count += 1

    def generate_batch(self) -> list[DetectionEvent]:
        """Generate all events as a batch (non-streaming)."""
        return list(self.generate_stream(realtime=False))

    def get_ground_truth(self) -> GroundTruthManager:
        """Get the ground truth manager with recorded events."""
        return self.ground_truth

    def get_statistics(self) -> dict:
        """Get stream generation statistics."""
        return {
            "total_frames": self._frame_count,
            "total_events": self._event_count,
            "active_identities": self.ground_truth.active_identities,
            "cross_camera_events": len(self.ground_truth.get_cross_camera_events()),
            "events_per_camera": {
                cam: len(self.ground_truth.get_entries_by_camera(cam)) for cam in self.camera_ids
            },
        }

    def reset(self) -> None:
        """Reset the stream generator to initial state."""
        self._frame_count = 0
        self._event_count = 0
        self.ground_truth.clear()
        self.embedding_generator.reset_drift()
        self._initialize_person_states()
