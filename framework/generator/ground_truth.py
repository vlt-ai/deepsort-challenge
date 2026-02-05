"""Ground truth management for tracking evaluation."""

from dataclasses import dataclass, field
from typing import Iterator


@dataclass
class GroundTruthEntry:
    """A single ground truth entry mapping event to identity."""

    event_id: str
    true_identity_id: int
    camera_id: str
    timestamp_ms: int
    frame_number: int


@dataclass
class IdentityState:
    """State tracking for a single identity."""

    identity_id: int
    current_camera: str | None = None
    last_seen_timestamp: int = 0
    total_appearances: int = 0
    camera_history: list[str] = field(default_factory=list)


class GroundTruthManager:
    """Manages ground truth data for tracking evaluation.

    This class maintains the hidden true identity for each detection event,
    enabling accurate evaluation of candidate tracking solutions.
    """

    def __init__(self, num_identities: int):
        """Initialize the ground truth manager.

        Args:
            num_identities: Number of unique identities in the test
        """
        self.num_identities = num_identities
        self._entries: dict[str, GroundTruthEntry] = {}
        self._identity_states: dict[int, IdentityState] = {
            i: IdentityState(identity_id=i) for i in range(num_identities)
        }
        self._event_counter = 0

    def record_event(
        self,
        event_id: str,
        identity_id: int,
        camera_id: str,
        timestamp_ms: int,
        frame_number: int,
    ) -> GroundTruthEntry:
        """Record a ground truth event.

        Args:
            event_id: Unique event identifier
            identity_id: True identity (0 to num_identities-1)
            camera_id: Camera where detection occurred
            timestamp_ms: Event timestamp
            frame_number: Frame number

        Returns:
            The recorded ground truth entry
        """
        if identity_id < 0 or identity_id >= self.num_identities:
            raise ValueError(f"Identity ID must be in [0, {self.num_identities - 1}]")

        entry = GroundTruthEntry(
            event_id=event_id,
            true_identity_id=identity_id,
            camera_id=camera_id,
            timestamp_ms=timestamp_ms,
            frame_number=frame_number,
        )
        self._entries[event_id] = entry

        # Update identity state
        state = self._identity_states[identity_id]
        if state.current_camera != camera_id:
            state.camera_history.append(camera_id)
        state.current_camera = camera_id
        state.last_seen_timestamp = timestamp_ms
        state.total_appearances += 1

        self._event_counter += 1
        return entry

    def get_true_identity(self, event_id: str) -> int | None:
        """Get the true identity for an event.

        Args:
            event_id: The event identifier

        Returns:
            True identity ID or None if event not found
        """
        entry = self._entries.get(event_id)
        return entry.true_identity_id if entry else None

    def get_entry(self, event_id: str) -> GroundTruthEntry | None:
        """Get the full ground truth entry for an event."""
        return self._entries.get(event_id)

    def get_identity_state(self, identity_id: int) -> IdentityState | None:
        """Get the current state of an identity."""
        return self._identity_states.get(identity_id)

    def get_all_entries(self) -> Iterator[GroundTruthEntry]:
        """Iterate over all ground truth entries in order."""
        return iter(self._entries.values())

    def get_entries_by_identity(self, identity_id: int) -> list[GroundTruthEntry]:
        """Get all entries for a specific identity."""
        return [e for e in self._entries.values() if e.true_identity_id == identity_id]

    def get_entries_by_camera(self, camera_id: str) -> list[GroundTruthEntry]:
        """Get all entries for a specific camera."""
        return [e for e in self._entries.values() if e.camera_id == camera_id]

    def get_cross_camera_events(self) -> list[tuple[GroundTruthEntry, GroundTruthEntry]]:
        """Get pairs of consecutive events where identity switched cameras.

        Returns:
            List of (previous_event, current_event) tuples
        """
        cross_camera = []
        entries_by_identity: dict[int, list[GroundTruthEntry]] = {}

        for entry in self._entries.values():
            if entry.true_identity_id not in entries_by_identity:
                entries_by_identity[entry.true_identity_id] = []
            entries_by_identity[entry.true_identity_id].append(entry)

        for entries in entries_by_identity.values():
            sorted_entries = sorted(entries, key=lambda e: e.timestamp_ms)
            for i in range(1, len(sorted_entries)):
                if sorted_entries[i].camera_id != sorted_entries[i - 1].camera_id:
                    cross_camera.append((sorted_entries[i - 1], sorted_entries[i]))

        return cross_camera

    @property
    def total_events(self) -> int:
        """Total number of recorded events."""
        return len(self._entries)

    @property
    def active_identities(self) -> int:
        """Number of identities with at least one appearance."""
        return sum(1 for s in self._identity_states.values() if s.total_appearances > 0)

    def clear(self) -> None:
        """Clear all recorded ground truth data."""
        self._entries.clear()
        self._event_counter = 0
        for state in self._identity_states.values():
            state.current_camera = None
            state.last_seen_timestamp = 0
            state.total_appearances = 0
            state.camera_history.clear()
