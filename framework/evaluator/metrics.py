"""Metrics collection for tracking evaluation."""

import statistics
import time
from dataclasses import dataclass, field
from typing import Any

from ..generator.ground_truth import GroundTruthManager


@dataclass
class TrackingResultRecord:
    """Record of a single tracking result."""

    event_id: str
    assigned_track_id: str
    confidence: float
    processing_time_us: int
    receive_time: float


@dataclass
class LatencyStats:
    """Latency statistics."""

    count: int = 0
    min_us: float = 0.0
    max_us: float = 0.0
    mean_us: float = 0.0
    p50_us: float = 0.0
    p95_us: float = 0.0
    p99_us: float = 0.0


@dataclass
class AccuracyMetrics:
    """Accuracy metrics for tracking evaluation."""

    total_events: int = 0
    matched_events: int = 0
    id_switches: int = 0
    false_positives: int = 0
    false_negatives: int = 0
    mota: float = 0.0  # Multi-Object Tracking Accuracy
    precision: float = 0.0
    recall: float = 0.0


@dataclass
class ThroughputStats:
    """Throughput statistics."""

    total_events: int = 0
    duration_sec: float = 0.0
    events_per_second: float = 0.0


class MetricsCollector:
    """Collects and computes metrics for tracking evaluation.

    Tracks latency, throughput, and accuracy metrics by comparing
    candidate results against ground truth.
    """

    def __init__(
        self,
        ground_truth: GroundTruthManager,
        similarity_threshold: float = 0.7,
    ):
        """Initialize the metrics collector.

        Args:
            ground_truth: Ground truth manager with true identities
            similarity_threshold: Threshold for identity matching
        """
        self.ground_truth = ground_truth
        self.similarity_threshold = similarity_threshold

        # Latency tracking
        self._latencies_us: list[float] = []

        # Result tracking
        self._results: dict[str, TrackingResultRecord] = {}

        # Track ID mapping (candidate track ID -> set of true identity IDs)
        self._track_to_identities: dict[str, set[int]] = {}

        # Identity mapping (true identity ID -> set of track IDs assigned)
        self._identity_to_tracks: dict[int, set[str]] = {}

        # Timing
        self._start_time: float | None = None
        self._end_time: float | None = None

    def start(self) -> None:
        """Mark the start of evaluation."""
        self._start_time = time.time()

    def stop(self) -> None:
        """Mark the end of evaluation."""
        self._end_time = time.time()

    def record_latency(self, latency_us: float) -> None:
        """Record a latency measurement.

        Args:
            latency_us: Latency in microseconds
        """
        self._latencies_us.append(latency_us)

    def record_result(
        self,
        event_id: str,
        assigned_track_id: str,
        confidence: float,
        processing_time_us: int,
    ) -> None:
        """Record a tracking result from the candidate.

        Args:
            event_id: Event identifier
            assigned_track_id: Track ID assigned by candidate
            confidence: Confidence score
            processing_time_us: Processing time reported by candidate
        """
        record = TrackingResultRecord(
            event_id=event_id,
            assigned_track_id=assigned_track_id,
            confidence=confidence,
            processing_time_us=processing_time_us,
            receive_time=time.time(),
        )
        self._results[event_id] = record

        # Update track/identity mappings
        true_identity = self.ground_truth.get_true_identity(event_id)
        if true_identity is not None:
            # Track -> Identities
            if assigned_track_id not in self._track_to_identities:
                self._track_to_identities[assigned_track_id] = set()
            self._track_to_identities[assigned_track_id].add(true_identity)

            # Identity -> Tracks
            if true_identity not in self._identity_to_tracks:
                self._identity_to_tracks[true_identity] = set()
            self._identity_to_tracks[true_identity].add(assigned_track_id)

    def compute_latency_stats(self) -> LatencyStats:
        """Compute latency statistics."""
        if not self._latencies_us:
            return LatencyStats()

        sorted_latencies = sorted(self._latencies_us)
        n = len(sorted_latencies)

        return LatencyStats(
            count=n,
            min_us=min(sorted_latencies),
            max_us=max(sorted_latencies),
            mean_us=statistics.mean(sorted_latencies),
            p50_us=sorted_latencies[int(n * 0.50)],
            p95_us=sorted_latencies[int(n * 0.95)] if n > 20 else sorted_latencies[-1],
            p99_us=sorted_latencies[int(n * 0.99)] if n > 100 else sorted_latencies[-1],
        )

    def compute_throughput_stats(self) -> ThroughputStats:
        """Compute throughput statistics."""
        if self._start_time is None:
            return ThroughputStats()

        end_time = self._end_time or time.time()
        duration = end_time - self._start_time
        total_events = len(self._results)

        return ThroughputStats(
            total_events=total_events,
            duration_sec=duration,
            events_per_second=total_events / duration if duration > 0 else 0.0,
        )

    def compute_accuracy_metrics(self) -> AccuracyMetrics:
        """Compute accuracy metrics (MOTA, ID switches, etc.)."""
        total_gt_events = self.ground_truth.total_events
        total_results = len(self._results)

        # Count correctly matched events and ID switches
        matched = 0
        id_switches = 0

        # Track the last track ID assigned to each identity
        last_track_for_identity: dict[int, str] = {}

        # Process events in order
        for entry in self.ground_truth.get_all_entries():
            event_id = entry.event_id
            true_id = entry.true_identity_id

            if event_id in self._results:
                result = self._results[event_id]
                assigned_track = result.assigned_track_id

                # Check if this is a consistent assignment
                # (same identity should get same track ID)
                if true_id in last_track_for_identity:
                    if last_track_for_identity[true_id] != assigned_track:
                        id_switches += 1

                last_track_for_identity[true_id] = assigned_track

                # Check if the track ID is predominantly used for this identity
                # (a track should map to primarily one identity)
                if assigned_track in self._track_to_identities:
                    identities_for_track = self._track_to_identities[assigned_track]
                    if len(identities_for_track) == 1:
                        matched += 1
                    else:
                        # Partial match - track is shared across identities
                        pass

        # False positives: events with no ground truth (shouldn't happen in this setup)
        false_positives = sum(
            1 for eid in self._results if self.ground_truth.get_true_identity(eid) is None
        )

        # False negatives: ground truth events with no result
        false_negatives = total_gt_events - total_results

        # MOTA = 1 - (FN + FP + ID_switches) / total_gt
        # Clamped to [0, 1] for readability
        if total_gt_events > 0:
            mota = 1.0 - (false_negatives + false_positives + id_switches) / total_gt_events
            mota = max(0.0, min(1.0, mota))
        else:
            mota = 0.0

        # Precision and recall
        precision = matched / total_results if total_results > 0 else 0.0
        recall = matched / total_gt_events if total_gt_events > 0 else 0.0

        return AccuracyMetrics(
            total_events=total_gt_events,
            matched_events=matched,
            id_switches=id_switches,
            false_positives=false_positives,
            false_negatives=false_negatives,
            mota=mota,
            precision=precision,
            recall=recall,
        )

    def get_summary(self) -> dict[str, Any]:
        """Get a summary of all metrics."""
        latency = self.compute_latency_stats()
        throughput = self.compute_throughput_stats()
        accuracy = self.compute_accuracy_metrics()

        return {
            "latency": {
                "count": latency.count,
                "min_ms": latency.min_us / 1000,
                "max_ms": latency.max_us / 1000,
                "mean_ms": latency.mean_us / 1000,
                "p50_ms": latency.p50_us / 1000,
                "p95_ms": latency.p95_us / 1000,
                "p99_ms": latency.p99_us / 1000,
            },
            "throughput": {
                "total_events": throughput.total_events,
                "duration_sec": throughput.duration_sec,
                "events_per_second": throughput.events_per_second,
            },
            "accuracy": {
                "total_events": accuracy.total_events,
                "matched_events": accuracy.matched_events,
                "id_switches": accuracy.id_switches,
                "false_positives": accuracy.false_positives,
                "false_negatives": accuracy.false_negatives,
                "mota": accuracy.mota,
                "precision": accuracy.precision,
                "recall": accuracy.recall,
            },
            "identity_consistency": {
                "unique_tracks": len(self._track_to_identities),
                "unique_identities": len(self._identity_to_tracks),
                "avg_tracks_per_identity": (
                    statistics.mean(len(t) for t in self._identity_to_tracks.values())
                    if self._identity_to_tracks
                    else 0.0
                ),
                "avg_identities_per_track": (
                    statistics.mean(len(i) for i in self._track_to_identities.values())
                    if self._track_to_identities
                    else 0.0
                ),
            },
        }

    def reset(self) -> None:
        """Reset all collected metrics."""
        self._latencies_us.clear()
        self._results.clear()
        self._track_to_identities.clear()
        self._identity_to_tracks.clear()
        self._start_time = None
        self._end_time = None
