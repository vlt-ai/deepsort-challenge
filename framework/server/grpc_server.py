"""gRPC streaming server for the tracking challenge."""

import asyncio
import logging
import time
from collections.abc import AsyncIterator
from concurrent import futures
from typing import Callable

import grpc

from ..config import FrameworkConfig, ServerConfig
from ..evaluator.metrics import MetricsCollector
from ..generator.ground_truth import GroundTruthManager
from ..generator.stream import DetectionEvent, StreamGenerator

# Import generated protobuf modules (will be generated from proto file)
try:
    from proto import tracking_pb2, tracking_pb2_grpc
except ImportError:
    tracking_pb2 = None
    tracking_pb2_grpc = None

logger = logging.getLogger(__name__)


def detection_to_proto(event: DetectionEvent):
    """Convert DetectionEvent to protobuf message."""
    if tracking_pb2 is None:
        raise ImportError("Proto files not generated. Run: python -m grpc_tools.protoc ...")

    bbox = tracking_pb2.BoundingBox(
        x=event.bbox_x,
        y=event.bbox_y,
        width=event.bbox_width,
        height=event.bbox_height,
    )

    return tracking_pb2.DetectionEvent(
        event_id=event.event_id,
        timestamp_ms=event.timestamp_ms,
        camera_id=event.camera_id,
        embedding=event.embedding,
        bbox=bbox,
        frame_number=event.frame_number,
    )


class TrackingServiceServicer:
    """gRPC servicer for the tracking challenge.

    This servicer handles bidirectional streaming, sending detection events
    to the candidate and receiving tracking results.
    """

    def __init__(
        self,
        stream_generator: StreamGenerator,
        metrics_collector: MetricsCollector,
        on_complete: Callable[[], None] | None = None,
    ):
        """Initialize the servicer.

        Args:
            stream_generator: Generator for detection events
            metrics_collector: Collector for tracking metrics
            on_complete: Callback when stream completes
        """
        self.stream_generator = stream_generator
        self.metrics = metrics_collector
        self.on_complete = on_complete
        self._events_sent = 0
        self._events_received = 0
        self._start_time: float | None = None

    async def StreamDetections(self, request_iterator, context):
        """Handle bidirectional streaming of detections and results.

        Sends DetectionEvent messages and receives TrackingResult messages.
        """
        if tracking_pb2 is None:
            context.abort(grpc.StatusCode.UNIMPLEMENTED, "Proto files not generated")
            return

        self._start_time = time.time()
        send_times: dict[str, float] = {}

        # Create tasks for sending and receiving
        send_queue: asyncio.Queue = asyncio.Queue()
        receive_done = asyncio.Event()

        async def send_events():
            """Send detection events to client."""
            try:
                for event in self.stream_generator.generate_stream(realtime=True):
                    proto_event = detection_to_proto(event)
                    send_times[event.event_id] = time.time()
                    self._events_sent += 1
                    await send_queue.put(proto_event)
            finally:
                await send_queue.put(None)  # Signal end of stream

        async def yield_events():
            """Yield events from queue."""
            while True:
                event = await send_queue.get()
                if event is None:
                    break
                yield event

        async def receive_results():
            """Receive tracking results from client."""
            try:
                async for result in request_iterator:
                    receive_time = time.time()
                    event_id = result.event_id

                    if event_id in send_times:
                        # Calculate round-trip latency
                        latency_us = (receive_time - send_times[event_id]) * 1_000_000
                        self.metrics.record_latency(latency_us)
                        del send_times[event_id]

                    # Record the tracking result
                    self.metrics.record_result(
                        event_id=event_id,
                        assigned_track_id=result.assigned_track_id,
                        confidence=result.confidence,
                        processing_time_us=result.processing_time_us,
                    )
                    self._events_received += 1
            finally:
                receive_done.set()

        # Start sending and receiving concurrently
        send_task = asyncio.create_task(send_events())
        receive_task = asyncio.create_task(receive_results())

        try:
            # Yield events while also receiving
            async for event in yield_events():
                yield event

            # Wait for all results to be received (with timeout)
            await asyncio.wait_for(receive_done.wait(), timeout=30.0)

        except asyncio.TimeoutError:
            logger.warning("Timeout waiting for all results")
        finally:
            send_task.cancel()
            receive_task.cancel()

            if self.on_complete:
                self.on_complete()

    @property
    def events_sent(self) -> int:
        """Number of events sent."""
        return self._events_sent

    @property
    def events_received(self) -> int:
        """Number of results received."""
        return self._events_received


class TrackingServer:
    """gRPC server for the tracking challenge framework."""

    def __init__(
        self,
        config: FrameworkConfig,
        stream_generator: StreamGenerator | None = None,
        metrics_collector: MetricsCollector | None = None,
    ):
        """Initialize the server.

        Args:
            config: Framework configuration
            stream_generator: Optional pre-configured stream generator
            metrics_collector: Optional pre-configured metrics collector
        """
        self.config = config
        self.server_config = config.server

        # Initialize components
        self.stream_generator = stream_generator or StreamGenerator(config.stream)
        self.metrics = metrics_collector or MetricsCollector(
            ground_truth=self.stream_generator.get_ground_truth(),
            similarity_threshold=config.evaluator.similarity_threshold,
        )

        self._server: grpc.aio.Server | None = None
        self._servicer: TrackingServiceServicer | None = None
        self._completion_event = asyncio.Event()

    def _on_stream_complete(self) -> None:
        """Callback when stream processing completes."""
        self._completion_event.set()

    async def start(self) -> None:
        """Start the gRPC server."""
        if tracking_pb2_grpc is None:
            raise ImportError(
                "Proto files not generated. Run:\n"
                "python -m grpc_tools.protoc -I. --python_out=. --grpc_python_out=. proto/tracking.proto"
            )

        self._servicer = TrackingServiceServicer(
            stream_generator=self.stream_generator,
            metrics_collector=self.metrics,
            on_complete=self._on_stream_complete,
        )

        self._server = grpc.aio.server(
            futures.ThreadPoolExecutor(max_workers=self.server_config.max_workers)
        )
        tracking_pb2_grpc.add_TrackingServiceServicer_to_server(self._servicer, self._server)

        address = f"{self.server_config.host}:{self.server_config.port}"
        self._server.add_insecure_port(address)

        await self._server.start()
        logger.info(f"Server started on {address}")

    async def wait_for_completion(self, timeout: float | None = None) -> bool:
        """Wait for stream processing to complete.

        Args:
            timeout: Maximum time to wait in seconds

        Returns:
            True if completed, False if timed out
        """
        try:
            await asyncio.wait_for(self._completion_event.wait(), timeout=timeout)
            return True
        except asyncio.TimeoutError:
            return False

    async def stop(self, grace: float = 5.0) -> None:
        """Stop the gRPC server.

        Args:
            grace: Grace period for pending RPCs
        """
        if self._server:
            await self._server.stop(grace)
            logger.info("Server stopped")

    def get_metrics(self) -> MetricsCollector:
        """Get the metrics collector."""
        return self.metrics

    def get_ground_truth(self) -> GroundTruthManager:
        """Get the ground truth manager."""
        return self.stream_generator.get_ground_truth()

    def get_stream_stats(self) -> dict:
        """Get stream generation statistics."""
        return self.stream_generator.get_statistics()


async def run_server(config: FrameworkConfig) -> tuple[TrackingServer, MetricsCollector]:
    """Run the tracking server and wait for completion.

    Args:
        config: Framework configuration

    Returns:
        Tuple of (server, metrics_collector)
    """
    server = TrackingServer(config)
    await server.start()

    try:
        # Wait for stream to complete or timeout
        timeout = config.stream.duration_sec + 60  # Add buffer for processing
        completed = await server.wait_for_completion(timeout=timeout)

        if not completed:
            logger.warning("Server timed out waiting for completion")

    finally:
        await server.stop()

    return server, server.get_metrics()
