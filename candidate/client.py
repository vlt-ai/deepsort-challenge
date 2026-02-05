"""gRPC client for connecting to the tracking challenge server.

This client connects to the framework's gRPC server, receives detection
events, processes them through your TrackingService, and sends back results.

Usage:
    python -m candidate.client [--host localhost] [--port 50051]
"""

import argparse
import asyncio
import logging
import sys
import time
from typing import AsyncIterator

import grpc
import numpy as np

from .service import Detection, TrackingService

# Import generated protobuf modules
try:
    from proto import tracking_pb2, tracking_pb2_grpc
except ImportError:
    print("Error: Proto files not generated.")
    print("Run: python -m grpc_tools.protoc -I. --python_out=. --grpc_python_out=. proto/tracking.proto")
    sys.exit(1)

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


class TrackingClient:
    """gRPC client for the tracking challenge."""

    def __init__(self, host: str = "localhost", port: int = 50051):
        """Initialize the client.

        Args:
            host: Server hostname
            port: Server port
        """
        self.host = host
        self.port = port
        self.service = TrackingService()
        self._events_processed = 0
        self._start_time: float | None = None

    def _proto_to_detection(self, event: tracking_pb2.DetectionEvent) -> Detection:
        """Convert protobuf DetectionEvent to Detection."""
        return Detection(
            event_id=event.event_id,
            timestamp_ms=event.timestamp_ms,
            camera_id=event.camera_id,
            embedding=np.array(event.embedding, dtype=np.float32),
            frame_number=event.frame_number,
        )

    def _result_to_proto(self, result) -> tracking_pb2.TrackingResult:
        """Convert TrackingResult to protobuf."""
        return tracking_pb2.TrackingResult(
            event_id=result.event_id,
            assigned_track_id=result.assigned_track_id,
            processing_time_us=result.processing_time_us,
            confidence=result.confidence,
        )

    async def _process_stream(
        self, event_stream: AsyncIterator[tracking_pb2.DetectionEvent]
    ) -> AsyncIterator[tracking_pb2.TrackingResult]:
        """Process incoming detection events and yield results.

        Args:
            event_stream: Stream of DetectionEvent messages

        Yields:
            TrackingResult messages
        """
        async for event in event_stream:
            if self._start_time is None:
                self._start_time = time.time()

            # Convert proto to Detection
            detection = self._proto_to_detection(event)

            # Process through tracking service
            result = self.service.process_detection(detection)

            # Convert result to proto and yield
            yield self._result_to_proto(result)

            self._events_processed += 1
            if self._events_processed % 100 == 0:
                elapsed = time.time() - self._start_time
                rate = self._events_processed / elapsed if elapsed > 0 else 0
                logger.info(
                    f"Processed {self._events_processed} events "
                    f"({rate:.1f} evt/s, {self.service.get_track_count()} tracks)"
                )

    async def run(self) -> None:
        """Connect to server and process the detection stream."""
        address = f"{self.host}:{self.port}"
        logger.info(f"Connecting to {address}...")

        async with grpc.aio.insecure_channel(address) as channel:
            stub = tracking_pb2_grpc.TrackingServiceStub(channel)

            logger.info("Connected. Waiting for detection stream...")

            try:
                # Create bidirectional stream
                async def request_iterator():
                    """Generate results as we process events."""
                    # We need to wrap our processing in a way that allows
                    # bidirectional streaming. The server sends events,
                    # we process them and send back results.
                    pass  # This is handled by call.write() below

                # Start the bidirectional stream
                call = stub.StreamDetections()

                # Process incoming events
                async for event in call:
                    if self._start_time is None:
                        self._start_time = time.time()

                    detection = self._proto_to_detection(event)
                    result = self.service.process_detection(detection)
                    await call.write(self._result_to_proto(result))

                    self._events_processed += 1
                    if self._events_processed % 100 == 0:
                        elapsed = time.time() - self._start_time
                        rate = self._events_processed / elapsed if elapsed > 0 else 0
                        logger.info(
                            f"Processed {self._events_processed} events "
                            f"({rate:.1f} evt/s, {self.service.get_track_count()} tracks)"
                        )

                await call.done_writing()

            except grpc.aio.AioRpcError as e:
                if e.code() == grpc.StatusCode.CANCELLED:
                    logger.info("Stream cancelled (server completed)")
                else:
                    logger.error(f"RPC error: {e.code()} - {e.details()}")
                    raise

        # Print final statistics
        if self._start_time:
            elapsed = time.time() - self._start_time
            logger.info(f"\n{'='*50}")
            logger.info(f"Completed!")
            logger.info(f"Total events: {self._events_processed}")
            logger.info(f"Total time: {elapsed:.2f}s")
            logger.info(f"Average rate: {self._events_processed / elapsed:.1f} evt/s")
            logger.info(f"Unique tracks: {self.service.get_track_count()}")
            logger.info(f"{'='*50}")


async def main() -> None:
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Tracking challenge client")
    parser.add_argument("--host", default="localhost", help="Server host")
    parser.add_argument("--port", type=int, default=50051, help="Server port")
    args = parser.parse_args()

    client = TrackingClient(host=args.host, port=args.port)
    await client.run()


if __name__ == "__main__":
    asyncio.run(main())
