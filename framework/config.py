"""Configuration for the DeepSORT challenge framework."""

from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings


class StreamConfig(BaseModel):
    """Configuration for stream generation."""

    num_people: int = Field(default=10, ge=1, le=100, description="Number of unique people")
    fps: int = Field(default=30, ge=1, le=60, description="Frames per second")
    num_cameras: int = Field(default=4, ge=1, le=10, description="Number of cameras")
    duration_sec: int = Field(default=30, ge=1, le=600, description="Test duration in seconds")
    noise_level: float = Field(
        default=0.1, ge=0.0, le=1.0, description="Embedding noise level"
    )
    occlusion_rate: float = Field(
        default=0.1, ge=0.0, le=1.0, description="Rate of temporary disappearances"
    )
    cross_camera_rate: float = Field(
        default=0.2, ge=0.0, le=1.0, description="Rate of cross-camera appearances"
    )
    embedding_dim: int = Field(default=512, description="Embedding dimension")
    seed: int | None = Field(default=None, description="Random seed for reproducibility")


class ServerConfig(BaseModel):
    """Configuration for gRPC server."""

    host: str = Field(default="localhost", description="Server host")
    port: int = Field(default=50051, ge=1024, le=65535, description="Server port")
    max_workers: int = Field(default=4, ge=1, le=32, description="Max gRPC workers")


class EvaluatorConfig(BaseModel):
    """Configuration for evaluation."""

    similarity_threshold: float = Field(
        default=0.7, ge=0.0, le=1.0, description="Embedding similarity threshold for matching"
    )
    latency_warning_ms: float = Field(
        default=100.0, ge=0.0, description="Latency warning threshold in ms"
    )


class FrameworkConfig(BaseSettings):
    """Main framework configuration."""

    stream: StreamConfig = Field(default_factory=StreamConfig)
    server: ServerConfig = Field(default_factory=ServerConfig)
    evaluator: EvaluatorConfig = Field(default_factory=EvaluatorConfig)

    model_config = {"env_prefix": "DEEPSORT_"}


def get_default_config() -> FrameworkConfig:
    """Get default framework configuration."""
    return FrameworkConfig()
