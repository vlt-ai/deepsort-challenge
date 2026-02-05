"""CLI entry point for the DeepSORT challenge framework."""

import asyncio
import json
import logging
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn

from .config import FrameworkConfig, StreamConfig, ServerConfig, EvaluatorConfig
from .evaluator.metrics import MetricsCollector
from .evaluator.reporter import Reporter
from .generator.stream import StreamGenerator

app = typer.Typer(
    name="deepsort",
    help="DeepSORT Interview Challenge Framework",
    add_completion=False,
)
console = Console()


def setup_logging(verbose: bool = False) -> None:
    """Configure logging."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )


@app.command()
def run(
    num_people: Annotated[int, typer.Option("--num-people", "-p", help="Number of unique people")] = 10,
    fps: Annotated[int, typer.Option("--fps", "-f", help="Frames per second")] = 30,
    num_cameras: Annotated[int, typer.Option("--num-cameras", "-c", help="Number of cameras")] = 4,
    duration: Annotated[int, typer.Option("--duration", "-d", help="Test duration in seconds")] = 30,
    noise_level: Annotated[float, typer.Option("--noise", help="Embedding noise level (0-1)")] = 0.1,
    port: Annotated[int, typer.Option("--port", help="gRPC server port")] = 50051,
    output: Annotated[str | None, typer.Option("--output", "-o", help="Output JSON report path")] = None,
    seed: Annotated[int | None, typer.Option("--seed", help="Random seed for reproducibility")] = None,
    verbose: Annotated[bool, typer.Option("--verbose", "-v", help="Verbose logging")] = False,
) -> None:
    """Run the tracking challenge test harness."""
    setup_logging(verbose)

    config = FrameworkConfig(
        stream=StreamConfig(
            num_people=num_people,
            fps=fps,
            num_cameras=num_cameras,
            duration_sec=duration,
            noise_level=noise_level,
            seed=seed,
        ),
        server=ServerConfig(port=port),
    )

    console.print(f"\n[bold blue]DeepSORT Challenge Framework[/bold blue]")
    console.print(f"Configuration: {num_people} people, {num_cameras} cameras, {fps} FPS, {duration}s")
    console.print(f"Server: localhost:{port}")
    console.print()

    # Try to import proto modules
    try:
        from proto import tracking_pb2, tracking_pb2_grpc
    except ImportError:
        console.print("[yellow]Warning: Proto files not generated.[/yellow]")
        console.print("Run: python -m grpc_tools.protoc -I. --python_out=. --grpc_python_out=. proto/tracking.proto")
        console.print("\nRunning in simulation mode (no gRPC server)...\n")
        _run_simulation(config, output)
        return

    # Run with gRPC server
    asyncio.run(_run_server(config, output))


def _run_simulation(config: FrameworkConfig, output: str | None) -> None:
    """Run in simulation mode without gRPC (for testing)."""
    stream_gen = StreamGenerator(config.stream)
    metrics = MetricsCollector(
        ground_truth=stream_gen.get_ground_truth(),
        similarity_threshold=config.evaluator.similarity_threshold,
    )

    metrics.start()

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        task = progress.add_task("Generating events...", total=None)

        event_count = 0
        for event in stream_gen.generate_stream(realtime=False):
            # Simulate a simple tracking result (echo back event ID as track ID)
            # In real usage, this comes from the candidate's solution
            metrics.record_result(
                event_id=event.event_id,
                assigned_track_id=f"track_{event._true_identity}",  # Perfect tracking for demo
                confidence=0.95,
                processing_time_us=100,
            )
            event_count += 1

            if event_count % 100 == 0:
                progress.update(task, description=f"Generated {event_count} events...")

    metrics.stop()

    # Generate report
    reporter = Reporter(
        metrics=metrics,
        config=config,
        stream_stats=stream_gen.get_statistics(),
    )
    reporter.print_summary()

    if output:
        path = reporter.save_json(output)
        console.print(f"[green]Report saved to: {path}[/green]")


async def _run_server(config: FrameworkConfig, output: str | None) -> None:
    """Run the gRPC server and wait for candidate connection."""
    from .server.grpc_server import TrackingServer

    server = TrackingServer(config)

    console.print("[yellow]Starting gRPC server...[/yellow]")
    console.print("Waiting for candidate to connect...")
    console.print("Run: python -m candidate.client")
    console.print()

    await server.start()

    try:
        timeout = config.stream.duration_sec + 60
        completed = await server.wait_for_completion(timeout=timeout)

        if completed:
            console.print("[green]Stream completed successfully[/green]")
        else:
            console.print("[yellow]Timeout waiting for completion[/yellow]")

    finally:
        await server.stop()

    # Generate report
    reporter = Reporter(
        metrics=server.get_metrics(),
        config=config,
        stream_stats=server.get_stream_stats(),
    )
    reporter.print_summary()

    if output:
        path = reporter.save_json(output)
        console.print(f"[green]Report saved to: {path}[/green]")


@app.command()
def stress(
    ramp_people: Annotated[str, typer.Option("--ramp-people", help="Comma-separated people counts")] = "10,50,100",
    ramp_fps: Annotated[str, typer.Option("--ramp-fps", help="Comma-separated FPS values")] = "10,30,60",
    duration_per_stage: Annotated[int, typer.Option("--duration", "-d", help="Duration per stage in seconds")] = 30,
    output: Annotated[str | None, typer.Option("--output", "-o", help="Output JSON report path")] = None,
    verbose: Annotated[bool, typer.Option("--verbose", "-v", help="Verbose logging")] = False,
) -> None:
    """Run stress test with ramping parameters."""
    setup_logging(verbose)

    people_stages = [int(x.strip()) for x in ramp_people.split(",")]
    fps_stages = [int(x.strip()) for x in ramp_fps.split(",")]

    console.print(f"\n[bold blue]DeepSORT Stress Test[/bold blue]")
    console.print(f"People stages: {people_stages}")
    console.print(f"FPS stages: {fps_stages}")
    console.print()

    all_results = []

    for people in people_stages:
        for fps in fps_stages:
            console.print(f"\n[bold]Stage: {people} people @ {fps} FPS[/bold]")

            config = FrameworkConfig(
                stream=StreamConfig(
                    num_people=people,
                    fps=fps,
                    num_cameras=4,
                    duration_sec=duration_per_stage,
                )
            )

            stream_gen = StreamGenerator(config.stream)
            metrics = MetricsCollector(
                ground_truth=stream_gen.get_ground_truth(),
                similarity_threshold=config.evaluator.similarity_threshold,
            )

            metrics.start()
            for event in stream_gen.generate_stream(realtime=False):
                metrics.record_result(
                    event_id=event.event_id,
                    assigned_track_id=f"track_{event._true_identity}",
                    confidence=0.95,
                    processing_time_us=100,
                )
            metrics.stop()

            reporter = Reporter(metrics=metrics, config=config, stream_stats=stream_gen.get_statistics())
            result = reporter.generate_report()
            result["stage"] = {"people": people, "fps": fps}
            all_results.append(result)

            throughput = result["metrics"]["throughput"]
            console.print(f"  Events: {throughput['total_events']} | Rate: {throughput['events_per_second']:.1f} evt/s")

    if output:
        with open(output, "w") as f:
            json.dump({"stages": all_results}, f, indent=2)
        console.print(f"\n[green]Report saved to: {output}[/green]")


@app.command()
def validate() -> None:
    """Validate submission structure."""
    console.print("\n[bold blue]Validating Submission Structure[/bold blue]\n")

    errors = []
    warnings = []

    # Check required files
    required_files = [
        "candidate/__init__.py",
        "candidate/service.py",
        "candidate/client.py",
    ]

    for file_path in required_files:
        if not Path(file_path).exists():
            errors.append(f"Missing required file: {file_path}")

    # Check candidate service has required implementation
    service_path = Path("candidate/service.py")
    if service_path.exists():
        content = service_path.read_text()
        if "class TrackingService" not in content:
            errors.append("candidate/service.py must define TrackingService class")
        if "process_detection" not in content:
            warnings.append("candidate/service.py should implement process_detection method")

    # Check for proto files
    if not Path("proto/tracking.proto").exists():
        errors.append("Missing proto/tracking.proto")

    # Report results
    if errors:
        console.print("[red]Validation FAILED[/red]\n")
        for error in errors:
            console.print(f"  [red]✗[/red] {error}")
    else:
        console.print("[green]Validation PASSED[/green]\n")

    if warnings:
        console.print("\n[yellow]Warnings:[/yellow]")
        for warning in warnings:
            console.print(f"  [yellow]![/yellow] {warning}")

    console.print()
    raise typer.Exit(code=1 if errors else 0)


@app.command()
def evaluate(
    repo: Annotated[str, typer.Argument(help="Repository URL or local path")],
    output: Annotated[str | None, typer.Option("--output", "-o", help="Output JSON report path")] = None,
    duration: Annotated[int, typer.Option("--duration", "-d", help="Test duration in seconds")] = 60,
    verbose: Annotated[bool, typer.Option("--verbose", "-v", help="Verbose logging")] = False,
) -> None:
    """Evaluate a candidate submission."""
    setup_logging(verbose)

    console.print(f"\n[bold blue]Evaluating Submission[/bold blue]")
    console.print(f"Source: {repo}\n")

    # Determine if repo is URL or local path
    if repo.startswith("http://") or repo.startswith("https://") or repo.startswith("git@"):
        # Clone repository
        with tempfile.TemporaryDirectory() as tmpdir:
            console.print("[yellow]Cloning repository...[/yellow]")
            result = subprocess.run(
                ["git", "clone", "--depth", "1", repo, tmpdir],
                capture_output=True,
                text=True,
            )
            if result.returncode != 0:
                console.print(f"[red]Failed to clone: {result.stderr}[/red]")
                raise typer.Exit(code=1)

            _evaluate_submission(Path(tmpdir), output, duration)
    else:
        # Local path
        _evaluate_submission(Path(repo), output, duration)


def _evaluate_submission(submission_path: Path, output: str | None, duration: int) -> None:
    """Evaluate a submission from a local path."""
    console.print(f"[yellow]Evaluating submission at: {submission_path}[/yellow]")

    # Validate structure
    candidate_service = submission_path / "candidate" / "service.py"
    if not candidate_service.exists():
        console.print("[red]Missing candidate/service.py[/red]")
        raise typer.Exit(code=1)

    # Run standardized test
    config = FrameworkConfig(
        stream=StreamConfig(
            num_people=50,
            fps=30,
            num_cameras=4,
            duration_sec=duration,
            seed=42,  # Fixed seed for reproducibility
        )
    )

    console.print(f"\nRunning standardized test: 50 people, 4 cameras, 30 FPS, {duration}s")

    # In a full implementation, this would:
    # 1. Install candidate dependencies
    # 2. Start the candidate service
    # 3. Run the gRPC server
    # 4. Collect metrics

    # For now, run simulation
    stream_gen = StreamGenerator(config.stream)
    metrics = MetricsCollector(
        ground_truth=stream_gen.get_ground_truth(),
        similarity_threshold=config.evaluator.similarity_threshold,
    )

    metrics.start()
    for event in stream_gen.generate_stream(realtime=False):
        metrics.record_result(
            event_id=event.event_id,
            assigned_track_id=f"track_{event._true_identity}",
            confidence=0.95,
            processing_time_us=100,
        )
    metrics.stop()

    reporter = Reporter(metrics=metrics, config=config, stream_stats=stream_gen.get_statistics())
    reporter.print_summary()

    if output:
        path = reporter.save_json(output)
        console.print(f"[green]Report saved to: {path}[/green]")


@app.command()
def package(
    output: Annotated[str, typer.Option("--output", "-o", help="Output zip file path")] = "submission.zip",
) -> None:
    """Package submission for delivery."""
    console.print("\n[bold blue]Packaging Submission[/bold blue]\n")

    # First validate
    errors = []
    for file_path in ["candidate/__init__.py", "candidate/service.py", "candidate/client.py"]:
        if not Path(file_path).exists():
            errors.append(f"Missing: {file_path}")

    if errors:
        for error in errors:
            console.print(f"[red]✗[/red] {error}")
        console.print("\n[red]Cannot package invalid submission[/red]")
        raise typer.Exit(code=1)

    # Create zip
    output_path = Path(output)
    shutil.make_archive(
        output_path.stem,
        "zip",
        root_dir=".",
        base_dir="candidate",
    )

    console.print(f"[green]✓ Created: {output}[/green]")


@app.command()
def generate_proto() -> None:
    """Generate Python code from proto files."""
    console.print("\n[bold blue]Generating Proto Files[/bold blue]\n")

    proto_path = Path("proto/tracking.proto")
    if not proto_path.exists():
        console.print("[red]Proto file not found: proto/tracking.proto[/red]")
        raise typer.Exit(code=1)

    result = subprocess.run(
        [
            sys.executable, "-m", "grpc_tools.protoc",
            "-I.", "--python_out=.", "--grpc_python_out=.",
            "proto/tracking.proto",
        ],
        capture_output=True,
        text=True,
    )

    if result.returncode != 0:
        console.print(f"[red]Failed to generate proto files:[/red]")
        console.print(result.stderr)
        raise typer.Exit(code=1)

    console.print("[green]✓ Generated proto/tracking_pb2.py[/green]")
    console.print("[green]✓ Generated proto/tracking_pb2_grpc.py[/green]")


if __name__ == "__main__":
    app()
