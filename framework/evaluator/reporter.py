"""Report generation for tracking evaluation results."""

import json
import platform
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

import psutil

from ..config import FrameworkConfig
from .metrics import MetricsCollector


class Reporter:
    """Generates evaluation reports in various formats."""

    def __init__(
        self,
        metrics: MetricsCollector,
        config: FrameworkConfig,
        stream_stats: dict | None = None,
    ):
        """Initialize the reporter.

        Args:
            metrics: Metrics collector with evaluation data
            config: Framework configuration used for the test
            stream_stats: Optional stream generation statistics
        """
        self.metrics = metrics
        self.config = config
        self.stream_stats = stream_stats or {}
        self._resource_samples: list[dict] = []

    def sample_resources(self) -> dict:
        """Sample current resource usage."""
        process = psutil.Process()
        sample = {
            "timestamp": datetime.now().isoformat(),
            "memory_mb": process.memory_info().rss / (1024 * 1024),
            "cpu_percent": process.cpu_percent(),
            "num_threads": process.num_threads(),
        }
        self._resource_samples.append(sample)
        return sample

    def get_resource_summary(self) -> dict:
        """Get summary of resource usage."""
        if not self._resource_samples:
            return {}

        memory_values = [s["memory_mb"] for s in self._resource_samples]
        cpu_values = [s["cpu_percent"] for s in self._resource_samples]

        return {
            "peak_memory_mb": max(memory_values),
            "avg_memory_mb": sum(memory_values) / len(memory_values),
            "peak_cpu_percent": max(cpu_values),
            "avg_cpu_percent": sum(cpu_values) / len(cpu_values),
            "sample_count": len(self._resource_samples),
        }

    def generate_report(self) -> dict[str, Any]:
        """Generate the full evaluation report."""
        metrics_summary = self.metrics.get_summary()
        resource_summary = self.get_resource_summary()

        report = {
            "metadata": {
                "timestamp": datetime.now().isoformat(),
                "framework_version": "0.1.0",
                "platform": {
                    "system": platform.system(),
                    "release": platform.release(),
                    "python_version": platform.python_version(),
                },
            },
            "configuration": {
                "stream": {
                    "num_people": self.config.stream.num_people,
                    "fps": self.config.stream.fps,
                    "num_cameras": self.config.stream.num_cameras,
                    "duration_sec": self.config.stream.duration_sec,
                    "noise_level": self.config.stream.noise_level,
                    "occlusion_rate": self.config.stream.occlusion_rate,
                    "cross_camera_rate": self.config.stream.cross_camera_rate,
                    "embedding_dim": self.config.stream.embedding_dim,
                },
                "evaluator": {
                    "similarity_threshold": self.config.evaluator.similarity_threshold,
                },
            },
            "stream_statistics": self.stream_stats,
            "metrics": metrics_summary,
            "resources": resource_summary,
        }

        return report

    def save_json(self, output_path: str | Path) -> Path:
        """Save report as JSON file.

        Args:
            output_path: Path to save the report

        Returns:
            Path to the saved file
        """
        output_path = Path(output_path)
        report = self.generate_report()

        with open(output_path, "w") as f:
            json.dump(report, f, indent=2)

        return output_path

    def print_summary(self, use_rich: bool = True) -> None:
        """Print a summary of the evaluation results.

        Args:
            use_rich: Use rich formatting if available
        """
        report = self.generate_report()

        if use_rich:
            try:
                self._print_rich_summary(report)
                return
            except ImportError:
                pass

        self._print_plain_summary(report)

    def _print_rich_summary(self, report: dict) -> None:
        """Print summary using rich formatting."""
        from rich.console import Console
        from rich.panel import Panel
        from rich.table import Table

        console = Console()

        # Header
        console.print()
        console.print(
            Panel.fit(
                "[bold blue]DeepSORT Challenge Evaluation Report[/bold blue]",
                border_style="blue",
            )
        )

        # Configuration
        config = report["configuration"]["stream"]
        console.print(f"\n[bold]Configuration:[/bold]")
        console.print(f"  People: {config['num_people']} | Cameras: {config['num_cameras']} | "
                     f"FPS: {config['fps']} | Duration: {config['duration_sec']}s")

        # Latency table
        latency = report["metrics"]["latency"]
        if latency["count"] > 0:
            console.print(f"\n[bold]Latency (ms):[/bold]")
            table = Table(show_header=True, header_style="bold cyan")
            table.add_column("Min")
            table.add_column("P50")
            table.add_column("P95")
            table.add_column("P99")
            table.add_column("Max")
            table.add_row(
                f"{latency['min_ms']:.2f}",
                f"{latency['p50_ms']:.2f}",
                f"{latency['p95_ms']:.2f}",
                f"{latency['p99_ms']:.2f}",
                f"{latency['max_ms']:.2f}",
            )
            console.print(table)

        # Throughput
        throughput = report["metrics"]["throughput"]
        console.print(f"\n[bold]Throughput:[/bold]")
        console.print(f"  Events: {throughput['total_events']} | "
                     f"Duration: {throughput['duration_sec']:.2f}s | "
                     f"Rate: {throughput['events_per_second']:.1f} evt/s")

        # Accuracy
        accuracy = report["metrics"]["accuracy"]
        console.print(f"\n[bold]Accuracy:[/bold]")
        mota_color = "green" if accuracy["mota"] >= 0.8 else "yellow" if accuracy["mota"] >= 0.5 else "red"
        console.print(f"  MOTA: [{mota_color}]{accuracy['mota']:.3f}[/{mota_color}] | "
                     f"ID Switches: {accuracy['id_switches']} | "
                     f"Precision: {accuracy['precision']:.3f} | "
                     f"Recall: {accuracy['recall']:.3f}")

        # Resources
        resources = report.get("resources", {})
        if resources:
            console.print(f"\n[bold]Resources:[/bold]")
            console.print(f"  Peak Memory: {resources.get('peak_memory_mb', 0):.1f} MB | "
                         f"Avg CPU: {resources.get('avg_cpu_percent', 0):.1f}%")

        console.print()

    def _print_plain_summary(self, report: dict) -> None:
        """Print summary in plain text."""
        print("\n" + "=" * 50)
        print("DeepSORT Challenge Evaluation Report")
        print("=" * 50)

        config = report["configuration"]["stream"]
        print(f"\nConfiguration:")
        print(f"  People: {config['num_people']} | Cameras: {config['num_cameras']} | "
              f"FPS: {config['fps']} | Duration: {config['duration_sec']}s")

        latency = report["metrics"]["latency"]
        if latency["count"] > 0:
            print(f"\nLatency (ms):")
            print(f"  Min: {latency['min_ms']:.2f} | P50: {latency['p50_ms']:.2f} | "
                  f"P95: {latency['p95_ms']:.2f} | P99: {latency['p99_ms']:.2f} | "
                  f"Max: {latency['max_ms']:.2f}")

        throughput = report["metrics"]["throughput"]
        print(f"\nThroughput:")
        print(f"  Events: {throughput['total_events']} | "
              f"Duration: {throughput['duration_sec']:.2f}s | "
              f"Rate: {throughput['events_per_second']:.1f} evt/s")

        accuracy = report["metrics"]["accuracy"]
        print(f"\nAccuracy:")
        print(f"  MOTA: {accuracy['mota']:.3f} | ID Switches: {accuracy['id_switches']} | "
              f"Precision: {accuracy['precision']:.3f} | Recall: {accuracy['recall']:.3f}")

        resources = report.get("resources", {})
        if resources:
            print(f"\nResources:")
            print(f"  Peak Memory: {resources.get('peak_memory_mb', 0):.1f} MB | "
                  f"Avg CPU: {resources.get('avg_cpu_percent', 0):.1f}%")

        print()
