"""Experiment tracking with SwanLab (and optional wandb) and Rich console output."""

import os
from collections import defaultdict
from typing import Dict, List, Optional


def _group_metrics_by_category(data: Dict) -> Dict[str, Dict[str, float]]:
    """Group metrics by their top-level category (e.g., 'actor/', 'critic/')."""
    grouped = defaultdict(dict)
    for key, value in data.items():
        if "/" in key:
            category, metric = key.split("/", 1)
            grouped[category][metric] = value
        else:
            grouped["other"][key] = value
    return dict(grouped)


class Tracking:
    """Unified tracking interface supporting SwanLab, Rich console, and plain console logging.

    Args:
        project_name: Project name for the experiment.
        experiment_name: Experiment name.
        default_backend: List of backend names, e.g. ["console", "swanlab", "rich"].
        config: Full config dict to log.
    """

    def __init__(
        self,
        project_name: str,
        experiment_name: str,
        default_backend: Optional[List[str]] = None,
        config: Optional[Dict] = None,
        api_key: Optional[str] = None,
    ):
        self.project_name = project_name
        self.experiment_name = experiment_name
        self.backends = default_backend or ["console"]
        self.config = config or {}
        self.api_key = api_key
        self._swanlab_run = None
        self._wandb_run = None
        self._rich_console = None

        self._init_backends()

    def _init_backends(self):
        for backend in self.backends:
            if backend == "swanlab":
                self._init_swanlab()
            elif backend == "wandb":
                self._init_wandb()
            elif backend == "rich":
                self._init_rich()
            elif backend == "console":
                pass  # always available
            else:
                print(f"[Tracking] Unknown backend: {backend}, skipping")

    def _init_swanlab(self):
        try:
            import swanlab

            api_key = self.api_key or os.environ.get("SWANLAB_API_KEY", "")
            if api_key:
                os.environ["SWANLAB_API_KEY"] = api_key
            mode = "online" if api_key else "local"

            self._swanlab_run = swanlab.init(
                project=self.project_name,
                experiment_name=self.experiment_name,
                config=self.config,
                mode=mode,
            )
            print(f"[Tracking] SwanLab initialized (mode={mode})")
        except Exception as e:
            print(f"[Tracking] SwanLab init failed: {e}")
            self._swanlab_run = None

    def _init_wandb(self):
        try:
            import wandb

            self._wandb_run = wandb.init(
                project=self.project_name,
                name=self.experiment_name,
                config=self.config,
            )
            print("[Tracking] wandb initialized")
        except Exception as e:
            print(f"[Tracking] wandb init failed: {e}")
            self._wandb_run = None

    def _init_rich(self):
        try:
            from rich.console import Console
            self._rich_console = Console()
            print("[Tracking] Rich console initialized")
        except ImportError:
            print("[Tracking] Rich not installed, falling back to plain console")
            self._rich_console = None

    def _log_to_rich(self, data: Dict, step: int):
        """Log metrics using Rich console with grouped tables."""
        if self._rich_console is None:
            return

        from rich.table import Table
        from rich.panel import Panel
        from rich.columns import Columns

        grouped = _group_metrics_by_category(data)
        tables = []

        for category, metrics in grouped.items():
            table = Table(title=f"[bold]{category}[/bold]", show_header=True, header_style="bold cyan")
            table.add_column("Metric", style="dim")
            table.add_column("Value", justify="right")

            for metric_name, value in metrics.items():
                if isinstance(value, float):
                    table.add_row(metric_name, f"{value:.4f}")
                else:
                    table.add_row(metric_name, str(value))

            tables.append(table)

        if tables:
            self._rich_console.print(f"\n[bold green]Step {step}[/bold green]")
            self._rich_console.print(Columns(tables))

    def log(self, data: Dict, step: int):
        """Log metrics to all active backends."""
        if "swanlab" in self.backends and self._swanlab_run is not None:
            try:
                import swanlab

                swanlab.log(data, step=step)
            except Exception as e:
                print(f"[Tracking] SwanLab log error: {e}")

        if "wandb" in self.backends and self._wandb_run is not None:
            try:
                import wandb

                wandb.log(data, step=step)
            except Exception as e:
                print(f"[Tracking] wandb log error: {e}")

        if "rich" in self.backends:
            self._log_to_rich(data, step)

        if "console" in self.backends:
            if step % 10 == 0:
                key_items = {
                    k: v for k, v in data.items()
                    if k.startswith(("actor/", "critic/", "advantages/", "val/", "completions/", "rewards/", "perf/"))
                }
                if key_items:
                    from pprint import pprint
                    pprint(f"Step {step}: {key_items}")

    def finish(self):
        """Clean up all backends."""
        if self._swanlab_run is not None:
            try:
                import swanlab
                swanlab.finish()
            except Exception:
                pass
        if self._wandb_run is not None:
            try:
                import wandb
                wandb.finish()
            except Exception:
                pass
