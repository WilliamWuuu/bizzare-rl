"""Experiment tracking with SwanLab (and optional wandb)."""

import os
from typing import Dict, List, Optional


class Tracking:
    """Unified tracking interface supporting SwanLab and console logging.

    Args:
        project_name: Project name for the experiment.
        experiment_name: Experiment name.
        default_backend: List of backend names, e.g. ["console", "swanlab"].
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

        self._init_backends()

    def _init_backends(self):
        for backend in self.backends:
            if backend == "swanlab":
                self._init_swanlab()
            elif backend == "wandb":
                self._init_wandb()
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

        if "console" in self.backends:
            if step % 10 == 0:
                key_items = {
                    k: v for k, v in data.items()
                    if k.startswith(("actor/", "critic/", "advantages/", "val/"))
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
