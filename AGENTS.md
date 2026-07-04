# AGENTS.md

Single-GPU RL post-training framework for LLMs (PPO + GRPO). Migrated from JustRL/verl.

## Commands

```bash
# Install deps (uv is the package manager)
uv sync
uv sync --extra math   # adds math-verify for reward scoring

# Train (Hydra config, overrides via CLI)
uv run python -m train.main                              # GRPO (default)
uv run python -m train.main --config-name=ppo_trainer    # PPO

# No test suite exists yet
```

## Architecture

Entry point: `train/main.py` — Hydra loads `configs/ppo_trainer.yaml` or `configs/grpo_trainer.yaml`, builds model + tokenizer + vLLM rollout + reward manager, then calls `SingleGPUTrainer.fit()`.

Core pipeline per training step (in `train/trainer.py`):
1. vLLM generates N responses per prompt (`train/rollout/vllm_rollout.py`)
2. Reward scoring (`train/rewards/manager.py` → `train/rewards/scoring/`)
3. Log prob computation under current policy
4. Advantage estimation (`train/algorithms/core_algos.py`) — GRPO or GAE
5. Policy update with clipped loss
6. Weight sync back to vLLM engine

Central data format: `DataProto` in `train/data/protocol.py` — wraps TensorDict batch + numpy non-tensor batch + meta_info dict. Used everywhere.

## Package management (strict)

**All Python dependencies MUST be managed via uv + `pyproject.toml`. No exceptions.**

- Never use `pip install` directly. Never use `conda`. Never install packages manually.
- Every new dependency goes into `pyproject.toml` → `dependencies` or `[project.optional-dependencies]`, then `uv sync`.
- For packages with variant builds (CPU/GPU), use uv's index or marker syntax in `pyproject.toml`:
  ```toml
  # Example: PyTorch with CUDA index
  [tool.uv]
  index-url = "https://download.pytorch.org/whl/cu124"
  ```
  Or use `--index-url` / `--extra-index-url` with `uv add`.
- vLLM, flash-attn, and similar GPU-specific packages with complex build requirements: add them to `pyproject.toml` and let `uv sync` resolve. If a package needs a specific CUDA wheel, configure `[tool.uv]` or `[tool.uv.sources]` accordingly.
- If a package fails to resolve, check uv's `--resolution` flags or pin versions explicitly in `pyproject.toml` before resorting to workarounds.
- Run `uv lock` after changing `pyproject.toml` to regenerate the lockfile.
- All execution goes through `uv run` — never activate the venv manually.

## Key conventions

- **Config**: Hydra YAML at `configs/ppo_trainer.yaml` (PPO) or `configs/grpo_trainer.yaml` (GRPO, default). Override any key via CLI: `key=value`
- **Model weights**: stored in `models/` (gitignored). Must download separately before training.
- **Data**: Parquet files in `data/` (9 benchmark datasets). Training data path configured in YAML.
- **Monitoring**: SwanLab (API key in config `trainer.swanlab_api_key`), optional wandb, console fallback.
- **Algorithm selection**: `algorithm.adv_estimator: grpo` (no critic) or `gae` (PPO with critic).
- **rollout.n**: number of responses per prompt. >1 required for GRPO.
- **No Ray/FSDP/distributed**: everything runs on a single GPU.

## Gotchas

- `transformers` must stay <4.52 — vllm 0.8.5 uses `all_special_tokens_extended` removed in transformers 5.x. Current pin: `4.51.3`.
- vLLM weight sync accesses internal engine state: `llm_engine.model_executor.driver_worker.model_runner.model`.
- `models/` is gitignored — model weights (~1.7GB for Qwen3.5-0.8B) must exist locally before training.
- `train/models/actor.py` exists but is unused — the main.py loads models directly via `AutoModelForCausalLM`.
- `eval/` directory is empty — evaluation scripts not yet implemented.
- `data/*.parquet` is gitignored by default except `data/**/*.parquet` pattern.
- vLLM initialization takes ~3 minutes on first run (CUDA kernel compilation/caching).
- **vLLM Colocate Mode**: Uses `sleep(level=2)` / `wake_up(tags=["weights"])` to share GPU with training model. vLLM sleeps during training (freeing ALL GPU memory), wakes up for generation, then sleeps again. Weight sync happens before generation, not after training.
