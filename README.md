# bizzare-rl

Single-GPU RL post-training for large language models. Implements PPO and GRPO algorithms with vLLM for efficient inference.

## Features

- **GRPO** (Group Relative Policy Optimization) - No critic network needed, generates N responses per prompt and normalizes advantages within each group
- **PPO** (Proximal Policy Optimization) - With clipped policy loss and optional dual-clip, GAE advantage estimation
- **vLLM rollout** - Fast inference for response generation with weight sync from training model
- **Math reward scoring** - Built-in math answer verification with `\\boxed{}` extraction
- **SwanLab monitoring** - Training metrics visualization and experiment tracking
- **Hydra config** - Flexible configuration management

## Setup

```bash
# Install uv (if not already installed)
curl -LsSf https://astral.sh/uv/install.sh | sh

# Install dependencies
uv sync

# Optional: install math-verify for reward scoring
uv sync --extra math

# Configure SwanLab (training monitoring)
export SWANLAB_API_KEY=your_api_key_here
```

## Usage

```bash
# Train with GRPO (default)
uv run python -m train.main

# Train with custom config
uv run python -m train.main \
    actor.model.path=hf-mirror.com/Qwen/Qwen3.5-0.8B \
    data.train_files=path/to/train.parquet \
    algorithm.adv_estimator=grpo

# Train with PPO
uv run python -m train.main algorithm.adv_estimator=gae
```

## Project Structure

```
bizzare-rl/
├── configs/
│   └── ppo_trainer.yaml        # Hydra configuration
├── data/                       # Benchmark datasets (Parquet)
├── eval/                       # Evaluation scripts
└── train/
    ├── main.py                 # Entry point
    ├── trainer.py              # Single-GPU PPO/GRPO trainer
    ├── algorithms/
    │   └── core_algos.py       # GRPO, PPO advantage/loss functions
    ├── data/
    │   ├── protocol.py         # DataProto data transfer
    │   └── dataset.py          # RLHFDataset
    ├── models/
    │   └── actor.py            # Policy model wrapper
    ├── rewards/
    │   ├── manager.py          # Reward manager
    │   └── scoring/            # Math verification
    ├── rollout/
    │   └── vllm_rollout.py     # vLLM inference engine
    └── utils/
        ├── torch_utils.py      # Torch utilities
        └── config.py           # Config utilities
```

## Acknowledgments

Based on [JustRL](https://github.com/PRIME-RL/JustRL) and the [verl](https://github.com/volcengine/verl) framework.
