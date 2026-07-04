# bizzare-rl: JustRL Migration Design Spec

## [S1] Problem

Build a single-GPU RL post-training framework for LLMs (PPO + GRPO) by migrating essential code from JustRL (verl fork). The target is a clean, minimal codebase that runs on a single GPU with vLLM for inference, managed by `uv` and tracked with `git`.

## [S2] Scope

### What to migrate from JustRL
1. **Core algorithms** (`core_algos.py`): GRPO advantage estimator, clipped policy loss (dual-clip PPO), KL controllers, loss aggregation
2. **Dataset** (`rl_dataset.py`): `RLHFDataset` for loading Parquet data, chat template application, tokenization
3. **Reward scoring** (`reward_score/`): Math answer verification (`math.py`, `math_verify.py`, `math_dapo.py`), `default_compute_score` dispatcher
4. **Reward manager**: `NaiveRewardManager` and `DAPORewardManager`
5. **Data protocol** (`protocol.py`): `DataProto` for data transfer between components
6. **Config**: Adapt YAML config system (Hydra-based) for single-GPU use
7. **Training loop**: Rewrite `RayPPOTrainer` as a single-GPU trainer (no Ray)
8. **Model setup**: Use HuggingFace `AutoModelForCausalLM` directly (no FSDP/Megatron)
9. **Rollout**: vLLM on single GPU (simplified from verl's SPMD setup)
10. **Evaluation**: `evals/gen_vllm.py`, `evals/grade.py`, `evals/utils.py`

### What NOT to migrate
- Ray single_controller (entire `single_controller/` directory)
- FSDP/Megatron workers (`workers/fsdp_workers.py`, `workers/megatron_workers.py`)
- Megatron model backends (`models/megatron/`, `models/mcore/`)
- Multi-node training scripts
- SGLang rollout (keep vLLM only)
- SFT trainer (out of scope)
- Docker/CI configurations
- Tool calling system (`tools/`)

## [S3] Architecture

### Directory Structure
```
bizzare-rl/
├── .gitignore
├── pyproject.toml              # uv-managed, minimal deps
├── README.md
├── configs/
│   └── ppo_trainer.yaml        # Simplified Hydra config
├── data/                       # Benchmark datasets (Parquet) — already exists
├── eval/                       # Evaluation scripts
│   ├── gen_vllm.py
│   ├── grade.py
│   └── utils.py
└── train/
    ├── __init__.py
    ├── main.py                 # Entry point (replaces main_ppo.py)
    ├── trainer.py              # Single-GPU PPO/GRPO trainer
    ├── algorithms/
    │   ├── __init__.py
    │   └── core_algos.py       # GRPO, PPO advantage/loss functions
    ├── data/
    │   ├── __init__.py
    │   ├── protocol.py         # DataProto (simplified)
    │   └── dataset.py          # RLHFDataset
    ├── models/
    │   ├── __init__.py
    │   └── actor.py            # Single-GPU actor (policy model)
    ├── rewards/
    │   ├── __init__.py
    │   ├── manager.py          # Reward managers
    │   └── scoring/
    │       ├── __init__.py     # default_compute_score
    │       ├── math.py
    │       └── math_verify.py
    ├── rollout/
    │   ├── __init__.py
    │   └── vllm_rollout.py     # Single-GPU vLLM rollout
    └── utils/
        ├── __init__.py
        ├── config.py           # Hydra config utilities
        └── torch_utils.py      # Torch helpers
```

### Training Pipeline (Single GPU)
```
For each epoch:
  For each batch from dataloader:
    1. ROLLOUT: vLLM generates N responses per prompt
    2. REWARD: Score responses (math verification)
    3. LOG PROB: Compute log probs under current policy
    4. REF LOG PROB (optional): Compute log probs under reference policy
    5. ADVANTAGE: GRPO (normalize within group) or GAE (with critic)
    6. UPDATE: Policy gradient with clipped loss
    7. LOG: Metrics to wandb/console
    8. CHECKPOINT: Periodically save
```

### Key Simplifications vs JustRL
| Aspect | JustRL | bizzare-rl |
|--------|--------|------------|
| Compute | 32 GPUs (4x8) | 1 GPU |
| Orchestration | Ray single controller | Direct function calls |
| Training | FSDP | Standard DDP or single GPU |
| Rollout | vLLM SPMD | vLLM single GPU |
| Workers | Actor/Rollout/Ref/Critic as Ray workers | Colocated on single GPU |
| Model sync | FSDP→vLLM weight sharding | Direct weight load |

## [S4] Dependencies

### Core (pyproject.toml)
```
torch>=2.1.0
transformers>=4.40.0
vllm>=0.4.0
datasets
hydra-core
omegaconf
wandb
numpy
pyarrow>=14.0.0
tensordict
peft (optional, for LoRA)
math-verify (optional, for reward scoring)
```

### uv setup
- Python 3.10+
- `uv init` → `uv add` dependencies
- `uv run` for execution

## [S5] Migration Order

1. **Scaffold**: git init, pyproject.toml, directory structure
2. **Core algorithms**: Migrate `core_algos.py` (GRPO/PPO math)
3. **Data protocol**: Migrate simplified `DataProto`
4. **Dataset**: Migrate `RLHFDataset`
5. **Reward scoring**: Migrate math verification
6. **Reward manager**: Migrate `NaiveRewardManager` / `DAPORewardManager`
7. **Model setup**: Single-GPU model loading (HF AutoModel)
8. **Rollout**: Single-GPU vLLM rollout wrapper
9. **Trainer**: Single-GPU training loop
10. **Config**: Hydra YAML config
11. **Entry point**: `main.py`
12. **Evaluation**: Migrate eval scripts
13. **README**: Project documentation

## [S6] Target Model

- **Primary**: Qwen3.5-0.8B (from hf-mirror.com/Qwen/Qwen3.5-0.8B)
- **Architecture**: Standard HuggingFace AutoModelForCausalLM
- **Context**: Up to 16K tokens (1024 prompt + 15360 response)

## [S7] Success Criteria

1. `uv sync` installs all dependencies without errors
2. `uv run python -m train.main` starts training on a single GPU
3. GRPO algorithm runs end-to-end (generate → reward → update)
4. PPO algorithm runs with critic network
5. Evaluation scripts produce benchmark scores
6. All code is clean, minimal, and well-organized
