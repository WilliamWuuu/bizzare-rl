"""Entry point for bizzare-rl training."""

import os

import hydra
from omegaconf import DictConfig


@hydra.main(config_path="../configs", config_name="grpo_trainer", version_base=None)
def main(config: DictConfig):
    import torch
    from train.data.dataset import RLHFDataset, WeightedConcatDataset
    from train.models.actor import ActorModel
    from train.rewards.manager import RewardManager
    from train.rollout.vllm_rollout import VLLMRollout
    from train.trainer import SingleGPUTrainer
    from transformers import AutoModelForCausalLM, AutoTokenizer

    cfg_device = config.trainer.get("device", "cuda")
    device = torch.device(cfg_device if torch.cuda.is_available() or cfg_device == "cpu" else "cpu")

    # Load tokenizer and model
    tokenizer = AutoTokenizer.from_pretrained(config.actor.model.path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    hf_model = AutoModelForCausalLM.from_pretrained(
        config.actor.model.path,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        attn_implementation="flash_attention_2",
    ).to(device)

    if config.actor.model.get("enable_gradient_checkpointing", False):
        hf_model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )

    # Create optimizer
    optimizer = torch.optim.AdamW(
        hf_model.parameters(),
        lr=config.actor.optim.lr,
        weight_decay=config.actor.optim.weight_decay,
    )

    # Wrap with ActorModel interface
    actor_model = ActorModel(
        model=hf_model,
        optimizer=optimizer,
        grad_clip=config.actor.grad_clip,
        clip_ratio=config.actor.clip_ratio,
        clip_ratio_low=config.actor.clip_ratio_low,
        clip_ratio_high=config.actor.clip_ratio_high,
        entropy_coeff=config.actor.entropy_coeff,
        use_kl_loss=config.actor.use_kl_loss,
        kl_loss_coef=config.actor.kl_loss_coef,
        kl_loss_type=config.actor.get("kl_loss_type", "kl"),
        loss_agg_mode=config.actor.loss_agg_mode,
    )

    ref_model = None
    if config.get("ref", {}).get("model", {}).get("path"):
        ref_hf_model = AutoModelForCausalLM.from_pretrained(
            config.ref.model.path,
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
            attn_implementation="flash_attention_2",
        ).to(device)
        if config.actor.model.get("enable_gradient_checkpointing", False):
            ref_hf_model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        ref_model = ActorModel(model=ref_hf_model)

    # Initialize vLLM rollout engine (colocate mode with sleep/wake_up)
    rollout_engine = VLLMRollout(
        model_path=config.actor.model.path,
        tensor_parallel_size=config.rollout.get("tensor_model_parallel_size", 1),
        gpu_memory_utilization=config.rollout.get("gpu_memory_utilization", 0.3),
        max_model_len=config.rollout.get("max_model_len", None),
        dtype=config.rollout.get("dtype", "auto"),
        enforce_eager=config.rollout.get("enforce_eager", True),
        max_num_batched_tokens=config.rollout.get("max_num_batched_tokens", 8192),
        load_format=config.rollout.get("load_format", "dummy"),
        enable_sleep_mode=True,
        max_num_seqs=config.rollout.get("max_num_seqs", 256),
        enable_chunked_prefill=config.rollout.get("enable_chunked_prefill", True),
    )

    # Create datasets
    ds_kwargs = dict(
        tokenizer=tokenizer,
        prompt_key=config.data.get("prompt_key", "prompt"),
        max_prompt_length=config.data.max_prompt_length,
        truncation=config.data.get("truncation", "error"),
        filter_overlong_prompts=config.data.get("filter_overlong_prompts", True),
        use_boxed_suffix_prompt=config.data.get("use_boxed_suffix_prompt", False),
        return_raw_chat=config.data.get("return_raw_chat", False),
    )

    if "datasets" in config.data:
        # Multi-dataset mode with weighted sampling
        datasets_cfg = config.data.datasets
        sub_datasets = [RLHFDataset(data_files=entry.path, **ds_kwargs) for entry in datasets_cfg]
        weights = [float(entry.weight) for entry in datasets_cfg]
        train_dataset = WeightedConcatDataset(sub_datasets, weights)
        print(f"Multi-dataset mode: {len(datasets_cfg)} sources, weights={weights}")
        for entry, ds in zip(datasets_cfg, sub_datasets):
            print(f"  {entry.path}: {len(ds)} samples")
        print(f"  Weighted total: {len(train_dataset)} samples")

        if "val_datasets" in config.data:
            val_files = [entry.path for entry in config.data.val_datasets]
            val_dataset = RLHFDataset(data_files=val_files, **ds_kwargs)
        else:
            val_dataset = None
    else:
        # Legacy single-dataset mode
        train_dataset = RLHFDataset(data_files=config.data.train_files, **ds_kwargs)
        val_dataset = RLHFDataset(data_files=config.data.val_files, **ds_kwargs)

    # Create reward function
    reward_fn = RewardManager(
        tokenizer=tokenizer,
        reward_fn_key=config.data.get("reward_fn_key", "default"),
    )

    # Create trainer
    trainer = SingleGPUTrainer(
        config=config,
        actor_model=actor_model,
        ref_model=ref_model,
        rollout_engine=rollout_engine,
        reward_fn=reward_fn,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        val_reward_fn=reward_fn,
    )

    # Train
    trainer.fit()

    # Cleanup
    rollout_engine.close()


if __name__ == "__main__":
    main()
