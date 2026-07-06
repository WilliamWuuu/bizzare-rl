"""Entry point for bizzare-rl training."""

import os

import hydra
from omegaconf import DictConfig


@hydra.main(config_path="../configs", config_name="grpo_trainer", version_base=None)
def main(config: DictConfig):
    import torch
    from train.data.dataset import RLHFDataset
    from train.models.actor import ActorModel
    from train.rewards.manager import RewardManager
    from train.rollout.vllm_rollout import VLLMRollout
    from train.trainer import SingleGPUTrainer
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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
        enable_sleep_mode=True,
    )

    # Create datasets
    train_dataset = RLHFDataset(
        data_files=config.data.train_files,
        tokenizer=tokenizer,
        max_prompt_length=config.data.max_prompt_length,
        use_boxed_suffix_prompt=config.data.get("use_boxed_suffix_prompt", False),
    )
    val_dataset = RLHFDataset(
        data_files=config.data.val_files,
        tokenizer=tokenizer,
        max_prompt_length=config.data.max_prompt_length,
        use_boxed_suffix_prompt=config.data.get("use_boxed_suffix_prompt", False),
    )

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
    )

    # Train
    trainer.fit()

    # Cleanup
    rollout_engine.close()


if __name__ == "__main__":
    main()
