"""
Single-GPU PPO/GRPO trainer for bizzare-rl.

Adapted from verl RayPPOTrainer — all Ray/distributed dependencies removed.
Supports GRPO (no critic) and PPO (with critic) on a single GPU.
"""

import os
import uuid
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
from enum import Enum
from pprint import pprint
from typing import Dict

import numpy as np
import torch
from codetiming import Timer
from torch.utils.data import DataLoader
from tqdm import tqdm

from train.algorithms.core_algos import (
    AdaptiveKLController,
    FixedKLController,
    agg_loss,
    compute_gae_advantage_return,
    compute_grpo_outcome_advantage,
    compute_grpo_passk_outcome_advantage,
    compute_opo_outcome_advantage,
    compute_reinforce_plus_plus_baseline_outcome_advantage,
    compute_reinforce_plus_plus_outcome_advantage,
    compute_remax_outcome_advantage,
    compute_rloo_outcome_advantage,
    kl_penalty,
    masked_mean,
)
from train.data.protocol import DataProto


# ---------------------------------------------------------------------------
# Advantage estimator enum
# ---------------------------------------------------------------------------

class AdvantageEstimator(str, Enum):
    GAE = "gae"
    GRPO = "grpo"
    REINFORCE_PLUS_PLUS = "reinforce_plus_plus"
    REINFORCE_PLUS_PLUS_BASELINE = "reinforce_plus_plus_baseline"
    REMAX = "remax"
    RLOO = "rloo"
    OPO = "opo"
    GRPO_PASSK = "grpo_passk"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

@contextmanager
def _timer(name: str, timing_raw: Dict[str, float]):
    with Timer(name=name, logger=None) as timer:
        yield
    timing_raw[name] = timing_raw.get(name, 0) + timer.last


def compute_response_mask(data: DataProto):
    responses = data.batch["responses"]
    response_length = responses.size(1)
    attention_mask = data.batch["attention_mask"]
    return attention_mask[:, -response_length:]


def get_kl_controller(kl_ctrl):
    if kl_ctrl.type == "fixed":
        return FixedKLController(kl_coef=kl_ctrl.kl_coef)
    elif kl_ctrl.type == "adaptive":
        assert kl_ctrl.horizon > 0
        return AdaptiveKLController(
            init_kl_coef=kl_ctrl.kl_coef,
            target_kl=kl_ctrl.target_kl,
            horizon=kl_ctrl.horizon,
        )
    raise NotImplementedError(f"Unknown KL controller type: {kl_ctrl.type}")


def apply_kl_penalty(data: DataProto, kl_ctrl, kl_penalty_type="kl"):
    responses = data.batch["responses"]
    response_length = responses.size(1)
    token_level_scores = data.batch["token_level_scores"]
    attention_mask = data.batch["attention_mask"]
    response_mask = attention_mask[:, -response_length:]
    batch_size = data.batch.batch_size[0]

    kld = kl_penalty(
        data.batch["old_log_probs"],
        data.batch["ref_log_prob"],
        kl_penalty_type=kl_penalty_type,
    )
    kld = kld * response_mask
    beta = kl_ctrl.value

    token_level_rewards = token_level_scores - beta * kld

    current_kl = masked_mean(kld, mask=response_mask, axis=-1)
    current_kl = torch.mean(current_kl, dim=0).item()
    kl_ctrl.update(current_kl=current_kl, n_steps=batch_size)
    data.batch["token_level_rewards"] = token_level_rewards

    metrics = {"actor/reward_kl_penalty": current_kl, "actor/reward_kl_penalty_coeff": beta}
    return data, metrics


def compute_advantage(data: DataProto, adv_estimator, gamma=1.0, lam=1.0,
                      num_repeat=1, norm_adv_by_std_in_grpo=True, **kwargs):
    if "response_mask" not in data.batch.keys():
        data.batch["response_mask"] = compute_response_mask(data)

    if adv_estimator == AdvantageEstimator.GAE:
        advantages, returns = compute_gae_advantage_return(
            token_level_rewards=data.batch["token_level_rewards"],
            values=data.batch["values"],
            response_mask=data.batch["response_mask"],
            gamma=gamma,
            lam=lam,
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    elif adv_estimator == AdvantageEstimator.GRPO:
        advantages, returns = compute_grpo_outcome_advantage(
            token_level_rewards=data.batch["token_level_rewards"],
            response_mask=data.batch["response_mask"],
            index=data.non_tensor_batch["uid"],
            norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    elif adv_estimator == AdvantageEstimator.GRPO_PASSK:
        advantages, returns = compute_grpo_passk_outcome_advantage(
            token_level_rewards=data.batch["token_level_rewards"],
            response_mask=data.batch["response_mask"],
            index=data.non_tensor_batch["uid"],
            norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    elif adv_estimator == AdvantageEstimator.REINFORCE_PLUS_PLUS_BASELINE:
        advantages, returns = compute_reinforce_plus_plus_baseline_outcome_advantage(
            token_level_rewards=data.batch["token_level_rewards"],
            response_mask=data.batch["response_mask"],
            index=data.non_tensor_batch["uid"],
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    elif adv_estimator == AdvantageEstimator.REINFORCE_PLUS_PLUS:
        advantages, returns = compute_reinforce_plus_plus_outcome_advantage(
            token_level_rewards=data.batch["token_level_rewards"],
            response_mask=data.batch["response_mask"],
            gamma=gamma,
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    elif adv_estimator == AdvantageEstimator.REMAX:
        advantages, returns = compute_remax_outcome_advantage(
            token_level_rewards=data.batch["token_level_rewards"],
            reward_baselines=data.batch["reward_baselines"],
            response_mask=data.batch["response_mask"],
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    elif adv_estimator == AdvantageEstimator.RLOO:
        advantages, returns = compute_rloo_outcome_advantage(
            token_level_rewards=data.batch["token_level_rewards"],
            response_mask=data.batch["response_mask"],
            index=data.non_tensor_batch["uid"],
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    elif adv_estimator == AdvantageEstimator.OPO:
        advantages, returns = compute_opo_outcome_advantage(
            token_level_rewards=data.batch["token_level_rewards"],
            response_mask=data.batch["response_mask"],
            index=data.non_tensor_batch["uid"],
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    else:
        raise NotImplementedError(f"Unknown advantage estimator: {adv_estimator}")
    return data


# ---------------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------------

def compute_data_metrics(batch: DataProto, use_critic: bool = False):
    token_level_scores = batch.batch["token_level_scores"]
    response_mask = batch.batch["response_mask"]
    advantages = batch.batch["advantages"]
    returns = batch.batch.get("returns")

    metrics = {
        "critic/scores/mean": masked_mean(token_level_scores, response_mask, axis=-1).mean().item(),
        "critic/scores/max": token_level_scores.sum(-1).max().item(),
        "critic/scores/min": token_level_scores.sum(-1).min().item(),
        "advantages/mean": masked_mean(advantages, response_mask, axis=-1).mean().item(),
        "advantages/max": advantages.sum(-1).max().item(),
        "advantages/min": advantages.sum(-1).min().item(),
    }
    if returns is not None:
        metrics["returns/mean"] = masked_mean(returns, response_mask, axis=-1).mean().item()

    # Completion length statistics
    responses = batch.batch["responses"]
    response_lengths = response_mask.sum(-1).float()
    metrics["completions/mean_length"] = response_lengths.mean().item()
    metrics["completions/min_length"] = response_lengths.min().item()
    metrics["completions/max_length"] = response_lengths.max().item()

    # Response clipping ratio (responses hitting max length)
    max_response_length = responses.size(1)
    clipped = (response_lengths >= max_response_length).float()
    metrics["completions/clipped_ratio"] = clipped.mean().item()

    # Aggregate reward metrics
    total_rewards = token_level_scores.sum(-1)
    metrics["reward"] = total_rewards.mean().item()
    metrics["reward_std"] = total_rewards.std().item()

    # Per-reward-function metrics (skip non-numeric arrays like reward_model dicts)
    for key, val in batch.non_tensor_batch.items():
        if key.startswith("reward_") and isinstance(val, np.ndarray) and np.issubdtype(val.dtype, np.number):
            func_name = key[len("reward_"):]
            metrics[f"rewards/{func_name}/mean"] = val.mean().item()
            metrics[f"rewards/{func_name}/std"] = val.std().item()

    # Fraction of groups with zero std
    if "uid" in batch.non_tensor_batch:
        uids = batch.non_tensor_batch["uid"]
        unique_uids = np.unique(uids)
        zero_std_count = 0
        for uid in unique_uids:
            mask = uids == uid
            group_rewards = total_rewards[mask]
            if group_rewards.std().item() == 0:
                zero_std_count += 1
        metrics["frac_reward_zero_std"] = zero_std_count / len(unique_uids) if len(unique_uids) > 0 else 0.0
    else:
        metrics["frac_reward_zero_std"] = 0.0

    return metrics


# ---------------------------------------------------------------------------
# Model interfaces (protocols)
# ---------------------------------------------------------------------------

@dataclass
class ActorModelInterface:
    """Protocol for the actor (policy) model.

    The caller must provide a concrete object with these methods.
    """

    def compute_log_prob(self, input_ids, attention_mask, position_ids=None, **kwargs):
        """Forward pass returning log probs and entropy for the full sequence.

        Returns:
            dict with keys:
                - "old_log_probs": (bs, response_length) log probs over response tokens
                - "entropys": (bs, response_length) per-token entropy over response tokens
        """
        raise NotImplementedError

    def update_policy(self, batch: DataProto, **kwargs):
        """Run PPO policy gradient update.

        Returns:
            dict with keys:
                - "pg_loss": scalar
                - "pg_clipfrac": scalar
                - "ppo_kl": scalar
                - "pg_clipfrac_lower": scalar (dual-clip)
                - optionally "entropy_loss", "kl_loss"
        """
        raise NotImplementedError

    def parameters(self):
        raise NotImplementedError

    def state_dict(self):
        raise NotImplementedError

    def load_state_dict(self, state_dict):
        raise NotImplementedError


@dataclass
class CriticModelInterface:
    """Protocol for the critic (value) model."""

    def compute_values(self, input_ids, attention_mask, position_ids=None, **kwargs):
        """Compute value estimates for the response tokens.

        Returns:
            dict with key "values": (bs, response_length)
        """
        raise NotImplementedError

    def update_critic(self, batch: DataProto, **kwargs):
        """Run value function regression update.

        Returns:
            dict with keys:
                - "vf_loss": scalar
                - "vf_clipfrac": scalar
        """
        raise NotImplementedError

    def parameters(self):
        raise NotImplementedError

    def state_dict(self):
        raise NotImplementedError

    def load_state_dict(self, state_dict):
        raise NotImplementedError


# ---------------------------------------------------------------------------
# SingleGPUTrainer
# ---------------------------------------------------------------------------

class SingleGPUTrainer:
    """PPO/GRPO trainer for single-GPU training.

    Args:
        config: OmegaConf config (or plain dict) with the same schema as configs/ppo_trainer.yaml.
        actor_model: Object implementing ActorModelInterface.
        rollout_engine: vLLM rollout engine with generate() and update_weights().
        reward_fn: Callable that takes a batch dict (prompts, responses, attention_mask,
            ground_truths, data_sources, extra_infos) and returns a reward tensor.
            Typically a RewardManager instance.
        ref_model: Optional frozen reference model for KL penalty. Same interface as actor_model.
        critic_model: Optional critic model (required for GAE/PPO). Implements CriticModelInterface.
        tokenizer: HuggingFace tokenizer.
        train_dataset: PyTorch Dataset for training.
        val_dataset: Optional PyTorch Dataset for validation.
        val_reward_fn: Optional reward function for validation (may log more samples).
        collate_fn: Optional custom collate function.
    """

    def __init__(
        self,
        config,
        actor_model,
        rollout_engine=None,
        reward_fn=None,
        ref_model=None,
        critic_model=None,
        tokenizer=None,
        train_dataset=None,
        val_dataset=None,
        val_reward_fn=None,
        collate_fn=None,
    ):
        self.config = config
        self.actor_model = actor_model
        self.rollout_engine = rollout_engine
        self.reward_fn = reward_fn
        self.ref_model = ref_model
        self.critic_model = critic_model
        self.tokenizer = tokenizer
        self.val_reward_fn = val_reward_fn

        # Determine algorithm type
        adv_estimator = config.algorithm.adv_estimator
        if adv_estimator == "gae":
            self.use_critic = True
        elif adv_estimator in (
            "grpo", "grpo_passk", "reinforce_plus_plus",
            "reinforce_plus_plus_baseline", "remax", "rloo", "opo",
        ):
            self.use_critic = False
        else:
            raise NotImplementedError(f"Unknown adv_estimator: {adv_estimator}")

        if self.use_critic and self.critic_model is None:
            raise ValueError("Critic model is required for GAE advantage estimator")

        # KL controller
        if config.algorithm.use_kl_in_reward:
            self.kl_ctrl_in_reward = get_kl_controller(config.algorithm.kl_ctrl)

        # Checkpoint / logging state
        self.global_steps = 0
        self.logger = None

        # Create dataloaders
        self._create_dataloader(train_dataset, val_dataset, collate_fn)

    # ------------------------------------------------------------------
    # Dataloader setup
    # ------------------------------------------------------------------

    def _create_dataloader(self, train_dataset, val_dataset, collate_fn):
        from train.data.dataset import collate_fn as default_collate_fn

        if collate_fn is None:
            collate_fn = default_collate_fn

        gen_batch_size = self.config.data.get("gen_batch_size", self.config.data.train_batch_size)

        self.train_dataloader = DataLoader(
            dataset=train_dataset,
            batch_size=gen_batch_size,
            num_workers=self.config.data.get("dataloader_num_workers", 0),
            drop_last=True,
            collate_fn=collate_fn,
            shuffle=self.config.data.get("shuffle", True),
        )

        if val_dataset is not None:
            val_batch_size = self.config.data.get("val_batch_size") or len(val_dataset)
            self.val_dataloader = DataLoader(
                dataset=val_dataset,
                batch_size=val_batch_size,
                num_workers=self.config.data.get("dataloader_num_workers", 0),
                shuffle=False,
                drop_last=False,
                collate_fn=collate_fn,
            )
        else:
            self.val_dataloader = None

        total_training_steps = len(self.train_dataloader) * self.config.trainer.total_epochs
        if self.config.trainer.get("total_training_steps") is not None:
            total_training_steps = self.config.trainer.total_training_steps
        self.total_training_steps = total_training_steps

        print(f"Train dataloader: {len(self.train_dataloader)} batches")
        if self.val_dataloader is not None:
            print(f"Val dataloader: {len(self.val_dataloader)} batches")
        print(f"Total training steps: {self.total_training_steps}")

    # ------------------------------------------------------------------
    # Generation
    # ------------------------------------------------------------------

    def _generate_sequences(self, gen_batch: DataProto) -> DataProto:
        """Generate responses using the rollout engine.

        In colocate mode, the rollout engine handles sleep/wake_up automatically.
        Weights are synced before generation if this is a new training step.
        """
        if self.rollout_engine is None:
            raise ValueError("rollout_engine is required for generation")

        # Sync weights to vLLM if this is a new step (colocate mode)
        if hasattr(self.rollout_engine, 'enable_sleep_mode') and self.rollout_engine.enable_sleep_mode:
            if not hasattr(self, '_last_synced_step'):
                self._last_synced_step = -1
            if self.global_steps != self._last_synced_step:
                # Wake up vLLM, sync weights, then generate will put it back to sleep
                self.rollout_engine.wake_up()
                self.rollout_engine.update_weights(self.actor_model.state_dict())
                self._last_synced_step = self.global_steps

        n = self.config.rollout.get("n", 1)
        gen_batch.meta_info = {
            "eos_token_id": self.tokenizer.eos_token_id,
            "pad_token_id": self.tokenizer.pad_token_id,
            "do_sample": True,
            "temperature": self.config.rollout.temperature,
            "top_k": self.config.rollout.top_k,
            "top_p": self.config.rollout.top_p,
            "n": n,
            "response_length": self.config.rollout.response_length,
        }
        output = self.rollout_engine.generate(
            gen_batch,
            n=n,
            temperature=self.config.rollout.get("temperature", 1.0),
            top_k=self.config.rollout.get("top_k", -1),
            top_p=self.config.rollout.get("top_p", 1.0),
            do_sample=self.config.rollout.get("do_sample", True),
        )
        return output

    # ------------------------------------------------------------------
    # Log prob computation
    # ------------------------------------------------------------------

    def _compute_log_prob(self, batch: DataProto) -> DataProto:
        """Compute log probs and entropy under the current policy."""
        response_length = batch.batch["responses"].size(1)
        micro_batch_size = self.config.actor.get("ppo_micro_batch_size")
        result = self.actor_model.compute_log_prob(
            input_ids=batch.batch["input_ids"],
            attention_mask=batch.batch["attention_mask"],
            position_ids=batch.batch.get("position_ids"),
            response_length=response_length,
            micro_batch_size=micro_batch_size,
        )
        return DataProto.from_dict(
            tensors={
                "old_log_probs": result["old_log_probs"],
            },
            meta_info={"entropys": result["entropys"]},
        )

    def _compute_ref_log_prob(self, batch: DataProto) -> DataProto:
        """Compute log probs under the frozen reference policy."""
        if self.ref_model is None:
            raise ValueError("ref_model is required for KL penalty")
        response_length = batch.batch["responses"].size(1)
        micro_batch_size = self.config.ref.get("log_prob_micro_batch_size") or self.config.actor.get("ppo_micro_batch_size")
        result = self.ref_model.compute_log_prob(
            input_ids=batch.batch["input_ids"],
            attention_mask=batch.batch["attention_mask"],
            position_ids=batch.batch.get("position_ids"),
            response_length=response_length,
            micro_batch_size=micro_batch_size,
        )
        return DataProto.from_dict(tensors={"ref_log_prob": result["old_log_probs"]})

    def _compute_values(self, batch: DataProto) -> DataProto:
        """Compute value estimates (PPO only)."""
        if self.critic_model is None:
            raise ValueError("critic_model is required for value computation")
        result = self.critic_model.compute_values(
            input_ids=batch.batch["input_ids"],
            attention_mask=batch.batch["attention_mask"],
            position_ids=batch.batch.get("position_ids"),
        )
        return DataProto.from_dict(tensors={"values": result["values"]})

    # ------------------------------------------------------------------
    # Reward computation
    # ------------------------------------------------------------------

    def _compute_reward(self, batch: DataProto):
        """Compute rewards using the reward function.

        Returns:
            (reward_tensor, reward_extra_infos_dict)
        """
        if self.reward_fn is None:
            raise ValueError("reward_fn is required")

        responses = batch.batch["responses"]
        prompt_len = batch.batch["prompts"].shape[-1]

        result = self.reward_fn(
            prompts=batch.batch["prompts"],
            responses=responses,
            attention_mask=batch.batch["attention_mask"],
            ground_truths=batch.non_tensor_batch.get("ground_truth", []),
            data_sources=batch.non_tensor_batch.get("data_source", []),
            extra_infos=batch.non_tensor_batch.get("extra_info", None),
            return_dict=True,
        )
        reward_tensor = result["reward_tensor"]
        reward_extra_infos_dict = result.get("reward_extra_info", {})
        return reward_tensor, reward_extra_infos_dict

    # ------------------------------------------------------------------
    # Single training step
    # ------------------------------------------------------------------

    def train_step(self, batch_dict: dict) -> dict:
        """Execute one PPO/GRPO training step.

        Pipeline:
            1. Generate responses (rollout)
            2. Compute rewards
            3. Compute log probs under current policy
            4. Compute ref log probs (if KL)
            5. Compute values (if PPO/GAE)
            6. Compute advantages
            7. Update policy (and critic if PPO)
            8. Sync rollout engine weights

        Returns:
            metrics dict
        """
        metrics: dict = {}
        timing_raw: dict = {}
        cfg = self.config
        batch: DataProto = DataProto.from_single_dict(batch_dict)

        # -- extract generation inputs ----------------------------------
        batch_keys_to_pop = ["input_ids", "attention_mask", "position_ids"]
        non_tensor_batch_keys_to_pop = ["raw_prompt_ids"]
        if "raw_prompt" in batch.non_tensor_batch:
            non_tensor_batch_keys_to_pop.append("raw_prompt")

        gen_batch = batch.pop(
            batch_keys=batch_keys_to_pop,
            non_tensor_batch_keys=non_tensor_batch_keys_to_pop,
        )

        with _timer("step", timing_raw):
            # 1. Generate responses
            with _timer("gen", timing_raw):
                gen_batch_output = self._generate_sequences(gen_batch)

            # Assign unique IDs and repeat for GRPO
            n = cfg.rollout.get("n", 1)
            batch.non_tensor_batch["uid"] = np.array(
                [str(uuid.uuid4()) for _ in range(len(batch.batch))], dtype=object
            )
            if n > 1:
                batch = batch.repeat(repeat_times=n, interleave=True)
            batch = batch.union(gen_batch_output)

            batch.batch["response_mask"] = compute_response_mask(batch)

            # Move all batch tensors to GPU (DataLoader + vLLM outputs are on CPU)
            device = next(self.actor_model.parameters()).device
            batch = batch.to(device)

            # 2. Compute rewards
            with _timer("reward", timing_raw):
                reward_tensor, reward_extra_infos_dict = self._compute_reward(batch)

            # 3. Compute current policy log probs
            with _timer("old_log_prob", timing_raw):
                old_log_prob_result = self._compute_log_prob(batch)
                entropys = old_log_prob_result.meta_info["entropys"]
                response_masks = batch.batch["response_mask"]
                device = response_masks.device
                entropys = entropys.to(device)
                loss_agg_mode = cfg.actor.loss_agg_mode
                entropy_loss = agg_loss(loss_mat=entropys, loss_mask=response_masks, loss_agg_mode=loss_agg_mode)
                metrics["actor/entropy_loss"] = entropy_loss.detach().item()
                batch = batch.union(old_log_prob_result)
                torch.cuda.empty_cache()

                # Track rollout vs actor log prob drift
                if "rollout_log_probs" in batch.batch.keys():
                    device = batch.batch["old_log_probs"].device
                    rollout_lp = batch.batch["rollout_log_probs"].to(device)
                    actor_lp = batch.batch["old_log_probs"]
                    resp_mask = batch.batch["response_mask"].to(device)
                    diff = torch.abs(torch.exp(rollout_lp) - torch.exp(actor_lp))
                    diff_masked = torch.masked_select(diff, resp_mask.bool())
                    metrics["training/rollout_probs_diff_mean"] = diff_masked.mean().item()

            # 4. Compute reference log probs (optional KL)
            if cfg.algorithm.use_kl_in_reward or cfg.actor.get("use_kl_loss", False):
                with _timer("ref", timing_raw):
                    ref_result = self._compute_ref_log_prob(batch)
                    batch = batch.union(ref_result)
                    torch.cuda.empty_cache()

            # 5. Compute values (PPO/GAE only)
            if self.use_critic:
                with _timer("values", timing_raw):
                    values_result = self._compute_values(batch)
                    batch = batch.union(values_result)

            # 6. Compute advantages
            with _timer("adv", timing_raw):
                batch.batch["token_level_scores"] = reward_tensor
                if reward_extra_infos_dict:
                    batch.non_tensor_batch.update(
                        {k: np.array(v) for k, v in reward_extra_infos_dict.items()}
                    )

                if cfg.algorithm.use_kl_in_reward:
                    batch, kl_metrics = apply_kl_penalty(
                        batch,
                        kl_ctrl=self.kl_ctrl_in_reward,
                        kl_penalty_type=cfg.algorithm.kl_penalty,
                    )
                    metrics.update(kl_metrics)
                else:
                    batch.batch["token_level_rewards"] = batch.batch["token_level_scores"]

                norm_adv_by_std = cfg.algorithm.get("norm_adv_by_std_in_grpo", True)
                batch = compute_advantage(
                    batch,
                    adv_estimator=cfg.algorithm.adv_estimator,
                    gamma=cfg.algorithm.gamma,
                    lam=cfg.algorithm.lam,
                    num_repeat=n,
                    norm_adv_by_std_in_grpo=norm_adv_by_std,
                )
                torch.cuda.empty_cache()

            # 7. Update critic (PPO only)
            if self.use_critic:
                with _timer("update_critic", timing_raw):
                    critic_metrics = self.critic_model.update_critic(batch)
                    for k, v in critic_metrics.items():
                        metrics[f"critic/{k}"] = v if isinstance(v, float) else v.detach().item()

            # 8. Update actor (skip during critic warmup)
            critic_warmup = cfg.trainer.get("critic_warmup", 0)
            if critic_warmup <= self.global_steps:
                with _timer("update_actor", timing_raw):
                    micro_batch_size = cfg.actor.get("ppo_micro_batch_size")
                    actor_metrics = self.actor_model.update_policy(batch, micro_batch_size=micro_batch_size)
                    for k, v in actor_metrics.items():
                        metrics[f"actor/{k}"] = v if isinstance(v, float) else v.detach().item()
                    torch.cuda.empty_cache()

            # 9. Weight sync is now done before generation in colocate mode
            # (see _generate_sequences)

        # -- collect metrics --------------------------------------------
        metrics.update(compute_data_metrics(batch=batch, use_critic=self.use_critic))
        metrics["training/global_step"] = self.global_steps
        for k, v in timing_raw.items():
            metrics[f"timing_s/{k}"] = v

        # Compute throughput metrics
        total_tokens = batch.batch["input_ids"].numel()
        step_time = timing_raw.get("step", 0)
        if step_time > 0:
            metrics["perf/total_num_tokens"] = total_tokens
            metrics["perf/time_per_step"] = step_time
            metrics["perf/throughput"] = total_tokens / step_time

        return metrics

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def _validate(self) -> dict:
        """Run validation and return metrics dict."""
        if self.val_dataloader is None or self.val_reward_fn is None:
            return {}

        sample_inputs, sample_outputs, sample_scores = [], [], []
        reward_extra_infos_dict: dict[str, list] = defaultdict(list)

        # Wake up vLLM weights for validation generation
        if hasattr(self.rollout_engine, 'enable_sleep_mode') and self.rollout_engine.enable_sleep_mode:
            self.rollout_engine.wake_up()
            self.rollout_engine.update_weights(self.actor_model.state_dict())

        for test_data in self.val_dataloader:
            test_batch = DataProto.from_single_dict(test_data)

            n_val = self.config.rollout.get("val_kwargs", {}).get("n", 1)
            if n_val > 1:
                test_batch = test_batch.repeat(repeat_times=n_val, interleave=True)

            input_ids = test_batch.batch["input_ids"]
            input_texts = [self.tokenizer.decode(ids, skip_special_tokens=True) for ids in input_ids]
            sample_inputs.extend(input_texts)

            batch_keys_to_pop = ["input_ids", "attention_mask", "position_ids"]
            non_tensor_keys_to_pop = ["raw_prompt_ids"]
            if "raw_prompt" in test_batch.non_tensor_batch:
                non_tensor_keys_to_pop.append("raw_prompt")
            test_gen_batch = test_batch.pop(
                batch_keys=batch_keys_to_pop,
                non_tensor_batch_keys=non_tensor_keys_to_pop,
            )

            test_gen_batch.meta_info = {
                "eos_token_id": self.tokenizer.eos_token_id,
                "pad_token_id": self.tokenizer.pad_token_id,
                "do_sample": self.config.rollout.get("val_kwargs", {}).get("do_sample", False),
                "temperature": self.config.rollout.get("val_kwargs", {}).get("temperature", 0),
                "validate": True,
            }

            test_output = self.rollout_engine.generate(test_gen_batch)

            output_ids = test_output.batch["responses"]
            output_texts = [self.tokenizer.decode(ids, skip_special_tokens=True) for ids in output_ids]
            sample_outputs.extend(output_texts)

            test_batch = test_batch.union(test_output)
            result = self.val_reward_fn(
                prompts=test_batch.batch["prompts"],
                responses=test_batch.batch["responses"],
                attention_mask=test_batch.batch["attention_mask"],
                ground_truths=test_batch.non_tensor_batch.get("ground_truth", []),
                data_sources=test_batch.non_tensor_batch.get("data_source", []),
                extra_infos=test_batch.non_tensor_batch.get("extra_info", None),
                return_dict=True,
            )
            reward_tensor = result["reward_tensor"]
            scores = reward_tensor.sum(-1).cpu().tolist()
            sample_scores.extend(scores)

            reward_extra_infos_dict["reward"].extend(scores)
            if "reward_extra_info" in result:
                for key, lst in result["reward_extra_info"].items():
                    reward_extra_infos_dict[key].extend(lst)

        # Aggregate validation metrics
        val_metrics: dict = {}
        if sample_scores:
            val_metrics["val/reward_mean"] = np.mean(sample_scores)
            val_metrics["val/reward_std"] = np.std(sample_scores)
            val_metrics["val/reward_max"] = np.max(sample_scores)
            val_metrics["val/reward_min"] = np.min(sample_scores)

        return val_metrics

    # ------------------------------------------------------------------
    # Checkpoint save / load
    # ------------------------------------------------------------------

    def save_checkpoint(self, path: str):
        """Save actor model (and optionally critic) checkpoint."""
        os.makedirs(path, exist_ok=True)
        actor_path = os.path.join(path, "actor")
        os.makedirs(actor_path, exist_ok=True)

        torch.save(self.actor_model.state_dict(), os.path.join(actor_path, "model.pt"))

        if self.use_critic and self.critic_model is not None:
            critic_path = os.path.join(path, "critic")
            os.makedirs(critic_path, exist_ok=True)
            torch.save(self.critic_model.state_dict(), os.path.join(critic_path, "model.pt"))

        # Save dataloader state for resume (if supported)
        dataloader_path = os.path.join(path, "data.pt")
        if hasattr(self.train_dataloader, 'state_dict'):
            torch.save(self.train_dataloader.state_dict(), dataloader_path)

        # Save step tracker
        with open(os.path.join(path, "global_step.txt"), "w") as f:
            f.write(str(self.global_steps))

        print(f"Checkpoint saved to {path} (step {self.global_steps})")

    def load_checkpoint(self, path: str):
        """Load checkpoint from path."""
        actor_path = os.path.join(path, "actor", "model.pt")
        if os.path.exists(actor_path):
            self.actor_model.load_state_dict(torch.load(actor_path, weights_only=True))
            print(f"Loaded actor checkpoint from {actor_path}")

        if self.use_critic and self.critic_model is not None:
            critic_path = os.path.join(path, "critic", "model.pt")
            if os.path.exists(critic_path):
                self.critic_model.load_state_dict(torch.load(critic_path, weights_only=True))
                print(f"Loaded critic checkpoint from {critic_path}")

        step_path = os.path.join(path, "global_step.txt")
        if os.path.exists(step_path):
            with open(step_path) as f:
                self.global_steps = int(f.read().strip())
            print(f"Resumed at global step {self.global_steps}")

        data_path = os.path.join(path, "data.pt")
        if os.path.exists(data_path) and hasattr(self.train_dataloader, 'load_state_dict'):
            self.train_dataloader.load_state_dict(torch.load(data_path, weights_only=False))

    def _maybe_resume(self):
        """Auto-resume from checkpoint if configured."""
        resume_mode = self.config.trainer.get("resume_mode", "disable")
        if resume_mode == "disable":
            return

        base_dir = self.config.trainer.default_local_dir
        if not os.path.isabs(base_dir):
            base_dir = os.path.join(os.getcwd(), base_dir)

        if resume_mode == "resume_path":
            ckpt_path = self.config.trainer.resume_from_path
            assert ckpt_path and "global_step_" in ckpt_path
            if not os.path.isabs(ckpt_path):
                ckpt_path = os.path.join(os.getcwd(), ckpt_path)
            self.load_checkpoint(ckpt_path)
            return

        # auto mode: find latest checkpoint
        if not os.path.isdir(base_dir):
            return
        candidates = [d for d in os.listdir(base_dir) if d.startswith("global_step_")]
        if not candidates:
            print("No checkpoint found, training from scratch")
            return
        latest = max(candidates, key=lambda d: int(d.split("_")[-1]))
        self.load_checkpoint(os.path.join(base_dir, latest))

    # ------------------------------------------------------------------
    # Main training loop
    # ------------------------------------------------------------------

    def fit(self):
        """Run the full PPO/GRPO training loop."""
        from omegaconf import OmegaConf

        # Setup logger
        try:
            from train.utils.tracking import Tracking
            self.logger = Tracking(
                project_name=self.config.trainer.project_name,
                experiment_name=self.config.trainer.experiment_name,
                default_backend=self.config.trainer.logger,
                config=OmegaConf.to_container(self.config, resolve=True),
                api_key=self.config.trainer.get("swanlab_api_key"),
            )
        except ImportError:
            # Fallback: simple dict logger
            self.logger = None

        self._maybe_resume()

        # Validation before training
        if self.config.trainer.get("val_before_train", True):
            val_metrics = self._validate()
            if val_metrics:
                pprint(f"Initial validation metrics: {val_metrics}")
                self._log_metrics(val_metrics)
                if self.config.trainer.get("val_only", False):
                    return

        progress_bar = tqdm(
            total=self.total_training_steps,
            initial=self.global_steps,
            desc="Training",
        )

        self.global_steps += 1
        last_val_metrics = None

        for epoch in range(self.config.trainer.total_epochs):
            for batch_dict in self.train_dataloader:
                is_last_step = self.global_steps >= self.total_training_steps

                metrics = self.train_step(batch_dict)
                metrics["training/epoch"] = epoch

                # Validation
                test_freq = self.config.trainer.get("test_freq", -1)
                if test_freq > 0 and (is_last_step or self.global_steps % test_freq == 0):
                    val_metrics = self._validate()
                    if val_metrics:
                        metrics.update(val_metrics)
                        if is_last_step:
                            last_val_metrics = val_metrics

                # Checkpoint
                save_freq = self.config.trainer.get("save_freq", -1)
                if save_freq > 0 and (is_last_step or self.global_steps % save_freq == 0):
                    ckpt_dir = os.path.join(
                        self.config.trainer.default_local_dir,
                        f"global_step_{self.global_steps}",
                    )
                    self.save_checkpoint(ckpt_dir)

                self._log_metrics(metrics)
                progress_bar.update(1)
                self.global_steps += 1

                if is_last_step:
                    if last_val_metrics:
                        pprint(f"Final validation metrics: {last_val_metrics}")
                    progress_bar.close()
                    return

        progress_bar.close()

    # ------------------------------------------------------------------
    # Logging
    # ------------------------------------------------------------------

    def _log_metrics(self, metrics: dict):
        """Log metrics to configured backends."""
        if self.logger is not None:
            self.logger.log(data=metrics, step=self.global_steps)
        else:
            # Console fallback
            if self.global_steps % 10 == 0:
                key_items = {k: v for k, v in metrics.items()
                             if k.startswith(("actor/", "critic/", "advantages/", "val/"))}
                if key_items:
                    pprint(key_items)
