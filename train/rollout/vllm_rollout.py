"""Single-GPU vLLM rollout for online RL training.

Wraps the vLLM LLM engine for text generation with weight synchronization
from a training model. Adapted from JustRL's vLLM rollout, simplified for
single-GPU (no tensor parallelism, no Megatron, no FSDP).
"""

import logging
import os
from contextlib import contextmanager
from typing import Dict, List, Optional, Union

import torch
from tensordict import TensorDict

# Fix vllm 0.9.x registration conflict with transformers 5.x
# vllm tries to register "aimv2" which already exists in newer transformers
from transformers.models.auto.configuration_auto import AutoConfig as _AutoConfig
_orig_register = _AutoConfig.register
def _patched_register(model_type, config, exist_ok=False, **kwargs):
    return _orig_register(model_type, config, exist_ok=True, **kwargs)
_AutoConfig.register = _patched_register

# Allow pickle-based serialization for collective_rpc with callables
os.environ.setdefault("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")

from vllm import LLM, SamplingParams

from train.data.protocol import DataProto
from train.utils.torch_utils import get_response_mask, pad_sequence_to_length

logger = logging.getLogger(__name__)


def _pre_process_inputs(pad_token_id: int, prompt_token_ids: torch.Tensor) -> List[int]:
    """Strip left-padding from a single prompt's token ids."""
    non_pad_index = torch.nonzero(prompt_token_ids != pad_token_id, as_tuple=False)[0][0]
    return prompt_token_ids[non_pad_index:].tolist()


class VLLMRollout:
    """vLLM-based rollout worker for single-GPU RL training.

    Manages a vLLM LLM engine for fast autoregressive generation and supports
    syncing weights from the training model after each policy update.

    Args:
        model_path: HuggingFace model path or identifier.
        tensor_parallel_size: Must be 1 for single-GPU.
        gpu_memory_utilization: Fraction of GPU memory for vLLM KV cache.
        max_model_len: Maximum sequence length (prompt + response). If None,
            inferred from the model config.
        dtype: Model data type ("auto", "float16", "bfloat16", "float32").
        enforce_eager: Disable CUDA graph (required if freeing cache engine).
        max_num_batched_tokens: Max tokens per vLLM scheduling step.
        load_format: Weight loading format. Use "dummy" when syncing weights
            from a training model, "auto" to load from model_path.
        **kwargs: Extra arguments forwarded to vllm.LLM.
    """

    def __init__(
        self,
        model_path: str,
        tensor_parallel_size: int = 1,
        gpu_memory_utilization: float = 0.4,
        max_model_len: Optional[int] = None,
        dtype: str = "auto",
        enforce_eager: bool = True,
        max_num_batched_tokens: int = 8192,
        load_format: str = "dummy",
        **kwargs,
    ):
        assert tensor_parallel_size == 1, "Only single-GPU (tensor_parallel_size=1) is supported"

        self.model_path = model_path
        self.inference_engine = LLM(
            model=model_path,
            tensor_parallel_size=tensor_parallel_size,
            gpu_memory_utilization=gpu_memory_utilization,
            max_model_len=max_model_len,
            dtype=dtype,
            enforce_eager=enforce_eager,
            max_num_batched_tokens=max_num_batched_tokens,
            load_format=load_format,
            disable_log_stats=True,
            **kwargs,
        )

        self._tokenizer = self.inference_engine.get_tokenizer()
        self.pad_token_id = (
            self._tokenizer.pad_token_id
            if self._tokenizer.pad_token_id is not None
            else self._tokenizer.eos_token_id
        )

        self._default_sampling_params = SamplingParams(
            n=1,
            logprobs=0,
            max_tokens=512,
            detokenize=False,
        )

        logger.info(
            "VLLMRollout initialized: model=%s, gpu_mem=%.2f, max_model_len=%s, load_format=%s",
            model_path, gpu_memory_utilization, max_model_len, load_format,
        )

    # ------------------------------------------------------------------
    # Weight synchronization
    # ------------------------------------------------------------------

    def update_weights(self, state_dict: Dict[str, torch.Tensor]) -> None:
        """Sync weights from the training model into the vLLM engine.

        This is the core method for online RL: after each policy gradient update,
        call this to refresh the vLLM inference engine with the new weights.

        Args:
            state_dict: A dict mapping parameter names to tensors (from the
                training model's ``state_dict()`` or ``named_parameters()``).
        """
        llm_engine = self.inference_engine.llm_engine

        # vllm 0.9.x V1 engine: use collective_rpc to load weights on worker
        if hasattr(llm_engine, "engine_core"):
            # V1 engine path
            def _load_weights(worker):
                model = worker.model_runner.model
                device = next(model.parameters()).device
                dtype = next(model.parameters()).dtype
                weight_iter = ((n, p.to(device=device, dtype=dtype)) for n, p in state_dict.items())
                model.load_weights(weight_iter)
                for module in model.modules():
                    qm = getattr(module, "quant_method", None)
                    if qm is not None:
                        qm.process_weights_after_loading(module)
                    if hasattr(module, "process_weights_after_loading"):
                        module.process_weights_after_loading()

            llm_engine.collective_rpc(_load_weights)
        else:
            # Legacy vllm path (< 0.9)
            model = llm_engine.model_executor.driver_worker.model_runner.model
            device = next(model.parameters()).device
            dtype = next(model.parameters()).dtype
            weight_iter = ((n, p.to(device=device, dtype=dtype)) for n, p in state_dict.items())
            model.load_weights(weight_iter)
            for module in model.modules():
                qm = getattr(module, "quant_method", None)
                if qm is not None:
                    qm.process_weights_after_loading(module)
                if hasattr(module, "process_weights_after_loading"):
                    module.process_weights_after_loading()

    # ------------------------------------------------------------------
    # Generation
    # ------------------------------------------------------------------

    @torch.no_grad()
    def generate(
        self,
        prompts: DataProto,
        sampling_params: Optional[SamplingParams] = None,
        n: int = 1,
        temperature: float = 1.0,
        top_k: int = -1,
        top_p: float = 1.0,
        max_tokens: Optional[int] = None,
        do_sample: bool = True,
        **kwargs,
    ) -> DataProto:
        """Generate responses for a batch of tokenized prompts.

        Args:
            prompts: DataProto with batch containing ``input_ids`` (left-padded),
                ``attention_mask``, and ``position_ids``.
            sampling_params: Optional vLLM SamplingParams to override defaults.
            n: Number of return sequences per prompt.
            temperature: Sampling temperature (0 = greedy).
            top_k: Top-k sampling (-1 = disabled).
            top_p: Nucleus sampling threshold.
            max_tokens: Max response tokens. Defaults to response_length from
                meta_info or 512.
            do_sample: If False, forces greedy decoding regardless of other params.
            **kwargs: Additional SamplingParams fields.

        Returns:
            DataProto with batch keys: ``prompts``, ``responses``, ``input_ids``
            (full sequence), ``rollout_log_probs``, ``attention_mask``,
            ``position_ids``.
        """
        input_ids = prompts.batch["input_ids"]       # (bs, prompt_length)
        attention_mask = prompts.batch["attention_mask"]
        position_ids = prompts.batch["position_ids"]
        eos_token_id = prompts.meta_info.get("eos_token_id", self._tokenizer.eos_token_id)

        batch_size = input_ids.size(0)
        max_tokens = max_tokens or prompts.meta_info.get("response_length", 512)

        # Strip left-padding for vLLM
        prompt_token_ids = [_pre_process_inputs(self.pad_token_id, input_ids[i]) for i in range(batch_size)]

        # Build sampling params
        if sampling_params is None:
            sp_kwargs = dict(
                n=n,
                logprobs=0,
                max_tokens=max_tokens,
                detokenize=False,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                **kwargs,
            )
            if not do_sample:
                sp_kwargs.update(temperature=0, top_k=-1, top_p=1.0, n=1)
            sampling_params = SamplingParams(**sp_kwargs)

        # Run vLLM generation
        outputs = self.inference_engine.generate(
            prompts=None,
            sampling_params=sampling_params,
            prompt_token_ids=prompt_token_ids,
            use_tqdm=False,
        )

        # Parse outputs: response token ids and log probs
        response, log_probs = self._post_process_outputs(outputs)
        response = response.to(input_ids.device)
        log_probs = log_probs.to(input_ids.device)

        response_length = response.size(1)
        target_response_length = max_tokens if max_tokens > response_length else response_length
        if response_length < target_response_length:
            response = pad_sequence_to_length(response, target_response_length, self.pad_token_id)
            log_probs = pad_sequence_to_length(log_probs, target_response_length, self.pad_token_id)

        # Expand prompts if n > 1
        actual_n = sampling_params.n
        if actual_n > 1 and do_sample:
            input_ids = input_ids.repeat_interleave(actual_n, dim=0)
            attention_mask = attention_mask.repeat_interleave(actual_n, dim=0)
            position_ids = position_ids.repeat_interleave(actual_n, dim=0)
            batch_size = batch_size * actual_n

        # Build full sequence: [prompt | response]
        seq = torch.cat([input_ids, response], dim=-1)

        # Build position ids for response region
        resp_len = response.size(1)
        delta_position_id = torch.arange(1, resp_len + 1, device=position_ids.device)
        delta_position_id = delta_position_id.unsqueeze(0).repeat(batch_size, 1)
        response_position_ids = position_ids[:, -1:] + delta_position_id
        position_ids = torch.cat([position_ids, response_position_ids], dim=-1)

        # Build attention mask: prompt (left-padded) + response (right-padded, masked up to first EOS)
        response_attention_mask = get_response_mask(
            response_id=response, eos_token=eos_token_id, dtype=attention_mask.dtype,
        )
        attention_mask = torch.cat([attention_mask, response_attention_mask], dim=-1)

        batch = TensorDict(
            {
                "prompts": input_ids,
                "responses": response,
                "input_ids": seq,
                "rollout_log_probs": log_probs,
                "attention_mask": attention_mask,
                "position_ids": position_ids,
            },
            batch_size=batch_size,
        )

        return DataProto(batch=batch)

    def _post_process_outputs(self, outputs) -> tuple[torch.Tensor, torch.Tensor]:
        """Extract token ids and log probs from vLLM RequestOutput list."""
        from torch.nn.utils.rnn import pad_sequence

        output_token_ids = []
        logprobs_list = []

        for request_output in outputs:
            for completion in request_output.outputs:
                output_token_ids.append(torch.tensor(completion.token_ids))

                if completion.logprobs is not None:
                    lp = []
                    for logprobs_dict, token_id in zip(completion.logprobs, completion.token_ids):
                        lp.append(logprobs_dict[token_id].logprob)
                    logprobs_list.append(torch.tensor(lp))
                else:
                    logprobs_list.append(torch.zeros(len(completion.token_ids)))

        pad_id = self.pad_token_id
        output_token_ids = pad_sequence(output_token_ids, batch_first=True, padding_value=pad_id)
        logprobs_list = pad_sequence(logprobs_list, batch_first=True, padding_value=0.0)

        return output_token_ids, logprobs_list

    @contextmanager
    def update_sampling_params(self, **kwargs):
        """Context manager to temporarily override default sampling params."""
        old = {}
        for key, value in kwargs.items():
            if hasattr(self._default_sampling_params, key):
                old[key] = getattr(self._default_sampling_params, key)
                setattr(self._default_sampling_params, key, value)
        try:
            yield self._default_sampling_params
        finally:
            for key, value in old.items():
                setattr(self._default_sampling_params, key, value)

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    def close(self):
        """Release vLLM engine resources."""
        del self.inference_engine
        torch.cuda.empty_cache()
        logger.info("VLLMRollout closed")
