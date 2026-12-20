"""vLLM configuration management utilities."""

import logging
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from .output_policy import validate_response_format

logger = logging.getLogger(__name__)


def create_native_sampling_params(sampling: Dict[str, Any], response_format=None):
    """Preserve native vLLM tuning and translate a shared output constraint."""
    from vllm import SamplingParams

    validate_response_format(response_format)
    if response_format is not None and any(
        sampling.get(key) is not None for key in ("structured_outputs", "guided_decoding")
    ):
        raise ValueError("Use response_format or native structured-output sampling, not both")
    params = {
        "temperature": 0.7,
        "top_p": 0.95,
        "max_tokens": 256,
        "stop": ["<|end|>", "<|endoftext|>", "<|im_end|>"],
        "repetition_penalty": 1.05,
        "skip_special_tokens": True,
        **sampling,
    }
    if response_format and response_format.get("type") != "text":
        from vllm import sampling_params

        if response_format["type"] == "json_schema":
            constraint = {"json": response_format["json_schema"]["schema"]}
        elif response_format["type"] == "json_object":
            constraint = {"json_object": True}
        if hasattr(sampling_params, "StructuredOutputsParams"):
            params["structured_outputs"] = sampling_params.StructuredOutputsParams(**constraint)
        else:
            params["guided_decoding"] = sampling_params.GuidedDecodingParams(**constraint)
    return SamplingParams(**params)


@dataclass
class VLLMConfigChange:
    """Represents changes between vLLM configurations."""

    requires_reload: bool = False
    model_changed: bool = False
    sampling_changed: bool = False
    prompts_changed: bool = False
    changed_fields: List[str] = field(default_factory=list)


class VLLMConfigManager:
    """Manages vLLM configuration changes and reloading."""

    # Fields that require full vLLM reload
    RELOAD_REQUIRED_FIELDS = {
        "model",
        "input_mode",
        "trust_remote_code",
        "revision",
        "max_num_seqs",
        "max_num_batched_tokens",
        "enable_chunked_prefill",
        "disable_chunked_mm_input",
        "compilation_config",
        "enable_prefix_caching",
        "generation_config",
        "engram_config",
        "kv_cache_dtype",
        "hf_overrides",
        "tensor_parallel_size",
        "max_model_len",
        "dtype",
        "gpu_memory_utilization",
        "enforce_eager",
        "limit_mm_per_prompt",
        "disable_mm_preprocessor_cache",
        "mm_processor_cache_gb",
        "mm_processor_cache_type",
        "mm_shm_cache_max_object_size_mb",
    }

    # Fields that can be updated without reload
    RUNTIME_UPDATEABLE_FIELDS = {
        "batch_size",
        "chat_template_kwargs",
        "sampling",
        "inference_prompts",
        "refusal_markers",
        "retry_prompt",
        "retry_sampling",
        "retry_without_image",
        "output_processing",
        "response_format",
        "retry_response_format",
    }

    def __init__(self):
        self.current_config: Optional[Dict[str, Any]] = None
        self.current_sampling_params = None

    def analyze_config_change(
        self, old_config: Optional[Dict[str, Any]], new_config: Dict[str, Any]
    ) -> VLLMConfigChange:
        """Analyze differences between configs to determine required actions."""
        change = VLLMConfigChange()

        if not old_config:
            # First time setup
            change.requires_reload = True
            change.model_changed = True
            logger.info("Initial vLLM configuration - full load required")
            return change

        # Check each field for changes
        all_keys = set(old_config.keys()) | set(new_config.keys())

        for key in all_keys:
            old_value = old_config.get(key)
            new_value = new_config.get(key)

            if old_value != new_value:
                change.changed_fields.append(key)

                if key in self.RELOAD_REQUIRED_FIELDS:
                    change.requires_reload = True
                    if key == "model":
                        change.model_changed = True
                        logger.info(f"Model changed from {old_value} to {new_value}")
                elif key == "sampling":
                    change.sampling_changed = True
                elif key == "inference_prompts":
                    change.prompts_changed = True

        if change.changed_fields:
            logger.info(f"vLLM config changes detected: {change.changed_fields}")
            if change.requires_reload:
                logger.info("Changes require vLLM reload")
            else:
                logger.info("Changes can be applied without reload")
        else:
            logger.debug("No vLLM config changes detected")

        return change

    def create_sampling_params(self, vllm_config: Dict[str, Any]):
        """Create SamplingParams from config."""
        params = create_native_sampling_params(
            vllm_config.get("sampling", {}), vllm_config.get("response_format")
        )

        self.current_sampling_params = params
        return params

    def should_reload_vllm(
        self, old_config: Optional[Dict[str, Any]], new_config: Dict[str, Any]
    ) -> bool:
        """Quick check if vLLM needs to be reloaded."""
        change = self.analyze_config_change(old_config, new_config)
        return change.requires_reload

    def get_vllm_init_params(self, vllm_config: Dict[str, Any]) -> Dict[str, Any]:
        """Extract vLLM initialization parameters from config."""
        if not isinstance(vllm_config.get("hf_overrides", {}), dict):
            raise ValueError("hf_overrides must be a mapping")
        overrides = vllm_config.get("hf_overrides", {})
        if "quantization_config" in overrides:
            quant = overrides["quantization_config"]
            if not isinstance(quant, dict) or not quant.get("quant_method"):
                raise ValueError(
                    "hf_overrides.quantization_config replaces the entire mapping. "
                    "Include the checkpoint quant_method and its full quantization settings."
                )
        params = {
            "model": vllm_config["model"],
            "trust_remote_code": vllm_config.get("trust_remote_code", True),
            "tensor_parallel_size": vllm_config.get("tensor_parallel_size", 1),
            "max_model_len": vllm_config.get("max_model_len", 16384),
            "enforce_eager": vllm_config.get("enforce_eager", True),
            "gpu_memory_utilization": vllm_config.get("gpu_memory_utilization", 0.92),
            "dtype": vllm_config.get("dtype", "float16"),
            "limit_mm_per_prompt": vllm_config.get("limit_mm_per_prompt", {"image": 1}),
            "disable_mm_preprocessor_cache": vllm_config.get("disable_mm_preprocessor_cache", True),
        }
        for optional_key in (
            "revision",
            "max_num_seqs",
            "max_num_batched_tokens",
            "enable_chunked_prefill",
            "disable_chunked_mm_input",
            "compilation_config",
            "enable_prefix_caching",
            "generation_config",
            "engram_config",
            "kv_cache_dtype",
            "hf_overrides",
            "mm_processor_cache_gb",
            "mm_processor_cache_type",
            "mm_shm_cache_max_object_size_mb",
        ):
            if vllm_config.get(optional_key) is not None:
                params[optional_key] = deepcopy(vllm_config[optional_key])

        return params

    def requires_tokenizer_reload(
        self, old_config: Optional[Dict[str, Any]], new_config: Dict[str, Any]
    ) -> bool:
        """Check if tokenizer/processor need to be reloaded."""
        if not old_config:
            return True

        # Tokenizer/processor depend on the model
        return any(
            old_config.get(k) != new_config.get(k)
            for k in ("model", "revision", "trust_remote_code", "input_mode")
        )

    def update_runtime_config(
        self, vllm_instance, old_config: Dict[str, Any], new_config: Dict[str, Any]
    ) -> Tuple[bool, Optional[Any]]:
        """Update vLLM configuration at runtime without reload.

        Returns
        -------
            Tuple of (success, new_sampling_params)

        """
        change = self.analyze_config_change(old_config, new_config)

        if change.requires_reload:
            logger.warning("Config changes require reload, cannot update at runtime")
            return False, None

        # Update sampling params if changed
        new_sampling_params = None
        if change.sampling_changed:
            new_sampling_params = self.create_sampling_params(new_config)
            logger.info("Updated sampling parameters")

        # Note: batch_size and prompts are handled by the worker directly
        # as they don't affect the vLLM instance itself

        return True, new_sampling_params
