"""Greedy, batched Florence-2 captioning with the native Transformers implementation."""

from ..utils.image_processor import ImageProcessor
from .caption import CaptionWorker

TASKS = {"<CAPTION>", "<DETAILED_CAPTION>", "<MORE_DETAILED_CAPTION>"}


class FlorenceWorker(CaptionWorker):
    """Use CaptionFlow's assignment, recovery and result handling for Florence-2."""

    def _parse_stages_config(self, config):
        if not config.get("model"):
            raise ValueError("Florence-2 requires a Transformers checkpoint")
        if config.get("stages") or config.get("tensor_parallel_size", 1) != 1:
            raise ValueError("Florence-2 supports one stage on a single GPU")
        if config.get("retry_without_image") or config.get("retry_sampling"):
            raise ValueError("Florence-2 retries require images and use the same greedy decoding")
        if config.get("response_format") or config.get("retry_response_format"):
            raise ValueError("Florence-2 caption tasks produce plain text")
        sampling = config.get("sampling", {})
        if set(sampling) - {"max_tokens", "temperature"} or sampling.get("temperature", 0) != 0:
            raise ValueError("Florence-2 supports max_tokens and temperature 0")
        limit = sampling.get("max_tokens", 128)
        if type(limit) is not int or limit < 1:
            raise ValueError("max_tokens must be a positive integer")
        prompts = config.get("inference_prompts", ["<MORE_DETAILED_CAPTION>"])
        if not isinstance(prompts, list) or not prompts or any(p not in TASKS for p in prompts):
            raise ValueError("Use a Florence-2 caption task token for each prompt")
        if config.get("retry_prompt") is not None and config["retry_prompt"] not in TASKS:
            raise ValueError("Use a Florence-2 caption task token for the retry prompt")
        return super()._parse_stages_config({**config, "inference_prompts": prompts})

    def _setup_vllm(self):
        # This worker uses the same lifecycle as CaptionWorker but never imports vLLM.
        import torch
        from transformers import AutoProcessor, Florence2ForConditionalGeneration

        if self.config.get("gpu_ids") is not None:
            raise ValueError("Use gpu_id to select one device for Florence-2")
        self.device = f"cuda:{self.gpu_id}"
        model = self.vllm_config["model"]
        revision = self.vllm_config.get("revision")
        processor = AutoProcessor.from_pretrained(model, revision=revision, trust_remote_code=False)
        net = Florence2ForConditionalGeneration.from_pretrained(
            model, revision=revision, dtype=torch.float16
        )
        self.model_manager = FlorenceModel(net.eval().to(self.device), processor)

    def _prepare_stage_batch(self, batch, stage):
        return batch

    def _generate_stage(self, stage, requests, retry):
        import torch

        manager = self.model_manager
        batch = manager.processor(
            images=[ImageProcessor.prepare_for_inference(r.item).convert("RGB") for r in requests],
            text=[r.prompt for r in requests],
            return_tensors="pt",
            padding=True,
        )
        with torch.inference_mode():
            ids = manager.models["default"].generate(
                **batch.to(self.device, torch.float16),
                do_sample=False,
                num_beams=1,
                max_new_tokens=self.vllm_config.get("sampling", {}).get("max_tokens", 128),
            )
        return manager.processor.batch_decode(ids, skip_special_tokens=True)


class FlorenceModel:
    """Resources managed by the worker's existing reload and shutdown hooks."""

    def __init__(self, model, processor):
        self.models = {"default": model}
        self.processor = processor

    def create_sampling_params(self, stage, sampling):
        """Leave max_tokens in the live configuration for each generation call."""

    def cleanup(self):
        self.models.clear()
        self.processor = None
