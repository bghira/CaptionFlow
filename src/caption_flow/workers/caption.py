"""Caption worker with processor abstraction for distributed captioning."""

import asyncio
import inspect
import json
import logging
import os
import time
from collections import defaultdict, deque
from dataclasses import asdict, dataclass
from pathlib import Path
from queue import Empty, Queue
from threading import Event, Lock, Thread
from typing import Any, Dict, List, Optional, Tuple, Union

import websockets
from huggingface_hub import get_token
from PIL import Image

from ..models import ProcessingStage, StageResult, WhenFinished
from ..processors import (
    HuggingFaceDatasetWorkerProcessor,
    LocalFilesystemWorkerProcessor,
    ProcessorConfig,
    WebDatasetWorkerProcessor,
    WorkAssignment,
    WorkResult,
    WorkUnit,
)
from ..utils.image_processor import ImageProcessor
from ..utils.output_policy import OutputPolicy, validate_response_format
from ..utils.prompt_template import PromptTemplateManager
from ..utils.vllm_config import VLLMConfigManager, create_native_sampling_params
from .base import BaseWorker
from .pipeline import Rejection, StageRequest, run_caption_pipeline, stage_context

logger = logging.getLogger(__name__)
logger.setLevel(os.environ.get("CAPTIONFLOW_LOG_LEVEL", "INFO").upper())


@dataclass
class ProcessingItem:
    """Item being processed through stages."""

    unit_id: str
    job_id: str
    chunk_id: str
    item_key: str
    item_index: int
    image: Image.Image
    image_data: bytes
    metadata: Dict[str, Any]
    stage_results: Dict[str, StageResult] = None

    def __post_init__(self):
        if self.stage_results is None:
            self.stage_results = {}


class MultiStageVLLMManager:
    """Manages multiple vLLM instances for different models."""

    def __init__(self, gpu_id: int = 0):
        self.gpu_id = gpu_id
        self.models: Dict[str, Any] = {}  # model_name -> LLM instance
        self.processors: Dict[str, Any] = {}  # model_name -> processor
        self.tokenizers: Dict[str, Any] = {}  # model_name -> tokenizer
        self.sampling_params: Dict[str, Any] = {}  # stage_name -> SamplingParams

    @staticmethod
    def _filter_engine_args(params: Dict[str, Any], engine_args_cls: Any) -> Dict[str, Any]:
        """Filter vLLM init kwargs to those supported by the installed EngineArgs."""
        signature = inspect.signature(engine_args_cls)
        supported_params = set(signature.parameters)
        filtered = params.copy()

        disable_mm_cache = filtered.pop("disable_mm_preprocessor_cache", None)
        if (
            disable_mm_cache is True
            and "disable_mm_preprocessor_cache" not in supported_params
            and "mm_processor_cache_gb" in supported_params
            and "mm_processor_cache_gb" not in filtered
        ):
            filtered["mm_processor_cache_gb"] = 0
            logger.info(
                "Mapped disable_mm_preprocessor_cache=True to mm_processor_cache_gb=0 "
                "for this vLLM version"
            )
        elif "disable_mm_preprocessor_cache" in supported_params and disable_mm_cache is not None:
            filtered["disable_mm_preprocessor_cache"] = disable_mm_cache

        unsupported = sorted(key for key in filtered if key not in supported_params)
        if unsupported:
            logger.warning(
                "Dropping unsupported vLLM initialization parameter(s): %s",
                ", ".join(unsupported),
            )
            for key in unsupported:
                filtered.pop(key, None)

        return filtered

    def load_model(self, model_name: str, stage: ProcessingStage, base_config: Dict[str, Any]):
        """Load a model if not already loaded."""
        if model_name in self.models:
            logger.info(f"Model {model_name} already loaded, reusing instance")
            return

        from transformers import AutoProcessor, AutoTokenizer
        from vllm import LLM
        from vllm.engine.arg_utils import EngineArgs

        logger.info(f"Loading model {model_name} for stage {stage.name}")

        # Build model-specific config
        model_config = base_config.copy()
        model_config["model"] = model_name

        # Apply stage-specific overrides
        if stage.tensor_parallel_size is not None:
            model_config["tensor_parallel_size"] = stage.tensor_parallel_size
        if stage.max_model_len is not None:
            model_config["max_model_len"] = stage.max_model_len
        if stage.dtype is not None:
            model_config["dtype"] = stage.dtype
        if stage.gpu_memory_utilization is not None:
            model_config["gpu_memory_utilization"] = stage.gpu_memory_utilization

        vllm_params = VLLMConfigManager().get_vllm_init_params(model_config)
        if model_config.get("input_mode") == "chat":
            # LLM.chat owns both tokenization and model-specific image processing.
            self.tokenizers[model_name] = self.processors[model_name] = None
        else:
            kwargs = {"trust_remote_code": vllm_params["trust_remote_code"]}
            if "revision" in vllm_params:
                kwargs["revision"] = vllm_params["revision"]
            self.tokenizers[model_name] = AutoTokenizer.from_pretrained(model_name, **kwargs)
            self.processors[model_name] = AutoProcessor.from_pretrained(model_name, **kwargs)

        self.models[model_name] = LLM(**self._filter_engine_args(vllm_params, EngineArgs))
        logger.info(f"Model {model_name} loaded successfully")

    def create_sampling_params(
        self, stage: ProcessingStage, base_sampling: Dict[str, Any], retry: bool = False
    ):
        """Create sampling params for a stage."""
        sampling_config = base_sampling.copy()
        if stage.sampling:
            sampling_config.update(stage.sampling)
        if retry and stage.retry_sampling:
            sampling_config.update(stage.retry_sampling)
        response_format = stage.response_format
        if retry and stage.retry_response_format is not None:
            response_format = stage.retry_response_format
        params = create_native_sampling_params(sampling_config, response_format)
        if not retry:
            self.sampling_params[stage.name] = params
        return params

    def get_model_for_stage(self, stage_name: str, model_name: str) -> Tuple[Any, Any, Any, Any]:
        """Get model components for a stage."""
        if model_name not in self.models:
            raise KeyError(
                f"Model '{model_name}' not found in loaded models. Available models: {list(self.models.keys())}"
            )
        if model_name not in self.processors:
            raise KeyError(f"Processor for model '{model_name}' not found")
        if model_name not in self.tokenizers:
            raise KeyError(f"Tokenizer for model '{model_name}' not found")
        if stage_name not in self.sampling_params:
            raise KeyError(
                f"Sampling params for stage '{stage_name}' not found. Available stages: {list(self.sampling_params.keys())}"
            )

        return (
            self.models[model_name],
            self.processors[model_name],
            self.tokenizers[model_name],
            self.sampling_params[stage_name],
        )

    def cleanup(self):
        """Clean up all loaded models."""
        for model_name in list(self.models.keys()):
            del self.models[model_name]
            del self.processors[model_name]
            del self.tokenizers[model_name]
        self.sampling_params.clear()

        import gc

        gc.collect()


class CaptionWorker(BaseWorker):
    """Worker that processes work units for image captioning using multi-stage vLLM."""

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        # Only a local worker config can select a filesystem destination.
        self.rejection_log = Path(config["rejection_log"]) if config.get("rejection_log") else None
        self.output_processing_overrides = dict(config.get("output_processing", {}))
        # Local overrides may inherit validation from the orchestrator. Check
        # their types now and validate the merged policy when stages arrive.
        OutputPolicy.from_config(self.output_processing_overrides, partial=True)

        # Processor configuration
        self.processor_type = None
        self.processor: Optional[
            Union[
                WebDatasetWorkerProcessor,
                HuggingFaceDatasetWorkerProcessor,
                LocalFilesystemWorkerProcessor,
            ]
        ] = None
        self.dataset_path: Optional[str] = None

        # vLLM configuration
        self.vllm_config = None
        self.stages: List[ProcessingStage] = []
        self.stage_order: List[str] = []
        self.vllm_config_manager = VLLMConfigManager()
        self.model_manager = None

        # Mock mode flag
        self.mock_mode = False

        # GPU selection
        self.gpu_id = config.get("gpu_id", 0)
        self.hf_token = get_token()

        # Image processor
        batch_image_processing = config.get("batch_image_processing", True)
        logger.info(f"Using batch processing: {batch_image_processing}")
        self.image_processor = ImageProcessor() if batch_image_processing else None

        # Work processing
        self.work_lock = Lock()
        self.assigned_units = deque()
        self.current_unit: Optional[WorkUnit] = None

        # Single result queue for sending back to orchestrator
        self.result_queue = Queue()

        # Processing control
        self.should_stop_processing = Event()

        # When finished behavior
        when_finished_str = config.get("when_finished", "stay_connected")
        self.when_finished = WhenFinished(when_finished_str)
        self.post_exec_hook = config.get("post_exec_hook")

        # Track consecutive no work responses to detect completion
        self.consecutive_no_work = 0
        self.no_work_threshold = 3  # Consider work complete after 3 consecutive no_work responses

    def _init_metrics(self):
        """Initialize worker metrics."""
        self.items_processed = 0
        self.items_failed = 0
        self.units_completed = 0

    def _get_auth_data(self) -> Dict[str, Any]:
        """Get authentication data."""
        return {"token": self.token, "name": self.name}

    def _get_current_unit_id(self) -> Optional[str]:
        """Get the current unit ID."""
        return self.current_unit.unit_id if self.current_unit else None

    async def _pre_start(self):
        """Initialize before starting connection loop."""
        # Wait for initial connection to get config
        logger.info("Connecting to orchestrator for configuration...")

        config_received = False
        while not config_received and self.running:
            try:
                await self._initial_connect_for_config()
                config_received = True
            except Exception as e:
                logger.error(f"Failed to get config: {e}")
                await asyncio.sleep(5)

        # Check for mock mode
        self.mock_mode = self.vllm_config.get("mock_results", False) if self.vllm_config else False

        if self.mock_mode:
            logger.info("🎭 MOCK MODE ENABLED - No vLLM models will be loaded")
        else:
            # Initialize vLLM once we have config
            if self.vllm_config:
                self._setup_vllm()

        # Start processing thread
        Thread(target=self._processing_thread, daemon=True).start()

    async def _initial_connect_for_config(self):
        """Connect initially just to get configuration."""
        logger.info(f"Connecting to {self.server_url}")
        async with websockets.connect(
            self.server_url,
            ssl=self.ssl_context,
            ping_interval=20,
            ping_timeout=60,
            close_timeout=10,
        ) as websocket:
            await websocket.send(json.dumps(self._get_auth_data()))

            welcome = await websocket.recv()
            welcome_data = json.loads(welcome)

            if "error" in welcome_data:
                raise RuntimeError(f"Authentication failed: {welcome_data['error']}")

            # ``inference`` is the backend-neutral spelling. Keep accepting
            # ``vllm`` so existing orchestrators and worker configs continue
            # to work unchanged.
            processor_config = welcome_data.get("processor_config", {})
            self.vllm_config = processor_config.get("inference") or processor_config.get("vllm", {})

            if not self.vllm_config:
                raise RuntimeError("No inference configuration received from orchestrator")

            # Parse stages
            self.stages = self._parse_stages_config(self.vllm_config)
            self.stage_order = self._topological_sort_stages(self.stages)

            logger.info(f"Configured {len(self.stages)} processing stages: {self.stage_order}")

    async def _handle_welcome(self, welcome_data: Dict[str, Any]):
        """Handle welcome message from orchestrator."""
        with self.work_lock:
            self.assigned_units.clear()
            self.current_unit = None

        self._clear_queue(self.result_queue)

        # Reset counters
        self.items_processed = 0
        self.items_failed = 0
        self.units_completed = 0

        # Setup processor
        self.processor_type = welcome_data.get("processor_type", None)
        assert self.processor_type is not None, "Processor type not found in welcome data"
        logger.info(f"Creating {self.processor_type} processor")
        processor_config = ProcessorConfig(
            processor_type=self.processor_type, config=welcome_data.get("processor_config", {})
        )

        if self.processor_type == "webdataset":
            self.processor = WebDatasetWorkerProcessor()
        elif self.processor_type == "huggingface_datasets":
            self.processor = HuggingFaceDatasetWorkerProcessor()
        elif self.processor_type == "local_filesystem":
            self.processor = LocalFilesystemWorkerProcessor()
        else:
            raise ValueError(f"Unknown processor type: {self.processor_type}")
        self.processor.gpu_id = self.gpu_id
        self.processor.initialize(processor_config)
        self.dataset_path = self.processor.dataset_path
        self.units_per_request = processor_config.config.get("chunks_per_request", 1)

        # Update inference config if provided. ``vllm`` remains the legacy key.
        received_config = welcome_data.get("processor_config", {})
        new_vllm_config = received_config.get("inference") or received_config.get("vllm")
        if new_vllm_config and new_vllm_config != self.vllm_config:
            logger.info("Received updated vLLM configuration")
            self._handle_vllm_config_update(new_vllm_config)

        # Clear stop signal
        self.should_stop_processing.clear()

        # Request initial work
        if self.websocket:
            await self.websocket.send(json.dumps({"type": "get_work_units", "count": 2}))

    async def _handle_message(self, data: Dict[str, Any]):
        """Handle message from orchestrator."""
        msg_type = data.get("type")

        if msg_type == "work_assignment":
            assignment = WorkAssignment.from_dict(data["assignment"])
            with self.work_lock:
                for unit in assignment.units:
                    self.assigned_units.append(unit)
            logger.info(f"Received {len(assignment.units)} work units")

            # Reset no work counter since we got work
            self.consecutive_no_work = 0

        elif msg_type == "no_work":
            logger.info("No work available")
            self.consecutive_no_work += 1

            # Check if all work appears to be complete
            if self.consecutive_no_work >= self.no_work_threshold:
                logger.info(
                    f"Received {self.consecutive_no_work} consecutive 'no work' responses, "
                    "assuming all captions are complete"
                )
                await self._handle_work_completion()
                return

            await asyncio.sleep(10)

            if self.websocket and self.connected.is_set():
                await self.websocket.send(json.dumps({"type": "get_work_units", "count": 2}))

    async def _handle_work_completion(self):
        """Handle when all captions are complete based on when_finished setting."""
        logger.info(f"Handling work completion with action: {self.when_finished}")

        if self.when_finished == WhenFinished.STAY_CONNECTED:
            logger.info("Staying connected and continuing to poll for work")
            return

        elif self.when_finished == WhenFinished.SHUTDOWN:
            logger.info("All captions complete, shutting down worker")
            await self._shutdown_worker()

        elif self.when_finished == WhenFinished.POST_EXEC_HOOK:
            if not self.post_exec_hook:
                logger.error("post_exec_hook action specified but no hook path provided")
                return

            logger.info(f"All captions complete, executing hook: {self.post_exec_hook}")
            await self._execute_post_hook()

    async def _shutdown_worker(self):
        """Clean up and shut down the worker."""
        logger.info("Shutting down worker...")

        # Stop processing
        self.should_stop_processing.set()

        # Set running to False to exit the main loop
        self.running = False

        # Disconnect gracefully
        if self.websocket:
            try:
                await self.websocket.close()
            except Exception as e:
                logger.warning(f"Error closing websocket: {e}")

    async def _execute_post_hook(self):
        """Execute the post-execution hook."""
        import os
        from pathlib import Path

        hook_path = Path(self.post_exec_hook)

        if not hook_path.exists():
            logger.error(f"Post-exec hook not found: {hook_path}")
            return

        if not os.access(hook_path, os.X_OK):
            logger.error(f"Post-exec hook is not executable: {hook_path}")
            return

        try:
            logger.info(f"Executing post-exec hook: {hook_path}")

            # Execute the hook
            process = await asyncio.create_subprocess_exec(
                str(hook_path), stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
            )

            stdout, stderr = await process.communicate()

            if process.returncode == 0:
                logger.info("Post-exec hook completed successfully")
                if stdout:
                    logger.info(f"Hook output: {stdout.decode()}")
            else:
                logger.error(f"Post-exec hook failed with return code {process.returncode}")
                if stderr:
                    logger.error(f"Hook error: {stderr.decode()}")

        except Exception as e:
            logger.error(f"Error executing post-exec hook: {e}")

        finally:
            # Shut down after executing hook
            await self._shutdown_worker()

    def _parse_stages_config(self, vllm_config: Dict[str, Any]) -> List[ProcessingStage]:
        """Parse stages configuration from vLLM config."""
        if vllm_config.get("input_mode", "legacy") not in ("legacy", "chat"):
            raise ValueError("input_mode must be legacy or chat")
        if not isinstance(vllm_config.get("chat_template_kwargs", {}), dict):
            raise ValueError("chat_template_kwargs must be a mapping")
        stages_config = vllm_config.get("stages", [])
        default_retry_sampling = vllm_config.get("retry_sampling")
        if default_retry_sampling is not None and not isinstance(default_retry_sampling, dict):
            raise ValueError("retry_sampling must be a mapping")

        def output_options(stage_config: Dict[str, Any]) -> Dict[str, Any]:
            options = dict(vllm_config.get("output_processing", {}))
            if "refusal_markers" in vllm_config:
                options.setdefault("refusal_markers", vllm_config["refusal_markers"])
            options.update(stage_config.get("output_processing", {}))
            OutputPolicy.from_config({**options, **self.output_processing_overrides})
            result = {
                "output_processing": options,
                "response_format": stage_config.get(
                    "response_format", vllm_config.get("response_format")
                ),
                "retry_response_format": stage_config.get(
                    "retry_response_format", vllm_config.get("retry_response_format")
                ),
            }
            validate_response_format(result["response_format"])
            validate_response_format(result["retry_response_format"])
            return result

        if not stages_config:
            # Backward compatibility
            return [
                ProcessingStage(
                    name="default",
                    model=vllm_config.get("model", "Qwen/Qwen2.5-VL-3B-Instruct"),
                    prompts=vllm_config.get("inference_prompts", ["describe this image"]),
                    output_field="captions",
                    requires=[],
                    retry_prompt=vllm_config.get("retry_prompt"),
                    retry_without_image=bool(vllm_config.get("retry_without_image", False)),
                    retry_sampling=(
                        dict(default_retry_sampling) if default_retry_sampling is not None else None
                    ),
                    **output_options({}),
                )
            ]

        # Parse stages
        stages = []
        for stage_cfg in stages_config:
            retry_sampling = stage_cfg.get("retry_sampling", default_retry_sampling)
            if retry_sampling is not None and not isinstance(retry_sampling, dict):
                raise ValueError(f"Stage '{stage_cfg['name']}' retry_sampling must be a mapping")
            stage = ProcessingStage(
                name=stage_cfg["name"],
                model=stage_cfg.get("model", vllm_config.get("model")),
                prompts=stage_cfg.get("prompts", []),
                output_field=stage_cfg.get("output_field", "captions"),
                requires=stage_cfg.get("requires", []),
                sampling=stage_cfg.get("sampling"),
                tensor_parallel_size=stage_cfg.get("tensor_parallel_size"),
                max_model_len=stage_cfg.get("max_model_len"),
                dtype=stage_cfg.get("dtype"),
                gpu_memory_utilization=stage_cfg.get("gpu_memory_utilization"),
                retry_prompt=stage_cfg.get("retry_prompt", vllm_config.get("retry_prompt")),
                retry_without_image=bool(
                    stage_cfg.get(
                        "retry_without_image",
                        vllm_config.get("retry_without_image", False),
                    )
                ),
                retry_sampling=dict(retry_sampling) if retry_sampling is not None else None,
                **output_options(stage_cfg),
            )
            stages.append(stage)

        return stages

    def _topological_sort_stages(self, stages: List[ProcessingStage]) -> List[str]:
        """Sort stages by dependencies."""
        graph = defaultdict(list)
        in_degree = defaultdict(int)
        stage_map = {s.name: s for s in stages}

        for stage in stages:
            in_degree[stage.name] = len(stage.requires)
            for dep in stage.requires:
                if dep not in stage_map:
                    raise ValueError(f"Stage '{stage.name}' requires missing dependency '{dep}'")
                graph[dep].append(stage.name)

        queue = deque([name for name, degree in in_degree.items() if degree == 0])
        result = []

        while queue:
            current = queue.popleft()
            result.append(current)

            for neighbor in graph[current]:
                in_degree[neighbor] -= 1
                if in_degree[neighbor] == 0:
                    queue.append(neighbor)

        if len(result) != len(stages):
            raise ValueError("Circular dependency detected in stages")

        return result

    def _setup_vllm(self):
        """Initialize multi-stage vLLM components."""
        if not self.vllm_config:
            raise RuntimeError("vLLM config not received")

        os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
        # Only the worker may opt into exposing multiple devices.
        devices = self.config.get("gpu_ids")
        if devices is None:
            devices = [self.gpu_id]
        elif (
            not isinstance(devices, list)
            or not devices
            or any(type(i) is not int or i < 0 for i in devices)
            or len(set(devices)) != len(devices)
        ):
            raise ValueError("worker.gpu_ids must be a nonempty list of distinct GPU indices")
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, devices))

        # Initialize model manager
        self.model_manager = MultiStageVLLMManager(self.gpu_id)

        # Get base config for models
        logger.info(f"vLLM config: {self.vllm_config}")
        base_config = self.vllm_config.copy()

        base_sampling = self.vllm_config.get("sampling", {})

        # Load models for all stages
        unique_models = set()
        for stage in self.stages:
            unique_models.add(stage.model)

        logger.info(f"Loading {len(unique_models)} unique models for {len(self.stages)} stages")

        for stage in self.stages:
            self.model_manager.load_model(stage.model, stage, base_config)
            self.model_manager.create_sampling_params(stage, base_sampling)

        logger.info("Multi-stage vLLM initialization complete")

    def _handle_vllm_config_update(self, new_config: Dict[str, Any]) -> bool:
        """Handle vLLM configuration updates."""
        if not new_config:
            return True

        # Check if mock mode changed
        old_mock_mode = self.mock_mode
        new_mock_mode = new_config.get("mock_results", False)

        if old_mock_mode != new_mock_mode:
            logger.info(f"Mock mode changed from {old_mock_mode} to {new_mock_mode}")

        # Parse new stages
        new_stages = self._parse_stages_config(new_config)
        new_order = self._topological_sort_stages(new_stages)

        # Check if stages changed significantly
        stages_changed = len(new_stages) != len(
            self.stages
        ) or self.vllm_config_manager.should_reload_vllm(self.vllm_config, new_config)
        if not stages_changed:
            for old, new in zip(self.stages, new_stages, strict=False):
                if (
                    old.name != new.name
                    or old.model != new.model
                    or old.tensor_parallel_size != new.tensor_parallel_size
                    or old.max_model_len != new.max_model_len
                    or old.dtype != new.dtype
                    or old.gpu_memory_utilization != new.gpu_memory_utilization
                ):
                    stages_changed = True
                    break

        if stages_changed or old_mock_mode != new_mock_mode:
            logger.info("Configuration changed significantly")

            old_config = self.vllm_config
            old_stages, old_order = self.stages, self.stage_order
            self.mock_mode = new_mock_mode
            self.vllm_config = new_config
            self.stages = new_stages
            self.stage_order = new_order

            if not self.mock_mode:
                try:
                    if self.model_manager:
                        self.model_manager.cleanup()
                    self._setup_vllm()
                    return True
                except Exception as e:
                    logger.error(f"Failed to reload vLLM: {e}")
                    # Restore previous state
                    self.mock_mode = old_mock_mode
                    self.vllm_config = old_config
                    self.stages, self.stage_order = old_stages, old_order
                    # Attempt to restore previous models
                    try:
                        self._setup_vllm()
                    except Exception as restore_error:
                        logger.error(f"Failed to restore previous vLLM state: {restore_error}")
                        # Clean up broken state
                        if self.model_manager:
                            self.model_manager.cleanup()
                            self.model_manager = None
                    return False
            else:
                # Clean up models if switching to mock mode
                if self.model_manager:
                    self.model_manager.cleanup()
                    self.model_manager = None
                return True
        else:
            # Just update sampling params
            if not self.mock_mode:
                logger.info("Updating sampling parameters without model reload")
                base_sampling = new_config.get("sampling", {})
                for stage in new_stages:
                    self.model_manager.create_sampling_params(stage, base_sampling)
            self.vllm_config = new_config
            self.stages = new_stages
            self.stage_order = new_order
            return True

    def _processing_thread(self):
        """Main processing thread that handles work units."""
        logger.info("Starting processing thread")

        while self.running:
            if self.should_stop_processing.is_set():
                time.sleep(1)
                continue

            if not self.connected.is_set():
                time.sleep(1)
                continue

            # Get next unit
            with self.work_lock:
                if not self.current_unit and self.assigned_units:
                    self.current_unit = self.assigned_units.popleft()
                    logger.info(f"Starting unit {self._get_current_unit_id()}")

            if not self.current_unit:
                time.sleep(1)
                continue

            try:
                self._process_work_unit(self.current_unit)

                if self.connected.is_set() and not self.should_stop_processing.is_set():
                    logger.info(f"Completed unit {self._get_current_unit_id()}")
                    self.units_completed += 1

                    # Request more work if needed
                    with self.work_lock:
                        queue_size = len(self.assigned_units)

                    if queue_size < self.units_per_request and self.websocket and self.main_loop:
                        try:
                            asyncio.run_coroutine_threadsafe(
                                self.websocket.send(
                                    json.dumps(
                                        {"type": "get_work_units", "count": self.units_per_request}
                                    )
                                ),
                                self.main_loop,
                            ).result(timeout=5)
                        except Exception as e:
                            logger.warning(f"Could not request more work: {e}")

                with self.work_lock:
                    self.current_unit = None

            except Exception as e:
                logger.error(f"Error processing unit: {e}", exc_info=True)
                with self.work_lock:
                    self.current_unit = None

    def _process_work_unit(self, unit: WorkUnit):
        """Process a single work unit with batching."""
        if not self.processor:
            logger.error("Processor not initialized")
            return

        batch = []
        batch_size = self.vllm_config.get("batch_size", 8)
        context = {}
        self.items_processed = 0
        self.items_failed = 0
        # Collect items for batching
        for item_data in self.processor.process_unit(unit, context):
            if self.should_stop_processing.is_set() or not self.connected.is_set():
                break

            try:
                # Create processing item
                logger.debug(f"Processing item data: {item_data}")
                item = ProcessingItem(
                    unit_id=unit.unit_id,
                    chunk_id=unit.chunk_id,
                    job_id=item_data["job_id"],
                    item_key=item_data["item_key"],
                    item_index=item_data["item_index"],
                    image=item_data.get("image", None),
                    image_data=item_data.get("image_data", b""),
                    metadata=item_data.get("metadata", {}),
                )
                if "_processed_indices" in item_data:
                    context["_processed_indices"] = item_data.pop("_processed_indices", [])

                batch.append(item)

                # Process batch when it reaches size
                if len(batch) >= batch_size:
                    self._process_batch(batch)
                    batch = []

            except Exception as e:
                if self.should_stop_processing.is_set():
                    break
                logger.error(f"Error processing item {item_data.get('item_key')}: {e}")
                self.items_failed += 1

        # Process remaining items in batch
        if batch and not self.should_stop_processing.is_set():
            self._process_batch(batch)

        # Notify orchestrator about unit completion or failure
        # Check if the number of processed items matches the expected count for the unit.
        # The context dictionary holds the count of items yielded by the processor.
        total_items_in_unit = unit.unit_size

        if not self.should_stop_processing.is_set() and self.connected.is_set():
            if self.items_failed == 0 and self.items_processed >= total_items_in_unit:
                # Unit completed successfully
                if self.websocket:
                    try:
                        self.result_queue.put(
                            {"control": {"type": "work_complete", "unit_id": unit.unit_id}}
                        )
                        logger.info(
                            f"Unit {unit.unit_id} fully processed "
                            f"({self.items_processed}/{total_items_in_unit}); completion queued."
                        )
                    except Exception as e:
                        logger.warning(
                            f"Could not notify work complete for unit {unit.unit_id}: {e}"
                        )
            else:
                # Unit failed or was incomplete
                if self.items_failed > 0:
                    error_msg = (
                        f"Processing failed for {self.items_failed} out of "
                        f"{total_items_in_unit} items"
                    )
                    logger.error(f"Unit {unit.unit_id} failed: {error_msg}")
                else:
                    error_msg = (
                        f"Processing incomplete: {self.items_processed}/"
                        f"{total_items_in_unit} items processed"
                    )
                    logger.warning(f"Unit {unit.unit_id} incomplete: {error_msg}")

                if self.websocket:
                    try:
                        self.result_queue.put(
                            {
                                "control": {
                                    "type": "work_failed",
                                    "unit_id": unit.unit_id,
                                    "error": error_msg,
                                }
                            }
                        )
                        logger.info(f"Unit {unit.unit_id} failure reported to orchestrator")
                    except Exception as e:
                        logger.warning(f"Could not notify work failed for unit {unit.unit_id}: {e}")
        else:
            logger.info(f"Unit {unit.unit_id} processing stopped due to disconnect or shutdown")

    def _process_batch(self, batch: List[ProcessingItem]):
        """Process a batch of items through all stages."""
        if not batch:
            return

        logger.debug(f"Processing batch of {len(batch)} images")
        start_time = time.time()

        try:
            # Process batch through all stages
            if self.mock_mode:
                results = self._process_batch_mock(batch)
            else:
                results = self._process_batch_multi_stage(batch)

            # Calculate processing time
            if results:
                processing_time_per_item = (time.time() - start_time) * 1000 / len(batch)

                for item, result_outputs in results:
                    self.result_queue.put(
                        {
                            "item": item,
                            "outputs": result_outputs,
                            "processing_time_ms": processing_time_per_item,
                        }
                    )

            logger.debug(f"Batch processing complete: {len(results)} successful")

        except Exception as e:
            logger.error(f"Batch processing error: {e}", exc_info=True)

            # Mark all items in batch as failed
            self.items_failed += len(batch)

            # Send error results for each item in the batch
            for item in batch:
                self.result_queue.put(
                    {
                        "item": item,
                        "outputs": {},
                        "processing_time_ms": 0.0,
                        "error": f"Batch processing failed: {str(e)}",
                    }
                )

    def _process_batch_mock(self, batch: List[ProcessingItem]) -> List[Tuple[ProcessingItem, Dict]]:
        """Process a batch in mock mode - return dummy captions."""
        results = []

        # Simulate some processing time
        time.sleep(0.1)

        for item in batch:
            # Generate mock outputs for each stage
            for stage_name in self.stage_order:
                stage = next(s for s in self.stages if s.name == stage_name)

                # Create mock outputs based on stage prompts
                stage_outputs = []
                for i, _prompt in enumerate(stage.prompts):
                    mock_output = (
                        f"Mock {stage_name} output {i + 1} for job {item.job_id} - {item.item_key}"
                    )
                    stage_outputs.append(mock_output)

                # Store stage result
                stage_result = StageResult(
                    stage_name=stage_name,
                    output_field=stage.output_field,
                    outputs=stage_outputs,
                )
                item.stage_results[stage_name] = stage_result

            # Aggregate outputs by field
            outputs_by_field = defaultdict(list)
            for stage_result in item.stage_results.values():
                outputs_by_field[stage_result.output_field].extend(stage_result.outputs)

            results.append((item, dict(outputs_by_field)))
            self.items_processed += 1

            if self.items_processed % 10 == 0:
                logger.info(f"🎭 Mock mode: Processed {self.items_processed} items")

        return results

    def _validate_and_split_batch(
        self,
        batch: List[ProcessingItem],
        stage: ProcessingStage,
        processor,
        tokenizer,
        sampling_params,
        max_length: int = 16384,
    ) -> Tuple[List[ProcessingItem], List[ProcessingItem]]:
        """Validate batch items and split into processable and too-long items."""
        logger.debug(
            f"Validating batch of size {len(batch)} for stage '{stage.name}' "
            f"with max_length {max_length}"
        )
        processable = []
        too_long = []

        for item in batch:
            try:
                # Create a test prompt for this item
                converted_img = ImageProcessor.prepare_for_inference(item)
                template_manager = PromptTemplateManager(
                    stage.prompts[:1]
                )  # Test with first prompt

                # Build context
                context = stage_context(item)
                logger.debug(f"Validation context for {item.item_key}: {context}")

                # Format test prompt
                formatted_prompts = template_manager.format_all(context)
                if not formatted_prompts:
                    logger.warning(
                        f"Could not format prompt for {item.item_key}, marking as too long."
                    )
                    too_long.append(item)
                    continue

                logger.debug(
                    f"Formatted validation prompt for {item.item_key}: {formatted_prompts[0]}"
                )

                # Build actual vLLM input to test
                test_req = self._build_vllm_input(
                    converted_img, formatted_prompts[0], processor, tokenizer
                )

                # Use processor to get actual token count
                if "prompt_token_ids" in test_req:
                    prompt_length = len(test_req["prompt_token_ids"])
                else:
                    # Fallback to tokenizer
                    prompt_length = len(tokenizer.encode(test_req.get("prompt", "")))

                # Check individual prompt length (prompts are processed one by one)
                # Use a small safety buffer to account for token estimation variations
                safety_buffer = 50
                if prompt_length < max_length - safety_buffer:
                    processable.append(item)
                    logger.debug(
                        f"Item {item.item_key} validated: {prompt_length} tokens per prompt"
                    )
                else:
                    too_long.append(item)
                    logger.warning(
                        f"Item {item.item_key} too long: {prompt_length} tokens "
                        f"vs max {max_length - safety_buffer} (with safety buffer)"
                    )

            except Exception as e:
                logger.error(f"Error validating item {item.item_key}: {e}", exc_info=True)
                too_long.append(item)

        logger.debug(
            f"Validation complete: {len(processable)} processable, {len(too_long)} too long."
        )
        return processable, too_long

    def _resize_image_for_tokens(
        self, item: ProcessingItem, target_ratio: float = 0.7
    ) -> ProcessingItem:
        """Resize image to reduce token count."""
        if not item.image:
            return item

        # Calculate new size
        new_width = int(item.image.width * target_ratio)
        new_height = int(item.image.height * target_ratio)

        # Resize image
        resized_image = ImageProcessor.resize_images([item.image], [(new_width, new_height)])[0]

        # Create new item with resized image
        new_item = ProcessingItem(
            unit_id=item.unit_id,
            job_id=item.job_id,
            chunk_id=item.chunk_id,
            item_key=item.item_key,
            item_index=item.item_index,
            image=resized_image,
            image_data=item.image_data,  # Keep original data for metadata
            metadata={**item.metadata, "_resized": True, "_resize_ratio": target_ratio},
            stage_results=item.stage_results.copy(),
        )

        return new_item

    def _output_policy(self, stage: Optional[ProcessingStage] = None) -> OutputPolicy:
        config = self.vllm_config or {}
        options = dict(config.get("output_processing", {}))
        if "refusal_markers" in config:
            options.setdefault("refusal_markers", config["refusal_markers"])
        if stage and stage.output_processing:
            options.update(stage.output_processing)
        options.update(self.output_processing_overrides)
        return OutputPolicy.from_config(options)

    @property
    def refusal_markers(self):
        return self._output_policy().refusal_markers

    def _is_refusal_text(self, text: str) -> bool:
        return self._output_policy().is_refusal(text)

    def _validated_output(self, text: str) -> Optional[str]:
        return self._output_policy().process(text)

    def _process_batch_multi_stage(
        self, batch: List[ProcessingItem]
    ) -> List[Tuple[ProcessingItem, Dict]]:
        """Use the shared caption pipeline with this worker's generation backend."""
        rejections = [] if self.rejection_log else None
        try:
            results, failed = run_caption_pipeline(
                self, batch, self.stages, self.stage_order, rejections=rejections
            )
        finally:
            self._finish_caption_batch()
        if rejections:
            self._record_rejections(rejections, {item.job_id for item, _ in results})
        self.items_failed += failed
        self.items_processed += len(results)
        return results

    def _record_rejections(self, records: List[Rejection], accepted: set[str]) -> None:
        """Append per-attempt reasons after the final stage outcome is known."""
        if self.rejection_log is None:
            return
        try:
            self.rejection_log.parent.mkdir(parents=True, exist_ok=True)
            with self.rejection_log.open("a", encoding="utf-8") as log:
                for record in records:
                    row = asdict(record)
                    row["item_accepted"] = record.job_id in accepted
                    log.write(json.dumps(row) + "\n")
        except OSError:
            # A local diagnostics failure must not discard successful generations.
            logger.exception("Failed to write caption rejection log")

    def _finish_caption_batch(self) -> None:
        """Release any backend-local request buffers after success or failure."""

    def _prepare_stage_batch(self, batch: list, stage: ProcessingStage) -> list:
        """Preserve native token validation and image resize recovery."""
        if self.model_manager is None:
            logger.error("Model manager not initialized")
            return []
        try:
            _, processor, tokenizer, sampling = self.model_manager.get_model_for_stage(
                stage.name, stage.model
            )
        except KeyError as error:
            logger.error("Model not found during batch processing: %s", error)
            return []
        if self.vllm_config.get("input_mode") == "chat":
            # The legacy token estimate requires a separate Qwen processor.
            # Chat requests are validated by vLLM after it applies the template.
            return batch
        max_length = stage.max_model_len or self.vllm_config.get("max_model_len", 16384)
        processable, too_long = self._validate_and_split_batch(
            batch, stage, processor, tokenizer, sampling, max_length
        )
        for item in too_long:
            for ratio in (0.7, 0.5):
                resized = self._resize_image_for_tokens(item, target_ratio=ratio)
                accepted, _ = self._validate_and_split_batch(
                    [resized], stage, processor, tokenizer, sampling, max_length
                )
                if accepted:
                    processable.extend(accepted)
                    break
            else:
                self.result_queue.put(
                    {
                        "item": item,
                        "outputs": {},
                        "processing_time_ms": 0.0,
                        "error": f"Failed stage {stage.name}: token limit exceeded",
                    }
                )
        return processable

    def _generate_stage(
        self, stage: ProcessingStage, requests: list[StageRequest], retry: bool
    ) -> list:
        """Translate one generation batch into native vLLM inputs."""
        llm, processor, tokenizer, sampling = self.model_manager.get_model_for_stage(
            stage.name, stage.model
        )
        if retry:
            sampling = self.model_manager.create_sampling_params(
                stage, self.vllm_config.get("sampling", {}), retry=True
            )
        images = [
            None
            if retry and stage.retry_without_image
            else ImageProcessor.prepare_for_inference(request.item)
            for request in requests
        ]
        if self.vllm_config.get("input_mode") == "chat":
            conversations = []
            for image, request in zip(images, requests, strict=True):
                content = []
                if image is not None:
                    content.append({"type": "image_pil", "image_pil": image.convert("RGB")})
                content.append({"type": "text", "text": request.prompt})
                conversations.append([{"role": "user", "content": content}])
            outputs = llm.chat(
                conversations,
                sampling_params=sampling,
                chat_template_kwargs=self.vllm_config.get("chat_template_kwargs", {}),
                use_tqdm=False,
            )
        else:
            inputs = [
                self._build_vllm_input(image, request.prompt, processor, tokenizer)
                for image, request in zip(images, requests, strict=True)
            ]
            outputs = llm.generate(inputs, sampling)
        if len(outputs) != len(requests):
            raise RuntimeError("vLLM returned a different number of results than requests")
        return [output.outputs[0].text if output.outputs else "" for output in outputs]

    def _build_vllm_input(self, image: Image.Image, prompt: str, processor, tokenizer) -> Dict:
        """Build vLLM input."""
        if image is None:
            messages = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
            prompt_text = processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            return {"prompt_token_ids": tokenizer(prompt_text, add_special_tokens=False).input_ids}
        try:
            from qwen_vl_utils import process_vision_info

            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image},
                        {"type": "text", "text": prompt},
                    ],
                }
            ]

            prompt_text = processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            image_inputs, _ = process_vision_info(messages)
            prompt_ids = tokenizer(prompt_text, add_special_tokens=False).input_ids

            return {
                "prompt_token_ids": prompt_ids,
                "multi_modal_data": {"image": image_inputs},
            }
        except ImportError:
            return {
                "prompt": f"<|user|>\n<|image_pad|>\n{prompt}<|end|>\n<|assistant|>",
                "multi_modal_data": {"image": [image]},
            }

    def _clean_output(self, text: str) -> str:
        """Clean model output."""
        return self._validated_output(text) or ""

    def _get_heartbeat_data(self) -> Dict[str, Any]:
        """Get heartbeat data."""
        return {
            "type": "heartbeat",
            "processed": self.items_processed,
            "failed": self.items_failed,
            "units_completed": self.units_completed,
            "current_unit": self._get_current_unit_id() if self.current_unit else None,
            "queue_sizes": {
                "results": self.result_queue.qsize(),
            },
            "stages": len(self.stages),
            "models_loaded": len(self.model_manager.models) if self.model_manager else 0,
            "mock_mode": self.mock_mode,
        }

    async def _create_tasks(self) -> list:
        """Create async tasks to run."""
        return [
            asyncio.create_task(self._heartbeat_loop()),
            asyncio.create_task(self._base_message_handler()),
            asyncio.create_task(self._result_sender()),
        ]

    async def _result_sender(self):
        """Send results back to orchestrator."""
        while self.running and self.connected.is_set():
            try:
                # Get result with timeout
                result_data = await asyncio.get_event_loop().run_in_executor(
                    None, self.result_queue.get, True, 1
                )

                if self.websocket and self.connected.is_set():
                    if "control" in result_data:
                        await self.websocket.send(json.dumps(result_data["control"]))
                        continue
                    item = result_data["item"]
                    logger.debug(f"Handling results for item: {item}")
                    outputs = result_data["outputs"]

                    # Create work result
                    work_result = WorkResult(
                        unit_id=item.unit_id,
                        source_id=item.metadata.get("shard_name", "unknown"),
                        chunk_id=item.chunk_id,
                        sample_id=f"{item.item_key}",
                        outputs=outputs,
                        metadata={
                            "item_key": item.item_key,
                            "item_index": item.metadata.get("_item_index"),
                            "image_width": (
                                item.image.width
                                if item.image is not None
                                else item.metadata.get("image_width")
                            ),
                            "image_height": (
                                item.image.height
                                if item.image is not None
                                else item.metadata.get("image_height")
                            ),
                            "image_format": (
                                item.image.format
                                if item.image is not None
                                else item.metadata.get("image_format", "unknown")
                            ),
                            "file_size": len(item.image_data) if item.image_data else 0,
                            **item.metadata,
                        },
                        processing_time_ms=result_data["processing_time_ms"],
                        error=result_data.get("error", None),
                    )

                    # Send result
                    await self.websocket.send(
                        json.dumps(
                            {
                                "type": "submit_results",
                                "unit_id": work_result.unit_id,
                                "job_id": item.job_id,
                                "dataset": self.dataset_path,
                                "sample_id": work_result.sample_id,
                                "source_id": work_result.source_id,
                                "outputs": work_result.outputs,
                                "metadata": work_result.metadata,
                                "processing_time_ms": work_result.processing_time_ms,
                            }
                        )
                    )

                    if self.items_processed % 100 == 0:
                        total_outputs = sum(len(v) for v in outputs.values())
                        logger.info(
                            f"Processed {self.items_processed} items (~{total_outputs} outputs)"
                        )

            except Empty:
                continue
            except Exception as e:
                logger.error(f"Error sending result: {e}", exc_info=True)
                await asyncio.sleep(1)

    async def _on_disconnect(self):
        """Handle disconnection."""
        self.should_stop_processing.set()

        with self.work_lock:
            self.assigned_units.clear()
            self.current_unit = None

        # Clear result queue
        self._clear_queue(self.result_queue)

    def _clear_queue(self, queue: Queue):
        """Clear all items from a queue."""
        try:
            while True:
                queue.get_nowait()
        except Empty:
            pass

    async def _pre_shutdown(self):
        """Cleanup before shutdown."""
        if self.image_processor:
            self.image_processor.shutdown()

        if self.model_manager:
            self.model_manager.cleanup()
