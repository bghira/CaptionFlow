"""Model-owned templates and worker device selection without a GPU."""

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from PIL import Image

from caption_flow.utils.vllm_config import VLLMConfigManager
from caption_flow.workers.caption import CaptionWorker, MultiStageVLLMManager, ProcessingItem
from caption_flow.workers.pipeline import StageRequest


@pytest.fixture
def worker():
    w = CaptionWorker(
        {"server": "ws://localhost", "token": "local", "batch_image_processing": False}
    )
    w.vllm_config = {
        "model": "org/model",
        "input_mode": "chat",
        "chat_template_kwargs": {"enable_thinking": False},
    }
    w.stages = w._parse_stages_config(w.vllm_config)
    w.model_manager = Mock()
    return w


def test_native_request_and_text_retry(worker):
    stage = worker.stages[0]
    stage.retry_without_image = True
    llm = Mock()
    llm.chat.return_value = [SimpleNamespace(outputs=[SimpleNamespace(text="a blue square")])]
    manager = worker.model_manager
    manager.get_model_for_stage.return_value = (llm, None, None, "normal")
    manager.create_sampling_params.return_value = "retry"
    item = ProcessingItem("u", "j", "c", "k", 0, Image.new("L", (24, 32)), b"", {})
    assert worker._prepare_stage_batch([item], stage) == [item]
    request = StageRequest(item, "describe")
    assert worker._generate_stage(stage, [request], False) == ["a blue square"]
    args, kwargs = llm.chat.call_args
    assert kwargs["chat_template_kwargs"] == {"enable_thinking": False}
    assert kwargs["sampling_params"] == "normal"
    content = args[0][0][0]["content"]
    assert [part["type"] for part in content] == ["image_pil", "text"]
    assert content[0]["image_pil"].size == (24, 32)
    assert content[0]["image_pil"].mode == "RGB"
    worker._generate_stage(stage, [request], True)
    assert llm.chat.call_args.args[0] == [
        [{"role": "user", "content": [{"type": "text", "text": "describe"}]}]
    ]
    assert llm.chat.call_args.kwargs["sampling_params"] == "retry"
    llm.chat.return_value = []
    with pytest.raises(RuntimeError, match="number of results"):
        worker._generate_stage(stage, [request], False)


def test_chat_does_not_load_qwen_processor(worker):
    class EngineArgs:
        def __init__(
            self, model, revision, trust_remote_code, max_num_seqs, enable_chunked_prefill
        ):
            pass

    import sys
    from types import ModuleType

    vllm = ModuleType("vllm")
    vllm.LLM = Mock()
    arg_utils = ModuleType("vllm.engine.arg_utils")
    arg_utils.EngineArgs = EngineArgs
    with (
        patch.dict(sys.modules, {"vllm": vllm, "vllm.engine.arg_utils": arg_utils}),
        patch("transformers.AutoProcessor.from_pretrained") as processor,
        patch("transformers.AutoTokenizer.from_pretrained") as tokenizer,
    ):
        manager = MultiStageVLLMManager()
        manager.load_model(
            "org/model",
            worker.stages[0],
            dict(
                worker.vllm_config,
                revision="commit",
                max_num_seqs=16,
                trust_remote_code=False,
                enable_chunked_prefill=False,
                max_num_batched_tokens=4096,
            ),
        )
        vllm.LLM.assert_called_once_with(
            model="org/model",
            revision="commit",
            max_num_seqs=16,
            trust_remote_code=False,
            enable_chunked_prefill=False,
        )
        processor.assert_not_called()
        tokenizer.assert_not_called()
        manager.sampling_params["default"] = "sampling"
        assert manager.get_model_for_stage("default", "org/model")[1:] == (None, None, "sampling")
        manager.cleanup()


def test_worker_owns_visible_devices(worker, monkeypatch):
    import os

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "1")
    worker.vllm_config["gpu_ids"] = [1, 2]
    with patch("caption_flow.workers.caption.MultiStageVLLMManager"):
        worker._setup_vllm()
        assert os.environ["CUDA_VISIBLE_DEVICES"] == "0"
        worker.config["gpu_ids"] = [3, 1]
        worker._setup_vllm()
        assert os.environ["CUDA_VISIBLE_DEVICES"] == "3,1"
        worker.config["gpu_ids"] = [1, 1]
        with pytest.raises(ValueError, match="gpu_ids"):
            worker._setup_vllm()


@pytest.mark.parametrize("change", [{"input_mode": "typo"}, {"chat_template_kwargs": "false"}])
def test_invalid_chat_config(worker, change):
    with pytest.raises(ValueError):
        worker._parse_stages_config(change)


def test_chat_reload():
    m = VLLMConfigManager()
    chat = {"input_mode": "chat", "model": "m"}
    for key, value in [
        ("revision", "abc"),
        ("kv_cache_dtype", "bfloat16"),
        ("input_mode", "legacy"),
        ("max_num_seqs", 5),
        ("trust_remote_code", False),
    ]:
        assert m.should_reload_vllm(chat, {**chat, key: value})
    assert not m.should_reload_vllm(
        chat, {**chat, "chat_template_kwargs": {"enable_thinking": False}}
    )


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("max_num_batched_tokens", 4096),
        ("enable_chunked_prefill", False),
        ("disable_chunked_mm_input", True),
        ("compilation_config", {"mode": 0, "cudagraph_capture_sizes": [1, 4]}),
    ],
)
def test_optional_engine_settings(key, value):
    manager = VLLMConfigManager()
    base = {"model": "org/model", "input_mode": "chat"}
    configured = {**base, key: value}
    assert key not in manager.get_vllm_init_params(base)
    assert key not in manager.get_vllm_init_params({**base, key: None})
    params = manager.get_vllm_init_params(configured)
    assert params[key] == value
    assert manager.should_reload_vllm(base, configured)
    assert manager.should_reload_vllm(configured, base)
    assert not manager.should_reload_vllm(configured, {**configured, "batch_size": 128})
    if key == "compilation_config":
        params[key]["cudagraph_capture_sizes"].append(8)
        assert configured[key]["cudagraph_capture_sizes"] == [1, 4]


def test_cli_gpu_id_overrides_device_list():
    from unittest.mock import AsyncMock

    from click.testing import CliRunner

    from caption_flow.cli import main

    config = {"worker": {"server": "ws://localhost", "token": "local", "gpu_ids": [1, 2]}}
    with (
        patch("caption_flow.cli.ConfigManager.find_config", return_value=config),
        patch("caption_flow.workers.caption.CaptionWorker") as cls,
    ):
        cls.return_value.start = AsyncMock()
        result = CliRunner().invoke(main, ["worker", "--vllm", "--gpu-id", "0"])
    assert result.exit_code == 0, result.output
    assert cls.call_args.args[0]["gpu_id"] == 0
    assert "gpu_ids" not in cls.call_args.args[0]


def test_mixed_precision_vision_override():
    manager = VLLMConfigManager()
    config = {"model": "local", "input_mode": "chat"}
    # Quantization metadata can refer to the pre-conversion module name.
    ignore = ["model.embed_vision.patch_dense", "vision_embedder.patch_dense"]
    override = {"quantization_config": {"quant_method": "compressed-tensors", "ignore": ignore}}
    changed = {**config, "hf_overrides": override}
    assert "hf_overrides" not in manager.get_vllm_init_params(config)
    assert manager.get_vllm_init_params(changed)["hf_overrides"] == override
    # Engine setup can mutate quantization metadata. A reconnect must not reload the model.
    args = manager.get_vllm_init_params(changed)
    args["hf_overrides"]["quantization_config"]["ignore"].clear()
    assert changed["hf_overrides"]["quantization_config"]["ignore"] == [
        "model.embed_vision.patch_dense",
        "vision_embedder.patch_dense",
    ]
    assert manager.should_reload_vllm(config, changed)
    assert manager.should_reload_vllm(changed, config)
    with pytest.raises(ValueError, match="hf_overrides"):
        manager.get_vllm_init_params({**config, "hf_overrides": "invalid"})

    with pytest.raises(ValueError, match="quant_method"):
        manager.get_vllm_init_params(
            {**config, "hf_overrides": {"quantization_config": {"ignore": ignore}}}
        )
