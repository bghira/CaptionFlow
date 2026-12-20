"""Florence-2 adapter tests without GPU or downloaded weights."""

from unittest.mock import AsyncMock, MagicMock, Mock, patch

import pytest
from click.testing import CliRunner
from PIL import Image

from caption_flow.cli import main
from caption_flow.workers.caption import ProcessingItem
from caption_flow.workers.florence import FlorenceModel, FlorenceWorker
from caption_flow.workers.pipeline import StageRequest


@pytest.fixture
def worker():
    w = FlorenceWorker(
        {"server": "ws://localhost", "token": "local", "batch_image_processing": False}
    )
    w.vllm_config = {"model": "org/florence", "sampling": {"max_tokens": 42}}
    w.stages = w._parse_stages_config(w.vllm_config)
    w.stage_order = w._topological_sort_stages(w.stages)
    w.device = "cuda:1"
    return w


def test_cli():
    with (
        patch("caption_flow.cli.ConfigManager.find_config", return_value={"vllm": True}),
        patch("caption_flow.workers.florence.FlorenceWorker") as cls,
    ):
        cls.return_value.start = AsyncMock()
        result = CliRunner().invoke(
            main, ["worker", "--server", "ws://localhost", "--token", "local", "--florence2"]
        )
    assert result.exit_code == 0, result.output
    cls.return_value.start.assert_awaited_once()


@patch.dict("sys.modules", {"torch": MagicMock()})
def test_generation_and_reload(worker):
    stage = worker.stages[0]
    assert stage.prompts == ["<MORE_DETAILED_CAPTION>"]
    model, processor = Mock(), Mock()
    worker.model_manager = FlorenceModel(model, processor)
    items = [
        ProcessingItem("u", "j", "c", str(i), i, Image.new("L", (24, 32)), b"", {})
        for i in range(2)
    ]
    processor.return_value.to.return_value = {"inputs": "pixels"}
    processor.batch_decode.return_value = ["one", "two"]
    requests = [StageRequest(item, "<CAPTION>") for item in items]
    assert worker._prepare_stage_batch(items, stage) == items
    assert worker._generate_stage(stage, requests, False) == ["one", "two"]
    assert processor.call_args.kwargs["text"] == ["<CAPTION>", "<CAPTION>"]
    assert all(im.mode == "RGB" for im in processor.call_args.kwargs["images"])
    model.generate.assert_called_once_with(
        inputs="pixels", do_sample=False, num_beams=1, max_new_tokens=42
    )
    assert worker._handle_vllm_config_update(dict(worker.vllm_config, sampling={"max_tokens": 12}))
    worker._generate_stage(worker.stages[0], requests, True)
    assert model.generate.call_args.kwargs["max_new_tokens"] == 12
    worker.model_manager.cleanup()
    assert not worker.model_manager.models


@pytest.mark.parametrize(
    "change",
    [
        {"inference_prompts": ["describe"]},
        {"retry_without_image": True},
        {"sampling": {"max_tokens": -1}},
        {"sampling": {"temperature": 0.3}},
        {"stages": [{}]},
        {"response_format": {"type": "json_object"}},
        {"tensor_parallel_size": 2},
    ],
)
def test_invalid_config(worker, change):
    with pytest.raises(ValueError):
        worker._parse_stages_config({**worker.vllm_config, **change})
