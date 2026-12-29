"""A secondary index can change both membership and order for the same TAR."""

import json
from pathlib import Path
from unittest.mock import Mock

import webshart

from caption_flow.processors.base import ProcessorConfig
from caption_flow.processors.webdataset import (
    WebDatasetOrchestratorProcessor,
    WebDatasetWorkerProcessor,
)


def test_metadata_cache_tracks_the_index_across_workers_and_orchestrator(tmp_path, monkeypatch):
    source = tmp_path / "images"
    source.mkdir()
    (source / "part-0000.tar").write_bytes(b"ab")
    cache = tmp_path / "cache"
    first = tmp_path / "index" / "a"
    second = tmp_path / "index_a"
    for folder, name in [(source, "inline.webp"), (first, "first.webp"), (second, "second.webp")]:
        folder.mkdir(parents=True, exist_ok=True)
        data = {"filesize": 2, "files": {name: {"offset": 0, "length": 1}}}
        (folder / "part-0000.json").write_text(json.dumps(data))

    # Warm the shared cache with one selection before opening the inline index.
    initial = webshart.discover_dataset(str(source), metadata=str(first))
    initial.enable_metadata_cache(location=str(cache / "metadata_cache"))
    assert initial.list_samples_in_shard(0) == ["first.webp"]

    monkeypatch.setattr(
        WebDatasetOrchestratorProcessor, "_create_units_background", lambda self: None
    )
    storage = Mock()
    storage.get_all_processed_job_ids.return_value = []
    locations = {}
    for index, name in [(None, "inline.webp"), (first, "first.webp"), (second, "second.webp")]:
        config = ProcessorConfig(
            "webdataset",
            {
                "dataset": {
                    "dataset_path": str(source),
                    "metadata_path": str(index) if index else None,
                    "split_worker_cache": False,
                },
                "cache_dir": str(cache),
                "storage": {"checkpoint_dir": str(tmp_path / "checkpoints")},
            },
        )
        worker = WebDatasetWorkerProcessor()
        worker.initialize(config)
        orchestrator = WebDatasetOrchestratorProcessor()
        orchestrator.initialize(config, storage)
        try:
            for ds in (worker.dataset, orchestrator.dataset):
                assert ds.list_samples_in_shard(0) == [name]
                location = Path(ds.get_cache_stats()["cache_location"])
                assert locations.setdefault(name, location) == location
        finally:
            orchestrator.cleanup()
    assert len(set(locations.values())) == 3
