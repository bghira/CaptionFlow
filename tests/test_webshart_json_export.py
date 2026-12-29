"""Regression tests for opt-in object export to existing TAR metadata."""

import json
from unittest.mock import AsyncMock

import pytest
import webshart
from click.testing import CliRunner

from caption_flow.cli import main
from caption_flow.models import ExportError, StorageContents
from caption_flow.storage.exporter import LanceStorageExporter, StorageExporter

OBJ = {"scene": "café", "objects": [{"bbox": [1, 2, 3, 4]}], "score": 0.25}


def contents(*rows):
    return StorageContents(
        rows=list(rows),
        columns=["filename", "structured"],
        output_fields=["structured"],
        total_rows=len(rows),
        metadata={},
    )


@pytest.fixture
def index(tmp_path):
    path = tmp_path / "part-0000.json"
    (tmp_path / "part-0000.tar").touch()
    data = {
        "filesize": 0,
        "custom": {"version": 1},
        "files": {
            "a.webp": {"offset": 0, "length": 0, "captions": ["old", {"other": True}]},
            "b.webp": {"offset": 0, "length": 0, "label": 8},
        },
    }
    path.write_text(json.dumps(data))
    return path


@pytest.mark.parametrize("value", [OBJ, json.dumps(OBJ), [json.dumps(OBJ)]])
def test_native_caption_preserves_metadata_and_round_trips(index, value):
    before = json.loads(index.read_bytes())
    rows = contents(
        {"filename": "a.webp", "structured": value},
        {"filename": "b.webp", "structured": None},
    )
    exporter = StorageExporter(rows)
    kwargs = dict(export_column="structured", json_caption=True)
    assert exporter.to_webshart_metadata(index, **kwargs) == 1
    assert exporter.to_webshart_metadata(index, **kwargs) == 0
    after = json.loads(index.read_bytes())
    assert after["files"]["a.webp"].pop("json_caption") == OBJ
    assert after == before

    dataset = webshart.discover_dataset(str(index.parent))
    entry = webshart.TarDataLoader(dataset, load_file_data=False).load_sample(0, 0)
    assert entry.metadata["json_caption"] == OBJ
    assert entry.captions == before["files"]["a.webp"]["captions"]


@pytest.mark.parametrize(
    "bad", ["plain", "{", [OBJ, OBJ], 42, '{"count":1,"count":2}', '{"n":NaN}', "[]"]
)
def test_invalid_later_row_leaves_shard_unchanged(index, bad):
    before = index.read_bytes()
    rows = contents(
        {"item_key": "a.webp", "structured": OBJ}, {"item_key": "b.webp", "structured": bad}
    )
    with pytest.raises(ExportError):
        StorageExporter(rows).to_webshart_metadata(
            index, export_column="structured", json_caption=True
        )
    assert index.read_bytes() == before


@pytest.mark.parametrize("member", ["other/a.webp", "a.webp", None])
async def test_unknown_member_or_conflict_fails_multi_shard_export(index, member):
    before = index.read_bytes()
    storage = AsyncMock()
    storage.list_shards.return_value = [index.stem]
    storage.get_shard_contents.return_value = contents(
        {"filename": "a.webp", "structured": OBJ},
        {"filename": member, "structured": {"different": 1}},
    )
    exporter = LanceStorageExporter(storage)
    with pytest.raises(ExportError):
        await exporter.export_all_shards(
            "webshart", index.parent, export_column="structured", webshart_json_caption=True
        )
    assert index.read_bytes() == before


def test_cli_requires_webshart():
    result = CliRunner().invoke(main, ["export", "--webshart-json-caption", "--format", "jsonl"])
    assert result.exit_code == 2
    assert "requires --format webshart" in result.output


@pytest.mark.parametrize("single", [True, False])
def test_cli_writes_native_json(index, monkeypatch, single):
    storage = AsyncMock()
    storage.list_shards.return_value = [index.stem]
    storage.get_shard_contents.return_value = contents(
        {"item_key": "b.webp", "structured": [json.dumps(OBJ)]}
    )
    monkeypatch.setattr("caption_flow.cli._validate_export_setup", lambda _: storage)
    monkeypatch.setattr("caption_flow.cli._display_export_stats", lambda _: None)
    args = [
        "export",
        "--format",
        "webshart",
        "--webshart-json-caption",
        "--export-column",
        "structured",
        "--output",
        str(index.parent),
    ]
    if single:
        args.extend(["--shard", index.stem])
    result = CliRunner().invoke(main, args)
    assert result.exit_code == 0, result.output
    assert json.loads(index.read_bytes())["files"]["b.webp"]["json_caption"] == OBJ


def test_existing_caption_conflict_preserves_original_types(index):
    data = json.loads(index.read_bytes())
    data["files"]["a.webp"]["json_caption"] = {"count": 1}
    index.write_text(json.dumps(data))
    rows = contents({"filename": "a.webp", "structured": {"count": True}})
    with pytest.raises(ExportError, match="Conflicting"):
        StorageExporter(rows).to_webshart_metadata(
            index, export_column="structured", json_caption=True
        )
    assert index.read_text() == json.dumps(data)


def test_duplicate_index_keys_are_never_silently_collapsed(index):
    before = '{"files":{},"files":{"a.webp":{}}}'
    index.write_text(before)
    rows = contents({"filename": "a.webp", "structured": OBJ})
    with pytest.raises(ExportError, match="Invalid Webshart metadata"):
        StorageExporter(rows).to_webshart_metadata(
            index, export_column="structured", json_caption=True
        )
    assert index.read_text() == before
