"""Regression tests for bugs in storage, recall, forgetting and the CLI."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

from brainmem.cli import main
from brainmem.engine import BrainMemEngine
from brainmem.forgetting import run_forgetting_pass
from brainmem.markdown_io import format_front_matter, parse_front_matter, read_markdown
from brainmem.types import IngestInput, RecallRequest


def _ingest(engine: BrainMemEngine, text: str, **kwargs):
    scores = dict(novelty=1.0, salience=1.0, goal_relevance=1.0, surprise=1.0)
    return engine.ingest(IngestInput(text=text, **scores, **kwargs))


def _strengths(root: Path) -> dict:
    return json.loads((root / "indexes" / "strength_table.json").read_text(encoding="utf-8"))


def test_front_matter_round_trips_punctuation() -> None:
    metadata = {
        "claims": ["a, b: c; [d]", "two\nlines", "true", "42", ""],
        "confidence": {"Recall: x, y": 0.52},
        "title": "Review and close: call Maya",
        "note": "none",
        "flag": False,
        "missing": None,
    }
    parsed, body = parse_front_matter(format_front_matter(metadata, "body"))
    assert parsed == metadata
    assert body == "body"


def test_front_matter_still_reads_the_older_format() -> None:
    old = "---\ncues: [project:atlas, token:call]\nstate:\n  location: home\nlabilized: false\n---\nx\n"
    parsed, _ = parse_front_matter(old)
    assert parsed == {
        "cues": ["project:atlas", "token:call"],
        "state": {"location": "home"},
        "labilized": False,
    }


def test_shared_mood_does_not_get_unrelated_memories_archived(tmp_path: Path) -> None:
    engine = BrainMemEngine(root=tmp_path)
    for project in ("atlas", "taxes", "garden"):
        _ingest(engine, f"{project} item", project=project, emotion="worried")
    before = {key: value["strength"] for key, value in _strengths(tmp_path).items()}
    request = RecallRequest(cues=["emotion:worried", "project:atlas"], project="atlas", top_k=1)
    for _ in range(10):
        winner = engine.recall(request)[0].memory_id
    after = _strengths(tmp_path)
    assert all(after[key]["strength"] == value for key, value in before.items() if key != winner)


def test_competitors_are_inhibited_but_stay_above_the_archive_threshold(tmp_path: Path) -> None:
    engine = BrainMemEngine(root=tmp_path)
    for text in ("atlas budget", "atlas vendor"):
        _ingest(engine, text, project="atlas")
    request = RecallRequest(cues=["project:atlas", "token:budget"], project="atlas", top_k=1)
    for _ in range(30):
        winner = engine.recall(request)[0].memory_id
    loser = next(value for key, value in _strengths(tmp_path).items() if key != winner)
    assert loser["strength"] == 0.25


def test_unused_memories_fade(tmp_path: Path) -> None:
    engine = BrainMemEngine(root=tmp_path)
    memory = _ingest(engine, "old news", project="atlas")
    table_path = tmp_path / "indexes" / "strength_table.json"
    for _ in range(150):
        table = _strengths(tmp_path)
        table[memory.memory_id]["updated_at"] = (datetime.now(timezone.utc) - timedelta(days=1)).isoformat()
        table_path.write_text(json.dumps(table), encoding="utf-8")
        run_forgetting_pass(
            events_dir=engine.config.events_dir,
            strength_table_path=table_path,
            archive_dir=engine.config.archive_dir,
        )
    assert _strengths(tmp_path)[memory.memory_id]["archived"]


def test_recall_alone_adds_no_claims(tmp_path: Path) -> None:
    engine = BrainMemEngine(root=tmp_path)
    memory = _ingest(engine, "Vendor is reliable", project="atlas")
    engine.recall(RecallRequest(cues=["project:atlas"], project="atlas"))
    assert engine.run_reconsolidation_commit()["processed"] == 0
    assert "claims" not in read_markdown(memory.path)[0]


def test_cli_registers_an_open_loop(tmp_path: Path, capsys) -> None:
    assert main(["--root", str(tmp_path), "ingest", "--text", "x", "--open-loop-intent", "call Maya"]) == 0
    loop = json.loads(capsys.readouterr().out)["open_loop"]
    assert Path(loop["path"]).exists()


def test_automatic_open_loop_path_points_at_a_file(tmp_path: Path) -> None:
    engine = BrainMemEngine(root=tmp_path)
    memory = _ingest(engine, "I need to call Maya")
    assert Path(read_markdown(memory.path)[0]["open_loop_path"]).exists()


def test_identity_and_goals_reach_the_encoding_score(tmp_path: Path) -> None:
    engine = BrainMemEngine(root=tmp_path)
    _ingest(engine, "first", project="atlas")
    second = _ingest(engine, "second", project="atlas")
    assert second.scores["identity_goal_prior"] > 0
