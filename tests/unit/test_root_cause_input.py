import json
from pathlib import Path
from typing import TypedDict

import pytest
from pydantic import ValidationError

from src.agents import root_cause

EXAMPLE = Path(__file__).resolve().parents[2] / "docs/project/examples/issue-09-minimal.json"


class GraphOptions(TypedDict, total=False):
    max_attempts: int


@pytest.mark.parametrize(
    ("field", "value", "location"),
    [
        ("event_id", None, ("event", "event_id")),
        ("station_id", " ", ("event", "station_id")),
        ("timestamp", "not-a-datetime", ("event", "timestamp")),
        ("timestamp", "2026-11-18T09:00:00", ("event", "timestamp")),
        ("value", float("inf"), ("event",)),
    ],
)
def test_invalid_request_stops_before_retrieval(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    field: str,
    value: str | float | None,
    location: tuple[str, ...],
) -> None:
    payload = json.loads(EXAMPLE.read_text(encoding="utf-8"))
    if value is None:
        del payload["event"][field]
    else:
        payload["event"][field] = value

    def unexpected_retrieval(*args: object) -> None:
        pytest.fail("Invalid input reached evidence retrieval")

    monkeypatch.setattr(root_cause, "prepare_rag_context", unexpected_retrieval)
    graph = root_cause.build_root_cause_graph(tmp_path / "unused.sqlite3")

    with pytest.raises(ValidationError) as error:
        graph.invoke({"payload": payload})

    assert error.value.errors()[0]["loc"] == location


@pytest.mark.parametrize(("options", "attempts"), [({}, 3), ({"max_attempts": 5}, 5)])
def test_minimal_request_reaches_retrieval(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, options: GraphOptions, attempts: int
) -> None:
    payload = json.loads(EXAMPLE.read_text(encoding="utf-8"))
    database = tmp_path / "knowledge.sqlite3"
    calls = []

    def retrieve(path: Path, request: root_cause.KnowledgeRetrievalRequest) -> None:
        assert path == database
        calls.append(request)

    monkeypatch.setattr(root_cause, "prepare_rag_context", retrieve)
    graph = root_cause.build_root_cause_graph(database, **options)
    result = graph.invoke({"payload": payload})

    assert calls == [result["request"]]
    assert result["request"].event.event_id == payload["event"]["event_id"]
    assert result["request"].weather is None
    assert result["request"].neighbors is None
    assert result["max_attempts"] == attempts


def test_attempt_budget_must_be_positive(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="max_attempts must be a positive integer"):
        root_cause.build_root_cause_graph(tmp_path / "unused.sqlite3", max_attempts=0)
