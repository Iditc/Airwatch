import json
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import cast
from unittest.mock import Mock

import pytest

from scripts.build_sqlite_knowledge_base import SCHEMA
from src.agents.root_cause import build_root_cause_graph

EVENT_ID = "issue-09-pm10-example"
EXAMPLE = Path(__file__).resolve().parents[2] / "docs/project/examples/issue-09-minimal.json"


@pytest.fixture
def database(tmp_path: Path) -> Path:
    path = tmp_path / "knowledge.sqlite3"
    with closing(sqlite3.connect(path)) as connection:
        connection.executescript(SCHEMA.read_text(encoding="utf-8"))
    return path


@pytest.fixture
def evidence_database(database: Path) -> Path:
    record = {
        "id": "case-1",
        "kind": "historical_event",
        "title": "Dust event",
        "region": "Tel Aviv",
        "start_date": "2025-11-18",
        "end_date": "2025-11-18",
        "source_url": "https://example.org/dust",
        "pollutants": ["pm10"],
        "summary": "Regional dust coincided with elevated PM10 in the historical case.",
        "investigation_hint": "Compare wind and neighboring stations.",
    }
    with closing(sqlite3.connect(database)) as connection, connection:
        connection.execute(
            "INSERT INTO historical_records VALUES "
            "('case-1', 'historical_event', 'dust', 'Dust event', 'IL', 'Tel Aviv', "
            "'2025-11-18', '2025-11-18', 'https://example.org/dust', ?)",
            (json.dumps(record),),
        )
        connection.execute("INSERT INTO historical_record_pollutants VALUES ('case-1', 'pm10')")
    return database


def draft(**changes: object) -> dict:
    return {
        "event_id": EVENT_ID,
        "probable_cause": "Regional dust is possible.",
        "evidence_status": "partial",
        "confidence": 0.3,
        "reasoning": "A historical analogue supports considering dust.",
        "historical_match": "case-1",
        "citation_ids": ["historical:case-1"],
        "missing_inputs": ["Wind direction", "Neighboring station readings"],
        **changes,
    }


def run_graph(database: Path, analysis: Mock, review: Mock, *, max_attempts: int = 3) -> dict:
    graph = build_root_cause_graph(
        database, analysis_model=analysis, review_model=review, max_attempts=max_attempts
    )
    return cast("dict", graph.invoke({"payload": json.loads(EXAMPLE.read_text(encoding="utf-8"))}))


def test_empty_evidence_skips_models(database: Path) -> None:
    analysis, review = Mock(), Mock()
    outcome = run_graph(database, analysis, review)["outcome"]
    assert outcome.status == "no_evidence"
    assert outcome.attempts == 0
    assert outcome.analysis is None
    analysis.with_structured_output.return_value.invoke.assert_not_called()
    review.with_structured_output.return_value.invoke.assert_not_called()


def test_partial_evidence_returns_low_confidence(evidence_database: Path) -> None:
    analysis, review = Mock(), Mock()
    analysis.with_structured_output.return_value.invoke.return_value = draft()
    review.with_structured_output.return_value.invoke.return_value = {
        "approved": True,
        "quality": 80,
    }
    outcome = run_graph(evidence_database, analysis, review)["outcome"]
    assert outcome.status == "completed"
    assert outcome.attempts == 1
    assert outcome.analysis.evidence_status == "partial"
    assert outcome.analysis.confidence == 0.3
    assert len(outcome.analysis.missing_inputs) == 2


def test_third_attempt_uses_feedback_and_original_evidence(evidence_database: Path) -> None:
    analysis, review = Mock(), Mock()
    invoke = analysis.with_structured_output.return_value.invoke
    invoke.side_effect = [draft(citation_ids=["invented"]), draft(), draft()]
    review.with_structured_output.return_value.invoke.side_effect = [
        {"approved": False, "quality": 20, "feedback": "Address the missing wind observations."},
        {"approved": True, "quality": 80},
    ]
    outcome = run_graph(evidence_database, analysis, review)["outcome"]

    payloads = [json.loads(call.args[0][1][1]) for call in invoke.call_args_list]
    assert outcome.status == "completed"
    assert outcome.attempts == 3
    assert "catalog" in payloads[1]["previous_review_feedback"]
    assert "wind" in payloads[2]["previous_review_feedback"]
    assert payloads[0]["context"] == payloads[1]["context"] == payloads[2]["context"]


def test_best_approved_draft_is_ranked_by_review_quality(evidence_database: Path) -> None:
    analysis, review = Mock(), Mock()
    analysis.with_structured_output.return_value.invoke.side_effect = [
        draft(confidence=0.2),
        draft(confidence=0.4),
    ]
    review.with_structured_output.return_value.invoke.side_effect = [
        {"approved": True, "quality": 90, "feedback": "Try clarifying the historical comparison."},
        {"approved": True, "quality": 60},
    ]
    outcome = run_graph(evidence_database, analysis, review)["outcome"]
    assert outcome.attempts == 2
    assert outcome.analysis.confidence == 0.2


@pytest.mark.parametrize("max_attempts", [3, 13])
def test_rejected_drafts_stop_at_budget(evidence_database: Path, max_attempts: int) -> None:
    analysis, review = Mock(), Mock()
    invoke = analysis.with_structured_output.return_value.invoke
    invoke.return_value = draft()
    review.with_structured_output.return_value.invoke.return_value = {
        "approved": False,
        "quality": 0,
        "feedback": "Insufficient support.",
    }
    outcome = run_graph(evidence_database, analysis, review, max_attempts=max_attempts)["outcome"]
    assert outcome.status == "verification_failed"
    assert outcome.attempts == invoke.call_count == max_attempts
    assert outcome.analysis is None
