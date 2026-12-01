"""Tests for alert agent: unit inclusion in the prompt sent to Claude."""

from datetime import datetime, timezone
from typing import Any

from src.schemas.anomaly import (
    AnomalyEvent,
    DetectionMethod,
    Pollutant,
    Severity,
)


def _make_event(**overrides: Any) -> AnomalyEvent:
    defaults: dict[str, Any] = {
        "event_id": "test-001",
        "station_id": "6524",
        "station_name": "Tel Aviv",
        "timestamp": datetime(2026, 11, 30, 10, 0, tzinfo=timezone.utc),
        "pollutant": Pollutant.NO2,
        "value": 0.150,
        "baseline_value": 0.030,
        "anomaly_score": 0.92,
        "severity": Severity.HIGH,
        "detection_method": DetectionMethod.ISOLATION_FOREST,
        "latitude": 32.08,
        "longitude": 34.78,
    }
    defaults.update(overrides)
    return AnomalyEvent(**defaults)


class TestAlertPromptIncludesUnit:
    """The LLM prompt must include the measurement unit so the alert is accurate."""

    def test_prompt_contains_unit(self) -> None:
        """The user message sent to Claude must include the unit (e.g., ppm)."""
        from unittest.mock import MagicMock

        from src.agents.alert_agent import AlertAgent

        event = _make_event()
        agent = AlertAgent(api_key="test-key")

        # Mock the Anthropic API and capture what was sent
        mock_response = MagicMock()
        mock_response.content = [MagicMock(type="text", text='{"title": "test", "body": "test"}')]
        agent.client = MagicMock()
        agent.client.messages.create.return_value = mock_response

        agent.generate_alert(event)

        # Extract the prompt that was sent to Claude
        call_kwargs = agent.client.messages.create.call_args
        messages = call_kwargs.kwargs.get("messages") or call_kwargs[1].get("messages")
        user_content = messages[0]["content"]

        unit_keywords = ["ppm", "ppb", "µg/m³", "mg/m³"]
        has_unit = any(unit in user_content for unit in unit_keywords)
        assert has_unit, (
            f"The alert prompt does not include a measurement unit.\n" f"Prompt:\n{user_content}"
        )

    def test_anomaly_event_has_no_unit_field(self) -> None:
        """AnomalyEvent currently lacks a unit field — the agent must derive it."""
        event = _make_event()
        assert not hasattr(
            event, "unit"
        ), "AnomalyEvent now has a unit field — update generate_alert to use it"
