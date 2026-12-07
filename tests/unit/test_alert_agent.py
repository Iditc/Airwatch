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

    def test_prompt_omits_unit_when_unknown(self) -> None:
        """When unit is None, the prompt must not include a spurious unit like 'ppm'."""
        from unittest.mock import MagicMock

        from src.agents.alert_agent import AlertAgent

        event = _make_event()  # unit defaults to None
        agent = AlertAgent(api_key="test-key")

        mock_response = MagicMock()
        mock_response.content = [MagicMock(type="text", text='{"title": "test", "body": "test"}')]
        agent.client = MagicMock()
        agent.client.messages.create.return_value = mock_response

        agent.generate_alert(event)

        call_kwargs = agent.client.messages.create.call_args
        messages = call_kwargs.kwargs.get("messages") or call_kwargs[1].get("messages")
        user_content = messages[0]["content"]

        assert "ppm" not in user_content, "Unit should not default to ppm when unknown"
        assert "None" not in user_content, "None should not appear as a unit string"

    def test_prompt_uses_event_unit(self) -> None:
        """The prompt must use the unit from the event, not a hardcoded value."""
        from unittest.mock import MagicMock

        from src.agents.alert_agent import AlertAgent

        event = _make_event(unit="µg/m³")
        agent = AlertAgent(api_key="test-key")

        mock_response = MagicMock()
        mock_response.content = [MagicMock(type="text", text='{"title": "t", "body": "b"}')]
        agent.client = MagicMock()
        agent.client.messages.create.return_value = mock_response

        agent.generate_alert(event)

        call_kwargs = agent.client.messages.create.call_args
        messages = call_kwargs.kwargs.get("messages") or call_kwargs[1].get("messages")
        user_content = messages[0]["content"]
        assert "µg/m³" in user_content
