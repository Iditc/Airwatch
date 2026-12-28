"""Pydantic models for IMS Envista API responses."""

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field, field_validator


class IMSChannel(BaseModel):
    """A single measurement channel on an IMS station."""

    channel_id: int = Field(alias="channelId")
    name: str
    active: bool = True
    units: str = ""

    model_config = {"populate_by_name": True}


class IMSLocation(BaseModel):
    """Geographic coordinates from IMS."""

    latitude: float | None = None
    longitude: float | None = None


class IMSStation(BaseModel):
    """Metadata for an IMS meteorological station."""

    station_id: int = Field(alias="stationId")
    name: str
    short_name: str = Field(default="", alias="shortName")
    location: IMSLocation = Field(default_factory=IMSLocation)
    timebase: int = 10
    active: bool = True
    monitors: list[IMSChannel] = Field(default_factory=list)

    model_config = {"populate_by_name": True}


class IMSChannelReading(BaseModel):
    """A single channel value within an observation."""

    id: int
    name: str
    value: float | None = None
    status: int = 0
    valid: bool = False


class IMSObservation(BaseModel):
    """One 10-minute observation from a station (all channels)."""

    datetime: datetime
    channels: list[IMSChannelReading] = Field(default_factory=list)

    @field_validator("channels", mode="before")
    @classmethod
    def _skip_bad_channels(cls, raw: Any) -> list[IMSChannelReading]:
        if not isinstance(raw, list):
            return []
        good: list[IMSChannelReading] = []
        for item in raw:
            try:
                good.append(IMSChannelReading.model_validate(item))
            except (ValueError, TypeError):
                continue
        return good


class IMSDataResponse(BaseModel):
    """Top-level response from /stations/{id}/data/* endpoints."""

    station_id: int = Field(alias="stationId")
    data: list[IMSObservation] = Field(default_factory=list)

    model_config = {"populate_by_name": True}
