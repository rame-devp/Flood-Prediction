"""Pydantic request/response models for the FloodGuard API.

Validation is strict and the error messages are written to be read by a
human: bad input must produce a clear explanation, not a stack trace.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

SCENARIO_LITERAL = Literal[
    "Normal", "Moderate", "Heavy", "Extreme", "Climate Change"
]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class PredictRequest(StrictModel):
    """The rainfall-only model inputs. Everything is required and typed."""

    rainfall_7d_mm: float = Field(..., ge=0, description="7-day rainfall (mm)")
    monthly_rainfall_mm: float = Field(..., ge=0, description="monthly rainfall (mm)")


class PredictResponse(StrictModel):
    probability: float
    predicted_class: str
    predicted_label: str
    threshold: float
    unseen_categories: list[str]
    missing_inputs: list[str]
    recall_warning: str
    inputs_used: dict[str, Any]


class DashboardResponse(StrictModel):
    location: str
    scenario: str
    risk_index: dict[str, Any]
    water_level: dict[str, Any]
    rainfall: dict[str, Any]
    alerts: dict[str, Any]
    sparklines: dict[str, Any]
    towns: list[dict[str, Any]]
    notice: str
    placeholder: bool


class ErrorModel(StrictModel):
    detail: str
    hint: str | None = None
