"""Shared pytest fixtures for the FloodGuard test suite."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


@pytest.fixture(scope="session")
def trained():
    """Train the model once per test session (random_state=42)."""
    from core import model as model_layer

    return model_layer.train(save=True)


@pytest.fixture(scope="session")
def metrics(trained):
    return trained["metrics"]
