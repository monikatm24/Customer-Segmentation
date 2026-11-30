
"""Tests for centralized session cleanup."""

from types import SimpleNamespace

import pandas as pd
import pytest

from src import session_manager
from src import performance_cache


class MockSession(dict):

    def __getattr__(self, key):

        try:
            return self[key]

        except KeyError:
            raise AttributeError(key)

    def __setattr__(self, key, value):

        self[key] = value


@pytest.fixture
def state(monkeypatch):

    state = MockSession()

    mock_streamlit = SimpleNamespace(
        session_state=state
    )

    monkeypatch.setattr(
        session_manager,
        "st",
        mock_streamlit
    )

    monkeypatch.setattr(
        performance_cache,
        "st",
        mock_streamlit
    )

    session_manager.initialize_session()

    state.update({
        "trained_model": "model",
        "model_results": {"status": "success"},
        "segmented_dataset": "segments",
        "prediction_result": {"cluster": 1},
        "prediction_model_signature": "old",
        "report_generated_result": {"content": b"report"},
        "report_context_signature": "old",
        "seg_dataset_signature": "old",
        "seg_cluster_filter": [1],
        "segmentiq_performance_cache": {
            "dashboard": {"result": "old"}
        },
        "eda_applied_filters": {"age": [20, 40]},
        "current_page": "Dashboard"
    })

    return state


def test_dependent_state_cleanup(state):

    session_manager.reset_dependent_state()

    assert "prediction_result" not in state
    assert "report_generated_result" not in state
    assert "seg_cluster_filter" not in state
    assert "segmentiq_performance_cache" not in state


def test_preserve_active_model(state):

    session_manager.reset_dependent_state()

    assert state.trained_model == "model"

    assert state.model_results["status"] == "success"


def test_preserve_navigation(state):

    session_manager.reset_dependent_state()

    assert state.current_page == "Dashboard"


def test_preserve_eda_filters(state):

    session_manager.reset_dependent_state()

    assert "eda_applied_filters" in state


def test_reset_model_clears_dependencies(state):

    session_manager.reset_model_state()

    assert state.trained_model is None
    assert state.model_results is None
    assert state.segmented_dataset is None

    assert "prediction_result" not in state
    assert "report_generated_result" not in state
    assert "segmentiq_performance_cache" not in state


def test_clear_dataset_clears_dependencies(state):

    session_manager.clear_dataset()

    assert state.cleaned_dataset is None
    assert state.raw_dataset is None

    assert "prediction_result" not in state
    assert "report_generated_result" not in state
    assert "eda_applied_filters" not in state
    assert "segmentiq_performance_cache" not in state


def test_new_dataset_clears_dependencies(state):

    dataset = pd.DataFrame({
        "Age": [20, 30, 40]
    })

    session_manager.save_dataset(
        dataset,
        dataset,
        "Test dataset",
        {},
        {},
        {}
    )

    assert state.cleaned_dataset.equals(dataset)

    assert state.model_results is None
    assert "prediction_result" not in state
    assert "report_generated_result" not in state
    assert "segmentiq_performance_cache" not in state


def test_repeated_cleanup_is_safe(state):

    session_manager.reset_dependent_state()

    session_manager.reset_dependent_state()

    assert state.current_page == "Dashboard"
