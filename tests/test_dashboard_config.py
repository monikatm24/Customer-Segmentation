
"""Tests for dashboard configuration."""

import pytest

from src.dashboard_config import (
    DashboardConfigError,
    DASHBOARD_SECTIONS,
    METRIC_GROUPS,
    QUICK_ACTIONS,
    get_dashboard_state,
    get_state_details,
    get_metric_config,
    get_metric_group,
    get_dashboard_configuration
)

from src.navigation import PAGES


@pytest.mark.parametrize(
    "dataset,model,expected",
    [
        (False, False, "empty"),
        (True, False, "dataset_ready"),
        (True, True, "model_ready")
    ]
)
def test_dashboard_states(dataset, model, expected):

    assert get_dashboard_state(
        dataset, model
    ) == expected


@pytest.mark.parametrize(
    "dataset,model",
    [
        (False, True),
        ("yes", False),
        (True, 1),
        (None, None)
    ]
)
def test_invalid_states(dataset, model):

    with pytest.raises(DashboardConfigError):

        get_dashboard_state(dataset, model)


@pytest.mark.parametrize(
    "state",
    ["empty", "dataset_ready", "model_ready"]
)
def test_state_details(state):

    result = get_state_details(state)

    assert result["state"] == state

    assert result["label"]

    assert result["color"].startswith("#")


def test_unknown_state():

    with pytest.raises(DashboardConfigError):

        get_state_details("unknown")


def test_dashboard_sections():

    assert len(DASHBOARD_SECTIONS) == 4

    assert len(set(DASHBOARD_SECTIONS)) == 4


@pytest.mark.parametrize(
    "group",
    ["customer", "segmentation", "model", "business"]
)
def test_metric_groups(group):

    metrics = get_metric_group(group)

    assert metrics

    for config in metrics.values():

        assert "label" in config

        assert "unit" in config

        assert "decimals" in config


def test_metric_configuration():

    config = get_metric_config(
        "customer",
        "total_customers"
    )

    assert config["label"] == "Total Customers"

    assert config["decimals"] == 0


def test_invalid_metric_group():

    with pytest.raises(DashboardConfigError):

        get_metric_group("unknown")


def test_invalid_metric():

    with pytest.raises(DashboardConfigError):

        get_metric_config("customer", "unknown")


def test_metric_copy():

    config = get_metric_config(
        "customer",
        "total_customers"
    )

    config["label"] = "Changed"

    assert get_metric_config(
        "customer",
        "total_customers"
    )["label"] == "Total Customers"


def test_quick_actions():

    assert len(QUICK_ACTIONS) == 7

    assert set(QUICK_ACTIONS).issubset(PAGES)


def test_complete_configuration():

    config = get_dashboard_configuration()

    assert config["title"] == "Dashboard"

    assert set(config["metric_groups"]) == set(
        METRIC_GROUPS
    )

    assert config["chart_height"] > 0

    assert config["unavailable_value"] == "Not available"


def test_configuration_independence():

    config = get_dashboard_configuration()

    config["metric_groups"]["customer"][
        "total_customers"
    ]["label"] = "Changed"

    original = get_dashboard_configuration()

    assert original["metric_groups"]["customer"][
        "total_customers"
    ]["label"] == "Total Customers"


def test_dashboard_disclaimer():

    config = get_dashboard_configuration()

    assert "heuristic" in config["disclaimer"]

    assert "not measured" in config["disclaimer"]
