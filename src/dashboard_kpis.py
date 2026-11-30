
"""Dashboard KPI calculation and readiness validation."""

import math

import pandas as pd

from src.dashboard_config import (
    get_dashboard_state,
    get_state_details,
    get_metric_config,
    UNAVAILABLE_VALUE
)

from src.filters import get_dataset_signature

from src.segmentation_config import (
    AGE_COLUMN,
    INCOME_COLUMN,
    SPENDING_COLUMN
)


class DashboardKPIError(ValueError):
    """Raised when dashboard KPI calculation fails."""


def validate_dashboard_dataset(dataset):
    """Validate the dataset required for dashboard KPIs."""

    if not isinstance(dataset, pd.DataFrame):

        raise DashboardKPIError(
            "Dataset must be a DataFrame."
        )

    if dataset.empty:

        raise DashboardKPIError(
            "Dataset cannot be empty."
        )

    required = [
        AGE_COLUMN,
        INCOME_COLUMN,
        SPENDING_COLUMN
    ]

    missing = [
        column for column in required
        if column not in dataset.columns
    ]

    if missing:

        raise DashboardKPIError(
            f"Missing required columns: {missing}"
        )

    for column in required:

        values = pd.to_numeric(
            dataset[column],
            errors="coerce"
        )

        if (
            values.isna().any()
            or not values.map(math.isfinite).all()
        ):

            raise DashboardKPIError(
                f"Invalid numerical values in {column}."
            )

    return True


def has_active_model(
    dataset,
    model_result,
    selected_features=None
):
    """Check whether a model belongs to the active dataset."""

    if (
        not isinstance(dataset, pd.DataFrame)
        or dataset.empty
        or not isinstance(model_result, dict)
    ):
        return False

    if model_result.get("status") != "success":
        return False

    metadata = model_result.get("metadata")

    if not isinstance(metadata, dict):
        return False

    if metadata.get("dataset_signature") != (
        get_dataset_signature(dataset)
    ):
        return False

    features = model_result.get("features")

    if not isinstance(features, (list, tuple)):
        return False

    if not features:
        return False

    if selected_features is not None:

        if list(features) != list(selected_features):
            return False

    segmented = model_result.get("segmented_dataset")

    if (
        not isinstance(segmented, pd.DataFrame)
        or segmented.empty
        or "Cluster" not in segmented.columns
        or len(segmented) != len(dataset)
    ):
        return False

    if not isinstance(model_result.get("metrics"), dict):
        return False

    return True


def calculate_customer_kpis(dataset):
    """Calculate customer metrics from actual records."""

    validate_dashboard_dataset(dataset)

    return {

        "total_customers": int(len(dataset)),

        "average_age": float(
            pd.to_numeric(dataset[AGE_COLUMN]).mean()
        ),

        "average_income": float(
            pd.to_numeric(dataset[INCOME_COLUMN]).mean()
        ),

        "average_spending": float(
            pd.to_numeric(dataset[SPENDING_COLUMN]).mean()
        )
    }


def calculate_dataset_kpis(dataset):
    """Calculate basic dataset statistics."""

    validate_dashboard_dataset(dataset)

    return {

        "total_records": int(len(dataset)),

        "total_columns": int(len(dataset.columns)),

        "missing_values": int(
            dataset.isna().sum().sum()
        ),

        "duplicate_records": int(
            dataset.duplicated().sum()
        ),

        "memory_usage_kb": round(
            dataset.memory_usage(deep=True).sum() / 1024,
            2
        )
    }


def format_metric_value(group, metric, value):
    """Format a metric using dashboard configuration."""

    config = get_metric_config(group, metric)

    if value is None:
        return UNAVAILABLE_VALUE

    decimals = config["decimals"]

    unit = config["unit"]

    if decimals is None:
        return str(value)

    try:

        number = float(value)

    except (TypeError, ValueError, OverflowError):

        return UNAVAILABLE_VALUE

    if not math.isfinite(number):
        return UNAVAILABLE_VALUE

    formatted = f"{number:,.{decimals}f}"

    if unit in ("%", "/100"):
        return f"{formatted}{unit}"

    if unit == "k$":
        return f"${formatted}k"

    if unit:
        return f"{formatted} {unit}"

    return formatted


def build_metric_cards(group, values):
    """Prepare metric cards for the Streamlit interface."""

    cards = []

    for metric, value in values.items():

        config = get_metric_config(
            group,
            metric
        )

        cards.append({

            "key": metric,

            "label": config["label"],

            "value": format_metric_value(
                group,
                metric,
                value
            ),

            "raw_value": value
        })

    return cards


def run_dashboard_kpis(
    dataset=None,
    model_result=None,
    selected_features=None
):
    """Generate dashboard readiness and customer KPIs."""

    dataset_available = dataset is not None

    if dataset_available:

        validate_dashboard_dataset(dataset)

    model_available = has_active_model(
        dataset,
        model_result,
        selected_features
    )

    state = get_dashboard_state(
        dataset_available,
        model_available
    )

    customer_kpis = {

        "total_customers": None,

        "average_age": None,

        "average_income": None,

        "average_spending": None
    }

    dataset_kpis = None

    if dataset_available:

        customer_kpis = calculate_customer_kpis(
            dataset
        )

        dataset_kpis = calculate_dataset_kpis(
            dataset
        )

    return {

        "status": "success",

        "state": state,

        "state_details": get_state_details(state),

        "has_dataset": dataset_available,

        "has_model": model_available,

        "customer_kpis": customer_kpis,

        "dataset_kpis": dataset_kpis,

        "customer_cards": build_metric_cards(
            "customer",
            customer_kpis
        ),

        "model_warning": (
            "The supplied model is invalid or no longer "
            "matches the active dataset and features."
            if model_result is not None
            and not model_available
            else None
        )
    }
