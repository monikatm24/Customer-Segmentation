
"""Central configuration for the SegmentIQ dashboard."""

DASHBOARD_TITLE = "Dashboard"

DASHBOARD_DESCRIPTION = (
    "Explore customer statistics, segmentation results, "
    "model performance and business insights."
)

DASHBOARD_SECTIONS = (
    "Customer Overview",
    "Customer Segmentation",
    "Model Performance",
    "Business Intelligence"
)

DASHBOARD_STATES = {
    "empty": "No Dataset Loaded",
    "dataset_ready": "Dataset Ready",
    "model_ready": "Model Trained"
}

STATE_COLORS = {
    "empty": "#64748B",
    "dataset_ready": "#2563EB",
    "model_ready": "#0D9488"
}

CUSTOMER_METRICS = {
    "total_customers": {
        "label": "Total Customers",
        "unit": "",
        "decimals": 0
    },
    "average_age": {
        "label": "Average Age",
        "unit": "years",
        "decimals": 1
    },
    "average_income": {
        "label": "Average Annual Income",
        "unit": "k$",
        "decimals": 2
    },
    "average_spending": {
        "label": "Average Spending Score",
        "unit": "",
        "decimals": 2
    }
}

SEGMENT_METRICS = {
    "total_segments": {
        "label": "Customer Segments",
        "unit": "",
        "decimals": 0
    },
    "largest_segment": {
        "label": "Largest Segment",
        "unit": "",
        "decimals": None
    },
    "largest_segment_share": {
        "label": "Largest Segment Share",
        "unit": "%",
        "decimals": 2
    }
}

MODEL_METRICS = {
    "silhouette_score": {
        "label": "Silhouette Score",
        "unit": "",
        "decimals": 3
    },
    "inertia": {
        "label": "Inertia (WCSS)",
        "unit": "",
        "decimals": 2
    },
    "davies_bouldin_index": {
        "label": "Davies-Bouldin Index",
        "unit": "",
        "decimals": 3
    },
    "calinski_harabasz_score": {
        "label": "Calinski-Harabasz Score",
        "unit": "",
        "decimals": 2
    }
}

BUSINESS_METRICS = {
    "total_opportunities": {
        "label": "Suggested Opportunities",
        "unit": "",
        "decimals": 0
    },
    "high_priority": {
        "label": "High Priority Segments",
        "unit": "",
        "decimals": 0
    },
    "highest_score": {
        "label": "Highest Opportunity Score",
        "unit": "/100",
        "decimals": 2
    }
}

METRIC_GROUPS = {
    "customer": CUSTOMER_METRICS,
    "segmentation": SEGMENT_METRICS,
    "model": MODEL_METRICS,
    "business": BUSINESS_METRICS
}

QUICK_ACTIONS = {
    "Dataset Management": "Manage Dataset",
    "Exploratory Data Analysis": "Explore Data",
    "Model Training": "Train Model",
    "Customer Segmentation": "Explore Segments",
    "Customer Prediction": "Predict Customer Segment",
    "Business Intelligence": "Explore Business Insights",
    "Reports & Export": "Generate Reports"
}

DASHBOARD_CHART_HEIGHT = 350

UNAVAILABLE_VALUE = "Not available"

DASHBOARD_DISCLAIMER = (
    "Dashboard metrics reflect the active dataset and "
    "trained clustering model. Business opportunity "
    "scores are heuristic suggestions, not measured "
    "financial outcomes."
)


class DashboardConfigError(ValueError):
    """Raised for invalid dashboard configuration."""


def get_dashboard_state(has_dataset, has_model):
    """Determine the current dashboard readiness state."""

    if not isinstance(has_dataset, bool):

        raise DashboardConfigError(
            "Dataset availability must be boolean."
        )

    if not isinstance(has_model, bool):

        raise DashboardConfigError(
            "Model availability must be boolean."
        )

    if has_model and not has_dataset:

        raise DashboardConfigError(
            "An active model requires an active dataset."
        )

    if has_model:
        return "model_ready"

    if has_dataset:
        return "dataset_ready"

    return "empty"


def get_state_details(state):
    """Return display information for a dashboard state."""

    if state not in DASHBOARD_STATES:

        raise DashboardConfigError(
            f"Unknown dashboard state: {state}"
        )

    return {
        "state": state,
        "label": DASHBOARD_STATES[state],
        "color": STATE_COLORS[state]
    }


def get_metric_config(group, metric):
    """Return an independent metric configuration."""

    if group not in METRIC_GROUPS:

        raise DashboardConfigError(
            f"Unknown metric group: {group}"
        )

    if metric not in METRIC_GROUPS[group]:

        raise DashboardConfigError(
            f"Unknown metric: {metric}"
        )

    return METRIC_GROUPS[group][metric].copy()


def get_metric_group(group):
    """Return all metrics in a dashboard group."""

    if group not in METRIC_GROUPS:

        raise DashboardConfigError(
            f"Unknown metric group: {group}"
        )

    return {
        key: value.copy()
        for key, value in METRIC_GROUPS[group].items()
    }


def get_dashboard_configuration():
    """Return the complete dashboard configuration."""

    return {
        "title": DASHBOARD_TITLE,
        "description": DASHBOARD_DESCRIPTION,
        "sections": list(DASHBOARD_SECTIONS),
        "states": DASHBOARD_STATES.copy(),
        "state_colors": STATE_COLORS.copy(),
        "metric_groups": {
            group: get_metric_group(group)
            for group in METRIC_GROUPS
        },
        "quick_actions": QUICK_ACTIONS.copy(),
        "chart_height": DASHBOARD_CHART_HEIGHT,
        "unavailable_value": UNAVAILABLE_VALUE,
        "disclaimer": DASHBOARD_DISCLAIMER
    }
