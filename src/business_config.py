
"""Configuration for SegmentIQ Business Intelligence."""

from src.segmentation_config import (
    AGE_COLUMN,
    INCOME_COLUMN,
    SPENDING_COLUMN,
    GENDER_COLUMN,
    CLUSTER_COLUMN,
    SEGMENT_NAME_COLUMN,
    BEHAVIOR_LEVELS
)


BUSINESS_MODULE_NAME = "Business Intelligence"

ANALYSIS_METHOD = "Segment-based descriptive analytics"

RECOMMENDATION_METHOD = "Rule-based recommendations"


BUSINESS_OBJECTIVES = (
    "Customer Engagement",
    "Customer Retention",
    "Customer Acquisition",
    "Personalization",
    "Customer Value Development"
)


BUSINESS_METRICS = {
    "total_customers": {
        "label": "Total Customers",
        "unit": "customers"
    },
    "total_segments": {
        "label": "Total Segments",
        "unit": "segments"
    },
    "segment_size": {
        "label": "Segment Size",
        "unit": "customers"
    },
    "segment_share": {
        "label": "Segment Share",
        "unit": "%"
    },
    "average_income": {
        "label": "Average Annual Income",
        "unit": "k$"
    },
    "average_spending": {
        "label": "Average Spending Score",
        "unit": "score"
    },
    "average_age": {
        "label": "Average Age",
        "unit": "years"
    }
}


SUPPORTED_ANALYSIS_COLUMNS = (
    AGE_COLUMN,
    INCOME_COLUMN,
    SPENDING_COLUMN,
    GENDER_COLUMN,
    CLUSTER_COLUMN
)


BUSINESS_OPPORTUNITY_TYPES = (
    "Engagement Opportunity",
    "Retention Opportunity",
    "Value-Based Opportunity",
    "Premium Service Opportunity",
    "Personalization Opportunity"
)


PRIORITY_LEVELS = (
    "High",
    "Medium",
    "Low"
)


PRIORITY_COLORS = {
    "High": "#DC2626",
    "Medium": "#D97706",
    "Low": "#0D9488"
}


# Configurable heuristic weights.
# These are not learned model parameters.

OPPORTUNITY_WEIGHTS = {
    "segment_share": 0.40,
    "relative_income": 0.30,
    "relative_spending": 0.30
}


PRIORITY_THRESHOLDS = {
    "high": 70.0,
    "medium": 40.0
}


BUSINESS_LIMITATIONS = (
    "Spending score is not actual customer expenditure.",
    "Annual income is not business revenue.",
    "Customer lifetime value cannot be calculated "
    "without transaction history.",
    "Retention and churn rates cannot be calculated "
    "without historical customer activity.",
    "Business recommendations require real-world testing.",
    "Segment characteristics do not establish causation."
)


BUSINESS_DISCLAIMER = (
    "Business insights are derived from observed customer "
    "segment characteristics. Recommendations and opportunity "
    "priorities are heuristic suggestions, not measured "
    "business outcomes or financial forecasts."
)


DISPLAY_DECIMAL_PLACES = 2

BUSINESS_CHART_HEIGHT = 400


class BusinessConfigError(ValueError):
    """Raised when business configuration is invalid."""


def validate_behavior_levels(
    income_level,
    spending_level
):
    """Validate relative segment behavior levels."""

    if income_level not in BEHAVIOR_LEVELS:
        raise BusinessConfigError(
            "Invalid income behavior level."
        )

    if spending_level not in BEHAVIOR_LEVELS:
        raise BusinessConfigError(
            "Invalid spending behavior level."
        )

    return income_level, spending_level


def get_business_metric(metric_name):
    """Return configuration for a supported metric."""

    if metric_name not in BUSINESS_METRICS:
        raise BusinessConfigError(
            f"Unsupported business metric: {metric_name}"
        )

    return BUSINESS_METRICS[metric_name].copy()


def get_priority_color(priority):
    """Return the configured priority color."""

    if priority not in PRIORITY_COLORS:
        raise BusinessConfigError(
            f"Invalid priority level: {priority}"
        )

    return PRIORITY_COLORS[priority]


def get_opportunity_weights():
    """Return independent opportunity scoring weights."""

    return OPPORTUNITY_WEIGHTS.copy()


def get_business_configuration():
    """Return the complete business module configuration."""

    return {
        "module_name": BUSINESS_MODULE_NAME,

        "analysis_method": ANALYSIS_METHOD,

        "recommendation_method": RECOMMENDATION_METHOD,

        "objectives": list(BUSINESS_OBJECTIVES),

        "metrics": {
            name: config.copy()
            for name, config in BUSINESS_METRICS.items()
        },

        "supported_columns": list(
            SUPPORTED_ANALYSIS_COLUMNS
        ),

        "segment_name_column": SEGMENT_NAME_COLUMN,

        "opportunity_types": list(
            BUSINESS_OPPORTUNITY_TYPES
        ),

        "priority_levels": list(PRIORITY_LEVELS),

        "priority_colors": PRIORITY_COLORS.copy(),

        "opportunity_weights": get_opportunity_weights(),

        "priority_thresholds": PRIORITY_THRESHOLDS.copy(),

        "limitations": list(BUSINESS_LIMITATIONS),

        "disclaimer": BUSINESS_DISCLAIMER,

        "decimal_places": DISPLAY_DECIMAL_PLACES,

        "chart_height": BUSINESS_CHART_HEIGHT
    }
