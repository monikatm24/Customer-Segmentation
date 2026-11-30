
"""
Customer segmentation configuration.

SegmentIQ - Phase 6, Step 6.1

Centralizes:
- Customer column names
- Segment naming categories
- Consistent cluster colors
- Visualization configuration
- Segmentation validation rules
"""

from numbers import Integral
from copy import deepcopy


# ========================================
# 1. Column configuration
# ========================================

CUSTOMER_ID_COLUMN = "CustomerID"
GENDER_COLUMN = "Gender"
AGE_COLUMN = "Age"
INCOME_COLUMN = "Annual Income (k$)"
SPENDING_COLUMN = "Spending Score (1-100)"

CLUSTER_COLUMN = "Cluster"
SEGMENT_NAME_COLUMN = "Segment Name"
DISTANCE_COLUMN = "Distance to Centroid"
SILHOUETTE_COLUMN = "Silhouette Score"

REQUIRED_CUSTOMER_COLUMNS = (
    CUSTOMER_ID_COLUMN,
    GENDER_COLUMN,
    AGE_COLUMN,
    INCOME_COLUMN,
    SPENDING_COLUMN
)

REQUIRED_SEGMENTATION_COLUMNS = (
    *REQUIRED_CUSTOMER_COLUMNS,
    CLUSTER_COLUMN
)

PROFILE_NUMERICAL_COLUMNS = (
    AGE_COLUMN,
    INCOME_COLUMN,
    SPENDING_COLUMN
)

# ========================================
# 2. Cluster configuration
# ========================================

MIN_CLUSTERS = 2
MAX_CLUSTERS = 10

CLUSTER_COLORS = (
    "#2563EB",
    "#0D9488",
    "#D97706",
    "#7C3AED",
    "#DB2777",
    "#0891B2",
    "#DC2626",
    "#65A30D",
    "#9333EA",
    "#475569"
)

CENTROID_COLOR = "#0F172A"
CENTROID_SYMBOL = "x"
CENTROID_SIZE = 15

# ========================================
# 3. Customer behavior categories
# ========================================

BEHAVIOR_LEVELS = (
    "Low",
    "Moderate",
    "High"
)

LOWER_QUANTILE = 1 / 3
UPPER_QUANTILE = 2 / 3

# Names represent observed income and
# spending characteristics.
#
# They do not represent actual customer
# profitability or purchasing intentions.

SEGMENT_NAME_RULES = {
    ("Low", "Low"): "Budget Customers",
    ("Low", "Moderate"): "Moderate Spenders",
    ("Low", "High"): "High Spenders",
    ("Moderate", "Low"): "Cautious Spenders",
    ("Moderate", "Moderate"): "Balanced Customers",
    ("Moderate", "High"): "Active Spenders",
    ("High", "Low"): "High Potential Customers",
    ("High", "Moderate"): "Affluent Customers",
    ("High", "High"): "Premium Customers"
}

SEGMENT_DESCRIPTIONS = {
    ("Low", "Low"):
        "Relatively low income and spending score.",

    ("Low", "Moderate"):
        "Relatively low income with moderate spending score.",

    ("Low", "High"):
        "Relatively low income with high spending score.",

    ("Moderate", "Low"):
        "Moderate income with relatively low spending score.",

    ("Moderate", "Moderate"):
        "Moderate income and spending score.",

    ("Moderate", "High"):
        "Moderate income with relatively high spending score.",

    ("High", "Low"):
        "Relatively high income with low spending score.",

    ("High", "Moderate"):
        "Relatively high income with moderate spending score.",

    ("High", "High"):
        "Relatively high income and spending score."
}

# ========================================
# 4. Visualization configuration
# ========================================

DEFAULT_2D_FEATURES = (
    INCOME_COLUMN,
    SPENDING_COLUMN
)

DEFAULT_3D_FEATURES = (
    INCOME_COLUMN,
    SPENDING_COLUMN,
    AGE_COLUMN
)

VISUALIZATION_FEATURES = (
    AGE_COLUMN,
    INCOME_COLUMN,
    SPENDING_COLUMN
)

CHART_HEIGHT_2D = 500
CHART_HEIGHT_3D = 600

CUSTOMER_MARKER_SIZE = 8
CUSTOMER_MARKER_OPACITY = 0.75

DEFAULT_PREVIEW_ROWS = 20

# ========================================
# 5. Custom exception
# ========================================

class SegmentationConfigError(ValueError):
    """Raised for invalid segmentation configuration."""
    pass


# ========================================
# 6. Cluster ID validation
# ========================================

def validate_cluster_id(cluster_id):
    """
    Validate a zero-based cluster identifier.

    Supported identifiers: 0 to 9.
    """

    if (
        isinstance(cluster_id, bool)
        or not isinstance(cluster_id, Integral)
    ):
        raise SegmentationConfigError(
            "Cluster ID must be an integer."
        )

    cluster_id = int(cluster_id)

    if not 0 <= cluster_id < MAX_CLUSTERS:
        raise SegmentationConfigError(
            f"Cluster ID must be between "
            f"0 and {MAX_CLUSTERS - 1}."
        )

    return cluster_id


# ========================================
# 7. Consistent cluster colors
# ========================================

def get_cluster_color(cluster_id):
    """Return the configured color for a cluster."""

    cluster_id = validate_cluster_id(cluster_id)

    return CLUSTER_COLORS[cluster_id]


def get_cluster_color_map(cluster_ids):
    """
    Generate a consistent color mapping.

    Duplicate cluster IDs are removed.
    """

    if not isinstance(
        cluster_ids,
        (list, tuple, set)
    ):
        raise SegmentationConfigError(
            "Cluster IDs must be a list, tuple or set."
        )

    if not cluster_ids:
        raise SegmentationConfigError(
            "At least one cluster ID is required."
        )

    validated_ids = sorted({
        validate_cluster_id(cluster_id)
        for cluster_id in cluster_ids
    })

    return {
        cluster_id: get_cluster_color(cluster_id)
        for cluster_id in validated_ids
    }


# ========================================
# 8. Segment naming configuration
# ========================================

def validate_behavior_level(level):
    """Validate a customer behavior category."""

    if (
        not isinstance(level, str)
        or level not in BEHAVIOR_LEVELS
    ):
        raise SegmentationConfigError(
            "Behavior level must be Low, "
            "Moderate or High."
        )

    return level


def get_segment_name(income_level, spending_level):
    """
    Return a name based on income and
    spending categories.
    """

    income_level = validate_behavior_level(
        income_level
    )

    spending_level = validate_behavior_level(
        spending_level
    )

    return SEGMENT_NAME_RULES[
        (income_level, spending_level)
    ]


def get_segment_description(
    income_level,
    spending_level
):
    """Return an observational segment description."""

    income_level = validate_behavior_level(
        income_level
    )

    spending_level = validate_behavior_level(
        spending_level
    )

    return SEGMENT_DESCRIPTIONS[
        (income_level, spending_level)
    ]


# ========================================
# 9. Visualization feature validation
# ========================================

def validate_visualization_features(
    features,
    dimensions=2
):
    """Validate selected visualization axes."""

    if (
        isinstance(dimensions, bool)
        or not isinstance(dimensions, Integral)
        or dimensions not in (2, 3)
    ):
        raise SegmentationConfigError(
            "Visualization dimensions must be 2 or 3."
        )

    if not isinstance(features, (list, tuple)):
        raise SegmentationConfigError(
            "Features must be a list or tuple."
        )

    if len(features) != dimensions:
        raise SegmentationConfigError(
            f"Select exactly {dimensions} features."
        )

    if not all(
        isinstance(feature, str)
        and feature in VISUALIZATION_FEATURES
        for feature in features
    ):
        raise SegmentationConfigError(
            "Unsupported visualization feature."
        )

    if len(set(features)) != len(features):
        raise SegmentationConfigError(
            "Visualization features must be unique."
        )

    return True


def get_default_visualization_features(dimensions=2):
    """Return default axes for a visualization."""

    if (
        isinstance(dimensions, bool)
        or not isinstance(dimensions, Integral)
    ):
        raise SegmentationConfigError(
            "Dimensions must be an integer."
        )

    if dimensions == 2:
        return list(DEFAULT_2D_FEATURES)

    if dimensions == 3:
        return list(DEFAULT_3D_FEATURES)

    raise SegmentationConfigError(
        "Visualization dimensions must be 2 or 3."
    )


# ========================================
# 10. Configuration summary
# ========================================

def get_segmentation_configuration():
    """Return a copy of segmentation settings."""

    return {
        "min_clusters": MIN_CLUSTERS,
        "max_clusters": MAX_CLUSTERS,

        "cluster_column": CLUSTER_COLUMN,
        "segment_name_column": SEGMENT_NAME_COLUMN,

        "required_columns": list(
            REQUIRED_SEGMENTATION_COLUMNS
        ),

        "profile_features": list(
            PROFILE_NUMERICAL_COLUMNS
        ),

        "behavior_levels": list(BEHAVIOR_LEVELS),

        "lower_quantile": LOWER_QUANTILE,
        "upper_quantile": UPPER_QUANTILE,

        "cluster_colors": list(CLUSTER_COLORS),

        "segment_name_rules": deepcopy(
            SEGMENT_NAME_RULES
        ),

        "default_2d_features": list(
            DEFAULT_2D_FEATURES
        ),

        "default_3d_features": list(
            DEFAULT_3D_FEATURES
        ),

        "chart_height_2d": CHART_HEIGHT_2D,
        "chart_height_3d": CHART_HEIGHT_3D,

        "customer_marker_size": CUSTOMER_MARKER_SIZE,

        "customer_marker_opacity":
            CUSTOMER_MARKER_OPACITY,

        "default_preview_rows": DEFAULT_PREVIEW_ROWS
    }
