
import numpy as np
import pytest

from itertools import product

from src.segmentation_config import (
    MIN_CLUSTERS,
    MAX_CLUSTERS,
    CLUSTER_COLORS,
    BEHAVIOR_LEVELS,
    LOWER_QUANTILE,
    UPPER_QUANTILE,
    SEGMENT_NAME_RULES,
    SEGMENT_DESCRIPTIONS,
    REQUIRED_SEGMENTATION_COLUMNS,
    DEFAULT_2D_FEATURES,
    DEFAULT_3D_FEATURES,
    SegmentationConfigError,
    validate_cluster_id,
    get_cluster_color,
    get_cluster_color_map,
    validate_behavior_level,
    get_segment_name,
    get_segment_description,
    validate_visualization_features,
    get_default_visualization_features,
    get_segmentation_configuration
)


# ========================================
# 1. Configuration tests
# ========================================

def test_cluster_limits():
    assert MIN_CLUSTERS == 2
    assert MAX_CLUSTERS == 10


def test_color_count():
    assert len(CLUSTER_COLORS) == MAX_CLUSTERS


def test_unique_colors():
    assert len(set(CLUSTER_COLORS)) == MAX_CLUSTERS


def test_valid_hex_colors():
    for color in CLUSTER_COLORS:
        assert color.startswith("#")
        assert len(color) == 7
        int(color[1:], 16)


def test_quantile_order():
    assert 0 < LOWER_QUANTILE < UPPER_QUANTILE < 1


def test_required_columns():
    assert len(REQUIRED_SEGMENTATION_COLUMNS) == 6
    assert "Cluster" in REQUIRED_SEGMENTATION_COLUMNS


def test_naming_rule_coverage():
    expected = set(product(BEHAVIOR_LEVELS, repeat=2))
    assert set(SEGMENT_NAME_RULES) == expected


def test_description_coverage():
    assert set(SEGMENT_DESCRIPTIONS) == set(
        SEGMENT_NAME_RULES
    )


# ========================================
# 2. Cluster identifier tests
# ========================================

@pytest.mark.parametrize("cluster_id", range(10))
def test_valid_cluster_id(cluster_id):
    assert validate_cluster_id(cluster_id) == cluster_id


def test_numpy_cluster_id():
    assert validate_cluster_id(np.int64(3)) == 3


@pytest.mark.parametrize(
    "cluster_id",
    [-1, 10, 100, True, False, 2.5, "2", None]
)
def test_invalid_cluster_id(cluster_id):
    with pytest.raises(SegmentationConfigError):
        validate_cluster_id(cluster_id)


# ========================================
# 3. Cluster color tests
# ========================================

@pytest.mark.parametrize("cluster_id", range(10))
def test_cluster_color(cluster_id):
    assert get_cluster_color(cluster_id) == (
        CLUSTER_COLORS[cluster_id]
    )


def test_color_mapping():
    result = get_cluster_color_map([0, 1, 2])

    assert result == {
        0: CLUSTER_COLORS[0],
        1: CLUSTER_COLORS[1],
        2: CLUSTER_COLORS[2]
    }


def test_color_mapping_duplicates():
    result = get_cluster_color_map([2, 0, 2, 1])

    assert list(result) == [0, 1, 2]


@pytest.mark.parametrize(
    "cluster_ids",
    [[], None, "012", [0, 10]]
)
def test_invalid_color_mapping(cluster_ids):
    with pytest.raises(SegmentationConfigError):
        get_cluster_color_map(cluster_ids)


# ========================================
# 4. Segment naming tests
# ========================================

@pytest.mark.parametrize("level", BEHAVIOR_LEVELS)
def test_valid_behavior_level(level):
    assert validate_behavior_level(level) == level


@pytest.mark.parametrize(
    "level",
    ["Unknown", "", None, 1, "low"]
)
def test_invalid_behavior_level(level):
    with pytest.raises(SegmentationConfigError):
        validate_behavior_level(level)


@pytest.mark.parametrize(
    "income,spending,expected",
    [
        ("Low", "Low", "Budget Customers"),
        ("Low", "Moderate", "Moderate Spenders"),
        ("Low", "High", "High Spenders"),
        ("Moderate", "Low", "Cautious Spenders"),
        ("Moderate", "Moderate", "Balanced Customers"),
        ("Moderate", "High", "Active Spenders"),
        ("High", "Low", "High Potential Customers"),
        ("High", "Moderate", "Affluent Customers"),
        ("High", "High", "Premium Customers")
    ]
)
def test_segment_names(income, spending, expected):
    assert get_segment_name(income, spending) == expected


@pytest.mark.parametrize(
    "income,spending",
    list(product(BEHAVIOR_LEVELS, repeat=2))
)
def test_segment_descriptions(income, spending):
    description = get_segment_description(
        income,
        spending
    )

    assert isinstance(description, str)
    assert len(description) > 0


def test_invalid_segment_name():
    with pytest.raises(SegmentationConfigError):
        get_segment_name("Unknown", "High")


def test_invalid_segment_description():
    with pytest.raises(SegmentationConfigError):
        get_segment_description("Low", "Unknown")


# ========================================
# 5. Visualization configuration tests
# ========================================

def test_default_2d_features():
    assert get_default_visualization_features(2) == (
        list(DEFAULT_2D_FEATURES)
    )


def test_default_3d_features():
    assert get_default_visualization_features(3) == (
        list(DEFAULT_3D_FEATURES)
    )


def test_valid_2d_features():
    assert validate_visualization_features(
        DEFAULT_2D_FEATURES,
        2
    )


def test_valid_3d_features():
    assert validate_visualization_features(
        DEFAULT_3D_FEATURES,
        3
    )


def test_duplicate_features():
    with pytest.raises(SegmentationConfigError):
        validate_visualization_features(
            ["Age", "Age"],
            2
        )


def test_unsupported_features():
    with pytest.raises(SegmentationConfigError):
        validate_visualization_features(
            ["Age", "CustomerID"],
            2
        )


def test_incorrect_feature_count():
    with pytest.raises(SegmentationConfigError):
        validate_visualization_features(
            ["Age"],
            2
        )


@pytest.mark.parametrize(
    "dimensions",
    [0, 1, 4, True, 2.0, "2", None]
)
def test_invalid_dimensions(dimensions):
    with pytest.raises(SegmentationConfigError):
        get_default_visualization_features(dimensions)


# ========================================
# 6. Configuration summary tests
# ========================================

def test_configuration_summary():
    config = get_segmentation_configuration()

    assert config["min_clusters"] == 2
    assert config["max_clusters"] == 10
    assert len(config["segment_name_rules"]) == 9


def test_configuration_independence():
    config = get_segmentation_configuration()

    config["cluster_colors"].clear()
    config["segment_name_rules"].clear()

    assert len(CLUSTER_COLORS) == 10
    assert len(SEGMENT_NAME_RULES) == 9


def test_default_features_independence():
    features = get_default_visualization_features(2)
    features.clear()

    assert len(DEFAULT_2D_FEATURES) == 2
