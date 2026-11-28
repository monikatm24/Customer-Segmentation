
import numpy as np
import pytest

from src.data_loader import load_default_dataset

from src.feature_selection import (
    get_available_features,
    get_recommended_features,
    validate_feature_selection,
    prepare_feature_matrix,
    get_feature_statistics,
    FeatureSelectionError
)


def test_available_features():

    df = load_default_dataset()

    assert get_available_features(df) == [
        "Age",
        "Annual Income (k$)",
        "Spending Score (1-100)"
    ]


def test_recommended_features():

    df = load_default_dataset()

    assert get_recommended_features(df) == [
        "Annual Income (k$)",
        "Spending Score (1-100)"
    ]


def test_two_dimensional_matrix():

    df = load_default_dataset()

    features = get_recommended_features(df)

    matrix = prepare_feature_matrix(
        df,
        features
    )

    assert matrix.shape == (200, 2)
    assert matrix.columns.tolist() == features


def test_three_dimensional_matrix():

    df = load_default_dataset()

    matrix = prepare_feature_matrix(
        df,
        get_available_features(df)
    )

    assert matrix.shape == (200, 3)


def test_insufficient_features():

    df = load_default_dataset()

    result = validate_feature_selection(
        df,
        ["Age"]
    )

    assert result["is_valid"] is False


@pytest.mark.parametrize(
    "feature",
    ["CustomerID", "Gender", "Unknown"]
)
def test_unsupported_features(feature):

    df = load_default_dataset()

    result = validate_feature_selection(
        df,
        ["Age", feature]
    )

    assert result["is_valid"] is False


def test_duplicate_features():

    df = load_default_dataset()

    result = validate_feature_selection(
        df,
        ["Age", "Age"]
    )

    assert result["is_valid"] is False


def test_constant_feature():

    df = load_default_dataset().copy()

    df["Age"] = 25

    result = validate_feature_selection(
        df,
        ["Age", "Annual Income (k$)"]
    )

    assert result["is_valid"] is False


def test_non_finite_feature():

    df = load_default_dataset().copy()

    df["Age"] = df["Age"].astype(float)

    df.loc[0, "Age"] = np.inf

    result = validate_feature_selection(
        df,
        ["Age", "Annual Income (k$)"]
    )

    assert result["is_valid"] is False


def test_invalid_matrix_raises_error():

    df = load_default_dataset()

    with pytest.raises(FeatureSelectionError):

        prepare_feature_matrix(
            df,
            ["CustomerID"]
        )


def test_insufficient_distinct_combinations():

    df = load_default_dataset().iloc[:3].copy()

    df["Age"] = [20, 30, 20]

    df["Annual Income (k$)"] = [50, 60, 50]

    with pytest.raises(FeatureSelectionError):

        prepare_feature_matrix(
            df,
            ["Age", "Annual Income (k$)"]
        )


def test_feature_statistics():

    df = load_default_dataset()

    statistics = get_feature_statistics(
        df,
        get_recommended_features(df)
    )

    assert len(statistics) == 2

    assert statistics.columns.tolist() == [
        "Feature",
        "Minimum",
        "Maximum",
        "Mean",
        "Median",
        "Std. Deviation"
    ]
