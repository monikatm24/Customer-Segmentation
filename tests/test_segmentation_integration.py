
"""End-to-end integration tests for customer segmentation."""

from io import BytesIO

import numpy as np
import pandas as pd
import pytest
import plotly.graph_objects as go

from src.data_loader import load_default_dataset
from src.preprocessing import clean_dataset
from src.model_training import run_model_training
from src.segment_naming import run_segment_naming
from src.segment_charts import run_segment_charts
from src.segment_filters import run_segment_filtering

from src.cluster_visualization import (
    run_2d_visualization
)

from src.cluster_visualization_3d import (
    run_3d_visualization
)

from src.segmentation_config import (
    CUSTOMER_ID_COLUMN,
    CLUSTER_COLUMN,
    SEGMENT_NAME_COLUMN,
    AGE_COLUMN,
    INCOME_COLUMN,
    SPENDING_COLUMN,
    GENDER_COLUMN
)


@pytest.fixture(scope="module")
def cleaned_dataset():

    df = load_default_dataset()

    cleaned, report = clean_dataset(df)

    return cleaned


@pytest.fixture(scope="module")
def trained_result(cleaned_dataset):

    return run_model_training(
        cleaned_dataset,
        features=[INCOME_COLUMN, SPENDING_COLUMN],
        mode="manual",
        manual_k=5
    )


@pytest.fixture(scope="module")
def segmented_dataset(trained_result):

    return trained_result["segmented_dataset"]


@pytest.fixture(scope="module")
def naming_result(segmented_dataset):

    return run_segment_naming(segmented_dataset)


@pytest.fixture(scope="module")
def chart_result(segmented_dataset):

    return run_segment_charts(segmented_dataset)


# 1. Dataset and model integration

def test_training_success(trained_result):

    assert trained_result["status"] == "success"

    assert trained_result["selected_k"] == 5


def test_all_customers_segmented(
    cleaned_dataset,
    segmented_dataset
):

    assert len(segmented_dataset) == len(cleaned_dataset)

    assert segmented_dataset[CLUSTER_COLUMN].notna().all()


def test_customer_ids_preserved(
    cleaned_dataset,
    segmented_dataset
):

    assert segmented_dataset[
        CUSTOMER_ID_COLUMN
    ].tolist() == cleaned_dataset[
        CUSTOMER_ID_COLUMN
    ].tolist()


def test_cluster_count(segmented_dataset):

    assert segmented_dataset[CLUSTER_COLUMN].nunique() == 5


def test_pipeline_predictions_match(
    cleaned_dataset,
    trained_result
):

    features = trained_result["features"]

    predictions = trained_result["pipeline"].predict(
        cleaned_dataset[features].astype(float)
    )

    np.testing.assert_array_equal(
        predictions,
        trained_result["labels"]
    )


def test_model_quality_values(segmented_dataset):

    assert np.isfinite(
        segmented_dataset["Distance to Centroid"]
    ).all()

    assert (
        segmented_dataset["Distance to Centroid"] >= 0
    ).all()

    assert segmented_dataset[
        "Silhouette Score"
    ].between(-1, 1).all()


# 2. Dynamic segment naming

def test_all_customers_named(naming_result):

    named = naming_result["named_dataset"]

    assert named[SEGMENT_NAME_COLUMN].notna().all()

    assert named[SEGMENT_NAME_COLUMN].nunique() == 5


def test_segment_names_consistent(naming_result):

    named = naming_result["named_dataset"]

    mapping = naming_result["segment_mapping"]

    expected = named[CLUSTER_COLUMN].map(mapping)

    assert expected.eq(
        named[SEGMENT_NAME_COLUMN]
    ).all()


def test_segment_population_total(
    naming_result,
    cleaned_dataset
):

    assert naming_result["segments"][
        "Customers"
    ].sum() == len(cleaned_dataset)


# 3. Visualization integration

def test_2d_visualization(trained_result):

    result = run_2d_visualization(
        trained_result["segmented_dataset"],
        original_centroids=trained_result[
            "original_centroids"
        ]
    )

    assert isinstance(result["figure"], go.Figure)

    assert len(result["figure"].data) > 0


def test_3d_visualization(trained_result):

    result = run_3d_visualization(
        trained_result["segmented_dataset"],
        original_centroids=trained_result[
            "original_centroids"
        ]
    )

    assert isinstance(result["figure"], go.Figure)

    assert len(result["figure"].data) > 0


def test_visualization_cluster_consistency(
    segmented_dataset
):

    result_2d = run_2d_visualization(
        segmented_dataset
    )

    result_3d = run_3d_visualization(
        segmented_dataset
    )

    assert (
        result_2d["summary"]["cluster_counts"]
        == result_3d["summary"]["cluster_counts"]
    )


# 4. Segment analytics integration

def test_all_charts_generated(chart_result):

    assert len(chart_result["charts"]) == 8

    for figure in chart_result["charts"].values():

        assert isinstance(figure, go.Figure)

        assert len(figure.data) > 0


def test_chart_names_match_naming(
    chart_result,
    naming_result
):

    assert (
        chart_result["segment_mapping"]
        == naming_result["segment_mapping"]
    )


def test_chart_statistics_match_dataset(
    chart_result,
    segmented_dataset
):

    expected = segmented_dataset.groupby(
        CLUSTER_COLUMN
    )[INCOME_COLUMN].mean().sort_index()

    actual = chart_result["summary"].set_index(
        CLUSTER_COLUMN
    )["Average_Income"].sort_index()

    np.testing.assert_allclose(
        actual.to_numpy(),
        expected.to_numpy()
    )


# 5. Filtering and export integration

def test_combined_customer_filters(segmented_dataset):

    result = run_segment_filtering(
        segmented_dataset,
        genders=["Female"],
        age_range=(20, 40)
    )

    filtered = result["filtered_customers"]

    expected = segmented_dataset.loc[
        (segmented_dataset[GENDER_COLUMN] == "Female")
        & segmented_dataset[AGE_COLUMN].between(20, 40)
    ]

    assert set(filtered[CUSTOMER_ID_COLUMN]) == set(
        expected[CUSTOMER_ID_COLUMN]
    )


def test_filtering_preserves_segment_names(
    segmented_dataset,
    naming_result
):

    result = run_segment_filtering(
        segmented_dataset,
        age_range=(20, 40)
    )

    filtered = result["filtered_customers"]

    expected = filtered[CLUSTER_COLUMN].map(
        naming_result["segment_mapping"]
    )

    assert expected.eq(
        filtered[SEGMENT_NAME_COLUMN]
    ).all()


def test_csv_exports(segmented_dataset):

    result = run_segment_filtering(
        segmented_dataset,
        genders=["Female"]
    )

    complete = pd.read_csv(
        BytesIO(result["complete_csv"])
    )

    filtered = pd.read_csv(
        BytesIO(result["filtered_csv"])
    )

    assert len(complete) == len(segmented_dataset)

    assert len(filtered) == len(
        result["filtered_customers"]
    )

    assert SEGMENT_NAME_COLUMN in complete.columns

    assert (filtered[GENDER_COLUMN] == "Female").all()


def test_empty_search(segmented_dataset):

    result = run_segment_filtering(
        segmented_dataset,
        query="NON_EXISTENT_CUSTOMER_123456"
    )

    assert result["filtered_customers"].empty

    assert result["summary"]["matching_customers"] == 0

    assert len(result["all_customers"]) == len(
        segmented_dataset
    )


# 6. Alternative model configurations

@pytest.mark.parametrize("k", [2, 3, 7])
def test_different_cluster_counts(cleaned_dataset, k):

    trained = run_model_training(
        cleaned_dataset,
        features=[INCOME_COLUMN, SPENDING_COLUMN],
        mode="manual",
        manual_k=k
    )

    named = run_segment_naming(
        trained["segmented_dataset"]
    )

    assert len(named["segments"]) == k

    assert len(named["named_dataset"]) == len(
        cleaned_dataset
    )


def test_three_feature_model(cleaned_dataset):

    trained = run_model_training(
        cleaned_dataset,
        features=[
            AGE_COLUMN,
            INCOME_COLUMN,
            SPENDING_COLUMN
        ],
        mode="manual",
        manual_k=5
    )

    visualization = run_3d_visualization(
        trained["segmented_dataset"],
        original_centroids=trained["original_centroids"]
    )

    assert len(trained["features"]) == 3

    assert isinstance(
        visualization["figure"],
        go.Figure
    )


# 7. Data integrity

def test_segmentation_does_not_modify_data(
    segmented_dataset
):

    original = segmented_dataset.copy(deep=True)

    run_segment_naming(segmented_dataset)

    run_segment_charts(segmented_dataset)

    run_segment_filtering(
        segmented_dataset,
        genders=["Female"]
    )

    pd.testing.assert_frame_equal(
        original,
        segmented_dataset
    )
