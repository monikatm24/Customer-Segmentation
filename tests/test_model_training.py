
import numpy as np
import pandas as pd
import pytest
import plotly.graph_objects as go

from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score
)

from src.data_loader import load_default_dataset
from src.preprocessing import clean_dataset
from src.filters import get_dataset_signature

from src.model_training import (
    ModelTrainingError,
    CLUSTER_QUALITY_COLUMNS,
    validate_training_configuration,
    resolve_cluster_count,
    evaluate_trained_model,
    build_cluster_quality_table,
    build_evaluation_summary,
    get_training_warnings,
    create_cluster_quality_chart,
    create_customer_distance_chart,
    run_model_training
)


# ========================================
# Fixtures
# ========================================

@pytest.fixture(scope="module")
def sample_customers():

    return pd.DataFrame({

        "CustomerID": list(range(1, 10)),

        "Gender": [
            "Male", "Female", "Male",
            "Female", "Male", "Female",
            "Male", "Female", "Male"
        ],

        "Age": [
            22, 24, 26,
            35, 37, 39,
            48, 50, 52
        ],

        "Annual Income (k$)": [
            20, 22, 24,
            60, 62, 64,
            100, 102, 104
        ],

        "Spending Score (1-100)": [
            20, 22, 24,
            50, 52, 54,
            80, 82, 84
        ]
    })


@pytest.fixture(scope="module")
def automatic_result(sample_customers):

    return run_model_training(
        sample_customers,
        mode="automatic"
    )


@pytest.fixture(scope="module")
def manual_result(sample_customers):

    return run_model_training(
        sample_customers,
        mode="manual",
        manual_k=2
    )


@pytest.fixture(scope="module")
def three_feature_result(sample_customers):

    return run_model_training(

        sample_customers,

        features=[
            "Age",
            "Annual Income (k$)",
            "Spending Score (1-100)"
        ],

        mode="automatic"
    )


@pytest.fixture(scope="module")
def default_result():

    df, _ = clean_dataset(
        load_default_dataset()
    )

    return run_model_training(df)


# ========================================
# Tests 1-16: Configuration validation
# ========================================

def test_automatic_configuration():

    config = validate_training_configuration()

    assert config["mode"] == "automatic"

    assert config["manual_k"] is None


@pytest.mark.parametrize(
    "k",
    [2, 3, 5, 10]
)
def test_valid_manual_configuration(k):

    config = validate_training_configuration(
        mode="manual",
        manual_k=k
    )

    assert config["manual_k"] == k


@pytest.mark.parametrize(
    "mode",
    ["invalid", "auto", "", None]
)
def test_invalid_mode(mode):

    with pytest.raises(ModelTrainingError):

        validate_training_configuration(
            mode=mode
        )


@pytest.mark.parametrize(
    "k",
    [None, 1, 11, 3.5, True]
)
def test_invalid_manual_k(k):

    with pytest.raises(ModelTrainingError):

        validate_training_configuration(
            mode="manual",
            manual_k=k
        )


def test_automatic_rejects_manual_k():

    with pytest.raises(ModelTrainingError):

        validate_training_configuration(
            mode="automatic",
            manual_k=4
        )


def test_invalid_tolerance():

    with pytest.raises(ModelTrainingError):

        validate_training_configuration(
            tolerance=-0.1
        )


# ========================================
# Tests 17-20: Cluster count selection
# ========================================

def test_resolve_automatic_k():

    assert resolve_cluster_count(

        "automatic",
        5,
        [2, 3, 4, 5, 6]

    ) == 5


def test_resolve_manual_k():

    assert resolve_cluster_count(

        "manual",
        5,
        [2, 3, 4, 5, 6],
        manual_k=3

    ) == 3


def test_unavailable_manual_k():

    with pytest.raises(ModelTrainingError):

        resolve_cluster_count(

            "manual",
            3,
            [2, 3, 4],
            manual_k=5
        )


def test_unavailable_recommended_k():

    with pytest.raises(ModelTrainingError):

        resolve_cluster_count(

            "automatic",
            5,
            [2, 3, 4]
        )


# ========================================
# Tests 21-30: Training workflow
# ========================================

def test_training_status(automatic_result):

    assert automatic_result["status"] == "success"


def test_automatic_selection(automatic_result):

    assert automatic_result["selected_k"] == (
        automatic_result["recommended_k"]
    )


def test_synthetic_cluster_count(automatic_result):

    assert automatic_result["selected_k"] == 3


def test_manual_selection(manual_result):

    assert manual_result["selected_k"] == 2


def test_manual_model_cluster_count(manual_result):

    assert manual_result["model"].n_clusters == 2


def test_manual_recommendation_preserved(
    manual_result
):

    assert manual_result["recommended_k"] == 3


def test_fitted_pipeline(automatic_result):

    assert isinstance(
        automatic_result["pipeline"],
        Pipeline
    )


def test_pipeline_predictions(automatic_result):

    predicted = automatic_result[
        "pipeline"
    ].predict(
        automatic_result["original_matrix"]
    )

    np.testing.assert_array_equal(

        predicted,

        automatic_result["labels"]
    )


def test_three_feature_training(
    three_feature_result
):

    assert len(
        three_feature_result["features"]
    ) == 3


def test_three_feature_order(
    three_feature_result
):

    assert three_feature_result["features"] == [

        "Age",

        "Annual Income (k$)",

        "Spending Score (1-100)"
    ]


# ========================================
# Tests 31-38: Evaluation metrics
# ========================================

def test_silhouette_score(automatic_result):

    expected = silhouette_score(

        automatic_result["scaled_matrix"],

        automatic_result["labels"]
    )

    assert automatic_result[
        "metrics"
    ]["silhouette_score"] == pytest.approx(
        expected
    )


def test_davies_bouldin_score(
    automatic_result
):

    expected = davies_bouldin_score(

        automatic_result["scaled_matrix"],

        automatic_result["labels"]
    )

    assert automatic_result[
        "metrics"
    ]["davies_bouldin_index"] == pytest.approx(
        expected
    )


def test_calinski_harabasz_score(
    automatic_result
):

    expected = calinski_harabasz_score(

        automatic_result["scaled_matrix"],

        automatic_result["labels"]
    )

    assert automatic_result[
        "metrics"
    ]["calinski_harabasz_score"] == pytest.approx(
        expected
    )


def test_inertia_consistency(
    automatic_result
):

    assert automatic_result[
        "metrics"
    ]["inertia"] == pytest.approx(

        automatic_result["model"].inertia_
    )


def test_sample_score_count(
    automatic_result
):

    assert len(

        automatic_result[
            "sample_silhouette_scores"
        ]

    ) == 9


def test_sample_score_range(
    automatic_result
):

    scores = automatic_result[
        "sample_silhouette_scores"
    ]

    assert np.all(scores >= -1)

    assert np.all(scores <= 1)


def test_sample_mean_consistency(
    automatic_result
):

    assert np.mean(

        automatic_result[
            "sample_silhouette_scores"
        ]

    ) == pytest.approx(

        automatic_result[
            "metrics"
        ]["silhouette_score"]
    )


def test_invalid_evaluation_input():

    with pytest.raises(ModelTrainingError):

        evaluate_trained_model({})


# ========================================
# Tests 39-46: Cluster quality analysis
# ========================================

def test_quality_columns(
    automatic_result
):

    assert list(

        automatic_result[
            "cluster_quality"
        ].columns

    ) == CLUSTER_QUALITY_COLUMNS


def test_quality_cluster_count(
    automatic_result
):

    assert len(

        automatic_result["cluster_quality"]

    ) == automatic_result["selected_k"]


def test_quality_customer_total(
    automatic_result
):

    assert automatic_result[
        "cluster_quality"
    ]["Customers"].sum() == 9


def test_quality_percentage_total(
    automatic_result
):

    assert automatic_result[
        "cluster_quality"
    ]["Percentage"].sum() == pytest.approx(100)


def test_weighted_silhouette_mean(
    automatic_result
):

    quality = automatic_result[
        "cluster_quality"
    ]

    weighted_mean = np.average(

        quality["Mean Silhouette"],

        weights=quality["Customers"]
    )

    assert weighted_mean == pytest.approx(

        automatic_result[
            "metrics"
        ]["silhouette_score"]
    )


def test_negative_score_count(
    automatic_result
):

    assert automatic_result[
        "cluster_quality"
    ]["Negative Silhouette Customers"].sum() == (

        automatic_result[
            "metrics"
        ]["negative_silhouette_customers"]
    )


def test_invalid_quality_dataframe():

    with pytest.raises(ModelTrainingError):

        build_cluster_quality_table(

            pd.DataFrame(),

            []
        )


def test_invalid_quality_scores(
    automatic_result
):

    with pytest.raises(ModelTrainingError):

        build_cluster_quality_table(

            automatic_result[
                "segmented_dataset"
            ],

            [0.5]
        )


# ========================================
# Tests 47-52: Evaluation summary and charts
# ========================================

def test_evaluation_summary(
    automatic_result
):

    summary = build_evaluation_summary(
        automatic_result["metrics"]
    )

    assert len(summary) == 6

    assert "Value" in summary.columns


def test_quality_chart_type(
    automatic_result
):

    assert isinstance(

        automatic_result[
            "charts"
        ]["cluster_quality"],

        go.Figure
    )


def test_distance_chart_type(
    automatic_result
):

    assert isinstance(

        automatic_result[
            "charts"
        ]["customer_distances"],

        go.Figure
    )


def test_quality_chart_cluster_count(
    automatic_result
):

    fig = automatic_result[
        "charts"
    ]["cluster_quality"]

    assert len(fig.data[0].x) == 3


def test_invalid_quality_chart():

    with pytest.raises(ModelTrainingError):

        create_cluster_quality_chart(

            pd.DataFrame(),

            0.5
        )


def test_invalid_distance_chart():

    with pytest.raises(ModelTrainingError):

        create_customer_distance_chart(
            pd.DataFrame()
        )


# ========================================
# Tests 53-60: Metadata and consistency
# ========================================

def test_metadata_mode(
    automatic_result
):

    assert automatic_result[
        "metadata"
    ]["training_mode"] == "automatic"


def test_metadata_random_state(
    automatic_result
):

    assert automatic_result[
        "metadata"
    ]["random_state"] == 42


def test_metadata_dataset_signature(
    automatic_result,
    sample_customers
):

    assert automatic_result[
        "metadata"
    ]["dataset_signature"] == (

        get_dataset_signature(
            sample_customers
        )
    )


def test_metadata_training_time(
    automatic_result
):

    metadata = automatic_result["metadata"]

    assert metadata[
        "final_training_seconds"
    ] >= 0

    assert metadata[
        "total_workflow_seconds"
    ] >= metadata[
        "final_training_seconds"
    ]


def test_metadata_features(
    automatic_result
):

    assert automatic_result[
        "metadata"
    ]["features"] == automatic_result[
        "features"
    ]


def test_selected_candidate_flag(
    manual_result
):

    comparison = manual_result[
        "candidate_comparison"
    ]

    selected = comparison.loc[

        comparison["Selected for Training"],

        "K"
    ].tolist()

    assert selected == [2]


def test_recommended_candidate_flag(
    manual_result
):

    comparison = manual_result[
        "candidate_comparison"
    ]

    recommended = comparison.loc[

        comparison["Recommended"],

        "K"
    ].tolist()

    assert recommended == [3]


def test_manual_selection_warning(
    manual_result
):

    assert any(

        "differs from" in warning

        for warning in manual_result["warnings"]
    )


# ========================================
# Tests 61-66: Robustness
# ========================================

def test_empty_training_dataset():

    with pytest.raises(ModelTrainingError):

        run_model_training(
            pd.DataFrame()
        )


def test_invalid_training_features(
    sample_customers
):

    with pytest.raises(ModelTrainingError):

        run_model_training(

            sample_customers,

            features=[
                "CustomerID",
                "Age"
            ]
        )


def test_manual_k_exceeds_dataset_limit(
    sample_customers
):

    with pytest.raises(ModelTrainingError):

        run_model_training(

            sample_customers,

            mode="manual",

            manual_k=10
        )


def test_original_dataset_unchanged(
    sample_customers
):

    original = sample_customers.copy(
        deep=True
    )

    run_model_training(
        sample_customers
    )

    pd.testing.assert_frame_equal(

        sample_customers,

        original
    )


def test_training_reproducibility(
    sample_customers,
    automatic_result
):

    repeated = run_model_training(
        sample_customers
    )

    np.testing.assert_array_equal(

        repeated["labels"],

        automatic_result["labels"]
    )


def test_warning_generation(
    automatic_result
):

    metrics = dict(
        automatic_result["metrics"]
    )

    metrics["silhouette_score"] = 0.1

    metrics[
        "negative_silhouette_customers"
    ] = 1

    metrics["reached_iteration_limit"] = True

    warnings = get_training_warnings(

        metrics,

        automatic_result["cluster_quality"],

        selected_k=3,

        recommended_k=3
    )

    assert any(
        "limited" in w for w in warnings
    )

    assert any(
        "negative" in w for w in warnings
    )

    assert any(
        "iteration limit" in w for w in warnings
    )


# ========================================
# Tests 67-74: Actual dataset integration
# ========================================

def test_default_dataset_size(
    default_result
):

    assert default_result[
        "metadata"
    ]["n_samples"] == 200


def test_default_selected_k(
    default_result
):

    assert default_result[
        "selected_k"
    ] in range(2, 11)


def test_default_customer_assignments(
    default_result
):

    assert len(

        default_result[
            "segmented_dataset"
        ]

    ) == 200


def test_default_silhouette_column(
    default_result
):

    assert "Silhouette Score" in (

        default_result[
            "segmented_dataset"
        ].columns
    )


def test_default_pipeline_predictions(
    default_result
):

    predictions = default_result[
        "pipeline"
    ].predict(
        default_result["original_matrix"]
    )

    np.testing.assert_array_equal(

        predictions,

        default_result["labels"]
    )


def test_default_candidate_consistency(
    default_result
):

    comparison = default_result[
        "candidate_comparison"
    ]

    selected = comparison.loc[
        comparison["Selected for Training"]
    ].iloc[0]

    assert selected[
        "Silhouette Score"
    ] == pytest.approx(

        default_result[
            "metrics"
        ]["silhouette_score"]
    )


def test_default_chart_count(
    default_result
):

    assert len(
        default_result["charts"]
    ) == 5


def test_default_metrics_finite(
    default_result
):

    metrics = default_result["metrics"]

    values = [

        metrics["inertia"],

        metrics["silhouette_score"],

        metrics["davies_bouldin_index"],

        metrics["calinski_harabasz_score"]
    ]

    assert np.isfinite(values).all()
