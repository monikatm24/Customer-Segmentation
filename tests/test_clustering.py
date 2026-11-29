
import numpy as np
import pandas as pd
import pytest

from sklearn.cluster import KMeans
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.data_loader import load_default_dataset
from src.preprocessing import clean_dataset

from src.ml_config import DEFAULT_FEATURES

from src.ml_preprocessing import (
    prepare_ml_data,
    prepare_prediction_features
)

from src.clustering import (
    ClusteringError,
    validate_cluster_count,
    fit_kmeans,
    get_cluster_centroids,
    assign_customer_clusters,
    get_cluster_summary,
    get_customer_distances,
    get_clustering_metrics,
    build_fitted_pipeline,
    train_kmeans
)


# ========================================
# Synthetic dataset with three clear groups
# ========================================

@pytest.fixture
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


@pytest.fixture
def prepared_data(sample_customers):

    return prepare_ml_data(
        sample_customers
    )


@pytest.fixture
def trained_result(sample_customers):

    return train_kmeans(

        sample_customers,

        n_clusters=3
    )


# ========================================
# Tests 1-3: Valid cluster counts
# ========================================

@pytest.mark.parametrize(
    "n_clusters",
    [2, 3, 5]
)
def test_valid_cluster_counts(n_clusters):

    assert validate_cluster_count(

        n_clusters,

        [2, 3, 4, 5]

    ) is True


# ========================================
# Tests 4-10: Invalid cluster counts
# ========================================

@pytest.mark.parametrize(
    "n_clusters",
    [0, 1, -1, 11, 2.5, "3", True]
)
def test_invalid_cluster_counts(n_clusters):

    with pytest.raises(ClusteringError):

        validate_cluster_count(

            n_clusters,

            [2, 3, 4, 5]
        )


# ========================================
# Test 11: Dataset-aware cluster validation
# ========================================

def test_dataset_aware_cluster_validation():

    with pytest.raises(ClusteringError):

        validate_cluster_count(

            5,

            [2, 3]
        )


# ========================================
# Test 12: Actual K-Means model
# ========================================

def test_kmeans_model_type(prepared_data):

    model = fit_kmeans(

        prepared_data["scaled_matrix"],

        3
    )

    assert isinstance(model, KMeans)


# ========================================
# Test 13: Model configuration
# ========================================

def test_model_configuration(trained_result):

    model = trained_result["model"]

    assert model.n_clusters == 3

    assert model.random_state == 42

    assert model.init == "k-means++"

    assert model.n_init == 10

    assert model.max_iter == 300


# ========================================
# Test 14: Fitted model attributes
# ========================================

def test_fitted_model_attributes(trained_result):

    model = trained_result["model"]

    assert hasattr(model, "labels_")

    assert hasattr(model, "cluster_centers_")

    assert hasattr(model, "inertia_")

    assert hasattr(model, "n_iter_")


# ========================================
# Test 15: Empty training matrix
# ========================================

def test_empty_training_matrix():

    with pytest.raises(ClusteringError):

        fit_kmeans(

            pd.DataFrame(),

            2
        )


# ========================================
# Test 16: Non-finite training values
# ========================================

def test_nonfinite_training_matrix():

    matrix = pd.DataFrame({

        "A": [1.0, np.nan, 3.0],

        "B": [4.0, 5.0, 6.0]
    })

    with pytest.raises(ClusteringError):

        fit_kmeans(matrix, 2)


# ========================================
# Test 17: Too many clusters
# ========================================

def test_too_many_clusters(prepared_data):

    matrix = prepared_data[
        "scaled_matrix"
    ].iloc[:3]

    with pytest.raises(ClusteringError):

        fit_kmeans(matrix, 3)


# ========================================
# Test 18: Insufficient distinct combinations
# ========================================

def test_insufficient_distinct_combinations():

    matrix = pd.DataFrame({

        "A": [1.0, 1.0, 2.0, 2.0],

        "B": [3.0, 3.0, 4.0, 4.0]
    })

    with pytest.raises(ClusteringError):

        fit_kmeans(matrix, 3)


# ========================================
# Test 19: Label count
# ========================================

def test_cluster_label_count(trained_result):

    assert len(
        trained_result["labels"]
    ) == 9


# ========================================
# Test 20: Label range
# ========================================

def test_cluster_label_range(trained_result):

    assert set(
        trained_result["labels"]
    ) == {0, 1, 2}


# ========================================
# Test 21: Integer labels
# ========================================

def test_integer_cluster_labels(trained_result):

    assert np.issubdtype(

        trained_result["labels"].dtype,

        np.integer
    )


# ========================================
# Test 22: Synthetic group recovery
# ========================================

def test_synthetic_group_recovery(trained_result):

    labels = trained_result["labels"]

    assert len(set(labels[:3])) == 1

    assert len(set(labels[3:6])) == 1

    assert len(set(labels[6:9])) == 1

    assert len({

        labels[0],

        labels[3],

        labels[6]

    }) == 3


# ========================================
# Test 23: Segmented dataset dimensions
# ========================================

def test_segmented_dataset_dimensions(
    trained_result
):

    segmented = trained_result[
        "segmented_dataset"
    ]

    assert segmented.shape == (9, 7)

    assert "Cluster" in segmented.columns

    assert "Distance to Centroid" in (
        segmented.columns
    )


# ========================================
# Test 24: Original dataset unchanged
# ========================================

def test_original_dataset_unchanged(
    sample_customers
):

    original = sample_customers.copy(
        deep=True
    )

    train_kmeans(

        sample_customers,

        n_clusters=3
    )

    pd.testing.assert_frame_equal(

        sample_customers,

        original
    )


# ========================================
# Test 25: Original columns preserved
# ========================================

def test_original_columns_preserved(
    sample_customers,
    trained_result
):

    segmented = trained_result[
        "segmented_dataset"
    ]

    pd.testing.assert_frame_equal(

        segmented[sample_customers.columns],

        sample_customers
    )


# ========================================
# Test 26: Cluster assignment consistency
# ========================================

def test_cluster_assignment_consistency(
    trained_result
):

    np.testing.assert_array_equal(

        trained_result[
            "segmented_dataset"
        ]["Cluster"].to_numpy(),

        trained_result["labels"]
    )


# ========================================
# Test 27: Incorrect label count
# ========================================

def test_incorrect_label_count(
    sample_customers
):

    with pytest.raises(ClusteringError):

        assign_customer_clusters(

            sample_customers,

            [0, 1, 2]
        )


# ========================================
# Test 28: Invalid label dimensions
# ========================================

def test_invalid_label_dimensions(
    sample_customers
):

    labels = np.zeros(
        (9, 1),
        dtype=int
    )

    with pytest.raises(ClusteringError):

        assign_customer_clusters(

            sample_customers,

            labels
        )


# ========================================
# Test 29: Noninteger labels
# ========================================

def test_noninteger_labels(sample_customers):

    labels = np.ones(9) * 1.5

    with pytest.raises(ClusteringError):

        assign_customer_clusters(

            sample_customers,

            labels
        )


# ========================================
# Test 30: Negative labels
# ========================================

def test_negative_labels(sample_customers):

    labels = np.full(9, -1)

    with pytest.raises(ClusteringError):

        assign_customer_clusters(

            sample_customers,

            labels
        )


# ========================================
# Test 31: Scaled centroid dimensions
# ========================================

def test_scaled_centroid_dimensions(
    trained_result
):

    centroids = trained_result[
        "scaled_centroids"
    ]

    assert centroids.shape == (3, 2)


# ========================================
# Test 32: Original centroid dimensions
# ========================================

def test_original_centroid_dimensions(
    trained_result
):

    centroids = trained_result[
        "original_centroids"
    ]

    assert centroids.shape == (3, 2)


# ========================================
# Test 33: Centroid feature names
# ========================================

def test_centroid_feature_names(trained_result):

    assert list(

        trained_result[
            "original_centroids"
        ].columns

    ) == list(DEFAULT_FEATURES)


# ========================================
# Test 34: Centroid inverse scaling
# ========================================

def test_centroid_inverse_scaling(
    trained_result
):

    expected = trained_result[
        "scaler"
    ].inverse_transform(

        trained_result[
            "scaled_centroids"
        ]
    )

    np.testing.assert_allclose(

        trained_result[
            "original_centroids"
        ].to_numpy(),

        expected
    )


# ========================================
# Test 35: Centroids equal group means
# ========================================

def test_centroids_equal_group_means(
    trained_result
):

    segmented = trained_result[
        "segmented_dataset"
    ]

    expected = segmented.groupby(
        "Cluster"
    )[list(DEFAULT_FEATURES)].mean()

    actual = trained_result[
        "original_centroids"
    ]

    np.testing.assert_allclose(

        actual.to_numpy(),

        expected.to_numpy(),

        atol=1e-8
    )


# ========================================
# Test 36: Known synthetic centroids
# ========================================

def test_known_synthetic_centroids(
    trained_result
):

    actual = trained_result[
        "original_centroids"
    ].sort_values(

        "Annual Income (k$)"
    )

    expected = [

        [22, 22],

        [62, 52],

        [102, 82]
    ]

    np.testing.assert_allclose(

        actual.to_numpy(),

        expected,

        atol=1e-8
    )


# ========================================
# Test 37: Cluster summary structure
# ========================================

def test_cluster_summary_structure(
    trained_result
):

    summary = trained_result[
        "cluster_summary"
    ]

    assert list(summary.columns) == [

        "Cluster",

        "Customers",

        "Percentage"
    ]

    assert len(summary) == 3


# ========================================
# Test 38: Cluster size totals
# ========================================

def test_cluster_size_totals(trained_result):

    summary = trained_result[
        "cluster_summary"
    ]

    assert summary["Customers"].sum() == 9

    assert summary["Customers"].eq(3).all()


# ========================================
# Test 39: Cluster percentage totals
# ========================================

def test_cluster_percentage_totals(
    trained_result
):

    summary = trained_result[
        "cluster_summary"
    ]

    assert summary["Percentage"].sum() == (
        pytest.approx(100, abs=0.02)
    )


# ========================================
# Test 40: Missing cluster column
# ========================================

def test_missing_cluster_column(
    sample_customers
):

    with pytest.raises(ClusteringError):

        get_cluster_summary(
            sample_customers
        )


# ========================================
# Test 41: Empty segmented dataset
# ========================================

def test_empty_segmented_dataset():

    df = pd.DataFrame(
        columns=["Cluster"]
    )

    with pytest.raises(ClusteringError):

        get_cluster_summary(df)


# ========================================
# Test 42: Distance matrix dimensions
# ========================================

def test_distance_matrix_dimensions(
    trained_result
):

    distances = trained_result[
        "customer_distances"
    ]

    assert distances.shape == (9, 3)


# ========================================
# Test 43: Nonnegative distances
# ========================================

def test_nonnegative_distances(
    trained_result
):

    distances = trained_result[
        "customer_distances"
    ]

    assert (

        distances.to_numpy() >= 0

    ).all()


# ========================================
# Test 44: Nearest centroid assignments
# ========================================

def test_nearest_centroid_assignments(
    trained_result
):

    nearest = trained_result[
        "customer_distances"
    ].to_numpy().argmin(axis=1)

    np.testing.assert_array_equal(

        nearest,

        trained_result["labels"]
    )


# ========================================
# Test 45: Euclidean distance formula
# ========================================

def test_euclidean_distance_formula(
    trained_result
):

    customer = trained_result[
        "scaled_matrix"
    ].iloc[0].to_numpy()

    centroid = trained_result[
        "scaled_centroids"
    ].iloc[0].to_numpy()

    expected = np.sqrt(

        np.sum(
            (customer - centroid) ** 2
        )
    )

    actual = trained_result[
        "customer_distances"
    ].iloc[0, 0]

    assert actual == pytest.approx(
        expected
    )


# ========================================
# Test 46: Assigned customer distances
# ========================================

def test_assigned_customer_distances(
    trained_result
):

    expected = trained_result[
        "customer_distances"
    ].min(axis=1).to_numpy()

    actual = trained_result[
        "segmented_dataset"
    ]["Distance to Centroid"].to_numpy()

    np.testing.assert_allclose(

        actual,

        expected
    )


# ========================================
# Test 47: Nonnegative inertia
# ========================================

def test_nonnegative_inertia(trained_result):

    assert trained_result[
        "metrics"
    ]["inertia"] >= 0


# ========================================
# Test 48: Inertia formula verification
# ========================================

def test_inertia_formula(trained_result):

    distances = trained_result[
        "segmented_dataset"
    ]["Distance to Centroid"]

    expected = np.sum(
        distances.to_numpy() ** 2
    )

    actual = trained_result[
        "metrics"
    ]["inertia"]

    assert actual == pytest.approx(

        expected,

        abs=1e-8
    )


# ========================================
# Test 49: Iteration limits
# ========================================

def test_iteration_limits(trained_result):

    metrics = trained_result["metrics"]

    assert 1 <= metrics["n_iterations"]

    assert metrics["n_iterations"] <= (
        metrics["max_iterations"]
    )


# ========================================
# Test 50: Training metrics consistency
# ========================================

def test_training_metrics_consistency(
    trained_result
):

    metrics = trained_result["metrics"]

    assert metrics["n_clusters"] == 3

    assert metrics["actual_clusters"] == 3

    assert metrics["n_samples"] == 9

    assert metrics["n_features"] == 2

    assert metrics["random_state"] == 42


# ========================================
# Test 51: Fitted pipeline type
# ========================================

def test_pipeline_type(trained_result):

    assert isinstance(

        trained_result["pipeline"],

        Pipeline
    )


# ========================================
# Test 52: Pipeline components
# ========================================

def test_pipeline_components(trained_result):

    pipeline = trained_result["pipeline"]

    assert isinstance(

        pipeline.named_steps["scaler"],

        StandardScaler
    )

    assert isinstance(

        pipeline.named_steps["kmeans"],

        KMeans
    )


# ========================================
# Test 53: Pipeline training predictions
# ========================================

def test_pipeline_training_predictions(
    trained_result
):

    predictions = trained_result[
        "pipeline"
    ].predict(

        trained_result[
            "original_matrix"
        ]
    )

    np.testing.assert_array_equal(

        predictions,

        trained_result["labels"]
    )


# ========================================
# Test 54: New customer prediction
# ========================================

def test_new_customer_prediction(
    trained_result
):

    customer = {

        "Annual Income (k$)": 22,

        "Spending Score (1-100)": 22
    }

    matrix = prepare_prediction_features(

        customer,

        trained_result["scaler"]
    )

    prediction = trained_result[
        "pipeline"
    ].predict(matrix)

    assert len(prediction) == 1

    assert prediction[0] == (
        trained_result["labels"][0]
    )


# ========================================
# Test 55: Pipeline distance consistency
# ========================================

def test_pipeline_distance_consistency(
    trained_result
):

    distances = trained_result[
        "pipeline"
    ].transform(

        trained_result["original_matrix"]
    )

    np.testing.assert_allclose(

        distances,

        trained_result[
            "customer_distances"
        ].to_numpy()
    )


# ========================================
# Test 56: Reproducible training
# ========================================

def test_reproducible_training(
    sample_customers
):

    first = train_kmeans(

        sample_customers,

        n_clusters=3
    )

    second = train_kmeans(

        sample_customers,

        n_clusters=3
    )

    np.testing.assert_array_equal(

        first["labels"],

        second["labels"]
    )

    np.testing.assert_allclose(

        first["scaled_centroids"].to_numpy(),

        second["scaled_centroids"].to_numpy()
    )


# ========================================
# Test 57: Reproducible inertia
# ========================================

def test_reproducible_inertia(
    sample_customers
):

    first = train_kmeans(

        sample_customers,

        n_clusters=3
    )

    second = train_kmeans(

        sample_customers,

        n_clusters=3
    )

    assert first["metrics"]["inertia"] == (
        pytest.approx(
            second["metrics"]["inertia"]
        )
    )


# ========================================
# Test 58: Three-feature clustering
# ========================================

def test_three_feature_clustering(
    sample_customers
):

    features = [

        "Age",

        "Annual Income (k$)",

        "Spending Score (1-100)"
    ]

    result = train_kmeans(

        sample_customers,

        features=features,

        n_clusters=3
    )

    assert result["scaled_matrix"].shape == (
        9, 3
    )

    assert result[
        "original_centroids"
    ].shape == (3, 3)

    assert result["features"] == features


# ========================================
# Test 59: Custom feature ordering
# ========================================

def test_custom_feature_ordering(
    sample_customers
):

    features = [

        "Spending Score (1-100)",

        "Annual Income (k$)"
    ]

    result = train_kmeans(

        sample_customers,

        features=features,

        n_clusters=3
    )

    assert result["features"] == features

    assert list(

        result[
            "original_centroids"
        ].columns

    ) == features


# ========================================
# Test 60: Row index preservation
# ========================================

def test_row_index_preservation(
    sample_customers
):

    sample_customers.index = [

        10, 20, 30,

        40, 50, 60,

        70, 80, 90
    ]

    result = train_kmeans(

        sample_customers,

        n_clusters=3
    )

    assert result[
        "segmented_dataset"
    ].index.equals(

        sample_customers.index
    )

    assert result[
        "customer_distances"
    ].index.equals(

        sample_customers.index
    )


# ========================================
# Test 61: Invalid training features
# ========================================

def test_invalid_training_features(
    sample_customers
):

    with pytest.raises(ClusteringError):

        train_kmeans(

            sample_customers,

            features=[
                "CustomerID",
                "Age"
            ],

            n_clusters=3
        )


# ========================================
# Test 62: Empty customer dataset
# ========================================

def test_empty_customer_dataset():

    with pytest.raises(ClusteringError):

        train_kmeans(

            pd.DataFrame(),

            n_clusters=3
        )


# ========================================
# Test 63: Invalid dataset-aware K
# ========================================

def test_invalid_dataset_aware_k(
    sample_customers
):

    with pytest.raises(ClusteringError):

        train_kmeans(

            sample_customers,

            n_clusters=9
        )


# ========================================
# Test 64: Minimum supported dataset
# ========================================

def test_minimum_supported_dataset(
    sample_customers
):

    small_df = sample_customers.iloc[
        [0, 3, 6]
    ].copy()

    result = train_kmeans(

        small_df,

        n_clusters=2
    )

    assert result["metrics"]["n_samples"] == 3

    assert result["candidate_clusters"] == [2]

    assert len(result["labels"]) == 3


# ========================================
# Test 65: Complete result structure
# ========================================

def test_complete_result_structure(
    trained_result
):

    expected_keys = {

        "pipeline",

        "model",

        "scaler",

        "features",

        "original_matrix",

        "scaled_matrix",

        "scaling_statistics",

        "candidate_clusters",

        "labels",

        "segmented_dataset",

        "scaled_centroids",

        "original_centroids",

        "cluster_summary",

        "customer_distances",

        "metrics"
    }

    assert set(
        trained_result.keys()
    ) == expected_keys


# ========================================
# Test 66: Actual Mall Customers clustering
# ========================================

def test_default_dataset_clustering():

    raw_df = load_default_dataset()

    cleaned_df, _ = clean_dataset(raw_df)

    result = train_kmeans(

        cleaned_df,

        n_clusters=5
    )

    assert result["metrics"]["n_samples"] == 200

    assert result["metrics"]["n_clusters"] == 5

    assert result["metrics"]["actual_clusters"] == 5

    assert len(result["labels"]) == 200

    assert result[
        "cluster_summary"
    ]["Customers"].sum() == 200

    assert result[
        "original_centroids"
    ].shape == (5, 2)


# ========================================
# Test 67: Actual dataset with three features
# ========================================

def test_default_dataset_three_features():

    raw_df = load_default_dataset()

    cleaned_df, _ = clean_dataset(raw_df)

    result = train_kmeans(

        cleaned_df,

        features=[
            "Age",
            "Annual Income (k$)",
            "Spending Score (1-100)"
        ],

        n_clusters=5
    )

    assert result[
        "scaled_matrix"
    ].shape == (200, 3)

    assert result[
        "original_centroids"
    ].shape == (5, 3)

    assert result["metrics"]["actual_clusters"] == 5


# ========================================
# Test 68: Actual dataset pipeline predictions
# ========================================

def test_default_dataset_pipeline_predictions():

    raw_df = load_default_dataset()

    cleaned_df, _ = clean_dataset(raw_df)

    result = train_kmeans(

        cleaned_df,

        n_clusters=5
    )

    predictions = result[
        "pipeline"
    ].predict(

        result["original_matrix"]
    )

    np.testing.assert_array_equal(

        predictions,

        result["labels"]
    )
