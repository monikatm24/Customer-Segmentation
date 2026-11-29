
import pytest

from sklearn.cluster import KMeans

from src.data_loader import (
    NUMERICAL_FEATURES,
    DEFAULT_CLUSTERING_FEATURES
)

from src.ml_config import (
    BASE_DIR,
    MODEL_DIR,
    MODEL_PATH,
    MODEL_FILENAME,
    MODEL_FORMAT_VERSION,
    MODEL_NAME,
    LEARNING_TYPE,
    SCALING_METHOD,
    DISTANCE_METRIC,
    SUPPORTED_FEATURES,
    DEFAULT_FEATURES,
    EXCLUDED_FEATURES,
    MIN_FEATURES,
    MAX_FEATURES,
    MIN_TRAINING_SAMPLES,
    MIN_CLUSTERS,
    MAX_CLUSTERS,
    DEFAULT_CLUSTERS,
    RANDOM_STATE,
    KMEANS_INIT,
    KMEANS_N_INIT,
    KMEANS_MAX_ITER,
    KMEANS_TOL,
    KMEANS_ALGORITHM,
    EVALUATION_METRICS,
    get_kmeans_params,
    get_valid_cluster_range,
    get_ml_configuration
)


# ========================================
# Test 1: Project directory
# ========================================

def test_project_directory():

    assert BASE_DIR.exists()

    assert (BASE_DIR / "app.py").exists()


# ========================================
# Test 2: Model directory configuration
# ========================================

def test_model_directory():

    assert MODEL_DIR == BASE_DIR / "models"


# ========================================
# Test 3: Model file configuration
# ========================================

def test_model_path():

    assert MODEL_PATH.parent == MODEL_DIR

    assert MODEL_PATH.name == MODEL_FILENAME

    assert MODEL_PATH.suffix == ".joblib"


# ========================================
# Test 4: Model format version
# ========================================

def test_model_format_version():

    assert MODEL_FORMAT_VERSION == 1


# ========================================
# Test 5: Algorithm configuration
# ========================================

def test_algorithm_configuration():

    assert MODEL_NAME == "K-Means Clustering"

    assert LEARNING_TYPE == "Unsupervised Learning"

    assert SCALING_METHOD == "StandardScaler"

    assert DISTANCE_METRIC == "euclidean"


# ========================================
# Test 6: Supported features
# ========================================

def test_supported_features():

    assert list(SUPPORTED_FEATURES) == (
        NUMERICAL_FEATURES
    )

    assert len(SUPPORTED_FEATURES) == 3


# ========================================
# Test 7: Default clustering features
# ========================================

def test_default_features():

    assert list(DEFAULT_FEATURES) == (
        DEFAULT_CLUSTERING_FEATURES
    )

    assert DEFAULT_FEATURES == (
        "Annual Income (k$)",
        "Spending Score (1-100)"
    )


# ========================================
# Test 8: Excluded features
# ========================================

def test_excluded_features():

    assert "CustomerID" in EXCLUDED_FEATURES

    assert "Gender" in EXCLUDED_FEATURES

    assert not set(EXCLUDED_FEATURES).intersection(
        SUPPORTED_FEATURES
    )


# ========================================
# Test 9: Feature limits
# ========================================

def test_feature_limits():

    assert MIN_FEATURES == 2

    assert MAX_FEATURES == 3

    assert MIN_TRAINING_SAMPLES == 3


# ========================================
# Test 10: Cluster limits
# ========================================

def test_cluster_limits():

    assert MIN_CLUSTERS == 2

    assert MAX_CLUSTERS == 10

    assert MIN_CLUSTERS <= DEFAULT_CLUSTERS

    assert DEFAULT_CLUSTERS <= MAX_CLUSTERS


# ========================================
# Test 11: Reproducibility settings
# ========================================

def test_reproducibility_settings():

    assert RANDOM_STATE == 42

    assert KMEANS_INIT == "k-means++"

    assert KMEANS_N_INIT == 10


# ========================================
# Test 12: Convergence settings
# ========================================

def test_convergence_settings():

    assert KMEANS_MAX_ITER == 300

    assert KMEANS_TOL == 0.0001

    assert KMEANS_ALGORITHM == "lloyd"


# ========================================
# Test 13: Evaluation metrics
# ========================================

def test_evaluation_metrics():

    assert EVALUATION_METRICS == (
        "inertia",
        "silhouette_score"
    )


# ========================================
# Test 14: Default K-Means parameters
# ========================================

def test_default_kmeans_params():

    params = get_kmeans_params()

    assert params["n_clusters"] == 5

    assert params["init"] == "k-means++"

    assert params["n_init"] == 10

    assert params["max_iter"] == 300

    assert params["tol"] == 0.0001

    assert params["random_state"] == 42

    assert params["algorithm"] == "lloyd"


# ========================================
# Tests 15-17: Valid custom cluster counts
# ========================================

@pytest.mark.parametrize(
    "n_clusters",
    [2, 4, 10]
)
def test_valid_custom_cluster_counts(n_clusters):

    params = get_kmeans_params(n_clusters)

    assert params["n_clusters"] == n_clusters


# ========================================
# Tests 18-25: Invalid cluster counts
# ========================================

@pytest.mark.parametrize(
    "n_clusters",
    [0, 1, -1, 11, 2.5, "5", None, True]
)
def test_invalid_cluster_counts(n_clusters):

    with pytest.raises(ValueError):

        get_kmeans_params(n_clusters)


# ========================================
# Test 26: Scikit-learn compatibility
# ========================================

def test_sklearn_kmeans_compatibility():

    params = get_kmeans_params(5)

    model = KMeans(**params)

    model_params = model.get_params()

    for key, value in params.items():

        assert model_params[key] == value


# ========================================
# Test 27: Default dataset cluster range
# ========================================

def test_default_dataset_cluster_range():

    result = get_valid_cluster_range(200)

    assert result == list(range(2, 11))


# ========================================
# Test 28: Small dataset cluster range
# ========================================

def test_small_dataset_cluster_range():

    result = get_valid_cluster_range(5)

    assert result == [2, 3, 4]


# ========================================
# Test 29: Minimum dataset size
# ========================================

def test_minimum_dataset_size():

    result = get_valid_cluster_range(3)

    assert result == [2]


# ========================================
# Test 30: Distinct sample limitation
# ========================================

def test_distinct_sample_limitation():

    result = get_valid_cluster_range(
        n_samples=20,
        n_unique_samples=4
    )

    assert result == [2, 3, 4]


# ========================================
# Test 31: Maximum cluster limitation
# ========================================

def test_maximum_cluster_limitation():

    result = get_valid_cluster_range(
        n_samples=1000,
        n_unique_samples=500
    )

    assert result == list(range(2, 11))


# ========================================
# Tests 32-38: Invalid sample counts
# ========================================

@pytest.mark.parametrize(
    "n_samples",
    [0, 1, 2, -5, 3.5, "200", True]
)
def test_invalid_sample_counts(n_samples):

    with pytest.raises(ValueError):

        get_valid_cluster_range(n_samples)


# ========================================
# Tests 39-45: Invalid distinct counts
# ========================================

@pytest.mark.parametrize(
    "n_unique_samples",
    [0, 1, 2, 21, 3.5, "4", True]
)
def test_invalid_distinct_counts(
    n_unique_samples
):

    with pytest.raises(ValueError):

        get_valid_cluster_range(
            n_samples=20,
            n_unique_samples=n_unique_samples
        )


# ========================================
# Test 46: Configuration summary
# ========================================

def test_configuration_summary():

    config = get_ml_configuration()

    assert config["model_name"] == MODEL_NAME

    assert config["learning_type"] == LEARNING_TYPE

    assert config["scaling_method"] == SCALING_METHOD

    assert config["random_state"] == RANDOM_STATE

    assert config["default_features"] == (
        list(DEFAULT_FEATURES)
    )

    assert config["evaluation_metrics"] == (
        list(EVALUATION_METRICS)
    )

    assert config["model_path"] == str(MODEL_PATH)


# ========================================
# Test 47: Parameter dictionary independence
# ========================================

def test_parameter_dictionary_independence():

    first_params = get_kmeans_params()

    first_params["random_state"] = 100

    second_params = get_kmeans_params()

    assert second_params["random_state"] == 42


# ========================================
# Test 48: Configuration independence
# ========================================

def test_configuration_independence():

    first_config = get_ml_configuration()

    first_config["default_features"].append(
        "Invalid Feature"
    )

    second_config = get_ml_configuration()

    assert "Invalid Feature" not in (
        second_config["default_features"]
    )

    assert len(second_config["default_features"]) == 2
