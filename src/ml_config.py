
"""
Centralized machine learning configuration for SegmentIQ.

This module defines reproducible K-Means settings,
supported features, evaluation limits and model paths.
"""

from pathlib import Path

from src.data_loader import (
    NUMERICAL_FEATURES,
    DEFAULT_CLUSTERING_FEATURES
)


# ========================================
# Project directories
# ========================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_DIR = BASE_DIR / "models"

MODEL_FILENAME = "segmentiq_model.joblib"

MODEL_PATH = MODEL_DIR / MODEL_FILENAME

MODEL_FORMAT_VERSION = 1


# ========================================
# Machine learning configuration
# ========================================

MODEL_NAME = "K-Means Clustering"

LEARNING_TYPE = "Unsupervised Learning"

SCALING_METHOD = "StandardScaler"

DISTANCE_METRIC = "euclidean"


# ========================================
# Feature configuration
# ========================================

SUPPORTED_FEATURES = tuple(
    NUMERICAL_FEATURES
)

DEFAULT_FEATURES = tuple(
    DEFAULT_CLUSTERING_FEATURES
)

EXCLUDED_FEATURES = (
    "CustomerID",
    "Gender"
)

MIN_FEATURES = 2

MAX_FEATURES = len(SUPPORTED_FEATURES)

MIN_TRAINING_SAMPLES = 3


# ========================================
# K-Means hyperparameters
# ========================================

RANDOM_STATE = 42

KMEANS_INIT = "k-means++"

KMEANS_N_INIT = 10

KMEANS_MAX_ITER = 300

KMEANS_TOL = 0.0001

KMEANS_ALGORITHM = "lloyd"


# ========================================
# Cluster evaluation configuration
# ========================================

MIN_CLUSTERS = 2

MAX_CLUSTERS = 10

DEFAULT_CLUSTERS = 5

EVALUATION_METRICS = (
    "inertia",
    "silhouette_score"
)


# ========================================
# Model configuration helper
# ========================================

def get_kmeans_params(n_clusters=DEFAULT_CLUSTERS):
    """
    Return parameters compatible with sklearn KMeans.

    Parameters
    ----------
    n_clusters : int
        Number of clusters to create.

    Returns
    -------
    dict
        K-Means constructor parameters.
    """

    if (
        isinstance(n_clusters, bool)
        or not isinstance(n_clusters, int)
    ):
        raise ValueError(
            "Number of clusters must be an integer."
        )

    if not MIN_CLUSTERS <= n_clusters <= MAX_CLUSTERS:
        raise ValueError(
            f"Number of clusters must be between "
            f"{MIN_CLUSTERS} and {MAX_CLUSTERS}."
        )

    return {
        "n_clusters": n_clusters,
        "init": KMEANS_INIT,
        "n_init": KMEANS_N_INIT,
        "max_iter": KMEANS_MAX_ITER,
        "tol": KMEANS_TOL,
        "random_state": RANDOM_STATE,
        "algorithm": KMEANS_ALGORITHM
    }


# ========================================
# Dataset-aware cluster limits
# ========================================

def get_valid_cluster_range(
    n_samples,
    n_unique_samples=None
):
    """
    Return a safe candidate range for cluster evaluation.

    Silhouette evaluation requires:
        2 <= number of labels <= n_samples - 1

    Unique sample count also limits the number
    of meaningful clusters.
    """

    if (
        isinstance(n_samples, bool)
        or not isinstance(n_samples, int)
    ):
        raise ValueError(
            "Sample count must be an integer."
        )

    if n_samples < MIN_TRAINING_SAMPLES:
        raise ValueError(
            f"At least {MIN_TRAINING_SAMPLES} "
            "customer records are required."
        )

    if n_unique_samples is None:
        n_unique_samples = n_samples

    if (
        isinstance(n_unique_samples, bool)
        or not isinstance(n_unique_samples, int)
    ):
        raise ValueError(
            "Unique sample count must be an integer."
        )

    if not 1 <= n_unique_samples <= n_samples:
        raise ValueError(
            "Unique sample count must be between "
            "1 and the total sample count."
        )

    if n_unique_samples < MIN_TRAINING_SAMPLES:
        raise ValueError(
            f"At least {MIN_TRAINING_SAMPLES} "
            "distinct feature combinations are required."
        )

    upper_limit = min(
        MAX_CLUSTERS,
        n_samples - 1,
        n_unique_samples
    )

    if upper_limit < MIN_CLUSTERS:
        raise ValueError(
            "Not enough distinct customer records "
            "for cluster evaluation."
        )

    return list(
        range(
            MIN_CLUSTERS,
            upper_limit + 1
        )
    )


# ========================================
# Configuration summary
# ========================================

def get_ml_configuration():
    """
    Return a summary of the current ML configuration.

    This summary can later be displayed in the
    Model Training interface and project reports.
    """

    return {
        "model_name": MODEL_NAME,
        "learning_type": LEARNING_TYPE,
        "scaling_method": SCALING_METHOD,
        "distance_metric": DISTANCE_METRIC,
        "supported_features": list(
            SUPPORTED_FEATURES
        ),
        "default_features": list(
            DEFAULT_FEATURES
        ),
        "excluded_features": list(
            EXCLUDED_FEATURES
        ),
        "min_features": MIN_FEATURES,
        "max_features": MAX_FEATURES,
        "min_training_samples": MIN_TRAINING_SAMPLES,
        "min_clusters": MIN_CLUSTERS,
        "max_clusters": MAX_CLUSTERS,
        "default_clusters": DEFAULT_CLUSTERS,
        "random_state": RANDOM_STATE,
        "initialization": KMEANS_INIT,
        "n_init": KMEANS_N_INIT,
        "max_iter": KMEANS_MAX_ITER,
        "tolerance": KMEANS_TOL,
        "algorithm": KMEANS_ALGORITHM,
        "evaluation_metrics": list(
            EVALUATION_METRICS
        ),
        "model_format_version": MODEL_FORMAT_VERSION,
        "model_path": str(MODEL_PATH)
    }
