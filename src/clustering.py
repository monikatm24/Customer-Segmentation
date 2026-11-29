
"""
K-Means clustering engine for SegmentIQ.

Responsibilities:
- Validate clustering inputs.
- Train a reproducible K-Means model.
- Generate customer cluster assignments.
- Calculate cluster centroids and sizes.
- Calculate customer-to-centroid distances.
- Build a reusable fitted ML pipeline.
"""

import numpy as np
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.pipeline import Pipeline

from src.feature_selection import FeatureSelectionError

from src.ml_config import (
    DEFAULT_CLUSTERS,
    get_kmeans_params
)

from src.ml_preprocessing import (
    MLPreprocessingError,
    prepare_ml_data,
    validate_numeric_matrix,
    inverse_transform_features
)


# ========================================
# Custom clustering exception
# ========================================

class ClusteringError(Exception):
    """Raised when customer clustering fails."""
    pass


# ========================================
# 1. Validate cluster count
# ========================================

def validate_cluster_count(
    n_clusters,
    candidate_clusters
):
    """
    Ensure the requested number of clusters
    is valid for the current dataset.
    """

    try:

        get_kmeans_params(n_clusters)

    except ValueError as error:

        raise ClusteringError(
            str(error)
        ) from error

    if n_clusters not in candidate_clusters:

        raise ClusteringError(
            f"Invalid cluster count: {n_clusters}. "
            f"Available cluster counts: "
            f"{candidate_clusters}."
        )

    return True


# ========================================
# 2. Train K-Means model
# ========================================

def fit_kmeans(
    scaled_matrix,
    n_clusters
):
    """
    Train K-Means using standardized features.

    Returns a fitted sklearn KMeans model.
    """

    try:

        validate_numeric_matrix(
            scaled_matrix
        )

        params = get_kmeans_params(
            n_clusters
        )

    except (MLPreprocessingError, ValueError) as error:

        raise ClusteringError(
            str(error)
        ) from error

    if n_clusters >= len(scaled_matrix):

        raise ClusteringError(
            "Number of clusters must be smaller "
            "than the number of customer records."
        )

    n_unique_samples = len(
        scaled_matrix.drop_duplicates()
    )

    if n_clusters > n_unique_samples:

        raise ClusteringError(
            "Number of clusters cannot exceed "
            "the number of distinct feature combinations."
        )

    model = KMeans(**params)

    try:

        model.fit(scaled_matrix)

    except (ValueError, TypeError) as error:

        raise ClusteringError(
            f"K-Means training failed: {error}"
        ) from error

    actual_clusters = len(
        np.unique(model.labels_)
    )

    if actual_clusters != n_clusters:

        raise ClusteringError(
            f"K-Means produced {actual_clusters} "
            f"clusters instead of {n_clusters}."
        )

    return model


# ========================================
# 3. Generate cluster centroids
# ========================================

def get_cluster_centroids(
    model,
    scaler,
    features
):
    """
    Return cluster centroids in standardized
    and original measurement units.
    """

    features = list(features)

    scaled_centroids = pd.DataFrame(

        model.cluster_centers_,

        columns=features
    )

    scaled_centroids.index.name = "Cluster"

    original_centroids = inverse_transform_features(
        scaled_centroids,
        scaler
    )

    original_centroids.index.name = "Cluster"

    return scaled_centroids, original_centroids


# ========================================
# 4. Generate customer cluster assignments
# ========================================

def assign_customer_clusters(
    df,
    labels
):
    """
    Add cluster labels to a copy of the dataset.

    The original customer dataset is not modified.
    """

    if not isinstance(df, pd.DataFrame):

        raise ClusteringError(
            "Customer data must be a DataFrame."
        )

    labels = np.asarray(labels)

    if labels.ndim != 1:

        raise ClusteringError(
            "Cluster labels must be one-dimensional."
        )

    if len(df) != len(labels):

        raise ClusteringError(
            "Customer count and cluster label count "
            "must match."
        )

    if not np.issubdtype(
        labels.dtype,
        np.integer
    ):

        raise ClusteringError(
            "Cluster labels must be integers."
        )

    if np.any(labels < 0):

        raise ClusteringError(
            "Cluster labels cannot be negative."
        )

    segmented_df = df.copy(deep=True)

    segmented_df["Cluster"] = labels

    return segmented_df


# ========================================
# 5. Generate cluster size summary
# ========================================

def get_cluster_summary(
    segmented_df
):
    """
    Calculate customer counts and percentages
    for each cluster.
    """

    if "Cluster" not in segmented_df.columns:

        raise ClusteringError(
            "Dataset does not contain cluster labels."
        )

    if segmented_df.empty:

        raise ClusteringError(
            "Segmented dataset cannot be empty."
        )

    summary = (

        segmented_df["Cluster"]

        .value_counts()

        .sort_index()

        .rename_axis("Cluster")

        .reset_index(name="Customers")
    )

    summary["Percentage"] = (

        summary["Customers"]
        / len(segmented_df)
        * 100

    ).round(2)

    return summary


# ========================================
# 6. Calculate customer-centroid distances
# ========================================

def get_customer_distances(
    model,
    scaled_matrix
):
    """
    Calculate Euclidean distances from each
    customer to every cluster centroid.
    """

    try:

        validate_numeric_matrix(
            scaled_matrix
        )

        distance_values = model.transform(
            scaled_matrix
        )

    except (MLPreprocessingError, ValueError) as error:

        raise ClusteringError(
            f"Distance calculation failed: {error}"
        ) from error

    distance_columns = [

        f"Cluster {cluster_id}"

        for cluster_id in range(
            model.n_clusters
        )
    ]

    return pd.DataFrame(

        distance_values,

        columns=distance_columns,

        index=scaled_matrix.index
    )


# ========================================
# 7. Generate model metrics
# ========================================

def get_clustering_metrics(
    model,
    scaled_matrix
):
    """
    Return basic K-Means training metrics.
    """

    return {

        "n_clusters": int(
            model.n_clusters
        ),

        "actual_clusters": int(
            len(np.unique(model.labels_))
        ),

        "n_samples": int(
            len(scaled_matrix)
        ),

        "n_features": int(
            scaled_matrix.shape[1]
        ),

        "inertia": float(
            model.inertia_
        ),

        "n_iterations": int(
            model.n_iter_
        ),

        "max_iterations": int(
            model.max_iter
        ),

        "random_state": model.random_state,

        "reached_iteration_limit": bool(
            model.n_iter_ >= model.max_iter
        )
    }


# ========================================
# 8. Build fitted ML pipeline
# ========================================

def build_fitted_pipeline(
    scaler,
    model
):
    """
    Combine an already-fitted scaler and K-Means
    model into a reusable sklearn Pipeline.

    Neither component is fitted again.
    """

    return Pipeline([

        ("scaler", scaler),

        ("kmeans", model)
    ])


# ========================================
# 9. Complete customer clustering workflow
# ========================================

def train_kmeans(
    df,
    features=None,
    n_clusters=DEFAULT_CLUSTERS
):
    """
    Execute the complete K-Means training workflow.

    Returns:
    - Fitted ML pipeline
    - Fitted scaler and K-Means model
    - Original and scaled feature matrices
    - Customer cluster labels
    - Segmented customer dataset
    - Cluster centroids
    - Cluster size summary
    - Customer-centroid distances
    - Training metrics
    """

    try:

        prepared = prepare_ml_data(
            df,
            features
        )

    except (
        MLPreprocessingError,
        FeatureSelectionError,
        ValueError
    ) as error:

        raise ClusteringError(
            f"Data preparation failed: {error}"
        ) from error

    validate_cluster_count(

        n_clusters,

        prepared["candidate_clusters"]
    )

    scaled_matrix = prepared[
        "scaled_matrix"
    ]

    scaler = prepared["scaler"]

    model = fit_kmeans(

        scaled_matrix,

        n_clusters
    )

    labels = model.labels_.copy()

    segmented_df = assign_customer_clusters(

        df,

        labels
    )

    scaled_centroids, original_centroids = (
        get_cluster_centroids(

            model,

            scaler,

            prepared["features"]
        )
    )

    cluster_summary = get_cluster_summary(
        segmented_df
    )

    customer_distances = get_customer_distances(

        model,

        scaled_matrix
    )

    assigned_distances = (

        customer_distances.to_numpy()[

            np.arange(len(labels)),

            labels
        ]
    )

    segmented_df["Distance to Centroid"] = (
        assigned_distances
    )

    metrics = get_clustering_metrics(

        model,

        scaled_matrix
    )

    pipeline = build_fitted_pipeline(

        scaler,

        model
    )

    return {

        "pipeline": pipeline,

        "model": model,

        "scaler": scaler,

        "features": prepared["features"],

        "original_matrix": prepared[
            "original_matrix"
        ],

        "scaled_matrix": scaled_matrix,

        "scaling_statistics": prepared[
            "scaling_statistics"
        ],

        "candidate_clusters": prepared[
            "candidate_clusters"
        ],

        "labels": labels,

        "segmented_dataset": segmented_df,

        "scaled_centroids": scaled_centroids,

        "original_centroids": original_centroids,

        "cluster_summary": cluster_summary,

        "customer_distances": customer_distances,

        "metrics": metrics
    }
