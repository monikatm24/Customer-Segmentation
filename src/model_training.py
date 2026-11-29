
"""
Unified model training and evaluation for SegmentIQ.

Phase 5 - Step 5.7

Responsibilities:
- Automatic and manual cluster selection.
- Candidate model evaluation.
- Final K-Means model training.
- Internal clustering quality metrics.
- Cluster-level silhouette analysis.
- Training metadata and evaluation charts.
"""

from datetime import datetime, timezone
from time import perf_counter

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import sklearn

from sklearn.metrics import (
    silhouette_score,
    silhouette_samples,
    davies_bouldin_score,
    calinski_harabasz_score
)

from src.ml_config import (
    MODEL_NAME,
    LEARNING_TYPE,
    SCALING_METHOD,
    RANDOM_STATE,
    get_kmeans_params
)

from src.feature_selection import FeatureSelectionError

from src.ml_preprocessing import (
    MLPreprocessingError,
    prepare_ml_data
)

from src.clustering import (
    ClusteringError,
    validate_cluster_count,
    train_kmeans
)

from src.cluster_recommendation import (
    ClusterRecommendationError,
    DEFAULT_SCORE_TOLERANCE,
    validate_score_tolerance,
    run_cluster_recommendation
)

from src.silhouette_analysis import (
    interpret_silhouette_score
)

from src.filters import get_dataset_signature

from src.visualizations import apply_chart_theme


# ========================================
# Configuration
# ========================================

TRAINING_MODES = (
    "automatic",
    "manual"
)

CLUSTER_QUALITY_COLUMNS = [
    "Cluster",
    "Customers",
    "Percentage",
    "Mean Silhouette",
    "Minimum Silhouette",
    "Maximum Silhouette",
    "Negative Silhouette Customers",
    "Negative Silhouette Percentage",
    "Mean Distance to Centroid"
]


# ========================================
# Custom exception
# ========================================

class ModelTrainingError(Exception):
    """Raised when model training fails."""
    pass


# ========================================
# 1. Validate training configuration
# ========================================

def validate_training_configuration(
    mode="automatic",
    manual_k=None,
    tolerance=DEFAULT_SCORE_TOLERANCE
):
    """
    Validate training mode, manual K
    and recommendation tolerance.
    """

    if mode not in TRAINING_MODES:

        raise ModelTrainingError(
            "Training mode must be "
            "'automatic' or 'manual'."
        )

    try:

        tolerance = validate_score_tolerance(
            tolerance
        )

    except ClusterRecommendationError as error:

        raise ModelTrainingError(
            str(error)
        ) from error

    if mode == "automatic":

        if manual_k is not None:

            raise ModelTrainingError(
                "Manual K must not be supplied "
                "in automatic training mode."
            )

    else:

        if manual_k is None:

            raise ModelTrainingError(
                "Manual training requires "
                "a cluster count."
            )

        try:

            get_kmeans_params(manual_k)

        except ValueError as error:

            raise ModelTrainingError(
                str(error)
            ) from error

    return {
        "mode": mode,
        "manual_k": manual_k,
        "tolerance": tolerance
    }


# ========================================
# 2. Resolve final cluster count
# ========================================

def resolve_cluster_count(
    mode,
    recommended_k,
    candidate_clusters,
    manual_k=None
):
    """
    Select the final K according to
    the requested training mode.
    """

    validate_training_configuration(
        mode=mode,
        manual_k=manual_k
    )

    selected_k = (
        recommended_k
        if mode == "automatic"
        else manual_k
    )

    try:

        validate_cluster_count(
            selected_k,
            candidate_clusters
        )

    except ClusteringError as error:

        raise ModelTrainingError(
            str(error)
        ) from error

    return int(selected_k)


# ========================================
# 3. Evaluate the fitted model
# ========================================

def evaluate_trained_model(training_result):
    """
    Calculate internal clustering metrics
    using the actual fitted model.

    All distance-based quality metrics
    use standardized feature values.
    """

    required_keys = {
        "model",
        "scaled_matrix",
        "labels",
        "metrics"
    }

    if (
        not isinstance(training_result, dict)
        or not required_keys.issubset(
            training_result
        )
    ):

        raise ModelTrainingError(
            "Incomplete model training results."
        )

    model = training_result["model"]

    scaled_matrix = training_result[
        "scaled_matrix"
    ]

    labels = np.asarray(
        training_result["labels"]
    )

    if (
        labels.ndim != 1
        or len(labels) != len(scaled_matrix)
    ):

        raise ModelTrainingError(
            "Cluster labels do not match "
            "the training records."
        )

    n_clusters = len(np.unique(labels))

    if not 2 <= n_clusters < len(labels):

        raise ModelTrainingError(
            "Internal evaluation requires at "
            "least two clusters and fewer "
            "clusters than customer records."
        )

    if not np.array_equal(
        labels,
        model.labels_
    ):

        raise ModelTrainingError(
            "Evaluation labels do not match "
            "the fitted K-Means model."
        )

    try:

        sample_scores = silhouette_samples(
            scaled_matrix,
            labels,
            metric="euclidean"
        )

        mean_silhouette = float(
            silhouette_score(
                scaled_matrix,
                labels,
                metric="euclidean"
            )
        )

        db_score = float(
            davies_bouldin_score(
                scaled_matrix,
                labels
            )
        )

        ch_score = float(
            calinski_harabasz_score(
                scaled_matrix,
                labels
            )
        )

    except (ValueError, TypeError) as error:

        raise ModelTrainingError(
            f"Model evaluation failed: {error}"
        ) from error

    negative_count = int(
        np.sum(sample_scores < 0)
    )

    metrics = dict(
        training_result["metrics"]
    )

    metrics.update({

        "silhouette_score": mean_silhouette,

        "davies_bouldin_index": db_score,

        "calinski_harabasz_score": ch_score,

        "minimum_silhouette": float(
            sample_scores.min()
        ),

        "maximum_silhouette": float(
            sample_scores.max()
        ),

        "negative_silhouette_customers": (
            negative_count
        ),

        "negative_silhouette_percentage": (
            negative_count / len(labels) * 100
        ),

        "silhouette_interpretation": (
            interpret_silhouette_score(
                mean_silhouette
            )
        )
    })

    return {
        "metrics": metrics,
        "sample_silhouette_scores": (
            sample_scores
        )
    }


# ========================================
# 4. Cluster-level quality analysis
# ========================================

def build_cluster_quality_table(
    segmented_dataset,
    sample_scores
):
    """
    Calculate quality statistics for
    each customer cluster.
    """

    required_columns = {
        "Cluster",
        "Distance to Centroid"
    }

    if (
        not isinstance(
            segmented_dataset,
            pd.DataFrame
        )
        or segmented_dataset.empty
        or not required_columns.issubset(
            segmented_dataset.columns
        )
    ):

        raise ModelTrainingError(
            "Valid segmented customer "
            "records are required."
        )

    try:

        scores = np.asarray(
            sample_scores,
            dtype=float
        )

    except (ValueError, TypeError) as error:

        raise ModelTrainingError(
            "Invalid silhouette scores."
        ) from error

    if (
        scores.ndim != 1
        or len(scores) != len(segmented_dataset)
        or not np.isfinite(scores).all()
        or np.any(scores < -1)
        or np.any(scores > 1)
    ):

        raise ModelTrainingError(
            "Silhouette scores must match "
            "the customer records and "
            "remain between -1 and 1."
        )

    data = segmented_dataset.copy(
        deep=True
    )

    data["Silhouette Score"] = scores

    rows = []

    for cluster_id, group in data.groupby(
        "Cluster",
        sort=True
    ):

        customer_count = len(group)

        negative_count = int(
            (group["Silhouette Score"] < 0)
            .sum()
        )

        rows.append({

            "Cluster": int(cluster_id),

            "Customers": customer_count,

            "Percentage": (
                customer_count
                / len(data)
                * 100
            ),

            "Mean Silhouette": float(
                group["Silhouette Score"].mean()
            ),

            "Minimum Silhouette": float(
                group["Silhouette Score"].min()
            ),

            "Maximum Silhouette": float(
                group["Silhouette Score"].max()
            ),

            "Negative Silhouette Customers": (
                negative_count
            ),

            "Negative Silhouette Percentage": (
                negative_count
                / customer_count
                * 100
            ),

            "Mean Distance to Centroid": float(
                group[
                    "Distance to Centroid"
                ].mean()
            )
        })

    return pd.DataFrame(
        rows,
        columns=CLUSTER_QUALITY_COLUMNS
    )


# ========================================
# 5. Model evaluation summary
# ========================================

def build_evaluation_summary(metrics):
    """
    Generate a readable model evaluation
    table for the future Streamlit UI.
    """

    return pd.DataFrame([

        {
            "Metric": "WCSS / Inertia",
            "Value": metrics["inertia"],
            "Preferred Direction": "Lower"
        },

        {
            "Metric": "Silhouette Score",
            "Value": metrics["silhouette_score"],
            "Preferred Direction": "Higher"
        },

        {
            "Metric": "Davies-Bouldin Index",
            "Value": metrics[
                "davies_bouldin_index"
            ],
            "Preferred Direction": "Lower"
        },

        {
            "Metric": "Calinski-Harabasz Score",
            "Value": metrics[
                "calinski_harabasz_score"
            ],
            "Preferred Direction": "Higher"
        },

        {
            "Metric": "Training Iterations",
            "Value": metrics["n_iterations"],
            "Preferred Direction": "Context-dependent"
        },

        {
            "Metric": "Negative Silhouette (%)",
            "Value": metrics[
                "negative_silhouette_percentage"
            ],
            "Preferred Direction": "Lower"
        }

    ])


# ========================================
# 6. Generate evaluation warnings
# ========================================

def get_training_warnings(
    metrics,
    cluster_quality,
    selected_k,
    recommended_k
):
    """
    Identify possible limitations without
    claiming that the model is invalid.
    """

    warnings = []

    if selected_k != recommended_k:

        warnings.append(
            f"The selected K={selected_k} "
            f"differs from the recommended "
            f"K={recommended_k}."
        )

    if metrics["silhouette_score"] < 0.25:

        warnings.append(
            "The model has limited "
            "cluster separation."
        )

    if metrics[
        "negative_silhouette_customers"
    ] > 0:

        warnings.append(
            "Some customers have negative "
            "silhouette scores, suggesting "
            "possible overlap between clusters."
        )

    if metrics["reached_iteration_limit"]:

        warnings.append(
            "K-Means reached its configured "
            "iteration limit. Convergence "
            "should be reviewed."
        )

    singleton_clusters = cluster_quality.loc[
        cluster_quality["Customers"] == 1,
        "Cluster"
    ].tolist()

    if singleton_clusters:

        warnings.append(
            "Clusters containing only one "
            f"customer: {singleton_clusters}."
        )

    return warnings


# ========================================
# 7. Cluster quality visualization
# ========================================

def create_cluster_quality_chart(
    cluster_quality,
    overall_score
):
    """
    Display the mean silhouette score
    for every customer cluster.
    """

    if (
        not isinstance(
            cluster_quality,
            pd.DataFrame
        )
        or cluster_quality.empty
        or not set(
            CLUSTER_QUALITY_COLUMNS
        ).issubset(cluster_quality.columns)
    ):

        raise ModelTrainingError(
            "Valid cluster quality "
            "results are required."
        )

    ordered = cluster_quality.sort_values(
        "Cluster"
    )

    labels = [
        f"Cluster {int(k)}"
        for k in ordered["Cluster"]
    ]

    colors = [
        "#0D9488" if score >= 0.5
        else "#2563EB" if score >= 0.25
        else "#D97706" if score >= 0
        else "#DC2626"
        for score in ordered["Mean Silhouette"]
    ]

    fig = go.Figure()

    fig.add_trace(
        go.Bar(

            x=labels,

            y=ordered["Mean Silhouette"],

            marker_color=colors,

            customdata=ordered[
                ["Customers", "Percentage"]
            ].to_numpy(),

            text=[
                f"{score:.3f}"
                for score in ordered[
                    "Mean Silhouette"
                ]
            ],

            textposition="outside",

            hovertemplate=(
                "%{x}<br>"
                "Mean silhouette: %{y:.4f}<br>"
                "Customers: %{customdata[0]}<br>"
                "Share: %{customdata[1]:.2f}%"
                "<extra></extra>"
            )
        )
    )

    fig.add_hline(

        y=overall_score,

        line_dash="dash",

        line_color="#7C3AED",

        annotation_text=(
            f"Overall mean: {overall_score:.3f}"
        )
    )

    fig.update_layout(

        title="Cluster-Level Silhouette Quality",

        xaxis_title="Customer Cluster",

        yaxis_title="Mean Silhouette Score",

        showlegend=False
    )

    fig.update_yaxes(
        range=[-1, 1]
    )

    return apply_chart_theme(
        fig,
        height=420
    )


# ========================================
# 8. Customer distance visualization
# ========================================

def create_customer_distance_chart(
    segmented_dataset
):
    """
    Display customer distances from
    their assigned cluster centroids.
    """

    required = {
        "Cluster",
        "Distance to Centroid"
    }

    if (
        not isinstance(
            segmented_dataset,
            pd.DataFrame
        )
        or segmented_dataset.empty
        or not required.issubset(
            segmented_dataset.columns
        )
    ):

        raise ModelTrainingError(
            "Valid customer distance "
            "results are required."
        )

    fig = go.Figure()

    for cluster_id, group in (
        segmented_dataset.groupby(
            "Cluster",
            sort=True
        )
    ):

        fig.add_trace(

            go.Box(

                y=group[
                    "Distance to Centroid"
                ],

                name=f"Cluster {int(cluster_id)}",

                boxpoints="outliers",

                hovertemplate=(
                    "Distance: %{y:.4f}"
                    "<extra></extra>"
                )
            )
        )

    fig.update_layout(

        title="Customer Distance to Assigned Centroid",

        xaxis_title="Customer Cluster",

        yaxis_title="Standardized Euclidean Distance",

        showlegend=False
    )

    return apply_chart_theme(
        fig,
        height=420
    )


# ========================================
# 9. Complete model training workflow
# ========================================

def run_model_training(
    df,
    features=None,
    mode="automatic",
    manual_k=None,
    tolerance=DEFAULT_SCORE_TOLERANCE
):
    """
    Execute the complete training workflow.

    Returns the fitted pipeline, evaluation
    results, segmented customers, metadata
    and interactive visualizations.

    Does not write files or modify
    Streamlit session state.
    """

    start_time = perf_counter()

    configuration = (
        validate_training_configuration(

            mode=mode,

            manual_k=manual_k,

            tolerance=tolerance
        )
    )

    # Validate manual K before performing
    # expensive candidate evaluations.

    if mode == "manual":

        try:

            prepared = prepare_ml_data(
                df,
                features
            )

            validate_cluster_count(

                manual_k,

                prepared["candidate_clusters"]
            )

        except (
            MLPreprocessingError,
            FeatureSelectionError,
            ClusteringError,
            ValueError
        ) as error:

            raise ModelTrainingError(
                f"Invalid training data: {error}"
            ) from error

    # Evaluate candidate cluster counts.

    evaluation_start = perf_counter()

    try:

        candidate_analysis = (
            run_cluster_recommendation(

                df,

                features=features,

                tolerance=configuration[
                    "tolerance"
                ]
            )
        )

    except ClusterRecommendationError as error:

        raise ModelTrainingError(
            f"Candidate evaluation failed: {error}"
        ) from error

    candidate_evaluation_seconds = (
        perf_counter() - evaluation_start
    )

    recommendation = candidate_analysis[
        "recommendation"
    ]

    recommended_k = recommendation[
        "recommended_k"
    ]

    selected_k = resolve_cluster_count(

        mode=mode,

        recommended_k=recommended_k,

        candidate_clusters=candidate_analysis[
            "candidate_clusters"
        ],

        manual_k=manual_k
    )

    # Train the final selected model.

    training_start = perf_counter()

    try:

        training_result = train_kmeans(

            df,

            features=candidate_analysis[
                "features"
            ],

            n_clusters=selected_k
        )

    except ClusteringError as error:

        raise ModelTrainingError(
            f"Final model training failed: {error}"
        ) from error

    final_training_seconds = (
        perf_counter() - training_start
    )

    # Evaluate the final fitted model.

    evaluation = evaluate_trained_model(
        training_result
    )

    metrics = evaluation["metrics"]

    sample_scores = evaluation[
        "sample_silhouette_scores"
    ]

    segmented_dataset = training_result[
        "segmented_dataset"
    ].copy(deep=True)

    segmented_dataset[
        "Silhouette Score"
    ] = sample_scores

    cluster_quality = (
        build_cluster_quality_table(

            segmented_dataset,

            sample_scores
        )
    )

    evaluation_summary = (
        build_evaluation_summary(
            metrics
        )
    )

    # Distinguish the selected model
    # from the recommended candidate.

    comparison = candidate_analysis[
        "comparison"
    ].copy(deep=True)

    comparison["Selected for Training"] = (

        comparison["K"] == selected_k
    )

    selected_row = comparison.loc[
        comparison["Selected for Training"]
    ].iloc[0]

    # Verify final model consistency.

    if not np.isclose(

        metrics["inertia"],

        float(selected_row["WCSS"]),

        rtol=1e-7,

        atol=1e-9
    ):

        raise ModelTrainingError(
            "Final model inertia differs "
            "from candidate evaluation."
        )

    if not np.isclose(

        metrics["silhouette_score"],

        float(selected_row["Silhouette Score"]),

        rtol=1e-7,

        atol=1e-9
    ):

        raise ModelTrainingError(
            "Final silhouette score differs "
            "from candidate evaluation."
        )

    warnings = get_training_warnings(

        metrics,

        cluster_quality,

        selected_k,

        recommended_k
    )

    charts = {

        "elbow": candidate_analysis[
            "elbow_chart"
        ],

        "silhouette": candidate_analysis[
            "silhouette_chart"
        ],

        "recommendation": candidate_analysis[
            "recommendation_chart"
        ],

        "cluster_quality": (
            create_cluster_quality_chart(

                cluster_quality,

                metrics["silhouette_score"]
            )
        ),

        "customer_distances": (
            create_customer_distance_chart(
                segmented_dataset
            )
        )
    }

    metadata = {

        "model_name": MODEL_NAME,

        "learning_type": LEARNING_TYPE,

        "scaling_method": SCALING_METHOD,

        "training_mode": mode,

        "selected_k": selected_k,

        "recommended_k": recommended_k,

        "features": list(
            training_result["features"]
        ),

        "n_samples": metrics["n_samples"],

        "n_features": metrics["n_features"],

        "random_state": RANDOM_STATE,

        "kmeans_parameters": get_kmeans_params(
            selected_k
        ),

        "score_tolerance": configuration[
            "tolerance"
        ],

        "dataset_signature": (
            get_dataset_signature(df)
        ),

        "trained_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),

        "sklearn_version": sklearn.__version__,

        "candidate_evaluation_seconds": (
            candidate_evaluation_seconds
        ),

        "final_training_seconds": (
            final_training_seconds
        ),

        "total_workflow_seconds": (
            perf_counter() - start_time
        )
    }

    return {

        **training_result,

        "status": "success",

        "training_mode": mode,

        "selected_k": selected_k,

        "recommended_k": recommended_k,

        "recommendation": recommendation,

        "candidate_analysis": candidate_analysis,

        "candidate_comparison": comparison,

        "segmented_dataset": segmented_dataset,

        "metrics": metrics,

        "sample_silhouette_scores": (
            sample_scores
        ),

        "cluster_quality": cluster_quality,

        "evaluation_summary": evaluation_summary,

        "metadata": metadata,

        "warnings": warnings,

        "charts": charts
    }
