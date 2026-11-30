
"""Model performance overview for the SegmentIQ dashboard."""

import math

from src.dashboard_kpis import build_metric_cards

from src.dashboard_summaries import run_dashboard_summaries

from src.dashboard_config import DASHBOARD_DISCLAIMER


class DashboardModelError(ValueError):
    """Raised when model overview generation fails."""


METRIC_INTERPRETATIONS = {
    "silhouette_score": (
        "Higher values generally indicate better cluster "
        "cohesion and separation. Values range from -1 to 1."
    ),

    "inertia": (
        "Measures the total squared distance between "
        "customers and their assigned centroids. Lower "
        "values indicate more compact clusters, but "
        "inertia naturally decreases as K increases."
    ),

    "davies_bouldin_index": (
        "Lower values generally indicate better separation "
        "and compactness of clusters."
    ),

    "calinski_harabasz_score": (
        "Higher values generally indicate better separation "
        "relative to within-cluster variation."
    )
}


MODEL_EVALUATION_NOTE = (
    "K-Means is an unsupervised learning algorithm. "
    "Classification accuracy is not applicable because "
    "the dataset does not contain ground-truth segment labels."
)


def get_model_metric(metrics, metric):
    """Return a valid numerical metric or None."""

    value = metrics.get(metric)

    if value is None or isinstance(value, bool):
        return None

    try:

        value = float(value)

    except (TypeError, ValueError, OverflowError):

        return None

    if not math.isfinite(value):
        return None

    return value


def build_model_metrics(model_result):
    """Extract actual model evaluation metrics."""

    if not isinstance(model_result, dict):

        raise DashboardModelError(
            "Model result must be a dictionary."
        )

    metrics = model_result.get("metrics")

    if not isinstance(metrics, dict):

        raise DashboardModelError(
            "Model evaluation metrics are unavailable."
        )

    return {
        metric: get_model_metric(metrics, metric)

        for metric in METRIC_INTERPRETATIONS
    }


def build_training_summary(model_result):
    """Extract model configuration and training details."""

    metadata = model_result.get("metadata", {})

    metrics = model_result.get("metrics", {})

    features = list(
        model_result.get("features", [])
    )

    selected_k = model_result.get("selected_k")

    recommended_k = model_result.get("recommended_k")

    return {

        "algorithm": "K-Means Clustering",

        "learning_type": "Unsupervised Learning",

        "scaling_method": "StandardScaler",

        "distance_metric": "Euclidean Distance",

        "training_mode": model_result.get(
            "training_mode",
            metadata.get("training_mode")
        ),

        "selected_k": selected_k,

        "recommended_k": recommended_k,

        "features": features,

        "total_features": len(features),

        "training_samples": metadata.get("n_samples"),

        "iterations": metrics.get("n_iterations"),

        "trained_at": metadata.get("trained_at_utc"),

        "restored": bool(
            model_result.get("restored", False)
        ),

        "matches_recommendation": (
            selected_k == recommended_k
            if selected_k is not None
            and recommended_k is not None
            else None
        )
    }


def build_model_quality_summary(model_result):
    """Prepare cluster quality information."""

    metrics = model_result.get("metrics", {})

    negative_percentage = get_model_metric(
        metrics,
        "negative_silhouette_percentage"
    )

    silhouette = get_model_metric(
        metrics,
        "silhouette_score"
    )

    if silhouette is None:

        interpretation = (
            "Silhouette score is unavailable."
        )

    elif silhouette < 0:

        interpretation = (
            "The average silhouette score is negative, "
            "suggesting potentially poor cluster assignments."
        )

    elif silhouette == 0:

        interpretation = (
            "The average silhouette score is zero, "
            "suggesting overlapping cluster boundaries."
        )

    else:

        interpretation = (
            "The average silhouette score is positive. "
            "Higher values generally indicate better "
            "cluster cohesion and separation."
        )

    quality = model_result.get("cluster_quality")

    return {

        "silhouette_score": silhouette,

        "negative_silhouette_percentage":
            negative_percentage,

        "interpretation": interpretation,

        "cluster_quality": (
            quality.copy()
            if hasattr(quality, "copy")
            else None
        ),

        "warnings": list(
            model_result.get("warnings") or []
        )
    }


def build_model_overview(model_result):
    """Generate the complete model performance overview."""

    metrics = build_model_metrics(model_result)

    return {

        "metrics": metrics,

        "cards": build_metric_cards(
            "model",
            metrics
        ),

        "training_summary": build_training_summary(
            model_result
        ),

        "quality_summary": build_model_quality_summary(
            model_result
        ),

        "metric_interpretations":
            METRIC_INTERPRETATIONS.copy(),

        "evaluation_note": MODEL_EVALUATION_NOTE
    }


def run_dashboard_model(
    dataset=None,
    model_result=None,
    selected_features=None
):
    """Combine dashboard summaries and model performance."""

    result = run_dashboard_summaries(
        dataset,
        model_result,
        selected_features
    )

    result["model_overview"] = None

    if result["has_model"]:

        result["model_overview"] = (
            build_model_overview(model_result)
        )

    result["disclaimer"] = DASHBOARD_DISCLAIMER

    return result
