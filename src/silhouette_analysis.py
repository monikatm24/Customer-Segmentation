
"""
Silhouette analysis module for SegmentIQ.

Phase 5 - Step 5.5

Responsibilities:
- Calculate overall silhouette scores.
- Calculate individual silhouette coefficients.
- Evaluate candidate cluster counts.
- Identify the highest-scoring candidate.
- Generate cluster-level statistics.
- Create interactive Plotly visualizations.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from sklearn.metrics import (
    silhouette_score,
    silhouette_samples
)

from src.feature_selection import FeatureSelectionError

from src.ml_preprocessing import (
    MLPreprocessingError,
    prepare_ml_data,
    validate_numeric_matrix
)

from src.model_evaluation import (
    ModelEvaluationError,
    fit_evaluation_model,
    get_elbow_candidates
)

from src.visualizations import apply_chart_theme


# ========================================
# Configuration
# ========================================

SILHOUETTE_COLUMNS = [
    "K",
    "Silhouette Score",
    "WCSS",
    "Actual Clusters",
    "Negative Samples",
    "Negative Percentage"
]

CLUSTER_SUMMARY_COLUMNS = [
    "Cluster",
    "Customers",
    "Average Silhouette",
    "Minimum Silhouette",
    "Maximum Silhouette",
    "Negative Samples",
    "Negative Percentage"
]

CLUSTER_COLORS = [
    "#2563EB",
    "#0D9488",
    "#D97706",
    "#7C3AED",
    "#DB2777",
    "#0891B2",
    "#DC2626",
    "#65A30D",
    "#9333EA",
    "#475569"
]


# ========================================
# Custom exception
# ========================================

class SilhouetteAnalysisError(Exception):
    """Raised when silhouette analysis fails."""
    pass


# ========================================
# 1. Validate silhouette inputs
# ========================================

def validate_silhouette_inputs(
    scaled_matrix,
    labels
):
    """
    Validate the feature matrix and cluster labels.

    Silhouette analysis requires:

    2 <= number of labels <= samples - 1
    """

    try:

        validate_numeric_matrix(
            scaled_matrix
        )

    except (
        MLPreprocessingError,
        ValueError,
        TypeError
    ) as error:

        raise SilhouetteAnalysisError(
            str(error)
        ) from error

    labels = np.asarray(labels)

    if labels.ndim != 1:

        raise SilhouetteAnalysisError(
            "Cluster labels must be one-dimensional."
        )

    if len(labels) != len(scaled_matrix):

        raise SilhouetteAnalysisError(
            "Label count must match customer count."
        )

    if not np.issubdtype(
        labels.dtype,
        np.integer
    ):

        raise SilhouetteAnalysisError(
            "Cluster labels must be integers."
        )

    if np.any(labels < 0):

        raise SilhouetteAnalysisError(
            "Cluster labels cannot be negative."
        )

    unique_labels = np.unique(labels)

    n_labels = len(unique_labels)

    n_samples = len(scaled_matrix)

    if not 2 <= n_labels <= n_samples - 1:

        raise SilhouetteAnalysisError(
            "Silhouette analysis requires at least "
            "two clusters and fewer clusters than "
            "customer records."
        )

    return True


# ========================================
# 2. Calculate overall silhouette score
# ========================================

def calculate_silhouette_score(
    scaled_matrix,
    labels
):
    """
    Calculate the mean silhouette coefficient.
    """

    validate_silhouette_inputs(
        scaled_matrix,
        labels
    )

    try:

        score = silhouette_score(

            scaled_matrix,

            labels,

            metric="euclidean"
        )

    except (ValueError, TypeError) as error:

        raise SilhouetteAnalysisError(
            f"Silhouette calculation failed: {error}"
        ) from error

    if not np.isfinite(score):

        raise SilhouetteAnalysisError(
            "Silhouette score is not finite."
        )

    return float(score)


# ========================================
# 3. Calculate customer-level coefficients
# ========================================

def calculate_silhouette_samples(
    scaled_matrix,
    labels
):
    """
    Calculate the silhouette coefficient
    for every customer.
    """

    validate_silhouette_inputs(
        scaled_matrix,
        labels
    )

    try:

        scores = silhouette_samples(

            scaled_matrix,

            labels,

            metric="euclidean"
        )

    except (ValueError, TypeError) as error:

        raise SilhouetteAnalysisError(
            f"Sample calculation failed: {error}"
        ) from error

    if not np.isfinite(scores).all():

        raise SilhouetteAnalysisError(
            "Non-finite silhouette coefficients found."
        )

    return scores


# ========================================
# 4. Interpret silhouette score
# ========================================

def interpret_silhouette_score(score):
    """
    Return a descriptive interpretation.

    Thresholds are application-level heuristics,
    not universal statistical standards.
    """

    if (
        isinstance(score, (bool, np.bool_))
        or not isinstance(
            score,
            (int, float, np.integer, np.floating)
        )
        or not np.isfinite(score)
        or not -1 <= score <= 1
    ):

        raise SilhouetteAnalysisError(
            "Silhouette score must be between -1 and 1."
        )

    if score >= 0.7:

        return "Strong cluster separation"

    if score >= 0.5:

        return "Good cluster separation"

    if score >= 0.25:

        return "Moderate cluster separation"

    if score > 0:

        return "Weak cluster separation"

    if score == 0:

        return "No clear cluster separation"

    return "Potentially poor cluster assignments"


# ========================================
# 5. Create customer-level results
# ========================================

def build_sample_results(
    labels,
    scores,
    index=None
):
    """
    Create a table containing one row
    for each customer.
    """

    labels = np.asarray(labels)

    try:

        scores = np.asarray(
            scores,
            dtype=float
        )

    except (ValueError, TypeError) as error:

        raise SilhouetteAnalysisError(
            "Silhouette coefficients must be numerical."
        ) from error

    if labels.ndim != 1 or scores.ndim != 1:

        raise SilhouetteAnalysisError(
            "Labels and scores must be one-dimensional."
        )

    if len(labels) != len(scores):

        raise SilhouetteAnalysisError(
            "Labels and scores must have equal lengths."
        )

    if len(labels) == 0:

        raise SilhouetteAnalysisError(
            "Customer results cannot be empty."
        )

    if not np.issubdtype(
        labels.dtype,
        np.integer
    ) or np.any(labels < 0):

        raise SilhouetteAnalysisError(
            "Cluster labels must be nonnegative integers."
        )

    if (
        not np.isfinite(scores).all()
        or np.any(scores < -1)
        or np.any(scores > 1)
    ):

        raise SilhouetteAnalysisError(
            "Invalid silhouette coefficients."
        )

    if index is not None:

        if len(index) != len(labels):

            raise SilhouetteAnalysisError(
                "Index length must match customer count."
            )

    return pd.DataFrame({

        "Cluster": labels,

        "Silhouette Coefficient": scores,

        "Negative Silhouette": scores < 0

    }, index=index)


# ========================================
# 6. Generate cluster-level statistics
# ========================================

def get_cluster_silhouette_summary(
    sample_results
):
    """
    Summarize silhouette coefficients
    for each cluster.
    """

    required_columns = {
        "Cluster",
        "Silhouette Coefficient"
    }

    if (
        not isinstance(
            sample_results,
            pd.DataFrame
        )
        or sample_results.empty
        or not required_columns.issubset(
            sample_results.columns
        )
    ):

        raise SilhouetteAnalysisError(
            "Valid customer silhouette results required."
        )

    validated = build_sample_results(

        sample_results["Cluster"].to_numpy(),

        sample_results[
            "Silhouette Coefficient"
        ].to_numpy(),

        index=sample_results.index
    )

    records = []

    for cluster, group in validated.groupby(
        "Cluster",
        sort=True
    ):

        scores = group[
            "Silhouette Coefficient"
        ]

        negative_count = int(
            (scores < 0).sum()
        )

        records.append({

            "Cluster": int(cluster),

            "Customers": int(len(group)),

            "Average Silhouette": float(
                scores.mean()
            ),

            "Minimum Silhouette": float(
                scores.min()
            ),

            "Maximum Silhouette": float(
                scores.max()
            ),

            "Negative Samples": negative_count,

            "Negative Percentage": (
                negative_count / len(group) * 100
            )
        })

    return pd.DataFrame(
        records,
        columns=CLUSTER_SUMMARY_COLUMNS
    )


# ========================================
# 7. Evaluate candidate cluster counts
# ========================================

def evaluate_silhouette(
    scaled_matrix,
    candidate_clusters
):
    """
    Train and evaluate candidate K-Means models.

    K=1 is excluded because silhouette analysis
    requires at least two clusters.
    """

    try:

        candidates = get_elbow_candidates(
            candidate_clusters
        )[1:]

    except ModelEvaluationError as error:

        raise SilhouetteAnalysisError(
            str(error)
        ) from error

    records = []

    for k in candidates:

        try:

            model = fit_evaluation_model(

                scaled_matrix,

                k
            )

        except ModelEvaluationError as error:

            raise SilhouetteAnalysisError(
                f"Evaluation failed for K={k}: {error}"
            ) from error

        labels = model.labels_

        actual_clusters = len(
            np.unique(labels)
        )

        if actual_clusters != k:

            raise SilhouetteAnalysisError(
                f"K={k} produced {actual_clusters} "
                "actual clusters."
            )

        scores = calculate_silhouette_samples(

            scaled_matrix,

            labels
        )

        negative_count = int(
            np.sum(scores < 0)
        )

        records.append({

            "K": int(k),

            "Silhouette Score": float(
                scores.mean()
            ),

            "WCSS": float(
                model.inertia_
            ),

            "Actual Clusters": int(
                actual_clusters
            ),

            "Negative Samples": negative_count,

            "Negative Percentage": (
                negative_count / len(scores) * 100
            )
        })

    return pd.DataFrame(

        records,

        columns=SILHOUETTE_COLUMNS
    )


# ========================================
# 8. Validate evaluation results
# ========================================

def validate_silhouette_results(results):
    """
    Validate candidate K values and scores.
    """

    if (
        not isinstance(results, pd.DataFrame)
        or results.empty
    ):

        raise SilhouetteAnalysisError(
            "Silhouette results cannot be empty."
        )

    if not {
        "K",
        "Silhouette Score"
    }.issubset(results.columns):

        raise SilhouetteAnalysisError(
            "Results must contain K and "
            "Silhouette Score columns."
        )

    if results.columns.duplicated().any():

        raise SilhouetteAnalysisError(
            "Duplicate result columns are not allowed."
        )

    try:

        k_values = results["K"].to_numpy(
            dtype=float
        )

        scores = results[
            "Silhouette Score"
        ].to_numpy(dtype=float)

    except (ValueError, TypeError) as error:

        raise SilhouetteAnalysisError(
            "Cluster counts and scores must be numerical."
        ) from error

    if (
        not np.isfinite(k_values).all()
        or np.any(k_values < 2)
        or np.any(
            k_values != np.floor(k_values)
        )
    ):

        raise SilhouetteAnalysisError(
            "Invalid candidate cluster counts."
        )

    if len(np.unique(k_values)) != len(k_values):

        raise SilhouetteAnalysisError(
            "Duplicate cluster counts are not allowed."
        )

    if (
        not np.isfinite(scores).all()
        or np.any(scores < -1)
        or np.any(scores > 1)
    ):

        raise SilhouetteAnalysisError(
            "Invalid silhouette scores."
        )

    return True


# ========================================
# 9. Identify highest-scoring candidate
# ========================================

def get_best_silhouette_k(results):
    """
    Identify the K with the highest score.

    When scores are exactly equal, prefer
    the smaller K for simpler segmentation.
    """

    validate_silhouette_results(
        results
    )

    ordered = results.copy(deep=True)

    ordered["K"] = ordered["K"].astype(int)

    ordered["Silhouette Score"] = ordered[
        "Silhouette Score"
    ].astype(float)

    ordered = ordered.sort_values(
        by=[
            "Silhouette Score",
            "K"
        ],
        ascending=[
            False,
            True
        ]
    )

    return int(
        ordered.iloc[0]["K"]
    )


# ========================================
# 10. Analyze a selected K
# ========================================

def analyze_selected_k(
    scaled_matrix,
    n_clusters
):
    """
    Train a selected candidate model and
    calculate detailed silhouette statistics.
    """

    try:

        model = fit_evaluation_model(

            scaled_matrix,

            n_clusters
        )

    except ModelEvaluationError as error:

        raise SilhouetteAnalysisError(
            str(error)
        ) from error

    labels = model.labels_

    if len(np.unique(labels)) != n_clusters:

        raise SilhouetteAnalysisError(
            "Actual cluster count differs from "
            "the requested cluster count."
        )

    scores = calculate_silhouette_samples(

        scaled_matrix,

        labels
    )

    sample_results = build_sample_results(

        labels,

        scores,

        index=getattr(
            scaled_matrix,
            "index",
            None
        )
    )

    cluster_summary = (
        get_cluster_silhouette_summary(
            sample_results
        )
    )

    average_score = float(
        scores.mean()
    )

    negative_count = int(
        np.sum(scores < 0)
    )

    return {

        "k": int(n_clusters),

        "score": average_score,

        "interpretation": (
            interpret_silhouette_score(
                average_score
            )
        ),

        "labels": labels.copy(),

        "sample_scores": scores,

        "sample_results": sample_results,

        "cluster_summary": cluster_summary,

        "negative_samples": negative_count,

        "negative_percentage": (
            negative_count / len(scores) * 100
        ),

        "wcss": float(model.inertia_)
    }


# ========================================
# 11. Create score comparison chart
# ========================================

def create_silhouette_score_chart(
    results,
    best_k=None
):
    """
    Compare average silhouette scores
    across candidate cluster counts.
    """

    validate_silhouette_results(
        results
    )

    ordered = results.copy(deep=True)

    ordered["K"] = ordered["K"].astype(int)

    ordered["Silhouette Score"] = ordered[
        "Silhouette Score"
    ].astype(float)

    ordered = ordered.sort_values("K")

    if best_k is None:

        best_k = get_best_silhouette_k(
            ordered
        )

    if best_k not in ordered["K"].tolist():

        raise SilhouetteAnalysisError(
            "Selected K is not present in the results."
        )

    fig = go.Figure()

    fig.add_trace(

        go.Scatter(

            x=ordered["K"],

            y=ordered["Silhouette Score"],

            mode="lines+markers",

            name="Silhouette Score",

            line=dict(
                color="#2563EB",
                width=3
            ),

            marker=dict(
                size=9
            ),

            hovertemplate=(
                "Clusters: %{x}<br>"
                "Silhouette: %{y:.4f}"
                "<extra></extra>"
            )
        )
    )

    best_score = float(

        ordered.loc[

            ordered["K"] == best_k,

            "Silhouette Score"

        ].iloc[0]
    )

    fig.add_trace(

        go.Scatter(

            x=[best_k],

            y=[best_score],

            mode="markers",

            name="Selected Candidate",

            marker=dict(

                color="#0D9488",

                size=15,

                symbol="diamond",

                line=dict(
                    color="white",
                    width=2
                )
            )
        )
    )

    fig.add_hline(

        y=0,

        line_dash="dot",

        line_color="#94A3B8"
    )

    fig.update_layout(

        title="Silhouette Score by Cluster Count",

        xaxis_title="Number of Clusters (K)",

        yaxis_title="Average Silhouette Score"
    )

    fig.update_xaxes(

        tickmode="array",

        tickvals=ordered["K"].tolist()
    )

    fig.update_yaxes(
        range=[-1, 1]
    )

    return apply_chart_theme(
        fig,
        height=420
    )


# ========================================
# 12. Create detailed silhouette plot
# ========================================

def create_silhouette_distribution_chart(
    sample_results
):
    """
    Display individual customer coefficients
    grouped by their assigned cluster.

    Each horizontal bar represents a customer.
    """

    summary = get_cluster_silhouette_summary(
        sample_results
    )

    validated = build_sample_results(

        sample_results["Cluster"].to_numpy(),

        sample_results[
            "Silhouette Coefficient"
        ].to_numpy()
    )

    fig = go.Figure()

    y_lower = 0

    tick_values = []

    tick_labels = []

    for cluster in summary["Cluster"]:

        group = validated.loc[
            validated["Cluster"] == cluster
        ]

        scores = np.sort(

            group[
                "Silhouette Coefficient"
            ].to_numpy()
        )

        size = len(scores)

        positions = np.arange(

            y_lower,

            y_lower + size
        )

        fig.add_trace(

            go.Bar(

                x=scores,

                y=positions,

                orientation="h",

                width=1,

                name=f"Cluster {cluster}",

                marker_color=CLUSTER_COLORS[
                    int(cluster) % len(CLUSTER_COLORS)
                ],

                hovertemplate=(
                    f"Cluster {cluster}<br>"
                    "Silhouette: %{x:.4f}"
                    "<extra></extra>"
                )
            )
        )

        tick_values.append(

            y_lower + (size - 1) / 2
        )

        tick_labels.append(
            f"Cluster {cluster}"
        )

        y_lower += size + 5

    average_score = float(

        validated[
            "Silhouette Coefficient"
        ].mean()
    )

    fig.add_vline(

        x=average_score,

        line_dash="dash",

        line_color="#DC2626",

        annotation_text=(
            f"Mean: {average_score:.4f}"
        ),

        annotation_position="top right"
    )

    fig.update_layout(

        title="Customer Silhouette Distribution",

        xaxis_title="Silhouette Coefficient",

        yaxis_title="Customer Clusters",

        barmode="overlay",

        bargap=0,

        showlegend=False
    )

    fig.update_xaxes(
        range=[-1, 1]
    )

    fig.update_yaxes(

        tickmode="array",

        tickvals=tick_values,

        ticktext=tick_labels
    )

    height = min(

        1200,

        max(450, len(validated) * 2 + 150)
    )

    return apply_chart_theme(
        fig,
        height=height
    )


# ========================================
# 13. Complete silhouette workflow
# ========================================

def run_silhouette_analysis(
    df,
    features=None
):
    """
    Prepare the dataset, evaluate candidate
    cluster counts and analyze the best
    silhouette candidate.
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

        raise SilhouetteAnalysisError(
            f"Data preparation failed: {error}"
        ) from error

    scaled_matrix = prepared[
        "scaled_matrix"
    ]

    candidates = prepared[
        "candidate_clusters"
    ]

    results = evaluate_silhouette(

        scaled_matrix,

        candidates
    )

    best_k = get_best_silhouette_k(
        results
    )

    details = analyze_selected_k(

        scaled_matrix,

        best_k
    )

    return {

        "features": prepared["features"],

        "n_samples": prepared["n_samples"],

        "n_features": prepared["n_features"],

        "candidate_clusters": candidates,

        "results": results,

        "best_k": best_k,

        "best_score": details["score"],

        "interpretation": details[
            "interpretation"
        ],

        "details": details,

        "score_chart": (
            create_silhouette_score_chart(

                results,

                best_k
            )
        ),

        "distribution_chart": (
            create_silhouette_distribution_chart(

                details["sample_results"]
            )
        )
    }
