
"""
Model evaluation module for SegmentIQ.

Step 5.4:
- Evaluate multiple K-Means models.
- Calculate WCSS and inertia reductions.
- Detect a potential elbow point.
- Generate interactive Plotly elbow charts.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from sklearn.cluster import KMeans

from src.feature_selection import FeatureSelectionError

from src.ml_config import (
    get_kmeans_params
)

from src.ml_preprocessing import (
    MLPreprocessingError,
    prepare_ml_data,
    validate_numeric_matrix
)

from src.clustering import (
    ClusteringError,
    fit_kmeans
)

from src.visualizations import (
    apply_chart_theme
)


# ========================================
# Evaluation configuration
# ========================================

MIN_ELBOW_DISTANCE = 0.02

EVALUATION_COLUMNS = [
    "K",
    "WCSS",
    "Iterations",
    "Actual Clusters",
    "WCSS Reduction",
    "Reduction Percentage",
    "Cumulative Reduction Percentage"
]


# ========================================
# Custom exception
# ========================================

class ModelEvaluationError(Exception):
    """Raised when model evaluation fails."""
    pass


# ========================================
# 1. Generate elbow candidate values
# ========================================

def get_elbow_candidates(candidate_clusters):
    """
    Include K=1 as the WCSS baseline.

    Existing segmentation candidates remain
    unchanged.
    """

    if not isinstance(
        candidate_clusters,
        (list, tuple)
    ):

        raise ModelEvaluationError(
            "Candidate clusters must be a list or tuple."
        )

    if not candidate_clusters:

        raise ModelEvaluationError(
            "No candidate cluster counts available."
        )

    for k in candidate_clusters:

        try:

            get_kmeans_params(k)

        except ValueError as error:

            raise ModelEvaluationError(
                str(error)
            ) from error

    candidates = sorted(
        set(candidate_clusters)
    )

    expected = list(
        range(2, candidates[-1] + 1)
    )

    if candidates != expected:

        raise ModelEvaluationError(
            "Elbow candidates must form a consecutive "
            "range beginning with K=2."
        )

    return [1] + candidates


# ========================================
# 2. Train evaluation model
# ========================================

def fit_evaluation_model(
    scaled_matrix,
    n_clusters
):
    """
    Fit one K-Means model for evaluation.

    K=1 is supported only for the elbow baseline.
    """

    try:

        validate_numeric_matrix(
            scaled_matrix
        )

        if (
            isinstance(n_clusters, bool)
            or not isinstance(n_clusters, int)
        ):

            raise ModelEvaluationError(
                "Cluster count must be an integer."
            )

        if n_clusters == 1:

            params = get_kmeans_params(2)

            params["n_clusters"] = 1

            model = KMeans(**params)

            model.fit(scaled_matrix)

        else:

            model = fit_kmeans(
                scaled_matrix,
                n_clusters
            )

    except (
        MLPreprocessingError,
        ClusteringError,
        ValueError,
        TypeError
    ) as error:

        raise ModelEvaluationError(
            f"Evaluation model training failed: {error}"
        ) from error

    if not np.isfinite(model.inertia_):

        raise ModelEvaluationError(
            "Model produced non-finite inertia."
        )

    return model


# ========================================
# 3. Validate WCSS results
# ========================================

def validate_wcss_results(results):
    """
    Validate the K and WCSS columns.
    """

    if not isinstance(results, pd.DataFrame):

        raise ModelEvaluationError(
            "WCSS results must be a DataFrame."
        )

    if results.empty:

        raise ModelEvaluationError(
            "WCSS results cannot be empty."
        )

    if not {"K", "WCSS"}.issubset(
        results.columns
    ):

        raise ModelEvaluationError(
            "Results must contain K and WCSS columns."
        )

    if results.columns.duplicated().any():

        raise ModelEvaluationError(
            "Results contain duplicate columns."
        )

    try:

        k_values = results["K"].to_numpy(
            dtype=float
        )

        wcss_values = results["WCSS"].to_numpy(
            dtype=float
        )

    except (ValueError, TypeError) as error:

        raise ModelEvaluationError(
            "K and WCSS must be numerical."
        ) from error

    if not np.isfinite(k_values).all():

        raise ModelEvaluationError(
            "Cluster counts must be finite."
        )

    if not np.isfinite(wcss_values).all():

        raise ModelEvaluationError(
            "WCSS values must be finite."
        )

    if np.any(k_values < 1):

        raise ModelEvaluationError(
            "Cluster counts must be positive."
        )

    if np.any(k_values != np.floor(k_values)):

        raise ModelEvaluationError(
            "Cluster counts must be whole numbers."
        )

    if len(np.unique(k_values)) != len(k_values):

        raise ModelEvaluationError(
            "Duplicate cluster counts are not allowed."
        )

    if np.any(wcss_values < 0):

        raise ModelEvaluationError(
            "WCSS values cannot be negative."
        )

    return True


# ========================================
# 4. Calculate WCSS reductions
# ========================================

def calculate_wcss_reductions(results):
    """
    Calculate absolute, relative and cumulative
    WCSS reductions.

    The first row has no previous model.
    """

    validate_wcss_results(results)

    evaluated = results.copy(deep=True)

    evaluated["K"] = evaluated["K"].astype(int)

    evaluated["WCSS"] = evaluated["WCSS"].astype(float)

    evaluated = evaluated.sort_values(
        "K"
    ).reset_index(drop=True)

    previous_wcss = evaluated["WCSS"].shift(1)

    evaluated["WCSS Reduction"] = (
        previous_wcss - evaluated["WCSS"]
    )

    evaluated["Reduction Percentage"] = (
        evaluated["WCSS Reduction"]
        / previous_wcss.replace(0, np.nan)
        * 100
    )

    baseline_wcss = float(
        evaluated["WCSS"].iloc[0]
    )

    if baseline_wcss > 0:

        evaluated["Cumulative Reduction Percentage"] = (
            (
                baseline_wcss - evaluated["WCSS"]
            )
            / baseline_wcss
            * 100
        )

    else:

        evaluated["Cumulative Reduction Percentage"] = (
            np.nan
        )

    return evaluated


# ========================================
# 5. Evaluate candidate cluster counts
# ========================================

def evaluate_wcss(
    scaled_matrix,
    candidate_clusters
):
    """
    Train candidate models using the same
    standardized feature matrix.
    """

    try:

        validate_numeric_matrix(
            scaled_matrix
        )

    except MLPreprocessingError as error:

        raise ModelEvaluationError(
            str(error)
        ) from error

    elbow_candidates = get_elbow_candidates(
        candidate_clusters
    )

    records = []

    for k in elbow_candidates:

        model = fit_evaluation_model(
            scaled_matrix,
            k
        )

        records.append({

            "K": int(k),

            "WCSS": float(
                model.inertia_
            ),

            "Iterations": int(
                model.n_iter_
            ),

            "Actual Clusters": int(
                len(np.unique(model.labels_))
            )
        })

    results = pd.DataFrame(records)

    results = calculate_wcss_reductions(
        results
    )

    return results[EVALUATION_COLUMNS]


# ========================================
# 6. Detect potential elbow point
# ========================================

def detect_elbow(
    results,
    min_distance=MIN_ELBOW_DISTANCE
):
    """
    Detect a potential elbow using normalized
    perpendicular distance below the line
    connecting the first and last points.

    Returns None if a reliable candidate
    cannot be identified by this heuristic.
    """

    validate_wcss_results(results)

    if (
        isinstance(min_distance, bool)
        or not isinstance(
            min_distance,
            (int, float)
        )
        or not np.isfinite(min_distance)
        or not 0 <= min_distance <= 1
    ):

        raise ModelEvaluationError(
            "Minimum elbow distance must be "
            "between 0 and 1."
        )

    ordered = results.copy(deep=True)

    ordered["K"] = ordered["K"].astype(int)

    ordered["WCSS"] = ordered["WCSS"].astype(float)

    ordered = ordered.sort_values(
        "K"
    ).reset_index(drop=True)

    if len(ordered) < 3:

        return None

    k_values = ordered["K"].to_numpy(
        dtype=float
    )

    wcss_values = ordered["WCSS"].to_numpy(
        dtype=float
    )

    k_range = k_values[-1] - k_values[0]

    wcss_range = (
        wcss_values.max()
        - wcss_values.min()
    )

    if k_range <= 0:

        return None

    if np.isclose(
        wcss_range,
        0,
        atol=1e-12,
        rtol=0
    ):

        return None

    tolerance = (
        1e-10
        * max(1.0, wcss_values.max())
    )

    # A materially increasing WCSS curve
    # is unsuitable for this heuristic.

    if np.any(
        np.diff(wcss_values) > tolerance
    ):

        return None

    x = (
        k_values - k_values[0]
    ) / k_range

    y = (
        wcss_values - wcss_values.min()
    ) / wcss_range

    dx = x[-1] - x[0]

    dy = y[-1] - y[0]

    line_length = np.hypot(dx, dy)

    if line_length <= 0:

        return None

    # Positive values indicate points below
    # the endpoint line.

    distances = (
        dy * (x - x[0])
        - dx * (y - y[0])
    ) / line_length

    interior_distances = distances[1:-1]

    best_position = int(
        np.argmax(interior_distances)
    ) + 1

    best_distance = float(
        distances[best_position]
    )

    if best_distance <= max(
        min_distance,
        1e-12
    ):

        return None

    return int(
        k_values[best_position]
    )


# ========================================
# 7. Generate elbow summary
# ========================================

def get_elbow_summary(
    results,
    elbow_k
):
    """
    Summarize the calculated WCSS results
    without inventing an optimal K.
    """

    evaluated = calculate_wcss_reductions(
        results
    )

    baseline = evaluated.iloc[0]

    final = evaluated.iloc[-1]

    if elbow_k is not None:

        if elbow_k not in evaluated["K"].tolist():

            raise ModelEvaluationError(
                "Elbow K is not present in the results."
            )

        elbow_row = evaluated.loc[
            evaluated["K"] == elbow_k
        ].iloc[0]

        elbow_wcss = float(
            elbow_row["WCSS"]
        )

        reduction = elbow_row[
            "Cumulative Reduction Percentage"
        ]

        elbow_reduction = (
            None
            if pd.isna(reduction)
            else float(reduction)
        )

    else:

        elbow_wcss = None

        elbow_reduction = None

    return {

        "evaluated_models": int(
            len(evaluated)
        ),

        "minimum_k": int(
            baseline["K"]
        ),

        "maximum_k": int(
            final["K"]
        ),

        "baseline_wcss": float(
            baseline["WCSS"]
        ),

        "final_wcss": float(
            final["WCSS"]
        ),

        "elbow_k": elbow_k,

        "elbow_wcss": elbow_wcss,

        "elbow_reduction_percentage": (
            elbow_reduction
        ),

        "elbow_detected": (
            elbow_k is not None
        ),

        "wcss_nonincreasing": bool(

            np.all(

                np.diff(
                    evaluated["WCSS"].to_numpy()
                )

                <= 1e-10 * max(
                    1.0,
                    evaluated["WCSS"].max()
                )
            )
        )
    }


# ========================================
# 8. Create interactive elbow chart
# ========================================

def create_elbow_chart(
    results,
    elbow_k=None
):
    """
    Generate an interactive Plotly WCSS chart.
    """

    evaluated = calculate_wcss_reductions(
        results
    )

    if elbow_k is not None:

        if elbow_k not in evaluated["K"].tolist():

            raise ModelEvaluationError(
                "Elbow K is not present in the results."
            )

    fig = go.Figure()

    fig.add_trace(

        go.Scatter(

            x=evaluated["K"],

            y=evaluated["WCSS"],

            mode="lines+markers",

            name="WCSS",

            line=dict(
                color="#2563EB",
                width=3
            ),

            marker=dict(
                size=9
            ),

            customdata=evaluated[
                ["Reduction Percentage"]
            ].to_numpy(),

            hovertemplate=(
                "Clusters: %{x}<br>"
                "WCSS: %{y:.4f}<br>"
                "Reduction: %{customdata[0]:.2f}%"
                "<extra></extra>"
            )
        )
    )

    if elbow_k is not None:

        elbow_wcss = float(

            evaluated.loc[
                evaluated["K"] == elbow_k,
                "WCSS"
            ].iloc[0]
        )

        fig.add_trace(

            go.Scatter(

                x=[elbow_k],

                y=[elbow_wcss],

                mode="markers",

                name="Elbow Candidate",

                marker=dict(
                    color="#0D9488",
                    size=15,
                    symbol="diamond",
                    line=dict(
                        color="white",
                        width=2
                    )
                ),

                hovertemplate=(
                    "Elbow candidate: K=%{x}<br>"
                    "WCSS: %{y:.4f}"
                    "<extra></extra>"
                )
            )
        )

        fig.add_vline(

            x=elbow_k,

            line_dash="dash",

            line_color="#0D9488"
        )

    fig.update_layout(

        title="Elbow Method — WCSS Analysis",

        xaxis_title="Number of Clusters (K)",

        yaxis_title="Within-Cluster Sum of Squares",

        hovermode="closest"
    )

    fig.update_xaxes(
        tickmode="array",
        tickvals=evaluated["K"].tolist()
    )

    fig.update_yaxes(
        rangemode="tozero"
    )

    return apply_chart_theme(
        fig,
        height=420
    )


# ========================================
# 9. Create WCSS reduction chart
# ========================================

def create_wcss_reduction_chart(results):
    """
    Visualize absolute WCSS improvement
    between consecutive cluster counts.
    """

    evaluated = calculate_wcss_reductions(
        results
    )

    reductions = evaluated.dropna(
        subset=["WCSS Reduction"]
    )

    fig = go.Figure()

    fig.add_trace(

        go.Bar(

            x=reductions["K"],

            y=reductions["WCSS Reduction"],

            name="WCSS Reduction",

            marker_color=[
                "#0D9488" if value >= 0
                else "#DC2626"

                for value in reductions[
                    "WCSS Reduction"
                ]
            ],

            customdata=reductions[
                ["Reduction Percentage"]
            ].to_numpy(),

            hovertemplate=(
                "Clusters: %{x}<br>"
                "WCSS reduction: %{y:.4f}<br>"
                "Percentage: %{customdata[0]:.2f}%"
                "<extra></extra>"
            )
        )
    )

    fig.update_layout(

        title="WCSS Reduction by Cluster Count",

        xaxis_title="Number of Clusters (K)",

        yaxis_title="Absolute WCSS Reduction"
    )

    fig.update_xaxes(
        tickmode="array",
        tickvals=reductions["K"].tolist()
    )

    return apply_chart_theme(
        fig,
        height=380
    )


# ========================================
# 10. Complete elbow analysis workflow
# ========================================

def run_elbow_analysis(
    df,
    features=None
):
    """
    Prepare the cleaned customer dataset,
    evaluate candidate K values, detect an
    elbow candidate and generate charts.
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

        raise ModelEvaluationError(
            f"Data preparation failed: {error}"
        ) from error

    results = evaluate_wcss(

        prepared["scaled_matrix"],

        prepared["candidate_clusters"]
    )

    elbow_k = detect_elbow(
        results
    )

    summary = get_elbow_summary(
        results,
        elbow_k
    )

    return {

        "features": prepared["features"],

        "n_samples": prepared["n_samples"],

        "n_features": prepared["n_features"],

        "candidate_clusters": prepared[
            "candidate_clusters"
        ],

        "elbow_candidates": results[
            "K"
        ].tolist(),

        "results": results,

        "elbow_k": elbow_k,

        "summary": summary,

        "elbow_chart": create_elbow_chart(
            results,
            elbow_k
        ),

        "reduction_chart": (
            create_wcss_reduction_chart(
                results
            )
        )
    }
