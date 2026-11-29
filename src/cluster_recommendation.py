
"""
Cluster recommendation module for SegmentIQ.

Phase 5 - Step 5.6

Responsibilities:
- Combine WCSS and silhouette evaluation.
- Recommend a suitable number of clusters.
- Provide transparent recommendation reasoning.
- Generate candidate comparison tables.
- Identify evaluation limitations.
- Create interactive comparison charts.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from plotly.subplots import make_subplots

from src.feature_selection import FeatureSelectionError

from src.ml_config import (
    MIN_CLUSTERS,
    MAX_CLUSTERS
)

from src.ml_preprocessing import (
    MLPreprocessingError,
    prepare_ml_data
)

from src.model_evaluation import (
    ModelEvaluationError,
    validate_wcss_results,
    calculate_wcss_reductions,
    evaluate_wcss,
    detect_elbow,
    create_elbow_chart
)

from src.silhouette_analysis import (
    SilhouetteAnalysisError,
    validate_silhouette_results,
    evaluate_silhouette,
    get_best_silhouette_k,
    interpret_silhouette_score,
    create_silhouette_score_chart
)

from src.visualizations import apply_chart_theme


# ========================================
# Configuration
# ========================================

DEFAULT_SCORE_TOLERANCE = 0.03

LOW_SEPARATION_THRESHOLD = 0.25

RECOMMENDATION_COLUMNS = [
    "K",
    "WCSS",
    "WCSS Reduction",
    "Reduction Percentage",
    "Cumulative Reduction Percentage",
    "Silhouette Score",
    "Silhouette Gap",
    "Within Tolerance",
    "Elbow Candidate",
    "Best Silhouette Candidate",
    "Recommended"
]


# ========================================
# Custom exception
# ========================================

class ClusterRecommendationError(Exception):
    """Raised when cluster recommendation fails."""
    pass


# ========================================
# 1. Validate score tolerance
# ========================================

def validate_score_tolerance(tolerance):
    """
    Validate the absolute silhouette score tolerance.
    """

    if (
        isinstance(tolerance, (bool, np.bool_))
        or not isinstance(
            tolerance,
            (int, float, np.integer, np.floating)
        )
        or not np.isfinite(tolerance)
        or not 0 <= tolerance <= 2
    ):

        raise ClusterRecommendationError(
            "Score tolerance must be a finite "
            "number between 0 and 2."
        )

    return float(tolerance)


# ========================================
# 2. Validate evaluation compatibility
# ========================================

def validate_evaluation_compatibility(
    wcss_results,
    silhouette_results
):
    """
    Ensure that both evaluation tables contain
    the same eligible cluster counts.

    K=1 is permitted only in WCSS results.
    """

    try:

        validate_wcss_results(
            wcss_results
        )

        validate_silhouette_results(
            silhouette_results
        )

    except (
        ModelEvaluationError,
        SilhouetteAnalysisError
    ) as error:

        raise ClusterRecommendationError(
            f"Invalid evaluation results: {error}"
        ) from error

    wcss_k = set(
        wcss_results["K"].astype(int)
    )

    silhouette_k = set(
        silhouette_results["K"].astype(int)
    )

    if 1 not in wcss_k:

        raise ClusterRecommendationError(
            "WCSS results must include K=1 "
            "as the baseline."
        )

    if wcss_k - {1} != silhouette_k:

        raise ClusterRecommendationError(
            "WCSS and silhouette candidate "
            "cluster counts do not match."
        )

    if any(
        k < MIN_CLUSTERS or k > MAX_CLUSTERS
        for k in silhouette_k
    ):

        raise ClusterRecommendationError(
            "Candidate cluster counts are "
            "outside the configured range."
        )

    expected = set(
        range(2, max(silhouette_k) + 1)
    )

    if silhouette_k != expected:

        raise ClusterRecommendationError(
            "Candidate cluster counts must "
            "form a consecutive range."
        )

    # When silhouette results contain WCSS,
    # check that both evaluations are consistent.

    if "WCSS" in silhouette_results.columns:

        try:

            left = wcss_results[
                ["K", "WCSS"]
            ].copy()

            right = silhouette_results[
                ["K", "WCSS"]
            ].copy()

            left["K"] = left["K"].astype(int)

            right["K"] = right["K"].astype(int)

            left["WCSS"] = left[
                "WCSS"
            ].astype(float)

            right["WCSS"] = right[
                "WCSS"
            ].astype(float)

            matched = left.merge(
                right,
                on="K",
                suffixes=("_elbow", "_silhouette")
            )

            consistent = np.allclose(

                matched["WCSS_elbow"],

                matched["WCSS_silhouette"],

                rtol=1e-7,

                atol=1e-9
            )

        except (ValueError, TypeError) as error:

            raise ClusterRecommendationError(
                "Invalid WCSS values in "
                "silhouette results."
            ) from error

        if not consistent:

            raise ClusterRecommendationError(
                "WCSS values differ between "
                "the two evaluation methods."
            )

    return True


# ========================================
# 3. Validate elbow candidate
# ========================================

def validate_elbow_candidate(
    elbow_k,
    candidate_clusters
):
    """
    Validate a detected elbow candidate.

    None represents an undetected elbow.
    """

    if elbow_k is None:

        return None

    if (
        isinstance(elbow_k, (bool, np.bool_))
        or not isinstance(
            elbow_k,
            (int, np.integer)
        )
    ):

        raise ClusterRecommendationError(
            "Elbow K must be an integer or None."
        )

    if elbow_k not in candidate_clusters:

        raise ClusterRecommendationError(
            "Elbow K is not an eligible "
            "segmentation candidate."
        )

    return int(elbow_k)


# ========================================
# 4. Generate recommendation
# ========================================

def recommend_cluster_count(
    wcss_results,
    silhouette_results,
    elbow_k=None,
    tolerance=DEFAULT_SCORE_TOLERANCE
):
    """
    Recommend a suitable K using both metrics.

    The recommendation is a heuristic,
    not a guaranteed globally optimal solution.
    """

    tolerance = validate_score_tolerance(
        tolerance
    )

    validate_evaluation_compatibility(

        wcss_results,

        silhouette_results
    )

    silhouette_table = (
        silhouette_results.copy(deep=True)
    )

    silhouette_table["K"] = (
        silhouette_table["K"].astype(int)
    )

    silhouette_table["Silhouette Score"] = (
        silhouette_table[
            "Silhouette Score"
        ].astype(float)
    )

    silhouette_table = (
        silhouette_table.sort_values("K")
        .reset_index(drop=True)
    )

    candidates = silhouette_table[
        "K"
    ].tolist()

    elbow_k = validate_elbow_candidate(

        elbow_k,

        candidates
    )

    best_k = get_best_silhouette_k(
        silhouette_table
    )

    score_lookup = dict(

        zip(

            silhouette_table["K"],

            silhouette_table[
                "Silhouette Score"
            ]
        )
    )

    best_score = float(
        score_lookup[best_k]
    )

    elbow_score = None

    score_gap = None

    if elbow_k is not None:

        elbow_score = float(
            score_lookup[elbow_k]
        )

        score_gap = max(

            0.0,

            best_score - elbow_score
        )

    # ------------------------------------
    # Scenario 1: Only one candidate
    # ------------------------------------

    if len(candidates) == 1:

        recommended_k = candidates[0]

        decision = "single_candidate"

        evidence = "Limited evidence"

        reason = (
            f"K={recommended_k} is the only "
            "eligible candidate. No comparison "
            "between alternative cluster counts "
            "is possible."
        )

    # ------------------------------------
    # Scenario 2: No detected elbow
    # ------------------------------------

    elif elbow_k is None:

        recommended_k = best_k

        decision = "silhouette_only"

        evidence = "Single-metric support"

        reason = (
            "No clear elbow was detected. "
            f"K={best_k} has the highest "
            f"silhouette score of {best_score:.4f} "
            "among the evaluated candidates."
        )

    # ------------------------------------
    # Scenario 3: Both methods agree
    # ------------------------------------

    elif elbow_k == best_k:

        recommended_k = best_k

        decision = "agreement"

        evidence = "Both metrics agree"

        reason = (
            f"Both the Elbow Method and "
            f"Silhouette Analysis support K={best_k}. "
            f"The silhouette score is "
            f"{best_score:.4f}."
        )

    # ------------------------------------
    # Scenario 4: Comparable scores
    # ------------------------------------

    elif score_gap <= tolerance + 1e-12:

        recommended_k = elbow_k

        decision = "elbow_within_tolerance"

        evidence = "Both metrics support"

        reason = (
            f"The elbow candidate K={elbow_k} "
            f"has a silhouette score of "
            f"{elbow_score:.4f}. Its score gap "
            f"of {score_gap:.4f} is within "
            f"the configured tolerance of "
            f"{tolerance:.4f}. The elbow "
            "candidate is therefore preferred."
        )

    # ------------------------------------
    # Scenario 5: Significant disagreement
    # ------------------------------------

    else:

        recommended_k = best_k

        decision = "silhouette_preferred"

        evidence = "Metrics disagree"

        reason = (
            f"The elbow candidate K={elbow_k} "
            f"has a silhouette score of "
            f"{elbow_score:.4f}, compared with "
            f"{best_score:.4f} for K={best_k}. "
            f"The score gap of {score_gap:.4f} "
            "exceeds the configured tolerance. "
            "The highest-scoring silhouette "
            "candidate is preferred."
        )

    recommended_score = float(

        score_lookup[recommended_k]
    )

    evaluated_wcss = (
        calculate_wcss_reductions(
            wcss_results
        )
    )

    recommended_row = evaluated_wcss.loc[

        evaluated_wcss["K"] == recommended_k

    ].iloc[0]

    recommended_wcss = float(
        recommended_row["WCSS"]
    )

    cumulative_reduction = recommended_row[
        "Cumulative Reduction Percentage"
    ]

    if pd.isna(cumulative_reduction):

        cumulative_reduction = None

    else:

        cumulative_reduction = float(
            cumulative_reduction
        )

    warnings = []

    if len(candidates) == 1:

        warnings.append(
            "Only one valid cluster count "
            "was available for evaluation."
        )

    if elbow_k is None:

        warnings.append(
            "No clear elbow was detected."
        )

    if recommended_score < LOW_SEPARATION_THRESHOLD:

        warnings.append(
            "The recommended model has weak "
            "or limited cluster separation "
            "under the configured interpretation."
        )

    if recommended_k == max(candidates):

        warnings.append(
            "The recommended K is at the upper "
            "boundary of the evaluated range. "
            "Additional cluster counts may "
            "produce different results."
        )

    if decision == "silhouette_preferred":

        warnings.append(
            "Elbow and silhouette evidence "
            "do not agree within the configured "
            "score tolerance."
        )

    wcss_values = evaluated_wcss[
        "WCSS"
    ].to_numpy(dtype=float)

    if np.any(

        np.diff(wcss_values)

        > 1e-10 * max(1.0, wcss_values.max())
    ):

        warnings.append(
            "Observed WCSS increases between "
            "some consecutive candidate models."
        )

    return {

        "recommended_k": int(
            recommended_k
        ),

        "recommended_score": recommended_score,

        "recommended_wcss": recommended_wcss,

        "recommended_wcss_reduction": (
            cumulative_reduction
        ),

        "elbow_k": elbow_k,

        "elbow_score": elbow_score,

        "best_silhouette_k": best_k,

        "best_silhouette_score": best_score,

        "score_gap": score_gap,

        "tolerance": tolerance,

        "decision": decision,

        "evidence": evidence,

        "reason": reason,

        "interpretation": (
            interpret_silhouette_score(
                recommended_score
            )
        ),

        "candidate_clusters": candidates,

        "warnings": warnings
    }


# ========================================
# 5. Build candidate comparison table
# ========================================

def build_recommendation_table(
    wcss_results,
    silhouette_results,
    recommendation
):
    """
    Combine both evaluation metrics into
    one candidate comparison table.
    """

    validate_evaluation_compatibility(

        wcss_results,

        silhouette_results
    )

    required_keys = {

        "recommended_k",

        "elbow_k",

        "best_silhouette_k",

        "best_silhouette_score",

        "tolerance"
    }

    if (
        not isinstance(recommendation, dict)
        or not required_keys.issubset(
            recommendation
        )
    ):

        raise ClusterRecommendationError(
            "Incomplete recommendation results."
        )

    wcss = calculate_wcss_reductions(
        wcss_results
    )

    wcss = wcss.loc[

        wcss["K"] >= MIN_CLUSTERS,

        [
            "K",
            "WCSS",
            "WCSS Reduction",
            "Reduction Percentage",
            "Cumulative Reduction Percentage"
        ]
    ].copy()

    silhouette = silhouette_results[
        ["K", "Silhouette Score"]
    ].copy()

    silhouette["K"] = silhouette[
        "K"
    ].astype(int)

    silhouette["Silhouette Score"] = (
        silhouette[
            "Silhouette Score"
        ].astype(float)
    )

    comparison = wcss.merge(

        silhouette,

        on="K",

        validate="one_to_one"
    )

    candidates = comparison["K"].tolist()

    if recommendation[
        "recommended_k"
    ] not in candidates:

        raise ClusterRecommendationError(
            "Recommended K is not available "
            "in the comparison results."
        )

    if recommendation[
        "best_silhouette_k"
    ] != get_best_silhouette_k(silhouette):

        raise ClusterRecommendationError(
            "Best silhouette candidate is inconsistent."
        )

    if not np.isclose(

        recommendation["best_silhouette_score"],

        silhouette["Silhouette Score"].max(),

        rtol=1e-9,

        atol=1e-12
    ):

        raise ClusterRecommendationError(
            "Best silhouette score is inconsistent."
        )

    tolerance = validate_score_tolerance(
        recommendation["tolerance"]
    )

    validate_elbow_candidate(

        recommendation["elbow_k"],

        candidates
    )

    comparison["Silhouette Gap"] = (

        recommendation[
            "best_silhouette_score"
        ]

        - comparison["Silhouette Score"]

    ).clip(lower=0)

    comparison["Within Tolerance"] = (

        comparison["Silhouette Gap"]

        <= tolerance + 1e-12
    )

    comparison["Elbow Candidate"] = (

        comparison["K"]

        == recommendation["elbow_k"]
    )

    comparison["Best Silhouette Candidate"] = (

        comparison["K"]

        == recommendation["best_silhouette_k"]
    )

    comparison["Recommended"] = (

        comparison["K"]

        == recommendation["recommended_k"]
    )

    return comparison[

        RECOMMENDATION_COLUMNS

    ].sort_values("K").reset_index(drop=True)


# ========================================
# 6. Create recommendation chart
# ========================================

def create_recommendation_chart(
    comparison
):
    """
    Display WCSS and silhouette evidence
    using two aligned chart panels.
    """

    if (
        not isinstance(comparison, pd.DataFrame)
        or comparison.empty
        or not set(
            RECOMMENDATION_COLUMNS
        ).issubset(comparison.columns)
    ):

        raise ClusterRecommendationError(
            "Valid candidate comparison "
            "results are required."
        )

    recommended = comparison.loc[
        comparison["Recommended"]
    ]

    if len(recommended) != 1:

        raise ClusterRecommendationError(
            "Exactly one recommended "
            "candidate is required."
        )

    ordered = comparison.sort_values(
        "K"
    )

    recommended_k = int(
        recommended["K"].iloc[0]
    )

    recommended_score = float(
        recommended[
            "Silhouette Score"
        ].iloc[0]
    )

    recommended_wcss = float(
        recommended["WCSS"].iloc[0]
    )

    fig = make_subplots(

        rows=2,

        cols=1,

        shared_xaxes=True,

        vertical_spacing=0.16,

        subplot_titles=(

            "WCSS by Cluster Count",

            "Silhouette Score by Cluster Count"
        )
    )

    fig.add_trace(

        go.Scatter(

            x=ordered["K"],

            y=ordered["WCSS"],

            mode="lines+markers",

            name="WCSS",

            line=dict(
                color="#2563EB",
                width=3
            ),

            hovertemplate=(
                "K: %{x}<br>"
                "WCSS: %{y:.4f}"
                "<extra></extra>"
            )
        ),

        row=1,

        col=1
    )

    fig.add_trace(

        go.Scatter(

            x=ordered["K"],

            y=ordered["Silhouette Score"],

            mode="lines+markers",

            name="Silhouette Score",

            line=dict(
                color="#7C3AED",
                width=3
            ),

            hovertemplate=(
                "K: %{x}<br>"
                "Silhouette: %{y:.4f}"
                "<extra></extra>"
            )
        ),

        row=2,

        col=1
    )

    for row, value in [

        (1, recommended_wcss),

        (2, recommended_score)
    ]:

        fig.add_trace(

            go.Scatter(

                x=[recommended_k],

                y=[value],

                mode="markers",

                name="Recommended K",

                legendgroup="recommended",

                showlegend=(row == 1),

                marker=dict(

                    color="#0D9488",

                    size=15,

                    symbol="diamond",

                    line=dict(
                        color="white",
                        width=2
                    )
                )
            ),

            row=row,

            col=1
        )

    fig.add_vline(

        x=recommended_k,

        line_dash="dash",

        line_color="#0D9488",

        row="all",

        col=1
    )

    fig.update_yaxes(

        title_text="WCSS",

        rangemode="tozero",

        row=1,

        col=1
    )

    fig.update_yaxes(

        title_text="Silhouette Score",

        range=[-1, 1],

        row=2,

        col=1
    )

    fig.update_xaxes(

        title_text="Number of Clusters (K)",

        tickmode="array",

        tickvals=ordered["K"].tolist(),

        row=2,

        col=1
    )

    fig.update_layout(

        title=(
            "Combined Model Evaluation — "
            f"Recommended K = {recommended_k}"
        ),

        hovermode="closest"
    )

    return apply_chart_theme(

        fig,

        height=650
    )


# ========================================
# 7. Complete recommendation workflow
# ========================================

def run_cluster_recommendation(
    df,
    features=None,
    tolerance=DEFAULT_SCORE_TOLERANCE
):
    """
    Execute the complete recommendation workflow.

    Both metrics use the same standardized
    feature matrix and K-Means configuration.
    """

    tolerance = validate_score_tolerance(
        tolerance
    )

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

        raise ClusterRecommendationError(
            f"Data preparation failed: {error}"
        ) from error

    scaled_matrix = prepared[
        "scaled_matrix"
    ]

    candidates = prepared[
        "candidate_clusters"
    ]

    try:

        wcss_results = evaluate_wcss(

            scaled_matrix,

            candidates
        )

        silhouette_results = evaluate_silhouette(

            scaled_matrix,

            candidates
        )

        elbow_k = detect_elbow(
            wcss_results
        )

    except (
        ModelEvaluationError,
        SilhouetteAnalysisError
    ) as error:

        raise ClusterRecommendationError(
            f"Model evaluation failed: {error}"
        ) from error

    recommendation = recommend_cluster_count(

        wcss_results,

        silhouette_results,

        elbow_k=elbow_k,

        tolerance=tolerance
    )

    comparison = build_recommendation_table(

        wcss_results,

        silhouette_results,

        recommendation
    )

    return {

        "features": prepared["features"],

        "n_samples": prepared["n_samples"],

        "n_features": prepared["n_features"],

        "candidate_clusters": candidates,

        "wcss_results": wcss_results,

        "silhouette_results": silhouette_results,

        "recommendation": recommendation,

        "comparison": comparison,

        "elbow_chart": create_elbow_chart(

            wcss_results,

            elbow_k
        ),

        "silhouette_chart": (
            create_silhouette_score_chart(

                silhouette_results,

                recommendation[
                    "best_silhouette_k"
                ]
            )
        ),

        "recommendation_chart": (
            create_recommendation_chart(
                comparison
            )
        )
    }
