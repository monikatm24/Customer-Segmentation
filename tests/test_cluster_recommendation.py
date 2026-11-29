
import numpy as np
import pandas as pd
import pytest
import plotly.graph_objects as go

from src.data_loader import load_default_dataset
from src.preprocessing import clean_dataset

from src.cluster_recommendation import (
    ClusterRecommendationError,
    DEFAULT_SCORE_TOLERANCE,
    RECOMMENDATION_COLUMNS,
    validate_score_tolerance,
    validate_evaluation_compatibility,
    validate_elbow_candidate,
    recommend_cluster_count,
    build_recommendation_table,
    create_recommendation_chart,
    run_cluster_recommendation
)


# ========================================
# Fixtures
# ========================================

@pytest.fixture
def wcss_results():

    return pd.DataFrame({

        "K": [1, 2, 3, 4, 5, 6],

        "WCSS": [

            400.0,

            250.0,

            160.0,

            100.0,

            75.0,

            68.0
        ]
    })


@pytest.fixture
def silhouette_results():

    return pd.DataFrame({

        "K": [2, 3, 4, 5, 6],

        "Silhouette Score": [

            0.36,

            0.44,

            0.53,

            0.55,

            0.49
        ]
    })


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
def recommendation(
    wcss_results,
    silhouette_results
):

    return recommend_cluster_count(

        wcss_results,

        silhouette_results,

        elbow_k=4
    )


@pytest.fixture
def comparison(
    wcss_results,
    silhouette_results,
    recommendation
):

    return build_recommendation_table(

        wcss_results,

        silhouette_results,

        recommendation
    )


@pytest.fixture(scope="module")
def default_analysis():

    raw_df = load_default_dataset()

    cleaned_df, _ = clean_dataset(
        raw_df
    )

    return run_cluster_recommendation(
        cleaned_df
    )


# ========================================
# Tests 1-12: Tolerance validation
# ========================================

@pytest.mark.parametrize(
    "tolerance",
    [
        0,
        0.01,
        0.03,
        0.1,
        2
    ]
)
def test_valid_tolerance(tolerance):

    assert validate_score_tolerance(
        tolerance
    ) == float(tolerance)


@pytest.mark.parametrize(
    "tolerance",
    [
        -0.01,
        2.1,
        np.nan,
        np.inf,
        "0.03",
        True,
        None
    ]
)
def test_invalid_tolerance(tolerance):

    with pytest.raises(
        ClusterRecommendationError
    ):

        validate_score_tolerance(
            tolerance
        )


# ========================================
# Tests 13-19: Evaluation compatibility
# ========================================

def test_compatible_results(
    wcss_results,
    silhouette_results
):

    assert validate_evaluation_compatibility(

        wcss_results,

        silhouette_results

    ) is True


def test_missing_baseline(
    wcss_results,
    silhouette_results
):

    with pytest.raises(
        ClusterRecommendationError
    ):

        validate_evaluation_compatibility(

            wcss_results.iloc[1:],

            silhouette_results
        )


def test_mismatched_candidates(
    wcss_results,
    silhouette_results
):

    with pytest.raises(
        ClusterRecommendationError
    ):

        validate_evaluation_compatibility(

            wcss_results,

            silhouette_results.iloc[:-1]
        )


def test_nonconsecutive_candidates(
    wcss_results,
    silhouette_results
):

    wcss = wcss_results.loc[
        wcss_results["K"] != 3
    ]

    silhouette = silhouette_results.loc[
        silhouette_results["K"] != 3
    ]

    with pytest.raises(
        ClusterRecommendationError
    ):

        validate_evaluation_compatibility(

            wcss,

            silhouette
        )


def test_invalid_evaluation_table(
    silhouette_results
):

    with pytest.raises(
        ClusterRecommendationError
    ):

        validate_evaluation_compatibility(

            pd.DataFrame(),

            silhouette_results
        )


def test_matching_wcss_values(
    wcss_results,
    silhouette_results
):

    silhouette = silhouette_results.copy()

    silhouette["WCSS"] = (

        wcss_results["WCSS"]

        .iloc[1:]

        .to_numpy()
    )

    assert validate_evaluation_compatibility(

        wcss_results,

        silhouette

    ) is True


def test_mismatched_wcss_values(
    wcss_results,
    silhouette_results
):

    silhouette = silhouette_results.copy()

    silhouette["WCSS"] = [

        250, 160, 100, 75, 999
    ]

    with pytest.raises(
        ClusterRecommendationError
    ):

        validate_evaluation_compatibility(

            wcss_results,

            silhouette
        )


# ========================================
# Tests 20-26: Elbow validation
# ========================================

def test_valid_elbow():

    assert validate_elbow_candidate(

        4,

        [2, 3, 4, 5]

    ) == 4


def test_no_elbow():

    assert validate_elbow_candidate(

        None,

        [2, 3, 4]

    ) is None


@pytest.mark.parametrize(
    "elbow",
    [1, 10, 3.5, "3", True]
)
def test_invalid_elbow(elbow):

    with pytest.raises(
        ClusterRecommendationError
    ):

        validate_elbow_candidate(

            elbow,

            [2, 3, 4, 5]
        )


# ========================================
# Tests 27-34: Recommendation rules
# ========================================

def test_both_methods_agree(
    wcss_results,
    silhouette_results
):

    result = recommend_cluster_count(

        wcss_results,

        silhouette_results,

        elbow_k=5
    )

    assert result["recommended_k"] == 5

    assert result["decision"] == "agreement"


def test_elbow_within_tolerance(
    recommendation
):

    assert recommendation[
        "recommended_k"
    ] == 4

    assert recommendation[
        "decision"
    ] == "elbow_within_tolerance"


def test_elbow_outside_tolerance(
    wcss_results,
    silhouette_results
):

    result = recommend_cluster_count(

        wcss_results,

        silhouette_results,

        elbow_k=3
    )

    assert result["recommended_k"] == 5

    assert result["decision"] == (
        "silhouette_preferred"
    )


def test_no_elbow_recommendation(
    wcss_results,
    silhouette_results
):

    result = recommend_cluster_count(

        wcss_results,

        silhouette_results
    )

    assert result["recommended_k"] == 5

    assert result["decision"] == (
        "silhouette_only"
    )


def test_exact_tolerance_boundary(
    wcss_results,
    silhouette_results
):

    result = recommend_cluster_count(

        wcss_results,

        silhouette_results,

        elbow_k=4,

        tolerance=0.02
    )

    assert result["recommended_k"] == 4


def test_zero_tolerance(
    wcss_results,
    silhouette_results
):

    result = recommend_cluster_count(

        wcss_results,

        silhouette_results,

        elbow_k=4,

        tolerance=0
    )

    assert result["recommended_k"] == 5


def test_equal_silhouette_scores(
    wcss_results,
    silhouette_results
):

    silhouette = silhouette_results.copy()

    silhouette.loc[

        silhouette["K"] == 3,

        "Silhouette Score"

    ] = 0.55

    result = recommend_cluster_count(

        wcss_results,

        silhouette
    )

    assert result[
        "best_silhouette_k"
    ] == 3


def test_single_candidate():

    wcss = pd.DataFrame({

        "K": [1, 2],

        "WCSS": [10.0, 3.0]
    })

    silhouette = pd.DataFrame({

        "K": [2],

        "Silhouette Score": [0.4]
    })

    result = recommend_cluster_count(

        wcss,

        silhouette
    )

    assert result["recommended_k"] == 2

    assert result["decision"] == (
        "single_candidate"
    )


# ========================================
# Tests 35-42: Recommendation metrics
# ========================================

def test_recommended_score(
    recommendation
):

    assert recommendation[
        "recommended_score"
    ] == pytest.approx(0.53)


def test_recommended_wcss(
    recommendation
):

    assert recommendation[
        "recommended_wcss"
    ] == pytest.approx(100)


def test_score_gap(
    recommendation
):

    assert recommendation[
        "score_gap"
    ] == pytest.approx(0.02)


def test_best_score(
    recommendation
):

    assert recommendation[
        "best_silhouette_score"
    ] == pytest.approx(0.55)


def test_wcss_reduction(
    recommendation
):

    assert recommendation[
        "recommended_wcss_reduction"
    ] == pytest.approx(75.0)


def test_default_tolerance(
    recommendation
):

    assert recommendation[
        "tolerance"
    ] == DEFAULT_SCORE_TOLERANCE


def test_recommendation_reason(
    recommendation
):

    assert "K=4" in recommendation[
        "reason"
    ]

    assert len(
        recommendation["reason"]
    ) > 20


def test_no_elbow_metrics(
    wcss_results,
    silhouette_results
):

    result = recommend_cluster_count(

        wcss_results,

        silhouette_results
    )

    assert result["elbow_k"] is None

    assert result["elbow_score"] is None

    assert result["score_gap"] is None


# ========================================
# Tests 43-47: Evaluation warnings
# ========================================

def test_low_separation_warning(
    wcss_results,
    silhouette_results
):

    silhouette = silhouette_results.copy()

    silhouette["Silhouette Score"] = [

        0.1, 0.15, 0.2, 0.21, 0.12
    ]

    result = recommend_cluster_count(

        wcss_results,

        silhouette
    )

    assert any(

        "weak" in warning.lower()

        for warning in result["warnings"]
    )


def test_missing_elbow_warning(
    wcss_results,
    silhouette_results
):

    result = recommend_cluster_count(

        wcss_results,

        silhouette_results
    )

    assert any(

        "no clear elbow" in warning.lower()

        for warning in result["warnings"]
    )


def test_upper_boundary_warning(
    wcss_results,
    silhouette_results
):

    silhouette = silhouette_results.copy()

    silhouette.loc[

        silhouette["K"] == 6,

        "Silhouette Score"

    ] = 0.8

    result = recommend_cluster_count(

        wcss_results,

        silhouette
    )

    assert any(

        "upper boundary" in warning.lower()

        for warning in result["warnings"]
    )


def test_disagreement_warning(
    wcss_results,
    silhouette_results
):

    result = recommend_cluster_count(

        wcss_results,

        silhouette_results,

        elbow_k=2
    )

    assert any(

        "do not agree" in warning.lower()

        for warning in result["warnings"]
    )


def test_wcss_increase_warning(
    wcss_results,
    silhouette_results
):

    wcss = wcss_results.copy()

    wcss.loc[

        wcss["K"] == 6,

        "WCSS"

    ] = 90

    result = recommend_cluster_count(

        wcss,

        silhouette_results
    )

    assert any(

        "wcss increases" in warning.lower()

        for warning in result["warnings"]
    )


# ========================================
# Tests 48-54: Comparison table
# ========================================

def test_comparison_columns(comparison):

    assert list(
        comparison.columns
    ) == RECOMMENDATION_COLUMNS


def test_comparison_candidate_count(
    comparison
):

    assert len(comparison) == 5

    assert comparison["K"].tolist() == [

        2, 3, 4, 5, 6
    ]


def test_single_recommended_row(
    comparison
):

    assert comparison[
        "Recommended"
    ].sum() == 1


def test_recommended_row_value(
    comparison
):

    row = comparison.loc[
        comparison["Recommended"]
    ].iloc[0]

    assert row["K"] == 4


def test_elbow_flag(comparison):

    row = comparison.loc[
        comparison["Elbow Candidate"]
    ].iloc[0]

    assert row["K"] == 4


def test_best_silhouette_flag(
    comparison
):

    row = comparison.loc[
        comparison["Best Silhouette Candidate"]
    ].iloc[0]

    assert row["K"] == 5


def test_within_tolerance_flag(
    comparison
):

    selected = comparison.loc[

        comparison["Within Tolerance"],

        "K"
    ].tolist()

    assert selected == [4, 5]


# ========================================
# Tests 55-59: Visualization
# ========================================

def test_recommendation_chart_type(
    comparison
):

    fig = create_recommendation_chart(
        comparison
    )

    assert isinstance(fig, go.Figure)


def test_recommendation_chart_traces(
    comparison
):

    fig = create_recommendation_chart(
        comparison
    )

    assert len(fig.data) == 4


def test_chart_recommended_markers(
    comparison
):

    fig = create_recommendation_chart(
        comparison
    )

    assert list(fig.data[2].x) == [4]

    assert list(fig.data[3].x) == [4]


def test_chart_silhouette_range(
    comparison
):

    fig = create_recommendation_chart(
        comparison
    )

    assert list(
        fig.layout.yaxis2.range
    ) == [-1, 1]


def test_invalid_chart_results():

    with pytest.raises(
        ClusterRecommendationError
    ):

        create_recommendation_chart(
            pd.DataFrame()
        )


# ========================================
# Tests 60-66: Complete workflow
# ========================================

def test_complete_workflow(
    sample_customers
):

    result = run_cluster_recommendation(
        sample_customers
    )

    assert result["n_samples"] == 9

    assert result["n_features"] == 2

    assert isinstance(

        result["recommendation_chart"],

        go.Figure
    )


def test_synthetic_recommended_k(
    sample_customers
):

    result = run_cluster_recommendation(
        sample_customers
    )

    assert result[
        "recommendation"
    ]["recommended_k"] == 3


def test_three_feature_workflow(
    sample_customers
):

    features = [

        "Age",

        "Annual Income (k$)",

        "Spending Score (1-100)"
    ]

    result = run_cluster_recommendation(

        sample_customers,

        features=features
    )

    assert result["n_features"] == 3

    assert result["features"] == features


def test_minimum_dataset(
    sample_customers
):

    small_df = sample_customers.iloc[
        [0, 3, 6]
    ].copy()

    result = run_cluster_recommendation(
        small_df
    )

    assert result[
        "recommendation"
    ]["recommended_k"] == 2

    assert result[
        "recommendation"
    ]["decision"] == "single_candidate"


def test_empty_dataset():

    with pytest.raises(
        ClusterRecommendationError
    ):

        run_cluster_recommendation(
            pd.DataFrame()
        )


def test_invalid_features(
    sample_customers
):

    with pytest.raises(
        ClusterRecommendationError
    ):

        run_cluster_recommendation(

            sample_customers,

            features=["CustomerID", "Age"]
        )


def test_dataset_unchanged(
    sample_customers
):

    original = sample_customers.copy(
        deep=True
    )

    run_cluster_recommendation(
        sample_customers
    )

    pd.testing.assert_frame_equal(

        sample_customers,

        original
    )


# ========================================
# Tests 67-72: Actual dataset integration
# ========================================

def test_default_dataset_size(
    default_analysis
):

    assert default_analysis[
        "n_samples"
    ] == 200


def test_default_candidate_range(
    default_analysis
):

    assert default_analysis[
        "candidate_clusters"
    ] == list(range(2, 11))


def test_default_recommendation_validity(
    default_analysis
):

    recommended_k = default_analysis[
        "recommendation"
    ]["recommended_k"]

    assert recommended_k in default_analysis[
        "candidate_clusters"
    ]


def test_default_score_consistency(
    default_analysis
):

    recommendation = default_analysis[
        "recommendation"
    ]

    results = default_analysis[
        "silhouette_results"
    ]

    actual_score = results.loc[

        results["K"] == recommendation[
            "recommended_k"
        ],

        "Silhouette Score"

    ].iloc[0]

    assert recommendation[
        "recommended_score"
    ] == pytest.approx(actual_score)


def test_default_comparison_consistency(
    default_analysis
):

    comparison = default_analysis[
        "comparison"
    ]

    assert len(comparison) == 9

    assert comparison[
        "Recommended"
    ].sum() == 1


def test_default_recommendation_tolerance(
    default_analysis
):

    recommendation = default_analysis[
        "recommendation"
    ]

    gap = (

        recommendation[
            "best_silhouette_score"
        ]

        - recommendation[
            "recommended_score"
        ]
    )

    assert gap <= (

        recommendation["tolerance"]

        + 1e-12
    )
