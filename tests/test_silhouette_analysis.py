
import numpy as np
import pandas as pd
import pytest
import plotly.graph_objects as go

from sklearn.metrics import (
    silhouette_score,
    silhouette_samples
)

from src.data_loader import load_default_dataset
from src.preprocessing import clean_dataset
from src.ml_preprocessing import prepare_ml_data

from src.silhouette_analysis import (
    SilhouetteAnalysisError,
    SILHOUETTE_COLUMNS,
    CLUSTER_SUMMARY_COLUMNS,
    validate_silhouette_inputs,
    calculate_silhouette_score,
    calculate_silhouette_samples,
    interpret_silhouette_score,
    build_sample_results,
    get_cluster_silhouette_summary,
    evaluate_silhouette,
    validate_silhouette_results,
    get_best_silhouette_k,
    analyze_selected_k,
    create_silhouette_score_chart,
    create_silhouette_distribution_chart,
    run_silhouette_analysis
)


# ========================================
# Fixtures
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
def known_labels():

    return np.array([
        0, 0, 0,
        1, 1, 1,
        2, 2, 2
    ])


@pytest.fixture
def comparison_results():

    return pd.DataFrame({

        "K": [2, 3, 4, 5, 6],

        "Silhouette Score": [
            0.40,
            0.65,
            0.52,
            0.48,
            0.35
        ]
    })


@pytest.fixture
def sample_results():

    return build_sample_results(

        [0, 0, 0, 1, 1, 1],

        [0.5, 0.6, -0.1, 0.4, 0.7, 0.8]
    )


@pytest.fixture(scope="module")
def default_analysis():

    raw_df = load_default_dataset()

    cleaned_df, _ = clean_dataset(raw_df)

    return run_silhouette_analysis(
        cleaned_df
    )


# ========================================
# Tests 1-11: Input validation
# ========================================

def test_valid_silhouette_inputs(
    prepared_data,
    known_labels
):

    assert validate_silhouette_inputs(

        prepared_data["scaled_matrix"],

        known_labels

    ) is True


@pytest.mark.parametrize(
    "labels",
    [
        [],
        [0, 1],
        [0] * 9,
        list(range(9)),
        [-1, 0, 0, 1, 1, 1, 2, 2, 2],
        [0.0, 0.0, 0.0, 1.0, 1.0,
         1.0, 2.0, 2.0, 2.0],
        ["0", "0", "0", "1", "1",
         "1", "2", "2", "2"],
        [[0], [0], [0], [1], [1],
         [1], [2], [2], [2]]
    ]
)
def test_invalid_labels(
    prepared_data,
    labels
):

    with pytest.raises(
        SilhouetteAnalysisError
    ):

        validate_silhouette_inputs(

            prepared_data["scaled_matrix"],

            labels
        )


def test_empty_matrix():

    with pytest.raises(
        SilhouetteAnalysisError
    ):

        validate_silhouette_inputs(

            pd.DataFrame(),

            []
        )


def test_nonfinite_matrix():

    matrix = pd.DataFrame({

        "A": [1.0, np.nan, 3.0],

        "B": [4.0, 5.0, 6.0]
    })

    with pytest.raises(
        SilhouetteAnalysisError
    ):

        validate_silhouette_inputs(

            matrix,

            [0, 0, 1]
        )


# ========================================
# Tests 12-20: Score calculations
# ========================================

def test_score_range(
    prepared_data,
    known_labels
):

    score = calculate_silhouette_score(

        prepared_data["scaled_matrix"],

        known_labels
    )

    assert -1 <= score <= 1


def test_score_matches_sklearn(
    prepared_data,
    known_labels
):

    matrix = prepared_data[
        "scaled_matrix"
    ]

    expected = silhouette_score(
        matrix,
        known_labels
    )

    actual = calculate_silhouette_score(
        matrix,
        known_labels
    )

    assert actual == pytest.approx(expected)


def test_sample_count(
    prepared_data,
    known_labels
):

    scores = calculate_silhouette_samples(

        prepared_data["scaled_matrix"],

        known_labels
    )

    assert len(scores) == 9


def test_sample_score_range(
    prepared_data,
    known_labels
):

    scores = calculate_silhouette_samples(

        prepared_data["scaled_matrix"],

        known_labels
    )

    assert np.all(scores >= -1)

    assert np.all(scores <= 1)


def test_samples_match_sklearn(
    prepared_data,
    known_labels
):

    matrix = prepared_data[
        "scaled_matrix"
    ]

    actual = calculate_silhouette_samples(
        matrix,
        known_labels
    )

    expected = silhouette_samples(
        matrix,
        known_labels
    )

    np.testing.assert_allclose(
        actual,
        expected
    )


def test_mean_sample_score(
    prepared_data,
    known_labels
):

    matrix = prepared_data[
        "scaled_matrix"
    ]

    scores = calculate_silhouette_samples(
        matrix,
        known_labels
    )

    average = calculate_silhouette_score(
        matrix,
        known_labels
    )

    assert scores.mean() == pytest.approx(
        average
    )


def test_well_separated_groups(
    prepared_data,
    known_labels
):

    score = calculate_silhouette_score(

        prepared_data["scaled_matrix"],

        known_labels
    )

    assert score > 0.7


def test_singleton_cluster():

    matrix = pd.DataFrame({

        "A": [0.0, 0.1, 10.0],

        "B": [0.0, 0.1, 10.0]
    })

    scores = calculate_silhouette_samples(

        matrix,

        [0, 0, 1]
    )

    assert scores[2] == pytest.approx(0)


def test_poor_assignment_negative_score():

    matrix = pd.DataFrame({

        "A": [0.0, 0.1, 10.0, 10.1],

        "B": [0.0, 0.1, 10.0, 10.1]
    })

    scores = calculate_silhouette_samples(

        matrix,

        [0, 1, 0, 1]
    )

    assert np.any(scores < 0)


# ========================================
# Tests 21-36: Score interpretation
# ========================================

@pytest.mark.parametrize(
    "score, expected",
    [
        (1.0, "Strong cluster separation"),
        (0.7, "Strong cluster separation"),
        (0.69, "Good cluster separation"),
        (0.5, "Good cluster separation"),
        (0.49, "Moderate cluster separation"),
        (0.25, "Moderate cluster separation"),
        (0.24, "Weak cluster separation"),
        (0.01, "Weak cluster separation"),
        (0.0, "No clear cluster separation"),
        (-0.5, "Potentially poor cluster assignments")
    ]
)
def test_score_interpretation(
    score,
    expected
):

    assert interpret_silhouette_score(
        score
    ) == expected


@pytest.mark.parametrize(
    "score",
    [
        -1.1,
        1.1,
        np.nan,
        np.inf,
        "invalid",
        True
    ]
)
def test_invalid_interpretation(score):

    with pytest.raises(
        SilhouetteAnalysisError
    ):

        interpret_silhouette_score(
            score
        )


# ========================================
# Tests 37-48: Customer-level results
# ========================================

def test_sample_result_columns(
    sample_results
):

    assert list(sample_results.columns) == [

        "Cluster",

        "Silhouette Coefficient",

        "Negative Silhouette"
    ]


def test_sample_result_count(
    sample_results
):

    assert len(sample_results) == 6


def test_negative_sample_flag(
    sample_results
):

    assert sample_results[
        "Negative Silhouette"
    ].sum() == 1


def test_sample_index_preservation():

    results = build_sample_results(

        [0, 0, 1],

        [0.5, 0.6, 0.0],

        index=[10, 20, 30]
    )

    assert results.index.tolist() == [
        10, 20, 30
    ]


@pytest.mark.parametrize(
    "labels, scores",
    [
        ([], []),
        ([0, 1], [0.5]),
        ([0, -1], [0.5, 0.6]),
        ([0.0, 1.0], [0.5, 0.6]),
        ([0, 1], [0.5, np.nan]),
        ([0, 1], [0.5, 1.2]),
        ([0, 1], [0.5, -1.2]),
        ([[0], [1]], [0.5, 0.6])
    ]
)
def test_invalid_sample_results(
    labels,
    scores
):

    with pytest.raises(
        SilhouetteAnalysisError
    ):

        build_sample_results(
            labels,
            scores
        )


# ========================================
# Tests 49-56: Cluster summaries
# ========================================

def test_cluster_summary_columns(
    sample_results
):

    summary = get_cluster_silhouette_summary(
        sample_results
    )

    assert list(summary.columns) == (
        CLUSTER_SUMMARY_COLUMNS
    )


def test_cluster_customer_totals(
    sample_results
):

    summary = get_cluster_silhouette_summary(
        sample_results
    )

    assert summary["Customers"].sum() == 6


def test_cluster_average(
    sample_results
):

    summary = get_cluster_silhouette_summary(
        sample_results
    )

    assert summary.iloc[0][
        "Average Silhouette"
    ] == pytest.approx(1 / 3)


def test_cluster_minimum(
    sample_results
):

    summary = get_cluster_silhouette_summary(
        sample_results
    )

    assert summary.iloc[0][
        "Minimum Silhouette"
    ] == pytest.approx(-0.1)


def test_cluster_maximum(
    sample_results
):

    summary = get_cluster_silhouette_summary(
        sample_results
    )

    assert summary.iloc[1][
        "Maximum Silhouette"
    ] == pytest.approx(0.8)


def test_cluster_negative_count(
    sample_results
):

    summary = get_cluster_silhouette_summary(
        sample_results
    )

    assert summary[
        "Negative Samples"
    ].tolist() == [1, 0]


def test_cluster_negative_percentage(
    sample_results
):

    summary = get_cluster_silhouette_summary(
        sample_results
    )

    assert summary.iloc[0][
        "Negative Percentage"
    ] == pytest.approx(100 / 3)


def test_empty_cluster_summary():

    with pytest.raises(
        SilhouetteAnalysisError
    ):

        get_cluster_silhouette_summary(
            pd.DataFrame()
        )


# ========================================
# Tests 57-63: Candidate evaluation
# ========================================

def test_evaluation_columns(
    prepared_data
):

    results = evaluate_silhouette(

        prepared_data["scaled_matrix"],

        [2, 3]
    )

    assert list(results.columns) == (
        SILHOUETTE_COLUMNS
    )


def test_evaluation_candidate_counts(
    prepared_data
):

    results = evaluate_silhouette(

        prepared_data["scaled_matrix"],

        [2, 3, 4]
    )

    assert results["K"].tolist() == [
        2, 3, 4
    ]


def test_actual_cluster_counts(
    prepared_data
):

    results = evaluate_silhouette(

        prepared_data["scaled_matrix"],

        [2, 3, 4]
    )

    assert results[
        "Actual Clusters"
    ].tolist() == [2, 3, 4]


def test_evaluation_score_range(
    prepared_data
):

    results = evaluate_silhouette(

        prepared_data["scaled_matrix"],

        [2, 3, 4]
    )

    assert results[
        "Silhouette Score"
    ].between(-1, 1).all()


def test_evaluation_negative_percentages(
    prepared_data
):

    results = evaluate_silhouette(

        prepared_data["scaled_matrix"],

        [2, 3]
    )

    expected = (

        results["Negative Samples"]

        / prepared_data["n_samples"]

        * 100
    )

    np.testing.assert_allclose(

        results["Negative Percentage"],

        expected
    )


def test_evaluation_reproducibility(
    prepared_data
):

    matrix = prepared_data[
        "scaled_matrix"
    ]

    first = evaluate_silhouette(
        matrix,
        [2, 3]
    )

    second = evaluate_silhouette(
        matrix,
        [2, 3]
    )

    pd.testing.assert_frame_equal(
        first,
        second
    )


def test_invalid_candidate_k(
    prepared_data
):

    with pytest.raises(
        SilhouetteAnalysisError
    ):

        evaluate_silhouette(

            prepared_data["scaled_matrix"],

            [1, 2]
        )


# ========================================
# Tests 64-73: Best K and validation
# ========================================

def test_valid_comparison_results(
    comparison_results
):

    assert validate_silhouette_results(
        comparison_results
    ) is True


def test_best_silhouette_k(
    comparison_results
):

    assert get_best_silhouette_k(
        comparison_results
    ) == 3


def test_best_k_tie_breaking():

    results = pd.DataFrame({

        "K": [4, 3, 2],

        "Silhouette Score": [
            0.5, 0.6, 0.6
        ]
    })

    assert get_best_silhouette_k(
        results
    ) == 2


def test_best_k_order_independence(
    comparison_results
):

    assert get_best_silhouette_k(

        comparison_results.iloc[::-1]

    ) == 3


@pytest.mark.parametrize(
    "results",
    [
        pd.DataFrame(),
        pd.DataFrame({"K": [2, 3]}),
        pd.DataFrame({
            "K": [1, 2],
            "Silhouette Score": [0.4, 0.5]
        }),
        pd.DataFrame({
            "K": [2, 2],
            "Silhouette Score": [0.4, 0.5]
        }),
        pd.DataFrame({
            "K": [2, 3],
            "Silhouette Score": [0.4, np.nan]
        }),
        pd.DataFrame({
            "K": [2, 3],
            "Silhouette Score": [0.4, 1.5]
        })
    ]
)
def test_invalid_comparison_results(
    results
):

    with pytest.raises(
        SilhouetteAnalysisError
    ):

        validate_silhouette_results(
            results
        )


# ========================================
# Tests 74-79: Detailed analysis
# ========================================

def test_selected_k_analysis(
    prepared_data
):

    details = analyze_selected_k(

        prepared_data["scaled_matrix"],

        3
    )

    assert details["k"] == 3

    assert details["score"] > 0.7


def test_selected_sample_count(
    prepared_data
):

    details = analyze_selected_k(

        prepared_data["scaled_matrix"],

        3
    )

    assert len(
        details["sample_results"]
    ) == 9


def test_selected_cluster_summary(
    prepared_data
):

    details = analyze_selected_k(

        prepared_data["scaled_matrix"],

        3
    )

    assert len(
        details["cluster_summary"]
    ) == 3


def test_selected_mean_consistency(
    prepared_data
):

    details = analyze_selected_k(

        prepared_data["scaled_matrix"],

        3
    )

    assert details["score"] == pytest.approx(

        details["sample_scores"].mean()
    )


def test_selected_negative_consistency(
    prepared_data
):

    details = analyze_selected_k(

        prepared_data["scaled_matrix"],

        3
    )

    expected = np.sum(

        details["sample_scores"] < 0
    )

    assert details[
        "negative_samples"
    ] == expected


def test_selected_invalid_k(
    prepared_data
):

    with pytest.raises(
        SilhouetteAnalysisError
    ):

        analyze_selected_k(

            prepared_data["scaled_matrix"],

            1
        )


# ========================================
# Tests 80-87: Visualizations
# ========================================

def test_score_chart_type(
    comparison_results
):

    fig = create_silhouette_score_chart(
        comparison_results
    )

    assert isinstance(fig, go.Figure)

    assert fig.data[0].type == "scatter"


def test_score_chart_coordinates(
    comparison_results
):

    fig = create_silhouette_score_chart(
        comparison_results
    )

    np.testing.assert_allclose(

        fig.data[0].y,

        comparison_results[
            "Silhouette Score"
        ].to_numpy()
    )


def test_score_chart_best_marker(
    comparison_results
):

    fig = create_silhouette_score_chart(
        comparison_results
    )

    assert list(fig.data[1].x) == [3]

    assert list(fig.data[1].y) == [0.65]


def test_score_chart_axis(
    comparison_results
):

    fig = create_silhouette_score_chart(
        comparison_results
    )

    assert list(
        fig.layout.yaxis.range
    ) == [-1, 1]


def test_distribution_chart_type(
    sample_results
):

    fig = create_silhouette_distribution_chart(
        sample_results
    )

    assert isinstance(fig, go.Figure)

    assert fig.data[0].type == "bar"


def test_distribution_cluster_count(
    sample_results
):

    fig = create_silhouette_distribution_chart(
        sample_results
    )

    assert len(fig.data) == 2


def test_distribution_customer_count(
    sample_results
):

    fig = create_silhouette_distribution_chart(
        sample_results
    )

    count = sum(

        len(trace.x)

        for trace in fig.data
    )

    assert count == 6


def test_distribution_average_line(
    sample_results
):

    fig = create_silhouette_distribution_chart(
        sample_results
    )

    expected = sample_results[
        "Silhouette Coefficient"
    ].mean()

    assert fig.layout.shapes[0].x0 == (
        pytest.approx(expected)
    )


# ========================================
# Tests 88-94: Complete workflow
# ========================================

def test_complete_analysis(
    sample_customers
):

    result = run_silhouette_analysis(
        sample_customers
    )

    assert result["n_samples"] == 9

    assert result["n_features"] == 2

    assert isinstance(
        result["score_chart"],
        go.Figure
    )

    assert isinstance(
        result["distribution_chart"],
        go.Figure
    )


def test_synthetic_best_k(
    sample_customers
):

    result = run_silhouette_analysis(
        sample_customers
    )

    assert result["best_k"] == 3


def test_three_feature_analysis(
    sample_customers
):

    features = [

        "Age",

        "Annual Income (k$)",

        "Spending Score (1-100)"
    ]

    result = run_silhouette_analysis(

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

    result = run_silhouette_analysis(
        small_df
    )

    assert result["candidate_clusters"] == [2]

    assert result["best_k"] == 2


def test_empty_customer_dataset():

    with pytest.raises(
        SilhouetteAnalysisError
    ):

        run_silhouette_analysis(
            pd.DataFrame()
        )


def test_invalid_feature_selection(
    sample_customers
):

    with pytest.raises(
        SilhouetteAnalysisError
    ):

        run_silhouette_analysis(

            sample_customers,

            features=["CustomerID", "Age"]
        )


def test_original_dataset_unchanged(
    sample_customers
):

    original = sample_customers.copy(
        deep=True
    )

    run_silhouette_analysis(
        sample_customers
    )

    pd.testing.assert_frame_equal(

        sample_customers,

        original
    )


# ========================================
# Tests 95-100: Actual dataset
# ========================================

def test_default_dataset_samples(
    default_analysis
):

    assert default_analysis[
        "n_samples"
    ] == 200


def test_default_candidate_counts(
    default_analysis
):

    assert default_analysis[
        "candidate_clusters"
    ] == list(range(2, 11))


def test_default_best_k_validity(
    default_analysis
):

    assert default_analysis["best_k"] in (

        default_analysis[
            "candidate_clusters"
        ]
    )


def test_default_best_score(
    default_analysis
):

    maximum = default_analysis[
        "results"
    ]["Silhouette Score"].max()

    assert default_analysis[
        "best_score"
    ] == pytest.approx(maximum)


def test_default_customer_coefficients(
    default_analysis
):

    assert len(

        default_analysis[
            "details"
        ]["sample_scores"]

    ) == 200


def test_default_cluster_totals(
    default_analysis
):

    summary = default_analysis[
        "details"
    ]["cluster_summary"]

    assert summary[
        "Customers"
    ].sum() == 200
