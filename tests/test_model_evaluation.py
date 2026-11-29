
import numpy as np
import pandas as pd
import pytest

import plotly.graph_objects as go

from sklearn.cluster import KMeans

from src.data_loader import load_default_dataset

from src.preprocessing import clean_dataset

from src.ml_preprocessing import prepare_ml_data

from src.model_evaluation import (
    ModelEvaluationError,
    EVALUATION_COLUMNS,
    get_elbow_candidates,
    fit_evaluation_model,
    validate_wcss_results,
    calculate_wcss_reductions,
    evaluate_wcss,
    detect_elbow,
    get_elbow_summary,
    create_elbow_chart,
    create_wcss_reduction_chart,
    run_elbow_analysis
)


# ========================================
# Test fixtures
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
def sample_wcss():

    return pd.DataFrame({

        "K": [1, 2, 3, 4, 5, 6],

        "WCSS": [
            400.0,
            250.0,
            160.0,
            100.0,
            60.0,
            55.0
        ]
    })


@pytest.fixture
def clear_elbow():

    return pd.DataFrame({

        "K": [1, 2, 3, 4, 5, 6],

        "WCSS": [
            100.0,
            55.0,
            10.0,
            9.0,
            8.0,
            7.0
        ]
    })


@pytest.fixture(scope="module")
def default_analysis():

    raw_df = load_default_dataset()

    cleaned_df, _ = clean_dataset(raw_df)

    return run_elbow_analysis(
        cleaned_df
    )


# ========================================
# Tests 1-4: Elbow candidates
# ========================================

@pytest.mark.parametrize(

    "candidates, expected",

    [
        ([2], [1, 2]),

        ([2, 3], [1, 2, 3]),

        ([4, 2, 3], [1, 2, 3, 4]),

        (
            list(range(2, 11)),
            list(range(1, 11))
        )
    ]
)
def test_elbow_candidates(
    candidates,
    expected
):

    assert get_elbow_candidates(
        candidates
    ) == expected


# ========================================
# Tests 5-13: Invalid candidates
# ========================================

@pytest.mark.parametrize(

    "candidates",

    [
        [],
        None,
        "2",
        [0, 2],
        [1, 2],
        [2, 4],
        [2, 11],
        [2, 3.5],
        [True, 2]
    ]
)
def test_invalid_elbow_candidates(
    candidates
):

    with pytest.raises(ModelEvaluationError):

        get_elbow_candidates(
            candidates
        )


# ========================================
# Test 14: Duplicate candidate handling
# ========================================

def test_duplicate_candidates():

    assert get_elbow_candidates(
        [2, 2, 3, 3]
    ) == [1, 2, 3]


# ========================================
# Test 15: Baseline K-Means model
# ========================================

def test_baseline_model(prepared_data):

    model = fit_evaluation_model(

        prepared_data["scaled_matrix"],

        1
    )

    assert isinstance(model, KMeans)

    assert model.n_clusters == 1

    assert set(model.labels_) == {0}


# ========================================
# Test 16: Baseline inertia formula
# ========================================

def test_baseline_inertia(prepared_data):

    matrix = prepared_data[
        "scaled_matrix"
    ]

    model = fit_evaluation_model(
        matrix,
        1
    )

    expected = np.sum(

        (
            matrix.to_numpy()
            - matrix.mean().to_numpy()
        ) ** 2
    )

    assert model.inertia_ == pytest.approx(
        expected
    )


# ========================================
# Test 17: Standardized baseline WCSS
# ========================================

def test_standardized_baseline(
    prepared_data
):

    model = fit_evaluation_model(

        prepared_data["scaled_matrix"],

        1
    )

    expected = (

        prepared_data["n_samples"]

        * prepared_data["n_features"]
    )

    assert model.inertia_ == pytest.approx(
        expected
    )


# ========================================
# Test 18: Multiple cluster model
# ========================================

def test_multiple_cluster_model(
    prepared_data
):

    model = fit_evaluation_model(

        prepared_data["scaled_matrix"],

        3
    )

    assert model.n_clusters == 3

    assert len(np.unique(model.labels_)) == 3


# ========================================
# Tests 19-24: Invalid evaluation K
# ========================================

@pytest.mark.parametrize(

    "k",

    [0, -1, 11, 2.5, "3", True]
)
def test_invalid_evaluation_k(
    prepared_data,
    k
):

    with pytest.raises(ModelEvaluationError):

        fit_evaluation_model(

            prepared_data["scaled_matrix"],

            k
        )


# ========================================
# Test 25: Empty evaluation matrix
# ========================================

def test_empty_evaluation_matrix():

    with pytest.raises(ModelEvaluationError):

        fit_evaluation_model(

            pd.DataFrame(),

            1
        )


# ========================================
# Test 26: Non-finite evaluation matrix
# ========================================

def test_nonfinite_evaluation_matrix():

    matrix = pd.DataFrame({

        "A": [1.0, np.nan, 3.0],

        "B": [4.0, 5.0, 6.0]
    })

    with pytest.raises(ModelEvaluationError):

        fit_evaluation_model(
            matrix,
            1
        )


# ========================================
# Test 27: Valid WCSS results
# ========================================

def test_valid_wcss_results(sample_wcss):

    assert validate_wcss_results(
        sample_wcss
    ) is True


# ========================================
# Tests 28-37: Invalid WCSS results
# ========================================

@pytest.mark.parametrize(

    "results",

    [
        None,

        pd.DataFrame(),

        pd.DataFrame({"K": [1, 2]}),

        pd.DataFrame({
            "K": [1, 2],
            "WCSS": [10, -1]
        }),

        pd.DataFrame({
            "K": [1, 2],
            "WCSS": [10, np.nan]
        }),

        pd.DataFrame({
            "K": [1, 2],
            "WCSS": [10, np.inf]
        }),

        pd.DataFrame({
            "K": [1, 1],
            "WCSS": [10, 5]
        }),

        pd.DataFrame({
            "K": [0, 2],
            "WCSS": [10, 5]
        }),

        pd.DataFrame({
            "K": [1, 2.5],
            "WCSS": [10, 5]
        }),

        pd.DataFrame({
            "K": [1, 2],
            "WCSS": ["invalid", 5]
        })
    ]
)
def test_invalid_wcss_results(results):

    with pytest.raises(ModelEvaluationError):

        validate_wcss_results(results)


# ========================================
# Test 38: Absolute WCSS reductions
# ========================================

def test_absolute_wcss_reductions(
    sample_wcss
):

    result = calculate_wcss_reductions(
        sample_wcss
    )

    assert pd.isna(
        result["WCSS Reduction"].iloc[0]
    )

    np.testing.assert_allclose(

        result[
            "WCSS Reduction"
        ].iloc[1:].to_numpy(),

        [150, 90, 60, 40, 5]
    )


# ========================================
# Test 39: Relative WCSS reductions
# ========================================

def test_relative_wcss_reductions(
    sample_wcss
):

    result = calculate_wcss_reductions(
        sample_wcss
    )

    assert result[
        "Reduction Percentage"
    ].iloc[1] == pytest.approx(37.5)

    assert result[
        "Reduction Percentage"
    ].iloc[-1] == pytest.approx(
        5 / 60 * 100
    )


# ========================================
# Test 40: Cumulative reduction
# ========================================

def test_cumulative_reduction(
    sample_wcss
):

    result = calculate_wcss_reductions(
        sample_wcss
    )

    assert result[
        "Cumulative Reduction Percentage"
    ].iloc[0] == 0

    assert result[
        "Cumulative Reduction Percentage"
    ].iloc[-1] == pytest.approx(86.25)


# ========================================
# Test 41: Zero WCSS handling
# ========================================

def test_zero_wcss_handling():

    df = pd.DataFrame({

        "K": [1, 2, 3],

        "WCSS": [0.0, 0.0, 0.0]
    })

    result = calculate_wcss_reductions(
        df
    )

    assert result[
        "Reduction Percentage"
    ].isna().all()

    assert result[
        "Cumulative Reduction Percentage"
    ].isna().all()


# ========================================
# Test 42: Increasing WCSS is preserved
# ========================================

def test_increasing_wcss_reduction():

    df = pd.DataFrame({

        "K": [1, 2, 3],

        "WCSS": [100, 50, 55]
    })

    result = calculate_wcss_reductions(
        df
    )

    assert result[
        "WCSS Reduction"
    ].iloc[-1] == -5

    assert result[
        "Reduction Percentage"
    ].iloc[-1] == pytest.approx(-10)


# ========================================
# Test 43: Sorting by cluster count
# ========================================

def test_wcss_sorting(sample_wcss):

    shuffled = sample_wcss.iloc[
        ::-1
    ].copy()

    result = calculate_wcss_reductions(
        shuffled
    )

    assert result["K"].tolist() == [
        1, 2, 3, 4, 5, 6
    ]


# ========================================
# Test 44: Input results unchanged
# ========================================

def test_wcss_input_unchanged(sample_wcss):

    original = sample_wcss.copy(
        deep=True
    )

    calculate_wcss_reductions(
        sample_wcss
    )

    pd.testing.assert_frame_equal(
        sample_wcss,
        original
    )


# ========================================
# Test 45: Evaluation result structure
# ========================================

def test_evaluation_structure(
    prepared_data
):

    results = evaluate_wcss(

        prepared_data["scaled_matrix"],

        [2, 3, 4]
    )

    assert list(
        results.columns
    ) == EVALUATION_COLUMNS

    assert len(results) == 4


# ========================================
# Test 46: Actual cluster counts
# ========================================

def test_evaluated_cluster_counts(
    prepared_data
):

    results = evaluate_wcss(

        prepared_data["scaled_matrix"],

        [2, 3, 4]
    )

    assert results["K"].tolist() == [
        1, 2, 3, 4
    ]

    assert results[
        "Actual Clusters"
    ].tolist() == [
        1, 2, 3, 4
    ]


# ========================================
# Test 47: Nonnegative WCSS
# ========================================

def test_nonnegative_wcss(
    prepared_data
):

    results = evaluate_wcss(

        prepared_data["scaled_matrix"],

        [2, 3, 4]
    )

    assert results["WCSS"].ge(0).all()


# ========================================
# Test 48: WCSS trend for synthetic data
# ========================================

def test_synthetic_wcss_trend(
    prepared_data
):

    results = evaluate_wcss(

        prepared_data["scaled_matrix"],

        [2, 3, 4]
    )

    assert np.all(

        np.diff(
            results["WCSS"].to_numpy()
        ) <= 1e-10
    )


# ========================================
# Test 49: Reproducible evaluation
# ========================================

def test_reproducible_evaluation(
    prepared_data
):

    first = evaluate_wcss(

        prepared_data["scaled_matrix"],

        [2, 3]
    )

    second = evaluate_wcss(

        prepared_data["scaled_matrix"],

        [2, 3]
    )

    pd.testing.assert_frame_equal(
        first,
        second
    )


# ========================================
# Test 50: Detect known elbow
# ========================================

def test_detect_known_elbow(clear_elbow):

    assert detect_elbow(
        clear_elbow
    ) == 3


# ========================================
# Test 51: Flat WCSS curve
# ========================================

def test_flat_wcss_curve():

    df = pd.DataFrame({

        "K": [1, 2, 3, 4],

        "WCSS": [10, 10, 10, 10]
    })

    assert detect_elbow(df) is None


# ========================================
# Test 52: Linear WCSS curve
# ========================================

def test_linear_wcss_curve():

    df = pd.DataFrame({

        "K": [1, 2, 3, 4],

        "WCSS": [100, 80, 60, 40]
    })

    assert detect_elbow(df) is None


# ========================================
# Test 53: Insufficient elbow points
# ========================================

def test_insufficient_elbow_points():

    df = pd.DataFrame({

        "K": [1, 2],

        "WCSS": [100, 20]
    })

    assert detect_elbow(df) is None


# ========================================
# Test 54: Increasing WCSS curve
# ========================================

def test_increasing_wcss_curve():

    df = pd.DataFrame({

        "K": [1, 2, 3, 4],

        "WCSS": [100, 50, 60, 20]
    })

    assert detect_elbow(df) is None


# ========================================
# Test 55: Curve above endpoint line
# ========================================

def test_curve_above_endpoint_line():

    df = pd.DataFrame({

        "K": [1, 2, 3, 4],

        "WCSS": [100, 95, 85, 0]
    })

    assert detect_elbow(df) is None


# ========================================
# Test 56: Elbow detection scale invariance
# ========================================

def test_elbow_scale_invariance(
    clear_elbow
):

    modified = clear_elbow.copy()

    modified["WCSS"] *= 1000

    assert detect_elbow(
        modified
    ) == detect_elbow(
        clear_elbow
    )


# ========================================
# Test 57: Elbow detection order
# ========================================

def test_elbow_detection_order(
    clear_elbow
):

    assert detect_elbow(

        clear_elbow.iloc[::-1]

    ) == 3


# ========================================
# Test 58: Elbow threshold
# ========================================

def test_elbow_threshold(clear_elbow):

    assert detect_elbow(

        clear_elbow,

        min_distance=1.0

    ) is None


# ========================================
# Tests 59-63: Invalid elbow thresholds
# ========================================

@pytest.mark.parametrize(

    "threshold",

    [-0.1, 1.1, np.nan, "invalid", True]
)
def test_invalid_elbow_threshold(

    clear_elbow,

    threshold
):

    with pytest.raises(ModelEvaluationError):

        detect_elbow(

            clear_elbow,

            min_distance=threshold
        )


# ========================================
# Test 64: Elbow summary
# ========================================

def test_elbow_summary(clear_elbow):

    summary = get_elbow_summary(

        clear_elbow,

        3
    )

    assert summary["evaluated_models"] == 6

    assert summary["minimum_k"] == 1

    assert summary["maximum_k"] == 6

    assert summary["baseline_wcss"] == 100

    assert summary["final_wcss"] == 7

    assert summary["elbow_k"] == 3

    assert summary["elbow_wcss"] == 10

    assert summary[
        "elbow_reduction_percentage"
    ] == pytest.approx(90)

    assert summary["elbow_detected"] is True

    assert summary["wcss_nonincreasing"] is True


# ========================================
# Test 65: Summary without elbow
# ========================================

def test_summary_without_elbow(
    sample_wcss
):

    summary = get_elbow_summary(

        sample_wcss,

        None
    )

    assert summary["elbow_k"] is None

    assert summary["elbow_wcss"] is None

    assert summary["elbow_detected"] is False


# ========================================
# Test 66: Invalid summary elbow
# ========================================

def test_invalid_summary_elbow(
    sample_wcss
):

    with pytest.raises(ModelEvaluationError):

        get_elbow_summary(

            sample_wcss,

            10
        )


# ========================================
# Test 67: Elbow chart figure
# ========================================

def test_elbow_chart_figure(
    clear_elbow
):

    fig = create_elbow_chart(

        clear_elbow,

        3
    )

    assert isinstance(fig, go.Figure)

    assert len(fig.data) == 2

    assert fig.data[0].type == "scatter"


# ========================================
# Test 68: Elbow chart coordinates
# ========================================

def test_elbow_chart_coordinates(
    clear_elbow
):

    fig = create_elbow_chart(
        clear_elbow,
        3
    )

    np.testing.assert_array_equal(

        fig.data[0].x,

        clear_elbow["K"].to_numpy()
    )

    np.testing.assert_allclose(

        fig.data[0].y,

        clear_elbow["WCSS"].to_numpy()
    )


# ========================================
# Test 69: Elbow marker coordinates
# ========================================

def test_elbow_marker_coordinates(
    clear_elbow
):

    fig = create_elbow_chart(
        clear_elbow,
        3
    )

    assert list(fig.data[1].x) == [3]

    assert list(fig.data[1].y) == [10.0]


# ========================================
# Test 70: Chart without elbow
# ========================================

def test_chart_without_elbow(
    sample_wcss
):

    fig = create_elbow_chart(
        sample_wcss
    )

    assert len(fig.data) == 1


# ========================================
# Test 71: Reduction chart figure
# ========================================

def test_reduction_chart_figure(
    sample_wcss
):

    fig = create_wcss_reduction_chart(
        sample_wcss
    )

    assert isinstance(fig, go.Figure)

    assert fig.data[0].type == "bar"


# ========================================
# Test 72: Reduction chart values
# ========================================

def test_reduction_chart_values(
    sample_wcss
):

    fig = create_wcss_reduction_chart(
        sample_wcss
    )

    assert list(fig.data[0].x) == [
        2, 3, 4, 5, 6
    ]

    np.testing.assert_allclose(

        fig.data[0].y,

        [150, 90, 60, 40, 5]
    )


# ========================================
# Test 73: Complete elbow analysis
# ========================================

def test_complete_elbow_analysis(
    sample_customers
):

    result = run_elbow_analysis(
        sample_customers
    )

    assert result["n_samples"] == 9

    assert result["n_features"] == 2

    assert result["elbow_candidates"] == (
        list(range(1, 9))
    )

    assert isinstance(
        result["elbow_chart"],
        go.Figure
    )

    assert isinstance(
        result["reduction_chart"],
        go.Figure
    )


# ========================================
# Test 74: Synthetic customer groups
# ========================================

def test_synthetic_customer_elbow(
    sample_customers
):

    result = run_elbow_analysis(
        sample_customers
    )

    assert result["elbow_k"] == 3


# ========================================
# Test 75: Minimum supported dataset
# ========================================

def test_minimum_dataset(
    sample_customers
):

    small_df = sample_customers.iloc[
        [0, 3, 6]
    ].copy()

    result = run_elbow_analysis(
        small_df
    )

    assert result["elbow_candidates"] == [
        1, 2
    ]

    assert result["elbow_k"] is None


# ========================================
# Test 76: Three-feature evaluation
# ========================================

def test_three_feature_evaluation(
    sample_customers
):

    features = [
        "Age",
        "Annual Income (k$)",
        "Spending Score (1-100)"
    ]

    result = run_elbow_analysis(

        sample_customers,

        features=features
    )

    assert result["n_features"] == 3

    assert result["features"] == features

    assert result[
        "summary"
    ]["baseline_wcss"] == pytest.approx(
        27.0
    )


# ========================================
# Test 77: Empty customer dataset
# ========================================

def test_empty_customer_dataset():

    with pytest.raises(ModelEvaluationError):

        run_elbow_analysis(
            pd.DataFrame()
        )


# ========================================
# Test 78: Invalid feature selection
# ========================================

def test_invalid_feature_selection(
    sample_customers
):

    with pytest.raises(ModelEvaluationError):

        run_elbow_analysis(

            sample_customers,

            features=["CustomerID", "Age"]
        )


# ========================================
# Test 79: Customer dataset unchanged
# ========================================

def test_customer_dataset_unchanged(
    sample_customers
):

    original = sample_customers.copy(
        deep=True
    )

    run_elbow_analysis(
        sample_customers
    )

    pd.testing.assert_frame_equal(

        sample_customers,

        original
    )


# ========================================
# Test 80: Actual dataset evaluation
# ========================================

def test_default_dataset_evaluation(
    default_analysis
):

    assert default_analysis[
        "n_samples"
    ] == 200

    assert default_analysis[
        "n_features"
    ] == 2

    assert default_analysis[
        "elbow_candidates"
    ] == list(range(1, 11))

    assert len(
        default_analysis["results"]
    ) == 10


# ========================================
# Test 81: Actual baseline WCSS
# ========================================

def test_default_dataset_baseline(
    default_analysis
):

    assert default_analysis[
        "summary"
    ]["baseline_wcss"] == pytest.approx(
        400.0
    )


# ========================================
# Test 82: Actual elbow validity
# ========================================

def test_default_dataset_elbow_validity(
    default_analysis
):

    elbow = default_analysis["elbow_k"]

    if elbow is not None:

        assert elbow in (
            default_analysis[
                "candidate_clusters"
            ]
        )

        assert 1 < elbow < 10


# ========================================
# Test 83: Actual chart consistency
# ========================================

def test_default_dataset_chart_consistency(
    default_analysis
):

    fig = default_analysis[
        "elbow_chart"
    ]

    results = default_analysis[
        "results"
    ]

    np.testing.assert_allclose(

        fig.data[0].y,

        results["WCSS"].to_numpy()
    )


# ========================================
# Test 84: Actual summary consistency
# ========================================

def test_default_dataset_summary(
    default_analysis
):

    summary = default_analysis[
        "summary"
    ]

    results = default_analysis[
        "results"
    ]

    assert summary[
        "evaluated_models"
    ] == 10

    assert summary[
        "final_wcss"
    ] == pytest.approx(

        results["WCSS"].iloc[-1]
    )

    assert summary[
        "final_wcss"
    ] <= summary["baseline_wcss"]
