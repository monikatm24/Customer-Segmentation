
import numpy as np
import pandas as pd
import pytest
import plotly.graph_objects as go

from src.relationships import (
    create_correlation_heatmap,
    create_scatter_matrix,
    create_age_income_scatter,
    create_age_spending_scatter,
    interpret_correlation,
    get_relationship_summary
)

from src.eda import get_correlation_matrix
from src.filters import filter_customers

from src.data_loader import (
    load_default_dataset,
    NUMERICAL_FEATURES
)


# ========================================
# Synthetic customer dataset
# ========================================

@pytest.fixture
def sample_customers():

    return pd.DataFrame({
        "CustomerID": [1, 2, 3, 4, 5, 6],

        "Gender": [
            "Male",
            "Female",
            "Male",
            "Female",
            "Male",
            "Female"
        ],

        "Age": [22, 28, 35, 42, 50, 60],

        "Annual Income (k$)": [
            25, 45, 60, 80, 95, 110
        ],

        "Spending Score (1-100)": [
            40, 75, 50, 85, 20, 65
        ]
    })


# ========================================
# Dataset with known correlations
# ========================================

@pytest.fixture
def perfect_correlation_data():

    return pd.DataFrame({
        "CustomerID": [1, 2, 3, 4],

        "Gender": [
            "Male",
            "Female",
            "Male",
            "Female"
        ],

        "Age": [20, 30, 40, 50],

        "Annual Income (k$)": [
            10, 20, 30, 40
        ],

        "Spending Score (1-100)": [
            80, 60, 40, 20
        ]
    })


# ========================================
# Register relationship chart functions
# ========================================

CHART_FUNCTIONS = [
    create_correlation_heatmap,
    create_scatter_matrix,
    create_age_income_scatter,
    create_age_spending_scatter
]


CHART_CASES = [
    (create_correlation_heatmap, "heatmap"),
    (create_scatter_matrix, "splom"),
    (create_age_income_scatter, "scatter"),
    (create_age_spending_scatter, "scatter")
]


# ========================================
# Tests 1-4: Valid Plotly figures
# ========================================

@pytest.mark.parametrize(
    "chart_function",
    CHART_FUNCTIONS,
    ids=[f.__name__ for f in CHART_FUNCTIONS]
)
def test_relationship_chart_figure(
    sample_customers,
    chart_function
):

    figure = chart_function(sample_customers)

    assert isinstance(figure, go.Figure)

    assert len(figure.data) > 0


# ========================================
# Tests 5-8: Correct chart types
# ========================================

@pytest.mark.parametrize(
    "chart_function,expected_type",
    CHART_CASES,
    ids=[f.__name__ for f, _ in CHART_CASES]
)
def test_relationship_chart_type(
    sample_customers,
    chart_function,
    expected_type
):

    figure = chart_function(sample_customers)

    assert all(
        trace.type == expected_type
        for trace in figure.data
    )


# ========================================
# Tests 9-12: Empty dataset handling
# ========================================

@pytest.mark.parametrize(
    "chart_function",
    CHART_FUNCTIONS,
    ids=[f.__name__ for f in CHART_FUNCTIONS]
)
def test_empty_relationship_chart(
    sample_customers,
    chart_function
):

    empty_df = sample_customers.iloc[0:0]

    figure = chart_function(empty_df)

    assert isinstance(figure, go.Figure)

    assert len(figure.data) == 0

    annotations = [
        annotation.text
        for annotation in figure.layout.annotations
    ]

    assert any(
        "No customer records available" in text
        for text in annotations
    )


# ========================================
# Tests 13-16: Filtered dataset support
# ========================================

@pytest.mark.parametrize(
    "chart_function",
    CHART_FUNCTIONS,
    ids=[f.__name__ for f in CHART_FUNCTIONS]
)
def test_filtered_relationship_chart(
    sample_customers,
    chart_function
):

    filtered = filter_customers(
        sample_customers,
        genders=["Female"]
    )

    assert len(filtered) == 3

    figure = chart_function(filtered)

    assert isinstance(figure, go.Figure)

    assert len(figure.data) > 0


# ========================================
# Tests 17-20: Single customer charts
# ========================================

@pytest.mark.parametrize(
    "chart_function",
    CHART_FUNCTIONS,
    ids=[f.__name__ for f in CHART_FUNCTIONS]
)
def test_single_customer_relationship_chart(
    sample_customers,
    chart_function
):

    single_customer = sample_customers.head(1)

    figure = chart_function(single_customer)

    assert isinstance(figure, go.Figure)

    assert len(figure.data) > 0


# ========================================
# Test 21: Heatmap matrix dimensions
# ========================================

def test_heatmap_dimensions(sample_customers):

    figure = create_correlation_heatmap(
        sample_customers
    )

    matrix = np.asarray(
        figure.data[0].z,
        dtype=float
    )

    assert matrix.shape == (3, 3)


# ========================================
# Test 22: Heatmap numerical accuracy
# ========================================

def test_heatmap_values(sample_customers):

    figure = create_correlation_heatmap(
        sample_customers
    )

    actual_matrix = np.asarray(
        figure.data[0].z,
        dtype=float
    )

    expected_matrix = get_correlation_matrix(
        sample_customers
    ).to_numpy()

    np.testing.assert_allclose(
        actual_matrix,
        expected_matrix,
        atol=0.0001,
        equal_nan=True
    )


# ========================================
# Test 23: Fixed correlation color limits
# ========================================

def test_heatmap_color_limits(sample_customers):

    figure = create_correlation_heatmap(
        sample_customers
    )

    trace = figure.data[0]

    assert trace.zmin == -1

    assert trace.zmax == 1


# ========================================
# Test 24: Perfect correlation heatmap
# ========================================

def test_perfect_correlation_heatmap(
    perfect_correlation_data
):

    figure = create_correlation_heatmap(
        perfect_correlation_data
    )

    expected_matrix = np.array([
        [1, 1, -1],
        [1, 1, -1],
        [-1, -1, 1]
    ])

    np.testing.assert_allclose(
        np.asarray(figure.data[0].z, dtype=float),
        expected_matrix,
        atol=0.0001
    )


# ========================================
# Test 25: Constant feature heatmap
# ========================================

def test_constant_feature_heatmap(
    sample_customers
):

    customers = sample_customers.copy()

    customers["Age"] = 30

    figure = create_correlation_heatmap(
        customers
    )

    matrix = np.asarray(
        figure.data[0].z,
        dtype=float
    )

    assert np.isnan(matrix[0, 1])

    assert np.isnan(matrix[0, 2])


# ========================================
# Test 26: Scatter matrix dimensions
# ========================================

def test_scatter_matrix_dimensions(
    sample_customers
):

    figure = create_scatter_matrix(
        sample_customers
    )

    for trace in figure.data:

        assert len(trace.dimensions) == 3

        assert trace.diagonal.visible is False


# ========================================
# Test 27: Scatter matrix customer values
# ========================================

def test_scatter_matrix_values(
    sample_customers
):

    figure = create_scatter_matrix(
        sample_customers
    )

    actual_records = []

    for trace in figure.data:

        dimensions = [
            dimension.values
            for dimension in trace.dimensions
        ]

        actual_records.extend(
            zip(*dimensions)
        )

    expected_records = list(
        sample_customers[
            NUMERICAL_FEATURES
        ].itertuples(
            index=False,
            name=None
        )
    )

    assert len(actual_records) == 6

    assert sorted(actual_records) == sorted(
        expected_records
    )


# ========================================
# Test 28: Age-income scatter accuracy
# ========================================

def test_age_income_scatter_values(
    sample_customers
):

    figure = create_age_income_scatter(
        sample_customers
    )

    actual_points = []

    for trace in figure.data:

        actual_points.extend(
            zip(trace.x, trace.y)
        )

    expected_points = list(zip(
        sample_customers["Age"],
        sample_customers["Annual Income (k$)"]
    ))

    assert len(actual_points) == 6

    assert sorted(actual_points) == sorted(
        expected_points
    )


# ========================================
# Test 29: Age-spending scatter accuracy
# ========================================

def test_age_spending_scatter_values(
    sample_customers
):

    figure = create_age_spending_scatter(
        sample_customers
    )

    actual_points = []

    for trace in figure.data:

        actual_points.extend(
            zip(trace.x, trace.y)
        )

    expected_points = list(zip(
        sample_customers["Age"],
        sample_customers["Spending Score (1-100)"]
    ))

    assert len(actual_points) == 6

    assert sorted(actual_points) == sorted(
        expected_points
    )


# ========================================
# Test 30: Filtered scatter coordinates
# ========================================

def test_filtered_relationship_values(
    sample_customers
):

    filtered = filter_customers(
        sample_customers,
        genders=["Female"],
        age_range=(22, 42)
    )

    figure = create_age_income_scatter(
        filtered
    )

    actual_points = []

    for trace in figure.data:

        actual_points.extend(
            zip(trace.x, trace.y)
        )

    assert sorted(actual_points) == [
        (28, 45),
        (42, 80)
    ]


# ========================================
# Tests 31-40: Correlation interpretation
# ========================================

@pytest.mark.parametrize(
    "value,expected_strength,expected_direction",
    [
        (0.1, "very weak", "positive"),
        (-0.1, "very weak", "negative"),

        (0.3, "weak", "positive"),
        (-0.3, "weak", "negative"),

        (0.5, "moderate", "positive"),
        (-0.5, "moderate", "negative"),

        (0.7, "strong", "positive"),
        (-0.7, "strong", "negative"),

        (0.9, "very strong", "positive"),
        (-0.9, "very strong", "negative")
    ]
)
def test_correlation_interpretation(
    value,
    expected_strength,
    expected_direction
):

    interpretation = interpret_correlation(
        value
    ).lower()

    assert interpretation.startswith(
        f"{expected_strength} {expected_direction}"
    )


# ========================================
# Tests 41-44: Strength boundary values
# ========================================

@pytest.mark.parametrize(
    "value,expected_strength",
    [
        (0.2, "weak"),
        (0.4, "moderate"),
        (0.6, "strong"),
        (0.8, "very strong")
    ]
)
def test_correlation_strength_boundaries(
    value,
    expected_strength
):

    interpretation = interpret_correlation(
        value
    ).lower()

    assert interpretation.startswith(
        f"{expected_strength} positive"
    )


# ========================================
# Test 45: Zero correlation
# ========================================

def test_zero_correlation():

    interpretation = interpret_correlation(0)

    assert interpretation == (
        "No measurable linear correlation"
    )


# ========================================
# Test 46: Near-zero correlation
# ========================================

def test_near_zero_correlation():

    interpretation = interpret_correlation(
        0.00001
    )

    assert interpretation == (
        "No measurable linear correlation"
    )


# ========================================
# Test 47: Undefined correlation
# ========================================

def test_undefined_correlation():

    interpretation = interpret_correlation(
        np.nan
    )

    assert interpretation == (
        "Undefined correlation"
    )


# ========================================
# Tests 48-49: Perfect correlations
# ========================================

@pytest.mark.parametrize(
    "value,direction",
    [
        (1.0, "positive"),
        (-1.0, "negative")
    ]
)
def test_perfect_correlation_interpretation(
    value,
    direction
):

    interpretation = interpret_correlation(
        value
    ).lower()

    assert interpretation.startswith(
        f"very strong {direction}"
    )


# ========================================
# Test 50: Relationship summary structure
# ========================================

def test_relationship_summary_structure(
    sample_customers
):

    summary = get_relationship_summary(
        sample_customers
    )

    expected_columns = [
        "Feature 1",
        "Feature 2",
        "Correlation",
        "Interpretation"
    ]

    assert summary.columns.tolist() == (
        expected_columns
    )

    assert len(summary) == 3


# ========================================
# Test 51: Unique feature pairs
# ========================================

def test_unique_feature_pairs(
    sample_customers
):

    summary = get_relationship_summary(
        sample_customers
    )

    pairs = [
        frozenset((row["Feature 1"], row["Feature 2"]))
        for _, row in summary.iterrows()
    ]

    assert len(set(pairs)) == 3

    assert all(
        len(pair) == 2
        for pair in pairs
    )


# ========================================
# Test 52: Relationship sorting
# ========================================

def test_relationship_summary_sorting(
    sample_customers
):

    summary = get_relationship_summary(
        sample_customers
    )

    magnitudes = summary[
        "Correlation"
    ].abs().tolist()

    assert magnitudes == sorted(
        magnitudes,
        reverse=True
    )


# ========================================
# Test 53: Known relationship coefficients
# ========================================

def test_relationship_summary_values(
    perfect_correlation_data
):

    summary = get_relationship_summary(
        perfect_correlation_data
    )

    coefficients = summary[
        "Correlation"
    ].tolist()

    assert sorted(coefficients) == [
        -1.0, -1.0, 1.0
    ]


# ========================================
# Test 54: Summary interpretation accuracy
# ========================================

def test_summary_interpretations(
    sample_customers
):

    summary = get_relationship_summary(
        sample_customers
    )

    for _, row in summary.iterrows():

        expected = interpret_correlation(
            row["Correlation"]
        )

        assert row["Interpretation"] == expected


# ========================================
# Test 55: Empty relationship summary
# ========================================

def test_empty_relationship_summary(
    sample_customers
):

    empty_df = sample_customers.iloc[0:0]

    summary = get_relationship_summary(
        empty_df
    )

    assert summary.empty

    assert summary.columns.tolist() == [
        "Feature 1",
        "Feature 2",
        "Correlation",
        "Interpretation"
    ]


# ========================================
# Test 56: Constant feature summary
# ========================================

def test_constant_feature_summary(
    sample_customers
):

    customers = sample_customers.copy()

    customers["Age"] = 30

    summary = get_relationship_summary(
        customers
    )

    assert len(summary) == 3

    assert summary[
        "Correlation"
    ].isna().sum() == 2

    assert summary.iloc[1:][
        "Correlation"
    ].isna().all()

    undefined = summary[
        summary["Correlation"].isna()
    ]

    assert undefined[
        "Interpretation"
    ].eq("Undefined correlation").all()


# ========================================
# Test 57: Single customer summary
# ========================================

def test_single_customer_summary(
    sample_customers
):

    single_customer = sample_customers.head(1)

    summary = get_relationship_summary(
        single_customer
    )

    assert len(summary) == 3

    assert summary[
        "Correlation"
    ].isna().all()

    assert summary[
        "Interpretation"
    ].eq("Undefined correlation").all()


# ========================================
# Test 58: All constant features
# ========================================

def test_all_constant_features(
    sample_customers
):

    customers = sample_customers.copy()

    customers["Age"] = 30

    customers["Annual Income (k$)"] = 50

    customers["Spending Score (1-100)"] = 60

    summary = get_relationship_summary(
        customers
    )

    assert len(summary) == 3

    assert summary[
        "Correlation"
    ].isna().all()

    assert summary[
        "Interpretation"
    ].eq("Undefined correlation").all()


# ========================================
# Test 59: Original dataset integrity
# ========================================

def test_relationships_do_not_modify_data(
    sample_customers
):

    original = sample_customers.copy(deep=True)

    for chart_function in CHART_FUNCTIONS:

        chart_function(sample_customers)

        pd.testing.assert_frame_equal(
            sample_customers,
            original
        )

    get_relationship_summary(sample_customers)

    pd.testing.assert_frame_equal(
        sample_customers,
        original
    )


# ========================================
# Tests 60-63: Default dataset charts
# ========================================

@pytest.mark.parametrize(
    "chart_function",
    CHART_FUNCTIONS,
    ids=[f.__name__ for f in CHART_FUNCTIONS]
)
def test_default_dataset_relationship_charts(
    chart_function
):

    customers = load_default_dataset()

    assert len(customers) == 200

    figure = chart_function(customers)

    assert isinstance(figure, go.Figure)

    assert len(figure.data) > 0


# ========================================
# Test 64: Default relationship summary
# ========================================

def test_default_dataset_relationship_summary():

    customers = load_default_dataset()

    summary = get_relationship_summary(
        customers
    )

    assert len(summary) == 3

    assert summary[
        "Correlation"
    ].notna().all()

    assert summary[
        "Correlation"
    ].between(-1, 1).all()

    assert summary[
        "Interpretation"
    ].notna().all()
