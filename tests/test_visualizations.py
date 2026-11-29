
import numpy as np
import pandas as pd
import pytest
import plotly.graph_objects as go

from src.visualizations import (
    apply_chart_theme,
    create_empty_chart,
    create_age_histogram,
    create_gender_donut,
    create_age_group_chart,
    create_age_gender_boxplot,
    create_gender_spending_chart,
    create_income_histogram,
    create_spending_histogram,
    create_income_spending_scatter,
    create_income_gender_boxplot,
    create_spending_gender_boxplot,
    create_age_spending_chart
)

from src.filters import filter_customers
from src.data_loader import load_default_dataset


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
# Register all visualization functions
# ========================================

CHART_FUNCTIONS = [
    create_age_histogram,
    create_gender_donut,
    create_age_group_chart,
    create_age_gender_boxplot,
    create_gender_spending_chart,
    create_income_histogram,
    create_spending_histogram,
    create_income_spending_scatter,
    create_income_gender_boxplot,
    create_spending_gender_boxplot,
    create_age_spending_chart
]


CHART_CASES = [
    (create_age_histogram, "histogram"),
    (create_gender_donut, "pie"),
    (create_age_group_chart, "bar"),
    (create_age_gender_boxplot, "box"),
    (create_gender_spending_chart, "bar"),
    (create_income_histogram, "histogram"),
    (create_spending_histogram, "histogram"),
    (create_income_spending_scatter, "scatter"),
    (create_income_gender_boxplot, "box"),
    (create_spending_gender_boxplot, "box"),
    (create_age_spending_chart, "bar")
]


# ========================================
# Tests 1-11: Valid Plotly figures
# ========================================

@pytest.mark.parametrize(
    "chart_function",
    CHART_FUNCTIONS,
    ids=[f.__name__ for f in CHART_FUNCTIONS]
)
def test_chart_returns_figure(
    sample_customers,
    chart_function
):

    figure = chart_function(sample_customers)

    assert isinstance(figure, go.Figure)

    assert len(figure.data) > 0


# ========================================
# Tests 12-22: Correct chart types
# ========================================

@pytest.mark.parametrize(
    "chart_function,expected_type",
    CHART_CASES,
    ids=[f.__name__ for f, _ in CHART_CASES]
)
def test_chart_type(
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
# Tests 23-33: Empty dataset handling
# ========================================

@pytest.mark.parametrize(
    "chart_function",
    CHART_FUNCTIONS,
    ids=[f.__name__ for f in CHART_FUNCTIONS]
)
def test_empty_dataset_chart(
    sample_customers,
    chart_function
):

    empty_df = sample_customers.iloc[0:0]

    figure = chart_function(empty_df)

    assert isinstance(figure, go.Figure)

    assert len(figure.data) == 0

    annotation_text = [
        annotation.text
        for annotation in figure.layout.annotations
    ]

    assert any(
        "No customer records available" in text
        for text in annotation_text
    )


# ========================================
# Tests 34-44: Filtered customer charts
# ========================================

@pytest.mark.parametrize(
    "chart_function",
    CHART_FUNCTIONS,
    ids=[f.__name__ for f in CHART_FUNCTIONS]
)
def test_filtered_dataset_chart(
    sample_customers,
    chart_function
):

    filtered = filter_customers(
        sample_customers,
        genders=["Female"],
        age_range=(22, 42)
    )

    assert len(filtered) == 2

    figure = chart_function(filtered)

    assert isinstance(figure, go.Figure)

    assert len(figure.data) > 0


# ========================================
# Tests 45-55: Single customer charts
# ========================================

@pytest.mark.parametrize(
    "chart_function",
    CHART_FUNCTIONS,
    ids=[f.__name__ for f in CHART_FUNCTIONS]
)
def test_single_customer_chart(
    sample_customers,
    chart_function
):

    single_customer = sample_customers.head(1)

    figure = chart_function(single_customer)

    assert isinstance(figure, go.Figure)

    assert len(figure.data) > 0


# ========================================
# Test 56: Reusable chart theme
# ========================================

def test_apply_chart_theme():

    figure = go.Figure()

    themed_figure = apply_chart_theme(
        figure,
        height=420
    )

    assert isinstance(themed_figure, go.Figure)

    assert themed_figure.layout.height == 420

    assert themed_figure.layout.template is not None


# ========================================
# Test 57: Empty chart helper
# ========================================

def test_create_empty_chart():

    figure = create_empty_chart(
        "Test Empty Chart"
    )

    assert isinstance(figure, go.Figure)

    assert len(figure.data) == 0

    assert figure.layout.title.text == (
        "Test Empty Chart"
    )

    assert figure.layout.xaxis.visible is False

    assert figure.layout.yaxis.visible is False


# ========================================
# Test 58: Age histogram data accuracy
# ========================================

def test_age_histogram_values(sample_customers):

    figure = create_age_histogram(
        sample_customers
    )

    actual_values = list(figure.data[0].x)

    expected_values = sample_customers[
        "Age"
    ].tolist()

    assert sorted(actual_values) == sorted(
        expected_values
    )


# ========================================
# Test 59: Gender donut data accuracy
# ========================================

def test_gender_donut_values(sample_customers):

    figure = create_gender_donut(
        sample_customers
    )

    trace = figure.data[0]

    distribution = dict(
        zip(trace.labels, trace.values)
    )

    assert distribution["Male"] == 3

    assert distribution["Female"] == 3

    assert sum(distribution.values()) == 6

    assert trace.hole > 0


# ========================================
# Test 60: Filtered gender donut accuracy
# ========================================

def test_filtered_gender_donut(sample_customers):

    filtered = filter_customers(
        sample_customers,
        genders=["Female"]
    )

    figure = create_gender_donut(filtered)

    trace = figure.data[0]

    distribution = dict(
        zip(trace.labels, trace.values)
    )

    assert distribution == {"Female": 3}


# ========================================
# Test 61: Age group customer counts
# ========================================

def test_age_group_chart_counts(sample_customers):

    figure = create_age_group_chart(
        sample_customers
    )

    distribution = {}

    for trace in figure.data:

        distribution.update(
            dict(zip(trace.y, trace.x))
        )

    assert sum(distribution.values()) == 6

    assert distribution["18-25"] == 1

    assert distribution["26-35"] == 2

    assert distribution["36-45"] == 1

    assert distribution["46-55"] == 1

    assert distribution["56-65"] == 1


# ========================================
# Test 62: Income histogram data accuracy
# ========================================

def test_income_histogram_values(sample_customers):

    figure = create_income_histogram(
        sample_customers
    )

    actual_values = list(figure.data[0].x)

    expected_values = sample_customers[
        "Annual Income (k$)"
    ].tolist()

    assert sorted(actual_values) == sorted(
        expected_values
    )


# ========================================
# Test 63: Spending histogram data accuracy
# ========================================

def test_spending_histogram_values(
    sample_customers
):

    figure = create_spending_histogram(
        sample_customers
    )

    actual_values = list(figure.data[0].x)

    expected_values = sample_customers[
        "Spending Score (1-100)"
    ].tolist()

    assert sorted(actual_values) == sorted(
        expected_values
    )


# ========================================
# Test 64: Income mean reference line
# ========================================

def test_income_histogram_mean_line(
    sample_customers
):

    figure = create_income_histogram(
        sample_customers
    )

    expected_mean = sample_customers[
        "Annual Income (k$)"
    ].mean()

    assert any(
        shape.type == "line"
        and np.isclose(
            float(shape.x0),
            expected_mean,
            atol=0.01
        )
        and np.isclose(
            float(shape.x1),
            expected_mean,
            atol=0.01
        )
        for shape in figure.layout.shapes
    )


# ========================================
# Test 65: Spending mean reference line
# ========================================

def test_spending_histogram_mean_line(
    sample_customers
):

    figure = create_spending_histogram(
        sample_customers
    )

    expected_mean = sample_customers[
        "Spending Score (1-100)"
    ].mean()

    assert any(
        shape.type == "line"
        and np.isclose(
            float(shape.x0),
            expected_mean,
            atol=0.01
        )
        and np.isclose(
            float(shape.x1),
            expected_mean,
            atol=0.01
        )
        for shape in figure.layout.shapes
    )


# ========================================
# Test 66: Scatter plot customer coordinates
# ========================================

def test_income_spending_scatter_values(
    sample_customers
):

    figure = create_income_spending_scatter(
        sample_customers
    )

    actual_points = []

    for trace in figure.data:

        actual_points.extend(
            zip(trace.x, trace.y)
        )

    expected_points = list(zip(
        sample_customers["Annual Income (k$)"],
        sample_customers["Spending Score (1-100)"]
    ))

    assert len(actual_points) == 6

    assert sorted(actual_points) == sorted(
        expected_points
    )


# ========================================
# Test 67: Filtered scatter plot accuracy
# ========================================

def test_filtered_scatter_values(sample_customers):

    filtered = filter_customers(
        sample_customers,
        genders=["Female"],
        age_range=(22, 42)
    )

    figure = create_income_spending_scatter(
        filtered
    )

    actual_points = []

    for trace in figure.data:

        actual_points.extend(
            zip(trace.x, trace.y)
        )

    assert sorted(actual_points) == [
        (45, 75),
        (80, 85)
    ]


# ========================================
# Test 68: Average spending by gender
# ========================================

def test_gender_spending_chart_values(
    sample_customers
):

    figure = create_gender_spending_chart(
        sample_customers
    )

    actual_values = {}

    for trace in figure.data:

        actual_values.update(
            dict(zip(trace.x, trace.y))
        )

    assert actual_values["Male"] == pytest.approx(
        36.67,
        abs=0.01
    )

    assert actual_values["Female"] == pytest.approx(
        75.0,
        abs=0.01
    )


# ========================================
# Tests 69-71: Box plot data accuracy
# ========================================

@pytest.mark.parametrize(
    "chart_function,feature",
    [
        (create_age_gender_boxplot, "Age"),

        (
            create_income_gender_boxplot,
            "Annual Income (k$)"
        ),

        (
            create_spending_gender_boxplot,
            "Spending Score (1-100)"
        )
    ]
)
def test_boxplot_values(
    sample_customers,
    chart_function,
    feature
):

    figure = chart_function(sample_customers)

    actual_values = []

    for trace in figure.data:

        actual_values.extend(trace.y)

    expected_values = sample_customers[
        feature
    ].tolist()

    assert sorted(actual_values) == sorted(
        expected_values
    )


# ========================================
# Test 72: Average spending by age group
# ========================================

def test_age_spending_chart_values(
    sample_customers
):

    figure = create_age_spending_chart(
        sample_customers
    )

    actual_values = {}

    for trace in figure.data:

        actual_values.update(
            dict(zip(trace.x, trace.y))
        )

    expected_values = {
        "18-25": 40.0,
        "26-35": 62.5,
        "36-45": 85.0,
        "46-55": 20.0,
        "56-65": 65.0
    }

    for group, expected in expected_values.items():

        assert actual_values[group] == pytest.approx(
            expected,
            abs=0.01
        )


# ========================================
# Test 73: Original dataset integrity
# ========================================

def test_charts_do_not_modify_dataset(
    sample_customers
):

    original = sample_customers.copy(deep=True)

    for chart_function in CHART_FUNCTIONS:

        chart_function(sample_customers)

        pd.testing.assert_frame_equal(
            sample_customers,
            original
        )


# ========================================
# Tests 74-84: Default dataset compatibility
# ========================================

@pytest.mark.parametrize(
    "chart_function",
    CHART_FUNCTIONS,
    ids=[f.__name__ for f in CHART_FUNCTIONS]
)
def test_default_dataset_charts(chart_function):

    customers = load_default_dataset()

    assert len(customers) == 200

    figure = chart_function(customers)

    assert isinstance(figure, go.Figure)

    assert len(figure.data) > 0
