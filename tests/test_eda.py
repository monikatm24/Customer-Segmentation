
import numpy as np
import pandas as pd
import pytest

from src.eda import (
    get_customer_overview,
    get_descriptive_statistics,
    get_gender_distribution,
    get_age_distribution,
    get_correlation_matrix,
    get_gender_statistics
)

from src.data_loader import (
    load_default_dataset,
    NUMERICAL_FEATURES
)


# ========================================
# Synthetic customer dataset fixture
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
# Test 1: Customer overview count
# ========================================

def test_customer_overview_count(sample_customers):

    overview = get_customer_overview(
        sample_customers
    )

    assert overview["total_customers"] == 6


# ========================================
# Test 2: Average customer statistics
# ========================================

def test_customer_overview_averages(sample_customers):

    overview = get_customer_overview(
        sample_customers
    )

    assert overview["average_age"] == pytest.approx(
        39.5
    )

    assert overview["average_income"] == pytest.approx(
        69.17
    )

    assert overview[
        "average_spending_score"
    ] == pytest.approx(55.83)


# ========================================
# Test 3: Median customer statistics
# ========================================

def test_customer_overview_medians(sample_customers):

    overview = get_customer_overview(
        sample_customers
    )

    assert overview["median_age"] == pytest.approx(
        38.5
    )

    assert overview["median_income"] == pytest.approx(
        70.0
    )

    assert overview[
        "median_spending_score"
    ] == pytest.approx(57.5)


# ========================================
# Test 4: Descriptive statistics structure
# ========================================

def test_descriptive_statistics_structure(
    sample_customers
):

    statistics = get_descriptive_statistics(
        sample_customers
    )

    expected_columns = [
        "Feature",
        "Count",
        "Mean",
        "Standard Deviation",
        "Minimum",
        "25th Percentile",
        "Median",
        "75th Percentile",
        "Maximum"
    ]

    assert statistics.columns.tolist() == expected_columns

    assert len(statistics) == 3

    assert statistics["Feature"].tolist() == (
        NUMERICAL_FEATURES
    )


# ========================================
# Test 5: Descriptive statistics values
# ========================================

def test_descriptive_statistics_values(
    sample_customers
):

    statistics = get_descriptive_statistics(
        sample_customers
    ).set_index("Feature")

    age = statistics.loc["Age"]

    assert age["Count"] == 6
    assert age["Mean"] == pytest.approx(39.5)
    assert age["Median"] == pytest.approx(38.5)
    assert age["Minimum"] == 22
    assert age["Maximum"] == 60

    assert age["Standard Deviation"] == pytest.approx(
        round(sample_customers["Age"].std(), 2)
    )


# ========================================
# Test 6: Gender distribution counts
# ========================================

def test_gender_distribution_counts(
    sample_customers
):

    distribution = get_gender_distribution(
        sample_customers
    ).set_index("Gender")

    assert distribution.loc["Male", "Customers"] == 3

    assert distribution.loc["Female", "Customers"] == 3

    assert distribution["Customers"].sum() == 6


# ========================================
# Test 7: Gender distribution percentages
# ========================================

def test_gender_distribution_percentages(
    sample_customers
):

    distribution = get_gender_distribution(
        sample_customers
    ).set_index("Gender")

    assert distribution.loc[
        "Male", "Percentage"
    ] == pytest.approx(50.0)

    assert distribution.loc[
        "Female", "Percentage"
    ] == pytest.approx(50.0)

    assert distribution[
        "Percentage"
    ].sum() == pytest.approx(100.0)


# ========================================
# Test 8: Single gender dataset
# ========================================

def test_single_gender_distribution(
    sample_customers
):

    filtered = sample_customers[
        sample_customers["Gender"] == "Female"
    ]

    distribution = get_gender_distribution(
        filtered
    )

    assert len(distribution) == 1

    assert distribution.iloc[0]["Gender"] == "Female"

    assert distribution.iloc[0]["Customers"] == 3

    assert distribution.iloc[0][
        "Percentage"
    ] == pytest.approx(100.0)


# ========================================
# Test 9: Age distribution totals
# ========================================

def test_age_distribution_totals(sample_customers):

    distribution = get_age_distribution(
        sample_customers
    )

    assert len(distribution) == 7

    assert distribution["Customers"].sum() == 6

    assert distribution[
        "Percentage"
    ].sum() == pytest.approx(
        100.0,
        abs=0.05
    )


# ========================================
# Test 10: Age group boundaries
# ========================================

def test_age_group_boundaries():

    customers = pd.DataFrame({
        "Age": [
            17, 18, 25, 26, 35, 36, 45,
            46, 55, 56, 65, 66, 120
        ]
    })

    distribution = get_age_distribution(
        customers
    ).set_index("Age Group")

    expected_counts = {
        "Under 18": 1,
        "18-25": 2,
        "26-35": 2,
        "36-45": 2,
        "46-55": 2,
        "56-65": 2,
        "66+": 2
    }

    for group, count in expected_counts.items():

        assert distribution.loc[
            group, "Customers"
        ] == count


# ========================================
# Test 11: Correlation matrix structure
# ========================================

def test_correlation_matrix_structure(
    sample_customers
):

    matrix = get_correlation_matrix(
        sample_customers
    )

    assert matrix.shape == (3, 3)

    assert matrix.columns.tolist() == (
        NUMERICAL_FEATURES
    )

    assert matrix.index.tolist() == (
        NUMERICAL_FEATURES
    )

    assert "CustomerID" not in matrix.columns

    assert "Gender" not in matrix.columns


# ========================================
# Test 12: Correlation matrix properties
# ========================================

def test_correlation_matrix_properties(
    sample_customers
):

    matrix = get_correlation_matrix(
        sample_customers
    )

    values = matrix.to_numpy()

    assert np.allclose(
        values,
        values.T
    )

    assert np.allclose(
        np.diag(values),
        np.ones(3)
    )

    assert np.all(values >= -1)

    assert np.all(values <= 1)


# ========================================
# Test 13: Known correlation values
# ========================================

def test_known_correlation_values():

    customers = pd.DataFrame({
        "Age": [20, 30, 40, 50],

        "Annual Income (k$)": [
            10, 20, 30, 40
        ],

        "Spending Score (1-100)": [
            80, 60, 40, 20
        ]
    })

    matrix = get_correlation_matrix(
        customers
    )

    assert matrix.loc[
        "Age", "Annual Income (k$)"
    ] == pytest.approx(1.0)

    assert matrix.loc[
        "Age", "Spending Score (1-100)"
    ] == pytest.approx(-1.0)


# ========================================
# Test 14: Constant feature correlation
# ========================================

def test_constant_feature_correlation(
    sample_customers
):

    customers = sample_customers.copy()

    customers["Age"] = 30

    matrix = get_correlation_matrix(
        customers
    )

    assert pd.isna(
        matrix.loc[
            "Age", "Annual Income (k$)"
        ]
    )

    assert pd.isna(
        matrix.loc[
            "Age", "Spending Score (1-100)"
        ]
    )


# ========================================
# Test 15: Gender-wise statistics
# ========================================

def test_gender_statistics(sample_customers):

    statistics = get_gender_statistics(
        sample_customers
    ).set_index("Gender")

    assert statistics.loc[
        "Male", "Customers"
    ] == 3

    assert statistics.loc[
        "Female", "Customers"
    ] == 3

    assert statistics.loc[
        "Male", "Average Age"
    ] == pytest.approx(35.67)

    assert statistics.loc[
        "Female", "Average Age"
    ] == pytest.approx(43.33)

    assert statistics.loc[
        "Male", "Average Spending Score"
    ] == pytest.approx(36.67)

    assert statistics.loc[
        "Female", "Average Spending Score"
    ] == pytest.approx(75.0)


# ========================================
# Test 16: Single customer overview
# ========================================

def test_single_customer_overview(
    sample_customers
):

    customer = sample_customers.head(1)

    overview = get_customer_overview(
        customer
    )

    assert overview["total_customers"] == 1

    assert overview["average_age"] == 22

    assert overview["median_age"] == 22

    assert overview["average_income"] == 25

    assert overview["average_spending_score"] == 40


# ========================================
# Test 17: Original dataset remains unchanged
# ========================================

def test_eda_does_not_modify_dataset(
    sample_customers
):

    original = sample_customers.copy(
        deep=True
    )

    get_customer_overview(sample_customers)

    get_descriptive_statistics(sample_customers)

    get_gender_distribution(sample_customers)

    get_age_distribution(sample_customers)

    get_correlation_matrix(sample_customers)

    get_gender_statistics(sample_customers)

    pd.testing.assert_frame_equal(
        sample_customers,
        original
    )


# ========================================
# Test 18: Original Mall Customers dataset
# ========================================

def test_default_dataset_eda():

    customers = load_default_dataset()

    overview = get_customer_overview(
        customers
    )

    gender_distribution = get_gender_distribution(
        customers
    )

    age_distribution = get_age_distribution(
        customers
    )

    statistics = get_descriptive_statistics(
        customers
    )

    assert overview["total_customers"] == 200

    assert gender_distribution[
        "Customers"
    ].sum() == 200

    assert age_distribution[
        "Customers"
    ].sum() == 200

    assert len(statistics) == 3
