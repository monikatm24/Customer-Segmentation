
import pandas as pd
import pytest

from src.filters import (
    get_filter_options,
    filter_customers,
    get_filter_summary,
    get_dataset_signature
)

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
# Test 1: Available gender categories
# ========================================

def test_filter_gender_options(sample_customers):

    options = get_filter_options(sample_customers)

    assert options["genders"] == [
        "Female", "Male"
    ]


# ========================================
# Test 2: Numerical filter ranges
# ========================================

def test_filter_numerical_ranges(sample_customers):

    options = get_filter_options(sample_customers)

    assert options["age_range"] == (22, 60)

    assert options["income_range"] == (25, 110)

    assert options["spending_range"] == (20, 85)


# ========================================
# Test 3: Empty dataset filter options
# ========================================

def test_empty_dataset_filter_options(
    sample_customers
):

    empty_df = sample_customers.iloc[0:0]

    with pytest.raises(ValueError):

        get_filter_options(empty_df)


# ========================================
# Test 4: Constant numerical values
# ========================================

def test_constant_filter_range(sample_customers):

    customers = sample_customers.copy()

    customers["Age"] = 30

    options = get_filter_options(customers)

    assert options["age_range"] == (30, 30)


# ========================================
# Test 5: No filters applied
# ========================================

def test_no_filters(sample_customers):

    result = filter_customers(sample_customers)

    pd.testing.assert_frame_equal(
        result,
        sample_customers
    )


# ========================================
# Test 6: Filter female customers
# ========================================

def test_female_filter(sample_customers):

    result = filter_customers(
        sample_customers,
        genders=["Female"]
    )

    assert len(result) == 3

    assert result["Gender"].eq("Female").all()

    assert result["CustomerID"].tolist() == [
        2, 4, 6
    ]


# ========================================
# Test 7: Filter male customers
# ========================================

def test_male_filter(sample_customers):

    result = filter_customers(
        sample_customers,
        genders=["Male"]
    )

    assert len(result) == 3

    assert result["Gender"].eq("Male").all()

    assert result["CustomerID"].tolist() == [
        1, 3, 5
    ]


# ========================================
# Test 8: Multiple gender categories
# ========================================

def test_multiple_gender_filter(sample_customers):

    result = filter_customers(
        sample_customers,
        genders=["Male", "Female"]
    )

    assert len(result) == 6


# ========================================
# Test 9: No gender selected
# ========================================

def test_empty_gender_selection(sample_customers):

    result = filter_customers(
        sample_customers,
        genders=[]
    )

    assert result.empty

    assert result.columns.tolist() == (
        sample_customers.columns.tolist()
    )


# ========================================
# Test 10: Age range filter
# ========================================

def test_age_range_filter(sample_customers):

    result = filter_customers(
        sample_customers,
        age_range=(28, 42)
    )

    assert result["CustomerID"].tolist() == [
        2, 3, 4
    ]

    assert result["Age"].between(28, 42).all()


# ========================================
# Test 11: Income range filter
# ========================================

def test_income_range_filter(sample_customers):

    result = filter_customers(
        sample_customers,
        income_range=(45, 95)
    )

    assert result["CustomerID"].tolist() == [
        2, 3, 4, 5
    ]

    assert result[
        "Annual Income (k$)"
    ].between(45, 95).all()


# ========================================
# Test 12: Spending score filter
# ========================================

def test_spending_range_filter(sample_customers):

    result = filter_customers(
        sample_customers,
        spending_range=(65, 85)
    )

    assert result["CustomerID"].tolist() == [
        2, 4, 6
    ]

    assert result[
        "Spending Score (1-100)"
    ].between(65, 85).all()


# ========================================
# Test 13: Combined customer filters
# ========================================

def test_combined_filters(sample_customers):

    result = filter_customers(
        sample_customers,
        genders=["Female"],
        age_range=(22, 42),
        income_range=(40, 90),
        spending_range=(70, 100)
    )

    assert len(result) == 2

    assert result["CustomerID"].tolist() == [
        2, 4
    ]


# ========================================
# Test 14: Exact boundary values
# ========================================

def test_exact_boundary_filter(sample_customers):

    result = filter_customers(
        sample_customers,
        age_range=(35, 35),
        income_range=(60, 60),
        spending_range=(50, 50)
    )

    assert len(result) == 1

    assert result.iloc[0]["CustomerID"] == 3


# ========================================
# Test 15: No matching customers
# ========================================

def test_no_matching_customers(sample_customers):

    result = filter_customers(
        sample_customers,
        age_range=(100, 120)
    )

    assert result.empty


# ========================================
# Tests 16-18: Invalid numerical ranges
# ========================================

@pytest.mark.parametrize(
    "filter_name",
    [
        "age_range",
        "income_range",
        "spending_range"
    ]
)
def test_invalid_filter_ranges(
    sample_customers,
    filter_name
):

    invalid_filters = {
        filter_name: (80, 20)
    }

    with pytest.raises(
        ValueError,
        match="Invalid filter range"
    ):

        filter_customers(
            sample_customers,
            **invalid_filters
        )


# ========================================
# Test 19: Filtering summary
# ========================================

def test_filter_summary(sample_customers):

    filtered = filter_customers(
        sample_customers,
        genders=["Female"]
    )

    summary = get_filter_summary(
        sample_customers,
        filtered
    )

    assert summary["total_customers"] == 6

    assert summary["matching_customers"] == 3

    assert summary["excluded_customers"] == 3

    assert summary[
        "matching_percentage"
    ] == pytest.approx(50.0)


# ========================================
# Test 20: Percentage rounding
# ========================================

def test_filter_percentage_rounding(
    sample_customers
):

    filtered = sample_customers.head(2)

    summary = get_filter_summary(
        sample_customers,
        filtered
    )

    assert summary[
        "matching_percentage"
    ] == pytest.approx(33.33)


# ========================================
# Test 21: All customers matching
# ========================================

def test_all_customers_summary(sample_customers):

    summary = get_filter_summary(
        sample_customers,
        sample_customers
    )

    assert summary["matching_customers"] == 6

    assert summary["excluded_customers"] == 0

    assert summary["matching_percentage"] == 100


# ========================================
# Test 22: Zero matching customers
# ========================================

def test_zero_matching_summary(sample_customers):

    empty_df = sample_customers.iloc[0:0]

    summary = get_filter_summary(
        sample_customers,
        empty_df
    )

    assert summary["total_customers"] == 6

    assert summary["matching_customers"] == 0

    assert summary["excluded_customers"] == 6

    assert summary["matching_percentage"] == 0


# ========================================
# Test 23: Empty dataset summary
# ========================================

def test_empty_dataset_summary(sample_customers):

    empty_df = sample_customers.iloc[0:0]

    summary = get_filter_summary(
        empty_df,
        empty_df
    )

    assert summary["total_customers"] == 0

    assert summary["matching_customers"] == 0

    assert summary["excluded_customers"] == 0

    assert summary["matching_percentage"] == 0


# ========================================
# Test 24: Identical dataset signatures
# ========================================

def test_identical_dataset_signatures(
    sample_customers
):

    original_signature = get_dataset_signature(
        sample_customers
    )

    copied_signature = get_dataset_signature(
        sample_customers.copy()
    )

    assert original_signature == copied_signature


# ========================================
# Test 25: Changed dataset values
# ========================================

def test_modified_dataset_signature(
    sample_customers
):

    modified = sample_customers.copy()

    modified.loc[0, "Age"] = 25

    assert get_dataset_signature(
        sample_customers
    ) != get_dataset_signature(modified)


# ========================================
# Test 26: Different dataset sizes
# ========================================

def test_dataset_size_signature(
    sample_customers
):

    smaller = sample_customers.head(3)

    assert get_dataset_signature(
        sample_customers
    ) != get_dataset_signature(smaller)


# ========================================
# Test 27: Changed column names
# ========================================

def test_dataset_column_signature(
    sample_customers
):

    modified = sample_customers.rename(
        columns={"Age": "Customer Age"}
    )

    assert get_dataset_signature(
        sample_customers
    ) != get_dataset_signature(modified)


# ========================================
# Test 28: Changed data types
# ========================================

def test_dataset_dtype_signature(
    sample_customers
):

    modified = sample_customers.copy()

    modified["Age"] = modified["Age"].astype(float)

    assert get_dataset_signature(
        sample_customers
    ) != get_dataset_signature(modified)


# ========================================
# Test 29: Original dataset integrity
# ========================================

def test_filter_does_not_modify_dataset(
    sample_customers
):

    original = sample_customers.copy(deep=True)

    result = filter_customers(
        sample_customers,
        genders=["Female"],
        age_range=(22, 42)
    )

    pd.testing.assert_frame_equal(
        sample_customers,
        original
    )

    result.loc[0, "Age"] = 99

    pd.testing.assert_frame_equal(
        sample_customers,
        original
    )


# ========================================
# Test 30: Filtered index is reset
# ========================================

def test_filtered_index_reset(sample_customers):

    result = filter_customers(
        sample_customers,
        genders=["Female"]
    )

    assert result.index.tolist() == [0, 1, 2]


# ========================================
# Test 31: Original Mall Customers dataset
# ========================================

def test_default_dataset_filtering():

    customers = load_default_dataset()

    options = get_filter_options(customers)

    filtered = filter_customers(
        customers,
        genders=options["genders"],
        age_range=options["age_range"],
        income_range=options["income_range"],
        spending_range=options["spending_range"]
    )

    assert len(customers) == 200

    assert len(filtered) == 200

    summary = get_filter_summary(
        customers,
        filtered
    )

    assert summary["matching_percentage"] == 100
