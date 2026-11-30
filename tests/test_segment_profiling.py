
"""
Automated tests for customer segment profiling.
"""

import numpy as np
import pandas as pd
import pytest

from src.segmentation_config import (
    AGE_COLUMN,
    INCOME_COLUMN,
    SPENDING_COLUMN,
    GENDER_COLUMN,
    CLUSTER_COLUMN,
    SEGMENT_NAME_COLUMN,
    DISTANCE_COLUMN,
    SILHOUETTE_COLUMN
)

from src.segment_profiling import (
    SUPPORTED_GENDERS,
    STATISTIC_COLUMNS,
    SegmentProfilingError,
    validate_numeric_column,
    validate_profiling_dataset,
    calculate_numeric_statistics,
    calculate_population_statistics,
    calculate_gender_distribution,
    calculate_segment_statistics,
    calculate_segment_gender_distribution,
    build_segment_profiles,
    compare_segments_to_population,
    get_segment_profile,
    get_profiling_summary,
    run_segment_profiling
)


# ========================================
# 1. Test fixtures
# ========================================

@pytest.fixture
def segmented_df():

    return pd.DataFrame({
        "CustomerID": range(1, 10),

        GENDER_COLUMN: [
            "Male", "Female", "Female",
            "Male", "Female", "Male",
            "Female", "Male", "Female"
        ],

        AGE_COLUMN: [
            22, 24, 26,
            35, 37, 39,
            48, 50, 52
        ],

        INCOME_COLUMN: [
            20, 22, 24,
            60, 62, 64,
            100, 102, 104
        ],

        SPENDING_COLUMN: [
            20, 22, 24,
            50, 52, 54,
            80, 82, 84
        ],

        CLUSTER_COLUMN: [
            0, 0, 0,
            1, 1, 1,
            2, 2, 2
        ],

        DISTANCE_COLUMN: [
            0.1, 0.2, 0.3,
            0.2, 0.3, 0.4,
            0.3, 0.4, 0.5
        ],

        SILHOUETTE_COLUMN: [
            0.7, 0.8, 0.9,
            0.4, 0.5, 0.6,
            -0.1, 0.5, 0.8
        ]
    })


@pytest.fixture
def result(segmented_df):

    return run_segment_profiling(segmented_df)


# ========================================
# 2. Dataset validation
# ========================================

def test_valid_profiling_dataset(segmented_df):

    assert validate_profiling_dataset(
        segmented_df
    )


@pytest.mark.parametrize(
    "value",
    [None, [], {}, "data", 123]
)
def test_invalid_dataset_type(value):

    with pytest.raises(SegmentProfilingError):
        validate_profiling_dataset(value)


def test_empty_dataset(segmented_df):

    with pytest.raises(SegmentProfilingError):
        validate_profiling_dataset(
            segmented_df.iloc[:0]
        )


@pytest.mark.parametrize(
    "column",
    [
        "CustomerID",
        GENDER_COLUMN,
        AGE_COLUMN,
        INCOME_COLUMN,
        SPENDING_COLUMN,
        CLUSTER_COLUMN
    ]
)
def test_missing_required_columns(
    segmented_df, column
):

    with pytest.raises(SegmentProfilingError):
        validate_profiling_dataset(
            segmented_df.drop(columns=column)
        )


@pytest.mark.parametrize(
    "value",
    [0, -1, 121, 20.5, np.nan, np.inf]
)
def test_invalid_age(segmented_df, value):

    df = segmented_df.copy()

    df[AGE_COLUMN] = df[AGE_COLUMN].astype(float)

    df.loc[0, AGE_COLUMN] = value

    with pytest.raises(SegmentProfilingError):
        validate_profiling_dataset(df)


@pytest.mark.parametrize(
    "value",
    [0, -1, 1.5, np.nan, np.inf]
)
def test_invalid_customer_id(
    segmented_df, value
):

    df = segmented_df.copy()

    df["CustomerID"] = df[
        "CustomerID"
    ].astype(float)

    df.loc[0, "CustomerID"] = value

    with pytest.raises(SegmentProfilingError):
        validate_profiling_dataset(df)


def test_duplicate_customer_ids(segmented_df):

    df = segmented_df.copy()

    df.loc[1, "CustomerID"] = 1

    with pytest.raises(SegmentProfilingError):
        validate_profiling_dataset(df)


@pytest.mark.parametrize(
    "value",
    ["Unknown", "", None, "invalid"]
)
def test_invalid_gender(segmented_df, value):

    df = segmented_df.copy()

    df[GENDER_COLUMN] = df[
        GENDER_COLUMN
    ].astype(object)

    df.loc[0, GENDER_COLUMN] = value

    with pytest.raises(SegmentProfilingError):
        validate_profiling_dataset(df)


@pytest.mark.parametrize(
    "value",
    [-0.1, np.nan, np.inf]
)
def test_invalid_centroid_distance(
    segmented_df, value
):

    df = segmented_df.copy()

    df.loc[0, DISTANCE_COLUMN] = value

    with pytest.raises(SegmentProfilingError):
        validate_profiling_dataset(df)


@pytest.mark.parametrize(
    "value",
    [-1.1, 1.1, np.nan, np.inf]
)
def test_invalid_silhouette_score(
    segmented_df, value
):

    df = segmented_df.copy()

    df.loc[0, SILHOUETTE_COLUMN] = value

    with pytest.raises(SegmentProfilingError):
        validate_profiling_dataset(df)


def test_optional_metrics_not_required(segmented_df):

    df = segmented_df.drop(
        columns=[
            DISTANCE_COLUMN,
            SILHOUETTE_COLUMN
        ]
    )

    assert validate_profiling_dataset(df)


# ========================================
# 3. Numerical validation
# ========================================

def test_valid_numeric_column(segmented_df):

    assert validate_numeric_column(
        segmented_df,
        AGE_COLUMN
    )


def test_missing_numeric_column(segmented_df):

    with pytest.raises(SegmentProfilingError):
        validate_numeric_column(
            segmented_df,
            "Unknown"
        )


@pytest.mark.parametrize(
    "values",
    [
        ["1", "2"],
        [True, False],
        [1 + 2j, 3 + 4j],
        [1, np.nan],
        [1, np.inf],
        [1, -np.inf]
    ]
)
def test_invalid_numeric_column(values):

    df = pd.DataFrame({"Value": values})

    with pytest.raises(SegmentProfilingError):
        validate_numeric_column(df, "Value")


# ========================================
# 4. Descriptive statistics
# ========================================

@pytest.mark.parametrize(
    "key,expected",
    [
        ("Count", 5),
        ("Mean", 30),
        ("Median", 30),
        ("Standard Deviation", np.sqrt(200)),
        ("Minimum", 10),
        ("Maximum", 50),
        ("25th Percentile", 20),
        ("75th Percentile", 40),
        ("Range", 40),
        ("Interquartile Range", 20)
    ]
)
def test_numeric_statistics(key, expected):

    values = pd.Series([10, 20, 30, 40, 50])

    result = calculate_numeric_statistics(values)

    assert result[key] == pytest.approx(expected)


def test_statistic_columns():

    result = calculate_numeric_statistics(
        pd.Series([1, 2, 3])
    )

    assert set(result) == set(STATISTIC_COLUMNS)


def test_single_value_statistics():

    result = calculate_numeric_statistics(
        pd.Series([25])
    )

    assert result["Mean"] == 25
    assert result["Standard Deviation"] == 0
    assert result["Range"] == 0
    assert result["Interquartile Range"] == 0


def test_constant_value_statistics():

    result = calculate_numeric_statistics(
        pd.Series([10, 10, 10])
    )

    assert result["Standard Deviation"] == 0
    assert result["Range"] == 0


def test_empty_statistics():

    with pytest.raises(SegmentProfilingError):
        calculate_numeric_statistics(
            pd.Series([], dtype=float)
        )


@pytest.mark.parametrize(
    "value",
    [None, [1, 2], {"x": 1}, "data"]
)
def test_invalid_statistics_input(value):

    with pytest.raises(SegmentProfilingError):
        calculate_numeric_statistics(value)


# ========================================
# 5. Population statistics
# ========================================

def test_population_statistics_count(segmented_df):

    statistics = calculate_population_statistics(
        segmented_df
    )

    assert len(statistics) == 3


@pytest.mark.parametrize(
    "feature,expected",
    [
        (AGE_COLUMN, 37),
        (INCOME_COLUMN, 62),
        (SPENDING_COLUMN, 52)
    ]
)
def test_population_means(
    segmented_df, feature, expected
):

    statistics = calculate_population_statistics(
        segmented_df
    ).set_index("Feature")

    assert statistics.loc[
        feature, "Mean"
    ] == pytest.approx(expected)


def test_population_sample_count(segmented_df):

    statistics = calculate_population_statistics(
        segmented_df
    )

    assert statistics["Count"].tolist() == [9, 9, 9]


# ========================================
# 6. Gender distribution
# ========================================

def test_gender_distribution_count(segmented_df):

    distribution = calculate_gender_distribution(
        segmented_df
    )

    assert len(distribution) == len(
        SUPPORTED_GENDERS
    )


def test_gender_customer_total(segmented_df):

    distribution = calculate_gender_distribution(
        segmented_df
    )

    assert distribution["Customers"].sum() == 9


def test_gender_percentage_total(segmented_df):

    distribution = calculate_gender_distribution(
        segmented_df
    )

    assert distribution["Percentage"].sum() == (
        pytest.approx(100, abs=0.02)
    )


def test_gender_counts(segmented_df):

    distribution = calculate_gender_distribution(
        segmented_df
    ).set_index("Gender")

    assert distribution.loc[
        "Female", "Customers"
    ] == 5

    assert distribution.loc[
        "Male", "Customers"
    ] == 4


def test_absent_gender_category(segmented_df):

    distribution = calculate_gender_distribution(
        segmented_df
    ).set_index("Gender")

    assert distribution.loc[
        "Other", "Customers"
    ] == 0


def test_other_gender_supported(segmented_df):

    df = segmented_df.copy()

    df.loc[0, GENDER_COLUMN] = "Other"

    distribution = calculate_gender_distribution(
        df
    ).set_index("Gender")

    assert distribution.loc[
        "Other", "Customers"
    ] == 1


def test_prefer_not_to_say_supported(segmented_df):

    df = segmented_df.copy()

    df.loc[0, GENDER_COLUMN] = "Prefer not to say"

    distribution = calculate_gender_distribution(
        df
    ).set_index("Gender")

    assert distribution.loc[
        "Prefer not to say", "Customers"
    ] == 1


def test_empty_gender_distribution(segmented_df):

    with pytest.raises(SegmentProfilingError):
        calculate_gender_distribution(
            segmented_df.iloc[:0]
        )


def test_missing_gender_column(segmented_df):

    with pytest.raises(SegmentProfilingError):
        calculate_gender_distribution(
            segmented_df.drop(
                columns=GENDER_COLUMN
            )
        )


# ========================================
# 7. Segment-level statistics
# ========================================

def test_segment_statistics_rows(segmented_df):

    statistics = calculate_segment_statistics(
        segmented_df
    )

    assert len(statistics) == 9


@pytest.mark.parametrize(
    "cluster_id,expected",
    [
        (0, 22),
        (1, 62),
        (2, 102)
    ]
)
def test_segment_income_means(
    segmented_df, cluster_id, expected
):

    statistics = calculate_segment_statistics(
        segmented_df
    )

    selected = statistics.loc[
        (statistics[CLUSTER_COLUMN] == cluster_id)
        & (statistics["Feature"] == INCOME_COLUMN)
    ]

    assert selected["Mean"].iloc[0] == expected


def test_segment_statistics_counts(segmented_df):

    statistics = calculate_segment_statistics(
        segmented_df
    )

    assert (statistics["Count"] == 3).all()


def test_segment_gender_rows(segmented_df):

    distribution = (
        calculate_segment_gender_distribution(
            segmented_df
        )
    )

    assert len(distribution) == 12


def test_segment_gender_totals(segmented_df):

    distribution = (
        calculate_segment_gender_distribution(
            segmented_df
        )
    )

    counts = distribution.groupby(
        CLUSTER_COLUMN
    )["Customers"].sum()

    assert counts.tolist() == [3, 3, 3]


def test_segment_gender_percentages(segmented_df):

    distribution = (
        calculate_segment_gender_distribution(
            segmented_df
        )
    )

    percentages = distribution.groupby(
        CLUSTER_COLUMN
    )["Percentage"].sum()

    assert np.allclose(
        percentages,
        100,
        atol=0.02
    )


# ========================================
# 8. Segment profiles
# ========================================

def test_profile_count(segmented_df):

    profiles = build_segment_profiles(
        segmented_df
    )

    assert len(profiles) == 3


def test_profile_customer_counts(result):

    profiles = result["profiles"]

    assert profiles["Customers"].sum() == 9


def test_profile_percentages(result):

    assert result["profiles"][
        "Percentage"
    ].sum() == pytest.approx(
        100, abs=0.02
    )


@pytest.mark.parametrize(
    "column,expected",
    [
        ("Average Age", 24),
        ("Median Age", 24),
        ("Minimum Age", 22),
        ("Maximum Age", 26),
        ("Average Income", 22),
        ("Median Income", 22),
        ("Minimum Income", 20),
        ("Maximum Income", 24),
        ("Average Spending Score", 22),
        ("Median Spending Score", 22),
        ("Female Customers", 2),
        ("Male Customers", 1),
        ("Average Centroid Distance", 0.2),
        ("Maximum Centroid Distance", 0.3),
        ("Average Silhouette Score", 0.8)
    ]
)
def test_profile_values(result, column, expected):

    profile = get_segment_profile(
        result["profiles"],
        0
    )

    assert profile[column] == pytest.approx(expected)


def test_profile_unique_names(result):

    assert result["profiles"][
        SEGMENT_NAME_COLUMN
    ].is_unique


def test_profile_negative_silhouette(result):

    profile = get_segment_profile(
        result["profiles"],
        2
    )

    assert profile[
        "Negative Silhouette Customers"
    ] == 1

    assert profile[
        "Negative Silhouette Percentage"
    ] == pytest.approx(33.33)


def test_profile_without_optional_metrics(segmented_df):

    df = segmented_df.drop(
        columns=[
            DISTANCE_COLUMN,
            SILHOUETTE_COLUMN
        ]
    )

    profiles = build_segment_profiles(df)

    assert "Average Centroid Distance" not in (
        profiles.columns
    )

    assert "Average Silhouette Score" not in (
        profiles.columns
    )


# ========================================
# 9. Population comparisons
# ========================================

def test_comparison_rows(segmented_df):

    comparison = compare_segments_to_population(
        segmented_df
    )

    assert len(comparison) == 9


@pytest.mark.parametrize(
    "cluster_id,expected",
    [
        (0, "Below average"),
        (1, "Equal to average"),
        (2, "Above average")
    ]
)
def test_comparison_categories(
    segmented_df, cluster_id, expected
):

    comparison = compare_segments_to_population(
        segmented_df
    )

    selected = comparison.loc[
        (comparison[CLUSTER_COLUMN] == cluster_id)
        & (comparison["Feature"] == INCOME_COLUMN)
    ]

    assert selected["Comparison"].iloc[0] == expected


def test_absolute_difference(segmented_df):

    comparison = compare_segments_to_population(
        segmented_df
    )

    selected = comparison.loc[
        (comparison[CLUSTER_COLUMN] == 2)
        & (comparison["Feature"] == INCOME_COLUMN)
    ]

    assert selected["Difference"].iloc[0] == 40


def test_percentage_difference(segmented_df):

    comparison = compare_segments_to_population(
        segmented_df
    )

    selected = comparison.loc[
        (comparison[CLUSTER_COLUMN] == 2)
        & (comparison["Feature"] == INCOME_COLUMN)
    ]

    assert selected[
        "Percentage Difference"
    ].iloc[0] == pytest.approx(
        round(40 / 62 * 100, 2)
    )


def test_zero_population_mean(segmented_df):

    df = segmented_df.copy()

    df[INCOME_COLUMN] = 0

    comparison = compare_segments_to_population(df)

    selected = comparison.loc[
        comparison["Feature"] == INCOME_COLUMN
    ]

    assert selected[
        "Percentage Difference"
    ].isna().all()

    assert (
        selected["Comparison"] == "Equal to average"
    ).all()


# ========================================
# 10. Individual profile retrieval
# ========================================

def test_get_segment_profile(result):

    profile = get_segment_profile(
        result["profiles"],
        1
    )

    assert profile[CLUSTER_COLUMN] == 1
    assert profile["Customers"] == 3


@pytest.mark.parametrize(
    "cluster_id",
    [-1, 3, 10, "0", True, None]
)
def test_invalid_profile_cluster_id(
    result, cluster_id
):

    with pytest.raises(SegmentProfilingError):
        get_segment_profile(
            result["profiles"],
            cluster_id
        )


def test_empty_profile_table():

    with pytest.raises(SegmentProfilingError):
        get_segment_profile(
            pd.DataFrame(),
            0
        )


def test_missing_profile_cluster_column():

    with pytest.raises(SegmentProfilingError):
        get_segment_profile(
            pd.DataFrame({"Name": ["Example"]}),
            0
        )


def test_duplicate_profile_cluster_ids(result):

    profiles = result["profiles"].copy()

    profiles.loc[1, CLUSTER_COLUMN] = 0

    with pytest.raises(SegmentProfilingError):
        get_segment_profile(profiles, 0)


# ========================================
# 11. Profiling summary
# ========================================

@pytest.mark.parametrize(
    "key,expected",
    [
        ("total_customers", 9),
        ("total_segments", 3),
        ("average_age", 37),
        ("average_income", 62),
        ("average_spending_score", 52),
        ("largest_segment_customers", 3),
        ("smallest_segment_customers", 3),
        ("distance_available", True),
        ("silhouette_available", True)
    ]
)
def test_summary_values(result, key, expected):

    assert result["summary"][key] == expected


def test_highest_income_segment(result):

    assert result["summary"][
        "highest_income_segment"
    ] == result["segment_mapping"][2]


def test_highest_spending_segment(result):

    assert result["summary"][
        "highest_spending_segment"
    ] == result["segment_mapping"][2]


def test_youngest_segment(result):

    assert result["summary"][
        "youngest_segment"
    ] == result["segment_mapping"][0]


def test_oldest_segment(result):

    assert result["summary"][
        "oldest_segment"
    ] == result["segment_mapping"][2]


def test_summary_without_model_metrics(segmented_df):

    df = segmented_df.drop(
        columns=[
            DISTANCE_COLUMN,
            SILHOUETTE_COLUMN
        ]
    )

    summary = get_profiling_summary(df)

    assert summary["distance_available"] is False
    assert summary["silhouette_available"] is False


# ========================================
# 12. Complete pipeline
# ========================================

def test_pipeline_success(result):

    assert result["status"] == "success"


def test_pipeline_required_keys(result):

    expected = {
        "status",
        "named_dataset",
        "segment_mapping",
        "segments",
        "thresholds",
        "profiles",
        "population_statistics",
        "segment_statistics",
        "gender_distribution",
        "segment_gender_distribution",
        "population_comparisons",
        "summary"
    }

    assert expected.issubset(result)


def test_pipeline_original_data_unchanged(
    segmented_df
):

    original = segmented_df.copy(deep=True)

    run_segment_profiling(segmented_df)

    pd.testing.assert_frame_equal(
        original,
        segmented_df
    )


def test_pipeline_customer_records_preserved(
    segmented_df, result
):

    named = result["named_dataset"]

    pd.testing.assert_frame_equal(
        segmented_df,
        named[segmented_df.columns]
    )


def test_pipeline_segment_names_consistent(result):

    mapping = result["segment_mapping"]

    for table_name in (
        "profiles",
        "segment_statistics",
        "segment_gender_distribution",
        "population_comparisons"
    ):

        table = result[table_name]

        expected = table[
            CLUSTER_COLUMN
        ].map(mapping)

        pd.testing.assert_series_equal(
            table[SEGMENT_NAME_COLUMN],
            expected,
            check_names=False
        )


def test_pipeline_determinism(segmented_df):

    first = run_segment_profiling(segmented_df)
    second = run_segment_profiling(segmented_df)

    pd.testing.assert_frame_equal(
        first["profiles"],
        second["profiles"]
    )


def test_pipeline_preserves_index(segmented_df):

    df = segmented_df.copy()

    df.index = range(100, 109)

    result = run_segment_profiling(df)

    pd.testing.assert_index_equal(
        result["named_dataset"].index,
        df.index
    )


@pytest.mark.parametrize("k", range(2, 10))
def test_variable_cluster_counts(segmented_df, k):

    df = segmented_df.copy()

    df[CLUSTER_COLUMN] = (
        np.arange(len(df)) % k
    )

    result = run_segment_profiling(df)

    assert len(result["profiles"]) == k

    assert result["profiles"][
        "Customers"
    ].sum() == len(df)


def test_single_customer_segment(segmented_df):

    df = segmented_df.copy()

    df[CLUSTER_COLUMN] = [
        0, 1, 1,
        1, 1, 1,
        1, 1, 1
    ]

    result = run_segment_profiling(df)

    profile = get_segment_profile(
        result["profiles"],
        0
    )

    assert profile["Customers"] == 1

    assert profile[
        "Age Standard Deviation"
    ] == 0


def test_ten_customer_segments(segmented_df):

    extra = segmented_df.iloc[[0]].copy()

    extra["CustomerID"] = 10

    df = pd.concat(
        [segmented_df, extra],
        ignore_index=True
    )

    df[CLUSTER_COLUMN] = range(10)

    result = run_segment_profiling(df)

    assert len(result["profiles"]) == 10


def test_constant_income_and_spending(segmented_df):

    df = segmented_df.copy()

    df[INCOME_COLUMN] = 50
    df[SPENDING_COLUMN] = 50

    result = run_segment_profiling(df)

    assert (
        result["profiles"]["Average Income"] == 50
    ).all()

    assert result["profiles"][
        SEGMENT_NAME_COLUMN
    ].is_unique
