
"""
Customer segment profiling and statistics.

SegmentIQ - Phase 6, Step 6.3

Calculates:
- Customer segment sizes
- Demographic statistics
- Income and spending statistics
- Gender distributions
- Population comparisons
- Optional model quality statistics
"""

import numpy as np
import pandas as pd

from src.segmentation_config import (
    CUSTOMER_ID_COLUMN,
    GENDER_COLUMN,
    AGE_COLUMN,
    INCOME_COLUMN,
    SPENDING_COLUMN,
    CLUSTER_COLUMN,
    SEGMENT_NAME_COLUMN,
    DISTANCE_COLUMN,
    SILHOUETTE_COLUMN,
    PROFILE_NUMERICAL_COLUMNS,
    SegmentationConfigError,
    validate_cluster_id,
    get_cluster_color
)

from src.segment_naming import (
    SegmentNamingError,
    validate_segmented_dataset,
    run_segment_naming
)


# ========================================
# 1. Configuration
# ========================================

FEATURE_LABELS = {
    AGE_COLUMN: "Age",
    INCOME_COLUMN: "Income",
    SPENDING_COLUMN: "Spending Score"
}

SUPPORTED_GENDERS = (
    "Male",
    "Female",
    "Other",
    "Prefer not to say"
)

STATISTIC_COLUMNS = (
    "Count",
    "Mean",
    "Median",
    "Standard Deviation",
    "Minimum",
    "Maximum",
    "25th Percentile",
    "75th Percentile",
    "Range",
    "Interquartile Range"
)


# ========================================
# 2. Custom exception
# ========================================

class SegmentProfilingError(ValueError):
    """Raised when customer profiling fails."""
    pass


# ========================================
# 3. Numerical column validation
# ========================================

def validate_numeric_column(df, column):
    """Validate a finite real numerical column."""

    if column not in df.columns:
        raise SegmentProfilingError(
            f"Missing numerical column: {column}"
        )

    series = df[column]

    if (
        not pd.api.types.is_numeric_dtype(series)
        or pd.api.types.is_bool_dtype(series)
        or pd.api.types.is_complex_dtype(series)
    ):
        raise SegmentProfilingError(
            f"{column} must contain real numerical values."
        )

    if series.isna().any():
        raise SegmentProfilingError(
            f"{column} contains missing values."
        )

    values = series.to_numpy(dtype=float)

    if not np.isfinite(values).all():
        raise SegmentProfilingError(
            f"{column} contains non-finite values."
        )

    return True


# ========================================
# 4. Validate profiling dataset
# ========================================

def validate_profiling_dataset(df):
    """
    Validate all fields needed for customer
    segment profiling.
    """

    try:
        validate_segmented_dataset(df)

    except SegmentNamingError as error:
        raise SegmentProfilingError(
            str(error)
        ) from error

    for column in PROFILE_NUMERICAL_COLUMNS:
        validate_numeric_column(df, column)

    validate_numeric_column(
        df,
        CUSTOMER_ID_COLUMN
    )

    customer_ids = df[
        CUSTOMER_ID_COLUMN
    ].to_numpy(dtype=float)

    if (
        (customer_ids < 1).any()
        or not np.equal(
            customer_ids,
            np.floor(customer_ids)
        ).all()
    ):
        raise SegmentProfilingError(
            "Customer IDs must be positive integers."
        )

    if df[CUSTOMER_ID_COLUMN].duplicated().any():
        raise SegmentProfilingError(
            "Customer IDs must be unique."
        )

    ages = df[AGE_COLUMN].to_numpy(dtype=float)

    if (
        (ages < 1).any()
        or (ages > 120).any()
        or not np.equal(
            ages,
            np.floor(ages)
        ).all()
    ):
        raise SegmentProfilingError(
            "Age must be an integer between 1 and 120."
        )

    if df[GENDER_COLUMN].isna().any():
        raise SegmentProfilingError(
            "Gender contains missing values."
        )

    if not df[GENDER_COLUMN].isin(
        SUPPORTED_GENDERS
    ).all():
        raise SegmentProfilingError(
            "Dataset contains unsupported gender values."
        )

    if DISTANCE_COLUMN in df.columns:

        validate_numeric_column(
            df,
            DISTANCE_COLUMN
        )

        if (df[DISTANCE_COLUMN] < 0).any():
            raise SegmentProfilingError(
                "Centroid distances cannot be negative."
            )

    if SILHOUETTE_COLUMN in df.columns:

        validate_numeric_column(
            df,
            SILHOUETTE_COLUMN
        )

        if not df[SILHOUETTE_COLUMN].between(
            -1, 1
        ).all():
            raise SegmentProfilingError(
                "Silhouette scores must be between -1 and 1."
            )

    return True


# ========================================
# 5. Calculate descriptive statistics
# ========================================

def calculate_numeric_statistics(values):
    """
    Calculate descriptive statistics for
    a numerical pandas Series.

    Population standard deviation is used
    because the complete observed segment
    is being described.
    """

    if not isinstance(values, pd.Series):
        raise SegmentProfilingError(
            "Statistics input must be a pandas Series."
        )

    if values.empty:
        raise SegmentProfilingError(
            "Cannot calculate statistics for empty data."
        )

    frame = values.to_frame(name="Value")

    validate_numeric_column(frame, "Value")

    values = values.astype(float)

    minimum = float(values.min())
    maximum = float(values.max())

    q1 = float(values.quantile(0.25))
    q3 = float(values.quantile(0.75))

    return {
        "Count": int(len(values)),
        "Mean": float(values.mean()),
        "Median": float(values.median()),
        "Standard Deviation": float(
            values.std(ddof=0)
        ),
        "Minimum": minimum,
        "Maximum": maximum,
        "25th Percentile": q1,
        "75th Percentile": q3,
        "Range": maximum - minimum,
        "Interquartile Range": q3 - q1
    }


# ========================================
# 6. Overall population statistics
# ========================================

def calculate_population_statistics(df):
    """Calculate statistics for all customers."""

    validate_profiling_dataset(df)

    records = []

    for feature in PROFILE_NUMERICAL_COLUMNS:

        statistics = calculate_numeric_statistics(
            df[feature]
        )

        records.append({
            "Feature": feature,
            **statistics
        })

    return pd.DataFrame(records)


# ========================================
# 7. Gender distribution
# ========================================

def calculate_gender_distribution(df):
    """
    Calculate counts and percentages for
    supported gender categories.

    Accepts a complete dataset or an
    individual segment.
    """

    if not isinstance(df, pd.DataFrame):
        raise SegmentProfilingError(
            "Gender distribution requires a DataFrame."
        )

    if df.empty:
        raise SegmentProfilingError(
            "Cannot calculate gender distribution "
            "for empty data."
        )

    if GENDER_COLUMN not in df.columns:
        raise SegmentProfilingError(
            "Gender column is missing."
        )

    if (
        df[GENDER_COLUMN].isna().any()
        or not df[GENDER_COLUMN].isin(
            SUPPORTED_GENDERS
        ).all()
    ):
        raise SegmentProfilingError(
            "Invalid gender values."
        )

    counts = df[GENDER_COLUMN].value_counts()

    records = []

    for gender in SUPPORTED_GENDERS:

        count = int(counts.get(gender, 0))

        records.append({
            "Gender": gender,
            "Customers": count,
            "Percentage": round(
                count / len(df) * 100,
                2
            )
        })

    return pd.DataFrame(records)


# ========================================
# 8. Individual segment statistics
# ========================================

def calculate_segment_statistics(df):
    """
    Generate detailed numerical statistics
    for every cluster and feature.
    """

    validate_profiling_dataset(df)

    records = []

    for cluster_id, group in df.groupby(
        CLUSTER_COLUMN,
        sort=True,
        observed=True
    ):

        for feature in PROFILE_NUMERICAL_COLUMNS:

            statistics = calculate_numeric_statistics(
                group[feature]
            )

            records.append({
                CLUSTER_COLUMN: int(cluster_id),
                "Feature": feature,
                **statistics
            })

    return pd.DataFrame(records)


# ========================================
# 9. Segment gender distributions
# ========================================

def calculate_segment_gender_distribution(df):
    """Calculate gender statistics by cluster."""

    validate_profiling_dataset(df)

    distributions = []

    for cluster_id, group in df.groupby(
        CLUSTER_COLUMN,
        sort=True,
        observed=True
    ):

        distribution = (
            calculate_gender_distribution(group)
        )

        distribution.insert(
            0,
            CLUSTER_COLUMN,
            int(cluster_id)
        )

        distributions.append(distribution)

    return pd.concat(
        distributions,
        ignore_index=True
    )


# ========================================
# 10. Segment profile table
# ========================================

def build_segment_profiles(df):
    """
    Build a compact profile for every cluster.

    Optional model metrics are included
    only when present in the dataset.
    """

    validate_profiling_dataset(df)

    naming_result = run_segment_naming(df)

    naming_table = naming_result[
        "segments"
    ].set_index(CLUSTER_COLUMN)

    records = []

    for cluster_id, group in df.groupby(
        CLUSTER_COLUMN,
        sort=True,
        observed=True
    ):

        cluster_id = int(cluster_id)

        naming = naming_table.loc[cluster_id]

        profile = {
            CLUSTER_COLUMN: cluster_id,

            SEGMENT_NAME_COLUMN:
                naming[SEGMENT_NAME_COLUMN],

            "Description":
                naming["Description"],

            "Income Level":
                naming["Income Level"],

            "Spending Level":
                naming["Spending Level"],

            "Color":
                get_cluster_color(cluster_id),

            "Customers":
                int(len(group)),

            "Percentage":
                round(len(group) / len(df) * 100, 2)
        }

        for feature, label in FEATURE_LABELS.items():

            statistics = calculate_numeric_statistics(
                group[feature]
            )

            profile[f"Average {label}"] = round(
                statistics["Mean"], 2
            )

            profile[f"Median {label}"] = round(
                statistics["Median"], 2
            )

            profile[f"Minimum {label}"] = round(
                statistics["Minimum"], 2
            )

            profile[f"Maximum {label}"] = round(
                statistics["Maximum"], 2
            )

            profile[f"{label} Standard Deviation"] = round(
                statistics["Standard Deviation"], 4
            )

        gender_distribution = (
            calculate_gender_distribution(group)
        )

        for _, gender_row in gender_distribution.iterrows():

            gender = gender_row["Gender"]

            profile[f"{gender} Customers"] = int(
                gender_row["Customers"]
            )

            profile[f"{gender} Percentage"] = float(
                gender_row["Percentage"]
            )

        if DISTANCE_COLUMN in group.columns:

            profile["Average Centroid Distance"] = round(
                float(group[DISTANCE_COLUMN].mean()),
                6
            )

            profile["Maximum Centroid Distance"] = round(
                float(group[DISTANCE_COLUMN].max()),
                6
            )

        if SILHOUETTE_COLUMN in group.columns:

            profile["Average Silhouette Score"] = round(
                float(group[SILHOUETTE_COLUMN].mean()),
                6
            )

            negative_count = int(
                (group[SILHOUETTE_COLUMN] < 0).sum()
            )

            profile["Negative Silhouette Customers"] = (
                negative_count
            )

            profile["Negative Silhouette Percentage"] = (
                round(
                    negative_count / len(group) * 100,
                    2
                )
            )

        records.append(profile)

    return pd.DataFrame(records)


# ========================================
# 11. Compare segments with population
# ========================================

def compare_segments_to_population(df):
    """
    Compare each cluster's mean values
    against the complete customer population.
    """

    validate_profiling_dataset(df)

    population_means = {
        feature: float(df[feature].mean())
        for feature in PROFILE_NUMERICAL_COLUMNS
    }

    records = []

    for cluster_id, group in df.groupby(
        CLUSTER_COLUMN,
        sort=True,
        observed=True
    ):

        for feature in PROFILE_NUMERICAL_COLUMNS:

            segment_mean = float(
                group[feature].mean()
            )

            population_mean = population_means[
                feature
            ]

            difference = (
                segment_mean - population_mean
            )

            if population_mean == 0:

                percentage_difference = None

            else:

                percentage_difference = round(
                    difference / population_mean * 100,
                    2
                )

            if np.isclose(
                segment_mean,
                population_mean,
                rtol=1e-9,
                atol=1e-9
            ):

                comparison = "Equal to average"

            elif difference > 0:

                comparison = "Above average"

            else:

                comparison = "Below average"

            records.append({
                CLUSTER_COLUMN: int(cluster_id),
                "Feature": feature,
                "Segment Mean": round(segment_mean, 4),
                "Population Mean": round(
                    population_mean, 4
                ),
                "Difference": round(difference, 4),
                "Percentage Difference":
                    percentage_difference,
                "Comparison": comparison
            })

    return pd.DataFrame(records)


# ========================================
# 12. Retrieve an individual profile
# ========================================

def get_segment_profile(profiles, cluster_id):
    """Retrieve a profile by its cluster ID."""

    if (
        not isinstance(profiles, pd.DataFrame)
        or profiles.empty
    ):
        raise SegmentProfilingError(
            "Segment profiles are unavailable."
        )

    if not profiles.columns.is_unique:
        raise SegmentProfilingError(
            "Profile columns must be unique."
        )

    if CLUSTER_COLUMN not in profiles.columns:
        raise SegmentProfilingError(
            "Profiles do not contain cluster IDs."
        )

    if profiles[CLUSTER_COLUMN].duplicated().any():
        raise SegmentProfilingError(
            "Profiles contain duplicate cluster IDs."
        )

    try:
        cluster_id = validate_cluster_id(cluster_id)

    except SegmentationConfigError as error:
        raise SegmentProfilingError(
            str(error)
        ) from error

    selected = profiles.loc[
        profiles[CLUSTER_COLUMN] == cluster_id
    ]

    if selected.empty:
        raise SegmentProfilingError(
            f"Cluster {cluster_id} does not exist."
        )

    return selected.iloc[0].to_dict()


# ========================================
# 13. Profiling summary
# ========================================

def get_profiling_summary(df):
    """Summarize the overall customer population."""

    validate_profiling_dataset(df)

    naming_result = run_segment_naming(df)

    mapping = naming_result["segment_mapping"]

    groups = df.groupby(
        CLUSTER_COLUMN,
        sort=True,
        observed=True
    )

    counts = groups.size()

    income_means = groups[INCOME_COLUMN].mean()
    spending_means = groups[SPENDING_COLUMN].mean()
    age_means = groups[AGE_COLUMN].mean()

    largest_cluster = int(counts.idxmax())
    smallest_cluster = int(counts.idxmin())

    highest_income_cluster = int(
        income_means.idxmax()
    )

    highest_spending_cluster = int(
        spending_means.idxmax()
    )

    youngest_cluster = int(
        age_means.idxmin()
    )

    oldest_cluster = int(
        age_means.idxmax()
    )

    return {
        "total_customers": int(len(df)),

        "total_segments": int(len(counts)),

        "average_age": round(
            float(df[AGE_COLUMN].mean()), 2
        ),

        "average_income": round(
            float(df[INCOME_COLUMN].mean()), 2
        ),

        "average_spending_score": round(
            float(df[SPENDING_COLUMN].mean()), 2
        ),

        "largest_segment":
            mapping[largest_cluster],

        "largest_segment_customers":
            int(counts.loc[largest_cluster]),

        "smallest_segment":
            mapping[smallest_cluster],

        "smallest_segment_customers":
            int(counts.loc[smallest_cluster]),

        "highest_income_segment":
            mapping[highest_income_cluster],

        "highest_spending_segment":
            mapping[highest_spending_cluster],

        "youngest_segment":
            mapping[youngest_cluster],

        "oldest_segment":
            mapping[oldest_cluster],

        "distance_available":
            DISTANCE_COLUMN in df.columns,

        "silhouette_available":
            SILHOUETTE_COLUMN in df.columns
    }


# ========================================
# 14. Complete profiling pipeline
# ========================================

def run_segment_profiling(segmented_dataset):
    """
    Execute the complete customer
    segmentation profiling workflow.
    """

    validate_profiling_dataset(segmented_dataset)

    naming_result = run_segment_naming(
        segmented_dataset
    )

    named_dataset = naming_result[
        "named_dataset"
    ]

    profiles = build_segment_profiles(
        named_dataset
    )

    population_statistics = (
        calculate_population_statistics(named_dataset)
    )

    segment_statistics = (
        calculate_segment_statistics(named_dataset)
    )

    gender_distribution = (
        calculate_gender_distribution(named_dataset)
    )

    segment_gender_distribution = (
        calculate_segment_gender_distribution(
            named_dataset
        )
    )

    comparisons = compare_segments_to_population(
        named_dataset
    )

    mapping = naming_result["segment_mapping"]

    # Attach consistent descriptive names
    # to all cluster-level statistics.

    for table in (
        segment_statistics,
        segment_gender_distribution,
        comparisons
    ):

        table.insert(
            1,
            SEGMENT_NAME_COLUMN,
            table[CLUSTER_COLUMN].map(mapping)
        )

    summary = get_profiling_summary(
        named_dataset
    )

    return {
        "status": "success",

        "named_dataset":
            named_dataset,

        "segment_mapping":
            mapping,

        "segments":
            naming_result["segments"],

        "thresholds":
            naming_result["thresholds"],

        "profiles":
            profiles,

        "population_statistics":
            population_statistics,

        "segment_statistics":
            segment_statistics,

        "gender_distribution":
            gender_distribution,

        "segment_gender_distribution":
            segment_gender_distribution,

        "population_comparisons":
            comparisons,

        "summary":
            summary
    }
