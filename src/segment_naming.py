
"""
Dynamic customer segment naming engine.

SegmentIQ - Phase 6, Step 6.2

Assigns descriptive customer segment names using
observed cluster income and spending characteristics.
"""

from numbers import Real

import numpy as np
import pandas as pd

from src.segmentation_config import (
    CLUSTER_COLUMN,
    INCOME_COLUMN,
    SPENDING_COLUMN,
    SEGMENT_NAME_COLUMN,
    REQUIRED_SEGMENTATION_COLUMNS,
    LOWER_QUANTILE,
    UPPER_QUANTILE,
    MIN_CLUSTERS,
    MAX_CLUSTERS,
    SegmentationConfigError,
    validate_cluster_id,
    get_cluster_color,
    get_segment_name,
    get_segment_description
)


# ========================================
# 1. Custom exception
# ========================================

class SegmentNamingError(ValueError):
    """Raised when customer segments cannot be named."""
    pass


# ========================================
# 2. Input validation
# ========================================

def validate_segmented_dataset(df):
    """
    Validate the segmented customer dataset.

    Returns True when the dataset is suitable
    for dynamic segment naming.
    """

    if not isinstance(df, pd.DataFrame):
        raise SegmentNamingError(
            "Segmented dataset must be a DataFrame."
        )

    if df.empty:
        raise SegmentNamingError(
            "Segmented dataset cannot be empty."
        )

    if not df.columns.is_unique:
        raise SegmentNamingError(
            "Dataset contains duplicate column names."
        )

    missing_columns = [
        column
        for column in REQUIRED_SEGMENTATION_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:
        raise SegmentNamingError(
            f"Missing required columns: {missing_columns}"
        )

    if df[CLUSTER_COLUMN].isna().any():
        raise SegmentNamingError(
            "Cluster identifiers cannot be missing."
        )

    try:
        cluster_ids = sorted({
            validate_cluster_id(value)
            for value in df[CLUSTER_COLUMN]
        })

    except SegmentationConfigError as error:
        raise SegmentNamingError(str(error)) from error

    if not MIN_CLUSTERS <= len(cluster_ids) <= MAX_CLUSTERS:
        raise SegmentNamingError(
            f"Dataset must contain between "
            f"{MIN_CLUSTERS} and {MAX_CLUSTERS} clusters."
        )

    for column in (INCOME_COLUMN, SPENDING_COLUMN):

        if (
            not pd.api.types.is_numeric_dtype(df[column])
            or pd.api.types.is_bool_dtype(df[column])
            or pd.api.types.is_complex_dtype(df[column])
        ):
            raise SegmentNamingError(
                f"{column} must contain real numerical values."
            )

        if df[column].isna().any():
            raise SegmentNamingError(
                f"{column} contains missing values."
            )

        values = df[column].to_numpy(dtype=float)

        if not np.isfinite(values).all():
            raise SegmentNamingError(
                f"{column} contains non-finite values."
            )

    if (df[INCOME_COLUMN] < 0).any():
        raise SegmentNamingError(
            "Annual income cannot be negative."
        )

    if not df[SPENDING_COLUMN].between(1, 100).all():
        raise SegmentNamingError(
            "Spending scores must be between 1 and 100."
        )

    return True


# ========================================
# 3. Numerical validation
# ========================================

def validate_real_number(value, name="Value"):
    """Return a finite real number as a float."""

    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, Real)
    ):
        raise SegmentNamingError(
            f"{name} must be a real number."
        )

    value = float(value)

    if not np.isfinite(value):
        raise SegmentNamingError(
            f"{name} must be finite."
        )

    return value


# ========================================
# 4. Calculate relative thresholds
# ========================================

def calculate_behavior_thresholds(df):
    """
    Calculate income and spending thresholds
    from the complete segmented dataset.
    """

    validate_segmented_dataset(df)

    thresholds = {}

    for column in (INCOME_COLUMN, SPENDING_COLUMN):

        lower = float(
            df[column].quantile(LOWER_QUANTILE)
        )

        upper = float(
            df[column].quantile(UPPER_QUANTILE)
        )

        thresholds[column] = {
            "lower": lower,
            "upper": upper,
            "minimum": float(df[column].min()),
            "maximum": float(df[column].max()),
            "mean": float(df[column].mean()),
            "median": float(df[column].median())
        }

    return thresholds


# ========================================
# 5. Classify customer behavior
# ========================================

def classify_behavior(value, lower, upper):
    """
    Classify a numerical value as Low,
    Moderate or High.

    Values equal to either boundary are
    classified as Moderate.
    """

    value = validate_real_number(value, "Value")
    lower = validate_real_number(lower, "Lower threshold")
    upper = validate_real_number(upper, "Upper threshold")

    if lower > upper:
        raise SegmentNamingError(
            "Lower threshold cannot exceed upper threshold."
        )

    if value < lower:
        return "Low"

    if value > upper:
        return "High"

    return "Moderate"


# ========================================
# 6. Calculate cluster characteristics
# ========================================

def calculate_cluster_characteristics(df):
    """
    Calculate actual customer counts and
    average income and spending by cluster.
    """

    validate_segmented_dataset(df)

    characteristics = (
        df.groupby(CLUSTER_COLUMN, sort=True)
        .agg(
            Customers=(CLUSTER_COLUMN, "size"),
            Average_Income=(INCOME_COLUMN, "mean"),
            Average_Spending=(SPENDING_COLUMN, "mean")
        )
        .reset_index()
        .rename(
            columns={
                "Average_Income": "Average Income (k$)",
                "Average_Spending": "Average Spending Score"
            }
        )
    )

    characteristics["Percentage"] = (
        characteristics["Customers"] / len(df) * 100
    ).round(2)

    return characteristics


# ========================================
# 7. Generate dynamic segment names
# ========================================

def generate_segment_names(df):
    """
    Assign segment names based on actual
    cluster income and spending characteristics.

    Duplicate descriptive names receive a
    cluster identifier suffix.
    """

    thresholds = calculate_behavior_thresholds(df)

    characteristics = (
        calculate_cluster_characteristics(df)
    )

    income_thresholds = thresholds[INCOME_COLUMN]
    spending_thresholds = thresholds[SPENDING_COLUMN]

    records = []

    for _, row in characteristics.iterrows():

        cluster_id = int(row[CLUSTER_COLUMN])

        average_income = float(
            row["Average Income (k$)"]
        )

        average_spending = float(
            row["Average Spending Score"]
        )

        income_level = classify_behavior(
            average_income,
            income_thresholds["lower"],
            income_thresholds["upper"]
        )

        spending_level = classify_behavior(
            average_spending,
            spending_thresholds["lower"],
            spending_thresholds["upper"]
        )

        base_name = get_segment_name(
            income_level,
            spending_level
        )

        description = get_segment_description(
            income_level,
            spending_level
        )

        records.append({
            CLUSTER_COLUMN: cluster_id,
            "Base Segment Name": base_name,
            SEGMENT_NAME_COLUMN: base_name,
            "Income Level": income_level,
            "Spending Level": spending_level,
            "Description": description,
            "Customers": int(row["Customers"]),
            "Percentage": float(row["Percentage"]),
            "Average Income (k$)": round(
                average_income, 2
            ),
            "Average Spending Score": round(
                average_spending, 2
            ),
            "Color": get_cluster_color(cluster_id)
        })

    segments = pd.DataFrame(records)

    # Multiple clusters may share the same
    # descriptive income/spending category.

    duplicate_names = segments[
        "Base Segment Name"
    ].duplicated(keep=False)

    for index in segments.index[duplicate_names]:

        base_name = segments.at[
            index, "Base Segment Name"
        ]

        cluster_id = segments.at[
            index, CLUSTER_COLUMN
        ]

        segments.at[index, SEGMENT_NAME_COLUMN] = (
            f"{base_name} (Cluster {cluster_id})"
        )

    return segments


# ========================================
# 8. Create cluster-to-name mapping
# ========================================

def get_segment_name_mapping(segments):
    """
    Convert the segment naming table into
    a cluster-to-name dictionary.
    """

    if not isinstance(segments, pd.DataFrame):
        raise SegmentNamingError(
            "Segment information must be a DataFrame."
        )

    if segments.empty:
        raise SegmentNamingError(
            "Segment information cannot be empty."
        )

    required = [
        CLUSTER_COLUMN,
        SEGMENT_NAME_COLUMN
    ]

    if not all(
        column in segments.columns
        for column in required
    ):
        raise SegmentNamingError(
            "Segment information is missing required columns."
        )

    if not segments.columns.is_unique:
        raise SegmentNamingError(
            "Segment information contains duplicate columns."
        )

    if segments[CLUSTER_COLUMN].duplicated().any():
        raise SegmentNamingError(
            "Segment information contains duplicate cluster IDs."
        )

    mapping = {}

    for cluster_id, name in zip(
        segments[CLUSTER_COLUMN],
        segments[SEGMENT_NAME_COLUMN]
    ):

        try:
            cluster_id = validate_cluster_id(cluster_id)

        except SegmentationConfigError as error:
            raise SegmentNamingError(
                str(error)
            ) from error

        if not isinstance(name, str) or not name.strip():
            raise SegmentNamingError(
                "Segment names must be non-empty strings."
            )

        mapping[cluster_id] = name

    if len(set(mapping.values())) != len(mapping):
        raise SegmentNamingError(
            "Segment names must be unique."
        )

    return mapping


# ========================================
# 9. Assign names to individual customers
# ========================================

def assign_segment_names(df, segments):
    """
    Add a Segment Name column to the
    segmented customer dataset.

    The original dataset is not modified.
    """

    validate_segmented_dataset(df)

    mapping = get_segment_name_mapping(segments)

    dataset_clusters = set(
        df[CLUSTER_COLUMN].unique()
    )

    if dataset_clusters != set(mapping):
        raise SegmentNamingError(
            "Segment mapping does not match dataset clusters."
        )

    named_dataset = df.copy(deep=True)

    named_dataset[SEGMENT_NAME_COLUMN] = (
        named_dataset[CLUSTER_COLUMN].map(mapping)
    )

    if named_dataset[SEGMENT_NAME_COLUMN].isna().any():
        raise SegmentNamingError(
            "Some customers could not be assigned a segment."
        )

    return named_dataset


# ========================================
# 10. Retrieve individual segment details
# ========================================

def get_segment_details(segments, cluster_id):
    """Return descriptive information for one cluster."""

    mapping = get_segment_name_mapping(segments)

    try:
        cluster_id = validate_cluster_id(cluster_id)

    except SegmentationConfigError as error:
        raise SegmentNamingError(str(error)) from error

    if cluster_id not in mapping:
        raise SegmentNamingError(
            f"Cluster {cluster_id} does not exist."
        )

    selected = segments.loc[
        segments[CLUSTER_COLUMN] == cluster_id
    ]

    return selected.iloc[0].to_dict()


# ========================================
# 11. Naming summary
# ========================================

def get_naming_summary(named_dataset, segments):
    """Summarize the generated customer segments."""

    validate_segmented_dataset(named_dataset)

    mapping = get_segment_name_mapping(segments)

    if SEGMENT_NAME_COLUMN not in named_dataset.columns:
        raise SegmentNamingError(
            "Dataset does not contain segment names."
        )

    expected_names = named_dataset[
        CLUSTER_COLUMN
    ].map(mapping)

    if (
        expected_names.isna().any()
        or not expected_names.eq(
            named_dataset[SEGMENT_NAME_COLUMN]
        ).fillna(False).all()
    ):
        raise SegmentNamingError(
            "Customer segment names are inconsistent."
        )

    counts = (
        named_dataset.groupby(CLUSTER_COLUMN)
        .size()
        .sort_index()
    )

    if set(counts.index) != set(mapping):
        raise SegmentNamingError(
            "Segment information does not match dataset."
        )

    largest_cluster = int(counts.idxmax())
    smallest_cluster = int(counts.idxmin())

    return {
        "total_customers": int(len(named_dataset)),
        "total_segments": int(len(mapping)),
        "unique_segment_names": int(
            named_dataset[SEGMENT_NAME_COLUMN].nunique()
        ),
        "largest_segment": mapping[largest_cluster],
        "largest_segment_customers": int(
            counts.loc[largest_cluster]
        ),
        "smallest_segment": mapping[smallest_cluster],
        "smallest_segment_customers": int(
            counts.loc[smallest_cluster]
        ),
        "all_customers_named": bool(
            named_dataset[SEGMENT_NAME_COLUMN]
            .notna()
            .all()
        )
    }


# ========================================
# 12. Complete naming pipeline
# ========================================

def run_segment_naming(segmented_dataset):
    """
    Execute the complete dynamic segment
    naming workflow.

    Returns naming thresholds, segment
    information, mappings and named records.
    """

    validate_segmented_dataset(segmented_dataset)

    thresholds = calculate_behavior_thresholds(
        segmented_dataset
    )

    segments = generate_segment_names(
        segmented_dataset
    )

    mapping = get_segment_name_mapping(segments)

    named_dataset = assign_segment_names(
        segmented_dataset,
        segments
    )

    summary = get_naming_summary(
        named_dataset,
        segments
    )

    return {
        "status": "success",
        "thresholds": thresholds,
        "segments": segments,
        "segment_mapping": mapping,
        "named_dataset": named_dataset,
        "summary": summary,
        "naming_method": "Relative quantile-based naming",
        "lower_quantile": LOWER_QUANTILE,
        "upper_quantile": UPPER_QUANTILE
    }
