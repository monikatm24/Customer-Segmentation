
"""Customer segment filtering, searching and export."""

import math
from numbers import Real

import pandas as pd

from src.segmentation_config import (
    CUSTOMER_ID_COLUMN,
    CLUSTER_COLUMN,
    SEGMENT_NAME_COLUMN,
    GENDER_COLUMN,
    AGE_COLUMN,
    INCOME_COLUMN,
    SPENDING_COLUMN
)

from src.segment_naming import run_segment_naming

from src.segment_profiling import (
    validate_profiling_dataset
)


class SegmentFilterError(ValueError):
    """Raised when customer filtering fails."""


FILTER_COLUMNS = {
    "age_range": AGE_COLUMN,
    "income_range": INCOME_COLUMN,
    "spending_range": SPENDING_COLUMN
}


# 1. Prepare customer records

def prepare_customer_records(df):

    validate_profiling_dataset(df)

    result = run_segment_naming(df)

    return result["named_dataset"]


# 2. Get available filter options

def get_segment_filter_options(df):

    named = prepare_customer_records(df)

    options = {
        "segments": sorted(
            named[SEGMENT_NAME_COLUMN].unique().tolist()
        ),

        "cluster_ids": sorted(
            int(value)
            for value in named[CLUSTER_COLUMN].unique()
        ),

        "genders": sorted(
            named[GENDER_COLUMN].unique().tolist()
        )
    }

    for key, column in FILTER_COLUMNS.items():

        options[key] = (
            float(named[column].min()),
            float(named[column].max())
        )

    return options


# 3. Validate numerical ranges

def validate_filter_range(bounds, name):

    if bounds is None:
        return None

    if (
        not isinstance(bounds, (list, tuple))
        or len(bounds) != 2
    ):
        raise SegmentFilterError(
            f"{name} must contain two numerical values."
        )

    for value in bounds:

        if (
            isinstance(value, bool)
            or not isinstance(value, Real)
            or not math.isfinite(value)
        ):
            raise SegmentFilterError(
                f"{name} contains an invalid value."
            )

    lower, upper = bounds

    if lower > upper:
        raise SegmentFilterError(
            f"{name}: minimum cannot exceed maximum."
        )

    return float(lower), float(upper)


# 4. Validate category selections

def validate_selection(values, available, name):

    if values is None:
        return None

    if not isinstance(values, (list, tuple, set)):
        raise SegmentFilterError(
            f"{name} must be a collection."
        )

    for value in values:

        if value not in available:
            raise SegmentFilterError(
                f"Unknown {name}: {value}"
            )

    return list(values)


# 5. Search customer records

def search_customer_records(df, query=""):

    if not isinstance(query, str):
        raise SegmentFilterError(
            "Search query must be text."
        )

    query = query.strip().casefold()

    if not query:
        return df.copy(deep=True)

    id_match = (
        df[CUSTOMER_ID_COLUMN]
        .astype(str)
        .str.casefold()
        .str.contains(query, regex=False, na=False)
    )

    segment_match = (
        df[SEGMENT_NAME_COLUMN]
        .astype(str)
        .str.casefold()
        .str.contains(query, regex=False, na=False)
    )

    return df.loc[
        id_match | segment_match
    ].copy()


# 6. Filter customer records

def filter_segmented_customers(
    df,
    segments=None,
    genders=None,
    age_range=None,
    income_range=None,
    spending_range=None,
    query=""
):

    # Naming is performed before filtering.
    # This preserves the original segment identities.

    named = prepare_customer_records(df)

    segments = validate_selection(
        segments,
        named[SEGMENT_NAME_COLUMN].unique().tolist(),
        "segment"
    )

    genders = validate_selection(
        genders,
        named[GENDER_COLUMN].unique().tolist(),
        "gender"
    )

    filtered = named.copy(deep=True)

    if segments is not None:

        filtered = filtered.loc[
            filtered[SEGMENT_NAME_COLUMN].isin(segments)
        ]

    if genders is not None:

        filtered = filtered.loc[
            filtered[GENDER_COLUMN].isin(genders)
        ]

    ranges = {
        "age_range": age_range,
        "income_range": income_range,
        "spending_range": spending_range
    }

    for key, bounds in ranges.items():

        validated = validate_filter_range(
            bounds, key
        )

        if validated is not None:

            lower, upper = validated

            column = FILTER_COLUMNS[key]

            filtered = filtered.loc[
                filtered[column].between(
                    lower,
                    upper,
                    inclusive="both"
                )
            ]

    filtered = search_customer_records(
        filtered,
        query
    )

    return filtered.reset_index(drop=True)


# 7. Sort customer records

def sort_customer_records(
    df,
    sort_by=CUSTOMER_ID_COLUMN,
    ascending=True
):

    if sort_by not in df.columns:
        raise SegmentFilterError(
            f"Unknown sorting column: {sort_by}"
        )

    if not isinstance(ascending, bool):
        raise SegmentFilterError(
            "ascending must be True or False."
        )

    return df.sort_values(
        by=sort_by,
        ascending=ascending,
        kind="stable"
    ).reset_index(drop=True)


# 8. Filtered customer statistics

def get_segment_filter_summary(
    original_df,
    filtered_df
):

    total = len(original_df)

    matching = len(filtered_df)

    if matching > total:
        raise SegmentFilterError(
            "Filtered records exceed original records."
        )

    return {
        "total_customers": total,

        "matching_customers": matching,

        "excluded_customers": total - matching,

        "matching_percentage": round(
            matching / total * 100, 2
        ) if total else 0.0,

        "matching_segments": int(
            filtered_df[CLUSTER_COLUMN].nunique()
        ),

        "average_age": round(
            float(filtered_df[AGE_COLUMN].mean()), 2
        ) if matching else None,

        "average_income": round(
            float(filtered_df[INCOME_COLUMN].mean()), 2
        ) if matching else None,

        "average_spending": round(
            float(filtered_df[SPENDING_COLUMN].mean()), 2
        ) if matching else None
    }


# 9. Filtered segment distribution

def get_filtered_segment_distribution(df):

    distribution = (
        df.groupby(
            [CLUSTER_COLUMN, SEGMENT_NAME_COLUMN],
            sort=True,
            observed=True
        )
        .size()
        .reset_index(name="Customers")
    )

    distribution["Percentage"] = (
        distribution["Customers"] / len(df) * 100
    ).round(2) if len(df) else pd.Series(
        dtype=float
    )

    return distribution


# 10. CSV export

def export_customer_records(df):

    if not isinstance(df, pd.DataFrame):
        raise SegmentFilterError(
            "CSV export requires a DataFrame."
        )

    safe_df = df.copy(deep=True)

    # Prevent spreadsheet formula injection
    # when exporting text from uploaded datasets.

    def safe_value(value):

        if isinstance(value, str):

            if (
                value.startswith(("\t", "\r", "\n"))
                or value.lstrip().startswith(
                    ("=", "+", "-", "@")
                )
            ):
                return "'" + value

        return value

    for column in safe_df.columns:

        safe_df[column] = safe_df[column].map(
            safe_value
        )

    safe_df.columns = [
        safe_value(column)
        for column in safe_df.columns
    ]

    return safe_df.to_csv(
        index=False
    ).encode("utf-8-sig")


# 11. Complete filtering pipeline

def run_segment_filtering(
    segmented_dataset,
    segments=None,
    genders=None,
    age_range=None,
    income_range=None,
    spending_range=None,
    query="",
    sort_by=CUSTOMER_ID_COLUMN,
    ascending=True
):

    named = prepare_customer_records(
        segmented_dataset
    )

    filtered = filter_segmented_customers(
        segmented_dataset,
        segments=segments,
        genders=genders,
        age_range=age_range,
        income_range=income_range,
        spending_range=spending_range,
        query=query
    )

    filtered = sort_customer_records(
        filtered,
        sort_by=sort_by,
        ascending=ascending
    )

    summary = get_segment_filter_summary(
        named,
        filtered
    )

    return {
        "status": "success",

        "all_customers": named,

        "filtered_customers": filtered,

        "summary": summary,

        "distribution":
            get_filtered_segment_distribution(
                filtered
            ),

        "filter_options":
            get_segment_filter_options(
                segmented_dataset
            ),

        "filtered_csv":
            export_customer_records(filtered),

        "complete_csv":
            export_customer_records(named)
    }
