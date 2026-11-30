
"""Data-driven customer and segment business insights."""

import numpy as np
import pandas as pd

from src.segment_naming import run_segment_naming

from src.segment_profiling import (
    validate_profiling_dataset
)

from src.segmentation_config import (
    AGE_COLUMN,
    INCOME_COLUMN,
    SPENDING_COLUMN,
    GENDER_COLUMN,
    CLUSTER_COLUMN,
    SEGMENT_NAME_COLUMN
)

from src.business_config import (
    ANALYSIS_METHOD,
    BUSINESS_DISCLAIMER,
    BUSINESS_LIMITATIONS,
    DISPLAY_DECIMAL_PLACES
)


class BusinessInsightsError(ValueError):
    """Raised when customer insights cannot be generated."""


def validate_business_dataset(dataset):
    """Validate customer data before business analysis."""

    try:

        validate_profiling_dataset(dataset)

    except (ValueError, TypeError, KeyError) as error:

        raise BusinessInsightsError(str(error)) from error

    return True


def round_value(value):
    """Round numerical values for presentation."""

    return round(
        float(value),
        DISPLAY_DECIMAL_PLACES
    )


def get_business_overview(dataset):
    """Calculate overall customer business metrics."""

    validate_business_dataset(dataset)

    return {
        "total_customers": int(len(dataset)),

        "total_segments": int(
            dataset[CLUSTER_COLUMN].nunique()
        ),

        "average_age": round_value(
            dataset[AGE_COLUMN].mean()
        ),

        "average_income": round_value(
            dataset[INCOME_COLUMN].mean()
        ),

        "average_spending": round_value(
            dataset[SPENDING_COLUMN].mean()
        ),

        "median_income": round_value(
            dataset[INCOME_COLUMN].median()
        ),

        "median_spending": round_value(
            dataset[SPENDING_COLUMN].median()
        )
    }


def build_segment_insights(dataset):
    """Calculate segment-level customer characteristics."""

    validate_business_dataset(dataset)

    naming = run_segment_naming(dataset)

    segments = naming["segments"]

    overall_income = dataset[INCOME_COLUMN].mean()

    overall_spending = dataset[SPENDING_COLUMN].mean()

    overall_age = dataset[AGE_COLUMN].mean()

    records = []

    for _, segment in segments.iterrows():

        cluster_id = int(segment[CLUSTER_COLUMN])

        customers = dataset[
            dataset[CLUSTER_COLUMN] == cluster_id
        ]

        average_age = customers[AGE_COLUMN].mean()

        average_income = customers[INCOME_COLUMN].mean()

        average_spending = customers[
            SPENDING_COLUMN
        ].mean()

        gender_counts = customers[
            GENDER_COLUMN
        ].value_counts()

        dominant_genders = sorted(
            gender_counts[
                gender_counts == gender_counts.max()
            ].index.tolist()
        )

        records.append({

            "Cluster": cluster_id,

            "Segment Name": segment[SEGMENT_NAME_COLUMN],

            "Customers": int(len(customers)),

            "Percentage": round_value(
                len(customers) / len(dataset) * 100
            ),

            "Average Age": round_value(average_age),

            "Average Income (k$)": round_value(
                average_income
            ),

            "Average Spending Score": round_value(
                average_spending
            ),

            "Age Difference": round_value(
                average_age - overall_age
            ),

            "Income Difference": round_value(
                average_income - overall_income
            ),

            "Spending Difference": round_value(
                average_spending - overall_spending
            ),

            "Income Level": segment["Income Level"],

            "Spending Level": segment["Spending Level"],

            "Dominant Gender": ", ".join(
                dominant_genders
            ),

            "Dominant Gender Share": round_value(
                gender_counts.max() / len(customers) * 100
            ),

            "Description": segment["Description"],

            "Color": segment["Color"]
        })

    return pd.DataFrame(records).sort_values(
        "Cluster"
    ).reset_index(drop=True)


def build_segment_rankings(insights):
    """Identify leading segments using observed metrics."""

    metrics = {
        "largest_segment": "Customers",

        "highest_income_segment": "Average Income (k$)",

        "highest_spending_segment": "Average Spending Score",

        "youngest_segment": "Average Age",

        "oldest_segment": "Average Age"
    }

    rankings = {}

    for key, column in metrics.items():

        if key == "youngest_segment":

            value = insights[column].min()

        else:

            value = insights[column].max()

        matching = insights[
            np.isclose(
                insights[column],
                value,
                rtol=0,
                atol=1e-9
            )
        ]

        rankings[key] = {

            "segment_names": matching[
                SEGMENT_NAME_COLUMN
            ].tolist(),

            "cluster_ids": matching[
                CLUSTER_COLUMN
            ].astype(int).tolist(),

            "value": round_value(value),

            "metric": column,

            "is_tied": bool(len(matching) > 1)
        }

    return rankings


def describe_difference(value, metric, unit=""):
    """Describe differences from the overall average."""

    value = round_value(value)

    if value == 0:

        return (
            f"{metric} is approximately equal "
            "to the overall customer average."
        )

    direction = "above" if value > 0 else "below"

    suffix = f" {unit}" if unit else ""

    return (
        f"{metric} is {abs(value):.2f}{suffix} "
        f"{direction} the overall customer average."
    )


def build_customer_observations(insights):
    """Generate factual observations for every segment."""

    observations = []

    for _, row in insights.iterrows():

        findings = [

            (
                f"This segment contains "
                f"{row['Customers']} customers, "
                f"representing {row['Percentage']:.2f}% "
                "of the dataset."
            ),

            describe_difference(
                row["Income Difference"],
                "Average annual income",
                "k$"
            ),

            describe_difference(
                row["Spending Difference"],
                "Average spending score",
                "points"
            ),

            describe_difference(
                row["Age Difference"],
                "Average age",
                "years"
            )
        ]

        observations.append({

            "cluster_id": int(row["Cluster"]),

            "segment_name": row["Segment Name"],

            "income_level": row["Income Level"],

            "spending_level": row["Spending Level"],

            "observations": findings,

            "type": "Observed customer characteristics"
        })

    return observations


def build_business_highlights(rankings):
    """Summarize important dataset-level findings."""

    definitions = {

        "largest_segment": (
            "Largest customer segment",
            "customers"
        ),

        "highest_income_segment": (
            "Highest average annual income",
            "k$"
        ),

        "highest_spending_segment": (
            "Highest average spending score",
            "points"
        ),

        "youngest_segment": (
            "Lowest average age",
            "years"
        ),

        "oldest_segment": (
            "Highest average age",
            "years"
        )
    }

    highlights = []

    for key, (title, unit) in definitions.items():

        ranking = rankings[key]

        highlights.append({

            "title": title,

            "segments": ranking["segment_names"],

            "value": ranking["value"],

            "unit": unit,

            "is_tied": ranking["is_tied"]
        })

    return highlights


def run_business_insights(segmented_dataset):
    """Execute the complete customer insights workflow."""

    validate_business_dataset(segmented_dataset)

    overview = get_business_overview(
        segmented_dataset
    )

    insights = build_segment_insights(
        segmented_dataset
    )

    rankings = build_segment_rankings(insights)

    observations = build_customer_observations(
        insights
    )

    highlights = build_business_highlights(
        rankings
    )

    return {

        "status": "success",

        "overview": overview,

        "segment_insights": insights,

        "rankings": rankings,

        "observations": observations,

        "highlights": highlights,

        "analysis_method": ANALYSIS_METHOD,

        "limitations": list(BUSINESS_LIMITATIONS),

        "disclaimer": BUSINESS_DISCLAIMER
    }
