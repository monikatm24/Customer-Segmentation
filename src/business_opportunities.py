
"""Business opportunity identification and prioritization."""

import math

import pandas as pd

from src.business_strategies import run_business_strategies

from src.business_config import (
    validate_behavior_levels,
    get_opportunity_weights,
    get_priority_color,
    PRIORITY_THRESHOLDS,
    BUSINESS_DISCLAIMER
)


class BusinessOpportunityError(ValueError):
    """Raised when opportunity analysis fails."""


BEHAVIOR_SCORES = {
    "Low": 0.0,
    "Moderate": 50.0,
    "High": 100.0
}


OPPORTUNITY_RULES = {

    ("Low", "Low"): (
        "Value-Based Opportunity",
        "Test affordable bundles and value-focused offers."
    ),

    ("Low", "Moderate"): (
        "Retention Opportunity",
        "Test affordable loyalty benefits."
    ),

    ("Low", "High"): (
        "Retention Opportunity",
        "Encourage sustainable engagement through "
        "affordable rewards."
    ),

    ("Moderate", "Low"): (
        "Engagement Opportunity",
        "Test product discovery and introductory offers."
    ),

    ("Moderate", "Moderate"): (
        "Personalization Opportunity",
        "Test relevant product recommendations."
    ),

    ("Moderate", "High"): (
        "Retention Opportunity",
        "Evaluate loyalty rewards and member benefits."
    ),

    ("High", "Low"): (
        "Engagement Opportunity",
        "Test premium product discovery campaigns."
    ),

    ("High", "Moderate"): (
        "Personalization Opportunity",
        "Evaluate curated products and services."
    ),

    ("High", "High"): (
        "Premium Service Opportunity",
        "Test premium services and exclusive benefits."
    )
}


OPPORTUNITY_DISCLAIMER = (
    "Opportunity scores are rule-based prioritization "
    "indicators, not probabilities, expected revenue, "
    "profit estimates or measured business performance."
)


def get_opportunity_rule(income_level, spending_level):
    """Identify a suggested opportunity."""

    try:
        validate_behavior_levels(
            income_level,
            spending_level
        )

    except ValueError as error:

        raise BusinessOpportunityError(
            str(error)
        ) from error

    opportunity, action = OPPORTUNITY_RULES[
        (income_level, spending_level)
    ]

    return {
        "opportunity": opportunity,
        "suggested_action": action
    }


def validate_score(value):
    """Validate a numerical score between 0 and 100."""

    if isinstance(value, bool):

        raise BusinessOpportunityError(
            "Boolean scores are not supported."
        )

    try:
        value = float(value)

    except (TypeError, ValueError) as error:

        raise BusinessOpportunityError(
            "Score must be numerical."
        ) from error

    if not math.isfinite(value) or not 0 <= value <= 100:

        raise BusinessOpportunityError(
            "Score must be between 0 and 100."
        )

    return value


def calculate_opportunity_score(
    segment_share,
    income_level,
    spending_level
):
    """Calculate a weighted heuristic opportunity score."""

    segment_share = validate_score(segment_share)

    get_opportunity_rule(
        income_level,
        spending_level
    )

    weights = get_opportunity_weights()

    components = {

        "segment_share": (
            segment_share * weights["segment_share"]
        ),

        "relative_income": (
            BEHAVIOR_SCORES[income_level]
            * weights["relative_income"]
        ),

        "relative_spending": (
            BEHAVIOR_SCORES[spending_level]
            * weights["relative_spending"]
        )
    }

    score = sum(components.values())

    return {

        "score": round(score, 2),

        "components": {
            key: round(value, 2)
            for key, value in components.items()
        },

        "weights": weights
    }


def classify_priority(score):
    """Classify opportunity priority."""

    score = validate_score(score)

    if score >= PRIORITY_THRESHOLDS["high"]:
        return "High"

    if score >= PRIORITY_THRESHOLDS["medium"]:
        return "Medium"

    return "Low"


def build_opportunity_table(segment_insights):
    """Generate ranked opportunities for all segments."""

    required_columns = {

        "Cluster",
        "Segment Name",
        "Customers",
        "Percentage",
        "Income Level",
        "Spending Level",
        "Color"
    }

    if (
        not isinstance(segment_insights, pd.DataFrame)
        or segment_insights.empty
    ):

        raise BusinessOpportunityError(
            "Segment insights must be a non-empty DataFrame."
        )

    missing = required_columns.difference(
        segment_insights.columns
    )

    if missing:

        raise BusinessOpportunityError(
            f"Missing columns: {sorted(missing)}"
        )

    if segment_insights["Cluster"].duplicated().any():

        raise BusinessOpportunityError(
            "Duplicate cluster identifiers."
        )

    records = []

    for _, segment in segment_insights.iterrows():

        income = segment["Income Level"]

        spending = segment["Spending Level"]

        rule = get_opportunity_rule(income, spending)

        scoring = calculate_opportunity_score(
            segment["Percentage"],
            income,
            spending
        )

        score = scoring["score"]

        priority = classify_priority(score)

        records.append({

            "Cluster": int(segment["Cluster"]),

            "Segment Name": segment["Segment Name"],

            "Customers": int(segment["Customers"]),

            "Percentage": float(segment["Percentage"]),

            "Income Level": income,

            "Spending Level": spending,

            "Opportunity": rule["opportunity"],

            "Suggested Action": rule["suggested_action"],

            "Opportunity Score": score,

            "Priority": priority,

            "Share Contribution": scoring[
                "components"
            ]["segment_share"],

            "Income Contribution": scoring[
                "components"
            ]["relative_income"],

            "Spending Contribution": scoring[
                "components"
            ]["relative_spending"],

            "Segment Color": segment["Color"],

            "Priority Color": get_priority_color(
                priority
            )
        })

    table = pd.DataFrame(records).sort_values(
        ["Opportunity Score", "Cluster"],
        ascending=[False, True]
    ).reset_index(drop=True)

    table.insert(
        0,
        "Rank",
        table["Opportunity Score"].rank(
            method="dense",
            ascending=False
        ).astype(int)
    )

    return table


def build_priority_summary(table):
    """Summarize customer coverage by priority."""

    summary = table.groupby(
        "Priority",
        as_index=False
    ).agg(

        Segments=("Cluster", "count"),

        Customers=("Customers", "sum")
    )

    summary = summary.set_index(
        "Priority"
    ).reindex(
        ["High", "Medium", "Low"],
        fill_value=0
    ).reset_index()

    total = summary["Customers"].sum()

    summary["Percentage"] = (
        summary["Customers"] / total * 100
    ).round(2)

    summary["Color"] = summary[
        "Priority"
    ].map(get_priority_color)

    return summary


def get_opportunity_summary(table):
    """Return overall opportunity metrics."""

    top_score = float(
        table["Opportunity Score"].max()
    )

    top_segments = table.loc[
        table["Opportunity Score"] == top_score,
        "Segment Name"
    ].tolist()

    return {

        "total_opportunities": int(len(table)),

        "high_priority": int(
            (table["Priority"] == "High").sum()
        ),

        "medium_priority": int(
            (table["Priority"] == "Medium").sum()
        ),

        "low_priority": int(
            (table["Priority"] == "Low").sum()
        ),

        "highest_score": top_score,

        "top_segments": top_segments,

        "average_score": round(
            float(table["Opportunity Score"].mean()),
            2
        )
    }


def run_business_opportunities(segmented_dataset):
    """Execute the complete opportunity workflow."""

    strategies = run_business_strategies(
        segmented_dataset
    )

    table = build_opportunity_table(
        strategies["insights"]["segment_insights"]
    )

    return {

        "status": "success",

        "strategy_results": strategies,

        "opportunity_table": table,

        "priority_summary": build_priority_summary(
            table
        ),

        "summary": get_opportunity_summary(table),

        "weights": get_opportunity_weights(),

        "thresholds": PRIORITY_THRESHOLDS.copy(),

        "behavior_scores": BEHAVIOR_SCORES.copy(),

        "scoring_method": "Weighted heuristic scoring",

        "opportunity_disclaimer": OPPORTUNITY_DISCLAIMER,

        "disclaimer": BUSINESS_DISCLAIMER
    }
