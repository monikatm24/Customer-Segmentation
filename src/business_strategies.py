
"""Segment-specific marketing strategies."""

import pandas as pd

from src.business_insights import run_business_insights

from src.business_config import (
    validate_behavior_levels,
    RECOMMENDATION_METHOD,
    BUSINESS_DISCLAIMER
)

from src.prediction_explanation import (
    get_segment_recommendations
)


class BusinessStrategyError(ValueError):
    """Raised when marketing strategies cannot be generated."""


CAMPAIGN_RULES = {

    ("Low", "Low"): {
        "focus": "Customer Engagement",
        "campaign": "Affordable Essentials",
        "channel": "Opt-in promotional messages",
        "offer": "Budget-friendly product bundles",
        "kpi": "Offer redemption rate"
    },

    ("Low", "Moderate"): {
        "focus": "Customer Retention",
        "campaign": "Smart Savings",
        "channel": "Opt-in email campaigns",
        "offer": "Value-based loyalty rewards",
        "kpi": "Repeat purchase rate"
    },

    ("Low", "High"): {
        "focus": "Customer Retention",
        "campaign": "Reward Active Shoppers",
        "channel": "Loyalty program",
        "offer": "Affordable rewards and discounts",
        "kpi": "Repeat purchase rate"
    },

    ("Moderate", "Low"): {
        "focus": "Customer Engagement",
        "campaign": "Discover More",
        "channel": "Product discovery campaigns",
        "offer": "Trial offers and introductory discounts",
        "kpi": "Campaign conversion rate"
    },

    ("Moderate", "Moderate"): {
        "focus": "Personalization",
        "campaign": "Everyday Favorites",
        "channel": "Personalized email campaigns",
        "offer": "Relevant product bundles",
        "kpi": "Campaign conversion rate"
    },

    ("Moderate", "High"): {
        "focus": "Customer Retention",
        "campaign": "Loyal Shopper Rewards",
        "channel": "Loyalty program",
        "offer": "Reward points and member benefits",
        "kpi": "Loyalty participation rate"
    },

    ("High", "Low"): {
        "focus": "Customer Value Development",
        "campaign": "Discover Premium Value",
        "channel": "Product showcase campaigns",
        "offer": "Premium product demonstrations",
        "kpi": "Campaign conversion rate"
    },

    ("High", "Moderate"): {
        "focus": "Personalization",
        "campaign": "Curated Experiences",
        "channel": "Opt-in personalized campaigns",
        "offer": "Curated product recommendations",
        "kpi": "Recommendation conversion rate"
    },

    ("High", "High"): {
        "focus": "Customer Retention",
        "campaign": "Premium Customer Experience",
        "channel": "Premium loyalty program",
        "offer": "Exclusive member benefits",
        "kpi": "Repeat purchase rate"
    }
}


KPI_DEFINITIONS = {

    "Offer redemption rate": (
        "Redeemed offers / distributed offers × 100"
    ),

    "Repeat purchase rate": (
        "Customers making repeat purchases / "
        "customers observed during the period × 100"
    ),

    "Campaign conversion rate": (
        "Customers completing the target action / "
        "customers reached by the campaign × 100"
    ),

    "Loyalty participation rate": (
        "Participating customers / "
        "eligible customers × 100"
    ),

    "Recommendation conversion rate": (
        "Customers purchasing recommended products / "
        "customers receiving recommendations × 100"
    )
}


STRATEGY_DISCLAIMER = (
    "Campaigns, channels and offers are suggested "
    "strategies, not proven customer preferences. "
    "KPI measurement requires additional campaign "
    "or transaction data."
)


def get_campaign_strategy(income_level, spending_level):
    """Return a strategy for a segment behavior profile."""

    try:

        validate_behavior_levels(
            income_level,
            spending_level
        )

    except ValueError as error:

        raise BusinessStrategyError(
            str(error)
        ) from error

    campaign = CAMPAIGN_RULES[
        (income_level, spending_level)
    ].copy()

    recommendation = get_segment_recommendations(
        income_level,
        spending_level
    )

    return {

        **campaign,

        "objective": recommendation["objective"],

        "strategies": list(
            recommendation["strategies"]
        ),

        "basis": recommendation["basis"],

        "kpi_formula": KPI_DEFINITIONS[
            campaign["kpi"]
        ],

        "measurement_status": "Not measured",

        "disclaimer": STRATEGY_DISCLAIMER
    }


def build_segment_strategies(segment_insights):
    """Generate marketing strategies for every segment."""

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

        raise BusinessStrategyError(
            "Segment insights must be a non-empty DataFrame."
        )

    missing = required_columns.difference(
        segment_insights.columns
    )

    if missing:

        raise BusinessStrategyError(
            f"Missing columns: {sorted(missing)}"
        )

    records = []

    for _, segment in segment_insights.iterrows():

        strategy = get_campaign_strategy(
            segment["Income Level"],
            segment["Spending Level"]
        )

        records.append({

            "cluster_id": int(segment["Cluster"]),

            "segment_name": segment["Segment Name"],

            "customers": int(segment["Customers"]),

            "percentage": float(segment["Percentage"]),

            "income_level": segment["Income Level"],

            "spending_level": segment["Spending Level"],

            "color": segment["Color"],

            **strategy
        })

    return records


def build_strategy_table(strategies):
    """Create a display-ready marketing strategy table."""

    records = []

    for strategy in strategies:

        records.append({

            "Cluster": strategy["cluster_id"],

            "Segment Name": strategy["segment_name"],

            "Customers": strategy["customers"],

            "Percentage": strategy["percentage"],

            "Marketing Focus": strategy["focus"],

            "Suggested Campaign": strategy["campaign"],

            "Suggested Channel": strategy["channel"],

            "Suggested Offer": strategy["offer"],

            "Suggested KPI": strategy["kpi"],

            "Measurement Status": (
                strategy["measurement_status"]
            )
        })

    return pd.DataFrame(records)


def build_strategy_summary(strategies):
    """Summarize suggested marketing objectives."""

    table = build_strategy_table(strategies)

    summary = table.groupby(
        "Marketing Focus",
        as_index=False
    ).agg(

        Segments=("Cluster", "count"),

        Customers=("Customers", "sum")
    )

    total = summary["Customers"].sum()

    summary["Percentage"] = (
        summary["Customers"] / total * 100
    ).round(2)

    return summary.sort_values(
        ["Customers", "Marketing Focus"],
        ascending=[False, True]
    ).reset_index(drop=True)


def run_business_strategies(segmented_dataset):
    """Execute the complete marketing strategy workflow."""

    insights = run_business_insights(
        segmented_dataset
    )

    strategies = build_segment_strategies(
        insights["segment_insights"]
    )

    return {

        "status": "success",

        "insights": insights,

        "strategies": strategies,

        "strategy_table": build_strategy_table(
            strategies
        ),

        "strategy_summary": build_strategy_summary(
            strategies
        ),

        "total_strategies": len(strategies),

        "recommendation_method": RECOMMENDATION_METHOD,

        "strategy_disclaimer": STRATEGY_DISCLAIMER,

        "disclaimer": BUSINESS_DISCLAIMER
    }
