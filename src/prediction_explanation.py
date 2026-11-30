
"""Customer prediction explanations and recommendations."""

import pandas as pd

from src.prediction_distance import (
    run_centroid_distance_analysis
)


class PredictionExplanationError(ValueError):
    """Raised when prediction explanation fails."""


SEGMENT_RECOMMENDATIONS = {
    ("Low", "Low"): {
        "objective": "Encourage affordable purchases",
        "strategies": [
            "Offer budget-friendly products.",
            "Introduce value-based promotional offers.",
            "Provide accessible loyalty rewards."
        ]
    },
    ("Low", "Moderate"): {
        "objective": "Support consistent engagement",
        "strategies": [
            "Offer affordable product bundles.",
            "Introduce purchase-based loyalty rewards.",
            "Test personalized value offers."
        ]
    },
    ("Low", "High"): {
        "objective": "Maintain engagement responsibly",
        "strategies": [
            "Offer transparent discounts.",
            "Promote affordable product alternatives.",
            "Avoid pressure-based upselling."
        ]
    },
    ("Moderate", "Low"): {
        "objective": "Encourage customer engagement",
        "strategies": [
            "Introduce relevant product offers.",
            "Test introductory discounts.",
            "Highlight product quality and value."
        ]
    },
    ("Moderate", "Moderate"): {
        "objective": "Strengthen customer engagement",
        "strategies": [
            "Introduce personalized recommendations.",
            "Offer relevant product bundles.",
            "Develop loyalty reward programs."
        ]
    },
    ("Moderate", "High"): {
        "objective": "Maintain customer engagement",
        "strategies": [
            "Provide relevant loyalty benefits.",
            "Introduce new product collections.",
            "Offer personalized shopping experiences."
        ]
    },
    ("High", "Low"): {
        "objective": "Explore customer preferences",
        "strategies": [
            "Test personalized product recommendations.",
            "Highlight product quality and benefits.",
            "Collect feedback about customer preferences."
        ]
    },
    ("High", "Moderate"): {
        "objective": "Develop customer relationships",
        "strategies": [
            "Introduce relevant premium products.",
            "Offer personalized shopping assistance.",
            "Test exclusive membership benefits."
        ]
    },
    ("High", "High"): {
        "objective": "Maintain premium customer engagement",
        "strategies": [
            "Offer premium loyalty benefits.",
            "Provide early access to new collections.",
            "Introduce personalized customer services."
        ]
    }
}


def get_segment_recommendations(
    income_level,
    spending_level
):
    """Return suggested strategies for segment behavior."""

    key = (income_level, spending_level)

    if key not in SEGMENT_RECOMMENDATIONS:
        raise PredictionExplanationError(
            "Unsupported segment behavior levels."
        )

    recommendation = SEGMENT_RECOMMENDATIONS[key]

    return {
        "objective": recommendation["objective"],

        "strategies": recommendation[
            "strategies"
        ].copy(),

        "basis": (
            f"{income_level} relative income and "
            f"{spending_level.lower()} relative spending score."
        ),

        "type": "Rule-based business suggestions",

        "disclaimer": (
            "These strategies are suggestions based on "
            "observed segment characteristics. Their "
            "effectiveness has not been measured."
        )
    }


def build_customer_comparison(prediction):
    """Compare customer values with assigned centroid."""

    records = []

    for feature in prediction["features"]:

        customer_value = float(
            prediction["original_matrix"].iloc[0][feature]
        )

        centroid_value = float(
            prediction["original_centroid"][feature]
        )

        difference = customer_value - centroid_value

        if abs(difference) <= 1e-9:
            relationship = "Approximately equal"

        elif difference > 0:
            relationship = "Above centroid"

        else:
            relationship = "Below centroid"

        records.append({
            "Feature": feature,

            "Customer Value": customer_value,

            "Centroid Value": centroid_value,

            "Difference": difference,

            "Relationship": relationship
        })

    return pd.DataFrame(records)


def explain_feature_distances(feature_distances):
    """Explain contributions to squared centroid distance."""

    total = float(
        feature_distances["Squared Difference"].sum()
    )

    if total <= 1e-12:

        return {
            "largest_contributor": None,

            "contribution_percentage": 0.0,

            "explanation": (
                "The customer is approximately located "
                "at the assigned cluster centroid."
            )
        }

    largest = feature_distances.sort_values(
        "Contribution (%)",
        ascending=False,
        kind="stable"
    ).iloc[0]

    feature = largest["Feature"]

    percentage = float(
        largest["Contribution (%)"]
    )

    return {
        "largest_contributor": feature,

        "contribution_percentage": percentage,

        "explanation": (
            f"{feature} contributes {percentage:.2f}% "
            "of the squared distance from the assigned "
            "centroid. This describes the customer's "
            "deviation from that centroid, not global "
            "feature importance."
        )
    }


def build_prediction_explanation(analysis):
    """Generate a data-driven prediction explanation."""

    prediction = analysis["prediction"]

    summary = analysis["summary"]

    segment = prediction["segment_details"]

    explanation = (
        f"The customer was assigned to "
        f"{prediction['segment_name']} "
        f"(Cluster {prediction['cluster_id']}) "
        f"using {prediction['n_features']} standardized "
        "numerical features. "
        f"The assigned centroid has a Euclidean distance "
        f"of {summary['nearest_distance']:.4f}."
    )

    alternative = (
        f"The nearest alternative segment is "
        f"{summary['alternative_segment']}, "
        f"with a distance of "
        f"{summary['alternative_distance']:.4f}. "
        f"The distance gap is "
        f"{summary['distance_gap']:.4f}."
    )

    if summary["equidistant_centroids"]:

        alternative += (
            " The two nearest centroids are approximately "
            "equidistant, so the assignment should be "
            "interpreted with caution."
        )

    profile = (
        f"The assigned segment contains "
        f"{segment['segment_customers']} existing customers "
        f"({segment['segment_percentage']:.2f}% of the "
        "segmented dataset). "
        f"Its average annual income is "
        f"{segment['average_income']:.2f} k$ "
        f"and its average spending score is "
        f"{segment['average_spending']:.2f}."
    )

    warnings = [
        item["message"]
        for item in prediction["range_warnings"]
    ]

    if prediction["outside_training_range"]:

        warnings.append(
            "Interpret this prediction cautiously because "
            "one or more model inputs are outside the "
            "observed training range."
        )

    if not prediction["range_check_performed"]:

        warnings.append(
            "Training range compatibility was not checked."
        )

    return {
        "assignment_explanation": explanation,

        "alternative_explanation": alternative,

        "segment_profile": profile,

        "feature_explanation": explain_feature_distances(
            analysis["feature_distances"]
        ),

        "used_features": prediction["features"].copy(),

        "warnings": warnings,

        "limitations": [
            "K-Means is an unsupervised learning algorithm.",
            "Centroid distance is not prediction confidence.",
            "Spending score does not represent actual revenue.",
            "Segment names describe relative characteristics.",
            "Business recommendations require real-world testing."
        ]
    }


def run_prediction_explanation(
    customer_data,
    training_result,
    training_df=None
):
    """Run prediction, distance analysis and explanation."""

    analysis = run_centroid_distance_analysis(
        customer_data,
        training_result,
        training_df
    )

    prediction = analysis["prediction"]

    segment = prediction["segment_details"]

    recommendations = get_segment_recommendations(
        segment["income_level"],
        segment["spending_level"]
    )

    return {
        "status": "success",

        "prediction": prediction,

        "distance_analysis": analysis,

        "comparison_table": build_customer_comparison(
            prediction
        ),

        "explanation": build_prediction_explanation(
            analysis
        ),

        "recommendations": recommendations
    }
