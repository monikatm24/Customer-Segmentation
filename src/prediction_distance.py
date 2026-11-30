
"""Centroid distance analysis for customer prediction."""

import numpy as np
import pandas as pd

from src.prediction_engine import run_customer_prediction
from src.segment_naming import run_segment_naming
from src.segmentation_config import get_cluster_color


class PredictionDistanceError(ValueError):
    """Raised when centroid distance analysis fails."""


def calculate_centroid_distances(
    scaled_matrix,
    model
):
    """Calculate Euclidean distances using fitted K-Means."""

    if not isinstance(scaled_matrix, pd.DataFrame):
        raise PredictionDistanceError(
            "A scaled feature DataFrame is required."
        )

    if scaled_matrix.shape[0] != 1:
        raise PredictionDistanceError(
            "Exactly one customer is required."
        )

    if not hasattr(model, "cluster_centers_"):
        raise PredictionDistanceError(
            "A fitted K-Means model is required."
        )

    if scaled_matrix.shape[1] != model.n_features_in_:
        raise PredictionDistanceError(
            "Customer features do not match the model."
        )

    if not np.isfinite(
        scaled_matrix.to_numpy(dtype=float)
    ).all():
        raise PredictionDistanceError(
            "Customer features must be finite."
        )

    distances = np.asarray(
        model.transform(scaled_matrix)[0],
        dtype=float
    )

    if (
        len(distances) != model.n_clusters
        or not np.isfinite(distances).all()
        or (distances < 0).any()
    ):
        raise PredictionDistanceError(
            "Invalid centroid distances."
        )

    return distances


def build_distance_table(
    distances,
    segment_mapping,
    predicted_cluster
):
    """Rank clusters by distance from the customer."""

    distances = np.asarray(distances, dtype=float)

    if (
        distances.ndim != 1
        or len(distances) < 2
        or not np.isfinite(distances).all()
        or (distances < 0).any()
    ):
        raise PredictionDistanceError(
            "At least two valid distances are required."
        )

    cluster_ids = set(range(len(distances)))

    if set(segment_mapping) != cluster_ids:
        raise PredictionDistanceError(
            "Segment mapping does not match clusters."
        )

    if predicted_cluster not in cluster_ids:
        raise PredictionDistanceError(
            "Invalid predicted cluster."
        )

    minimum = float(distances.min())

    if not np.isclose(
        distances[predicted_cluster],
        minimum,
        rtol=1e-9,
        atol=1e-10
    ):
        raise PredictionDistanceError(
            "Predicted cluster is not a nearest centroid."
        )

    records = []

    for cluster_id, distance in enumerate(distances):

        records.append({
            "Cluster": cluster_id,
            "Segment Name": segment_mapping[cluster_id],
            "Distance": float(distance),
            "Distance Difference": max(
                0.0, float(distance) - minimum
            ),
            "Is Predicted": cluster_id == predicted_cluster,
            "Color": get_cluster_color(cluster_id)
        })

    table = pd.DataFrame(records)

    table = table.sort_values(
        ["Is Predicted", "Distance", "Cluster"],
        ascending=[False, True, True]
    ).reset_index(drop=True)

    table.insert(
        0,
        "Rank",
        range(1, len(table) + 1)
    )

    return table


def get_distance_summary(distance_table):
    """Compare the predicted and alternative segments."""

    if len(distance_table) < 2:
        raise PredictionDistanceError(
            "At least two clusters are required."
        )

    nearest = distance_table.iloc[0]

    alternative = distance_table.iloc[1]

    nearest_distance = float(nearest["Distance"])

    alternative_distance = float(
        alternative["Distance"]
    )

    distance_gap = max(
        0.0,
        alternative_distance - nearest_distance
    )

    # Relative separation, not prediction probability.
    relative_gap = (
        distance_gap / alternative_distance
        if alternative_distance > 0
        else 0.0
    )

    is_tie = bool(np.isclose(
        nearest_distance,
        alternative_distance,
        rtol=1e-9,
        atol=1e-10
    ))

    return {
        "nearest_cluster": int(nearest["Cluster"]),

        "nearest_segment": nearest["Segment Name"],

        "nearest_distance": nearest_distance,

        "alternative_cluster": int(
            alternative["Cluster"]
        ),

        "alternative_segment":
            alternative["Segment Name"],

        "alternative_distance": alternative_distance,

        "distance_gap": distance_gap,

        "relative_distance_gap": relative_gap,

        "equidistant_centroids": is_tie,

        "total_clusters": len(distance_table)
    }


def build_feature_distance_table(
    scaled_matrix,
    scaled_centroid
):
    """Show each feature's contribution to distance."""

    features = scaled_matrix.columns.tolist()

    if set(features) != set(scaled_centroid):
        raise PredictionDistanceError(
            "Centroid features do not match customer features."
        )

    customer_values = scaled_matrix.iloc[0].to_numpy(
        dtype=float
    )

    centroid_values = np.array([
        scaled_centroid[feature]
        for feature in features
    ], dtype=float)

    differences = customer_values - centroid_values

    squared_differences = differences ** 2

    total = float(squared_differences.sum())

    contributions = (
        squared_differences / total * 100
        if total > 0
        else np.zeros(len(features))
    )

    return pd.DataFrame({
        "Feature": features,
        "Scaled Customer Value": customer_values,
        "Scaled Centroid Value": centroid_values,
        "Difference": differences,
        "Squared Difference": squared_differences,
        "Contribution (%)": contributions
    })


def run_centroid_distance_analysis(
    customer_data,
    training_result,
    training_df=None
):
    """Run prediction and complete distance analysis."""

    prediction = run_customer_prediction(
        customer_data,
        training_result,
        training_df
    )

    model = training_result[
        "pipeline"
    ].named_steps["kmeans"]

    distances = calculate_centroid_distances(
        prediction["scaled_matrix"],
        model
    )

    naming = run_segment_naming(
        training_result["segmented_dataset"]
    )

    distance_table = build_distance_table(
        distances,
        naming["segment_mapping"],
        prediction["cluster_id"]
    )

    summary = get_distance_summary(distance_table)

    feature_distances = build_feature_distance_table(
        prediction["scaled_matrix"],
        prediction["scaled_centroid"]
    )

    return {
        "status": "success",

        "prediction": prediction,

        "distance_table": distance_table,

        "summary": summary,

        "feature_distances": feature_distances,

        "distance_metric": "Euclidean Distance",

        "distance_space": "Standardized feature space",

        "disclaimer": (
            "Centroid distances describe geometric "
            "similarity. Distance gaps and feature "
            "contributions are not classification "
            "probabilities or confidence scores."
        )
    }
