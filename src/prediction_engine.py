
"""Customer prediction using a fitted K-Means pipeline."""

import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline

from src.filters import get_dataset_signature

from src.prediction_config import (
    validate_prediction_features,
    PREDICTION_DISCLAIMER
)

from src.prediction_input import run_prediction_input

from src.model_persistence import (
    validate_fitted_pipeline
)

from src.segment_naming import run_segment_naming

from src.segmentation_config import (
    CLUSTER_COLUMN,
    get_cluster_color
)


class PredictionEngineError(ValueError):
    """Raised when customer prediction fails."""


# 1. Validate trained model

def validate_prediction_model(training_result):

    if not isinstance(training_result, dict):

        raise PredictionEngineError(
            "A trained model result is required."
        )

    if training_result.get("status") != "success":

        raise PredictionEngineError(
            "No successfully trained model is available."
        )

    required_keys = [
        "pipeline",
        "features",
        "segmented_dataset"
    ]

    missing = [
        key for key in required_keys
        if key not in training_result
    ]

    if missing:

        raise PredictionEngineError(
            "Missing model components: "
            + ", ".join(missing)
        )

    pipeline = training_result["pipeline"]

    if not isinstance(pipeline, Pipeline):

        raise PredictionEngineError(
            "A fitted sklearn pipeline is required."
        )

    try:

        features = validate_prediction_features(
            training_result["features"]
        )

        validate_fitted_pipeline(
            pipeline,
            features
        )

    except Exception as error:

        raise PredictionEngineError(
            f"Invalid trained model: {error}"
        ) from error

    segmented = training_result["segmented_dataset"]

    if (
        not isinstance(segmented, pd.DataFrame)
        or segmented.empty
    ):

        raise PredictionEngineError(
            "Segmented customer records are unavailable."
        )

    if CLUSTER_COLUMN not in segmented.columns:

        raise PredictionEngineError(
            "Customer cluster assignments are missing."
        )

    model = pipeline.named_steps["kmeans"]

    expected_clusters = set(
        range(model.n_clusters)
    )

    actual_clusters = set(
        segmented[CLUSTER_COLUMN].unique()
    )

    if actual_clusters != expected_clusters:

        raise PredictionEngineError(
            "Customer segments do not match the model."
        )

    if (
        len(segmented) != len(model.labels_)
        or not np.array_equal(
            segmented[CLUSTER_COLUMN].to_numpy(),
            model.labels_
        )
    ):

        raise PredictionEngineError(
            "Stored cluster assignments do not match "
            "the fitted model."
        )

    return True


# 2. Validate active dataset compatibility

def validate_prediction_dataset(
    training_result,
    training_df
):

    if (
        not isinstance(training_df, pd.DataFrame)
        or training_df.empty
    ):

        raise PredictionEngineError(
            "A valid training dataset is required."
        )

    metadata = training_result.get("metadata", {})

    expected_signature = metadata.get(
        "dataset_signature"
    )

    if not expected_signature:

        raise PredictionEngineError(
            "Model dataset signature is unavailable."
        )

    if get_dataset_signature(
        training_df
    ) != expected_signature:

        raise PredictionEngineError(
            "The active dataset does not match the "
            "trained model. Retrain the model first."
        )

    return True


# 3. Retrieve predicted segment information

def get_predicted_segment_details(
    segmented_dataset,
    cluster_id
):

    naming_result = run_segment_naming(
        segmented_dataset
    )

    segments = naming_result["segments"]

    selected = segments.loc[
        segments[CLUSTER_COLUMN] == cluster_id
    ]

    if selected.empty:

        raise PredictionEngineError(
            f"No segment found for cluster {cluster_id}."
        )

    details = selected.iloc[0].to_dict()

    return {
        "cluster_id": int(cluster_id),

        "segment_name": details["Segment Name"],

        "base_segment_name":
            details["Base Segment Name"],

        "description": details["Description"],

        "income_level": details["Income Level"],

        "spending_level": details["Spending Level"],

        "segment_customers": int(
            details["Customers"]
        ),

        "segment_percentage": float(
            details["Percentage"]
        ),

        "average_income": float(
            details["Average Income (k$)"]
        ),

        "average_spending": float(
            details["Average Spending Score"]
        ),

        "color": get_cluster_color(cluster_id)
    }


# 4. Predict customer cluster

def predict_customer_cluster(
    pipeline,
    original_matrix
):

    try:

        predictions = pipeline.predict(
            original_matrix
        )

    except Exception as error:

        raise PredictionEngineError(
            f"Customer prediction failed: {error}"
        ) from error

    if len(predictions) != 1:

        raise PredictionEngineError(
            "Exactly one customer prediction is expected."
        )

    cluster_id = int(predictions[0])

    model = pipeline.named_steps["kmeans"]

    if not 0 <= cluster_id < model.n_clusters:

        raise PredictionEngineError(
            "The predicted cluster ID is invalid."
        )

    return cluster_id


# 5. Complete customer prediction pipeline

def run_customer_prediction(
    customer_data,
    training_result,
    training_df=None
):

    validate_prediction_model(training_result)

    if training_df is not None:

        validate_prediction_dataset(
            training_result,
            training_df
        )

    pipeline = training_result["pipeline"]

    features = list(training_result["features"])

    scaler = pipeline.named_steps["scaler"]

    model = pipeline.named_steps["kmeans"]

    prepared = run_prediction_input(
        customer_data,
        scaler,
        features=features,
        training_df=training_df
    )

    cluster_id = predict_customer_cluster(
        pipeline,
        prepared["original_matrix"]
    )

    segment = get_predicted_segment_details(
        training_result["segmented_dataset"],
        cluster_id
    )

    scaled_centroid = model.cluster_centers_[
        cluster_id
    ].copy()

    centroid_matrix = pd.DataFrame(
        [scaled_centroid],
        columns=features
    )

    original_centroid = np.asarray(
        scaler.inverse_transform(
            centroid_matrix
        )
    )[0]

    return {
        "status": "success",

        "customer_data": prepared["customer_data"],

        "features": features,

        "n_features": len(features),

        "n_clusters": int(model.n_clusters),

        "cluster_id": cluster_id,

        "segment_name": segment["segment_name"],

        "segment_details": segment,

        "original_matrix":
            prepared["original_matrix"],

        "scaled_matrix":
            prepared["scaled_matrix"],

        "scaled_centroid": {
            feature: float(value)
            for feature, value in zip(
                features, scaled_centroid
            )
        },

        "original_centroid": {
            feature: float(value)
            for feature, value in zip(
                features, original_centroid
            )
        },

        "range_warnings":
            prepared["range_warnings"],

        "outside_training_range":
            prepared["outside_training_range"],

        "range_check_performed":
            prepared["range_check_performed"],

        "prediction_method": "Nearest Centroid",

        "disclaimer": PREDICTION_DISCLAIMER
    }
