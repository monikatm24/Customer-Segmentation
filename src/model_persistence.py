
"""
Model persistence module for SegmentIQ.

Phase 5 - Step 5.8

Responsibilities:
- Package fitted machine learning models.
- Save and load trusted Joblib artifacts.
- Validate model structure and versions.
- Check dataset and feature compatibility.
- Restore customer assignments.
- Provide model file information.
- Support safe model deletion.
"""

from pathlib import Path
from datetime import datetime, timezone
from copy import deepcopy

import os
import sys
import tempfile

import joblib
import numpy as np
import pandas as pd
import sklearn

from sklearn.cluster import KMeans
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted
from sklearn.exceptions import NotFittedError

from src.ml_config import (
    MODEL_PATH,
    MODEL_FORMAT_VERSION,
    SUPPORTED_FEATURES,
    get_kmeans_params
)

from src.filters import get_dataset_signature

from src.ml_preprocessing import (
    MLPreprocessingError,
    prepare_training_features
)

from src.feature_selection import FeatureSelectionError

from src.clustering import (
    assign_customer_clusters,
    get_cluster_summary
)

from src.model_training import (
    evaluate_trained_model,
    build_cluster_quality_table,
    build_evaluation_summary
)


# ========================================
# Configuration
# ========================================

ARTIFACT_TYPE = "SegmentIQ K-Means Model"

REQUIRED_ARTIFACT_KEYS = {
    "artifact_type",
    "format_version",
    "saved_at_utc",
    "library_versions",
    "pipeline",
    "features",
    "metadata",
    "metrics",
    "recommendation",
    "original_centroids",
    "scaled_centroids",
    "cluster_summary",
    "cluster_quality",
    "warnings"
}


# ========================================
# Custom exception
# ========================================

class ModelPersistenceError(Exception):
    """Raised when model persistence fails."""
    pass


# ========================================
# 1. Library version information
# ========================================

def get_library_versions():
    """
    Record the software environment used
    to create the saved model.
    """

    return {
        "python": sys.version.split()[0],
        "scikit_learn": sklearn.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "joblib": joblib.__version__
    }


# ========================================
# 2. Validate fitted pipeline
# ========================================

def validate_fitted_pipeline(
    pipeline,
    features
):
    """
    Ensure the pipeline contains a fitted
    StandardScaler and K-Means model.
    """

    if not isinstance(pipeline, Pipeline):

        raise ModelPersistenceError(
            "A fitted scikit-learn Pipeline "
            "is required."
        )

    if list(pipeline.named_steps) != [
        "scaler",
        "kmeans"
    ]:

        raise ModelPersistenceError(
            "The pipeline must contain "
            "scaler and kmeans steps."
        )

    scaler = pipeline.named_steps["scaler"]

    model = pipeline.named_steps["kmeans"]

    if not isinstance(
        scaler,
        StandardScaler
    ):

        raise ModelPersistenceError(
            "Invalid feature scaler."
        )

    if not isinstance(model, KMeans):

        raise ModelPersistenceError(
            "Invalid clustering model."
        )

    try:

        check_is_fitted(scaler)

        check_is_fitted(model)

    except NotFittedError as error:

        raise ModelPersistenceError(
            "The pipeline has not been fitted."
        ) from error

    if (
        not isinstance(features, (list, tuple))
        or not 2 <= len(features) <= 3
        or len(set(features)) != len(features)
        or not all(
            feature in SUPPORTED_FEATURES
            for feature in features
        )
    ):

        raise ModelPersistenceError(
            "Invalid saved feature configuration."
        )

    expected = list(features)

    scaler_features = list(
        getattr(
            scaler,
            "feature_names_in_",
            []
        )
    )

    model_features = list(
        getattr(
            model,
            "feature_names_in_",
            []
        )
    )

    if (
        scaler_features != expected
        or model_features != expected
    ):

        raise ModelPersistenceError(
            "Saved feature order does not "
            "match the fitted pipeline."
        )

    if (
        scaler.n_features_in_ != len(features)
        or model.n_features_in_ != len(features)
    ):

        raise ModelPersistenceError(
            "Saved feature count is inconsistent."
        )

    centers = np.asarray(
        model.cluster_centers_
    )

    if (
        centers.shape != (
            model.n_clusters,
            len(features)
        )
        or not np.isfinite(centers).all()
    ):

        raise ModelPersistenceError(
            "Invalid fitted cluster centroids."
        )

    if (
        not np.isfinite(scaler.mean_).all()
        or not np.isfinite(scaler.scale_).all()
        or np.any(scaler.scale_ <= 0)
    ):

        raise ModelPersistenceError(
            "Invalid fitted scaling parameters."
        )

    return True


# ========================================
# 3. Validate model artifact
# ========================================

def validate_model_artifact(artifact):
    """
    Validate the structure and internal
    consistency of a trusted model artifact.

    This validation does not make an
    untrusted Joblib file safe to load.
    """

    if (
        not isinstance(artifact, dict)
        or not REQUIRED_ARTIFACT_KEYS.issubset(
            artifact
        )
    ):

        raise ModelPersistenceError(
            "Incomplete or invalid model artifact."
        )

    if artifact["artifact_type"] != ARTIFACT_TYPE:

        raise ModelPersistenceError(
            "Unrecognized model artifact type."
        )

    if (
        artifact["format_version"]
        != MODEL_FORMAT_VERSION
    ):

        raise ModelPersistenceError(
            "Unsupported model format version."
        )

    features = artifact["features"]

    validate_fitted_pipeline(
        artifact["pipeline"],
        features
    )

    metadata = artifact["metadata"]

    metrics = artifact["metrics"]

    recommendation = artifact["recommendation"]

    required_metadata = {
        "selected_k",
        "recommended_k",
        "features",
        "n_samples",
        "n_features",
        "dataset_signature",
        "training_mode",
        "trained_at_utc"
    }

    required_metrics = {
        "inertia",
        "silhouette_score",
        "davies_bouldin_index",
        "calinski_harabasz_score",
        "n_clusters",
        "n_samples",
        "n_features"
    }

    if (
        not isinstance(metadata, dict)
        or not required_metadata.issubset(
            metadata
        )
    ):

        raise ModelPersistenceError(
            "Incomplete model metadata."
        )

    if (
        not isinstance(metrics, dict)
        or not required_metrics.issubset(
            metrics
        )
    ):

        raise ModelPersistenceError(
            "Incomplete model evaluation metrics."
        )

    model = artifact[
        "pipeline"
    ].named_steps["kmeans"]

    scaler = artifact[
        "pipeline"
    ].named_steps["scaler"]

    try:

        get_kmeans_params(
            metadata["selected_k"]
        )

    except ValueError as error:

        raise ModelPersistenceError(
            "Invalid saved cluster count."
        ) from error

    if (
        metadata["selected_k"] != model.n_clusters
        or metrics["n_clusters"] != model.n_clusters
    ):

        raise ModelPersistenceError(
            "Saved cluster counts are inconsistent."
        )

    if (
        list(metadata["features"]) != list(features)
        or metadata["n_features"] != len(features)
        or metrics["n_features"] != len(features)
    ):

        raise ModelPersistenceError(
            "Saved feature metadata is inconsistent."
        )

    if (
        metadata["n_samples"] != len(model.labels_)
        or metrics["n_samples"] != len(model.labels_)
    ):

        raise ModelPersistenceError(
            "Saved customer counts are inconsistent."
        )

    signature = metadata["dataset_signature"]

    if (
        not isinstance(signature, str)
        or len(signature) != 64
        or any(
            char not in "0123456789abcdef"
            for char in signature
        )
    ):

        raise ModelPersistenceError(
            "Invalid dataset signature."
        )

    if metadata["training_mode"] not in (
        "automatic",
        "manual"
    ):

        raise ModelPersistenceError(
            "Invalid saved training mode."
        )

    if (
        not isinstance(recommendation, dict)
        or recommendation.get("recommended_k")
        != metadata["recommended_k"]
    ):

        raise ModelPersistenceError(
            "Saved recommendation is inconsistent."
        )

    if (
        metadata["training_mode"] == "automatic"
        and metadata["selected_k"]
        != metadata["recommended_k"]
    ):

        raise ModelPersistenceError(
            "Automatic training metadata "
            "is inconsistent."
        )

    try:

        values = np.asarray([
            metrics["inertia"],
            metrics["silhouette_score"],
            metrics["davies_bouldin_index"],
            metrics["calinski_harabasz_score"]
        ], dtype=float)

    except (TypeError, ValueError) as error:

        raise ModelPersistenceError(
            "Invalid saved evaluation metrics."
        ) from error

    if (
        not np.isfinite(values).all()
        or values[0] < 0
        or not -1 <= values[1] <= 1
        or values[2] < 0
        or values[3] < 0
    ):

        raise ModelPersistenceError(
            "Saved evaluation metrics are "
            "outside their valid ranges."
        )

    if not np.isclose(
        metrics["inertia"],
        model.inertia_
    ):

        raise ModelPersistenceError(
            "Saved inertia does not match "
            "the fitted model."
        )

    for key in (
        "original_centroids",
        "scaled_centroids"
    ):

        centroids = artifact[key]

        if (
            not isinstance(centroids, pd.DataFrame)
            or list(centroids.columns) != list(features)
            or centroids.shape != (
                model.n_clusters,
                len(features)
            )
            or centroids.index.tolist()
            != list(range(model.n_clusters))
        ):

            raise ModelPersistenceError(
                f"Invalid saved {key}."
            )

    if not np.allclose(

        artifact["scaled_centroids"].to_numpy(),

        model.cluster_centers_
    ):

        raise ModelPersistenceError(
            "Saved scaled centroids do not "
            "match the fitted model."
        )

    expected_original = scaler.inverse_transform(
        artifact["scaled_centroids"]
    )

    if not np.allclose(

        artifact["original_centroids"].to_numpy(),

        expected_original
    ):

        raise ModelPersistenceError(
            "Saved original centroids "
            "are inconsistent."
        )

    for key in (
        "cluster_summary",
        "cluster_quality"
    ):

        table = artifact[key]

        if (
            not isinstance(table, pd.DataFrame)
            or not {"Cluster", "Customers"}.issubset(
                table.columns
            )
            or len(table) != model.n_clusters
            or sorted(table["Cluster"].tolist())
            != list(range(model.n_clusters))
            or table["Customers"].sum()
            != metadata["n_samples"]
        ):

            raise ModelPersistenceError(
                f"Invalid saved {key}."
            )

    versions = artifact["library_versions"]

    if (
        not isinstance(versions, dict)
        or not set(get_library_versions()).issubset(
            versions
        )
        or not all(
            isinstance(value, str)
            for value in versions.values()
        )
    ):

        raise ModelPersistenceError(
            "Invalid saved library versions."
        )

    if not isinstance(
        artifact["warnings"],
        list
    ):

        raise ModelPersistenceError(
            "Invalid saved model warnings."
        )

    return True


# ========================================
# 4. Create model artifact
# ========================================

def create_model_artifact(training_result):
    """
    Package the fitted model and selected
    training results for persistence.
    """

    required = {
        "pipeline",
        "features",
        "metadata",
        "metrics",
        "recommendation",
        "original_centroids",
        "scaled_centroids",
        "cluster_summary",
        "cluster_quality",
        "warnings"
    }

    if (
        not isinstance(training_result, dict)
        or not required.issubset(training_result)
        or training_result.get("status") != "success"
    ):

        raise ModelPersistenceError(
            "A successfully trained model "
            "is required."
        )

    artifact = {

        "artifact_type": ARTIFACT_TYPE,

        "format_version": MODEL_FORMAT_VERSION,

        "saved_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),

        "library_versions": get_library_versions()
    }

    for key in required:

        artifact[key] = deepcopy(
            training_result[key]
        )

    validate_model_artifact(artifact)

    return artifact


# ========================================
# 5. Validate library compatibility
# ========================================

def check_library_compatibility(artifact):
    """
    Compare saved library versions
    against the current environment.
    """

    validate_model_artifact(artifact)

    saved = artifact["library_versions"]

    current = get_library_versions()

    mismatches = {}

    for library, current_version in current.items():

        saved_version = saved[library]

        if saved_version != current_version:

            mismatches[library] = {

                "saved": saved_version,

                "current": current_version
            }

    return {

        "is_compatible": not mismatches,

        "mismatches": mismatches,

        "saved_versions": dict(saved),

        "current_versions": current
    }


# ========================================
# 6. Save model atomically
# ========================================

def save_model(
    training_result,
    path=MODEL_PATH,
    overwrite=False
):
    """
    Save a successfully trained model.

    A temporary file is created first,
    then moved to the final destination.

    Existing models are not replaced
    unless overwrite=True.
    """

    artifact = create_model_artifact(
        training_result
    )

    target = Path(path)

    if target.suffix.lower() != ".joblib":

        raise ModelPersistenceError(
            "Model files must use the "
            ".joblib extension."
        )

    if target.exists() and not overwrite:

        raise ModelPersistenceError(
            "A saved model already exists. "
            "Enable overwrite to replace it."
        )

    temporary_path = None

    try:

        target.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        with tempfile.NamedTemporaryFile(

            dir=target.parent,

            prefix=".segmentiq_",

            suffix=".tmp",

            delete=False

        ) as temporary_file:

            temporary_path = Path(
                temporary_file.name
            )

        joblib.dump(

            artifact,

            temporary_path,

            compress=3
        )

        if overwrite:

            os.replace(
                temporary_path,
                target
            )

        else:

            # Create the final filename only
            # if it does not already exist.

            os.link(
                temporary_path,
                target
            )

            temporary_path.unlink()

    except Exception as error:

        raise ModelPersistenceError(
            f"Model saving failed: {error}"
        ) from error

    finally:

        if (
            temporary_path is not None
            and temporary_path.exists()
        ):

            temporary_path.unlink()

    return get_model_file_info(target)


# ========================================
# 7. Load a trusted model
# ========================================

def load_model(
    path=MODEL_PATH,
    trusted=False,
    strict_versions=True
):
    """
    Load a locally generated trusted model.

    Joblib uses pickle-based serialization.
    Loading an untrusted file can execute
    arbitrary Python code.

    Never enable trusted=True for an
    unknown or externally supplied file.
    """

    if trusted is not True:

        raise ModelPersistenceError(
            "Only trusted, locally generated "
            "model files may be loaded."
        )

    target = Path(path)

    if (
        not target.is_file()
        or target.suffix.lower() != ".joblib"
    ):

        raise ModelPersistenceError(
            "Saved model file was not found."
        )

    try:

        artifact = joblib.load(target)

        validate_model_artifact(artifact)

        compatibility = (
            check_library_compatibility(
                artifact
            )
        )

        if (
            strict_versions
            and not compatibility["is_compatible"]
        ):

            raise ModelPersistenceError(
                "Saved model library versions "
                "differ from the current environment. "
                "Retraining is recommended."
            )

    except ModelPersistenceError:

        raise

    except Exception as error:

        raise ModelPersistenceError(
            f"Model loading failed: {error}"
        ) from error

    return artifact


# ========================================
# 8. Dataset compatibility
# ========================================

def check_model_compatibility(
    artifact,
    df,
    features=None
):
    """
    Check whether the saved model belongs
    to the supplied customer dataset and
    selected feature configuration.
    """

    validate_model_artifact(artifact)

    if (
        not isinstance(df, pd.DataFrame)
        or df.empty
    ):

        raise ModelPersistenceError(
            "A valid cleaned dataset is required."
        )

    saved_features = list(
        artifact["features"]
    )

    selected_features = (

        saved_features.copy()

        if features is None

        else list(features)
    )

    dataset_matches = (

        get_dataset_signature(df)

        == artifact["metadata"][
            "dataset_signature"
        ]
    )

    features_match = (
        selected_features == saved_features
    )

    missing_features = [

        feature

        for feature in saved_features

        if feature not in df.columns
    ]

    reasons = []

    if not dataset_matches:

        reasons.append(
            "The current dataset differs "
            "from the training dataset."
        )

    if not features_match:

        reasons.append(
            "The selected features or their "
            "order differ from the saved model."
        )

    if missing_features:

        reasons.append(
            f"Missing features: {missing_features}"
        )

    return {

        "is_compatible": (
            dataset_matches
            and features_match
            and not missing_features
        ),

        "dataset_matches": dataset_matches,

        "features_match": features_match,

        "missing_features": missing_features,

        "saved_features": saved_features,

        "selected_features": selected_features,

        "reasons": reasons
    }


# ========================================
# 9. Restore trained model results
# ========================================

def restore_model_results(
    artifact,
    df,
    features=None
):
    """
    Reconstruct customer assignments and
    evaluation results without fitting
    a new model.
    """

    compatibility = check_model_compatibility(

        artifact,

        df,

        features
    )

    if not compatibility["is_compatible"]:

        raise ModelPersistenceError(
            "Model restoration failed: "
            + " ".join(
                compatibility["reasons"]
            )
        )

    pipeline = artifact["pipeline"]

    scaler = pipeline.named_steps["scaler"]

    model = pipeline.named_steps["kmeans"]

    selected_features = list(
        artifact["features"]
    )

    try:

        original_matrix = (
            prepare_training_features(

                df,

                selected_features
            )
        )

        scaled_matrix = scaler.transform(
            original_matrix
        )

        labels = pipeline.predict(
            original_matrix
        )

        if not np.array_equal(
            labels,
            model.labels_
        ):

            raise ModelPersistenceError(
                "Restored assignments do not "
                "match the original training labels."
            )

        distances = model.transform(
            scaled_matrix
        )

        assigned_distances = distances[

            np.arange(len(labels)),

            labels
        ]

        segmented_dataset = (
            assign_customer_clusters(

                df,

                labels
            )
        )

        segmented_dataset[
            "Distance to Centroid"
        ] = assigned_distances

        evaluation = evaluate_trained_model({

            "model": model,

            "scaled_matrix": scaled_matrix,

            "labels": labels,

            "metrics": artifact["metrics"]
        })

        sample_scores = evaluation[
            "sample_silhouette_scores"
        ]

        segmented_dataset[
            "Silhouette Score"
        ] = sample_scores

        quality = build_cluster_quality_table(

            segmented_dataset,

            sample_scores
        )

    except ModelPersistenceError:

        raise

    except (
        MLPreprocessingError,
        FeatureSelectionError,
        ValueError,
        TypeError
    ) as error:

        raise ModelPersistenceError(
            f"Model restoration failed: {error}"
        ) from error

    return {

        "status": "success",

        "restored": True,

        "pipeline": pipeline,

        "model": model,

        "scaler": scaler,

        "features": selected_features,

        "training_mode": artifact[
            "metadata"
        ]["training_mode"],

        "selected_k": model.n_clusters,

        "recommended_k": artifact[
            "metadata"
        ]["recommended_k"],

        "original_matrix": original_matrix,

        "scaled_matrix": scaled_matrix,

        "labels": labels,

        "segmented_dataset": segmented_dataset,

        "original_centroids": artifact[
            "original_centroids"
        ].copy(),

        "scaled_centroids": artifact[
            "scaled_centroids"
        ].copy(),

        "cluster_summary": get_cluster_summary(
            segmented_dataset
        ),

        "cluster_quality": quality,

        "metrics": evaluation["metrics"],

        "sample_silhouette_scores": sample_scores,

        "evaluation_summary": (
            build_evaluation_summary(
                evaluation["metrics"]
            )
        ),

        "metadata": deepcopy(
            artifact["metadata"]
        ),

        "recommendation": deepcopy(
            artifact["recommendation"]
        ),

        "warnings": list(
            artifact["warnings"]
        ),

        "saved_at_utc": artifact[
            "saved_at_utc"
        ]
    }


# ========================================
# 10. Model file information
# ========================================

def get_model_file_info(path=MODEL_PATH):
    """
    Return model file information without
    deserializing the model.
    """

    target = Path(path)

    if not target.is_file():

        return {

            "exists": False,

            "path": str(target.resolve()),

            "filename": target.name,

            "size_bytes": 0,

            "size_kb": 0.0,

            "modified_at_utc": None
        }

    stats = target.stat()

    return {

        "exists": True,

        "path": str(target.resolve()),

        "filename": target.name,

        "size_bytes": stats.st_size,

        "size_kb": round(
            stats.st_size / 1024,
            2
        ),

        "modified_at_utc": (
            datetime.fromtimestamp(

                stats.st_mtime,

                tz=timezone.utc

            ).isoformat()
        )
    }


# ========================================
# 11. Delete saved model
# ========================================

def delete_saved_model(
    path=MODEL_PATH,
    confirm=False
):
    """
    Delete a saved model only after
    explicit confirmation.
    """

    if confirm is not True:

        raise ModelPersistenceError(
            "Model deletion requires confirmation."
        )

    target = Path(path)

    if target.suffix.lower() != ".joblib":

        raise ModelPersistenceError(
            "Only .joblib model files "
            "can be deleted."
        )

    if not target.is_file():

        return False

    try:

        target.unlink()

    except OSError as error:

        raise ModelPersistenceError(
            f"Model deletion failed: {error}"
        ) from error

    return True
