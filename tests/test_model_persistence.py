
import numpy as np
import pandas as pd
import pytest

from copy import deepcopy

from sklearn.pipeline import Pipeline
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from src.data_loader import load_default_dataset
from src.preprocessing import clean_dataset
from src.model_training import run_model_training

from src.ml_config import MODEL_FORMAT_VERSION

from src.model_persistence import (
    ARTIFACT_TYPE,
    REQUIRED_ARTIFACT_KEYS,
    ModelPersistenceError,
    get_library_versions,
    validate_fitted_pipeline,
    validate_model_artifact,
    create_model_artifact,
    check_library_compatibility,
    save_model,
    load_model,
    check_model_compatibility,
    restore_model_results,
    get_model_file_info,
    delete_saved_model
)


# ========================================
# Fixtures
# ========================================

@pytest.fixture(scope="module")
def sample_customers():

    return pd.DataFrame({

        "CustomerID": list(range(1, 10)),

        "Gender": [
            "Male", "Female", "Male",
            "Female", "Male", "Female",
            "Male", "Female", "Male"
        ],

        "Age": [
            22, 24, 26,
            35, 37, 39,
            48, 50, 52
        ],

        "Annual Income (k$)": [
            20, 22, 24,
            60, 62, 64,
            100, 102, 104
        ],

        "Spending Score (1-100)": [
            20, 22, 24,
            50, 52, 54,
            80, 82, 84
        ]
    })


@pytest.fixture(scope="module")
def training_result(sample_customers):

    return run_model_training(
        sample_customers
    )


@pytest.fixture
def artifact(training_result):

    return create_model_artifact(
        training_result
    )


@pytest.fixture
def saved_path(
    tmp_path,
    training_result
):

    path = tmp_path / "test_model.joblib"

    save_model(
        training_result,
        path
    )

    return path


@pytest.fixture(scope="module")
def default_dataset():

    df, _ = clean_dataset(
        load_default_dataset()
    )

    return df


@pytest.fixture(scope="module")
def default_result(default_dataset):

    return run_model_training(
        default_dataset
    )


# ========================================
# Tests 1-8: Artifact creation
# ========================================

def test_library_versions():

    versions = get_library_versions()

    assert set(versions) == {
        "python",
        "scikit_learn",
        "numpy",
        "pandas",
        "joblib"
    }


def test_artifact_type(artifact):

    assert artifact[
        "artifact_type"
    ] == ARTIFACT_TYPE


def test_artifact_format_version(artifact):

    assert artifact[
        "format_version"
    ] == MODEL_FORMAT_VERSION


def test_artifact_required_keys(artifact):

    assert REQUIRED_ARTIFACT_KEYS.issubset(
        artifact
    )


def test_artifact_pipeline(artifact):

    assert isinstance(
        artifact["pipeline"],
        Pipeline
    )


def test_artifact_validation(artifact):

    assert validate_model_artifact(
        artifact
    ) is True


def test_artifact_independence(
    artifact,
    training_result
):

    artifact["metadata"]["selected_k"] = 99

    assert training_result[
        "metadata"
    ]["selected_k"] != 99


def test_incomplete_training_result():

    with pytest.raises(ModelPersistenceError):

        create_model_artifact({})


# ========================================
# Tests 9-15: Pipeline validation
# ========================================

def test_valid_fitted_pipeline(artifact):

    assert validate_fitted_pipeline(

        artifact["pipeline"],

        artifact["features"]

    ) is True


def test_invalid_pipeline_type():

    with pytest.raises(ModelPersistenceError):

        validate_fitted_pipeline(
            None,
            []
        )


def test_unfitted_pipeline():

    pipeline = Pipeline([

        ("scaler", StandardScaler()),

        ("kmeans", KMeans(n_clusters=3))
    ])

    with pytest.raises(ModelPersistenceError):

        validate_fitted_pipeline(

            pipeline,

            [
                "Annual Income (k$)",
                "Spending Score (1-100)"
            ]
        )


def test_missing_pipeline_step():

    pipeline = Pipeline([

        ("scaler", StandardScaler())
    ])

    with pytest.raises(ModelPersistenceError):

        validate_fitted_pipeline(
            pipeline,
            []
        )


def test_reversed_feature_order(artifact):

    with pytest.raises(ModelPersistenceError):

        validate_fitted_pipeline(

            artifact["pipeline"],

            artifact["features"][::-1]
        )


def test_unsupported_features(artifact):

    with pytest.raises(ModelPersistenceError):

        validate_fitted_pipeline(

            artifact["pipeline"],

            ["CustomerID", "Age"]
        )


def test_invalid_centroids(artifact):

    model = artifact[
        "pipeline"
    ].named_steps["kmeans"]

    model.cluster_centers_[0, 0] = np.nan

    with pytest.raises(ModelPersistenceError):

        validate_fitted_pipeline(

            artifact["pipeline"],

            artifact["features"]
        )


# ========================================
# Tests 16-25: Artifact validation
# ========================================

def test_invalid_artifact_type(artifact):

    artifact["artifact_type"] = "Unknown"

    with pytest.raises(ModelPersistenceError):

        validate_model_artifact(artifact)


def test_invalid_format_version(artifact):

    artifact["format_version"] = -1

    with pytest.raises(ModelPersistenceError):

        validate_model_artifact(artifact)


@pytest.mark.parametrize(
    "key",
    [
        "pipeline",
        "metadata",
        "metrics",
        "features"
    ]
)
def test_missing_artifact_key(
    artifact,
    key
):

    artifact.pop(key)

    with pytest.raises(ModelPersistenceError):

        validate_model_artifact(artifact)


def test_inconsistent_cluster_count(artifact):

    artifact["metadata"]["selected_k"] = 9

    with pytest.raises(ModelPersistenceError):

        validate_model_artifact(artifact)


def test_invalid_dataset_signature(artifact):

    artifact["metadata"][
        "dataset_signature"
    ] = "invalid"

    with pytest.raises(ModelPersistenceError):

        validate_model_artifact(artifact)


def test_invalid_saved_silhouette(artifact):

    artifact["metrics"][
        "silhouette_score"
    ] = 2

    with pytest.raises(ModelPersistenceError):

        validate_model_artifact(artifact)


def test_inconsistent_saved_inertia(artifact):

    artifact["metrics"]["inertia"] += 100

    with pytest.raises(ModelPersistenceError):

        validate_model_artifact(artifact)


# ========================================
# Tests 26-34: Saving model files
# ========================================

def test_model_file_created(saved_path):

    assert saved_path.is_file()


def test_model_file_not_empty(saved_path):

    assert saved_path.stat().st_size > 0


def test_save_returns_file_info(
    tmp_path,
    training_result
):

    info = save_model(

        training_result,

        tmp_path / "model.joblib"
    )

    assert info["exists"] is True

    assert info["size_bytes"] > 0


def test_nested_directory_creation(
    tmp_path,
    training_result
):

    path = (
        tmp_path
        / "nested"
        / "models"
        / "model.joblib"
    )

    save_model(
        training_result,
        path
    )

    assert path.exists()


def test_invalid_file_extension(
    tmp_path,
    training_result
):

    with pytest.raises(ModelPersistenceError):

        save_model(

            training_result,

            tmp_path / "model.txt"
        )


def test_overwrite_protection(
    saved_path,
    training_result
):

    with pytest.raises(ModelPersistenceError):

        save_model(

            training_result,

            saved_path
        )


def test_explicit_overwrite(
    saved_path,
    training_result
):

    info = save_model(

        training_result,

        saved_path,

        overwrite=True
    )

    assert info["exists"] is True


def test_no_temporary_files(saved_path):

    assert list(

        saved_path.parent.glob(
            ".segmentiq_*.tmp"
        )

    ) == []


def test_failed_save_preserves_model(
    saved_path,
    training_result,
    monkeypatch
):

    original_bytes = saved_path.read_bytes()

    def fail_dump(*args, **kwargs):

        raise OSError("Simulated write failure")

    monkeypatch.setattr(

        "src.model_persistence.joblib.dump",

        fail_dump
    )

    with pytest.raises(ModelPersistenceError):

        save_model(

            training_result,

            saved_path,

            overwrite=True
        )

    assert saved_path.read_bytes() == original_bytes

    assert list(

        saved_path.parent.glob(
            ".segmentiq_*.tmp"
        )

    ) == []


# ========================================
# Tests 35-41: Loading and versions
# ========================================

def test_load_trusted_model(saved_path):

    loaded = load_model(

        saved_path,

        trusted=True
    )

    assert validate_model_artifact(
        loaded
    ) is True


def test_untrusted_load_blocked(saved_path):

    with pytest.raises(ModelPersistenceError):

        load_model(saved_path)


def test_missing_model_file(tmp_path):

    with pytest.raises(ModelPersistenceError):

        load_model(

            tmp_path / "missing.joblib",

            trusted=True
        )


def test_corrupted_model_file(tmp_path):

    path = tmp_path / "corrupted.joblib"

    path.write_bytes(
        b"Not a valid model artifact"
    )

    with pytest.raises(ModelPersistenceError):

        load_model(
            path,
            trusted=True
        )


def test_matching_library_versions(artifact):

    result = check_library_compatibility(
        artifact
    )

    assert result["is_compatible"] is True


def test_mismatched_library_versions(artifact):

    artifact["library_versions"][
        "scikit_learn"
    ] = "0.0.0"

    result = check_library_compatibility(
        artifact
    )

    assert result["is_compatible"] is False

    assert "scikit_learn" in result[
        "mismatches"
    ]


def test_strict_version_loading(
    artifact,
    tmp_path
):

    import joblib

    artifact["library_versions"][
        "scikit_learn"
    ] = "0.0.0"

    path = tmp_path / "old_model.joblib"

    joblib.dump(
        artifact,
        path
    )

    with pytest.raises(ModelPersistenceError):

        load_model(

            path,

            trusted=True,

            strict_versions=True
        )


# ========================================
# Tests 42-48: Dataset compatibility
# ========================================

def test_matching_dataset(
    artifact,
    sample_customers
):

    result = check_model_compatibility(

        artifact,

        sample_customers
    )

    assert result["is_compatible"] is True


def test_modified_dataset(
    artifact,
    sample_customers
):

    changed = sample_customers.copy()

    changed.loc[0, "Age"] = 30

    result = check_model_compatibility(

        artifact,

        changed
    )

    assert result["dataset_matches"] is False

    assert result["is_compatible"] is False


def test_reordered_dataset(
    artifact,
    sample_customers
):

    changed = sample_customers.iloc[::-1]

    result = check_model_compatibility(

        artifact,

        changed
    )

    assert result["is_compatible"] is False


def test_changed_feature_selection(
    artifact,
    sample_customers
):

    result = check_model_compatibility(

        artifact,

        sample_customers,

        features=[
            "Age",
            "Annual Income (k$)",
            "Spending Score (1-100)"
        ]
    )

    assert result["features_match"] is False


def test_reordered_features(
    artifact,
    sample_customers
):

    result = check_model_compatibility(

        artifact,

        sample_customers,

        features=artifact["features"][::-1]
    )

    assert result["is_compatible"] is False


def test_missing_dataset_feature(
    artifact,
    sample_customers
):

    changed = sample_customers.drop(

        columns=["Annual Income (k$)"]
    )

    result = check_model_compatibility(

        artifact,

        changed
    )

    assert "Annual Income (k$)" in result[
        "missing_features"
    ]


def test_empty_compatibility_dataset(
    artifact
):

    with pytest.raises(ModelPersistenceError):

        check_model_compatibility(

            artifact,

            pd.DataFrame()
        )


# ========================================
# Tests 49-57: Restoration
# ========================================

def test_restored_model_status(
    artifact,
    sample_customers
):

    restored = restore_model_results(

        artifact,

        sample_customers
    )

    assert restored["status"] == "success"

    assert restored["restored"] is True


def test_restored_labels(
    artifact,
    sample_customers,
    training_result
):

    restored = restore_model_results(

        artifact,

        sample_customers
    )

    np.testing.assert_array_equal(

        restored["labels"],

        training_result["labels"]
    )


def test_restored_customer_records(
    artifact,
    sample_customers,
    training_result
):

    restored = restore_model_results(

        artifact,

        sample_customers
    )

    pd.testing.assert_frame_equal(

        restored["segmented_dataset"],

        training_result["segmented_dataset"]
    )


def test_restored_metrics(
    artifact,
    sample_customers,
    training_result
):

    restored = restore_model_results(

        artifact,

        sample_customers
    )

    for metric in [

        "inertia",

        "silhouette_score",

        "davies_bouldin_index",

        "calinski_harabasz_score"
    ]:

        assert restored[
            "metrics"
        ][metric] == pytest.approx(

            training_result["metrics"][metric]
        )


def test_restored_cluster_quality(
    artifact,
    sample_customers,
    training_result
):

    restored = restore_model_results(

        artifact,

        sample_customers
    )

    pd.testing.assert_frame_equal(

        restored["cluster_quality"],

        training_result["cluster_quality"]
    )


def test_restoration_does_not_fit(
    artifact,
    sample_customers,
    monkeypatch
):

    def forbidden_fit(*args, **kwargs):

        raise AssertionError(
            "Restoration must not retrain"
        )

    monkeypatch.setattr(
        KMeans,
        "fit",
        forbidden_fit
    )

    monkeypatch.setattr(
        StandardScaler,
        "fit",
        forbidden_fit
    )

    restored = restore_model_results(

        artifact,

        sample_customers
    )

    assert restored["restored"] is True


def test_incompatible_restoration(
    artifact,
    sample_customers
):

    changed = sample_customers.copy()

    changed.loc[0, "Age"] = 35

    with pytest.raises(ModelPersistenceError):

        restore_model_results(

            artifact,

            changed
        )


def test_prediction_roundtrip(
    saved_path,
    training_result
):

    customer = pd.DataFrame({

        "Annual Income (k$)": [75.0],

        "Spending Score (1-100)": [80.0]
    })

    before = training_result[
        "pipeline"
    ].predict(customer)

    loaded = load_model(

        saved_path,

        trusted=True
    )

    after = loaded[
        "pipeline"
    ].predict(customer)

    np.testing.assert_array_equal(
        before,
        after
    )


def test_distance_roundtrip(
    saved_path,
    training_result
):

    matrix = training_result[
        "original_matrix"
    ]

    loaded = load_model(

        saved_path,

        trusted=True
    )

    np.testing.assert_allclose(

        loaded["pipeline"].transform(matrix),

        training_result[
            "pipeline"
        ].transform(matrix)
    )


# ========================================
# Tests 58-63: File management
# ========================================

def test_existing_model_information(
    saved_path
):

    info = get_model_file_info(
        saved_path
    )

    assert info["exists"] is True

    assert info["size_bytes"] > 0

    assert info["modified_at_utc"] is not None


def test_missing_model_information(
    tmp_path
):

    info = get_model_file_info(

        tmp_path / "missing.joblib"
    )

    assert info["exists"] is False

    assert info["size_bytes"] == 0


def test_deletion_requires_confirmation(
    saved_path
):

    with pytest.raises(ModelPersistenceError):

        delete_saved_model(
            saved_path
        )

    assert saved_path.exists()


def test_confirmed_model_deletion(
    saved_path
):

    assert delete_saved_model(

        saved_path,

        confirm=True

    ) is True

    assert not saved_path.exists()


def test_delete_missing_model(tmp_path):

    assert delete_saved_model(

        tmp_path / "missing.joblib",

        confirm=True

    ) is False


def test_delete_non_model_file(tmp_path):

    path = tmp_path / "important.txt"

    path.write_text("Keep this file")

    with pytest.raises(ModelPersistenceError):

        delete_saved_model(

            path,

            confirm=True
        )

    assert path.exists()


# ========================================
# Tests 64-68: Actual dataset integration
# ========================================

def test_default_model_save(
    tmp_path,
    default_result
):

    path = tmp_path / "mall_model.joblib"

    info = save_model(
        default_result,
        path
    )

    assert info["exists"] is True


def test_default_model_restore(
    tmp_path,
    default_result,
    default_dataset
):

    path = tmp_path / "mall_model.joblib"

    save_model(
        default_result,
        path
    )

    loaded = load_model(

        path,

        trusted=True
    )

    restored = restore_model_results(

        loaded,

        default_dataset
    )

    assert len(
        restored["segmented_dataset"]
    ) == 200


def test_default_model_label_consistency(
    tmp_path,
    default_result
):

    path = tmp_path / "mall_model.joblib"

    save_model(
        default_result,
        path
    )

    loaded = load_model(

        path,

        trusted=True
    )

    predicted = loaded[
        "pipeline"
    ].predict(
        default_result["original_matrix"]
    )

    np.testing.assert_array_equal(

        predicted,

        default_result["labels"]
    )


def test_default_model_metadata(
    default_result
):

    artifact = create_model_artifact(
        default_result
    )

    assert artifact[
        "metadata"
    ]["n_samples"] == 200


def test_default_dataset_unchanged(
    default_result,
    default_dataset
):

    original = default_dataset.copy(
        deep=True
    )

    artifact = create_model_artifact(
        default_result
    )

    restore_model_results(

        artifact,

        default_dataset
    )

    pd.testing.assert_frame_equal(

        default_dataset,

        original
    )
