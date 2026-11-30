
"""End-to-end integration tests for customer prediction."""

import numpy as np
import pandas as pd
import pytest

from src.data_loader import load_default_dataset
from src.preprocessing import clean_dataset
from src.model_training import run_model_training

from src.model_persistence import (
    save_model,
    load_model,
    restore_model_results
)

from src.prediction_engine import PredictionEngineError

from src.prediction_visualization import (
    run_prediction_visualizations
)

from src.segment_naming import run_segment_naming

from src.segmentation_config import (
    AGE_COLUMN,
    INCOME_COLUMN,
    SPENDING_COLUMN,
    GENDER_COLUMN
)


FEATURES = [
    INCOME_COLUMN,
    SPENDING_COLUMN
]


@pytest.fixture(scope="module")
def dataset():

    cleaned, _ = clean_dataset(
        load_default_dataset()
    )

    return cleaned


@pytest.fixture(scope="module")
def trained(dataset):

    return run_model_training(
        dataset,
        features=FEATURES,
        mode="manual",
        manual_k=5
    )


@pytest.fixture
def customer():

    return {
        AGE_COLUMN: 30,
        INCOME_COLUMN: 75,
        SPENDING_COLUMN: 80,
        GENDER_COLUMN: "Female"
    }


@pytest.fixture(scope="module")
def result(dataset, trained):

    return run_prediction_visualizations(
        {
            AGE_COLUMN: 30,
            INCOME_COLUMN: 75,
            SPENDING_COLUMN: 80,
            GENDER_COLUMN: "Female"
        },
        trained,
        dataset
    )


# 1. Complete prediction workflow

def test_complete_prediction_workflow(result):

    assert result["status"] == "success"

    assert result["prediction"]["status"] == "success"

    assert result["distance_analysis"]["status"] == "success"

    assert result["explanation"]["assignment_explanation"]

    assert result["recommendations"]["strategies"]

    assert len(result["charts"]) == 4


# 2. Actual model prediction

def test_prediction_matches_fitted_pipeline(
    result,
    trained
):

    prediction = result["prediction"]

    expected = trained["pipeline"].predict(
        prediction["original_matrix"]
    )[0]

    assert prediction["cluster_id"] == expected


# 3. Consistent segment naming

def test_segment_naming_consistency(result, trained):

    naming = run_segment_naming(
        trained["segmented_dataset"]
    )

    prediction = result["prediction"]

    expected = naming["segment_mapping"][
        prediction["cluster_id"]
    ]

    assert prediction["segment_name"] == expected


# 4. Correct distance calculation

def test_actual_centroid_distances(result, trained):

    prediction = result["prediction"]

    customer_point = prediction[
        "scaled_matrix"
    ].to_numpy()[0]

    centers = trained["model"].cluster_centers_

    expected = np.linalg.norm(
        centers - customer_point,
        axis=1
    )

    table = result[
        "distance_analysis"
    ]["distance_table"].sort_values("Cluster")

    np.testing.assert_allclose(
        table["Distance"],
        expected,
        atol=1e-7
    )


# 5. Multiple customer profiles

@pytest.mark.parametrize(
    "income,spending",
    [
        (20, 15),
        (25, 85),
        (55, 50),
        (90, 20),
        (90, 90)
    ]
)
def test_multiple_customer_profiles(
    dataset,
    trained,
    income,
    spending
):

    result = run_prediction_visualizations(
        {
            INCOME_COLUMN: income,
            SPENDING_COLUMN: spending
        },
        trained,
        dataset
    )

    prediction = result["prediction"]

    assert result["status"] == "success"

    assert 0 <= prediction["cluster_id"] < 5

    assert prediction["segment_name"]

    assert len(
        result["distance_analysis"]["distance_table"]
    ) == 5


# 6. Reproducible predictions

def test_prediction_reproducibility(
    customer,
    trained,
    dataset
):

    first = run_prediction_visualizations(
        customer, trained, dataset
    )

    second = run_prediction_visualizations(
        customer, trained, dataset
    )

    assert first["prediction"]["cluster_id"] == (
        second["prediction"]["cluster_id"]
    )

    pd.testing.assert_frame_equal(
        first["distance_analysis"]["distance_table"],
        second["distance_analysis"]["distance_table"]
    )


# 7. Saved and restored model prediction

def test_restored_model_prediction(
    customer,
    trained,
    dataset,
    tmp_path
):

    model_path = tmp_path / "prediction_model.joblib"

    save_model(
        trained,
        path=model_path
    )

    artifact = load_model(
        path=model_path,
        trusted=True
    )

    restored = restore_model_results(
        artifact,
        dataset,
        features=FEATURES
    )

    original_result = run_prediction_visualizations(
        customer,
        trained,
        dataset
    )

    restored_result = run_prediction_visualizations(
        customer,
        restored,
        dataset
    )

    assert original_result["prediction"]["cluster_id"] == (
        restored_result["prediction"]["cluster_id"]
    )

    assert original_result["prediction"]["segment_name"] == (
        restored_result["prediction"]["segment_name"]
    )

    pd.testing.assert_frame_equal(
        original_result["distance_analysis"]["distance_table"],
        restored_result["distance_analysis"]["distance_table"]
    )


# 8. Changed dataset rejection

def test_changed_dataset_rejected(
    customer,
    trained,
    dataset
):

    changed = dataset.copy(deep=True)

    changed.loc[changed.index[0], INCOME_COLUMN] += 1

    with pytest.raises(PredictionEngineError):

        run_prediction_visualizations(
            customer,
            trained,
            changed
        )


# 9. Three-feature model integration

def test_three_feature_workflow(customer, dataset):

    trained = run_model_training(
        dataset,
        features=[AGE_COLUMN, *FEATURES],
        mode="manual",
        manual_k=5
    )

    result = run_prediction_visualizations(
        customer,
        trained,
        dataset
    )

    assert result["status"] == "success"

    assert result["visualization_dimensions"] == 3

    assert len(result["comparison_table"]) == 3

    assert len(
        result["distance_analysis"]["feature_distances"]
    ) == 3

    trace = next(
        trace
        for trace in result["charts"]["customer_position"].data
        if trace.name == "New Customer"
    )

    assert trace.type == "scatter3d"


# 10. Custom dataset integration

def test_custom_dataset_workflow(dataset, customer):

    custom_dataset = dataset.sample(
        n=100,
        random_state=42
    ).reset_index(drop=True)

    trained = run_model_training(
        custom_dataset,
        features=FEATURES,
        mode="manual",
        manual_k=3
    )

    result = run_prediction_visualizations(
        customer,
        trained,
        custom_dataset
    )

    assert result["status"] == "success"

    assert result["prediction"]["n_clusters"] == 3

    assert len(
        result["distance_analysis"]["distance_table"]
    ) == 3


# 11. Preserve training data and model

def test_prediction_does_not_modify_training(
    customer,
    trained,
    dataset
):

    original_dataset = dataset.copy(deep=True)

    original_segmented = trained[
        "segmented_dataset"
    ].copy(deep=True)

    original_centers = trained[
        "model"
    ].cluster_centers_.copy()

    original_scaler_mean = trained[
        "scaler"
    ].mean_.copy()

    run_prediction_visualizations(
        customer,
        trained,
        dataset
    )

    pd.testing.assert_frame_equal(
        dataset,
        original_dataset
    )

    pd.testing.assert_frame_equal(
        trained["segmented_dataset"],
        original_segmented
    )

    np.testing.assert_array_equal(
        trained["model"].cluster_centers_,
        original_centers
    )

    np.testing.assert_array_equal(
        trained["scaler"].mean_,
        original_scaler_mean
    )
