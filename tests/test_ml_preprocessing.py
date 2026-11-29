
import numpy as np
import pandas as pd
import pytest

from sklearn.preprocessing import StandardScaler

from src.data_loader import load_default_dataset

from src.preprocessing import clean_dataset

from src.ml_config import DEFAULT_FEATURES

from src.ml_preprocessing import (
    MLPreprocessingError,
    prepare_training_features,
    validate_numeric_matrix,
    fit_feature_scaler,
    validate_fitted_scaler,
    transform_features,
    inverse_transform_features,
    prepare_prediction_features,
    get_scaling_statistics,
    prepare_ml_data
)


# ========================================
# Sample customer dataset
# ========================================

@pytest.fixture
def sample_customers():

    return pd.DataFrame({

        "CustomerID": [1, 2, 3, 4, 5, 6],

        "Gender": [
            "Male", "Female", "Male",
            "Female", "Male", "Female"
        ],

        "Age": [
            22, 28, 35, 42, 50, 60
        ],

        "Annual Income (k$)": [
            25, 45, 60, 80, 95, 110
        ],

        "Spending Score (1-100)": [
            40, 75, 50, 85, 20, 65
        ]
    })


@pytest.fixture
def prepared_data(sample_customers):

    return prepare_ml_data(
        sample_customers
    )


# ========================================
# Test 1: Default training features
# ========================================

def test_default_training_features(
    sample_customers
):

    matrix = prepare_training_features(
        sample_customers
    )

    assert list(matrix.columns) == list(
        DEFAULT_FEATURES
    )

    assert matrix.shape == (6, 2)


# ========================================
# Test 2: Three training features
# ========================================

def test_three_training_features(
    sample_customers
):

    features = [
        "Age",
        "Annual Income (k$)",
        "Spending Score (1-100)"
    ]

    matrix = prepare_training_features(
        sample_customers,
        features
    )

    assert matrix.shape == (6, 3)

    assert list(matrix.columns) == features


# ========================================
# Test 3: Feature order preservation
# ========================================

def test_feature_order_preservation(
    sample_customers
):

    features = [
        "Spending Score (1-100)",
        "Annual Income (k$)"
    ]

    matrix = prepare_training_features(
        sample_customers,
        features
    )

    assert list(matrix.columns) == features


# ========================================
# Test 4: Numerical feature types
# ========================================

def test_training_feature_types(
    sample_customers
):

    matrix = prepare_training_features(
        sample_customers
    )

    assert all(
        dtype == np.dtype("float64")
        for dtype in matrix.dtypes
    )


# ========================================
# Test 5: Original dataset unchanged
# ========================================

def test_original_dataset_unchanged(
    sample_customers
):

    original = sample_customers.copy(
        deep=True
    )

    prepare_ml_data(sample_customers)

    pd.testing.assert_frame_equal(
        sample_customers,
        original
    )


# ========================================
# Test 6: Invalid dataset type
# ========================================

def test_invalid_dataset_type():

    with pytest.raises(MLPreprocessingError):

        prepare_training_features(
            [1, 2, 3]
        )


# ========================================
# Test 7: Empty training dataset
# ========================================

def test_empty_training_dataset():

    with pytest.raises(MLPreprocessingError):

        prepare_training_features(
            pd.DataFrame()
        )


# ========================================
# Tests 8-12: Invalid feature selections
# ========================================

@pytest.mark.parametrize(
    "features",
    [
        ["Age"],
        ["CustomerID", "Age"],
        ["Gender", "Age"],
        ["Age", "Age"],
        ["Unknown Feature", "Age"]
    ]
)
def test_invalid_feature_selection(
    sample_customers,
    features
):

    with pytest.raises(Exception):

        prepare_training_features(
            sample_customers,
            features
        )


# ========================================
# Test 13: Invalid feature argument
# ========================================

def test_invalid_feature_argument(
    sample_customers
):

    with pytest.raises(MLPreprocessingError):

        prepare_training_features(
            sample_customers,
            "Age"
        )


# ========================================
# Test 14: Valid numerical matrix
# ========================================

def test_valid_numeric_matrix(
    sample_customers
):

    matrix = prepare_training_features(
        sample_customers
    )

    assert validate_numeric_matrix(
        matrix
    ) is True


# ========================================
# Tests 15-17: Non-finite values
# ========================================

@pytest.mark.parametrize(
    "invalid_value",
    [np.nan, np.inf, -np.inf]
)
def test_nonfinite_matrix_values(
    invalid_value
):

    matrix = pd.DataFrame({

        "Feature A": [
            1.0, invalid_value, 3.0
        ],

        "Feature B": [
            4.0, 5.0, 6.0
        ]
    })

    with pytest.raises(MLPreprocessingError):

        validate_numeric_matrix(matrix)


# ========================================
# Test 18: Nonnumerical matrix
# ========================================

def test_nonnumerical_matrix():

    matrix = pd.DataFrame({
        "Feature A": ["A", "B", "C"]
    })

    with pytest.raises(MLPreprocessingError):

        validate_numeric_matrix(matrix)


# ========================================
# Test 19: Empty numerical matrix
# ========================================

def test_empty_numeric_matrix():

    with pytest.raises(MLPreprocessingError):

        validate_numeric_matrix(
            pd.DataFrame()
        )


# ========================================
# Test 20: Duplicate feature columns
# ========================================

def test_duplicate_matrix_columns():

    matrix = pd.DataFrame(
        [[1, 2], [3, 4]],
        columns=["Age", "Age"]
    )

    with pytest.raises(MLPreprocessingError):

        validate_numeric_matrix(matrix)


# ========================================
# Test 21: Invalid matrix type
# ========================================

def test_invalid_matrix_type():

    with pytest.raises(MLPreprocessingError):

        validate_numeric_matrix(
            np.array([[1, 2], [3, 4]])
        )


# ========================================
# Test 22: StandardScaler instance
# ========================================

def test_scaler_instance(
    prepared_data
):

    assert isinstance(
        prepared_data["scaler"],
        StandardScaler
    )


# ========================================
# Test 23: Scaled matrix dimensions
# ========================================

def test_scaled_matrix_shape(
    prepared_data
):

    assert prepared_data[
        "scaled_matrix"
    ].shape == (6, 2)


# ========================================
# Test 24: Scaled feature means
# ========================================

def test_scaled_feature_means(
    prepared_data
):

    scaled = prepared_data[
        "scaled_matrix"
    ]

    np.testing.assert_allclose(
        scaled.mean().to_numpy(),
        [0.0, 0.0],
        atol=1e-10
    )


# ========================================
# Test 25: Scaled standard deviations
# ========================================

def test_scaled_standard_deviations(
    prepared_data
):

    scaled = prepared_data[
        "scaled_matrix"
    ]

    np.testing.assert_allclose(
        scaled.std(ddof=0).to_numpy(),
        [1.0, 1.0],
        atol=1e-10
    )


# ========================================
# Test 26: Scaler learns correct means
# ========================================

def test_scaler_learned_means(
    prepared_data
):

    scaler = prepared_data["scaler"]

    original = prepared_data[
        "original_matrix"
    ]

    np.testing.assert_allclose(
        scaler.mean_,
        original.mean().to_numpy()
    )


# ========================================
# Test 27: Scaler learns correct scales
# ========================================

def test_scaler_learned_scales(
    prepared_data
):

    scaler = prepared_data["scaler"]

    original = prepared_data[
        "original_matrix"
    ]

    np.testing.assert_allclose(
        scaler.scale_,
        original.std(ddof=0).to_numpy()
    )


# ========================================
# Test 28: Scaling preserves feature names
# ========================================

def test_scaled_feature_names(
    prepared_data
):

    assert list(
        prepared_data["scaled_matrix"].columns
    ) == prepared_data["features"]


# ========================================
# Test 29: Scaling preserves row indexes
# ========================================

def test_scaling_preserves_index(
    sample_customers
):

    sample_customers.index = [
        10, 20, 30, 40, 50, 60
    ]

    result = prepare_ml_data(
        sample_customers
    )

    assert result[
        "scaled_matrix"
    ].index.equals(
        sample_customers.index
    )


# ========================================
# Test 30: Scaling formula verification
# ========================================

def test_standardization_formula(
    prepared_data
):

    original = prepared_data[
        "original_matrix"
    ]

    expected = (
        original - original.mean()
    ) / original.std(ddof=0)

    np.testing.assert_allclose(
        prepared_data[
            "scaled_matrix"
        ].to_numpy(),

        expected.to_numpy(),

        atol=1e-10
    )


# ========================================
# Test 31: Fitted scaler validation
# ========================================

def test_fitted_scaler_validation(
    prepared_data
):

    assert validate_fitted_scaler(
        prepared_data["scaler"]
    ) is True


# ========================================
# Test 32: Unfitted scaler rejection
# ========================================

def test_unfitted_scaler():

    with pytest.raises(MLPreprocessingError):

        validate_fitted_scaler(
            StandardScaler()
        )


# ========================================
# Test 33: Invalid scaler rejection
# ========================================

def test_invalid_scaler():

    with pytest.raises(MLPreprocessingError):

        validate_fitted_scaler(None)


# ========================================
# Test 34: Transform existing records
# ========================================

def test_transform_existing_records(
    prepared_data
):

    transformed = transform_features(
        prepared_data["original_matrix"],
        prepared_data["scaler"]
    )

    pd.testing.assert_frame_equal(
        transformed,
        prepared_data["scaled_matrix"]
    )


# ========================================
# Test 35: Transform one customer
# ========================================

def test_transform_single_customer(
    prepared_data
):

    matrix = prepared_data[
        "original_matrix"
    ].iloc[[0]]

    transformed = transform_features(
        matrix,
        prepared_data["scaler"]
    )

    assert transformed.shape == (1, 2)

    np.testing.assert_allclose(
        transformed.to_numpy(),
        prepared_data[
            "scaled_matrix"
        ].iloc[[0]].to_numpy()
    )


# ========================================
# Test 36: Transform does not refit scaler
# ========================================

def test_transform_does_not_refit(
    prepared_data
):

    scaler = prepared_data["scaler"]

    original_mean = scaler.mean_.copy()

    original_scale = scaler.scale_.copy()

    original_count = np.copy(
        scaler.n_samples_seen_
    )

    new_customer = pd.DataFrame({

        "Annual Income (k$)": [150.0],

        "Spending Score (1-100)": [90.0]
    })

    transform_features(
        new_customer,
        scaler
    )

    np.testing.assert_array_equal(
        scaler.mean_,
        original_mean
    )

    np.testing.assert_array_equal(
        scaler.scale_,
        original_scale
    )

    np.testing.assert_array_equal(
        scaler.n_samples_seen_,
        original_count
    )


# ========================================
# Test 37: Incorrect feature order
# ========================================

def test_transform_wrong_feature_order(
    prepared_data
):

    matrix = prepared_data[
        "original_matrix"
    ].iloc[:, ::-1]

    with pytest.raises(MLPreprocessingError):

        transform_features(
            matrix,
            prepared_data["scaler"]
        )


# ========================================
# Test 38: Missing transformation feature
# ========================================

def test_transform_missing_feature(
    prepared_data
):

    matrix = prepared_data[
        "original_matrix"
    ].iloc[:, [0]]

    with pytest.raises(MLPreprocessingError):

        transform_features(
            matrix,
            prepared_data["scaler"]
        )


# ========================================
# Test 39: Extra transformation feature
# ========================================

def test_transform_extra_feature(
    prepared_data
):

    matrix = prepared_data[
        "original_matrix"
    ].copy()

    matrix["Age"] = 30.0

    with pytest.raises(MLPreprocessingError):

        transform_features(
            matrix,
            prepared_data["scaler"]
        )


# ========================================
# Test 40: Inverse transformation
# ========================================

def test_inverse_transformation(
    prepared_data
):

    restored = inverse_transform_features(
        prepared_data["scaled_matrix"],
        prepared_data["scaler"]
    )

    pd.testing.assert_frame_equal(
        restored,
        prepared_data["original_matrix"],
        check_exact=False,
        atol=1e-10,
        rtol=1e-10
    )


# ========================================
# Test 41: Inverse centroid transformation
# ========================================

def test_inverse_centroid_transformation(
    prepared_data
):

    centroid = pd.DataFrame(

        [[0.0, 0.0]],

        columns=prepared_data["features"]
    )

    restored = inverse_transform_features(
        centroid,
        prepared_data["scaler"]
    )

    np.testing.assert_allclose(
        restored.iloc[0].to_numpy(),
        prepared_data["scaler"].mean_
    )


# ========================================
# Test 42: Inverse feature order validation
# ========================================

def test_inverse_wrong_feature_order(
    prepared_data
):

    reversed_matrix = prepared_data[
        "scaled_matrix"
    ].iloc[:, ::-1]

    with pytest.raises(MLPreprocessingError):

        inverse_transform_features(
            reversed_matrix,
            prepared_data["scaler"]
        )


# ========================================
# Test 43: Prepare prediction input
# ========================================

def test_prepare_prediction_input(
    prepared_data
):

    customer = {
        "Annual Income (k$)": 70,
        "Spending Score (1-100)": 80
    }

    matrix = prepare_prediction_features(
        customer,
        prepared_data["scaler"]
    )

    assert matrix.shape == (1, 2)

    assert matrix.iloc[0].tolist() == [
        70.0, 80.0
    ]


# ========================================
# Test 44: Prediction feature ordering
# ========================================

def test_prediction_feature_order(
    prepared_data
):

    customer = {
        "Spending Score (1-100)": 80,
        "Annual Income (k$)": 70
    }

    matrix = prepare_prediction_features(
        customer,
        prepared_data["scaler"]
    )

    assert list(matrix.columns) == (
        prepared_data["features"]
    )


# ========================================
# Test 45: Prediction with extra fields
# ========================================

def test_prediction_extra_fields(
    prepared_data
):

    customer = {
        "CustomerID": 999,
        "Gender": "Female",
        "Age": 25,
        "Annual Income (k$)": 70,
        "Spending Score (1-100)": 80
    }

    matrix = prepare_prediction_features(
        customer,
        prepared_data["scaler"]
    )

    assert matrix.shape == (1, 2)

    assert "CustomerID" not in matrix.columns

    assert "Gender" not in matrix.columns

    assert "Age" not in matrix.columns


# ========================================
# Test 46: Missing prediction feature
# ========================================

def test_missing_prediction_feature(
    prepared_data
):

    customer = {
        "Annual Income (k$)": 70
    }

    with pytest.raises(MLPreprocessingError):

        prepare_prediction_features(
            customer,
            prepared_data["scaler"]
        )


# ========================================
# Tests 47-55: Invalid customer inputs
# ========================================

@pytest.mark.parametrize(
    "feature, value",
    [
        ("Annual Income (k$)", -10),
        ("Annual Income (k$)", np.inf),
        ("Annual Income (k$)", "invalid"),
        ("Annual Income (k$)", True),
        ("Spending Score (1-100)", 0),
        ("Spending Score (1-100)", 101),
        ("Spending Score (1-100)", np.nan),
        ("Spending Score (1-100)", None),
        ("Spending Score (1-100)", False)
    ]
)
def test_invalid_prediction_inputs(
    prepared_data,
    feature,
    value
):

    customer = {
        "Annual Income (k$)": 70,
        "Spending Score (1-100)": 80
    }

    customer[feature] = value

    with pytest.raises(MLPreprocessingError):

        prepare_prediction_features(
            customer,
            prepared_data["scaler"]
        )


# ========================================
# Test 56: Prediction with age
# ========================================

def test_prediction_with_age(
    sample_customers
):

    result = prepare_ml_data(

        sample_customers,

        features=[
            "Age",
            "Annual Income (k$)",
            "Spending Score (1-100)"
        ]
    )

    customer = {
        "Age": 30,
        "Annual Income (k$)": 70,
        "Spending Score (1-100)": 80
    }

    matrix = prepare_prediction_features(
        customer,
        result["scaler"]
    )

    assert matrix.shape == (1, 3)

    assert matrix.iloc[0]["Age"] == 30


# ========================================
# Tests 57-60: Invalid prediction ages
# ========================================

@pytest.mark.parametrize(
    "age",
    [0, 121, 25.5, np.nan]
)
def test_invalid_prediction_age(
    sample_customers,
    age
):

    result = prepare_ml_data(

        sample_customers,

        features=[
            "Age",
            "Annual Income (k$)",
            "Spending Score (1-100)"
        ]
    )

    customer = {
        "Age": age,
        "Annual Income (k$)": 70,
        "Spending Score (1-100)": 80
    }

    with pytest.raises(MLPreprocessingError):

        prepare_prediction_features(
            customer,
            result["scaler"]
        )


# ========================================
# Test 61: Scaling statistics structure
# ========================================

def test_scaling_statistics_structure(
    prepared_data
):

    statistics = prepared_data[
        "scaling_statistics"
    ]

    expected_columns = [
        "Feature",
        "Original Mean",
        "Original Standard Deviation",
        "Scaled Mean",
        "Scaled Standard Deviation",
        "Original Minimum",
        "Original Maximum",
        "Scaled Minimum",
        "Scaled Maximum"
    ]

    assert list(
        statistics.columns
    ) == expected_columns

    assert len(statistics) == 2


# ========================================
# Test 62: Scaling statistics values
# ========================================

def test_scaling_statistics_values(
    prepared_data
):

    statistics = prepared_data[
        "scaling_statistics"
    ]

    assert statistics[
        "Scaled Mean"
    ].eq(0).all()

    assert statistics[
        "Scaled Standard Deviation"
    ].eq(1).all()


# ========================================
# Test 63: Statistics shape mismatch
# ========================================

def test_scaling_statistics_mismatch(
    prepared_data
):

    original = prepared_data[
        "original_matrix"
    ]

    scaled = prepared_data[
        "scaled_matrix"
    ].iloc[:3]

    with pytest.raises(MLPreprocessingError):

        get_scaling_statistics(
            original,
            scaled
        )


# ========================================
# Test 64: Complete preprocessing structure
# ========================================

def test_complete_preprocessing_structure(
    prepared_data
):

    expected_keys = {
        "features",
        "original_matrix",
        "scaled_matrix",
        "scaler",
        "scaling_statistics",
        "n_samples",
        "n_features",
        "n_unique_samples",
        "candidate_clusters"
    }

    assert set(
        prepared_data.keys()
    ) == expected_keys


# ========================================
# Test 65: Dataset-aware cluster candidates
# ========================================

def test_preprocessing_cluster_candidates(
    prepared_data
):

    assert prepared_data[
        "n_samples"
    ] == 6

    assert prepared_data[
        "n_features"
    ] == 2

    assert prepared_data[
        "n_unique_samples"
    ] == 6

    assert prepared_data[
        "candidate_clusters"
    ] == [2, 3, 4, 5]


# ========================================
# Test 66: Distinct feature combinations
# ========================================

def test_distinct_feature_combinations(
    sample_customers
):

    sample_customers.loc[
        5,
        [
            "Annual Income (k$)",
            "Spending Score (1-100)"
        ]
    ] = [25, 40]

    sample_customers.loc[
        4,
        [
            "Annual Income (k$)",
            "Spending Score (1-100)"
        ]
    ] = [45, 75]

    result = prepare_ml_data(
        sample_customers
    )

    assert result["n_samples"] == 6

    assert result["n_unique_samples"] == 4

    assert result[
        "candidate_clusters"
    ] == [2, 3, 4]


# ========================================
# Test 67: Reproducible preprocessing
# ========================================

def test_reproducible_preprocessing(
    sample_customers
):

    first = prepare_ml_data(
        sample_customers
    )

    second = prepare_ml_data(
        sample_customers
    )

    pd.testing.assert_frame_equal(
        first["scaled_matrix"],
        second["scaled_matrix"]
    )


# ========================================
# Test 68: Default dataset preprocessing
# ========================================

def test_default_dataset_preprocessing():

    raw_df = load_default_dataset()

    cleaned_df, _ = clean_dataset(raw_df)

    result = prepare_ml_data(cleaned_df)

    assert result["n_samples"] == 200

    assert result["n_features"] == 2

    assert result[
        "scaled_matrix"
    ].shape == (200, 2)

    assert result[
        "candidate_clusters"
    ] == list(range(2, 11))

    np.testing.assert_allclose(

        result[
            "scaled_matrix"
        ].mean().to_numpy(),

        [0.0, 0.0],

        atol=1e-10
    )


# ========================================
# Test 69: Default dataset with three features
# ========================================

def test_default_dataset_three_features():

    raw_df = load_default_dataset()

    cleaned_df, _ = clean_dataset(raw_df)

    result = prepare_ml_data(

        cleaned_df,

        features=[
            "Age",
            "Annual Income (k$)",
            "Spending Score (1-100)"
        ]
    )

    assert result[
        "scaled_matrix"
    ].shape == (200, 3)

    np.testing.assert_allclose(

        result[
            "scaled_matrix"
        ].std(ddof=0).to_numpy(),

        [1.0, 1.0, 1.0],

        atol=1e-10
    )


# ========================================
# Test 70: Complete prediction preprocessing
# ========================================

def test_complete_prediction_preprocessing(
    prepared_data
):

    customer = {
        "Annual Income (k$)": 70,
        "Spending Score (1-100)": 80
    }

    matrix = prepare_prediction_features(
        customer,
        prepared_data["scaler"]
    )

    scaled = transform_features(
        matrix,
        prepared_data["scaler"]
    )

    restored = inverse_transform_features(
        scaled,
        prepared_data["scaler"]
    )

    assert scaled.shape == (1, 2)

    assert np.isfinite(
        scaled.to_numpy()
    ).all()

    np.testing.assert_allclose(
        restored.to_numpy(),
        matrix.to_numpy(),
        atol=1e-10
    )
