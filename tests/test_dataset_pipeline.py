
from io import StringIO

import numpy as np
import pytest

from src.data_loader import (
    load_default_dataset,
    load_csv,
    get_dataset_metadata
)

from src.validation import validate_dataset

from src.preprocessing import (
    clean_dataset,
    DatasetCleaningError
)

from src.feature_selection import (
    get_recommended_features,
    prepare_feature_matrix
)


def test_complete_default_dataset_pipeline():

    raw_df = load_default_dataset()

    validation = validate_dataset(raw_df)

    assert validation["is_valid"]

    cleaned_df, report = clean_dataset(raw_df)

    metadata = get_dataset_metadata(cleaned_df)

    features = get_recommended_features(cleaned_df)

    matrix = prepare_feature_matrix(
        cleaned_df,
        features
    )

    assert metadata["total_records"] == 200
    assert report["total_rows_removed"] == 0
    assert matrix.shape == (200, 2)
    assert np.isfinite(matrix.to_numpy()).all()


def test_complete_custom_dataset_pipeline():

    csv = StringIO(
        "CustomerID,Gender,Age,"
        "Annual Income (k$),SpendingScore (1-100)\n"
        "1,Male,25,30,40\n"
        "2,Female,35,60,70\n"
        "3,Male,45,90,80\n"
        "4,Female,-20,50,60\n"
        "2,Female,35,60,70\n"
    )

    raw_df = load_csv(csv)

    validation = validate_dataset(raw_df)

    assert validation["is_valid"] is False

    cleaned_df, report = clean_dataset(raw_df)

    assert len(cleaned_df) == 3
    assert report["invalid_rows_removed"] == 1
    assert report["duplicate_rows_removed"] == 1

    final_validation = validate_dataset(
        cleaned_df
    )

    assert final_validation["is_valid"]

    matrix = prepare_feature_matrix(
        cleaned_df,
        get_recommended_features(cleaned_df)
    )

    assert matrix.shape == (3, 2)


def test_incompatible_dataset_rejected():

    csv = StringIO(
        "Name,Salary\n"
        "Customer A,50000\n"
    )

    df = load_csv(csv)

    with pytest.raises(DatasetCleaningError):

        clean_dataset(df)
