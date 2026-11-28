
import pandas as pd
import pytest

from src.data_loader import load_default_dataset

from src.preprocessing import (
    clean_dataset,
    DatasetCleaningError
)


def test_clean_default_dataset():

    df, report = clean_dataset(
        load_default_dataset()
    )

    assert df.shape == (200, 5)
    assert report["total_rows_removed"] == 0
    assert report["retention_percentage"] == 100.0
    assert report["final_validation"]["is_valid"]


def test_remove_missing_record():

    df = load_default_dataset().copy()

    df.loc[0, "Age"] = None

    cleaned, report = clean_dataset(df)

    assert len(cleaned) == 199
    assert report["missing_rows_removed"] == 1


def test_remove_invalid_record():

    df = load_default_dataset().copy()

    df.loc[0, "Age"] = -25

    cleaned, report = clean_dataset(df)

    assert len(cleaned) == 199
    assert report["invalid_rows_removed"] == 1


def test_remove_duplicate_record():

    df = load_default_dataset()

    df = pd.concat(
        [df, df.iloc[[0]]],
        ignore_index=True
    )

    cleaned, report = clean_dataset(df)

    assert len(cleaned) == 200
    assert report["duplicate_rows_removed"] == 1


def test_remove_conflicting_customer_ids():

    df = load_default_dataset().copy()

    df.loc[1, "CustomerID"] = df.loc[0, "CustomerID"]

    cleaned, report = clean_dataset(df)

    assert len(cleaned) == 198
    assert report["duplicate_id_rows_removed"] == 2


def test_normalize_gender():

    df = load_default_dataset().copy()

    df.loc[0, "Gender"] = "  mAlE  "

    cleaned, report = clean_dataset(df)

    assert cleaned.loc[0, "Gender"] == "Male"
    assert report["total_rows_removed"] == 0


def test_original_dataset_unchanged():

    df = load_default_dataset().copy()

    df.loc[0, "Age"] = -25

    original = df.copy(deep=True)

    clean_dataset(df)

    pd.testing.assert_frame_equal(
        df,
        original
    )


def test_reject_missing_required_column():

    df = load_default_dataset().drop(
        columns=["Gender"]
    )

    with pytest.raises(DatasetCleaningError):

        clean_dataset(df)


def test_reject_dataset_with_no_valid_records():

    df = load_default_dataset().copy()

    df["Age"] = -1

    with pytest.raises(DatasetCleaningError):

        clean_dataset(df)


def test_multiple_cleaning_operations():

    df = load_default_dataset().copy()

    df.loc[0, "Age"] = -25
    df.loc[1, "Spending Score (1-100)"] = 150
    df.loc[2, "Annual Income (k$)"] = None
    df.loc[3, "Gender"] = "Invalid"

    df = pd.concat(
        [df, df.iloc[[4]]],
        ignore_index=True
    )

    cleaned, report = clean_dataset(df)

    assert cleaned.shape == (196, 5)
    assert report["original_records"] == 201
    assert report["missing_rows_removed"] == 1
    assert report["invalid_rows_removed"] == 3
    assert report["duplicate_rows_removed"] == 1
    assert report["total_rows_removed"] == 5
    assert report["retention_percentage"] == 97.51
    assert report["final_validation"]["is_valid"]
