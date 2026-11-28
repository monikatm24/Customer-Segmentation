
from io import StringIO

import pandas as pd
import pytest

from src.data_loader import (
    load_default_dataset,
    load_csv,
    standardize_columns,
    get_dataset_metadata,
    DatasetLoadError,
    EXPECTED_COLUMNS
)


def test_default_dataset_shape():

    df = load_default_dataset()

    assert df.shape == (200, 5)


def test_default_dataset_columns():

    df = load_default_dataset()

    assert df.columns.tolist() == EXPECTED_COLUMNS


def test_column_standardization():

    df = pd.DataFrame({
        "Customer ID": [1],
        "AnnualIncome (k$)": [50],
        "SpendingScore (1-100)": [60]
    })

    result = standardize_columns(df)

    assert "CustomerID" in result.columns
    assert "Annual Income (k$)" in result.columns
    assert "Spending Score (1-100)" in result.columns


def test_duplicate_column_names():

    df = pd.DataFrame({
        "CustomerID": [1],
        "Customer ID": [2]
    })

    with pytest.raises(DatasetLoadError):

        standardize_columns(df)


def test_custom_csv_loading():

    csv = StringIO(
        "CustomerID,Gender,Age,"
        "Annual Income (k$),Spending Score (1-100)\n"
        "1,Male,25,50,60\n"
    )

    df = load_csv(csv)

    assert df.shape == (1, 5)
    assert df.iloc[0]["Age"] == 25


def test_empty_csv():

    with pytest.raises(DatasetLoadError):

        load_csv(StringIO(""))


def test_missing_file(tmp_path):

    missing_file = tmp_path / "missing.csv"

    with pytest.raises(DatasetLoadError):

        load_csv(missing_file)


def test_dataset_metadata():

    metadata = get_dataset_metadata(
        load_default_dataset()
    )

    assert metadata["total_records"] == 200
    assert metadata["total_columns"] == 5
    assert metadata["missing_values"] == 0
    assert metadata["duplicate_records"] == 0
