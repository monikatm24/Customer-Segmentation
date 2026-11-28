
import pandas as pd
import pytest

from src.data_loader import load_default_dataset
from src.validation import validate_dataset


def test_valid_default_dataset():

    result = validate_dataset(
        load_default_dataset()
    )

    assert result["is_valid"] is True
    assert result["total_invalid_values"] == 0
    assert result["total_missing_values"] == 0


def test_missing_required_column():

    df = load_default_dataset().drop(
        columns=["Age"]
    )

    result = validate_dataset(df)

    assert result["is_valid"] is False
    assert "Age" in result["missing_columns"]


def test_missing_value():

    df = load_default_dataset().copy()

    df.loc[0, "Age"] = None

    result = validate_dataset(df)

    assert result["is_valid"] is False
    assert result["missing_values"]["Age"] == 1


@pytest.mark.parametrize(
    "column, value",
    [
        ("Age", -25),
        ("Age", 150),
        ("Annual Income (k$)", -50),
        ("Spending Score (1-100)", 150),
        ("CustomerID", 0)
    ]
)
def test_invalid_numeric_values(column, value):

    df = load_default_dataset().copy()

    df.loc[0, column] = value

    result = validate_dataset(df)

    assert result["is_valid"] is False
    assert result["invalid_numeric_values"][column] == 1


def test_invalid_gender():

    df = load_default_dataset().copy()

    df.loc[0, "Gender"] = "Invalid"

    result = validate_dataset(df)

    assert result["is_valid"] is False
    assert result["invalid_gender_values"] == 1


def test_duplicate_record():

    df = load_default_dataset()

    df = pd.concat(
        [df, df.iloc[[0]]],
        ignore_index=True
    )

    result = validate_dataset(df)

    assert result["duplicate_records"] == 1
    assert result["is_valid"] is False


def test_duplicate_customer_id():

    df = load_default_dataset().copy()

    df.loc[1, "CustomerID"] = df.loc[0, "CustomerID"]

    result = validate_dataset(df)

    assert result["duplicate_customer_ids"] == 1
    assert result["is_valid"] is False


def test_empty_dataset():

    df = load_default_dataset().iloc[0:0]

    result = validate_dataset(df)

    assert result["is_valid"] is False
    assert len(result["errors"]) > 0
