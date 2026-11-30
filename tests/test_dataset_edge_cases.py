
"""Additional dataset edge-case tests."""

from io import BytesIO, StringIO

import pytest

from src.data_loader import (
    load_csv,
    DatasetLoadError
)


@pytest.mark.parametrize("header", [
    "CustomerID,Age,Age",
    "CustomerID,Age, Age",
    "CustomerID,Gender,Gender"
])
def test_duplicate_headers(header):

    source = StringIO(
        header + "\n1,20,30\n"
    )

    with pytest.raises(
        DatasetLoadError,
        match="Duplicate column"
    ):
        load_csv(source)


def test_duplicate_binary_headers():

    source = BytesIO(
        b"CustomerID,Age,Age\n1,20,30\n"
    )

    with pytest.raises(
        DatasetLoadError,
        match="Duplicate column"
    ):
        load_csv(source)


def test_empty_column_name():

    source = StringIO(
        "CustomerID,,Age\n1,Male,25\n"
    )

    with pytest.raises(
        DatasetLoadError,
        match="empty column names"
    ):
        load_csv(source)


def test_valid_headers():

    source = StringIO(
        "CustomerID,Gender,Age,"
        "Annual Income (k$),"
        "Spending Score (1-100)\n"
        "1,Male,25,50,60\n"
    )

    result = load_csv(source)

    assert result.shape == (1, 5)


def test_utf8_bom():

    source = BytesIO(
        "\ufeffCustomerID,Age\n1,25\n"
        .encode("utf-8")
    )

    result = load_csv(source)

    assert result.columns.tolist() == [
        "CustomerID", "Age"
    ]


def test_duplicate_headers_from_path(tmp_path):

    path = tmp_path / "duplicate.csv"

    path.write_text(
        "CustomerID,Age,Age\n1,20,30\n",
        encoding="utf-8"
    )

    with pytest.raises(
        DatasetLoadError,
        match="Duplicate column"
    ):
        load_csv(path)
