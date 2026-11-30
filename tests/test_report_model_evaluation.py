
"""Tests for model evaluation reports."""

import json
from datetime import datetime, timezone
from io import BytesIO

import pandas as pd
import pytest

from src.model_training import run_model_training
from src.report_config import ReportConfigError

from src.report_model_evaluation import (
    ModelReportError,
    prepare_model_evaluation,
    build_model_report_table,
    run_model_evaluation_report
)


@pytest.fixture(scope="module")
def dataset():

    return pd.DataFrame({
        "CustomerID": range(1, 10),

        "Gender": ["Male", "Female", "Male"] * 3,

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
def trained_model(dataset):

    return run_model_training(
        dataset,
        mode="manual",
        manual_k=3
    )


@pytest.fixture(scope="module")
def summary(dataset, trained_model):

    return prepare_model_evaluation(
        dataset,
        trained_model
    )


@pytest.fixture(scope="module")
def reports(dataset, trained_model):

    return {
        export_format: run_model_evaluation_report(
            dataset,
            trained_model,
            export_format=export_format
        )
        for export_format in ("csv", "json", "txt")
    }


def test_actual_model_metrics(summary, trained_model):

    assert len(summary["metrics"]) == 4

    for name, value in summary["metrics"].items():

        assert value == pytest.approx(
            trained_model["metrics"][name]
        )


def test_metric_table(summary):

    table = summary["metric_table"]

    assert len(table) == 4

    assert list(table.columns) == [
        "Metric",
        "Value",
        "Interpretation"
    ]


def test_training_configuration(summary):

    training = summary["training_summary"]

    assert training["selected_k"] == 3

    assert training["training_samples"] == 9

    assert training["total_features"] == 2

    assert training["training_mode"] == "manual"


def test_quality_summary(summary):

    quality = summary["quality_summary"]

    assert -1 <= quality["silhouette_score"] <= 1

    assert (
        0 <= quality["negative_silhouette_percentage"] <= 100
    )


def test_report_table(summary):

    table = build_model_report_table(summary)

    assert set(table["Category"]) >= {
        "Model Evaluation",
        "Training Configuration",
        "Cluster Quality",
        "Evaluation Note"
    }


@pytest.mark.parametrize(
    "export_format",
    ["csv", "json", "txt"]
)
def test_report_metadata(reports, export_format):

    report = reports[export_format]

    assert report["status"] == "success"

    assert report["report_type"] == "model_evaluation"

    assert report["format"] == export_format

    assert report["filename"].endswith(
        f".{export_format}"
    )

    assert isinstance(report["content"], bytes)

    assert report["size_bytes"] == len(
        report["content"]
    )


def test_csv_content(reports):

    table = pd.read_csv(
        BytesIO(reports["csv"]["content"]),
        encoding="utf-8-sig"
    )

    assert "Silhouette Score" in table["Metric"].values

    assert "Inertia (WCSS)" in table["Metric"].values

    assert "Classification Accuracy" in table["Metric"].values


def test_csv_encoding(reports):

    assert reports["csv"]["content"].startswith(
        b"\xef\xbb\xbf"
    )

    assert reports["csv"]["mime"] == "text/csv"


def test_json_content(reports, trained_model):

    payload = json.loads(
        reports["json"]["content"]
    )

    assert payload["training_configuration"][
        "selected_k"
    ] == 3

    assert payload["metrics"][
        "silhouette_score"
    ] == pytest.approx(
        trained_model["metrics"]["silhouette_score"]
    )


def test_json_limitations(reports):

    payload = json.loads(
        reports["json"]["content"]
    )

    assert payload["limitations"]

    assert payload["disclaimer"]

    assert "Classification accuracy is not applicable" in (
        payload["evaluation_note"]
    )


def test_text_content(reports):

    text = reports["txt"]["content"].decode("utf-8")

    assert "MODEL EVALUATION REPORT" in text

    assert "TRAINING CONFIGURATION" in text

    assert "Silhouette Score" in text

    assert "CLUSTER QUALITY" in text

    assert "LIMITATIONS" in text


def test_report_filename(dataset, trained_model):

    timestamp = datetime(
        2026, 12, 1, 10, 30,
        tzinfo=timezone.utc
    )

    report = run_model_evaluation_report(
        dataset,
        trained_model,
        export_format="json",
        timestamp=timestamp
    )

    assert report["filename"] == (
        "segmentiq_model_evaluation_20261201_103000.json"
    )

    assert report["generated_at"] == timestamp.isoformat()


def test_report_preview(reports):

    assert len(reports["csv"]["preview"]) == 10


def test_missing_model(dataset):

    with pytest.raises(ModelReportError):

        run_model_evaluation_report(
            dataset,
            None
        )


def test_stale_model(dataset, trained_model):

    modified = dataset.copy()

    modified.loc[0, "Age"] = 30

    with pytest.raises(ModelReportError):

        run_model_evaluation_report(
            modified,
            trained_model
        )


def test_feature_mismatch(dataset, trained_model):

    with pytest.raises(ModelReportError):

        run_model_evaluation_report(
            dataset,
            trained_model,
            selected_features=[
                "Age",
                "Annual Income (k$)"
            ]
        )


@pytest.mark.parametrize(
    "export_format",
    ["html", "invalid"]
)
def test_unsupported_format(
    dataset,
    trained_model,
    export_format
):

    with pytest.raises(ReportConfigError):

        run_model_evaluation_report(
            dataset,
            trained_model,
            export_format=export_format
        )


def test_missing_metric(dataset, trained_model):

    model = {
        **trained_model,
        "metrics": {
            **trained_model["metrics"]
        }
    }

    model["metrics"].pop("silhouette_score")

    report = run_model_evaluation_report(
        dataset,
        model,
        export_format="json"
    )

    payload = json.loads(report["content"])

    assert payload["metrics"]["silhouette_score"] is None


def test_restored_model_flag(dataset, trained_model):

    model = {
        **trained_model,
        "restored": True
    }

    summary = prepare_model_evaluation(
        dataset,
        model
    )

    assert summary["training_summary"]["restored"] is True


def test_inputs_not_modified(dataset, trained_model):

    original_dataset = dataset.copy(deep=True)

    original_metrics = trained_model["metrics"].copy()

    run_model_evaluation_report(
        dataset,
        trained_model
    )

    pd.testing.assert_frame_equal(
        dataset,
        original_dataset
    )

    assert trained_model["metrics"] == original_metrics
