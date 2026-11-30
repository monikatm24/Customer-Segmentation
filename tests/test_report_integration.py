
"""End-to-end integration tests for SegmentIQ reports."""

import json
from io import BytesIO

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

from src.report_config import (
    REPORT_TYPES,
    ANALYTICAL_REPORT_SECTIONS
)

from views.reports import (
    get_report_readiness,
    get_report_context_signature,
    generate_selected_report,
    ReportInterfaceError
)


@pytest.fixture(scope="module")
def dataset():

    raw = load_default_dataset()

    cleaned, _ = clean_dataset(raw)

    return cleaned


@pytest.fixture(scope="module")
def trained_model(dataset):

    return run_model_training(
        dataset,
        mode="manual",
        manual_k=5
    )


@pytest.fixture(scope="module")
def custom_dataset(dataset):

    return dataset.sample(
        n=60,
        random_state=42
    ).reset_index(drop=True)


@pytest.fixture(scope="module")
def custom_model(custom_dataset):

    return run_model_training(
        custom_dataset,
        mode="manual",
        manual_k=3
    )


@pytest.fixture(scope="module")
def all_reports(dataset, trained_model):

    return {
        (report_type, export_format):
            generate_selected_report(
                report_type,
                export_format,
                dataset,
                trained_model
            )

        for report_type, config in REPORT_TYPES.items()

        for export_format in config["formats"]
    }


def read_csv_report(report):

    return pd.read_csv(
        BytesIO(report["content"]),
        encoding="utf-8-sig"
    )


def test_default_dataset(dataset):

    assert len(dataset) == 200

    assert dataset.isna().sum().sum() == 0


def test_complete_report_generation(all_reports):

    assert len(all_reports) == 12

    for report in all_reports.values():

        assert report["status"] == "success"

        assert isinstance(report["content"], bytes)

        assert report["size_bytes"] > 0

        assert report["size_bytes"] == len(
            report["content"]
        )


def test_cleaned_customer_export(dataset, all_reports):

    exported = read_csv_report(
        all_reports[("customer_data", "csv")]
    )

    pd.testing.assert_frame_equal(
        exported,
        dataset,
        check_dtype=False
    )


def test_segmented_customer_export(
    dataset,
    trained_model,
    all_reports
):

    exported = read_csv_report(
        all_reports[("segmented_customers", "csv")]
    )

    assert len(exported) == len(dataset)

    assert exported["Cluster"].nunique() == 5

    assert exported["Segment Name"].notna().all()

    assert exported["Cluster"].tolist() == (
        trained_model["segmented_dataset"][
            "Cluster"
        ].tolist()
    )


def test_segment_summary_consistency(
    dataset,
    all_reports
):

    csv_report = read_csv_report(
        all_reports[("segment_summary", "csv")]
    )

    json_report = json.loads(
        all_reports[
            ("segment_summary", "json")
        ]["content"]
    )

    assert csv_report["Customers"].sum() == len(dataset)

    assert json_report["total_customers"] == len(dataset)

    assert json_report["total_segments"] == 5

    assert csv_report["Percentage"].sum() == (
        pytest.approx(100, abs=0.05)
    )


def test_model_evaluation_consistency(
    trained_model,
    all_reports
):

    payload = json.loads(
        all_reports[
            ("model_evaluation", "json")
        ]["content"]
    )

    for metric, value in payload["metrics"].items():

        assert value == pytest.approx(
            trained_model["metrics"][metric]
        )

    assert payload["training_configuration"][
        "selected_k"
    ] == 5


def test_business_report_consistency(
    dataset,
    all_reports
):

    payload = json.loads(
        all_reports[
            ("business_intelligence", "json")
        ]["content"]
    )

    assert payload["overview"][
        "total_customers"
    ] == len(dataset)

    assert len(payload["strategies"]) == 5

    assert sum(
        row["Customers"]
        for row in payload["opportunity_table"]
    ) == len(dataset)

    assert all(
        strategy["measurement_status"] == "Not measured"
        for strategy in payload["strategies"]
    )


def test_analytical_report_consistency(
    dataset,
    all_reports
):

    report = all_reports[
        ("analytical_report", "html")
    ]

    summary = report["summary"]

    assert report["total_sections"] == 12

    assert tuple(report["sections"]) == (
        ANALYTICAL_REPORT_SECTIONS
    )

    assert summary["customer_kpis"][
        "total_customers"
    ] == len(dataset)

    assert summary["segmentation"][
        "total_segments"
    ] == 5

    assert len(
        summary["business"]["strategies"]
    ) == 5


def test_custom_dataset_reports(
    custom_dataset,
    custom_model
):

    for report_type, config in REPORT_TYPES.items():

        result = generate_selected_report(
            report_type,
            config["formats"][0],
            custom_dataset,
            custom_model
        )

        assert result["status"] == "success"

        assert result["content"]

    result = generate_selected_report(
        "segmented_customers",
        "csv",
        custom_dataset,
        custom_model
    )

    exported = read_csv_report(result)

    assert len(exported) == 60

    assert exported["Cluster"].nunique() == 3


def test_three_feature_model(custom_dataset):

    features = [
        "Age",
        "Annual Income (k$)",
        "Spending Score (1-100)"
    ]

    model = run_model_training(
        custom_dataset,
        features=features,
        mode="manual",
        manual_k=3
    )

    result = generate_selected_report(
        "model_evaluation",
        "json",
        custom_dataset,
        model,
        selected_features=features
    )

    payload = json.loads(result["content"])

    configuration = payload[
        "training_configuration"
    ]

    assert configuration["total_features"] == 3

    assert configuration["features"] == features


def test_retrained_model_reports(
    custom_dataset,
    custom_model
):

    retrained = run_model_training(
        custom_dataset,
        mode="manual",
        manual_k=4
    )

    original_signature = get_report_context_signature(
        custom_dataset,
        custom_model
    )

    updated_signature = get_report_context_signature(
        custom_dataset,
        retrained
    )

    assert original_signature != updated_signature

    result = generate_selected_report(
        "segment_summary",
        "json",
        custom_dataset,
        retrained
    )

    payload = json.loads(result["content"])

    assert payload["total_segments"] == 4


def test_restored_model_reports(
    custom_dataset,
    custom_model,
    tmp_path
):

    model_path = tmp_path / "report_model.joblib"

    save_model(
        custom_model,
        path=model_path
    )

    artifact = load_model(
        path=model_path,
        trusted=True
    )

    restored = restore_model_results(
        artifact,
        custom_dataset,
        features=custom_model["features"]
    )

    for report_type, config in REPORT_TYPES.items():

        result = generate_selected_report(
            report_type,
            config["formats"][0],
            custom_dataset,
            restored
        )

        assert result["status"] == "success"

    evaluation = generate_selected_report(
        "model_evaluation",
        "json",
        custom_dataset,
        restored
    )

    payload = json.loads(evaluation["content"])

    assert payload["training_configuration"][
        "restored"
    ] is True

    assert payload["metrics"][
        "silhouette_score"
    ] == pytest.approx(
        custom_model["metrics"]["silhouette_score"]
    )


def test_stale_model_rejection(
    dataset,
    trained_model
):

    modified = dataset.copy(deep=True)

    modified.loc[0, "Age"] += 1

    readiness = get_report_readiness(
        modified,
        trained_model
    )

    assert readiness["has_model"] is False

    assert readiness["available_reports"] == [
        "customer_data"
    ]

    for report_type, config in REPORT_TYPES.items():

        if config["requires_model"]:

            with pytest.raises(ReportInterfaceError):

                generate_selected_report(
                    report_type,
                    config["formats"][0],
                    modified,
                    trained_model
                )


def test_report_generation_without_model(dataset):

    readiness = get_report_readiness(dataset)

    assert readiness["available_reports"] == [
        "customer_data"
    ]

    result = generate_selected_report(
        "customer_data",
        "csv",
        dataset
    )

    assert result["status"] == "success"

    assert len(read_csv_report(result)) == len(dataset)


def test_reports_do_not_modify_inputs(
    dataset,
    trained_model
):

    original_dataset = dataset.copy(deep=True)

    original_segmented = trained_model[
        "segmented_dataset"
    ].copy(deep=True)

    original_metrics = trained_model[
        "metrics"
    ].copy()

    for report_type, config in REPORT_TYPES.items():

        generate_selected_report(
            report_type,
            config["formats"][0],
            dataset,
            trained_model
        )

    pd.testing.assert_frame_equal(
        dataset,
        original_dataset
    )

    pd.testing.assert_frame_equal(
        trained_model["segmented_dataset"],
        original_segmented
    )

    assert trained_model["metrics"] == original_metrics
