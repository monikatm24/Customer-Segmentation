
"""Integration tests for the Business Intelligence module."""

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

from src.business_visualizations import (
    run_business_visualizations,
    export_business_chart_html
)


@pytest.fixture(scope="module")
def dataset():

    cleaned, _ = clean_dataset(
        load_default_dataset()
    )

    return cleaned


@pytest.fixture(scope="module")
def trained_model(dataset):

    return run_model_training(
        dataset,
        mode="manual",
        manual_k=5
    )


@pytest.fixture(scope="module")
def business_result(trained_model):

    return run_business_visualizations(
        trained_model["segmented_dataset"]
    )


def test_complete_business_pipeline(business_result):

    assert business_result["status"] == "success"

    assert business_result["total_charts"] == 6

    assert business_result["summary"][
        "total_opportunities"
    ] == 5


def test_actual_dataset_coverage(dataset, business_result):

    insights = business_result[
        "strategy_results"
    ]["insights"]

    assert insights["overview"][
        "total_customers"
    ] == len(dataset)

    assert insights["segment_insights"][
        "Customers"
    ].sum() == len(dataset)


def test_segment_consistency(business_result):

    strategies = business_result["strategy_results"]

    insights = strategies["insights"]["segment_insights"]

    strategy_table = strategies["strategy_table"]

    opportunity_table = business_result["opportunity_table"]

    assert set(insights["Cluster"]) == set(
        strategy_table["Cluster"]
    )

    assert set(insights["Cluster"]) == set(
        opportunity_table["Cluster"]
    )

    assert set(insights["Segment Name"]) == set(
        opportunity_table["Segment Name"]
    )


def test_marketing_customer_coverage(
    dataset,
    business_result
):

    summary = business_result[
        "strategy_results"
    ]["strategy_summary"]

    assert summary["Customers"].sum() == len(dataset)

    assert summary["Percentage"].sum() == pytest.approx(
        100,
        abs=0.1
    )


def test_priority_customer_coverage(
    dataset,
    business_result
):

    summary = business_result["priority_summary"]

    assert summary["Customers"].sum() == len(dataset)

    assert summary["Segments"].sum() == 5


def test_opportunity_scores_valid(business_result):

    table = business_result["opportunity_table"]

    assert table["Opportunity Score"].between(
        0, 100
    ).all()

    assert table[
        "Opportunity Score"
    ].is_monotonic_decreasing

    assert set(table["Priority"]).issubset(
        {"High", "Medium", "Low"}
    )


def test_score_components_consistent(business_result):

    table = business_result["opportunity_table"]

    totals = table[
        [
            "Share Contribution",
            "Income Contribution",
            "Spending Contribution"
        ]
    ].sum(axis=1)

    for total, score in zip(
        totals,
        table["Opportunity Score"]
    ):

        assert total == pytest.approx(
            score,
            abs=0.02
        )


def test_no_measured_business_outcomes(business_result):

    strategies = business_result[
        "strategy_results"
    ]["strategy_table"]

    assert (
        strategies["Measurement Status"] == "Not measured"
    ).all()

    assert "not probabilities" in (
        business_result["opportunity_disclaimer"]
    )


def test_all_chart_exports(business_result):

    for figure in business_result["charts"].values():

        html = export_business_chart_html(figure)

        assert "<html>" in html

        assert "Plotly.newPlot" in html


def test_training_data_not_modified(trained_model):

    dataset = trained_model["segmented_dataset"]

    original = dataset.copy(deep=True)

    run_business_visualizations(dataset)

    pd.testing.assert_frame_equal(
        dataset,
        original
    )


def test_business_reproducibility(
    trained_model,
    business_result
):

    repeated = run_business_visualizations(
        trained_model["segmented_dataset"]
    )

    pd.testing.assert_frame_equal(
        business_result["opportunity_table"],
        repeated["opportunity_table"]
    )


def test_custom_dataset(dataset):

    custom = dataset.sample(
        n=min(50, len(dataset)),
        random_state=42
    ).reset_index(drop=True)

    trained = run_model_training(
        custom,
        mode="manual",
        manual_k=3
    )

    result = run_business_visualizations(
        trained["segmented_dataset"]
    )

    assert result["status"] == "success"

    assert result["summary"][
        "total_opportunities"
    ] == 3

    assert result["opportunity_table"][
        "Customers"
    ].sum() == len(custom)


def test_three_feature_model(dataset):

    trained = run_model_training(
        dataset,
        features=[
            "Age",
            "Annual Income (k$)",
            "Spending Score (1-100)"
        ],
        mode="manual",
        manual_k=4
    )

    result = run_business_visualizations(
        trained["segmented_dataset"]
    )

    assert result["status"] == "success"

    assert result["summary"][
        "total_opportunities"
    ] == 4

    assert result["total_charts"] == 6


def test_restored_model_integration(
    dataset,
    trained_model,
    business_result,
    tmp_path
):

    path = tmp_path / "business_model.joblib"

    save_model(
        trained_model,
        path=path
    )

    artifact = load_model(
        path=path,
        trusted=True
    )

    restored = restore_model_results(
        artifact,
        dataset,
        features=trained_model["features"]
    )

    result = run_business_visualizations(
        restored["segmented_dataset"]
    )

    pd.testing.assert_frame_equal(
        business_result["opportunity_table"],
        result["opportunity_table"]
    )


def test_business_after_retraining(dataset):

    trained = run_model_training(
        dataset,
        mode="manual",
        manual_k=3
    )

    result = run_business_visualizations(
        trained["segmented_dataset"]
    )

    assert result["summary"][
        "total_opportunities"
    ] == 3

    assert len(result["opportunity_table"]) == 3

    assert result["priority_summary"][
        "Customers"
    ].sum() == len(dataset)
