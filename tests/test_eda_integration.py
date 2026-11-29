
from io import StringIO

import pandas as pd
import pytest
import plotly.graph_objects as go

from streamlit.testing.v1 import AppTest

from src.data_loader import (
    load_csv,
    load_default_dataset,
    get_dataset_metadata,
    DEFAULT_CLUSTERING_FEATURES
)

from src.validation import validate_dataset
from src.preprocessing import clean_dataset

from src.feature_selection import (
    prepare_feature_matrix
)

from src.filters import (
    get_filter_options,
    filter_customers,
    get_filter_summary
)

from src.eda import (
    get_customer_overview,
    get_descriptive_statistics,
    get_gender_distribution,
    get_age_distribution
)

from src.visualizations import (
    create_age_histogram,
    create_gender_donut,
    create_age_group_chart,
    create_age_gender_boxplot,
    create_gender_spending_chart,
    create_income_histogram,
    create_spending_histogram,
    create_income_spending_scatter,
    create_income_gender_boxplot,
    create_spending_gender_boxplot,
    create_age_spending_chart
)

from src.relationships import (
    create_correlation_heatmap,
    create_scatter_matrix,
    create_age_income_scatter,
    create_age_spending_scatter,
    get_relationship_summary
)


# ========================================
# Synthetic customer dataset
# ========================================

@pytest.fixture
def sample_customers():

    return pd.DataFrame({
        "CustomerID": [1, 2, 3, 4, 5, 6],

        "Gender": [
            "Male",
            "Female",
            "Male",
            "Female",
            "Male",
            "Female"
        ],

        "Age": [22, 28, 35, 42, 50, 60],

        "Annual Income (k$)": [
            25, 45, 60, 80, 95, 110
        ],

        "Spending Score (1-100)": [
            40, 75, 50, 85, 20, 65
        ]
    })


# ========================================
# Register all 15 EDA chart functions
# ========================================

ALL_CHART_FUNCTIONS = [
    create_age_histogram,
    create_gender_donut,
    create_age_group_chart,
    create_age_gender_boxplot,
    create_gender_spending_chart,
    create_income_histogram,
    create_spending_histogram,
    create_income_spending_scatter,
    create_income_gender_boxplot,
    create_spending_gender_boxplot,
    create_age_spending_chart,
    create_correlation_heatmap,
    create_scatter_matrix,
    create_age_income_scatter,
    create_age_spending_scatter
]


# ========================================
# Test 1: Default dataset to EDA pipeline
# ========================================

def test_default_dataset_eda_pipeline():

    raw_df = load_default_dataset()

    validation = validate_dataset(raw_df)

    assert validation["is_valid"]

    cleaned_df, report = clean_dataset(raw_df)

    overview = get_customer_overview(
        cleaned_df
    )

    assert len(raw_df) == 200

    assert len(cleaned_df) == 200

    assert report["final_records"] == 200

    assert overview["total_customers"] == 200


# ========================================
# Test 2: Uploaded CSV to EDA pipeline
# ========================================

def test_uploaded_csv_eda_pipeline(
    sample_customers
):

    csv_file = StringIO(
        sample_customers.to_csv(index=False)
    )

    loaded_df = load_csv(csv_file)

    validation = validate_dataset(
        loaded_df
    )

    assert validation["is_valid"]

    cleaned_df, report = clean_dataset(
        loaded_df
    )

    overview = get_customer_overview(
        cleaned_df
    )

    assert report["final_records"] == 6

    assert overview["total_customers"] == 6

    assert overview["average_age"] == (
        pytest.approx(39.5)
    )


# ========================================
# Test 3: Dirty dataset to clean analytics
# ========================================

def test_dirty_dataset_eda_pipeline(
    sample_customers
):

    dirty_df = pd.concat(
        [
            sample_customers,
            sample_customers.iloc[[0]]
        ],
        ignore_index=True
    )

    dirty_df.loc[1, "Age"] = 150

    cleaned_df, report = clean_dataset(
        dirty_df
    )

    assert len(dirty_df) == 7

    assert len(cleaned_df) == 5

    assert report["total_rows_removed"] == 2

    assert report["invalid_rows_removed"] == 1

    assert report["duplicate_rows_removed"] == 1

    overview = get_customer_overview(
        cleaned_df
    )

    assert overview["total_customers"] == 5

    assert cleaned_df["Age"].max() <= 120


# ========================================
# Test 4: Metadata and EDA consistency
# ========================================

def test_metadata_eda_consistency(
    sample_customers
):

    cleaned_df, report = clean_dataset(
        sample_customers
    )

    metadata = get_dataset_metadata(
        cleaned_df
    )

    overview = get_customer_overview(
        cleaned_df
    )

    assert metadata["total_records"] == (
        overview["total_customers"]
    )

    assert overview["total_customers"] == (
        report["final_records"]
    )


# ========================================
# Test 5: Filtered overview accuracy
# ========================================

def test_filtered_overview_integration(
    sample_customers
):

    filtered = filter_customers(
        sample_customers,
        genders=["Female"],
        age_range=(22, 42)
    )

    overview = get_customer_overview(
        filtered
    )

    summary = get_filter_summary(
        sample_customers,
        filtered
    )

    assert overview["total_customers"] == 2

    assert summary["matching_customers"] == 2

    assert overview["average_age"] == 35

    assert overview["average_income"] == 62.5

    assert overview["average_spending_score"] == 80


# ========================================
# Test 6: Filtered gender statistics
# ========================================

def test_filtered_gender_integration(
    sample_customers
):

    filtered = filter_customers(
        sample_customers,
        genders=["Female"]
    )

    distribution = get_gender_distribution(
        filtered
    )

    figure = create_gender_donut(filtered)

    trace = figure.data[0]

    chart_values = dict(
        zip(trace.labels, trace.values)
    )

    assert distribution.iloc[0]["Customers"] == 3

    assert chart_values == {"Female": 3}

    assert distribution["Customers"].sum() == (
        sum(chart_values.values())
    )


# ========================================
# Test 7: Age group consistency
# ========================================

def test_age_group_integration(
    sample_customers
):

    filtered = filter_customers(
        sample_customers,
        age_range=(22, 42)
    )

    distribution = get_age_distribution(
        filtered
    )

    figure = create_age_group_chart(
        filtered
    )

    chart_count = sum(
        sum(trace.x)
        for trace in figure.data
    )

    assert len(filtered) == 4

    assert distribution["Customers"].sum() == 4

    assert chart_count == 4


# ========================================
# Test 8: Descriptive statistics consistency
# ========================================

def test_filtered_statistics_integration(
    sample_customers
):

    filtered = filter_customers(
        sample_customers,
        genders=["Female"]
    )

    statistics = get_descriptive_statistics(
        filtered
    )

    overview = get_customer_overview(
        filtered
    )

    statistics = statistics.set_index(
        "Feature"
    )

    assert statistics["Count"].eq(3).all()

    assert statistics.loc["Age", "Mean"] == (
        overview["average_age"]
    )

    assert statistics.loc[
        "Annual Income (k$)",
        "Mean"
    ] == overview["average_income"]

    assert statistics.loc[
        "Spending Score (1-100)",
        "Mean"
    ] == overview["average_spending_score"]


# ========================================
# Tests 9-23: All 15 charts after filtering
# ========================================

@pytest.mark.parametrize(
    "chart_function",
    ALL_CHART_FUNCTIONS,
    ids=[
        function.__name__
        for function in ALL_CHART_FUNCTIONS
    ]
)
def test_complete_filtered_chart_pipeline(
    sample_customers,
    chart_function
):

    cleaned_df, _ = clean_dataset(
        sample_customers
    )

    filtered = filter_customers(
        cleaned_df,
        genders=["Female"],
        age_range=(22, 42)
    )

    assert len(filtered) == 2

    figure = chart_function(filtered)

    assert isinstance(figure, go.Figure)

    assert len(figure.data) > 0


# ========================================
# Test 24: Scatter plot data consistency
# ========================================

def test_filtered_scatter_integration(
    sample_customers
):

    filtered = filter_customers(
        sample_customers,
        income_range=(45, 95)
    )

    figure = create_income_spending_scatter(
        filtered
    )

    chart_points = []

    for trace in figure.data:

        chart_points.extend(
            zip(trace.x, trace.y)
        )

    expected_points = list(zip(
        filtered["Annual Income (k$)"],
        filtered["Spending Score (1-100)"]
    ))

    assert len(chart_points) == len(filtered)

    assert sorted(chart_points) == sorted(
        expected_points
    )


# ========================================
# Test 25: Single customer relationship flow
# ========================================

def test_single_customer_relationship_flow(
    sample_customers
):

    filtered = filter_customers(
        sample_customers,
        age_range=(22, 22)
    )

    assert len(filtered) == 1

    overview = get_customer_overview(
        filtered
    )

    summary = get_relationship_summary(
        filtered
    )

    assert overview["total_customers"] == 1

    assert len(summary) == 3

    assert summary[
        "Correlation"
    ].isna().all()

    assert summary[
        "Interpretation"
    ].eq("Undefined correlation").all()


# ========================================
# Test 26: Empty filter result
# ========================================

def test_empty_filter_pipeline(
    sample_customers
):

    filtered = filter_customers(
        sample_customers,
        genders=[]
    )

    summary = get_filter_summary(
        sample_customers,
        filtered
    )

    assert filtered.empty

    assert summary["matching_customers"] == 0

    assert summary["matching_percentage"] == 0

    relationships = get_relationship_summary(
        filtered
    )

    assert relationships.empty

    for chart_function in ALL_CHART_FUNCTIONS:

        figure = chart_function(filtered)

        assert isinstance(figure, go.Figure)

        assert len(figure.data) == 0


# ========================================
# Test 27: Filtered CSV round trip
# ========================================

def test_filtered_csv_export(
    sample_customers
):

    filtered = filter_customers(
        sample_customers,
        genders=["Female"],
        age_range=(22, 42)
    )

    csv_data = filtered.to_csv(
        index=False
    ).encode("utf-8")

    exported_df = load_csv(
        StringIO(csv_data.decode("utf-8"))
    )

    assert len(exported_df) == 2

    assert exported_df[
        "CustomerID"
    ].tolist() == [2, 4]

    pd.testing.assert_frame_equal(
        filtered.reset_index(drop=True),
        exported_df.reset_index(drop=True),
        check_dtype=False
    )


# ========================================
# Test 28: CSV export without matches
# ========================================

def test_empty_csv_export(
    sample_customers
):

    filtered = filter_customers(
        sample_customers,
        genders=[]
    )

    csv_data = filtered.to_csv(index=False)

    exported_df = pd.read_csv(
        StringIO(csv_data)
    )

    assert exported_df.empty

    assert exported_df.columns.tolist() == (
        sample_customers.columns.tolist()
    )


# ========================================
# Test 29: EDA and training independence
# ========================================

def test_eda_training_independence(
    sample_customers
):

    cleaned_df, _ = clean_dataset(
        sample_customers
    )

    original_df = cleaned_df.copy(
        deep=True
    )

    original_matrix = prepare_feature_matrix(
        cleaned_df,
        DEFAULT_CLUSTERING_FEATURES
    )

    filtered = filter_customers(
        cleaned_df,
        genders=["Female"]
    )

    get_customer_overview(filtered)

    get_relationship_summary(filtered)

    for chart_function in ALL_CHART_FUNCTIONS:

        chart_function(filtered)

    final_matrix = prepare_feature_matrix(
        cleaned_df,
        DEFAULT_CLUSTERING_FEATURES
    )

    assert len(filtered) == 3

    assert len(cleaned_df) == 6

    assert len(final_matrix) == 6

    pd.testing.assert_frame_equal(
        cleaned_df,
        original_df
    )

    pd.testing.assert_frame_equal(
        original_matrix,
        final_matrix
    )


# ========================================
# Test 30: Custom dataset filter options
# ========================================

def test_custom_dataset_filter_integration(
    sample_customers
):

    custom_df = sample_customers.iloc[
        [1, 3, 5]
    ].reset_index(drop=True)

    options = get_filter_options(
        custom_df
    )

    assert options["genders"] == ["Female"]

    assert options["age_range"] == (28, 60)

    assert options["income_range"] == (45, 110)

    filtered = filter_customers(
        custom_df,
        genders=options["genders"],
        age_range=options["age_range"],
        income_range=options["income_range"],
        spending_range=options["spending_range"]
    )

    assert len(filtered) == 3


# ========================================
# Streamlit application testing helper
# ========================================

def create_eda_app():

    return AppTest.from_string(
        """
from views.eda import render

render()
""",
        default_timeout=60
    )


def create_loaded_eda_app():

    return AppTest.from_string(
        """
import streamlit as st

from src.data_loader import (
    load_default_dataset,
    get_dataset_metadata
)

from src.validation import validate_dataset
from src.preprocessing import clean_dataset

from src.session_manager import (
    initialize_session,
    has_dataset,
    save_dataset
)

from views.eda import render

initialize_session()

if not st.session_state.get(
    "_integration_dataset_initialized",
    False
):

    raw_df = load_default_dataset()

    cleaned_df, cleaning_report = clean_dataset(
        raw_df
    )

    save_dataset(
        raw_df,
        cleaned_df,
        "Default Mall Customers Dataset",
        get_dataset_metadata(cleaned_df),
        validate_dataset(raw_df),
        cleaning_report
    )

    st.session_state[
        "_integration_dataset_initialized"
    ] = True

render()
""",
        default_timeout=60
    )


# ========================================
# Test 31: EDA without a dataset
# ========================================

def test_eda_without_dataset():

    app = create_eda_app().run()

    assert len(app.exception) == 0

    assert any(
        button.label == "Go to Dataset Management"
        for button in app.button
    )


# ========================================
# Test 32: EDA with a loaded dataset
# ========================================

def test_eda_with_dataset():

    app = create_loaded_eda_app().run()

    assert len(app.exception) == 0

    assert len(
        app.session_state["cleaned_dataset"]
    ) == 200

    tab_labels = [
        tab.label
        for tab in app.tabs
    ]

    assert tab_labels == [
        "Demographics",
        "Income & Spending",
        "Feature Relationships",
        "Statistics & Records"
    ]


# ========================================
# Test 33: All EDA charts rendered
# ========================================

def test_eda_all_charts_rendered():

    app = create_loaded_eda_app().run()

    assert len(app.exception) == 0

    charts = app.get("plotly_chart")

    assert len(charts) == 15


# ========================================
# Test 34: Initial filter session state
# ========================================

def test_initial_filter_session_state():

    app = create_loaded_eda_app().run()

    assert len(app.exception) == 0

    filters = app.session_state[
        "eda_applied_filters"
    ]

    customers = app.session_state[
        "cleaned_dataset"
    ]

    options = get_filter_options(
        customers
    )

    assert filters["genders"] == (
        options["genders"]
    )

    assert filters["age_range"] == (
        options["age_range"]
    )

    assert filters["income_range"] == (
        options["income_range"]
    )

    assert filters["spending_range"] == (
        options["spending_range"]
    )


# ========================================
# Test 35: Apply customer filters
# ========================================

def test_apply_filters_in_interface():

    app = create_loaded_eda_app().run()

    app.multiselect(
        key="eda_gender_widget"
    ).set_value(["Female"])

    apply_button = next(
        button
        for button in app.button
        if button.label == "Apply Filters"
    )

    apply_button.click().run()

    assert len(app.exception) == 0

    filters = app.session_state[
        "eda_applied_filters"
    ]

    assert filters["genders"] == ["Female"]

    customers = app.session_state[
        "cleaned_dataset"
    ]

    expected_count = int(
        customers["Gender"].eq("Female").sum()
    )

    matching_metric = next(
        metric
        for metric in app.metric
        if metric.label == "Matching Customers"
    )

    assert int(
        matching_metric.value
    ) == expected_count

    assert len(customers) == 200


# ========================================
# Test 36: Filter state persists on rerun
# ========================================

def test_filter_state_persistence():

    app = create_loaded_eda_app().run()

    app.multiselect(
        key="eda_gender_widget"
    ).set_value(["Female"])

    next(
        button
        for button in app.button
        if button.label == "Apply Filters"
    ).click().run()

    app.run()

    assert len(app.exception) == 0

    assert app.session_state[
        "eda_applied_filters"
    ]["genders"] == ["Female"]


# ========================================
# Test 37: Reset filters in interface
# ========================================

def test_reset_filters_in_interface():

    app = create_loaded_eda_app().run()

    app.multiselect(
        key="eda_gender_widget"
    ).set_value(["Female"])

    next(
        button
        for button in app.button
        if button.label == "Apply Filters"
    ).click().run()

    app.button(
        key="eda_reset_filters"
    ).click().run()

    assert len(app.exception) == 0

    customers = app.session_state[
        "cleaned_dataset"
    ]

    expected_options = get_filter_options(
        customers
    )

    assert app.session_state[
        "eda_applied_filters"
    ] == expected_options

    matching_metric = next(
        metric
        for metric in app.metric
        if metric.label == "Matching Customers"
    )

    assert int(matching_metric.value) == 200


# ========================================
# Test 38: Empty filter selection in UI
# ========================================

def test_empty_filter_selection_interface():

    app = create_loaded_eda_app().run()

    app.multiselect(
        key="eda_gender_widget"
    ).set_value([])

    next(
        button
        for button in app.button
        if button.label == "Apply Filters"
    ).click().run()

    assert len(app.exception) == 0

    assert len(app.get("plotly_chart")) == 0

    matching_metric = next(
        metric
        for metric in app.metric
        if metric.label == "Matching Customers"
    )

    assert int(matching_metric.value) == 0

    assert any(
        "No customers match" in warning.value
        for warning in app.warning
    )


# ========================================
# Test 39: Single customer selection in UI
# ========================================

def test_single_customer_selection_interface():

    app = create_loaded_eda_app().run()

    customers = app.session_state[
        "cleaned_dataset"
    ]

    unique_customer = None

    for _, customer in customers.iterrows():

        matching = customers[
            customers["Gender"].eq(
                customer["Gender"]
            )
            & customers["Age"].eq(
                customer["Age"]
            )
            & customers["Annual Income (k$)"].eq(
                customer["Annual Income (k$)"]
            )
            & customers["Spending Score (1-100)"].eq(
                customer["Spending Score (1-100)"]
            )
        ]

        if len(matching) == 1:

            unique_customer = customer

            break

    assert unique_customer is not None

    app.multiselect(
        key="eda_gender_widget"
    ).set_value([
        unique_customer["Gender"]
    ])

    age = float(unique_customer["Age"])

    income = float(
        unique_customer["Annual Income (k$)"]
    )

    spending = float(
        unique_customer["Spending Score (1-100)"]
    )

    app.slider(
        key="eda_age_widget"
    ).set_value((age, age))

    app.slider(
        key="eda_income_widget"
    ).set_value((income, income))

    app.slider(
        key="eda_spending_widget"
    ).set_value((spending, spending))

    next(
        button
        for button in app.button
        if button.label == "Apply Filters"
    ).click().run()

    assert len(app.exception) == 0

    matching_metric = next(
        metric
        for metric in app.metric
        if metric.label == "Matching Customers"
    )

    assert int(matching_metric.value) == 1

    assert any(
        "undefined" in warning.value.lower()
        for warning in app.warning
    )


# ========================================
# Test 40: Session reset on dataset change
# ========================================

def test_dataset_change_resets_session():

    app = AppTest.from_string(
        """
import streamlit as st

from src.data_loader import (
    load_default_dataset,
    get_dataset_metadata
)

from src.validation import validate_dataset
from src.preprocessing import clean_dataset

from src.session_manager import (
    initialize_session,
    save_dataset
)

from src.filters import (
    get_filter_options,
    initialize_filter_state
)

initialize_session()

raw_df = load_default_dataset()

cleaned_df, report = clean_dataset(raw_df)

save_dataset(
    raw_df,
    cleaned_df,
    "Original Dataset",
    get_dataset_metadata(cleaned_df),
    validate_dataset(raw_df),
    report
)

initialize_filter_state(
    cleaned_df,
    get_filter_options(cleaned_df)
)

st.session_state["eda_applied_filters"][
    "genders"
] = ["Female"]

st.session_state["trained_model"] = "old-model"

st.session_state["model_results"] = {
    "old": True
}

st.session_state["segmented_dataset"] = (
    cleaned_df.copy()
)

new_raw_df = raw_df.head(10).copy()

new_cleaned_df, new_report = clean_dataset(
    new_raw_df
)

save_dataset(
    new_raw_df,
    new_cleaned_df,
    "New Dataset",
    get_dataset_metadata(new_cleaned_df),
    validate_dataset(new_raw_df),
    new_report
)

initialize_filter_state(
    new_cleaned_df,
    get_filter_options(new_cleaned_df)
)
""",
        default_timeout=60
    ).run()

    assert len(app.exception) == 0

    assert len(
        app.session_state["cleaned_dataset"]
    ) == 10

    assert app.session_state[
        "dataset_source"
    ] == "New Dataset"

    assert app.session_state[
        "trained_model"
    ] is None

    assert app.session_state[
        "model_results"
    ] is None

    assert app.session_state[
        "segmented_dataset"
    ] is None

    options = get_filter_options(
        app.session_state["cleaned_dataset"]
    )

    assert app.session_state[
        "eda_applied_filters"
    ] == options


# ========================================
# Test 41: Clear dataset resets EDA state
# ========================================

def test_clear_dataset_resets_eda():

    app = AppTest.from_string(
        """
import streamlit as st

from src.data_loader import (
    load_default_dataset,
    get_dataset_metadata
)

from src.validation import validate_dataset
from src.preprocessing import clean_dataset

from src.session_manager import (
    initialize_session,
    save_dataset,
    clear_dataset
)

from src.filters import (
    get_filter_options,
    initialize_filter_state
)

from views.eda import render

initialize_session()

raw_df = load_default_dataset()

cleaned_df, report = clean_dataset(raw_df)

save_dataset(
    raw_df,
    cleaned_df,
    "Default Dataset",
    get_dataset_metadata(cleaned_df),
    validate_dataset(raw_df),
    report
)

initialize_filter_state(
    cleaned_df,
    get_filter_options(cleaned_df)
)

clear_dataset()

render()
""",
        default_timeout=60
    ).run()

    assert len(app.exception) == 0

    assert app.session_state[
        "raw_dataset"
    ] is None

    assert app.session_state[
        "cleaned_dataset"
    ] is None

    assert app.session_state[
        "trained_model"
    ] is None

    assert "eda_applied_filters" not in (
        app.session_state
    )

    assert "eda_dataset_signature" not in (
        app.session_state
    )

    assert any(
        button.label == "Go to Dataset Management"
        for button in app.button
    )


# ========================================
# Test 42: Model training navigation
# ========================================

def test_eda_training_navigation():

    app = create_loaded_eda_app().run()

    next(
        button
        for button in app.button
        if button.label == "Proceed to Model Training"
    ).click().run()

    assert len(app.exception) == 0

    assert app.session_state[
        "current_page"
    ] == "Model Training"

    assert len(
        app.session_state["cleaned_dataset"]
    ) == 200
