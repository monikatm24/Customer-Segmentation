
"""Main dashboard interface for SegmentIQ."""

import streamlit as st

from src.session_manager import initialize_session
from src.navigation import navigate_to

from src.ui_components import (
    page_header,
    section_header,
    empty_state
)

from src.dashboard_config import (
    DASHBOARD_TITLE,
    DASHBOARD_DESCRIPTION,
    QUICK_ACTIONS,
    UNAVAILABLE_VALUE
)

from src.dashboard_visualizations import (
    run_dashboard_visualizations,
    export_dashboard_chart_html
)

from src.performance_cache import (
    build_cache_signature,
    get_session_cached_result
)



def render_metric_cards(cards):
    """Display dashboard KPI cards."""

    columns = st.columns(len(cards))

    for column, card in zip(columns, cards):

        column.metric(
            card["label"],
            card["value"]
        )


def render_chart(result, chart_name):
    """Display an interactive dashboard chart."""

    st.plotly_chart(
        result["charts"][chart_name],
        width="stretch",
        theme=None,
        config=result["chart_config"],
        key=f"dashboard_chart_{chart_name}"
    )


def render_readiness(result):
    """Display the current application readiness."""

    state = result["state"]

    label = result["state_details"]["label"]

    if state == "model_ready":

        st.success(label)

    elif state == "dataset_ready":

        st.info(label)

    else:

        st.info(label)

    if result["model_warning"]:

        st.warning(result["model_warning"])


def render_quick_actions(result):
    """Provide navigation to application modules."""

    section_header("Quick Actions")

    columns = st.columns(4)

    for index, (page, label) in enumerate(
        QUICK_ACTIONS.items()
    ):

        requires_dataset = page in (
            "Exploratory Data Analysis",
            "Model Training"
        )

        requires_model = page in (
            "Customer Segmentation",
            "Customer Prediction",
            "Business Intelligence"
        )

        disabled = (
            requires_dataset
            and not result["has_dataset"]
        ) or (
            requires_model
            and not result["has_model"]
        )

        with columns[index % 4]:

            if st.button(
                label,
                key=f"dashboard_action_{index}",
                disabled=disabled,
                width="stretch"
            ):

                navigate_to(page)

                st.rerun()


def render_customer_overview(result):
    """Display customer statistics and demographics."""

    section_header(
        "Customer Overview",
        "Key statistics from the active customer dataset."
    )

    render_metric_cards(
        result["customer_cards"]
    )

    if not result["has_dataset"]:

        empty_state(
            "No Dataset Loaded",
            "Open Dataset Management to load the default "
            "Mall Customers dataset or upload a compatible CSV."
        )

        return

    left, right = st.columns(2)

    with left:

        render_chart(
            result,
            "gender_distribution"
        )

    with right:

        render_chart(
            result,
            "age_distribution"
        )

    with st.expander("Dataset Information"):

        dataset = result["dataset_kpis"]

        source = st.session_state.get(
            "dataset_source"
        )

        st.write(
            f"Dataset source: {source or UNAVAILABLE_VALUE}"
        )

        columns = st.columns(4)

        columns[0].metric(
            "Records",
            dataset["total_records"]
        )

        columns[1].metric(
            "Columns",
            dataset["total_columns"]
        )

        columns[2].metric(
            "Missing Values",
            dataset["missing_values"]
        )

        columns[3].metric(
            "Duplicate Records",
            dataset["duplicate_records"]
        )

        st.caption(
            "Statistics describe the active cleaned dataset."
        )


def render_segmentation_overview(result):
    """Display customer segment summaries."""

    section_header(
        "Customer Segmentation",
        "Explore the distribution and characteristics of segments."
    )

    if not result["has_model"]:

        empty_state(
            "Segmentation Not Available",
            "Train a K-Means model to view customer segments."
        )

        return

    summary = result["segment_summary"]

    render_metric_cards(summary["cards"])

    if summary["largest_segment_tied"]:

        st.caption(
            "Multiple segments share the largest customer count."
        )

    left, right = st.columns(2)

    with left:

        render_chart(
            result,
            "segment_distribution"
        )

    with right:

        render_chart(
            result,
            "segment_positioning"
        )

    with st.expander("Customer Segment Summary"):

        columns = [
            "Segment Name",
            "Customers",
            "Percentage",
            "Average Age",
            "Average Income (k$)",
            "Average Spending Score"
        ]

        st.dataframe(
            summary["segment_table"][columns],
            width="stretch",
            hide_index=True
        )


def render_model_overview(result):
    """Display actual clustering evaluation metrics."""

    section_header(
        "Model Performance",
        "Evaluate the active K-Means clustering model."
    )

    if not result["has_model"]:

        empty_state(
            "Model Performance Not Available",
            "Train a model to view clustering evaluation metrics."
        )

        return

    overview = result["model_overview"]

    render_metric_cards(overview["cards"])

    training = overview["training_summary"]

    columns = st.columns(4)

    columns[0].metric(
        "Selected K",
        training["selected_k"]
        if training["selected_k"] is not None
        else UNAVAILABLE_VALUE
    )

    columns[1].metric(
        "Recommended K",
        training["recommended_k"]
        if training["recommended_k"] is not None
        else UNAVAILABLE_VALUE
    )

    columns[2].metric(
        "Training Features",
        training["total_features"]
    )

    columns[3].metric(
        "Training Samples",
        training["training_samples"]
        if training["training_samples"] is not None
        else UNAVAILABLE_VALUE
    )

    quality = overview["quality_summary"]

    st.write(quality["interpretation"])

    negative = quality[
        "negative_silhouette_percentage"
    ]

    if negative is not None:

        st.caption(
            f"Customers with negative silhouette scores: "
            f"{negative:.2f}%"
        )

    for warning in quality["warnings"]:

        st.warning(str(warning))

    with st.expander("Model Configuration"):

        st.write(
            f"Algorithm: {training['algorithm']}"
        )

        st.write(
            f"Learning type: {training['learning_type']}"
        )

        st.write(
            f"Scaling method: {training['scaling_method']}"
        )

        st.write(
            f"Distance metric: {training['distance_metric']}"
        )

        st.write(
            f"Training mode: "
            f"{training['training_mode'] or UNAVAILABLE_VALUE}"
        )

        st.write(
            "Features: " + ", ".join(training["features"])
        )

        st.write(
            f"Training iterations: "
            f"{training['iterations']}"
        )

        st.write(
            f"Trained at (UTC): "
            f"{training['trained_at'] or UNAVAILABLE_VALUE}"
        )

        st.write(
            f"Restored model: "
            f"{'Yes' if training['restored'] else 'No'}"
        )

    with st.expander("Understanding Evaluation Metrics"):

        for metric, description in (
            overview["metric_interpretations"].items()
        ):

            st.markdown(
                f"**{metric.replace('_', ' ').title()}**"
            )

            st.write(description)

        st.info(overview["evaluation_note"])


def render_business_overview(result):
    """Display business opportunity summaries."""

    section_header(
        "Business Intelligence",
        "Review suggested business opportunities and priorities."
    )

    if not result["has_model"]:

        empty_state(
            "Business Insights Not Available",
            "Complete customer segmentation to generate insights."
        )

        return

    summary = result["business_summary"]

    render_metric_cards(summary["cards"])

    left, right = st.columns(2)

    with left:

        render_chart(
            result,
            "opportunity_ranking"
        )

    with right:

        render_chart(
            result,
            "priority_distribution"
        )

    st.markdown("**Highest Ranked Segments**")

    st.write(
        ", ".join(summary["top_segments"])
    )

    with st.expander("Business Opportunity Summary"):

        columns = [
            "Rank",
            "Segment Name",
            "Opportunity",
            "Opportunity Score",
            "Priority"
        ]

        st.dataframe(
            summary["opportunity_table"][columns],
            width="stretch",
            hide_index=True
        )

    st.caption(summary["disclaimer"])


def render_chart_export(result):
    """Allow dashboard chart downloads."""

    if not result["charts"]:
        return

    with st.expander("Download Dashboard Charts"):

        chart_name = st.selectbox(
            "Select dashboard chart",
            options=list(result["charts"]),
            format_func=lambda name: (
                name.replace("_", " ").title()
            ),
            key="dashboard_export_chart"
        )

        html = export_dashboard_chart_html(
            result["charts"][chart_name]
        )

        st.download_button(
            label="Download Interactive HTML",
            data=html,
            file_name=f"dashboard_{chart_name}.html",
            mime="text/html",
            key="dashboard_download_chart"
        )


def render():

    initialize_session()

    page_header(
        DASHBOARD_TITLE,
        DASHBOARD_DESCRIPTION
    )

    dataset = st.session_state.get(
        "cleaned_dataset"
    )

    model_result = st.session_state.get(
        "model_results"
    )

    selected_features = st.session_state.get(
        "selected_features"
    )

    try:

        result = get_session_cached_result(
    'dashboard',
    build_cache_signature(
        st.session_state.get("cleaned_dataset"),
        st.session_state.get("model_results"),
        st.session_state.get("selected_features")
    ),
    lambda: run_dashboard_visualizations(
            dataset,
            model_result,
            selected_features
        )
)

    except Exception as error:

        st.error(
            f"Dashboard could not be generated: {error}"
        )

        if st.button(
            "Go to Dataset Management",
            key="dashboard_recovery"
        ):

            navigate_to("Dataset Management")

            st.rerun()

        return

    render_readiness(result)

    render_quick_actions(result)

    st.divider()

    render_customer_overview(result)

    st.divider()

    render_segmentation_overview(result)

    st.divider()

    render_model_overview(result)

    st.divider()

    render_business_overview(result)

    render_chart_export(result)

    st.caption(result["disclaimer"])
