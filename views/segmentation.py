
"""Interactive customer segmentation interface."""

import streamlit as st

from src.ui_components import (
    page_header,
    metric_row,
    section_header,
    empty_state
)

from src.session_manager import initialize_session
from src.navigation import navigate_to
from src.filters import get_dataset_signature

from src.segmentation_config import (
    CUSTOMER_ID_COLUMN,
    CLUSTER_COLUMN,
    SEGMENT_NAME_COLUMN,
    AGE_COLUMN,
    INCOME_COLUMN,
    SPENDING_COLUMN,
    GENDER_COLUMN,
    VISUALIZATION_FEATURES,
    DEFAULT_2D_FEATURES,
    DEFAULT_3D_FEATURES
)

from src.segment_charts import (
    prepare_chart_data,
    get_segment_gender_distribution,
    run_segment_charts
)

from src.cluster_visualization import (
    run_2d_visualization,
    export_chart_html
)

from src.cluster_visualization_3d import (
    run_3d_visualization,
    export_3d_chart_html
)

from src.segment_filters import (
    get_segment_filter_options,
    run_segment_filtering,
    export_customer_records
)


# ========================================
# 1. Active model validation
# ========================================

def get_active_segmentation():

    result = st.session_state.get("model_results")

    dataset = st.session_state.get("cleaned_dataset")

    features = st.session_state.get(
        "selected_features", []
    )

    if dataset is None or not result:
        return None

    if result.get("status") != "success":
        return None

    metadata = result.get("metadata", {})

    if metadata.get("dataset_signature") != (
        get_dataset_signature(dataset)
    ):
        return None

    if list(result.get("features", [])) != list(features):
        return None

    segmented = result.get("segmented_dataset")

    if segmented is None or segmented.empty:
        return None

    return result


# ========================================
# 2. Chart rendering
# ========================================

def render_chart(figure, key, config=None):

    st.plotly_chart(
        figure,
        width="stretch",
        theme=None,
        key=key,
        config=config or {
            "displaylogo": False,
            "responsive": True
        }
    )


# ========================================
# 3. Overview
# ========================================

def render_overview(result, prepared):

    df = prepared["dataset"]

    summary = prepared["summary"]

    metric_row([
        {
            "label": "Total Customers",
            "value": f"{len(df):,}"
        },
        {
            "label": "Customer Segments",
            "value": len(summary)
        },
        {
            "label": "Average Income",
            "value": f"${df[INCOME_COLUMN].mean():.2f}k"
        },
        {
            "label": "Average Spending Score",
            "value": f"{df[SPENDING_COLUMN].mean():.2f}"
        }
    ])

    st.caption(
        "Training features: "
        + ", ".join(result["features"])
    )

    st.success(
        "Active K-Means model available. "
        "All segment insights use its customer assignments."
    )


# ========================================
# 4. Interactive visualization
# ========================================

def render_visualization(result):

    section_header(
        "Explore Customer Clusters",
        "Interact with customer segments in 2D or 3D."
    )

    df = result["segmented_dataset"]

    centroids = result.get("original_centroids")

    mode = st.radio(
        "Visualization type",
        ["2D Scatter Plot", "3D Scatter Plot"],
        horizontal=True,
        key="seg_visualization_mode"
    )

    show_centroids = st.checkbox(
        "Show cluster centers",
        value=True,
        key="seg_show_centroids"
    )

    features = list(VISUALIZATION_FEATURES)

    if mode == "2D Scatter Plot":

        col1, col2 = st.columns(2)

        with col1:

            x_feature = st.selectbox(
                "X-axis",
                features,
                index=features.index(
                    DEFAULT_2D_FEATURES[0]
                ),
                key="seg_2d_x"
            )

        remaining = [
            feature for feature in features
            if feature != x_feature
        ]

        default_y = DEFAULT_2D_FEATURES[1]

        with col2:

            y_feature = st.selectbox(
                "Y-axis",
                remaining,
                index=(
                    remaining.index(default_y)
                    if default_y in remaining
                    else 0
                ),
                key="seg_2d_y_" + x_feature
            )

        visualization = run_2d_visualization(
            df,
            x_feature=x_feature,
            y_feature=y_feature,
            show_centroids=show_centroids,
            original_centroids=centroids
        )

        render_chart(
            visualization["figure"],
            "seg_2d_chart",
            visualization["chart_config"]
        )

        html = export_chart_html(
            visualization["figure"]
        )

        filename = "customer_clusters_2d.html"

    else:

        col1, col2, col3 = st.columns(3)

        with col1:

            x_feature = st.selectbox(
                "X-axis",
                features,
                index=features.index(
                    DEFAULT_3D_FEATURES[0]
                ),
                key="seg_3d_x"
            )

        remaining = [
            feature for feature in features
            if feature != x_feature
        ]

        default_y = DEFAULT_3D_FEATURES[1]

        with col2:

            y_feature = st.selectbox(
                "Y-axis",
                remaining,
                index=(
                    remaining.index(default_y)
                    if default_y in remaining
                    else 0
                ),
                key="seg_3d_y_" + x_feature
            )

        z_feature = next(
            feature for feature in features
            if feature not in [
                x_feature, y_feature
            ]
        )

        with col3:

            st.text_input(
                "Z-axis",
                value=z_feature,
                disabled=True,
                key="seg_3d_z_" + z_feature
            )

        camera = st.selectbox(
            "Camera view",
            ["default", "front", "side", "top"],
            format_func=str.title,
            key="seg_camera"
        )

        visualization = run_3d_visualization(
            df,
            x_feature=x_feature,
            y_feature=y_feature,
            z_feature=z_feature,
            show_centroids=show_centroids,
            original_centroids=centroids,
            camera_view=camera
        )

        render_chart(
            visualization["figure"],
            "seg_3d_chart",
            visualization["chart_config"]
        )

        html = export_3d_chart_html(
            visualization["figure"]
        )

        filename = "customer_clusters_3d.html"

    center_type = visualization[
        "summary"
    ]["center_type"]

    if show_centroids:

        st.caption(
            f"Displayed centers: {center_type}"
        )

        if center_type == "Observed cluster mean":

            st.info(
                "At least one displayed feature was not "
                "used during training, or fitted centroids "
                "are unavailable. Observed cluster means "
                "are displayed instead."
            )

        with st.expander("Cluster center coordinates"):

            st.dataframe(
                visualization["centers"].round(2),
                width="stretch",
                hide_index=True
            )

    st.download_button(
        "Download Interactive Chart",
        data=html,
        file_name=filename,
        mime="text/html",
        key="seg_download_html"
    )

    st.caption(
        "Changing visualization axes does not "
        "retrain the model."
    )


# ========================================
# 5. Segment profiles
# ========================================

def render_profiles(prepared):

    section_header(
        "Customer Segment Profiles",
        "Explore the characteristics of each segment."
    )

    df = prepared["dataset"]

    summary = prepared["summary"]

    st.dataframe(
        summary.drop(columns="Color").round(2),
        width="stretch",
        hide_index=True
    )

    selected = st.selectbox(
        "Select customer segment",
        summary[SEGMENT_NAME_COLUMN].tolist(),
        key="seg_profile_selection"
    )

    group = df.loc[
        df[SEGMENT_NAME_COLUMN] == selected
    ]

    cluster_id = int(
        group[CLUSTER_COLUMN].iloc[0]
    )

    st.subheader(selected)

    st.caption(f"Cluster ID: {cluster_id}")

    metric_row([
        {
            "label": "Customers",
            "value": len(group)
        },
        {
            "label": "Population Share",
            "value": f"{len(group) / len(df) * 100:.2f}%"
        },
        {
            "label": "Average Age",
            "value": f"{group[AGE_COLUMN].mean():.2f}"
        },
        {
            "label": "Average Income",
            "value": f"${group[INCOME_COLUMN].mean():.2f}k"
        },
        {
            "label": "Average Spending",
            "value": f"{group[SPENDING_COLUMN].mean():.2f}"
        }
    ])

    numerical = [
        AGE_COLUMN,
        INCOME_COLUMN,
        SPENDING_COLUMN
    ]

    statistics = group[numerical].agg([
        "mean",
        "median",
        "min",
        "max"
    ]).T

    statistics.columns = [
        "Mean", "Median", "Minimum", "Maximum"
    ]

    statistics["Standard Deviation"] = (
        group[numerical].std(ddof=0)
    )

    st.subheader("Numerical Characteristics")

    st.dataframe(
        statistics.round(2),
        width="stretch"
    )

    gender = get_segment_gender_distribution(df)

    gender = gender.loc[
        gender[CLUSTER_COLUMN] == cluster_id
    ]

    st.subheader("Demographic Distribution")

    st.dataframe(
        gender[
            [GENDER_COLUMN, "Customers", "Percentage"]
        ].round(2),
        width="stretch",
        hide_index=True
    )

    st.subheader("Comparison with Overall Population")

    comparison = []

    for feature in numerical:

        segment_mean = float(group[feature].mean())

        overall_mean = float(df[feature].mean())

        comparison.append({
            "Feature": feature,
            "Segment Average": round(segment_mean, 2),
            "Overall Average": round(overall_mean, 2),
            "Difference": round(
                segment_mean - overall_mean, 2
            )
        })

    st.dataframe(
        comparison,
        width="stretch",
        hide_index=True
    )

    if "Silhouette Score" in group.columns:

        metric_row([
            {
                "label": "Average Silhouette",
                "value": (
                    f"{group['Silhouette Score'].mean():.4f}"
                )
            },
            {
                "label": "Negative Silhouette",
                "value": (
                    f"{(group['Silhouette Score'] < 0).mean() * 100:.2f}%"
                )
            }
        ])

    if "Distance to Centroid" in group.columns:

        st.metric(
            "Average Distance to Centroid",
            f"{group['Distance to Centroid'].mean():.4f}"
        )

    st.download_button(
        "Download Segment Customers",
        data=export_customer_records(group),
        file_name=f"segment_{cluster_id}_customers.csv",
        mime="text/csv",
        key="seg_profile_download"
    )


# ========================================
# 6. Segment analytics
# ========================================

def render_analytics(df):

    section_header(
        "Segment Distribution and Comparison",
        "Compare customer groups using actual statistics."
    )

    result = run_segment_charts(df)

    charts = result["charts"]

    col1, col2 = st.columns(2)

    with col1:

        render_chart(
            charts["distribution"],
            "seg_distribution_chart"
        )

    with col2:

        render_chart(
            charts["segment_size"],
            "seg_size_chart"
        )

    col3, col4 = st.columns(2)

    with col3:

        render_chart(
            charts["income"],
            "seg_income_chart"
        )

    with col4:

        render_chart(
            charts["spending"],
            "seg_spending_chart"
        )

    col5, col6 = st.columns(2)

    with col5:

        render_chart(
            charts["age"],
            "seg_age_chart"
        )

    with col6:

        percentage = st.checkbox(
            "Display gender percentages",
            key="seg_gender_percentage"
        )

        render_chart(
            charts[
                "gender_percentage"
                if percentage
                else "gender"
            ],
            "seg_gender_chart"
        )

    render_chart(
        charts["heatmap"],
        "seg_characteristics_heatmap"
    )

    st.caption(
        "Heatmap colors represent relative levels "
        "within each feature. Cell labels show "
        "actual segment averages."
    )

    st.download_button(
        "Download Segment Summary",
        data=export_customer_records(
            result["summary"]
        ),
        file_name="segment_summary.csv",
        mime="text/csv",
        key="seg_summary_download"
    )


# ========================================
# 7. Filter range helper
# ========================================

def render_range(label, bounds, key):

    minimum, maximum = bounds

    if minimum == maximum:

        st.caption(f"{label}: {minimum:g}")

        return bounds

    return st.slider(
        label,
        min_value=float(minimum),
        max_value=float(maximum),
        value=(
            float(minimum),
            float(maximum)
        ),
        key=key
    )


# ========================================
# 8. Customer records
# ========================================

def render_customer_records(df):

    section_header(
        "Customer Records",
        "Filter, search, sort and export customers."
    )

    options = get_segment_filter_options(df)

    with st.expander(
        "Customer Filters",
        expanded=True
    ):

        col1, col2 = st.columns(2)

        with col1:

            segments = st.multiselect(
                "Customer segments",
                options["segments"],
                default=options["segments"],
                key="seg_filter_segments"
            )

        with col2:

            genders = st.multiselect(
                "Gender",
                options["genders"],
                default=options["genders"],
                key="seg_filter_genders"
            )

        age_range = render_range(
            "Age range",
            options["age_range"],
            "seg_filter_age"
        )

        income_range = render_range(
            "Annual income range (k$)",
            options["income_range"],
            "seg_filter_income"
        )

        spending_range = render_range(
            "Spending score range",
            options["spending_range"],
            "seg_filter_spending"
        )

    query = st.text_input(
        "Search customers",
        placeholder="Customer ID or segment name",
        key="seg_search"
    )

    col1, col2 = st.columns(2)

    with col1:

        sort_by = st.selectbox(
            "Sort by",
            [
                CUSTOMER_ID_COLUMN,
                SEGMENT_NAME_COLUMN,
                CLUSTER_COLUMN,
                AGE_COLUMN,
                INCOME_COLUMN,
                SPENDING_COLUMN
            ],
            key="seg_sort_by"
        )

    with col2:

        order = st.selectbox(
            "Sort order",
            ["Ascending", "Descending"],
            key="seg_sort_order"
        )

    result = run_segment_filtering(
        df,
        segments=segments,
        genders=genders,
        age_range=age_range,
        income_range=income_range,
        spending_range=spending_range,
        query=query,
        sort_by=sort_by,
        ascending=(order == "Ascending")
    )

    summary = result["summary"]

    metric_row([
        {
            "label": "Total Customers",
            "value": summary["total_customers"]
        },
        {
            "label": "Matching Customers",
            "value": summary["matching_customers"]
        },
        {
            "label": "Matching Percentage",
            "value": f"{summary['matching_percentage']:.2f}%"
        },
        {
            "label": "Matching Segments",
            "value": summary["matching_segments"]
        }
    ])

    filtered = result["filtered_customers"]

    if filtered.empty:

        st.warning(
            "No customers match the selected filters."
        )

    else:

        st.dataframe(
            filtered,
            width="stretch",
            hide_index=True
        )

        with st.expander("Filtered Segment Distribution"):

            st.dataframe(
                result["distribution"],
                width="stretch",
                hide_index=True
            )

    col1, col2 = st.columns(2)

    with col1:

        st.download_button(
            "Download Filtered Customers",
            data=result["filtered_csv"],
            file_name="filtered_customers.csv",
            mime="text/csv",
            disabled=filtered.empty,
            key="seg_download_filtered"
        )

    with col2:

        st.download_button(
            "Download All Customers",
            data=result["complete_csv"],
            file_name="segmented_customers.csv",
            mime="text/csv",
            key="seg_download_all"
        )


# ========================================
# 9. Reset outdated widget values
# ========================================

def reset_segmentation_widgets(result):

    metadata = result["metadata"]

    signature = (
        metadata.get("dataset_signature"),
        metadata.get("trained_at_utc"),
        tuple(result["features"]),
        get_dataset_signature(
            result["segmented_dataset"]
        )
    )

    if st.session_state.get(
        "seg_active_signature"
    ) != signature:

        for key in list(st.session_state.keys()):

            if key.startswith("seg_"):

                del st.session_state[key]

        st.session_state[
            "seg_active_signature"
        ] = signature


# ========================================
# 10. Main page
# ========================================

def render():

    initialize_session()

    page_header(
        "Customer Segmentation",
        "Explore customer clusters, segment profiles "
        "and behavioral patterns."
    )

    if st.session_state.get("cleaned_dataset") is None:

        empty_state(
            "No Dataset Available",
            "Load a customer dataset to get started."
        )

        st.button(
            "Go to Dataset Management",
            on_click=navigate_to,
            args=("Dataset Management",),
            key="seg_load_dataset"
        )

        return

    result = get_active_segmentation()

    if result is None:

        empty_state(
            "No Active Model",
            "Train a K-Means model before exploring "
            "customer segments."
        )

        st.button(
            "Go to Model Training",
            on_click=navigate_to,
            args=("Model Training",),
            key="seg_train_model"
        )

        return

    try:

        reset_segmentation_widgets(result)

        df = result["segmented_dataset"]

        prepared = prepare_chart_data(df)

        render_overview(result, prepared)

        tabs = st.tabs([
            "Cluster Visualization",
            "Segment Profiles",
            "Segment Analytics",
            "Customer Records"
        ])

        with tabs[0]:

            render_visualization(result)

        with tabs[1]:

            render_profiles(prepared)

        with tabs[2]:

            render_analytics(df)

        with tabs[3]:

            render_customer_records(df)

        st.divider()

        st.button(
            "Proceed to Customer Prediction",
            on_click=navigate_to,
            args=("Customer Prediction",),
            key="seg_proceed_prediction"
        )

    except Exception as error:

        st.error(
            f"Unable to display customer segmentation: {error}"
        )
