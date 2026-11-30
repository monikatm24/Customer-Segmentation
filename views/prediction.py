
"""Interactive customer prediction interface."""

import streamlit as st

from src.session_manager import initialize_session
from src.navigation import navigate_to
from src.filters import get_dataset_signature

from src.ui_components import (
    page_header,
    metric_row,
    section_header,
    empty_state
)

from src.prediction_config import (
    get_prediction_form_config
)

from src.prediction_engine import (
    validate_prediction_model
)

from src.prediction_visualization import (
    run_prediction_visualizations,
    export_prediction_chart_html
)

from src.segmentation_config import GENDER_COLUMN


def get_active_model():

    dataset = st.session_state.cleaned_dataset
    result = st.session_state.model_results

    if dataset is None or result is None:
        return None

    if result.get("status") != "success":
        return None

    metadata = result.get("metadata", {})

    if metadata.get("dataset_signature") != (
        get_dataset_signature(dataset)
    ):
        return None

    if list(result.get("features", [])) != list(
        st.session_state.selected_features
    ):
        return None

    try:
        validate_prediction_model(result)
    except ValueError:
        return None

    return result


def reset_prediction_state(model_result=None):

    signature = None

    if model_result is not None:

        metadata = model_result["metadata"]

        signature = (
            metadata.get("dataset_signature"),
            metadata.get("trained_at_utc"),
            tuple(model_result["features"]),
            id(model_result["pipeline"])
        )

    if (
        "prediction_model_signature" not in st.session_state
        or st.session_state.prediction_model_signature
        != signature
    ):

        for key in list(st.session_state.keys()):

            if key.startswith("prediction_"):
                del st.session_state[key]

        st.session_state.prediction_model_signature = (
            signature
        )


def render_model_overview(model_result):

    metric_row([
        {
            "label": "Model Status",
            "value": "Ready"
        },
        {
            "label": "Customer Segments",
            "value": model_result["pipeline"]
                .named_steps["kmeans"].n_clusters
        },
        {
            "label": "Model Features",
            "value": len(model_result["features"])
        },
        {
            "label": "Algorithm",
            "value": "K-Means"
        }
    ])

    st.caption(
        "Active model features: "
        + ", ".join(model_result["features"])
    )


def render_numeric_input(feature, rules):

    return st.number_input(
        rules["label"],
        min_value=rules["minimum"],
        max_value=rules["maximum"],
        value=rules["default"],
        step=rules["step"],
        key=f"prediction_input_{feature}"
    )


def render_customer_form(model_result, dataset):

    section_header(
        "Enter Customer Details",
        "Provide customer information to predict a segment."
    )

    config = get_prediction_form_config(
        model_result["features"]
    )

    with st.form("prediction_customer_form"):

        customer_data = {}

        st.markdown("**Required model inputs**")

        columns = st.columns(
            len(config["required_inputs"])
        )

        for column, (feature, rules) in zip(
            columns,
            config["required_inputs"].items()
        ):

            with column:

                customer_data[feature] = (
                    render_numeric_input(feature, rules)
                )

        st.markdown("**Optional demographic information**")

        include_optional = st.checkbox(
            "Include optional numerical information",
            value=False,
            disabled=not bool(config["optional_inputs"]),
            key="prediction_include_optional"
        )

        optional_columns = st.columns(2)

        with optional_columns[0]:

            for feature, rules in (
                config["optional_inputs"].items()
            ):

                value = render_numeric_input(
                    feature, rules
                )

                if include_optional:
                    customer_data[feature] = value

        with optional_columns[1]:

            customer_data[GENDER_COLUMN] = (
                st.selectbox(
                    "Gender",
                    options=config["gender_options"],
                    index=config["gender_options"].index(
                        config["default_gender"]
                    ),
                    key="prediction_gender"
                )
            )

        st.caption(
            "Only the trained model features influence "
            "cluster assignment. Gender and unused "
            "numerical features do not affect prediction."
        )

        submitted = st.form_submit_button(
            "Predict Customer Segment",
            type="primary",
            width="stretch"
        )

    if submitted:

        st.session_state.pop("prediction_result", None)

        try:

            with st.spinner("Analyzing customer profile..."):

                result = run_prediction_visualizations(
                    customer_data,
                    model_result,
                    dataset
                )

            st.session_state.prediction_result = result

        except Exception as error:

            st.error(f"Prediction failed: {error}")

    if st.button(
        "Clear Prediction",
        key="prediction_clear",
        disabled="prediction_result" not in st.session_state
    ):

        st.session_state.pop("prediction_result", None)
        st.rerun()


def render_chart(figure, key, config):

    st.plotly_chart(
        figure,
        width="stretch",
        theme=None,
        config=config,
        key=key
    )


def render_prediction_overview(result):

    prediction = result["prediction"]
    segment = prediction["segment_details"]
    summary = result["distance_analysis"]["summary"]

    st.success(
        f"Predicted Segment: {prediction['segment_name']}"
    )

    metric_row([
        {
            "label": "Assigned Cluster",
            "value": prediction["cluster_id"]
        },
        {
            "label": "Existing Segment Customers",
            "value": segment["segment_customers"]
        },
        {
            "label": "Segment Share",
            "value": f"{segment['segment_percentage']:.2f}%"
        },
        {
            "label": "Centroid Distance",
            "value": f"{summary['nearest_distance']:.4f}"
        }
    ])

    st.write(segment["description"])

    st.caption(
        "Results correspond to the last submitted "
        "customer details."
    )

    st.caption(prediction["disclaimer"])

    for warning in result["explanation"]["warnings"]:
        st.warning(warning)


def render_prediction_summary(result):

    prediction = result["prediction"]
    explanation = result["explanation"]

    section_header("Submitted Customer Details")

    st.json(prediction["customer_data"])

    section_header("Why This Segment?")

    st.write(
        explanation["assignment_explanation"]
    )

    section_header("Existing Segment Profile")

    st.write(explanation["segment_profile"])

    metric_row([
        {
            "label": "Income Level",
            "value": prediction["segment_details"][
                "income_level"
            ]
        },
        {
            "label": "Spending Level",
            "value": prediction["segment_details"][
                "spending_level"
            ]
        }
    ])

    section_header("Customer vs Assigned Centroid")

    st.dataframe(
        result["comparison_table"].round(4),
        hide_index=True,
        width="stretch"
    )


def render_prediction_position(result):

    section_header("Customer Position")

    figure = result["charts"]["customer_position"]

    render_chart(
        figure,
        "prediction_position_chart",
        result["chart_config"]
    )

    st.info(result["visualization_note"])

    st.download_button(
        "Download Interactive Position Chart",
        data=export_prediction_chart_html(figure),
        file_name="customer_prediction.html",
        mime="text/html",
        key="prediction_download_chart"
    )


def render_distance_analysis(result):

    analysis = result["distance_analysis"]
    summary = analysis["summary"]

    section_header("Centroid Distance Analysis")

    metric_row([
        {
            "label": "Nearest Distance",
            "value": f"{summary['nearest_distance']:.4f}"
        },
        {
            "label": "Alternative Distance",
            "value": f"{summary['alternative_distance']:.4f}"
        },
        {
            "label": "Distance Gap",
            "value": f"{summary['distance_gap']:.4f}"
        }
    ])

    st.write(
        result["explanation"]["alternative_explanation"]
    )

    if summary["equidistant_centroids"]:

        st.warning(
            "The two nearest centroids are approximately "
            "equidistant."
        )

    render_chart(
        result["charts"]["centroid_distances"],
        "prediction_distance_chart",
        result["chart_config"]
    )

    table = analysis["distance_table"].drop(
        columns=["Color"]
    )

    st.dataframe(
        table.round(4),
        hide_index=True,
        width="stretch"
    )

    st.caption(analysis["disclaimer"])


def render_feature_analysis(result):

    section_header("Standardized Feature Comparison")

    render_chart(
        result["charts"]["centroid_comparison"],
        "prediction_comparison_chart",
        result["chart_config"]
    )

    section_header("Feature Distance Contributions")

    render_chart(
        result["charts"]["feature_contributions"],
        "prediction_contribution_chart",
        result["chart_config"]
    )

    st.dataframe(
        result["distance_analysis"][
            "feature_distances"
        ].round(4),
        hide_index=True,
        width="stretch"
    )

    st.info(
        result["explanation"]["feature_explanation"][
            "explanation"
        ]
    )


def render_recommendations(result):

    recommendation = result["recommendations"]

    section_header("Suggested Business Strategies")

    st.markdown(
        f"**Objective:** {recommendation['objective']}"
    )

    st.caption(recommendation["basis"])

    for index, strategy in enumerate(
        recommendation["strategies"],
        start=1
    ):

        st.markdown(f"{index}. {strategy}")

    st.info(recommendation["disclaimer"])

    with st.expander("Prediction Limitations"):

        for limitation in result[
            "explanation"
        ]["limitations"]:

            st.markdown(f"- {limitation}")


def render_prediction_results(result):

    st.divider()

    section_header("Prediction Results")

    render_prediction_overview(result)

    tabs = st.tabs([
        "Prediction Summary",
        "Customer Position",
        "Distance Analysis",
        "Feature Analysis",
        "Recommendations"
    ])

    with tabs[0]:
        render_prediction_summary(result)

    with tabs[1]:
        render_prediction_position(result)

    with tabs[2]:
        render_distance_analysis(result)

    with tabs[3]:
        render_feature_analysis(result)

    with tabs[4]:
        render_recommendations(result)

    st.divider()

    st.button(
        "Proceed to Business Intelligence",
        key="prediction_proceed_business",
        on_click=navigate_to,
        args=("Business Intelligence",)
    )


def render():

    initialize_session()

    page_header(
        "Customer Prediction",
        "Predict customer segments using the trained "
        "K-Means model and explore personalized insights."
    )

    dataset = st.session_state.cleaned_dataset

    if dataset is None:

        reset_prediction_state()

        empty_state(
            "No Dataset Available",
            "Load and prepare a dataset before prediction."
        )

        st.button(
            "Go to Dataset Management",
            key="prediction_load_dataset",
            on_click=navigate_to,
            args=("Dataset Management",)
        )

        return

    model_result = get_active_model()

    if model_result is None:

        reset_prediction_state()

        empty_state(
            "No Compatible Trained Model",
            "Train or restore a compatible K-Means model "
            "before predicting customer segments."
        )

        st.button(
            "Go to Model Training",
            key="prediction_train_model",
            on_click=navigate_to,
            args=("Model Training",)
        )

        return

    reset_prediction_state(model_result)

    render_model_overview(model_result)

    st.divider()

    render_customer_form(model_result, dataset)

    result = st.session_state.get("prediction_result")

    if result is not None:

        render_prediction_results(result)

    else:

        st.info(
            "Enter customer details and select "
            "Predict Customer Segment to view results."
        )
