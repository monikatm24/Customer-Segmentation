
"""Reports and Export interface for SegmentIQ."""

import streamlit as st

from src.session_manager import initialize_session
from src.navigation import navigate_to
from src.ui_components import page_header, empty_state

from src.dashboard_kpis import has_active_model
from src.filters import get_dataset_signature

from src.report_config import (
    REPORT_MODULE_NAME,
    REPORT_DESCRIPTION,
    REPORT_TYPES,
    REPORT_DISCLAIMER,
    REPORT_LIMITATIONS,
    get_report_config,
    get_export_format,
    get_available_reports,
    validate_report_format
)

from src.report_data_export import run_customer_data_export

from src.report_segment_summary import (
    run_segment_summary_report
)

from src.report_model_evaluation import (
    run_model_evaluation_report
)

from src.report_business import run_business_report

from src.report_analytical import run_analytical_report


class ReportInterfaceError(ValueError):
    """Raised when a report cannot be generated."""


def get_report_readiness(
    dataset,
    model_result=None,
    selected_features=None
):
    """Determine which reports can currently be generated."""

    has_dataset = (
        dataset is not None
        and not dataset.empty
    )

    has_model = (
        has_dataset
        and has_active_model(
            dataset,
            model_result,
            selected_features
        )
    )

    return {
        "has_dataset": has_dataset,
        "has_model": has_model,

        "available_reports": get_available_reports(
            has_dataset,
            has_model
        )
    }


def get_report_context_signature(
    dataset,
    model_result=None,
    selected_features=None,
    cleaning_report=None,
    dataset_source=None
):
    """Identify the active reporting context."""

    if dataset is None or dataset.empty:
        return None

    metadata = (
        model_result.get("metadata", {})
        if isinstance(model_result, dict)
        else {}
    )

    return (
        get_dataset_signature(dataset),

        tuple(selected_features or []),

        metadata.get("dataset_signature"),

        metadata.get("trained_at_utc"),

        metadata.get("selected_k"),

        repr(cleaning_report),

        str(dataset_source)
    )


def reset_report_state(signature):
    """Remove outdated generated reports."""

    previous = st.session_state.get(
        "report_context_signature"
    )

    if previous != signature:

        for key in (
            "report_generated_result",
            "report_selected_type",
            "report_selected_format"
        ):

            st.session_state.pop(key, None)

        st.session_state[
            "report_context_signature"
        ] = signature


def generate_selected_report(
    report_type,
    export_format,
    dataset,
    model_result=None,
    selected_features=None,
    cleaning_report=None,
    dataset_source=None
):
    """Dispatch requests to the appropriate report engine."""

    validate_report_format(
        report_type,
        export_format
    )

    readiness = get_report_readiness(
        dataset,
        model_result,
        selected_features
    )

    if report_type not in readiness["available_reports"]:

        raise ReportInterfaceError(
            "The selected report requires additional data "
            "or an active clustering model."
        )

    if report_type in (
        "customer_data",
        "segmented_customers"
    ):

        return run_customer_data_export(
            dataset,
            model_result,
            selected_features,
            include_segments=(
                report_type == "segmented_customers"
            )
        )

    engines = {
        "segment_summary": run_segment_summary_report,

        "model_evaluation": run_model_evaluation_report,

        "business_intelligence": run_business_report,

        "analytical_report": run_analytical_report
    }

    engine = engines[report_type]

    arguments = {
        "dataset": dataset,

        "model_result": model_result,

        "selected_features": selected_features,

        "export_format": export_format
    }

    if report_type == "analytical_report":

        arguments.update({
            "cleaning_report": cleaning_report,

            "dataset_source": dataset_source
        })

    return engine(**arguments)


def render_readiness(readiness):
    """Display report availability statistics."""

    columns = st.columns(3)

    columns[0].metric(
        "Available Reports",
        len(readiness["available_reports"])
    )

    columns[1].metric(
        "Dataset",
        "Ready" if readiness["has_dataset"] else "Required"
    )

    columns[2].metric(
        "Clustering Model",
        "Ready" if readiness["has_model"] else "Required"
    )


def render_report_catalog(readiness):
    """Display supported reports and their availability."""

    st.subheader("Available Report Types")

    available = readiness["available_reports"]

    columns = st.columns(2)

    for index, (report_type, config) in enumerate(
        REPORT_TYPES.items()
    ):

        with columns[index % 2]:

            with st.container(border=True):

                st.markdown(
                    f"**{config['title']}**"
                )

                st.write(config["description"])

                formats = ", ".join(
                    item.upper()
                    for item in config["formats"]
                )

                st.caption(f"Formats: {formats}")

                if report_type in available:

                    st.success("Ready to generate")

                else:

                    st.info("Clustering model required")


def render_report_result(result):
    """Display generated report information and download."""

    st.subheader("Generated Report")

    st.success(
        f"{result['title']} generated successfully."
    )

    columns = st.columns(3)

    columns[0].metric(
        "Format",
        result["format"].upper()
    )

    columns[1].metric(
        "File Size",
        f"{result['size_bytes'] / 1024:.2f} KB"
    )

    columns[2].metric(
        "Status",
        "Ready"
    )

    st.caption(
        f"Generated at (UTC): {result['generated_at']}"
    )

    st.caption(
        f"Filename: {result['filename']}"
    )

    if "total_sections" in result:

        st.write(
            f"Report sections: {result['total_sections']}"
        )

        with st.expander("View report contents"):

            for index, section in enumerate(
                result["sections"],
                start=1
            ):

                st.write(f"{index}. {section}")

    if result.get("preview") is not None:

        st.markdown("**Report Data Preview**")

        st.dataframe(
            result["preview"],
            width="stretch",
            hide_index=True
        )

        st.caption(
            "The downloaded report contains the complete "
            "export, not only the preview."
        )

    st.download_button(
        label=f"Download {result['format'].upper()} Report",

        data=result["content"],

        file_name=result["filename"],

        mime=result["mime"],

        key="report_download_button",

        type="primary",

        width="stretch"
    )


def render_report_generator(
    readiness,
    dataset,
    model_result,
    selected_features,
    cleaning_report,
    dataset_source
):
    """Render report selection and generation controls."""

    st.subheader("Generate Report")

    available = readiness["available_reports"]

    if not available:
        return

    report_type = st.selectbox(
        "Select Report Type",

        options=available,

        format_func=lambda value:
            get_report_config(value)["title"],

        key="report_selected_type"
    )

    config = get_report_config(report_type)

    st.caption(config["description"])

    formats = config["formats"]

    if (
        st.session_state.get("report_selected_format")
        not in formats
    ):

        st.session_state.pop(
            "report_selected_format",
            None
        )

    export_format = st.selectbox(
        "Select Export Format",

        options=formats,

        format_func=lambda value:
            get_export_format(value)["label"],

        key="report_selected_format"
    )

    existing = st.session_state.get(
        "report_generated_result"
    )

    if existing is not None:

        if (
            existing["report_type"] != report_type
            or existing["format"] != export_format
        ):

            st.session_state.pop(
                "report_generated_result",
                None
            )

    if st.button(
        "Generate Report",
        type="primary",
        width="stretch",
        key="report_generate_button"
    ):

        st.session_state.pop(
            "report_generated_result",
            None
        )

        try:

            with st.spinner("Generating report..."):

                result = generate_selected_report(
                    report_type,

                    export_format,

                    dataset,

                    model_result,

                    selected_features,

                    cleaning_report,

                    dataset_source
                )

            st.session_state[
                "report_generated_result"
            ] = result

        except Exception as error:

            st.error(
                f"Report generation failed: {error}"
            )

    result = st.session_state.get(
        "report_generated_result"
    )

    if result is not None:

        st.divider()

        render_report_result(result)


def render_limitations():
    """Display reporting methodology and limitations."""

    with st.expander("Reporting Methodology and Limitations"):

        for limitation in REPORT_LIMITATIONS:

            st.write(f"- {limitation}")

    st.info(REPORT_DISCLAIMER)


def render():
    """Render the Reports and Export page."""

    initialize_session()

    page_header(
        REPORT_MODULE_NAME,
        REPORT_DESCRIPTION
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

    cleaning_report = st.session_state.get(
        "cleaning_report"
    )

    dataset_source = st.session_state.get(
        "dataset_source"
    )

    readiness = get_report_readiness(
        dataset,
        model_result,
        selected_features
    )

    signature = get_report_context_signature(
        dataset,
        model_result,
        selected_features,
        cleaning_report,
        dataset_source
    )

    reset_report_state(signature)

    if not readiness["has_dataset"]:

        empty_state(
            "No Dataset Loaded",
            "Load a dataset before generating reports."
        )

        if st.button(
            "Go to Dataset Management",
            type="primary"
        ):

            navigate_to("Dataset Management")

            st.rerun()

        return

    render_readiness(readiness)

    if not readiness["has_model"]:

        st.warning(
            "Customer data export is available. Train a "
            "clustering model to unlock all other reports."
        )

        if st.button("Go to Model Training"):

            navigate_to("Model Training")

            st.rerun()

    st.divider()

    render_report_catalog(readiness)

    st.divider()

    render_report_generator(
        readiness,
        dataset,
        model_result,
        selected_features,
        cleaning_report,
        dataset_source
    )

    st.divider()

    render_limitations()
