
import streamlit as st

from src.ui_components import (
    page_header,
    metric_row,
    info_card,
    section_header,
    empty_state
)


def render():

    page_header(
        "Dataset Management",
        "Upload, validate, clean and prepare customer "
        "data for machine learning."
    )

    metric_row([
        {"label": "Total Records", "value": "—"},
        {"label": "Total Features", "value": "—"},
        {"label": "Missing Values", "value": "—"},
        {"label": "Duplicate Records", "value": "—"}
    ])

    st.write("")

    section_header("Data Sources")

    left, right = st.columns(2)

    with left:
        info_card(
            "Default Dataset",
            "Use the original Mall Customers dataset "
            "for customer segmentation."
        )

        st.button(
            "Load Default Dataset",
            disabled=True,
            width="stretch"
        )

    with right:
        info_card(
            "Custom Dataset",
            "Upload a compatible CSV file containing "
            "customer demographic and spending information."
        )

        st.file_uploader(
            "Upload customer dataset",
            type=["csv"],
            disabled=True
        )

    preview, quality, features = st.tabs([
        "Data Preview",
        "Data Quality",
        "Feature Selection"
    ])

    with preview:
        empty_state(
            "No dataset loaded",
            "Customer records will appear here after "
            "dataset integration."
        )

    with quality:
        empty_state(
            "Data Quality Report",
            "Missing values, duplicate records and invalid "
            "entries will be identified here."
        )

    with features:
        empty_state(
            "Feature Selection",
            "Select relevant numerical features for "
            "K-Means clustering."
        )
