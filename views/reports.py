
import streamlit as st

from src.ui_components import (
    page_header,
    section_header,
    info_card,
    status_message
)


def render():

    page_header(
        "Reports & Export",
        "Generate and download customer segmentation "
        "results, model evaluation and analytical reports."
    )

    section_header("Available Reports")

    left, right = st.columns(2)

    with left:

        info_card(
            "Segmented Customer Dataset",
            "Export customer records with assigned "
            "clusters and segment names."
        )

        st.button(
            "Download Segmented CSV",
            disabled=True,
            width="stretch"
        )

        info_card(
            "Customer Segment Summary",
            "Export segment sizes, percentages and "
            "customer characteristics."
        )

        st.button(
            "Download Segment Summary",
            disabled=True,
            width="stretch"
        )

    with right:

        info_card(
            "Model Evaluation Report",
            "Export clustering parameters, silhouette "
            "scores and inertia results."
        )

        st.button(
            "Download Model Evaluation",
            disabled=True,
            width="stretch"
        )

        info_card(
            "Analytical Summary",
            "Generate a consolidated report containing "
            "customer insights and recommendations."
        )

        st.button(
            "Download Analytical Report",
            disabled=True,
            width="stretch"
        )

    status_message(
        "Reports will become available after "
        "successful dataset analysis and model training.",
        status="info"
    )
