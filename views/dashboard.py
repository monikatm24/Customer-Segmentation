
import streamlit as st

from src.ui_components import (
    page_header,
    metric_row,
    info_card,
    section_header,
    status_message
)

from src.navigation import navigate_to


def render():

    page_header(
        "Customer Intelligence Dashboard",
        "Understand customer behaviour, discover meaningful "
        "segments and support data-driven business decisions."
    )

    metric_row([
        {"label": "Total Customers", "value": "—"},
        {"label": "Average Income", "value": "—"},
        {"label": "Spending Score", "value": "—"},
        {"label": "Customer Segments", "value": "—"}
    ])

    st.write("")

    left, right = st.columns(2)

    with left:
        info_card(
            "Customer Analytics",
            "Explore customer demographics, income patterns "
            "and spending behaviour through interactive "
            "visualizations."
        )

    with right:
        info_card(
            "Intelligent Segmentation",
            "Discover customer groups using unsupervised "
            "machine learning and K-Means clustering."
        )

    section_header("Getting Started")

    status_message(
        "Load a customer dataset to begin your analysis.",
        status="info"
    )

    st.button(
        "Explore Customer Data",
        type="primary",
        on_click=navigate_to,
        args=("Dataset Management",)
    )
