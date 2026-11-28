
import streamlit as st

from src.ui_components import (
    page_header,
    metric_row,
    empty_state,
    status_message
)

from src.navigation import navigate_to


def render():

    page_header(
        "Customer Segmentation",
        "Explore customer clusters and understand "
        "the characteristics of each segment."
    )

    metric_row([
        {"label": "Customer Segments", "value": "—"},
        {"label": "Segmented Customers", "value": "—"},
        {"label": "Largest Segment", "value": "—"},
        {"label": "Smallest Segment", "value": "—"}
    ])

    st.write("")

    visualization, profiles, records = st.tabs([
        "Cluster Visualization",
        "Segment Profiles",
        "Customer Records"
    ])

    with visualization:

        st.radio(
            "Visualization mode",
            ["2D Visualization", "3D Visualization"],
            horizontal=True,
            disabled=True
        )

        empty_state(
            "Cluster Visualization",
            "Interactive customer clusters will appear "
            "after successful model training."
        )

    with profiles:

        empty_state(
            "Customer Segment Profiles",
            "Explore segment sizes, average income, "
            "spending behaviour and demographic patterns."
        )

    with records:

        empty_state(
            "Segmented Customer Records",
            "View customer records with their assigned "
            "cluster and segment name."
        )

    status_message(
        "A trained clustering model is required.",
        status="info"
    )

    st.button(
        "Go to Model Training",
        type="primary",
        on_click=navigate_to,
        args=("Model Training",)
    )
