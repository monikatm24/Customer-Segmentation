
import streamlit as st

from src.ui_components import (
    page_header,
    section_header,
    empty_state,
    status_message
)

from src.navigation import navigate_to


def render():

    page_header(
        "Exploratory Data Analysis",
        "Understand customer characteristics, distributions "
        "and relationships before model training."
    )

    status_message(
        "Dataset integration is required before "
        "visualizations can be generated.",
        status="info"
    )

    demographics, financial, relationships = st.tabs([
        "Demographics",
        "Income & Spending",
        "Feature Relationships"
    ])

    with demographics:

        section_header("Customer Demographics")

        left, right = st.columns(2)

        with left:
            empty_state(
                "Age Distribution",
                "Explore customer age groups and "
                "their distribution."
            )

        with right:
            empty_state(
                "Gender Distribution",
                "Explore the demographic composition "
                "of the dataset."
            )

    with financial:

        section_header("Financial Characteristics")

        left, right = st.columns(2)

        with left:
            empty_state(
                "Annual Income Distribution",
                "Analyze customer income patterns."
            )

        with right:
            empty_state(
                "Spending Score Distribution",
                "Analyze customer spending behaviour."
            )

    with relationships:

        empty_state(
            "Correlation Analysis",
            "Examine relationships between numerical "
            "customer features."
        )

        empty_state(
            "Income vs Spending",
            "Visualize customer behaviour using "
            "interactive scatter plots."
        )

    st.button(
        "Go to Dataset Management",
        type="primary",
        on_click=navigate_to,
        args=("Dataset Management",)
    )
