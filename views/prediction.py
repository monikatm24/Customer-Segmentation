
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
        "Customer Prediction",
        "Identify the most appropriate customer segment "
        "for a new customer using the trained model."
    )

    left, right = st.columns(2)

    with left:

        section_header("New Customer Information")

        with st.form("customer_prediction_preview"):

            st.number_input(
                "Age",
                min_value=18,
                max_value=100,
                value=30,
                disabled=True
            )

            st.number_input(
                "Annual Income (k$)",
                min_value=0.0,
                value=50.0,
                disabled=True
            )

            st.slider(
                "Spending Score",
                min_value=1,
                max_value=100,
                value=50,
                disabled=True
            )

            st.form_submit_button(
                "Predict Customer Segment",
                type="primary",
                disabled=True
            )

    with right:

        section_header("Prediction Result")

        empty_state(
            "No Prediction Available",
            "The assigned customer segment will "
            "appear here."
        )

        empty_state(
            "Prediction Explanation",
            "Understand the customer's distance from "
            "the trained cluster centroids."
        )

        empty_state(
            "Business Recommendations",
            "Explore suggested customer engagement "
            "strategies based on the assigned segment."
        )

    status_message(
        "Prediction requires a trained model and "
        "its fitted preprocessing pipeline.",
        status="info"
    )

    st.button(
        "Train a Model",
        on_click=navigate_to,
        args=("Model Training",)
    )
