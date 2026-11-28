
import streamlit as st

from src.ui_components import (
    page_header,
    metric_row,
    section_header,
    info_card,
    empty_state,
    status_message
)


def render():

    page_header(
        "Model Training",
        "Configure, train and evaluate the K-Means "
        "clustering algorithm."
    )

    metric_row([
        {"label": "Selected Clusters (K)", "value": "—"},
        {"label": "Silhouette Score", "value": "—"},
        {"label": "Model Inertia", "value": "—"},
        {"label": "Iterations", "value": "—"}
    ])

    st.write("")

    configuration, evaluation, explanation = st.tabs([
        "Model Configuration",
        "Model Evaluation",
        "How K-Means Works"
    ])

    with configuration:

        section_header("Training Configuration")

        left, right = st.columns(2)

        with left:

            st.multiselect(
                "Clustering features",
                options=[
                    "Age",
                    "Annual Income (k$)",
                    "Spending Score (1-100)"
                ],
                default=[
                    "Annual Income (k$)",
                    "Spending Score (1-100)"
                ],
                disabled=True
            )

            st.selectbox(
                "Feature scaling",
                ["StandardScaler"],
                disabled=True
            )

        with right:

            st.radio(
                "Cluster selection method",
                ["Recommended K", "Manual K"],
                disabled=True
            )

            st.slider(
                "Number of clusters",
                min_value=2,
                max_value=10,
                value=5,
                disabled=True
            )

        st.button(
            "Train K-Means Model",
            type="primary",
            disabled=True
        )

        status_message(
            "Training will be enabled after dataset "
            "preprocessing and model integration.",
            status="info"
        )

    with evaluation:

        left, right = st.columns(2)

        with left:
            empty_state(
                "Elbow Method",
                "Analyze within-cluster sum of squares "
                "for different values of K."
            )

        with right:
            empty_state(
                "Silhouette Analysis",
                "Evaluate cluster cohesion and separation."
            )

        empty_state(
            "Cluster Centroids",
            "View the centers of the trained clusters."
        )

    with explanation:

        info_card(
            "1. Initialization",
            "K-Means++ selects initial cluster centers."
        )

        info_card(
            "2. Assignment",
            "Each customer is assigned to the nearest "
            "centroid using Euclidean distance."
        )

        info_card(
            "3. Centroid Update",
            "Each centroid is recalculated as the mean "
            "of its assigned customer feature vectors."
        )

        info_card(
            "4. Convergence",
            "Assignment and update steps repeat until "
            "the stopping criterion is reached."
        )

        st.info(
            "K-Means is an unsupervised learning algorithm. "
            "Classification accuracy is not an appropriate "
            "evaluation metric for this unlabeled dataset."
        )

