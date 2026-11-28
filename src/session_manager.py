
import streamlit as st

from src.data_loader import (
    DEFAULT_CLUSTERING_FEATURES
)


def initialize_session():
    """Initialize shared application state."""

    defaults = {
        "raw_dataset": None,
        "cleaned_dataset": None,
        "dataset_source": None,
        "dataset_metadata": None,
        "validation_report": None,
        "cleaning_report": None,
        "selected_features": (
            DEFAULT_CLUSTERING_FEATURES.copy()
        ),
        "trained_model": None,
        "model_results": None,
        "segmented_dataset": None
    }

    for key, value in defaults.items():

        if key not in st.session_state:
            st.session_state[key] = value


def reset_model_state():
    """Invalidate model results when data changes."""

    st.session_state.trained_model = None
    st.session_state.model_results = None
    st.session_state.segmented_dataset = None


def save_dataset(
    raw_df,
    cleaned_df,
    source,
    metadata,
    validation_report,
    cleaning_report
):
    """Store the successfully processed dataset."""

    initialize_session()

    st.session_state.raw_dataset = raw_df.copy()

    st.session_state.cleaned_dataset = (
        cleaned_df.copy()
    )

    st.session_state.dataset_source = source

    st.session_state.dataset_metadata = metadata

    st.session_state.validation_report = (
        validation_report
    )

    st.session_state.cleaning_report = (
        cleaning_report
    )

    st.session_state.selected_features = (
        DEFAULT_CLUSTERING_FEATURES.copy()
    )

    reset_model_state()


def has_dataset():
    """Check whether a dataset is available."""

    initialize_session()

    return (
        st.session_state.cleaned_dataset
        is not None
    )


def clear_dataset():
    """Remove the active dataset and model results."""

    initialize_session()

    keys = [
        "raw_dataset",
        "cleaned_dataset",
        "dataset_source",
        "dataset_metadata",
        "validation_report",
        "cleaning_report"
    ]

    for key in keys:
        st.session_state[key] = None

    st.session_state.selected_features = (
        DEFAULT_CLUSTERING_FEATURES.copy()
    )

    reset_model_state()
