
"""Centralized session management for SegmentIQ."""

import streamlit as st

from src.data_loader import DEFAULT_CLUSTERING_FEATURES
from src.performance_cache import clear_performance_cache


def initialize_session():

    defaults = {
        "raw_dataset": None,
        "cleaned_dataset": None,
        "dataset_source": None,
        "dataset_metadata": None,
        "validation_report": None,
        "cleaning_report": None,

        "selected_features":
            DEFAULT_CLUSTERING_FEATURES.copy(),

        "trained_model": None,
        "model_results": None,
        "segmented_dataset": None
    }

    for key, value in defaults.items():

        if key not in st.session_state:

            st.session_state[key] = value


def reset_dependent_state():
    """Remove results dependent on the active model."""

    clear_performance_cache()

    prefixes = (
        "prediction_",
        "report_",
        "seg_"
    )

    for key in list(st.session_state.keys()):

        if key.startswith(prefixes):

            st.session_state.pop(key, None)


def reset_model_state():

    st.session_state.trained_model = None

    st.session_state.model_results = None

    st.session_state.segmented_dataset = None

    reset_dependent_state()


def reset_eda_state():

    keys = [
        "eda_dataset_signature",
        "eda_applied_filters",
        "eda_gender_widget",
        "eda_age_widget",
        "eda_income_widget",
        "eda_spending_widget"
    ]

    for key in keys:

        st.session_state.pop(key, None)


def save_dataset(
    raw_df,
    cleaned_df,
    source,
    metadata,
    validation_report,
    cleaning_report
):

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

    reset_eda_state()


def has_dataset():

    initialize_session()

    return (
        st.session_state.cleaned_dataset is not None
    )


def clear_dataset():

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

    reset_eda_state()
