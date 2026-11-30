
"""Session-level performance caching for SegmentIQ."""

from copy import deepcopy

import streamlit as st

from src.filters import get_dataset_signature


CACHE_KEY = "segmentiq_performance_cache"


def build_cache_signature(
    dataset,
    model_result=None,
    selected_features=None
):
    """Identify the current dataset and clustering model."""

    dataset_signature = (
        get_dataset_signature(dataset)
        if dataset is not None
        else None
    )

    metadata = (
        model_result.get("metadata", {})
        if model_result is not None
        else {}
    )

    segmented = (
        model_result.get("segmented_dataset")
        if model_result is not None
        else None
    )

    segmented_signature = (
        get_dataset_signature(segmented)
        if segmented is not None
        else None
    )

    return (
        dataset_signature,
        segmented_signature,
        tuple(selected_features or []),
        metadata.get("trained_at_utc"),
        metadata.get("selected_k"),
        repr(metadata),
        repr(
            model_result.get("metrics")
            if model_result is not None
            else None
        ),
        bool(
            model_result.get("restored", False)
            if model_result is not None
            else False
        )
    )


def get_cached_result(
    cache,
    namespace,
    signature,
    compute
):
    """Reuse a result when its input signature is unchanged."""

    entry = cache.get(namespace)

    if (
        entry is not None
        and entry["signature"] == signature
    ):

        return deepcopy(entry["result"])

    result = compute()

    cache[namespace] = {
        "signature": signature,
        "result": deepcopy(result)
    }

    return result


def get_session_cached_result(
    namespace,
    signature,
    compute
):
    """Store cached results within the current user session."""

    if CACHE_KEY not in st.session_state:

        st.session_state[CACHE_KEY] = {}

    return get_cached_result(
        st.session_state[CACHE_KEY],
        namespace,
        signature,
        compute
    )


def clear_performance_cache():
    """Remove all cached analytical results."""

    st.session_state.pop(CACHE_KEY, None)
