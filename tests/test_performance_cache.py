
"""Tests for performance caching."""

from unittest.mock import Mock

import pandas as pd
import pytest

from src.performance_cache import (
    build_cache_signature,
    get_cached_result
)


@pytest.fixture
def dataset():

    return pd.DataFrame({
        "Age": [22, 35, 48],
        "Annual Income (k$)": [20, 60, 100],
        "Spending Score (1-100)": [25, 50, 80]
    })


def test_first_calculation():

    cache = {}

    compute = Mock(return_value={"value": 10})

    result = get_cached_result(
        cache, "dashboard", "signature", compute
    )

    assert result == {"value": 10}

    compute.assert_called_once()


def test_cache_hit():

    cache = {}

    compute = Mock(return_value={"value": 10})

    for _ in range(3):

        get_cached_result(
            cache, "dashboard", "signature", compute
        )

    compute.assert_called_once()


def test_changed_signature():

    cache = {}

    compute = Mock(return_value={"value": 10})

    get_cached_result(
        cache, "dashboard", "first", compute
    )

    get_cached_result(
        cache, "dashboard", "second", compute
    )

    assert compute.call_count == 2


def test_namespace_isolation():

    cache = {}

    compute = Mock(return_value={"value": 10})

    get_cached_result(
        cache, "dashboard", "same", compute
    )

    get_cached_result(
        cache, "business", "same", compute
    )

    assert compute.call_count == 2

    assert len(cache) == 2


def test_cache_replaces_old_entry():

    cache = {}

    for signature in range(10):

        get_cached_result(
            cache,
            "dashboard",
            signature,
            lambda: {"value": 10}
        )

    assert len(cache) == 1

    assert cache["dashboard"]["signature"] == 9


def test_cached_result_isolation():

    cache = {}

    compute = Mock(return_value={"values": [1, 2]})

    first = get_cached_result(
        cache, "dashboard", "same", compute
    )

    first["values"].append(3)

    second = get_cached_result(
        cache, "dashboard", "same", compute
    )

    assert second["values"] == [1, 2]

    second["values"].append(4)

    third = get_cached_result(
        cache, "dashboard", "same", compute
    )

    assert third["values"] == [1, 2]


def test_failed_calculation_not_cached():

    cache = {}

    compute = Mock(side_effect=ValueError("Failed"))

    with pytest.raises(ValueError):

        get_cached_result(
            cache, "dashboard", "same", compute
        )

    assert cache == {}


def test_stable_dataset_signature(dataset):

    assert build_cache_signature(dataset) == (
        build_cache_signature(dataset.copy())
    )


def test_changed_dataset_signature(dataset):

    modified = dataset.copy()

    modified.loc[0, "Age"] = 30

    assert build_cache_signature(dataset) != (
        build_cache_signature(modified)
    )


def test_changed_features(dataset):

    first = build_cache_signature(
        dataset,
        selected_features=["Age"]
    )

    second = build_cache_signature(
        dataset,
        selected_features=["Annual Income (k$)"]
    )

    assert first != second


def test_changed_model(dataset):

    first = build_cache_signature(
        dataset,
        {"metadata": {"selected_k": 3}}
    )

    second = build_cache_signature(
        dataset,
        {"metadata": {"selected_k": 5}}
    )

    assert first != second


def test_changed_segment_assignments(dataset):

    segmented = dataset.assign(
        Cluster=[0, 1, 2]
    )

    modified = segmented.copy()

    modified.loc[0, "Cluster"] = 1

    first = build_cache_signature(
        dataset,
        {"segmented_dataset": segmented}
    )

    second = build_cache_signature(
        dataset,
        {"segmented_dataset": modified}
    )

    assert first != second
