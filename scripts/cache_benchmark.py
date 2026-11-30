
"""Benchmark SegmentIQ analytical caching."""

import sys
import json

from pathlib import Path
from statistics import median
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data_loader import load_default_dataset
from src.preprocessing import clean_dataset
from src.model_training import run_model_training
from src.dashboard_visualizations import run_dashboard_visualizations
from src.business_visualizations import run_business_visualizations

from src.performance_cache import (
    build_cache_signature,
    get_cached_result
)


def measure(function, repetitions=5):

    durations = []

    for _ in range(repetitions):

        start = perf_counter()
        function()
        durations.append(perf_counter() - start)

    return median(durations)


def benchmark(name, namespace, dataset, model, compute):

    cache = {}
    calls = 0

    def tracked_compute():

        nonlocal calls

        calls += 1

        return compute()

    def cached_compute():

        signature = build_cache_signature(
            dataset,
            model,
            model["features"]
        )

        return get_cached_result(
            cache,
            namespace,
            signature,
            tracked_compute
        )

    # Warm up before measuring.
    compute()

    uncached_time = measure(compute)

    start = perf_counter()

    first_result = cached_compute()

    first_time = perf_counter() - start

    original_charts = {
        key: chart.to_json(remove_uids=True)
        for key, chart in first_result["charts"].items()
    }

    cached_time = measure(cached_compute)

    cached_result = cached_compute()

    assert calls == 1, "Unexpected recalculation"

    assert first_result["status"] == "success"

    assert cached_result["status"] == first_result["status"]

    assert set(cached_result["charts"]) == set(
        original_charts
    )

    for key, original_json in original_charts.items():

        cached_json = cached_result["charts"][key].to_json(
            remove_uids=True
        )

        assert json.loads(cached_json) == json.loads(original_json), (
            f"Cached chart differs: {key}"
        )

    improvement = (
        (uncached_time - cached_time)
        / uncached_time
    ) * 100

    speedup = uncached_time / cached_time

    print(f"\n{name}")
    print("-" * 50)
    print(f"Uncached execution : {uncached_time:.6f} s")
    print(f"First cached call  : {first_time:.6f} s")
    print(f"Cache hit          : {cached_time:.6f} s")
    print(f"Time reduction     : {improvement:.2f}%")
    print(f"Speedup            : {speedup:.2f}x")
    print(f"Actual calculations: {calls}")
    print("Chart consistency  : PASSED")
    print("Cache reuse        : PASSED")


def main():

    print("=" * 50)
    print("SEGMENTIQ - CACHE PERFORMANCE BENCHMARK")
    print("=" * 50)

    dataset, _ = clean_dataset(
        load_default_dataset()
    )

    model = run_model_training(
        dataset,
        mode="manual",
        manual_k=5
    )

    benchmark(
        "Dashboard",
        "dashboard",
        dataset,
        model,
        lambda: run_dashboard_visualizations(
            dataset,
            model,
            model["features"]
        )
    )

    benchmark(
        "Business Intelligence",
        "business",
        dataset,
        model,
        lambda: run_business_visualizations(
            model["segmented_dataset"]
        )
    )

    print("\n" + "=" * 50)
    print("Cache verification completed successfully.")


if __name__ == "__main__":
    main()
