
"""Performance baseline audit for SegmentIQ."""

import sys
import tracemalloc

from pathlib import Path
from time import perf_counter
from statistics import median

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

from src.data_loader import load_default_dataset
from src.preprocessing import clean_dataset
from src.model_training import run_model_training
from src.segment_charts import run_segment_charts
from src.business_visualizations import run_business_visualizations
from src.dashboard_visualizations import run_dashboard_visualizations
from src.report_analytical import run_analytical_report


def benchmark(name, function, repetitions=3):
    """Measure execution time and traced Python memory."""

    durations = []

    result = None

    for _ in range(repetitions):

        start = perf_counter()

        result = function()

        durations.append(perf_counter() - start)

    tracemalloc.start()

    try:

        function()

        _, peak = tracemalloc.get_traced_memory()

    finally:

        tracemalloc.stop()

    print(
        f"{name:<32}"
        f"{median(durations):>10.3f} s"
        f"{peak / (1024 ** 2):>12.2f} MB"
    )

    return result


def audit_project_files():
    """Count project source and test files."""

    print("\nPROJECT STRUCTURE")
    print("-" * 60)

    for directory in ("src", "views", "tests"):

        files = list(
            (ROOT / directory).rglob("*.py")
        )

        lines = sum(
            len(
                file.read_text(
                    encoding="utf-8-sig"
                ).splitlines()
            )
            for file in files
        )

        print(
            f"{directory:<15}"
            f"Files: {len(files):<8}"
            f"Lines: {lines}"
        )


def main():

    print("=" * 60)
    print("SEGMENTIQ - PERFORMANCE BASELINE AUDIT")
    print("=" * 60)

    audit_project_files()

    print("\nPERFORMANCE BENCHMARK")
    print("-" * 60)

    print(
        f"{'Operation':<32}"
        f"{'Time':>12}"
        f"{'Peak Memory':>15}"
    )

    print("-" * 60)

    raw = benchmark(
        "Dataset Loading",
        load_default_dataset
    )

    cleaned, _ = benchmark(
        "Dataset Cleaning",
        lambda: clean_dataset(raw)
    )

    model = benchmark(
        "K-Means Model Training",
        lambda: run_model_training(
            cleaned,
            mode="manual",
            manual_k=5
        )
    )

    segmented = model["segmented_dataset"]

    benchmark(
        "Segmentation Analytics",
        lambda: run_segment_charts(segmented)
    )

    benchmark(
        "Business Intelligence",
        lambda: run_business_visualizations(segmented)
    )

    benchmark(
        "Dashboard Generation",
        lambda: run_dashboard_visualizations(
            cleaned,
            model
        )
    )

    benchmark(
        "Analytical Report Generation",
        lambda: run_analytical_report(
            cleaned,
            model
        )
    )

    print("-" * 60)

    print(f"Customers: {len(cleaned)}")
    print(f"Clusters: {model['selected_k']}")
    print("Audit completed successfully.")


if __name__ == "__main__":
    main()
