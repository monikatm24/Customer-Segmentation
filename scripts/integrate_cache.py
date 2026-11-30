
"""Integrate session-level caching into analytical pages."""

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

TARGETS = {
    "views/dashboard.py": (
        "run_dashboard_visualizations",
        "dashboard"
    ),
    "views/business.py": (
        "run_business_visualizations",
        "business"
    )
}

CACHE_IMPORT = """
from src.performance_cache import (
    build_cache_signature,
    get_session_cached_result
)

"""


def build_updated_source(path, function_name, namespace):

    source = path.read_text(encoding="utf-8-sig")

    if "from src.performance_cache import" in source:
        raise RuntimeError(
            f"Caching is already integrated in {path.name}."
        )

    tree = ast.parse(source)

    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == function_name
    ]

    if len(calls) != 1:
        raise RuntimeError(
            f"Expected one {function_name} call in "
            f"{path.name}, found {len(calls)}."
        )

    call = calls[0]

    original = ast.get_source_segment(source, call)

    if not original:
        raise RuntimeError("Unable to locate original call.")

    replacement = (
        "get_session_cached_result(\n"
        f"    {namespace!r},\n"
        "    build_cache_signature(\n"
        '        st.session_state.get("cleaned_dataset"),\n'
        '        st.session_state.get("model_results"),\n'
        '        st.session_state.get("selected_features")\n'
        "    ),\n"
        f"    lambda: {original}\n"
        ")"
    )

    if source.count(original) != 1:
        raise RuntimeError(
            "Original call is not uniquely identifiable."
        )

    updated = source.replace(
        original,
        replacement,
        1
    )

    tree = ast.parse(updated)

    imports = [
        node
        for node in tree.body
        if isinstance(node, (ast.Import, ast.ImportFrom))
    ]

    if not imports:
        raise RuntimeError("No import statements found.")

    insertion_line = imports[-1].end_lineno

    lines = updated.splitlines(keepends=True)

    lines.insert(insertion_line, CACHE_IMPORT)

    updated = "".join(lines)

    compile(updated, str(path), "exec")

    return updated


def main():

    updates = {}

    # Validate both files before modifying either file.
    for filename, settings in TARGETS.items():

        path = ROOT / filename

        updates[path] = build_updated_source(
            path,
            *settings
        )

    for path, source in updates.items():

        path.write_text(
            source,
            encoding="utf-8"
        )

        print(
            f"Cache integrated: {path.relative_to(ROOT)}"
        )

    print("Application cache integration completed.")


if __name__ == "__main__":
    main()
