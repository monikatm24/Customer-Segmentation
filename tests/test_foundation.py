
from pathlib import Path
from importlib import import_module

import pytest

from src.navigation import PAGES
from src import ui_components


# ========================================
# Project root directory
# ========================================

BASE_DIR = Path(__file__).resolve().parent.parent


# ========================================
# Expected application modules
# ========================================

EXPECTED_PAGES = {
    "Dashboard": "dashboard",
    "Dataset Management": "dataset",
    "Exploratory Data Analysis": "eda",
    "Model Training": "training",
    "Customer Segmentation": "segmentation",
    "Customer Prediction": "prediction",
    "Business Intelligence": "business",
    "Reports & Export": "reports"
}


# ========================================
# Test 1: Required project directories
# ========================================

def test_project_directories():

    required_directories = [
        ".streamlit",
        "assets",
        "data",
        "views",
        "src",
        "models",
        "tests",
        "docs"
    ]

    for directory in required_directories:

        assert (BASE_DIR / directory).is_dir(), (
            f"Missing directory: {directory}"
        )


# ========================================
# Test 2: Required project files
# ========================================

def test_required_files():

    required_files = [
        "app.py",
        "requirements.txt",
        ".gitignore",
        ".streamlit/config.toml",
        "assets/styles.css",
        "src/__init__.py",
        "src/navigation.py",
        "src/ui_components.py",
        "views/__init__.py"
    ]

    for file in required_files:

        assert (BASE_DIR / file).is_file(), (
            f"Missing file: {file}"
        )


# ========================================
# Test 3: Navigation module count
# ========================================

def test_navigation_count():

    assert len(PAGES) == 8


# ========================================
# Test 4: Navigation module names
# ========================================

def test_navigation_names():

    assert list(PAGES) == list(EXPECTED_PAGES)


# ========================================
# Test 5: Navigation metadata
# ========================================

def test_navigation_metadata():

    for page_name, details in PAGES.items():

        assert details.get("icon"), (
            f"Missing icon: {page_name}"
        )

        assert details.get("description"), (
            f"Missing description: {page_name}"
        )


# ========================================
# Tests 6-13: Individual page modules
# ========================================

@pytest.mark.parametrize(
    "module_name",
    list(EXPECTED_PAGES.values())
)
def test_page_module(module_name):

    module = import_module(f"views.{module_name}")

    assert hasattr(module, "render"), (
        f"Missing render function: {module_name}"
    )

    assert callable(module.render)


# ========================================
# Test 14: Reusable UI components
# ========================================

def test_ui_components():

    required_functions = [
        "load_css",
        "render_brand",
        "page_header",
        "metric_card",
        "metric_row",
        "info_card",
        "section_header",
        "status_message",
        "empty_state",
        "render_footer"
    ]

    for function_name in required_functions:

        function = getattr(
            ui_components,
            function_name,
            None
        )

        assert callable(function), (
            f"Missing UI component: {function_name}"
        )


# ========================================
# Test 15: Stylesheet availability
# ========================================

def test_stylesheet():

    css_path = BASE_DIR / "assets" / "styles.css"

    css_content = css_path.read_text(
        encoding="utf-8"
    )

    assert css_content.strip()

    required_classes = [
        ".brand-name",
        ".brand-subtitle",
        ".page-title",
        ".page-description",
        ".info-card",
        ".app-footer"
    ]

    for class_name in required_classes:

        assert class_name in css_content, (
            f"Missing CSS class: {class_name}"
        )
