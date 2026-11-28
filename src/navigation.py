
import streamlit as st

from src.ui_components import render_brand


# ========================================
# Application navigation configuration
# ========================================

PAGES = {
    "Dashboard": {
        "icon": "📊",
        "description": (
            "Overview of customer demographics, key metrics "
            "and segmentation results."
        )
    },

    "Dataset Management": {
        "icon": "📁",
        "description": (
            "Upload, validate, clean and manage "
            "customer datasets."
        )
    },

    "Exploratory Data Analysis": {
        "icon": "📈",
        "description": (
            "Explore customer distributions, relationships "
            "and spending patterns."
        )
    },

    "Model Training": {
        "icon": "⚙️",
        "description": (
            "Configure, train and evaluate the "
            "K-Means clustering model."
        )
    },

    "Customer Segmentation": {
        "icon": "👥",
        "description": (
            "Explore customer clusters and understand "
            "their unique characteristics."
        )
    },

    "Customer Prediction": {
        "icon": "🎯",
        "description": (
            "Assign new customers to trained "
            "customer segments."
        )
    },

    "Business Intelligence": {
        "icon": "💡",
        "description": (
            "Discover actionable insights and "
            "customer engagement strategies."
        )
    },

    "Reports & Export": {
        "icon": "📋",
        "description": (
            "Generate and download analytical reports "
            "and segmentation results."
        )
    }
}


# ========================================
# Navigation state
# ========================================

def initialize_navigation():
    """Initialize the selected application page."""

    if "current_page" not in st.session_state:
        st.session_state.current_page = "Dashboard"

    if st.session_state.current_page not in PAGES:
        st.session_state.current_page = "Dashboard"


def navigate_to(page_name):
    """Change the currently selected page."""

    if page_name in PAGES:
        st.session_state.current_page = page_name


# ========================================
# Sidebar navigation
# ========================================

def render_sidebar():
    """Render branding and navigation buttons."""

    initialize_navigation()

    with st.sidebar:

        render_brand()

        st.divider()

        st.caption("WORKSPACE")

        for page_name, details in PAGES.items():

            is_active = (
                st.session_state.current_page == page_name
            )

            st.button(
                label=f"{details['icon']}  {page_name}",
                key=f"nav_{page_name}",
                type="primary" if is_active else "secondary",
                width="stretch",
                on_click=navigate_to,
                args=(page_name,)
            )

        st.divider()

        st.markdown(
            """
            <div class="system-status">
                <span class="status-dot"></span>
                System ready
            </div>
            """,
            unsafe_allow_html=True
        )

        st.caption("Machine Learning Project")
        st.caption("K-Means Clustering")
        st.caption("SegmentIQ v1.0")

    return st.session_state.current_page

