
from pathlib import Path
from html import escape

import streamlit as st


# ========================================
# Project paths
# ========================================

BASE_DIR = Path(__file__).resolve().parent.parent
CSS_PATH = BASE_DIR / "assets" / "styles.css"


# ========================================
# Load custom CSS
# ========================================

def load_css():
    """Load the application's custom stylesheet."""

    if CSS_PATH.exists():
        css = CSS_PATH.read_text(encoding="utf-8")
        st.html(f"<style>{css}</style>")
    else:
        st.warning("Custom stylesheet could not be found.")


# ========================================
# Sidebar branding
# ========================================

def render_brand():
    """Display SegmentIQ branding."""

    st.html(
        '<div class="brand-name">SegmentIQ</div>'
        '<div class="brand-subtitle">'
        'Customer Intelligence &amp; Analytics'
        '</div>'
    )


# ========================================
# Page header
# ========================================

def page_header(title, description=""):
    """Display a consistent page heading."""

    st.html(
        f'<div class="page-title">'
        f'{escape(str(title))}</div>'
        f'<div class="page-description">'
        f'{escape(str(description))}</div>'
    )


# ========================================
# Metric cards
# ========================================

def metric_card(label, value, delta=None, help_text=None):
    """Display an individual metric card."""

    st.metric(
        label=label,
        value=value,
        delta=delta,
        help=help_text
    )


def metric_row(metrics):
    """Display multiple metric cards in a row."""

    if not metrics:
        return

    columns = st.columns(len(metrics))

    for column, metric in zip(columns, metrics):

        with column:

            metric_card(
                label=metric["label"],
                value=metric["value"],
                delta=metric.get("delta"),
                help_text=metric.get("help")
            )


# ========================================
# Information card
# ========================================

def info_card(title, description):
    """Display a styled information card."""

    st.html(
        f'<div class="info-card">'
        f'<h3>{escape(str(title))}</h3>'
        f'<p>{escape(str(description))}</p>'
        f'</div>'
    )


# ========================================
# Section heading
# ========================================

def section_header(title, description=None):
    """Display a section heading."""

    st.subheader(title)

    if description:
        st.caption(description)


# ========================================
# Status messages
# ========================================

def status_message(message, status="info"):
    """Display an appropriate status message."""

    if status == "success":
        st.success(message)

    elif status == "warning":
        st.warning(message)

    elif status == "error":
        st.error(message)

    else:
        st.info(message)


# ========================================
# Empty state
# ========================================

def empty_state(title, description):
    """Display a message when data is unavailable."""

    info_card(title, description)


# ========================================
# Application footer
# ========================================

def render_footer():
    """Display a consistent application footer."""

    st.html(
        '<div class="app-footer">'
        'SegmentIQ | '
        'Customer Segmentation Using K-Means Clustering'
        '</div>'
    )
