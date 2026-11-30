
"""Centralized application error handling."""

import logging

import streamlit as st


logger = logging.getLogger(__name__)


def render_page_safely(page_function, page_name):
    """Render a page with unexpected error protection."""

    try:

        page_function()

        return True

    except Exception as error:

        logger.error(
            "Page rendering failed: %s (%s)",
            page_name,
            type(error).__name__
        )

        st.error(
            "This page could not be displayed. "
            "Please try again."
        )

        st.info(
            "Your session has not been automatically reset. "
            "You can navigate to another page."
        )

        if st.button(
            "Retry Page",
            key="global_error_retry"
        ):

            st.rerun()

        return False
