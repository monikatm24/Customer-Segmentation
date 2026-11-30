
import streamlit as st

from src.ui_components import load_css, render_footer
from src.navigation import render_sidebar
from src.error_handler import render_page_safely

from views import (
    dashboard,
    dataset,
    eda,
    training,
    segmentation,
    prediction,
    business,
    reports
)


st.set_page_config(
    page_title="SegmentIQ | Customer Intelligence",
    page_icon="\U0001F4CA",
    layout="wide",
    initial_sidebar_state="expanded"
)


PAGE_ROUTES = {
    "Dashboard": dashboard.render,
    "Dataset Management": dataset.render,
    "Exploratory Data Analysis": eda.render,
    "Model Training": training.render,
    "Customer Segmentation": segmentation.render,
    "Customer Prediction": prediction.render,
    "Business Intelligence": business.render,
    "Reports & Export": reports.render
}


def main():

    load_css()

    selected_page = render_sidebar()

    page_function = PAGE_ROUTES.get(
        selected_page,
        dashboard.render
    )

    render_page_safely(
        page_function,
        selected_page
    )

    render_footer()


if __name__ == "__main__":

    main()
