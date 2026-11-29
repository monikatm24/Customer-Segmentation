
import streamlit as st

from src.ui_components import (
    page_header,
    metric_row,
    section_header,
    empty_state
)

from src.navigation import navigate_to

from src.session_manager import (
    initialize_session,
    has_dataset
)

from src.filters import render_customer_filters

from src.eda import (
    get_customer_overview,
    get_descriptive_statistics,
    get_gender_distribution,
    get_age_distribution,
    get_gender_statistics
)

from src.visualizations import (
    create_age_histogram,
    create_gender_donut,
    create_age_group_chart,
    create_age_gender_boxplot,
    create_gender_spending_chart,
    create_income_histogram,
    create_spending_histogram,
    create_income_spending_scatter,
    create_income_gender_boxplot,
    create_spending_gender_boxplot,
    create_age_spending_chart
)

from src.relationships import (
    create_correlation_heatmap,
    create_scatter_matrix,
    create_age_income_scatter,
    create_age_spending_scatter,
    get_relationship_summary
)


# ========================================
# Plotly chart configuration
# ========================================

CHART_CONFIG = {
    "displaylogo": False,
    "responsive": True,

    "toImageButtonOptions": {
        "format": "png",
        "filename": "segmentiq_chart",
        "scale": 2
    }
}


# ========================================
# Render reusable interactive chart
# ========================================

def render_chart(fig, key):

    st.plotly_chart(
        fig,
        width="stretch",
        theme=None,
        config=CHART_CONFIG,
        key=key
    )


# ========================================
# Render demographic analytics
# ========================================

def render_demographics(df):

    section_header(
        "Customer Demographics",
        "Understand the age and gender composition "
        "of your customer base."
    )

    overview = get_customer_overview(df)

    metric_row([
        {
            "label": "Customers",
            "value": overview["total_customers"]
        },
        {
            "label": "Average Age",
            "value": f"{overview['average_age']:.1f} years"
        },
        {
            "label": "Youngest Customer",
            "value": f"{int(df['Age'].min())} years"
        },
        {
            "label": "Oldest Customer",
            "value": f"{int(df['Age'].max())} years"
        }
    ])

    st.divider()

    col1, col2 = st.columns(2)

    with col1:

        render_chart(
            create_age_histogram(df),
            "eda_age_histogram"
        )

    with col2:

        render_chart(
            create_gender_donut(df),
            "eda_gender_donut"
        )

    render_chart(
        create_age_group_chart(df),
        "eda_age_groups"
    )

    col3, col4 = st.columns(2)

    with col3:

        render_chart(
            create_age_gender_boxplot(df),
            "eda_age_gender_boxplot"
        )

    with col4:

        render_chart(
            create_gender_spending_chart(df),
            "eda_gender_spending"
        )

    st.divider()

    section_header("Demographic Summary")

    gender_distribution = get_gender_distribution(df)

    age_distribution = get_age_distribution(df)

    col5, col6 = st.columns(2)

    with col5:

        st.markdown("**Gender Distribution**")

        st.dataframe(
            gender_distribution,
            width="stretch",
            hide_index=True
        )

    with col6:

        st.markdown("**Age Group Distribution**")

        st.dataframe(
            age_distribution,
            width="stretch",
            hide_index=True
        )

    largest_age_group = age_distribution.loc[
        age_distribution["Customers"].idxmax()
    ]

    st.info(
        f"One of the largest age groups is "
        f"{largest_age_group['Age Group']}, "
        f"containing "
        f"{largest_age_group['Customers']} customers "
        f"({largest_age_group['Percentage']:.2f}% "
        f"of the filtered dataset)."
    )


# ========================================
# Render income and spending analytics
# ========================================

def render_income_spending(df):

    section_header(
        "Income and Spending Analytics",
        "Explore customer income distributions "
        "and spending behaviour."
    )

    overview = get_customer_overview(df)

    metric_row([
        {
            "label": "Average Annual Income",
            "value":
                f"${overview['average_income']:.2f}k"
        },
        {
            "label": "Median Annual Income",
            "value":
                f"${overview['median_income']:.2f}k"
        },
        {
            "label": "Average Spending Score",
            "value":
                f"{overview['average_spending_score']:.2f}"
        },
        {
            "label": "Median Spending Score",
            "value":
                f"{overview['median_spending_score']:.2f}"
        }
    ])

    st.divider()

    col1, col2 = st.columns(2)

    with col1:

        render_chart(
            create_income_histogram(df),
            "eda_income_histogram"
        )

    with col2:

        render_chart(
            create_spending_histogram(df),
            "eda_spending_histogram"
        )

    render_chart(
        create_income_spending_scatter(df),
        "eda_income_spending_scatter"
    )

    st.caption(
        "Each point represents a customer. "
        "Colours represent gender categories, "
        "not trained customer clusters."
    )

    col3, col4 = st.columns(2)

    with col3:

        render_chart(
            create_income_gender_boxplot(df),
            "eda_income_gender_boxplot"
        )

    with col4:

        render_chart(
            create_spending_gender_boxplot(df),
            "eda_spending_gender_boxplot"
        )

    render_chart(
        create_age_spending_chart(df),
        "eda_age_spending_chart"
    )

    st.divider()

    section_header("Gender-wise Customer Statistics")

    st.dataframe(
        get_gender_statistics(df),
        width="stretch",
        hide_index=True
    )

    st.info(
        "Spending Score is a dataset-provided "
        "behavioural indicator ranging from 1 to 100. "
        "It does not represent actual revenue, "
        "profit or money spent."
    )


# ========================================
# Render feature relationship analytics
# ========================================

def render_feature_relationships(df):

    section_header(
        "Feature Relationship Analytics",
        "Investigate relationships between "
        "age, income and spending score."
    )

    render_chart(
        create_correlation_heatmap(df),
        "eda_correlation_heatmap"
    )

    if (
        len(df) < 2
        or df[
            [
                "Age",
                "Annual Income (k$)",
                "Spending Score (1-100)"
            ]
        ].nunique().lt(2).any()
    ):

        st.warning(
            "Some correlations may be undefined "
            "because the filtered dataset has too "
            "few records or constant feature values."
        )

    st.divider()

    section_header("Correlation Summary")

    summary = get_relationship_summary(df)

    st.dataframe(
        summary,
        width="stretch",
        hide_index=True
    )

    valid_relationships = summary.dropna(
        subset=["Correlation"]
    )

    if not valid_relationships.empty:

        strongest = valid_relationships.iloc[0]

        st.info(
            f"Strongest observed linear relationship: "
            f"{strongest['Feature 1']} and "
            f"{strongest['Feature 2']}. "
            f"Pearson correlation = "
            f"{strongest['Correlation']:.4f}. "
            f"{strongest['Interpretation']}."
        )

    else:

        st.info(
            "No defined feature correlations are "
            "available for the current selection."
        )

    col1, col2 = st.columns(2)

    with col1:

        render_chart(
            create_age_income_scatter(df),
            "eda_age_income_scatter"
        )

    with col2:

        render_chart(
            create_age_spending_scatter(df),
            "eda_age_spending_scatter"
        )

    render_chart(
        create_scatter_matrix(df),
        "eda_scatter_matrix"
    )

    with st.expander("Understanding Correlation"):

        st.markdown(
            """
            Pearson correlation measures the
            strength and direction of a linear
            relationship between two numerical
            variables.

            - **+1:** Perfect positive correlation.
            - **0:** No linear correlation.
            - **-1:** Perfect negative correlation.

            Correlation does not imply causation.
            A weak linear correlation does not rule
            out nonlinear relationships.
            """
        )


# ========================================
# Render descriptive statistics
# ========================================

def render_statistics(df):

    section_header(
        "Descriptive Statistics",
        "Statistical summary of the filtered "
        "customer records."
    )

    statistics = get_descriptive_statistics(df)

    st.dataframe(
        statistics,
        width="stretch",
        hide_index=True
    )

    with st.expander(
        "Understanding Statistical Measures"
    ):

        st.markdown(
            """
            **Count:** Number of available observations.

            **Mean:** Arithmetic average of values.

            **Median:** Middle value of the
            ordered observations.

            **Standard Deviation:** Measure of
            variation around the mean.

            **Minimum and Maximum:** Smallest
            and largest observed values.

            **Percentiles:** Values describing
            the relative position of observations
            within a distribution.
            """
        )

    st.divider()

    section_header(
        "Filtered Customer Records",
        "Inspect and download the records used "
        "in the current analysis."
    )

    st.dataframe(
        df,
        width="stretch",
        hide_index=True
    )

    st.caption(
        f"Displaying {len(df)} matching customers."
    )

    csv_data = df.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="Download Filtered Customer Data",
        data=csv_data,
        file_name="segmentiq_filtered_customers.csv",
        mime="text/csv",
        key="eda_download_filtered",
        width="stretch"
    )


# ========================================
# Main EDA page
# ========================================

def render():

    initialize_session()

    page_header(
        "Exploratory Data Analysis",
        "Explore customer distributions, "
        "relationships and spending patterns."
    )

    # Handle missing dataset

    if not has_dataset():

        empty_state(
            "No Dataset Available",
            "Load the default Mall Customers dataset "
            "or upload a compatible CSV file to "
            "begin exploratory analysis."
        )

        st.button(
            "Go to Dataset Management",
            type="primary",
            on_click=navigate_to,
            args=("Dataset Management",)
        )

        return

    # Retrieve active cleaned dataset

    df = st.session_state.cleaned_dataset

    st.caption(
        f"Active dataset: "
        f"{st.session_state.dataset_source}"
    )

    # Apply interactive filters

    filtered_df = render_customer_filters(df)

    st.caption(
        "Filters affect exploratory analysis only. "
        "The active dataset and model training "
        "configuration remain unchanged."
    )

    # Prevent calculations on empty data

    if filtered_df.empty:

        empty_state(
            "No Matching Customers",
            "Adjust or reset the filters to "
            "continue exploring customer data."
        )

        return

    st.divider()

    # Analytics workspace

    (
        demographics_tab,
        income_tab,
        relationships_tab,
        statistics_tab
    ) = st.tabs([
        "Demographics",
        "Income & Spending",
        "Feature Relationships",
        "Statistics & Records"
    ])

    with demographics_tab:

        render_demographics(filtered_df)

    with income_tab:

        render_income_spending(filtered_df)

    with relationships_tab:

        render_feature_relationships(filtered_df)

    with statistics_tab:

        render_statistics(filtered_df)

    st.divider()

    st.button(
        "Proceed to Model Training",
        type="primary",
        key="eda_go_to_training",
        on_click=navigate_to,
        args=("Model Training",)
    )
