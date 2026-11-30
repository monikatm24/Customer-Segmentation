
"""Business Intelligence interface for SegmentIQ."""

import streamlit as st

from src.session_manager import initialize_session

from src.navigation import navigate_to

from src.ui_components import (
    page_header,
    section_header,
    empty_state
)

from src.business_visualizations import (
    run_business_visualizations,
    export_business_chart_html
)

from views.segmentation import get_active_segmentation

from src.performance_cache import (
    build_cache_signature,
    get_session_cached_result
)



def render_chart(result, chart_name):

    st.plotly_chart(
        result["charts"][chart_name],
        width="stretch",
        theme=None,
        config=result["chart_config"],
        key=f"business_chart_{chart_name}"
    )


def render_overview(result):

    insights = result["strategy_results"]["insights"]

    overview = insights["overview"]

    summary = result["summary"]

    columns = st.columns(4)

    columns[0].metric(
        "Customers Analyzed",
        f"{overview['total_customers']:,}"
    )

    columns[1].metric(
        "Customer Segments",
        overview["total_segments"]
    )

    columns[2].metric(
        "Suggested Opportunities",
        summary["total_opportunities"]
    )

    columns[3].metric(
        "High Priority Segments",
        summary["high_priority"]
    )


def render_customer_insights(result):

    insights = result["strategy_results"]["insights"]

    overview = insights["overview"]

    section_header(
        "Customer Insights",
        "Understand the characteristics of each customer segment."
    )

    columns = st.columns(3)

    columns[0].metric(
        "Average Age",
        f"{overview['average_age']:.1f} years"
    )

    columns[1].metric(
        "Average Annual Income",
        f"${overview['average_income']:.2f}k"
    )

    columns[2].metric(
        "Average Spending Score",
        f"{overview['average_spending']:.2f}"
    )

    st.subheader("Customer Segment Positioning")

    render_chart(result, "segment_comparison")

    st.subheader("Segment Performance Comparison")

    render_chart(result, "segment_differences")

    st.subheader("Segment Characteristics")

    display_columns = [
        "Segment Name",
        "Customers",
        "Percentage",
        "Average Age",
        "Average Income (k$)",
        "Average Spending Score",
        "Income Level",
        "Spending Level"
    ]

    st.dataframe(
        insights["segment_insights"][display_columns],
        width="stretch",
        hide_index=True
    )

    st.subheader("Observed Customer Characteristics")

    for observation in insights["observations"]:

        with st.expander(observation["segment_name"]):

            for statement in observation["observations"]:

                st.markdown(f"- {statement}")

    st.caption(
        "Observations are descriptive and do not establish "
        "customer preferences or causal relationships."
    )


def render_marketing_strategies(result):

    strategies = result["strategy_results"]

    section_header(
        "Marketing Strategies",
        "Explore suggested campaigns based on segment characteristics."
    )

    st.info(strategies["strategy_disclaimer"])

    render_chart(result, "marketing_focus")

    st.subheader("Marketing Strategy Overview")

    st.dataframe(
        strategies["strategy_table"],
        width="stretch",
        hide_index=True
    )

    st.subheader("Segment-Specific Campaigns")

    for strategy in strategies["strategies"]:

        with st.expander(strategy["segment_name"]):

            left, right = st.columns(2)

            with left:

                st.markdown("**Marketing Objective**")

                st.write(strategy["objective"])

                st.markdown("**Suggested Campaign**")

                st.write(strategy["campaign"])

                st.markdown("**Suggested Channel**")

                st.write(strategy["channel"])

            with right:

                st.markdown("**Suggested Offer**")

                st.write(strategy["offer"])

                st.markdown("**Suggested KPI**")

                st.write(strategy["kpi"])

                st.markdown("**KPI Formula**")

                st.write(strategy["kpi_formula"])

            st.markdown("**Recommended Actions**")

            for action in strategy["strategies"]:

                st.markdown(f"- {action}")

            st.caption(
                f"Measurement status: "
                f"{strategy['measurement_status']}"
            )


def render_business_opportunities(result):

    section_header(
        "Business Opportunities",
        "Prioritize suggested actions using heuristic opportunity scores."
    )

    st.info(result["opportunity_disclaimer"])

    summary = result["summary"]

    columns = st.columns(3)

    columns[0].metric(
        "High Priority",
        summary["high_priority"]
    )

    columns[1].metric(
        "Medium Priority",
        summary["medium_priority"]
    )

    columns[2].metric(
        "Low Priority",
        summary["low_priority"]
    )

    st.subheader("Highest Ranked Opportunities")

    st.write(", ".join(summary["top_segments"]))

    st.caption(
        f"Highest heuristic score: "
        f"{summary['highest_score']:.2f}/100"
    )

    render_chart(result, "opportunity_ranking")

    left, right = st.columns(2)

    with left:

        render_chart(
            result,
            "priority_distribution"
        )

    with right:

        render_chart(
            result,
            "score_breakdown"
        )

    st.subheader("Ranked Business Opportunities")

    display_columns = [
        "Rank",
        "Segment Name",
        "Customers",
        "Percentage",
        "Opportunity",
        "Opportunity Score",
        "Priority",
        "Suggested Action"
    ]

    st.dataframe(
        result["opportunity_table"][display_columns],
        width="stretch",
        hide_index=True
    )

    with st.expander("How opportunity scores are calculated"):

        weights = result["weights"]

        thresholds = result["thresholds"]

        st.write(
            "Opportunity scores combine segment size, "
            "relative income and relative spending."
        )

        st.latex(
            r"S = w_sS_s + w_iS_i + w_pS_p"
        )

        st.markdown(
            f"- Segment share: "
            f"{weights['segment_share']:.0%}\n"
            f"- Relative income: "
            f"{weights['relative_income']:.0%}\n"
            f"- Relative spending: "
            f"{weights['relative_spending']:.0%}"
        )

        st.write(
            "Behavior scores: Low = 0, "
            "Moderate = 50, High = 100."
        )

        st.write(
            f"High priority: {thresholds['high']:.0f} or above."
        )

        st.write(
            f"Medium priority: {thresholds['medium']:.0f} "
            f"to below {thresholds['high']:.0f}."
        )

        st.write(
            f"Low priority: below "
            f"{thresholds['medium']:.0f}."
        )

        st.caption(result["opportunity_disclaimer"])


def render_limitations(result):

    insights = result["strategy_results"]["insights"]

    with st.expander("Analysis Methodology and Limitations"):

        st.markdown("**Analysis Method**")

        st.write(insights["analysis_method"])

        st.markdown("**Recommendation Method**")

        st.write(
            result["strategy_results"]["recommendation_method"]
        )

        st.markdown("**Opportunity Scoring Method**")

        st.write(result["scoring_method"])

        st.markdown("**Limitations**")

        for limitation in insights["limitations"]:

            st.markdown(f"- {limitation}")

        st.caption(result["disclaimer"])


def render_chart_export(result):

    with st.expander("Download Interactive Charts"):

        chart_options = {
            "Customer Segment Positioning":
                "segment_comparison",

            "Segment Differences":
                "segment_differences",

            "Marketing Focus":
                "marketing_focus",

            "Opportunity Rankings":
                "opportunity_ranking",

            "Priority Distribution":
                "priority_distribution",

            "Opportunity Score Breakdown":
                "score_breakdown"
        }

        selected = st.selectbox(
            "Select chart",
            options=list(chart_options),
            key="business_export_chart"
        )

        chart_name = chart_options[selected]

        html = export_business_chart_html(
            result["charts"][chart_name]
        )

        st.download_button(
            label="Download Interactive HTML",
            data=html,
            file_name=f"{chart_name}.html",
            mime="text/html",
            key="business_download_chart"
        )


def render():

    initialize_session()

    page_header(
        "Business Intelligence",
        "Transform customer segmentation into actionable "
        "insights and suggested business strategies."
    )

    model_result = get_active_segmentation()

    if model_result is None:

        empty_state(
            "No Active Customer Segmentation",
            "Load a dataset and train a K-Means model "
            "before generating business insights."
        )

        if st.button(
            "Go to Model Training",
            key="business_go_training"
        ):

            navigate_to("Model Training")

            st.rerun()

        return

    try:

        with st.spinner("Analyzing customer segments..."):

            result = get_session_cached_result(
    'business',
    build_cache_signature(
        st.session_state.get("cleaned_dataset"),
        st.session_state.get("model_results"),
        st.session_state.get("selected_features")
    ),
    lambda: run_business_visualizations(
                model_result["segmented_dataset"]
            )
)

    except Exception as error:

        st.error(
            f"Business analysis could not be completed: {error}"
        )

        return

    render_overview(result)

    st.divider()

    insights_tab, strategies_tab, opportunities_tab = st.tabs([
        "Customer Insights",
        "Marketing Strategies",
        "Business Opportunities"
    ])

    with insights_tab:

        render_customer_insights(result)

    with strategies_tab:

        render_marketing_strategies(result)

    with opportunities_tab:

        render_business_opportunities(result)

    st.divider()

    render_limitations(result)

    render_chart_export(result)

    if st.button(
        "Proceed to Reports & Export",
        key="business_go_reports",
        type="primary"
    ):

        navigate_to("Reports & Export")

        st.rerun()
