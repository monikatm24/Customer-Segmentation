
import hashlib

import pandas as pd
import streamlit as st


# ========================================
# Numerical filter configuration
# ========================================

FILTER_COLUMNS = {
    "age_range": "Age",
    "income_range": "Annual Income (k$)",
    "spending_range": "Spending Score (1-100)"
}


# ========================================
# Get available filter options
# ========================================

def get_filter_options(df):

    if df.empty:
        raise ValueError(
            "Cannot create filters for an empty dataset."
        )

    options = {
        "genders": sorted(
            df["Gender"].dropna().unique().tolist()
        )
    }

    for key, column in FILTER_COLUMNS.items():

        options[key] = (
            float(df[column].min()),
            float(df[column].max())
        )

    return options


# ========================================
# Apply customer filters
# ========================================

def filter_customers(
    df,
    genders=None,
    age_range=None,
    income_range=None,
    spending_range=None
):

    filtered_df = df.copy()

    if genders is not None:

        filtered_df = filtered_df[
            filtered_df["Gender"].isin(genders)
        ]

    selected_ranges = {
        "age_range": age_range,
        "income_range": income_range,
        "spending_range": spending_range
    }

    for key, selected_range in selected_ranges.items():

        if selected_range is None:
            continue

        minimum, maximum = selected_range

        if minimum > maximum:
            raise ValueError(
                f"Invalid filter range: {key}"
            )

        column = FILTER_COLUMNS[key]

        filtered_df = filtered_df[
            filtered_df[column].between(
                minimum,
                maximum,
                inclusive="both"
            )
        ]

    return filtered_df.reset_index(drop=True)


# ========================================
# Calculate filtering summary
# ========================================

def get_filter_summary(original_df, filtered_df):

    total = len(original_df)
    matching = len(filtered_df)

    percentage = (
        matching / total * 100
        if total > 0 else 0
    )

    return {
        "total_customers": total,
        "matching_customers": matching,
        "excluded_customers": total - matching,
        "matching_percentage": round(percentage, 2)
    }


# ========================================
# Identify the active dataset
# ========================================

def get_dataset_signature(df):

    row_hashes = pd.util.hash_pandas_object(
        df,
        index=True
    )

    signature = hashlib.sha256()

    signature.update(
        row_hashes.to_numpy().tobytes()
    )

    signature.update(
        repr(df.columns.tolist()).encode("utf-8")
    )

    signature.update(
        repr(df.dtypes.astype(str).tolist()).encode(
            "utf-8"
        )
    )

    return signature.hexdigest()


# ========================================
# Initialize filter state
# ========================================

def initialize_filter_state(df, options):

    signature = get_dataset_signature(df)

    if (
        st.session_state.get("eda_dataset_signature")
        != signature
        or "eda_applied_filters" not in st.session_state
    ):

        st.session_state.eda_dataset_signature = (
            signature
        )

        reset_customer_filters(options)


# ========================================
# Reset filter state
# ========================================

def reset_customer_filters(options):

    st.session_state.eda_applied_filters = {
        "genders": options["genders"].copy(),
        "age_range": options["age_range"],
        "income_range": options["income_range"],
        "spending_range": options["spending_range"]
    }

    widget_keys = [
        "eda_gender_widget",
        "eda_age_widget",
        "eda_income_widget",
        "eda_spending_widget"
    ]

    for key in widget_keys:

        st.session_state.pop(key, None)


# ========================================
# Render numerical range filter
# ========================================

def render_range_filter(
    label,
    bounds,
    value=None,
    key=None
):

    minimum, maximum = bounds

    if minimum == maximum:

        st.caption(
            f"{label}: {minimum:g} (constant value)"
        )

        return minimum, maximum

    if value is None:
        value = bounds

    return st.slider(
        label,
        min_value=minimum,
        max_value=maximum,
        value=value,
        key=key,
        format="%.2f"
    )


# ========================================
# Render interactive customer filters
# ========================================

def render_customer_filters(df):

    if df.empty:

        st.warning("No customer records available.")

        return df.copy()

    options = get_filter_options(df)

    initialize_filter_state(df, options)

    applied = st.session_state.eda_applied_filters

    with st.expander(
        "Customer Filters",
        expanded=True
    ):

        st.caption(
            "Filter the customer records used in "
            "exploratory analysis."
        )

        st.button(
            "Reset Filters",
            key="eda_reset_filters",
            on_click=reset_customer_filters,
            args=(options,)
        )

        with st.form("eda_customer_filters"):

            selected_genders = st.multiselect(
                "Gender",
                options=options["genders"],
                default=applied["genders"],
                key="eda_gender_widget"
            )

            col1, col2, col3 = st.columns(3)

            with col1:

                age_range = render_range_filter(
                    "Age range (years)",
                    options["age_range"],
                    value=applied["age_range"],
                    key="eda_age_widget"
                )

            with col2:

                income_range = render_range_filter(
                    "Annual income (k$)",
                    options["income_range"],
                    value=applied["income_range"],
                    key="eda_income_widget"
                )

            with col3:

                spending_range = render_range_filter(
                    "Spending score",
                    options["spending_range"],
                    value=applied["spending_range"],
                    key="eda_spending_widget"
                )

            submitted = st.form_submit_button(
                "Apply Filters",
                type="primary",
                width="stretch"
            )

        if submitted:

            st.session_state.eda_applied_filters = {
                "genders": selected_genders.copy(),
                "age_range": age_range,
                "income_range": income_range,
                "spending_range": spending_range
            }

    filtered_df = filter_customers(
        df,
        **st.session_state.eda_applied_filters
    )

    summary = get_filter_summary(
        df,
        filtered_df
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Customers",
        summary["total_customers"]
    )

    col2.metric(
        "Matching Customers",
        summary["matching_customers"]
    )

    col3.metric(
        "Matching Percentage",
        f"{summary['matching_percentage']:.2f}%"
    )

    if filtered_df.empty:

        st.warning(
            "No customers match the selected filters. "
            "Adjust or reset the filters to continue."
        )

    return filtered_df
