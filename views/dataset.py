
import pandas as pd
import streamlit as st

from src.ui_components import (
    page_header,
    metric_row,
    info_card,
    empty_state,
    section_header
)

from src.data_loader import (
    load_default_dataset,
    load_csv,
    get_dataset_metadata,
    DatasetLoadError
)

from src.validation import validate_dataset

from src.preprocessing import (
    clean_dataset,
    DatasetCleaningError
)

from src.session_manager import (
    initialize_session,
    save_dataset,
    has_dataset,
    clear_dataset,
    reset_model_state
)

from src.feature_selection import (
    get_available_features,
    get_recommended_features,
    validate_feature_selection,
    prepare_feature_matrix,
    get_feature_statistics,
    FeatureSelectionError
)


# ========================================
# Process dataset
# ========================================

def process_dataset(df, source):

    validation = validate_dataset(df)

    if validation["errors"]:

        raise DatasetCleaningError(
            " ".join(validation["errors"])
        )

    cleaned_df, cleaning_report = (
        clean_dataset(df)
    )

    metadata = get_dataset_metadata(
        cleaned_df
    )

    save_dataset(
        raw_df=df,
        cleaned_df=cleaned_df,
        source=source,
        metadata=metadata,
        validation_report=validation,
        cleaning_report=cleaning_report
    )

    st.session_state.pop(
        "feature_selection_widget",
        None
    )


# ========================================
# Dataset loading controls
# ========================================

def render_loading_controls():

    left, right = st.columns(2)

    with left:

        info_card(
            "Default Dataset",
            "Load the original Mall Customers "
            "dataset for customer segmentation."
        )

        if st.button(
            "Load Default Dataset",
            type="primary",
            width="stretch"
        ):

            try:

                with st.spinner(
                    "Loading and processing dataset..."
                ):

                    df = load_default_dataset()

                    process_dataset(
                        df,
                        "Mall_Customers.csv"
                    )

                st.success(
                    "Default dataset loaded successfully."
                )

            except (
                DatasetLoadError,
                DatasetCleaningError
            ) as error:

                st.error(str(error))

    with right:

        info_card(
            "Custom Dataset",
            "Upload a compatible customer CSV file."
        )

        uploaded_file = st.file_uploader(
            "Upload CSV dataset",
            type=["csv"],
            key="customer_csv_upload"
        )

        if st.button(
            "Process Uploaded Dataset",
            disabled=uploaded_file is None,
            width="stretch"
        ):

            try:

                with st.spinner(
                    "Validating and cleaning dataset..."
                ):

                    df = load_csv(uploaded_file)

                    process_dataset(
                        df,
                        uploaded_file.name
                    )

                st.success(
                    "Uploaded dataset processed successfully."
                )

            except (
                DatasetLoadError,
                DatasetCleaningError
            ) as error:

                st.error(str(error))


# ========================================
# Dataset metrics
# ========================================

def render_dataset_metrics():

    if has_dataset():

        metadata = (
            st.session_state.dataset_metadata
        )

        metrics = [
            {
                "label": "Total Records",
                "value": metadata["total_records"]
            },
            {
                "label": "Total Columns",
                "value": metadata["total_columns"]
            },
            {
                "label": "Missing Values",
                "value": metadata["missing_values"]
            },
            {
                "label": "Duplicate Records",
                "value": metadata["duplicate_records"]
            }
        ]

    else:

        metrics = [
            {"label": "Total Records", "value": "—"},
            {"label": "Total Columns", "value": "—"},
            {"label": "Missing Values", "value": "—"},
            {"label": "Duplicate Records", "value": "—"}
        ]

    metric_row(metrics)


# ========================================
# Dataset preview
# ========================================

def render_data_preview():

    if not has_dataset():

        empty_state(
            "No Dataset Loaded",
            "Load the default dataset or upload "
            "a compatible CSV file."
        )

        return

    df = st.session_state.cleaned_dataset

    section_header(
        "Customer Records",
        "Explore the processed customer dataset."
    )

    st.caption(
        f"Active dataset: "
        f"{st.session_state.dataset_source}"
    )

    preview_type = st.radio(
        "Dataset version",
        ["Cleaned Dataset", "Original Dataset"],
        horizontal=True
    )

    if preview_type == "Original Dataset":

        df = st.session_state.raw_dataset

    search = st.text_input(
        "Search customer records",
        placeholder="Enter a customer ID or value"
    )

    if search.strip():

        mask = (
            df.astype(str)
            .apply(
                lambda column: column.str.contains(
                    search.strip(),
                    case=False,
                    regex=False,
                    na=False
                )
            )
            .any(axis=1)
        )

        df = df.loc[mask]

    st.dataframe(
        df,
        width="stretch",
        hide_index=True
    )

    st.caption(
        f"Displaying {len(df)} customer records."
    )

    with st.expander("Dataset Column Information"):

        column_info = pd.DataFrame({
            "Column": df.columns,
            "Data Type": [
                str(dtype)
                for dtype in df.dtypes
            ],
            "Non-null Values": [
                int(df[column].notna().sum())
                for column in df.columns
            ]
        })

        st.dataframe(
            column_info,
            width="stretch",
            hide_index=True
        )


# ========================================
# Data quality report
# ========================================

def render_data_quality():

    if not has_dataset():

        empty_state(
            "No Quality Report",
            "Load a dataset to view validation "
            "and cleaning results."
        )

        return

    validation = (
        st.session_state.validation_report
    )

    cleaning = (
        st.session_state.cleaning_report
    )

    section_header("Initial Validation Report")

    if validation["is_valid"]:

        st.success(
            "The original dataset passed "
            "all validation checks."
        )

    else:

        for warning in validation["warnings"]:
            st.warning(warning)

    quality_table = pd.DataFrame({
        "Quality Check": [
            "Missing Values",
            "Invalid Values",
            "Duplicate Records",
            "Duplicate Customer IDs"
        ],
        "Detected Issues": [
            validation["total_missing_values"],
            validation["total_invalid_values"],
            validation["duplicate_records"],
            validation["duplicate_customer_ids"]
        ]
    })

    st.dataframe(
        quality_table,
        width="stretch",
        hide_index=True
    )

    st.divider()

    section_header("Data Cleaning Report")

    metric_row([
        {
            "label": "Original Records",
            "value": cleaning["original_records"]
        },
        {
            "label": "Cleaned Records",
            "value": cleaning["final_records"]
        },
        {
            "label": "Removed Records",
            "value": cleaning["total_rows_removed"]
        },
        {
            "label": "Data Retention",
            "value": (
                f"{cleaning['retention_percentage']:.2f}%"
            )
        }
    ])

    cleaning_table = pd.DataFrame({
        "Cleaning Operation": [
            "Missing rows removed",
            "Invalid rows removed",
            "Duplicate rows removed",
            "Conflicting ID rows removed"
        ],
        "Records Removed": [
            cleaning["missing_rows_removed"],
            cleaning["invalid_rows_removed"],
            cleaning["duplicate_rows_removed"],
            cleaning["duplicate_id_rows_removed"]
        ]
    })

    st.dataframe(
        cleaning_table,
        width="stretch",
        hide_index=True
    )

    st.progress(
        cleaning["retention_percentage"] / 100
    )

    if cleaning["final_validation"]["is_valid"]:

        st.success(
            "The cleaned dataset passed "
            "all final validation checks."
        )

    if cleaning["total_rows_removed"] > 0:

        st.warning(
            "Some records were removed during cleaning. "
            "Review the cleaning report before training."
        )


# ========================================
# Feature selection callbacks
# ========================================

def restore_recommended_features():

    df = st.session_state.cleaned_dataset

    st.session_state.feature_selection_widget = (
        get_recommended_features(df)
    )


def clear_dataset_and_features():

    clear_dataset()

    st.session_state.pop(
        "feature_selection_widget",
        None
    )


# ========================================
# Feature selection
# ========================================

def render_feature_selection():

    if not has_dataset():

        empty_state(
            "No Dataset Available",
            "Load a dataset before selecting features."
        )

        return

    df = st.session_state.cleaned_dataset

    section_header(
        "Clustering Feature Configuration",
        "Choose the numerical attributes used "
        "for customer segmentation."
    )

    available = get_available_features(df)

    recommended = get_recommended_features(df)

    info_card(
        "Recommended Configuration",
        "Annual Income and Spending Score are "
        "recommended for standard customer "
        "segmentation. Add Age to explore "
        "three-dimensional clustering."
    )

    if "feature_selection_widget" not in st.session_state:

        st.session_state.feature_selection_widget = [
            feature
            for feature in st.session_state.selected_features
            if feature in available
        ]

    selected = st.multiselect(
        "Select clustering features",
        options=available,
        key="feature_selection_widget",
        help="Select at least two numerical features."
    )

    st.button(
        "Restore Recommended Features",
        on_click=restore_recommended_features
    )

    validation = validate_feature_selection(
        df,
        selected
    )

    metric_row([
        {
            "label": "Customer Records",
            "value": len(df)
        },
        {
            "label": "Selected Features",
            "value": len(selected)
        },
        {
            "label": "Dimensions",
            "value": f"{len(selected)}D"
        }
    ])

    matrix = None

    if not validation["is_valid"]:

        for error in validation["errors"]:
            st.warning(error)

    else:

        try:

            matrix = prepare_feature_matrix(
                df,
                selected
            )

        except FeatureSelectionError as error:

            st.warning(str(error))

    if matrix is not None:

        st.success(
            "The selected feature configuration is valid."
        )

        st.caption(
            f"Feature matrix shape: {matrix.shape}"
        )

    if st.button(
        "Apply Feature Selection",
        type="primary",
        disabled=matrix is None,
        width="stretch"
    ):

        if selected != st.session_state.selected_features:

            st.session_state.selected_features = (
                selected.copy()
            )

            reset_model_state()

        st.success(
            "Feature selection saved successfully."
        )

    active = st.session_state.selected_features

    st.info(
        "Active clustering features: "
        + ", ".join(active)
    )

    if selected != active:

        st.warning(
            "You have unapplied feature changes. "
            "Click Apply Feature Selection to save them."
        )

    if matrix is not None:

        st.divider()

        section_header(
            "Feature Statistics",
            "Descriptive statistics of the "
            "currently selected features."
        )

        statistics = get_feature_statistics(
            df,
            selected
        )

        st.dataframe(
            statistics,
            width="stretch",
            hide_index=True
        )

        with st.expander("Preview Feature Matrix"):

            st.dataframe(
                matrix.head(20),
                width="stretch",
                hide_index=True
            )

            st.caption(
                "Displaying the first 20 records "
                "before feature scaling."
            )

    st.divider()

    section_header("Feature Usage Guide")

    usage_table = pd.DataFrame({
        "Feature": [
            "CustomerID",
            "Gender",
            "Age",
            "Annual Income (k$)",
            "Spending Score (1-100)"
        ],
        "Usage": [
            "Identification only",
            "Demographic analysis",
            "Optional clustering feature",
            "Recommended clustering feature",
            "Recommended clustering feature"
        ]
    })

    st.dataframe(
        usage_table,
        width="stretch",
        hide_index=True
    )

    st.caption(
        "Feature scaling will be performed "
        "during model training."
    )


# ========================================
# Main dataset page
# ========================================

def render():

    initialize_session()

    page_header(
        "Dataset Management",
        "Upload, validate, clean and manage "
        "customer datasets."
    )

    render_loading_controls()

    st.divider()

    render_dataset_metrics()

    if has_dataset():

        st.caption(
            "Metrics describe the active cleaned dataset."
        )

        st.info(
            f"Active dataset: "
            f"{st.session_state.dataset_source}"
        )

        st.button(
            "Clear Active Dataset",
            on_click=clear_dataset_and_features
        )

    st.divider()

    preview_tab, quality_tab, feature_tab = st.tabs([
        "Data Preview",
        "Data Quality",
        "Feature Selection"
    ])

    with preview_tab:
        render_data_preview()

    with quality_tab:
        render_data_quality()

    with feature_tab:
        render_feature_selection()
