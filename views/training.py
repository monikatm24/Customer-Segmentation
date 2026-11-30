
"""
Interactive Model Training page for SegmentIQ.

Phase 5 - Step 5.9

Connects the Streamlit interface to:
- Feature preparation
- K-Means training
- Cluster recommendation
- Model evaluation
- Joblib persistence
"""

from pathlib import Path
from tempfile import TemporaryDirectory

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

from src.ml_config import (
    MODEL_NAME,
    RANDOM_STATE,
    KMEANS_INIT,
    KMEANS_N_INIT,
    KMEANS_MAX_ITER
)

from src.ml_preprocessing import prepare_ml_data

from src.model_training import (
    run_model_training,
    create_cluster_quality_chart,
    create_customer_distance_chart
)

from src.model_persistence import (
    ModelPersistenceError,
    save_model,
    load_model,
    restore_model_results,
    check_model_compatibility,
    get_model_file_info,
    delete_saved_model
)

from src.filters import get_dataset_signature

from src.session_manager import reset_dependent_state


# ========================================
# Configuration
# ========================================

CHART_CONFIG = {
    "displaylogo": False,
    "responsive": True,
    "toImageButtonOptions": {
        "format": "png",
        "filename": "segmentiq_model_chart",
        "scale": 2
    }
}


# ========================================
# 1. Session-specific model storage
# ========================================

def get_session_model_path():
    """
    Create isolated model storage for
    the current Streamlit session.

    Prevents different application users
    from overwriting each other's models.
    """

    if "training_model_directory" not in st.session_state:

        st.session_state.training_model_directory = (
            TemporaryDirectory(
                prefix="segmentiq_"
            )
        )

    directory = (
        st.session_state
        .training_model_directory.name
    )

    return (
        Path(directory)
        / "segmentiq_model.joblib"
    )


# ========================================
# 2. Store successful model results
# ========================================

def store_training_results(result):
    """
    Share the trained model with other
    SegmentIQ application pages.
    """

    st.session_state.trained_model = (
        result["pipeline"]
    )

    st.session_state.model_results = result

    st.session_state.segmented_dataset = (
        result["segmented_dataset"]
        .copy(deep=True)
    )

    reset_dependent_state()


def get_current_model():
    """
    Return the current model only when
    its dataset and features still match.
    """

    result = st.session_state.get(
        "model_results"
    )

    df = st.session_state.get(
        "cleaned_dataset"
    )

    if result is None or df is None:
        return None

    metadata = result.get(
        "metadata",
        {}
    )

    dataset_matches = (
        metadata.get("dataset_signature")
        == get_dataset_signature(df)
    )

    features_match = (
        list(result.get("features", []))
        == list(
            st.session_state.selected_features
        )
    )

    if not dataset_matches or not features_match:

        st.session_state.trained_model = None

        st.session_state.model_results = None

        st.session_state.segmented_dataset = None

        return None

    return result


# ========================================
# 3. Shared chart renderer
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
# 4. Training overview
# ========================================

def render_training_overview(
    df,
    features,
    result
):

    metric_row([

        {
            "label": "Training Customers",
            "value": f"{len(df):,}"
        },

        {
            "label": "Selected Features",
            "value": str(len(features))
        },

        {
            "label": "Algorithm",
            "value": "K-Means"
        },

        {
            "label": "Model Status",
            "value": (
                "Ready"
                if result is not None
                else "Not Trained"
            )
        }
    ])

    if result is not None:

        st.success(
            f"Active model: "
            f"{result['selected_k']} clusters "
            f"using {len(result['features'])} features."
        )

        if result.get("restored", False):

            st.caption(
                "This model was restored "
                "from a saved Joblib artifact."
            )

    else:

        st.info(
            "Configure and train a model "
            "to generate customer segments."
        )


# ========================================
# 5. Model configuration
# ========================================

def render_configuration(
    df,
    features,
    prepared
):

    section_header(
        "Training Configuration",
        "Configure the clustering model "
        "using the active cleaned dataset."
    )

    st.markdown(
        "#### Active Clustering Features"
    )

    st.dataframe(

        prepared["scaling_statistics"],

        hide_index=True,

        width="stretch"
    )

    st.caption(
        "Feature selection is managed in "
        "the Dataset Management page."
    )

    st.button(

        "Change Selected Features",

        key="training_change_features",

        on_click=navigate_to,

        args=("Dataset Management",)
    )

    st.divider()

    candidate_clusters = prepared[
        "candidate_clusters"
    ]

    st.markdown(
        "#### Cluster Selection"
    )

    mode = st.radio(

        "Cluster selection method",

        options=[
            "Automatic recommendation",
            "Manual selection"
        ],

        key="training_mode_widget"
    )

    manual_k = None

    if mode == "Manual selection":

        default_k = (
            5
            if 5 in candidate_clusters
            else candidate_clusters[0]
        )

        manual_k = st.selectbox(

            "Number of clusters (K)",

            options=candidate_clusters,

            index=candidate_clusters.index(
                default_k
            ),

            key=(
                "training_manual_k_"
                + str(candidate_clusters[-1])
            )
        )

        st.caption(
            "The model will use your selected "
            "K while still calculating an "
            "independent recommendation."
        )

    else:

        st.info(
            "SegmentIQ will evaluate candidate "
            "cluster counts using the Elbow "
            "Method and Silhouette Analysis."
        )

    st.caption(
        "Available cluster counts: "
        + ", ".join(
            map(str, candidate_clusters)
        )
    )

    with st.expander(
        "Advanced Model Configuration"
    ):

        st.write({
            "Algorithm": MODEL_NAME,
            "Scaling": "StandardScaler",
            "Initialization": KMEANS_INIT,
            "Initializations": KMEANS_N_INIT,
            "Maximum iterations": KMEANS_MAX_ITER,
            "Random state": RANDOM_STATE,
            "Distance metric": "Euclidean"
        })

        st.caption(
            "These parameters are fixed "
            "to preserve reproducibility."
        )

    st.warning(
        "Training uses the complete cleaned "
        "dataset. EDA filters do not affect "
        "model training."
    )

    if st.button(

        "Train K-Means Model",

        type="primary",

        width="stretch",

        key="training_train_button"
    ):

        try:

            with st.spinner(
                "Evaluating candidate clusters "
                "and training the model..."
            ):

                result = run_model_training(

                    df,

                    features=features,

                    mode=(
                        "automatic"
                        if mode ==
                        "Automatic recommendation"
                        else "manual"
                    ),

                    manual_k=manual_k
                )

                store_training_results(
                    result
                )

            st.session_state.training_notice = (
                "Model trained successfully."
            )

            st.rerun()

        except Exception as error:

            st.error(
                f"Model training failed: {error}"
            )

            st.caption(
                "Any previously valid model "
                "has been retained."
            )


# ========================================
# 6. Evaluation metrics
# ========================================

def render_evaluation(result):

    section_header(
        "Model Evaluation",
        "Review the actual quality of "
        "the fitted clustering model."
    )

    if result is None:

        empty_state(

            "No Trained Model",

            "Train or restore a model "
            "to view evaluation results."
        )

        return

    metrics = result["metrics"]

    metric_row([

        {
            "label": "Selected K",
            "value": str(result["selected_k"])
        },

        {
            "label": "Recommended K",
            "value": str(result["recommended_k"])
        },

        {
            "label": "Silhouette Score",
            "value": (
                f"{metrics['silhouette_score']:.4f}"
            )
        },

        {
            "label": "WCSS / Inertia",
            "value": (
                f"{metrics['inertia']:.4f}"
            )
        }
    ])

    metric_row([

        {
            "label": "Davies-Bouldin Index",
            "value": (
                f"{metrics['davies_bouldin_index']:.4f}"
            )
        },

        {
            "label": "Calinski-Harabasz Score",
            "value": (
                f"{metrics['calinski_harabasz_score']:.4f}"
            )
        },

        {
            "label": "Training Iterations",
            "value": str(
                metrics["n_iterations"]
            )
        },

        {
            "label": "Negative Silhouette",
            "value": (
                f"{metrics['negative_silhouette_percentage']:.2f}%"
            )
        }
    ])

    st.caption(
        "These are internal clustering "
        "metrics, not classification accuracy."
    )

    for warning in result.get(
        "warnings",
        []
    ):

        st.warning(warning)

    st.markdown(
        "#### Evaluation Summary"
    )

    st.dataframe(

        result["evaluation_summary"]
        .round(4),

        hide_index=True,

        width="stretch"
    )

    st.markdown(
        "#### Cluster Recommendation"
    )

    recommendation = result[
        "recommendation"
    ]

    st.write(
        f"Recommended number of clusters: "
        f"**{result['recommended_k']}**"
    )

    st.write(
        f"Selected number of clusters: "
        f"**{result['selected_k']}**"
    )

    if (
        result["selected_k"]
        == result["recommended_k"]
    ):

        st.success(
            "The selected cluster count "
            "matches the recommendation."
        )

    else:

        st.info(
            "The manually selected cluster "
            "count differs from the "
            "automatic recommendation."
        )

    with st.expander(
        "Detailed Recommendation Evidence"
    ):

        st.write(recommendation)

    comparison = result.get(
        "candidate_comparison"
    )

    if comparison is not None:

        st.markdown(
            "#### Candidate Model Comparison"
        )

        st.dataframe(

            comparison.round(4),

            hide_index=True,

            width="stretch"
        )

    charts = result.get(
        "charts",
        {}
    )

    st.markdown(
        "#### Candidate Evaluation Charts"
    )

    if charts:

        for chart_name, title in [

            ("elbow", "Elbow Method"),

            ("silhouette", "Silhouette Analysis"),

            ("recommendation", "Cluster Recommendation")
        ]:

            if chart_name in charts:

                st.markdown(
                    f"##### {title}"
                )

                render_chart(

                    charts[chart_name],

                    key=f"training_{chart_name}"
                )

    else:

        st.info(
            "Candidate evaluation charts "
            "are not stored in the saved "
            "model artifact. Retrain the "
            "model to regenerate them."
        )

    st.markdown(
        "#### Cluster Quality Analysis"
    )

    quality_chart = charts.get(
        "cluster_quality"
    )

    if quality_chart is None:

        quality_chart = (
            create_cluster_quality_chart(

                result["cluster_quality"],

                metrics["silhouette_score"]
            )
        )

    distance_chart = charts.get(
        "customer_distances"
    )

    if distance_chart is None:

        distance_chart = (
            create_customer_distance_chart(
                result["segmented_dataset"]
            )
        )

    render_chart(

        quality_chart,

        key="training_cluster_quality"
    )

    render_chart(

        distance_chart,

        key="training_customer_distances"
    )

    st.dataframe(

        result["cluster_quality"].round(4),

        hide_index=True,

        width="stretch"
    )


# ========================================
# 7. Model details and centroids
# ========================================

def render_model_details(result):

    section_header(
        "Model Details",
        "Inspect learned cluster centroids "
        "and training information."
    )

    if result is None:

        empty_state(

            "Model Details Unavailable",

            "Train or restore a model "
            "to inspect learned parameters."
        )

        return

    st.markdown(
        "#### Cluster Distribution"
    )

    st.dataframe(

        result["cluster_summary"],

        hide_index=True,

        width="stretch"
    )

    st.markdown(
        "#### Original-Scale Centroids"
    )

    st.caption(
        "Centroid coordinates expressed "
        "in the original feature units."
    )

    st.dataframe(

        result["original_centroids"]
        .round(3),

        width="stretch"
    )

    st.markdown(
        "#### Standardized Centroids"
    )

    st.caption(
        "Centroids in the standardized "
        "feature space used by K-Means."
    )

    st.dataframe(

        result["scaled_centroids"]
        .round(4),

        width="stretch"
    )

    st.markdown(
        "#### Training Metadata"
    )

    st.json(
        result["metadata"],
        expanded=False
    )

    st.markdown(
        "#### Segmented Customer Preview"
    )

    st.dataframe(

        result["segmented_dataset"].head(20),

        hide_index=True,

        width="stretch"
    )

    st.button(

        "Proceed to Customer Segmentation",

        type="primary",

        key="training_proceed_segmentation",

        on_click=navigate_to,

        args=("Customer Segmentation",)
    )


# ========================================
# 8. Model persistence interface
# ========================================

def render_model_storage(
    df,
    features,
    result
):

    section_header(
        "Model Persistence",
        "Save and restore fitted models "
        "without repeating training."
    )

    path = get_session_model_path()

    info = get_model_file_info(path)

    st.info(
        "Model storage is isolated to this "
        "application session. Saved files "
        "may be lost when the session ends "
        "or the server restarts."
    )

    if info["exists"]:

        metric_row([

            {
                "label": "Saved Model",
                "value": "Available"
            },

            {
                "label": "File Size",
                "value": (
                    f"{info['size_kb']:.2f} KB"
                )
            }
        ])

        st.caption(
            f"Filename: {info['filename']}"
        )

        st.caption(
            "Last modified (UTC): "
            + str(info["modified_at_utc"])
        )

    else:

        st.caption(
            "No model has been saved "
            "in this application session."
        )

    st.markdown(
        "#### Save Current Model"
    )

    overwrite = False

    if info["exists"]:

        overwrite = st.checkbox(

            "Replace existing saved model",

            key="training_overwrite_model"
        )

    if st.button(

        "Save Trained Model",

        disabled=(
            result is None
            or (
                info["exists"]
                and not overwrite
            )
        ),

        key="training_save_model"
    ):

        try:

            save_model(

                result,

                path=path,

                overwrite=overwrite
            )

            st.session_state.training_notice = (
                "Model saved successfully."
            )

            st.rerun()

        except ModelPersistenceError as error:

            st.error(str(error))

    st.divider()

    st.markdown(
        "#### Restore Saved Model"
    )

    if st.button(

        "Load Saved Model",

        disabled=not info["exists"],

        key="training_load_model"
    ):

        try:

            with st.spinner(
                "Restoring saved model..."
            ):

                artifact = load_model(

                    path=path,

                    trusted=True,

                    strict_versions=True
                )

                compatibility = (
                    check_model_compatibility(

                        artifact,

                        df,

                        features
                    )
                )

                if not compatibility[
                    "is_compatible"
                ]:

                    raise ModelPersistenceError(

                        " ".join(
                            compatibility["reasons"]
                        )
                    )

                restored = restore_model_results(

                    artifact,

                    df,

                    features
                )

                store_training_results(
                    restored
                )

            st.session_state.training_notice = (
                "Saved model restored successfully."
            )

            st.rerun()

        except Exception as error:

            st.error(
                f"Model restoration failed: {error}"
            )

    st.divider()

    st.markdown(
        "#### Download Model Artifact"
    )

    if info["exists"]:

        st.download_button(

            label="Download Joblib Model",

            data=path.read_bytes(),

            file_name="segmentiq_model.joblib",

            mime="application/octet-stream",

            key="training_download_model"
        )

        st.caption(
            "Keep this file private. "
            "Only deserialize trusted "
            "Joblib artifacts."
        )

    else:

        st.caption(
            "Save a model before downloading it."
        )

    st.divider()

    st.markdown(
        "#### Delete Saved Model"
    )

    confirm_delete = st.checkbox(

        "I confirm deletion of the saved model",

        disabled=not info["exists"],

        key="training_confirm_delete"
    )

    if st.button(

        "Delete Saved Model",

        disabled=(
            not info["exists"]
            or not confirm_delete
        ),

        key="training_delete_model"
    ):

        try:

            delete_saved_model(

                path=path,

                confirm=True
            )

            st.session_state.training_notice = (
                "Saved model deleted successfully. "
                "The active in-memory model "
                "has been retained."
            )

            st.rerun()

        except ModelPersistenceError as error:

            st.error(str(error))

    st.caption(
        "Deleting the saved file does not "
        "delete the active trained model."
    )


# ========================================
# 9. Educational explanations
# ========================================

def render_algorithm_explanation():

    section_header(
        "How K-Means Works",
        "Understand the machine learning "
        "algorithm behind SegmentIQ."
    )

    st.markdown("""
### 1. Feature Selection

Select meaningful numerical customer
attributes such as annual income,
spending score and optionally age.

CustomerID is an identifier, not a
clustering feature.

### 2. Feature Standardization

StandardScaler transforms features
to comparable numerical scales.
""")

    st.latex(
        r"z=\frac{x-\mu}{\sigma}"
    )

    st.markdown("""
### 3. Centroid Initialization

K-Means++ selects initial cluster
centroids to improve initialization.

### 4. Customer Assignment

Each customer is assigned to the
nearest centroid using Euclidean
distance.
""")

    st.latex(
        r"d(x,c)=\sqrt{\sum_{j=1}^{p}(x_j-c_j)^2}"
    )

    st.markdown("""
### 5. Centroid Update

Each centroid is recalculated as
the mean of its assigned customers.
""")

    st.latex(
        r"\mu_k=\frac{1}{|C_k|}"
        r"\sum_{x_i\in C_k}x_i"
    )

    st.markdown("""
### 6. Convergence

Assignment and centroid updates
repeat until the convergence
criterion or iteration limit
is reached.

### 7. Model Evaluation

WCSS measures within-cluster
compactness.
""")

    st.latex(
        r"WCSS=\sum_{k=1}^{K}"
        r"\sum_{x_i\in C_k}"
        r"\|x_i-\mu_k\|^2"
    )

    st.markdown("""
Silhouette analysis measures
cluster cohesion and separation.

The Davies-Bouldin and
Calinski-Harabasz metrics provide
additional internal quality evidence.

### 8. Model Persistence

The fitted StandardScaler and
K-Means pipeline can be saved
using Joblib and restored later.

### Why Not Classification Accuracy?

K-Means is an unsupervised learning
algorithm. The dataset does not
contain ground-truth customer
segment labels, so classification
accuracy is not an appropriate
evaluation metric.
""")


# ========================================
# 10. Main page renderer
# ========================================

def render():

    initialize_session()

    page_header(

        "Model Training",

        "Configure, train, evaluate and "
        "manage customer segmentation models."
    )

    if not has_dataset():

        empty_state(

            "Dataset Required",

            "Load and clean a customer "
            "dataset before training."
        )

        st.button(

            "Go to Dataset Management",

            type="primary",

            key="training_load_dataset",

            on_click=navigate_to,

            args=("Dataset Management",)
        )

        return

    df = st.session_state.cleaned_dataset

    features = list(
        st.session_state.selected_features
    )

    try:

        prepared = prepare_ml_data(

            df,

            features
        )

    except Exception as error:

        st.error(
            f"Training data is invalid: {error}"
        )

        st.button(

            "Review Dataset and Features",

            key="training_review_dataset",

            on_click=navigate_to,

            args=("Dataset Management",)
        )

        return

    result = get_current_model()

    notice = st.session_state.pop(

        "training_notice",

        None
    )

    if notice:

        st.success(notice)

    render_training_overview(

        df,

        features,

        result
    )

    tabs = st.tabs([

        "Configuration",

        "Model Evaluation",

        "Model Details",

        "Save & Restore",

        "How K-Means Works"
    ])

    with tabs[0]:

        render_configuration(

            df,

            features,

            prepared
        )

    with tabs[1]:

        render_evaluation(result)

    with tabs[2]:

        render_model_details(result)

    with tabs[3]:

        render_model_storage(

            df,

            features,

            result
        )

    with tabs[4]:

        render_algorithm_explanation()
