
import streamlit as st
import pandas as pd
import numpy as np
import sklearn
import matplotlib
import seaborn as sns
import plotly
import joblib
import pytest

# Configure the application
st.set_page_config(
    page_title="SegmentIQ",
    page_icon="📊",
    layout="wide"
)

# Application heading
st.title("SegmentIQ")
st.subheader("Customer Intelligence and Analytics")

st.success("Application environment is working successfully!")

st.markdown("---")

st.header("Environment Verification")

# Installed library versions
libraries = {
    "Streamlit": st.__version__,
    "Pandas": pd.__version__,
    "NumPy": np.__version__,
    "Scikit-learn": sklearn.__version__,
    "Matplotlib": matplotlib.__version__,
    "Seaborn": sns.__version__,
    "Plotly": plotly.__version__,
    "Joblib": joblib.__version__,
    "Pytest": pytest.__version__
}

# Create a table of installed libraries
library_df = pd.DataFrame({
    "Library": list(libraries.keys()),
    "Version": list(libraries.values()),
    "Status": ["Ready"] * len(libraries)
})

st.dataframe(library_df, hide_index=True)

st.markdown("---")

st.info(
    "Customer Segmentation Using K-Means Clustering"
)
