
import pandas as pd

from src.data_loader import NUMERICAL_FEATURES


# ========================================
# Customer overview statistics
# ========================================

def get_customer_overview(df):
    """Calculate overall customer statistics."""

    return {
        "total_customers": int(len(df)),

        "average_age": round(
            float(df["Age"].mean()), 2
        ),

        "average_income": round(
            float(df["Annual Income (k$)"].mean()), 2
        ),

        "average_spending_score": round(
            float(df["Spending Score (1-100)"].mean()), 2
        ),

        "median_age": round(
            float(df["Age"].median()), 2
        ),

        "median_income": round(
            float(df["Annual Income (k$)"].median()), 2
        ),

        "median_spending_score": round(
            float(df["Spending Score (1-100)"].median()), 2
        )
    }


# ========================================
# Descriptive statistics
# ========================================

def get_descriptive_statistics(df):
    """Calculate numerical feature statistics."""

    statistics = (
        df[NUMERICAL_FEATURES]
        .describe()
        .transpose()
        .reset_index()
    )

    statistics = statistics.rename(
        columns={
            "index": "Feature",
            "count": "Count",
            "mean": "Mean",
            "std": "Standard Deviation",
            "min": "Minimum",
            "25%": "25th Percentile",
            "50%": "Median",
            "75%": "75th Percentile",
            "max": "Maximum"
        }
    )

    return statistics.round(2)


# ========================================
# Gender distribution
# ========================================

def get_gender_distribution(df):
    """Calculate gender counts and percentages."""

    distribution = (
        df["Gender"]
        .value_counts()
        .rename_axis("Gender")
        .reset_index(name="Customers")
    )

    distribution["Percentage"] = (
        distribution["Customers"]
        / len(df) * 100
    ).round(2)

    return distribution


# ========================================
# Age group distribution
# ========================================

def get_age_distribution(df):
    """Group customers into age categories."""

    age_bins = [0, 17, 25, 35, 45, 55, 65, 120]

    age_labels = [
        "Under 18",
        "18-25",
        "26-35",
        "36-45",
        "46-55",
        "56-65",
        "66+"
    ]

    age_groups = pd.cut(
        df["Age"],
        bins=age_bins,
        labels=age_labels,
        include_lowest=True
    )

    distribution = (
        age_groups
        .value_counts(sort=False)
        .rename_axis("Age Group")
        .reset_index(name="Customers")
    )

    distribution["Percentage"] = (
        distribution["Customers"]
        / len(df) * 100
    ).round(2)

    return distribution


# ========================================
# Correlation analysis
# ========================================

def get_correlation_matrix(df):
    """Calculate Pearson correlation coefficients."""

    return (
        df[NUMERICAL_FEATURES]
        .corr(method="pearson")
        .round(4)
    )


# ========================================
# Gender-wise customer statistics
# ========================================

def get_gender_statistics(df):
    """Compare numerical features across genders."""

    statistics = (
        df.groupby("Gender")
        .agg(
            Customers=("CustomerID", "count"),
            Average_Age=("Age", "mean"),
            Average_Income=(
                "Annual Income (k$)", "mean"
            ),
            Average_Spending_Score=(
                "Spending Score (1-100)", "mean"
            )
        )
        .reset_index()
    )

    statistics = statistics.rename(
        columns={
            "Average_Age": "Average Age",
            "Average_Income": "Average Income (k$)",
            "Average_Spending_Score":
                "Average Spending Score"
        }
    )

    return statistics.round(2)
