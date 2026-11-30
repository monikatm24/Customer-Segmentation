
# SegmentIQ
### Customer Intelligence and Analytics

![Python](https://img.shields.io/badge/Python-3.14-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-Web%20Application-red)
![Machine Learning](https://img.shields.io/badge/ML-K--Means-green)
![Tests](https://img.shields.io/badge/Tests-2459%20Passed-brightgreen)

## Project Overview

SegmentIQ is an interactive machine learning application that
segments customers into meaningful groups using K-Means clustering.

The application combines customer analytics, exploratory data
analysis, machine learning, customer prediction, business
intelligence and automated reporting in a unified platform.

Developed as a Machine Learning academic mini-project.

## Objectives

- Identify customer groups based on behavioral characteristics.
- Understand customer income and spending patterns.
- Determine an appropriate number of clusters.
- Predict customer segments for new customer profiles.
- Generate data-driven marketing recommendations.
- Provide interactive visualizations and downloadable reports.

## Application Modules

| Module | Description |
|---|---|
| Dashboard | Customer KPIs and analytical overview |
| Dataset Management | CSV upload, validation, cleaning and feature selection |
| Exploratory Data Analysis | Interactive statistics, charts and filters |
| Model Training | K-Means training, evaluation and model persistence |
| Customer Segmentation | 2D and 3D visualization and segment profiling |
| Customer Prediction | New customer assignment using the trained model |
| Business Intelligence | Segment insights and marketing recommendations |
| Reports & Export | Downloadable CSV, JSON, HTML and text reports |

## Technology Stack

- Python
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- Plotly
- Matplotlib
- Seaborn
- Joblib
- Pytest
- Git and GitHub

## Dataset

The project uses the Mall Customers dataset.

- Original records: 200
- Original attributes: 5

| Attribute | Description |
|---|---|
| CustomerID | Unique customer identifier |
| Gender | Customer gender |
| Age | Customer age |
| Annual Income (k$) | Annual income in thousands of dollars |
| Spending Score (1-100) | Customer spending behavior score |

Dataset source:
[Kaggle - Customer Segmentation Tutorial](https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python)

The original dataset is not distributed in this repository.
Download it from the source and place it at:

`data/Mall_Customers.csv`

Alternatively, upload a compatible CSV through the application.

## Machine Learning Methodology

SegmentIQ uses K-Means, an unsupervised machine learning algorithm.

### Processing Workflow

1. Dataset loading
2. Data validation and cleaning
3. Feature selection
4. Feature standardization using StandardScaler
5. Optimal cluster analysis
6. K-Means model training
7. Cluster evaluation
8. Customer segmentation and profiling
9. New customer prediction
10. Business intelligence and reporting

### Model Configuration

- Algorithm: K-Means Clustering
- Initialization: K-Means++
- Distance metric: Euclidean distance
- Scaling: StandardScaler
- Random state: 42
- Number of initializations: 10
- Maximum iterations: 300
- Supported cluster range: 2 to 10
- Training modes: Automatic and Manual

### Evaluation Metrics

- Within-Cluster Sum of Squares (Inertia)
- Elbow Method
- Silhouette Score
- Davies-Bouldin Index
- Calinski-Harabasz Score

Classification accuracy is not applicable because the dataset
does not contain ground-truth customer segment labels.

## Project Structure

```text
SegmentIQ/
├── .streamlit/
│   └── config.toml
├── assets/
│   └── styles.css
├── data/
├── docs/
├── models/
├── scripts/
├── src/
├── tests/
├── views/
├── app.py
├── requirements.txt
├── requirements-dev.txt
├── .gitignore
└── README.md
```

## Installation

### Prerequisites

- Python 3.14 (locally tested with Python 3.14.4)
- Git

### Create a virtual environment

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Linux or macOS:

```bash
source .venv/bin/activate
```

### Install dependencies

```bash
python -m pip install -r requirements.txt
```

### Run the application

```bash
python -m streamlit run app.py
```

Open the local application URL displayed in the terminal.

## Testing

Install development dependencies:

```bash
python -m pip install -r requirements-dev.txt
```

Run the complete test suite:

```bash
python -m pytest tests/ -q
```

### Latest Local Test Results

| Metric | Result |
|---|---|
| Total tests | 2459 |
| Passed | 2459 |
| Failed | 0 |
| Pass rate | 100% |
| Execution time | 212.36 seconds |

## Performance Optimization

Session-based caching reduces repeated analytical computations.

Local benchmark results:

| Module | Cache-hit time reduction |
|---|---|
| Dashboard | 76.40% |
| Business Intelligence | 74.10% |

These measurements represent analytical computation time,
not complete browser rendering time.

## Security and Reliability

- Dataset and prediction input validation
- Duplicate and invalid record handling
- Session-specific model storage
- Trusted model deserialization
- Strict model version compatibility checks
- CSV formula injection protection in customer record exports
- Centralized application error handling
- 10 MB upload limit
- XSRF and CORS protection
- Sensitive and generated file exclusions

## Limitations

- Clustering results depend on the selected dataset and features.
- K-Means is sensitive to outliers and cluster geometry.
- Spending scores do not represent actual customer expenditure.
- Business recommendations are rule-based suggestions.
- Opportunity scores are not financial forecasts.
- Saved models may be lost when the session ends or server restarts.

## Future Enhancements

- Additional clustering algorithms
- Customer retention analysis
- Database integration
- Historical customer behavior tracking
- Advanced recommendation systems

## Author

**Monika T M**

Bachelor of Engineering - Computer Science and Engineering

Sapthagiri NPS University

## Acknowledgements

- Mall Customers dataset contributors
- Scikit-learn documentation
- Streamlit documentation
- Open-source Python community
