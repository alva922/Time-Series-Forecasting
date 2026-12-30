#Barchart PiPi Downloads Class 2 Machine Learning & Forecasting

import os
import getpass

os.environ["GITHUB_TOKEN"] = getpass.getpass(
    "Enter your GitHub Fine-grained Token: "
)

print("Token loaded:", bool(os.environ["GITHUB_TOKEN"]))

GITHUB_TOKEN = os.environ["GITHUB_TOKEN"]

HEADERS = {
    "Accept": "application/vnd.github+json",
    "X-GitHub-Api-Version": "2022-11-28",
    "Authorization": f"Bearer {GITHUB_TOKEN}",
}

import requests

response = requests.get(
    "https://api.github.com/rate_limit",
    headers=HEADERS,
    timeout=20
)

print("HTTP status:", response.status_code)

data = response.json()

print("API limit:", data["resources"]["core"]["limit"])
print("Remaining:", data["resources"]["core"]["remaining"])

##########################################################

import time
import pandas as pd
import numpy as np
import plotly.express as px


# ============================================================
# CONFIGURATION
# ============================================================

PYPI_API = "https://pypistats.org/api/packages"

OUTPUT_HTML = "pypi_downloads_class2.html"

REQUEST_TIMEOUT = 25
REQUEST_DELAY = 0.4

HEADERS = {
    "User-Agent": "Mozilla/5.0 Python Library Adoption Research",
    "Accept": "application/json"
}

session = requests.Session()
session.headers.update(HEADERS)


# ============================================================
# LIBRARY UNIVERSE — CLASS 2
# MACHINE LEARNING & FORECASTING
# ============================================================

LIBRARIES = {
    "scikit-learn": {
        "category": "Classical ML",
        "full_name": "Scikit-learn",
        "description": "Regression, classification, preprocessing and ML pipelines"
    },
    "xgboost": {
        "category": "Gradient Boosting",
        "full_name": "XGBoost",
        "description": "Optimized gradient-boosted decision trees"
    },
    "lightgbm": {
        "category": "Gradient Boosting",
        "full_name": "LightGBM",
        "description": "Efficient gradient boosting framework"
    },
    "catboost": {
        "category": "Gradient Boosting",
        "full_name": "CatBoost",
        "description": "Gradient boosting with categorical-data support"
    },
    "autogluon": {
        "category": "AutoML",
        "full_name": "AutoGluon",
        "description": "Automated machine learning and forecasting"
    },
    "flaml": {
        "category": "AutoML",
        "full_name": "FLAML",
        "description": "Lightweight automated machine learning"
    },
    "autots": {
        "category": "Time-Series Forecasting",
        "full_name": "AutoTS",
        "description": "Automated time-series forecasting"
    },
    "pycaret": {
        "category": "AutoML",
        "full_name": "PyCaret",
        "description": "Low-code machine learning and time-series workflows"
    },
    "mlforecast": {
        "category": "Time-Series Forecasting",
        "full_name": "MLForecast",
        "description": "Scalable machine-learning-based forecasting"
    },
    "skforecast": {
        "category": "Time-Series Forecasting",
        "full_name": "skforecast",
        "description": "Scikit-learn-compatible forecasting framework"
    }
}


# ============================================================
# CATEGORY COLORS
# ============================================================

CATEGORY_COLORS = {
    "Classical ML": "rgba(0, 204, 150, 0.82)",
    "Gradient Boosting": "rgba(255, 161, 90, 0.82)",
    "AutoML": "rgba(171, 99, 250, 0.82)",
    "Time-Series Forecasting": "rgba(25, 211, 243, 0.82)"
}


# ============================================================
# COLLECT PYPI DOWNLOAD STATISTICS
# ============================================================

def get_pypi_downloads(package):

    url = f"{PYPI_API}/{package}/recent"

    try:
        response = session.get(
            url,
            params={"period": "month"},
            timeout=REQUEST_TIMEOUT
        )

        response.raise_for_status()

        result = response.json()

        downloads = result.get("data", {}).get("last_month")

        if downloads is None:
            print(f"[WARNING] No download data available: {package}")
            return None

        return int(downloads)

    except requests.exceptions.RequestException as error:
        print(f"[ERROR] {package}: {error}")
        return None

    except (ValueError, TypeError, AttributeError) as error:
        print(f"[ERROR] Invalid response for {package}: {error}")
        return None


# ============================================================
# BUILD DATASET
# ============================================================

records = []

print("\nCollecting PyPI download statistics — Class 2...\n")

for package, info in LIBRARIES.items():

    downloads = get_pypi_downloads(package)

    if downloads is not None:

        records.append({
            "package": package,
            "library": info["full_name"],
            "category": info["category"],
            "description": info["description"],
            "downloads_30d": downloads
        })

        print(
            f"{info['full_name']:<16} "
            f"{downloads:>15,} downloads"
        )

    else:
        print(f"{info['full_name']:<16} Data unavailable")

    time.sleep(REQUEST_DELAY)


# ============================================================
# DATA VALIDATION
# ============================================================

df = pd.DataFrame(records)

if df.empty:
    raise RuntimeError("No PyPI download data was collected.")

df["downloads_30d"] = pd.to_numeric(
    df["downloads_30d"],
    errors="coerce"
)

# Remove missing and non-positive values
# because the chart uses a logarithmic axis

df = df.dropna(subset=["downloads_30d"])

df = df[df["downloads_30d"] > 0].copy()

if df.empty:
    raise RuntimeError("No positive download values available.")

# Generate an independent label for every package
df["download_label"] = df["downloads_30d"].apply(
    lambda value: f"{int(value):,}"
)

# Sort by actual download count
df = df.sort_values(
    "downloads_30d",
    ascending=True
).reset_index(drop=True)


# ============================================================
# VALIDATION OUTPUT
# ============================================================

print("\n" + "=" * 70)
print("PYPI DOWNLOAD DATA — CLASS 2")
print("=" * 70)

print(
    df[
        ["library", "package", "downloads_30d", "download_label"]
    ].to_string(index=False)
)

# Identify identical values, if any

duplicate_values = df[
    df["downloads_30d"].duplicated(keep=False)
]

if not duplicate_values.empty:

    print("\n[WARNING] Identical download counts detected:")

    print(
        duplicate_values[
            ["library", "downloads_30d"]
        ].to_string(index=False)
    )


# ============================================================
# CREATE BAR CHART
# ============================================================

fig = px.bar(
    df,
    x="downloads_30d",
    y="library",
    color="category",
    orientation="h",
    text="download_label",
    color_discrete_map=CATEGORY_COLORS,
    custom_data=[
        "package",
        "description",
        "category",
        "download_label"
    ],
    title=(
        "PYPI DOWNLOADS — CLASS 2"
        "<br><sup>Machine Learning & Forecasting | Last Month</sup>"
    )
)


# ============================================================
# BAR AND TEXT FORMATTING
# ============================================================

fig.update_traces(
    texttemplate="%{text}",
    textposition="outside",
    cliponaxis=False,
    marker_line_width=0,

    hovertemplate=(
        "<b>%{y}</b><br>"
        "Package: %{customdata[0]}<br>"
        "Downloads: %{customdata[3]}<br>"
        "Category: %{customdata[2]}<br>"
        "%{customdata[1]}"
        "<extra></extra>"
    )
)


# ============================================================
# LOGARITHMIC X-AXIS
# ============================================================

max_downloads = df["downloads_30d"].max()
min_downloads = df["downloads_30d"].min()

fig.update_xaxes(
    type="log",
    title="PyPI Downloads — Logarithmic Scale",
    showgrid=True,
    gridcolor="rgba(255,255,255,0.10)",
    zeroline=False,
    tickformat="~s",
    exponentformat="power",
    range=[
        np.log10(max(1, min_downloads)) - 0.15,
        np.log10(max_downloads) + 0.65
    ]
)


# ============================================================
# Y-AXIS
# ============================================================

fig.update_yaxes(
    title="",
    showgrid=False,
    categoryorder="array",
    categoryarray=df["library"].tolist(),
    tickfont=dict(size=12)
)


# ============================================================
# LAYOUT
# ============================================================

fig.update_layout(
    template="plotly_dark",

    width=1300,
    height=780,

    paper_bgcolor="#101722",
    plot_bgcolor="#101722",

    font=dict(
        family="Arial",
        size=12,
        color="#E8EDF3"
    ),

    title=dict(
        x=0.5,
        xanchor="center",
        y=0.96,
        font=dict(
            size=21,
            color="#FFFFFF"
        )
    ),

    legend=dict(
        title="Library Category",
        orientation="h",
        yanchor="bottom",
        y=1.02,
        xanchor="center",
        x=0.5,
        font=dict(size=11)
    ),

    margin=dict(
        l=145,
        r=150,
        t=135,
        b=75
    ),

    bargap=0.30,

    hoverlabel=dict(
        bgcolor="#1C2938",
        font_size=12,
        font_family="Arial"
    )
)


# ============================================================
# EXPORT HTML
# ============================================================

fig.write_html(
    OUTPUT_HTML,
    include_plotlyjs=True,
    full_html=True
)


# ============================================================
# SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("EXPORT COMPLETED")
print("=" * 70)

print(f"Output file:       {OUTPUT_HTML}")
print(f"Libraries plotted: {len(df)}")
print(f"Highest downloads: {max_downloads:,.0f}")
print(f"Lowest downloads:  {min_downloads:,.0f}")

print("\nCategory distribution:")

print(
    df.groupby("category")["library"]
    .count()
    .to_string()
)

fig.show()
