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

###########################################################

import os
import time
import requests
import pandas as pd
import numpy as np
import plotly.express as px

from datetime import datetime, timedelta, timezone

# ============================================================
# CONFIGURATION
# ============================================================

CATEGORY = "Machine Learning & Forecasting"

PYPI_STATS_API = "https://pypistats.org/api/packages"

OUTPUT_CSV = "class2_machine_learning_forecasting_treemap.csv"
OUTPUT_HTML = "class2_machine_learning_forecasting_treemap.html"

REQUEST_DELAY = 0.5
TIMEOUT = 30

# ============================================================
# PACKAGE / REPOSITORY MAPPING
# ============================================================

PACKAGES = [
    {
        "package": "scikit-learn",
        "repository": "scikit-learn/scikit-learn"
    },
    {
        "package": "xgboost",
        "repository": "dmlc/xgboost"
    },
    {
        "package": "lightgbm",
        "repository": "microsoft/LightGBM"
    },
    {
        "package": "catboost",
        "repository": "catboost/catboost"
    },
    {
        "package": "autogluon",
        "repository": "autogluon/autogluon"
    },
    {
        "package": "flaml",
        "repository": "microsoft/FLAML"
    },
    {
        "package": "autots",
        "repository": "winedarksea/AutoTS"
    },
    {
        "package": "pycaret",
        "repository": "pycaret/pycaret"
    },
    {
        "package": "mlforecast",
        "repository": "Nixtla/mlforecast"
    },
    {
        "package": "skforecast",
        "repository": "skforecast/skforecast"
    }
]

# ============================================================
# SESSION
# ============================================================

session = requests.Session()

session.headers.update({
    "User-Agent": "Python-Ecosystem-Adoption-Analysis/1.0",
    "Accept": "application/json"
})

# ============================================================
# PYPI DOWNLOAD COLLECTION
# ============================================================

def get_pypi_downloads(package):

    url = f"{PYPI_STATS_API}/{package}/overall"

    params = {
        "mirrors": "false"
    }

    try:

        response = session.get(
            url,
            params=params,
            timeout=TIMEOUT
        )

        response.raise_for_status()

        data = response.json().get("data", [])

        if not data:
            raise ValueError("No download history returned")

        df = pd.DataFrame(data)

        df["date"] = pd.to_datetime(
            df["date"],
            utc=True
        )

        df["downloads"] = pd.to_numeric(
            df["downloads"],
            errors="coerce"
        ).fillna(0)

        df = df.sort_values("date")

        # Latest available observation.
        latest_date = df["date"].max()

        # Current 30-day period.
        current_start = latest_date - pd.Timedelta(days=29)

        # Previous 30-day period.
        previous_end = current_start - pd.Timedelta(days=1)

        previous_start = (
            previous_end - pd.Timedelta(days=29)
        )

        current_downloads = df.loc[
            (df["date"] >= current_start) &
            (df["date"] <= latest_date),
            "downloads"
        ].sum()

        previous_downloads = df.loc[
            (df["date"] >= previous_start) &
            (df["date"] <= previous_end),
            "downloads"
        ].sum()

        # Monthly growth.
        if previous_downloads > 0:

            growth = (
                current_downloads / previous_downloads - 1
            ) * 100

        elif current_downloads > 0:

            growth = np.nan

        else:

            growth = 0.0

        return {
            "downloads_30d": int(current_downloads),
            "downloads_previous_30d": int(previous_downloads),
            "monthly_growth_pct": growth,
            "latest_data_date": latest_date.date()
        }

    except Exception as e:

        print(f"Error retrieving {package}: {e}")

        return None


# ============================================================
# COLLECT PACKAGE DATA
# ============================================================

records = []

print("\nCollecting PyPI adoption statistics")
print("=" * 65)

for item in PACKAGES:

    package = item["package"]

    print(f"Processing: {package}")

    stats = get_pypi_downloads(package)

    if stats is not None:

        records.append({

            "category": CATEGORY,

            "package": package,

            "repository": item["repository"],

            **stats

        })

    time.sleep(REQUEST_DELAY)


# ============================================================
# DATAFRAME
# ============================================================

df = pd.DataFrame(records)

if df.empty:

    raise RuntimeError(
        "No package statistics were retrieved."
    )

df["monthly_growth_pct"] = pd.to_numeric(
    df["monthly_growth_pct"],
    errors="coerce"
)

df["downloads_30d"] = df["downloads_30d"].astype(int)

df = df.sort_values(
    "downloads_30d",
    ascending=False
)


# ============================================================
# EXPORT CSV
# ============================================================

df.to_csv(
    OUTPUT_CSV,
    index=False
)

print("\nCSV exported:", OUTPUT_CSV)


# ============================================================
# TREEMAP COLOR CONFIGURATION
# ============================================================

valid_growth = df["monthly_growth_pct"].dropna()

if len(valid_growth) > 0:

    color_limit = max(
        abs(valid_growth.min()),
        abs(valid_growth.max()),
        1
    )

else:

    color_limit = 1

# Red = declining downloads
# Yellow = stable downloads
# Green = increasing downloads

COLOR_SCALE = [
    [0.00, "#D73027"],
    [0.25, "#FC8D59"],
    [0.50, "#FEE08B"],
    [0.75, "#91CF60"],
    [1.00, "#1A9850"]
]


# ============================================================
# INTERACTIVE TREEMAP
# ============================================================

fig = px.treemap(

    df,

    path=[
        "category",
        "package"
    ],

    values="downloads_30d",

    color="monthly_growth_pct",

    color_continuous_scale=COLOR_SCALE,

    color_continuous_midpoint=0,

    range_color=[
        -color_limit,
        color_limit
    ],

    custom_data=[
        "repository",
        "downloads_previous_30d",
        "monthly_growth_pct",
        "latest_data_date"
    ],

    title=(
        "Class 2 | Machine Learning & Forecasting"
        "<br><sup>PyPI Ecosystem Adoption Share | "
        "30-Day Downloads and Monthly Growth</sup>"
    )

)


# ============================================================
# TREEMAP TEXT
# ============================================================

fig.update_traces(

    texttemplate=(
        "<b>%{label}</b>"
        "<br>%{value:,.0f} downloads"
        "<br>%{customdata[2]:+.1f}% growth"
    ),

    textposition="middle center",

    # BLACK TEXT INSIDE CELLS
    textfont=dict(
        family="Arial",
        size=13,
        color="#000000"
    ),

    marker=dict(
        line=dict(
            color="rgba(255,255,255,0.65)",
            width=1.5
        )
    ),

    root=dict(
        color="rgba(20,25,35,0)"
    ),

    hovertemplate=(
        "<b>%{label}</b>"
        "<br>Category: %{parent}"
        "<br>30-Day Downloads: %{value:,.0f}"
        "<br>Previous 30-Day Downloads: "
        "%{customdata[1]:,.0f}"
        "<br>Monthly Growth: "
        "%{customdata[2]:+.2f}%"
        "<br>GitHub: %{customdata[0]}"
        "<br>Latest Data: %{customdata[3]}"
        "<extra></extra>"
    )

)


# ============================================================
# LAYOUT
# ============================================================

fig.update_layout(

    template="plotly_dark",

    paper_bgcolor="#111827",

    plot_bgcolor="#111827",

    font=dict(
        family="Arial",
        color="#F1F5F9"
    ),

    title=dict(
        x=0.5,
        xanchor="center",
        font=dict(
            size=21,
            color="#FFFFFF"
        )
    ),

    margin=dict(
        t=110,
        l=15,
        r=15,
        b=65
    ),

    coloraxis_colorbar=dict(

        title=dict(
            text="30-Day<br>Growth (%)"
        ),

        ticksuffix="%",
        thickness=18,
        len=0.75,

        tickfont=dict(size=11)

    ),

    height=850

)


# ============================================================
# EXPORT HTML
# ============================================================

fig.write_html(

    OUTPUT_HTML,

    include_plotlyjs=True,

    full_html=True

)

print("HTML exported:", OUTPUT_HTML)


# ============================================================
# SUMMARY
# ============================================================

print("\n" + "=" * 75)

print("CLASS 2 - MACHINE LEARNING & FORECASTING")

print("=" * 75)

print(
    df[
        [
            "package",
            "downloads_30d",
            "downloads_previous_30d",
            "monthly_growth_pct"
        ]
    ].to_string(index=False)
)

print(
    "\nTotal 30-Day Downloads:",
    f"{df['downloads_30d'].sum():,}"
)

print(
    "Packages successfully collected:",
    len(df), "/", len(PACKAGES)
)

print("=" * 75)


# ============================================================
# DISPLAY
# ============================================================

fig.show()
##########################################################

Collecting PyPI adoption statistics
=================================================================
Processing: scikit-learn
Processing: xgboost
Processing: lightgbm
Processing: catboost
Processing: autogluon
Processing: flaml
Processing: autots
Processing: pycaret
Processing: mlforecast
Processing: skforecast

CSV exported: class2_machine_learning_forecasting_treemap.csv
HTML exported: class2_machine_learning_forecasting_treemap.html

===========================================================================
CLASS 2 - MACHINE LEARNING & FORECASTING
===========================================================================
     package  downloads_30d  downloads_previous_30d  monthly_growth_pct
scikit-learn      232112723               224200832            3.528930
     xgboost       30832504                31682749           -2.683621
    lightgbm       25238888                24092476            4.758382
    catboost        6467334                 7552272          -14.365717
       flaml         404450                  354793           13.996048
  mlforecast         400625                  412600           -2.902327
     pycaret         178251                  185502           -3.908853
  skforecast          98500                   88137           11.757832
   autogluon          35873                   44612          -19.588900
      autots          11310                   13249          -14.635067

Total 30-Day Downloads: 295,780,458
Packages successfully collected: 10 / 10
===========================================================================
