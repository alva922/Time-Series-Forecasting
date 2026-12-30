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

import time

import pandas as pd
import numpy as np
import plotly.express as px


# ============================================================
# CONFIGURATION
# ============================================================

PYPI_API = "https://pypistats.org/api/packages"

OUTPUT_HTML = "pypi_downloads_class4.html"

REQUEST_TIMEOUT = 25
REQUEST_DELAY = 0.4

HEADERS = {
    "User-Agent": "Mozilla/5.0 Python Library Adoption Research",
    "Accept": "application/json"
}

session = requests.Session()
session.headers.update(HEADERS)


# ============================================================
# LIBRARY UNIVERSE — CLASS 4
# SPECIALIZED FORECASTING FRAMEWORKS
# ============================================================

LIBRARIES = {

    "statsforecast": {
        "category": "Statistical Forecasting",
        "full_name": "Nixtla StatsForecast",
        "description": "Scalable statistical forecasting"
    },

    "hierarchicalforecast": {
        "category": "Hierarchical Forecasting",
        "full_name": "Nixtla HierarchicalForecast",
        "description": "Hierarchical and grouped forecasting"
    },

    "nixtla": {
        "category": "Foundation Model Services",
        "full_name": "Nixtla TimeGPT",
        "description": "TimeGPT forecasting and anomaly detection SDK"
    },

    "salesforce-merlion": {
        "category": "Forecasting & Anomaly Detection",
        "full_name": "Merlion",
        "description": "Salesforce framework for forecasting and anomaly detection"
    },

    "orbit-ml": {
        "category": "Bayesian Forecasting",
        "full_name": "Orbit",
        "description": "Bayesian time-series modeling"
    },

    "greykite": {
        "category": "Statistical Forecasting",
        "full_name": "Greykite",
        "description": "LinkedIn time-series forecasting framework"
    },

    "kats": {
        "category": "Forecasting & Analysis",
        "full_name": "Kats",
        "description": "Meta time-series analysis toolkit"
    },

    "pyflux": {
        "category": "Bayesian Forecasting",
        "full_name": "PyFlux",
        "description": "Bayesian and classical time-series modeling"
    },

    "tsfresh": {
        "category": "Feature Extraction",
        "full_name": "tsfresh",
        "description": "Automated time-series feature extraction"
    },

    "tsfel": {
        "category": "Feature Extraction",
        "full_name": "TSFEL",
        "description": "Time-series feature extraction library"
    }
}


# ============================================================
# CATEGORY COLORS
# ============================================================

CATEGORY_COLORS = {

    "Statistical Forecasting":
        "rgba(25, 211, 243, 0.82)",

    "Hierarchical Forecasting":
        "rgba(0, 204, 150, 0.82)",

    "Foundation Model Services":
        "rgba(255, 161, 90, 0.82)",

    "Forecasting & Anomaly Detection":
        "rgba(171, 99, 250, 0.82)",

    "Bayesian Forecasting":
        "rgba(255, 99, 132, 0.82)",

    "Forecasting & Analysis":
        "rgba(255, 206, 86, 0.82)",

    "Feature Extraction":
        "rgba(100, 181, 246, 0.82)"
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

        downloads = result.get(
            "data", {}
        ).get("last_month")

        if downloads is None:

            print(
                f"[WARNING] No download data: {package}"
            )

            return None

        return int(downloads)

    except requests.exceptions.RequestException as error:

        print(
            f"[ERROR] {package}: {error}"
        )

        return None

    except (
        ValueError,
        TypeError,
        AttributeError
    ) as error:

        print(
            f"[ERROR] Invalid response for {package}: {error}"
        )

        return None


# ============================================================
# BUILD DATASET
# ============================================================

records = []

print("\nCollecting PyPI download statistics...\n")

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
            f"{info['full_name']:<32} "
            f"{downloads:>15,} downloads"
        )

    else:

        print(
            f"{info['full_name']:<32} Data unavailable"
        )

    time.sleep(REQUEST_DELAY)


# ============================================================
# DATA VALIDATION
# ============================================================

df = pd.DataFrame(records)

if df.empty:

    raise RuntimeError(
        "No PyPI download data was collected."
    )

df["downloads_30d"] = pd.to_numeric(
    df["downloads_30d"],
    errors="coerce"
)

# Remove missing values
df = df.dropna(
    subset=["downloads_30d"]
)

# Keep positive values for logarithmic plotting
df = df[
    df["downloads_30d"] > 0
].copy()

if df.empty:

    raise RuntimeError(
        "No positive download values available."
    )

# Generate an independent label for every row
df["download_label"] = df["downloads_30d"].apply(
    lambda value: f"{int(value):,}"
)

# Sort by actual downloads
df = df.sort_values(
    "downloads_30d",
    ascending=True
).reset_index(drop=True)


# ============================================================
# VALIDATION OUTPUT
# ============================================================

print("\n" + "=" * 80)
print("PYPI DOWNLOAD DATA — CLASS 4")
print("=" * 80)

print(
    df[
        [
            "library",
            "package",
            "downloads_30d",
            "download_label"
        ]
    ].to_string(index=False)
)

# Check for duplicate values
duplicate_values = df[
    df["downloads_30d"].duplicated(keep=False)
]

if not duplicate_values.empty:

    print(
        "\n[WARNING] Identical download counts detected:"
    )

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
        "PYPI DOWNLOADS — CLASS 4"
        "<br><sup>Specialized Forecasting Frameworks | Last Month</sup>"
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

        "PyPI package: %{customdata[0]}<br>"

        "Downloads: %{customdata[3]}<br>"

        "Category: %{customdata[2]}<br>"

        "%{customdata[1]}"

        "<extra></extra>"
    )
)


# ============================================================
# LOGARITHMIC X AXIS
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
# Y AXIS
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

    width=1450,

    height=820,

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

        l=255,

        r=160,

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
# FINAL REPORT
# ============================================================

print("\n" + "=" * 80)
print("EXPORT COMPLETED")
print("=" * 80)

print(f"Output file:       {OUTPUT_HTML}")

print(f"Libraries plotted: {len(df)}")

print(f"Highest downloads: {max_downloads:,.0f}")

print(f"Lowest downloads:  {min_downloads:,.0f}")

print(
    "\nNote: PyPI downloads measure package downloads, "
    "not unique users or active installations."
)

fig.show()

#####################################

Collecting PyPI download statistics...

Nixtla StatsForecast                   2,016,456 downloads
Nixtla HierarchicalForecast              216,005 downloads
Nixtla TimeGPT                            74,644 downloads
Merlion                                   15,215 downloads
Orbit                                     12,716 downloads
Greykite                                   7,014 downloads
Kats                                       9,170 downloads
PyFlux                                       533 downloads
tsfresh                                  242,638 downloads
TSFEL                                      7,230 downloads

================================================================================
PYPI DOWNLOAD DATA — CLASS 4
================================================================================
                    library              package  downloads_30d download_label
                     PyFlux               pyflux            533            533
                   Greykite             greykite           7014          7,014
                      TSFEL                tsfel           7230          7,230
                       Kats                 kats           9170          9,170
                      Orbit             orbit-ml          12716         12,716
                    Merlion   salesforce-merlion          15215         15,215
             Nixtla TimeGPT               nixtla          74644         74,644
Nixtla HierarchicalForecast hierarchicalforecast         216005        216,005
                    tsfresh              tsfresh         242638        242,638
       Nixtla StatsForecast        statsforecast        2016456      2,016,456

================================================================================
EXPORT COMPLETED
================================================================================
Output file:       pypi_downloads_class4.html
Libraries plotted: 10
Highest downloads: 2,016,456
Lowest downloads:  533

Note: PyPI downloads measure package downloads, not unique users or active installations.

