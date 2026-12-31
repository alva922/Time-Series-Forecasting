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
import requests
import pandas as pd
import numpy as np
import plotly.express as px


# ============================================================
# CONFIGURATION
# ============================================================

PYPI_API = "https://pypistats.org/api/packages"

OUTPUT_HTML = "pypi_downloads_class5.html"

REQUEST_TIMEOUT = 25
REQUEST_DELAY = 0.4

HEADERS = {
    "User-Agent": "Mozilla/5.0 Python Library Adoption Research",
    "Accept": "application/json"
}

session = requests.Session()
session.headers.update(HEADERS)


# ============================================================
# LIBRARY UNIVERSE — CLASS 5
# SIGNAL PROCESSING, ANALYSIS & ANOMALY DETECTION
# ============================================================

LIBRARIES = {

    "scipy": {
        "category": "Signal Processing",
        "full_name": "SciPy",
        "description": "Signal processing, filtering and statistical tools"
    },

    "PyWavelets": {
        "category": "Signal Processing",
        "full_name": "PyWavelets",
        "description": "Wavelet transforms for time-series analysis"
    },

    "spectrum": {
        "category": "Spectral Analysis",
        "full_name": "Spectrum",
        "description": "Spectral analysis and autoregressive methods"
    },

    "ruptures": {
        "category": "Change-Point Detection",
        "full_name": "Ruptures",
        "description": "Offline change-point detection"
    },

    "adtk": {
        "category": "Anomaly Detection",
        "full_name": "ADTK",
        "description": "Anomaly Detection Toolkit for time series"
    },

    "pyod": {
        "category": "Anomaly Detection",
        "full_name": "PyOD",
        "description": "General-purpose outlier and anomaly detection"
    },

    "stumpy": {
        "category": "Matrix Profiles",
        "full_name": "STUMPY",
        "description": "Matrix profiles, motifs and anomaly discovery"
    },

    "aeon": {
        "category": "Time-Series Machine Learning",
        "full_name": "aeon",
        "description": "Time-series classification, regression, clustering and forecasting"
    },

    "tslearn": {
        "category": "Time-Series Machine Learning",
        "full_name": "tslearn",
        "description": "Time-series clustering, classification and similarity"
    }
}


# ============================================================
# PACKAGES NOT INCLUDED IN PYPI COLLECTION
# ============================================================

NON_PYPI_LIBRARIES = {

    "sktime-dl": {
        "description": "Deep-learning extensions for time-series tasks",
        "status": "Not included — standalone PyPI distribution not verified"
    }
}


# ============================================================
# CATEGORY COLORS
# ============================================================

CATEGORY_COLORS = {

    "Signal Processing":
        "rgba(25, 211, 243, 0.82)",

    "Spectral Analysis":
        "rgba(255, 161, 90, 0.82)",

    "Change-Point Detection":
        "rgba(255, 99, 132, 0.82)",

    "Anomaly Detection":
        "rgba(171, 99, 250, 0.82)",

    "Matrix Profiles":
        "rgba(255, 206, 86, 0.82)",

    "Time-Series Machine Learning":
        "rgba(0, 204, 150, 0.82)"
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
                f"[WARNING] No download data available: {package}"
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
            f"{info['full_name']:<20} "
            f"{downloads:>15,} downloads"
        )

    else:

        print(
            f"{info['full_name']:<20} Data unavailable"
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

# Remove missing observations
df = df.dropna(
    subset=["downloads_30d"]
)

# Retain positive values for logarithmic plotting
df = df[
    df["downloads_30d"] > 0
].copy()

if df.empty:

    raise RuntimeError(
        "No positive download values available."
    )

# Generate an independent label for every observation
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

print("\n" + "=" * 75)
print("PYPI DOWNLOAD DATA — CLASS 5")
print("=" * 75)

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

# Check for duplicate download values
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
# NON-PYPI LIBRARIES
# ============================================================

print("\nLibraries excluded from the PyPI comparison:")

for library, info in NON_PYPI_LIBRARIES.items():

    print(
        f"{library:<18} {info['status']}"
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
        "PYPI DOWNLOADS — CLASS 5"
        "<br><sup>Signal Processing, Analysis & Anomaly Detection | Last Month</sup>"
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

    width=1400,

    height=800,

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

        l=190,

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

print("\n" + "=" * 75)
print("EXPORT COMPLETED")
print("=" * 75)

print(f"Output file:       {OUTPUT_HTML}")

print(f"Libraries plotted: {len(df)}")

print(f"Highest downloads: {max_downloads:,.0f}")

print(f"Lowest downloads:  {min_downloads:,.0f}")

print(
    "\nNote: PyPI downloads measure package downloads, "
    "not unique users or active installations."
)

fig.show()

##################################################

Collecting PyPI download statistics...

SciPy                    446,587,991 downloads
[ERROR] PyWavelets: 404 Client Error: Not Found for url: https://pypistats.org/api/packages/PyWavelets/recent?period=month
PyWavelets           Data unavailable
Spectrum                      40,038 downloads
Ruptures                   1,115,042 downloads
ADTK                         217,571 downloads
PyOD                       3,029,359 downloads
STUMPY                       316,303 downloads
aeon                          55,985 downloads
tslearn                      205,125 downloads

===========================================================================
PYPI DOWNLOAD DATA — CLASS 5
===========================================================================
 library  package  downloads_30d download_label
Spectrum spectrum          40038         40,038
    aeon     aeon          55985         55,985
 tslearn  tslearn         205125        205,125
    ADTK     adtk         217571        217,571
  STUMPY   stumpy         316303        316,303
Ruptures ruptures        1115042      1,115,042
    PyOD     pyod        3029359      3,029,359
   SciPy    scipy      446587991    446,587,991

Libraries excluded from the PyPI comparison:
sktime-dl          Not included — standalone PyPI distribution not verified

===========================================================================
EXPORT COMPLETED
===========================================================================
Output file:       pypi_downloads_class5.html
Libraries plotted: 8
Highest downloads: 446,587,991
Lowest downloads:  40,038

Note: PyPI downloads measure package downloads, not unique users or active installations.
