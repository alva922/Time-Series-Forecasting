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

import time
import requests
import pandas as pd
import numpy as np
import plotly.express as px


# ============================================================
# CONFIGURATION
# ============================================================

PYPI_API = "https://pypistats.org/api/packages"

OUTPUT_HTML = "pypi_downloads_class1.html"

REQUEST_TIMEOUT = 25
REQUEST_DELAY = 0.4

HEADERS = {
    "User-Agent": "Mozilla/5.0 Python Library Adoption Research",
    "Accept": "application/json"
}

session = requests.Session()
session.headers.update(HEADERS)


# ============================================================
# LIBRARY UNIVERSE — CLASS 1
# CLASSICAL STATISTICS & ECONOMETRICS
# ============================================================

LIBRARIES = {
    "statsmodels": {
        "category": "Econometrics",
        "full_name": "Statsmodels",
        "description": "ARIMA, SARIMA, VAR and state-space models"
    },
    "pmdarima": {
        "category": "Forecasting",
        "full_name": "Pmdarima",
        "description": "Automated ARIMA/SARIMA modeling"
    },
    "arch": {
        "category": "Econometrics",
        "full_name": "ARCH",
        "description": "ARCH, GARCH and volatility modeling"
    },
    "linearmodels": {
        "category": "Econometrics",
        "full_name": "Linearmodels",
        "description": "Panel-data and econometric models"
    },
    "prophet": {
        "category": "Forecasting",
        "full_name": "Prophet",
        "description": "Trend and seasonality forecasting"
    },
    "tbats": {
        "category": "Forecasting",
        "full_name": "TBATS",
        "description": "TBATS seasonal forecasting"
    },
    "filterpy": {
        "category": "Filtering",
        "full_name": "FilterPy",
        "description": "Kalman and Bayesian filtering"
    },
    "pykalman": {
        "category": "Filtering",
        "full_name": "PyKalman",
        "description": "Kalman filtering and smoothing"
    },
    "darts": {
        "category": "Forecasting Frameworks",
        "full_name": "Darts",
        "description": "Time-series forecasting framework"
    },
    "sktime": {
        "category": "Forecasting Frameworks",
        "full_name": "sktime",
        "description": "Unified time-series ML framework"
    }
}


# ============================================================
# CATEGORY COLORS
# ============================================================

CATEGORY_COLORS = {
    "Econometrics": "rgba(0, 204, 150, 0.82)",
    "Forecasting": "rgba(255, 161, 90, 0.82)",
    "Filtering": "rgba(171, 99, 250, 0.82)",
    "Forecasting Frameworks": "rgba(25, 211, 243, 0.82)"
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

# Keep only valid positive values for logarithmic plotting
df["downloads_30d"] = pd.to_numeric(
    df["downloads_30d"],
    errors="coerce"
)

df = df.dropna(subset=["downloads_30d"])

df = df[df["downloads_30d"] > 0].copy()

if df.empty:
    raise RuntimeError("No positive download values available.")

# Explicitly generate a unique label from each row's value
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

print("\n" + "=" * 65)
print("PYPI DOWNLOAD DATA — CLASS 1")
print("=" * 65)

print(
    df[
        ["library", "package", "downloads_30d", "download_label"]
    ].to_string(index=False)
)

# Check for unexpected duplicate values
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
        "PYPI DOWNLOADS — CLASS 1"
        "<br><sup>Classical Statistics & Econometrics | Last Month</sup>"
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
# LOGARITHMIC AXIS
# ============================================================

max_downloads = df["downloads_30d"].max()

fig.update_xaxes(
    type="log",
    title="PyPI Downloads — Logarithmic Scale",
    showgrid=True,
    gridcolor="rgba(255,255,255,0.10)",
    zeroline=False,
    tickformat="~s",
    exponentformat="power",
    range=[
        np.log10(max(1, df["downloads_30d"].min())) - 0.15,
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
        font=dict(size=21, color="#FFFFFF")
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

print("\n" + "=" * 65)
print("EXPORT COMPLETED")
print("=" * 65)

print(f"Output file: {OUTPUT_HTML}")
print(f"Libraries plotted: {len(df)}")
print(f"Highest downloads: {max_downloads:,.0f}")
print(f"Lowest downloads: {df['downloads_30d'].min():,.0f}")

fig.show()

#################################


Collecting PyPI download statistics...

Statsmodels           41,055,349 downloads
Pmdarima               1,663,151 downloads
ARCH                   1,261,220 downloads
Linearmodels             517,959 downloads
Prophet                3,524,848 downloads
TBATS                    413,161 downloads
FilterPy               1,959,270 downloads
PyKalman                 189,899 downloads
Darts                    196,769 downloads
sktime                   694,986 downloads

=================================================================
PYPI DOWNLOAD DATA — CLASS 1
=================================================================
     library      package  downloads_30d download_label
    PyKalman     pykalman         189899        189,899
       Darts        darts         196769        196,769
       TBATS        tbats         413161        413,161
Linearmodels linearmodels         517959        517,959
      sktime       sktime         694986        694,986
        ARCH         arch        1261220      1,261,220
    Pmdarima     pmdarima        1663151      1,663,151
    FilterPy     filterpy        1959270      1,959,270
     Prophet      prophet        3524848      3,524,848
 Statsmodels  statsmodels       41055349     41,055,349

=================================================================
EXPORT COMPLETED
=================================================================
Output file: pypi_downloads_class1.html
Libraries plotted: 10
Highest downloads: 41,055,349
Lowest downloads: 189,899
