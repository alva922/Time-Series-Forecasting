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

CATEGORY = "Classical Statistics & Econometrics"

PYPI_STATS_API = "https://pypistats.org/api/packages"

OUTPUT_CSV = "class1_classical_statistics_treemap.csv"
OUTPUT_HTML = "class1_classical_statistics_treemap.html"

REQUEST_DELAY = 0.5
TIMEOUT = 30

# ============================================================
# PACKAGE / REPOSITORY MAPPING
# ============================================================

PACKAGES = [
    {
        "package": "statsmodels",
        "repository": "statsmodels/statsmodels"
    },
    {
        "package": "pmdarima",
        "repository": "alkaline-ml/pmdarima"
    },
    {
        "package": "arch",
        "repository": "bashtage/arch"
    },
    {
        "package": "linearmodels",
        "repository": "bashtage/linearmodels"
    },
    {
        "package": "prophet",
        "repository": "facebook/prophet"
    },
    {
        "package": "tbats",
        "repository": "intivesp/tbats"
    },
    {
        "package": "filterpy",
        "repository": "rlabbe/filterpy"
    },
    {
        "package": "pykalman",
        "repository": "pykalman/pykalman"
    },
    {
        "package": "u8darts",
        "repository": "unit8co/darts"
    },
    {
        "package": "sktime",
        "repository": "sktime/sktime"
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

        # Use the latest available observation date.
        latest_date = df["date"].max()

        # Current 30-day period.
        current_start = latest_date - pd.Timedelta(days=29)

        # Previous 30-day period.
        previous_end = current_start - pd.Timedelta(days=1)
        previous_start = previous_end - pd.Timedelta(days=29)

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
        "Class 1 | Classical Statistics & Econometrics"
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

    textfont=dict(
        family="Arial",
        size=18,
        color="#000000",
        #color="white"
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

    height=850,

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

print("CLASS 1 - CLASSICAL STATISTICS & ECONOMETRICS")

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

print("\nTotal 30-Day Downloads:",
      f"{df['downloads_30d'].sum():,}")

print("Packages successfully collected:",
      len(df), "/", len(PACKAGES))

print("=" * 75)

# ============================================================
# DISPLAY
# ============================================================

fig.show()
#######################################
Collecting PyPI adoption statistics
=================================================================
Processing: statsmodels
Processing: pmdarima
Processing: arch
Processing: linearmodels
Processing: prophet
Processing: tbats
Processing: filterpy
Processing: pykalman
Processing: u8darts
Processing: sktime

CSV exported: class1_classical_statistics_treemap.csv
HTML exported: class1_classical_statistics_treemap.html

===========================================================================
CLASS 1 - CLASSICAL STATISTICS & ECONOMETRICS
===========================================================================
     package  downloads_30d  downloads_previous_30d  monthly_growth_pct
 statsmodels       40953204                42660955           -4.003077
     prophet        3501635                 3936599          -11.049233
    filterpy        1954756                 2155541           -9.314831
    pmdarima        1682443                 1621102            3.783907
        arch        1259090                 1091205           15.385285
      sktime         690624                  651566            5.994481
linearmodels         514333                  525513           -2.127445
       tbats         414129                  384061            7.828965
    pykalman         190530                  167318           13.872984
     u8darts          46648                   52668          -11.430090

Total 30-Day Downloads: 51,207,392
Packages successfully collected: 10 / 10
===========================================================================
