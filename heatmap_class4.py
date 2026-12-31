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

import requests
import pandas as pd
import numpy as np
import plotly.graph_objects as go

from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


# ============================================================
# CONFIGURATION
# ============================================================

PYPI_STATS_API = "https://pypistats.org/api/packages"

FETCH_START = "2026-07-01"
FETCH_END = "2026-12-31"

DISPLAY_MONTHS = [
    "2026-08",
    "2026-09",
    "2026-10",
    "2026-11",
    "2026-12"
]

ALL_MONTHS = [
    "2026-07",
    *DISPLAY_MONTHS
]

OUTPUT_CSV = "class_4_adoption_momentum_aug_dec_2026.csv"
OUTPUT_HTML = "class_4_adoption_momentum_aug_dec_2026.html"


# ============================================================
# CLASS 4 — SPECIALIZED FORECASTING FRAMEWORKS
# ============================================================

LIBRARIES = {

    "StatsForecast": "statsforecast",

    "HierarchicalForecast": "hierarchicalforecast",

    "TimeGPT": "nixtla",

    "Merlion": "salesforce-merlion",

    "Orbit": "orbit-ml",

    "Greykite": "greykite",

    "Kats": "kats",

    "PyFlux": "pyflux",

    "tsfresh": "tsfresh",

    "TSFEL": "tsfel"

}


# ============================================================
# REQUEST SESSION
# ============================================================

session = requests.Session()

retry_strategy = Retry(
    total=3,
    backoff_factor=1,
    status_forcelist=[429, 500, 502, 503, 504],
    allowed_methods=["GET"]
)

adapter = HTTPAdapter(max_retries=retry_strategy)

session.mount("https://", adapter)

HEADERS = {
    "Accept": "application/json",
    "User-Agent": "Python-Quant-Research/1.0"
}


# ============================================================
# DOWNLOAD DAILY PYPI STATISTICS
# ============================================================

def get_download_history(package):

    url = f"{PYPI_STATS_API}/{package}/overall"

    try:

        response = session.get(
            url,
            params={"mirrors": "false"},
            headers=HEADERS,
            timeout=30
        )

        response.raise_for_status()

        data = response.json().get("data", [])

        if not data:
            print(f"No data available: {package}")
            return None

        df = pd.DataFrame(data)

        df["date"] = pd.to_datetime(
            df["date"],
            errors="coerce"
        )

        df["downloads"] = pd.to_numeric(
            df["downloads"],
            errors="coerce"
        )

        df = df.dropna(
            subset=["date", "downloads"]
        )

        df = df[df["downloads"] >= 0].copy()

        df["date"] = df["date"].dt.normalize()

        # Restrict retrieval to the required period.

        df = df[
            (df["date"] >= FETCH_START) &
            (df["date"] <= FETCH_END)
        ].copy()

        df = df.groupby(
            "date",
            as_index=False
        )["downloads"].sum()

        df["library"] = package

        return df

    except Exception as e:

        print(f"Error retrieving {package}: {e}")

        return None


# ============================================================
# COLLECT ALL LIBRARIES
# ============================================================

all_data = []

for library, package in LIBRARIES.items():

    print(f"Downloading: {library} ({package})")

    df = get_download_history(package)

    if df is not None:

        df["library"] = library

        all_data.append(df)

if not all_data:

    raise RuntimeError(
        "No PyPI download data was retrieved."
    )

daily_data = pd.concat(
    all_data,
    ignore_index=True
)

print("\nTotal daily observations:", len(daily_data))


# ============================================================
# CHECK DATA COVERAGE
# ============================================================

print("\n" + "=" * 65)
print("CLASS 4 — DATA COVERAGE")
print("=" * 65)

for library in LIBRARIES:

    library_data = daily_data[
        daily_data["library"] == library
    ]

    if library_data.empty:

        print(f"{library}: No observations")

    else:

        print(
            f"{library}: "
            f"{library_data['date'].min().date()} "
            f"to "
            f"{library_data['date'].max().date()}"
        )


# ============================================================
# MONTHLY DOWNLOAD AGGREGATION
# ============================================================

daily_data["month"] = (
    daily_data["date"].dt.to_period("M").astype(str)
)

monthly_data = (
    daily_data
    .groupby(["library", "month"])["downloads"]
    .sum()
    .reset_index()
)


# ============================================================
# CREATE MONTHLY DOWNLOAD MATRIX
# ============================================================

volume_matrix = (

    monthly_data

    .pivot(
        index="library",
        columns="month",
        values="downloads"
    )

    .reindex(
        index=list(LIBRARIES.keys()),
        columns=ALL_MONTHS
    )

)

# Missing observations remain NaN.

# Display August-December download volumes.

display_volume = volume_matrix[
    DISPLAY_MONTHS
].copy()


# ============================================================
# CALCULATE MONTHLY GROWTH
# ============================================================

growth_matrix = pd.DataFrame(
    np.nan,
    index=list(LIBRARIES.keys()),
    columns=DISPLAY_MONTHS
)

for library in LIBRARIES:

    library_daily = daily_data[
        daily_data["library"] == library
    ].copy()

    library_daily = library_daily.sort_values("date")

    for month in DISPLAY_MONTHS:

        current_period = pd.Period(month, freq="M")

        current_start = current_period.start_time

        current_end = current_period.end_time.normalize()

        current_records = library_daily[
            library_daily["date"].between(
                current_start,
                current_end
            )
        ]

        if current_records.empty:
            continue

        current_latest_date = current_records["date"].max()

        # December is compared using matching
        # calendar days in November.
        # This avoids comparing partial December
        # against a complete November.

        if month == "2026-12":

            cutoff_day = current_latest_date.day

            previous_start = pd.Timestamp("2026-11-01")

            previous_end = pd.Timestamp(
                year=2026,
                month=11,
                day=min(cutoff_day, 30)
            )

            previous_records = library_daily[
                library_daily["date"].between(
                    previous_start,
                    previous_end
                )
            ]

        else:

            previous_period = current_period - 1

            previous_records = library_daily[
                library_daily["month"] == str(previous_period)
            ]

        # Require a baseline observation.

        if previous_records.empty:
            continue

        current_volume = current_records["downloads"].sum()

        previous_volume = previous_records["downloads"].sum()

        # Zero baseline cannot produce a meaningful
        # percentage growth rate.

        if previous_volume <= 0:
            continue

        growth = (
            (current_volume / previous_volume) - 1
        ) * 100

        growth_matrix.loc[library, month] = growth


# ============================================================
# FORMAT MONTHLY DOWNLOAD ANNOTATIONS
# ============================================================

def format_downloads(value):

    if pd.isna(value):
        return ""

    value = int(round(value))

    if value >= 1_000_000:
        return f"{value / 1_000_000:.1f}M"

    if value >= 1_000:
        return f"{value / 1_000:.1f}K"

    return str(value)


volume_labels = display_volume.map(
    format_downloads
)

volume_text = volume_labels.values

growth_values = growth_matrix.to_numpy(
    dtype=float
)


# ============================================================
# COLOR SCALE
# ============================================================

COLOR_SCALE = [

    [0.00, "#D73027"],

    [0.20, "#F46D43"],

    [0.40, "#FDAE61"],

    [0.50, "#FEE08B"],

    [0.60, "#D9EF8B"],

    [0.80, "#91CF60"],

    [1.00, "#1A9850"]

]

valid_growth = growth_values[
    np.isfinite(growth_values)
]

if len(valid_growth):

    color_limit = max(
        100,
        float(
            np.nanpercentile(
                np.abs(valid_growth),
                95
            )
        )
    )

else:

    color_limit = 100


# ============================================================
# HOVER INFORMATION
# ============================================================

customdata = np.empty(
    growth_values.shape + (2,),
    dtype=object
)

for i in range(growth_values.shape[0]):

    for j in range(growth_values.shape[1]):

        growth = growth_values[i, j]

        if np.isfinite(growth):

            growth_text = f"{growth:+.2f}%"

        else:

            growth_text = "N/A"

        volume = display_volume.iloc[i, j]

        volume_text_hover = (

            f"{volume:,.0f}"

            if pd.notna(volume)

            else "Unavailable"

        )

        customdata[i, j, 0] = volume_text_hover

        customdata[i, j, 1] = growth_text


# ============================================================
# BUILD INTERACTIVE HEATMAP
# ============================================================

fig = go.Figure(

    data=go.Heatmap(

        z=growth_values,

        x=DISPLAY_MONTHS,

        y=list(LIBRARIES.keys()),

        text=volume_text,

        texttemplate="%{text}",

        textfont=dict(

            family="Arial",

            size=12,

            color="#111827"

        ),

        colorscale=COLOR_SCALE,

        zmid=0,

        zmin=-color_limit,

        zmax=color_limit,

        xgap=4,

        ygap=4,

        customdata=customdata,

        hovertemplate=(

            "<b>%{y}</b><br>"

            "Month: %{x}<br>"

            "Download growth: %{customdata[1]}<br>"

            "Monthly downloads: %{customdata[0]}"

            "<extra></extra>"

        ),

        colorbar=dict(

            title=dict(
                text="Monthly growth (%)"
            ),

            ticksuffix="%",

            thickness=18,

            len=0.85

        ),

        hoverongaps=False

    )

)


# ============================================================
# LAYOUT AND STYLING
# ============================================================

fig.update_layout(

    title=dict(

        text=(

            "<b>CLASS 4 — SPECIALIZED FORECASTING FRAMEWORKS</b>"

            "<br>"

            "<span style='font-size:16px;color:#A0AEC0'>"

            "Adoption Momentum — Monthly Download Growth"

            "</span>"

            "<br>"

            "<span style='font-size:12px;color:#718096'>"

            "August–December 2026"

            "</span>"

        ),

        x=0.5,

        xanchor="center",

        y=0.96

    ),

    template="plotly_dark",

    paper_bgcolor="#111827",

    plot_bgcolor="#111827",

    font=dict(

        family="Arial",

        color="#F3F4F6",

        size=12

    ),

    width=1500,

    height=800,

    margin=dict(

        l=180,

        r=100,

        t=145,

        b=100

    ),

    xaxis=dict(

        title="Month",

        side="bottom",

        tickangle=0,

        showgrid=False,

        zeroline=False

    ),

    yaxis=dict(

        title="",

        autorange="reversed",

        showgrid=False,

        zeroline=False

    ),

    annotations=[

        dict(

            x=0.5,

            y=-0.16,

            xref="paper",

            yref="paper",

            text=(

                "Cell color: Month-over-month download growth (%)"

                " &nbsp; | &nbsp; "

                "Cell label: Monthly download volume"

                " &nbsp; | &nbsp; "

                "Source: PyPI Stats API"

            ),

            showarrow=False,

            font=dict(

                size=10,

                color="#9CA3AF"

            )

        )

    ]

)


# ============================================================
# EXPORT MONTHLY DATA
# ============================================================

growth_long = (

    growth_matrix

    .rename_axis(
        index="library",
        columns="month"
    )

    .stack(future_stack=True)

    .rename("monthly_growth_pct")

    .reset_index()

)

export_data = monthly_data[
    monthly_data["month"].isin(DISPLAY_MONTHS)
].copy()

export_data = export_data.merge(

    growth_long,

    on=["library", "month"],

    how="left"

)

export_data.to_csv(

    OUTPUT_CSV,

    index=False

)


# ============================================================
# EXPORT INTERACTIVE HTML
# ============================================================

fig.write_html(

    OUTPUT_HTML,

    include_plotlyjs=True,

    full_html=True

)

fig.show()


# ============================================================
# SUMMARY
# ============================================================

print("\n" + "=" * 65)

print("CLASS 4 — ADOPTION MOMENTUM HEATMAP")

print("=" * 65)

print("Category: Specialized Forecasting Frameworks")

print("Libraries:", len(LIBRARIES))

print("Period: August–December 2026")

print("Growth baseline: Previous month")

print("December comparison: Matching days in November")

print("CSV:", OUTPUT_CSV)

print("HTML:", OUTPUT_HTML)

print("=" * 65)

print("\n" + "=" * 65)
print("CLASS 4 — ADOPTION MOMENTUM HEATMAP")
print("=" * 65)

print("\nMonthly download growth (%)")
print(growth_matrix.round(2).to_string())

print("\nMonthly download volumes")
print(volume_matrix.round(0).to_string())

##############################################

Downloading: StatsForecast (statsforecast)
Downloading: HierarchicalForecast (hierarchicalforecast)
Downloading: TimeGPT (nixtla)
Downloading: Merlion (salesforce-merlion)
Downloading: Orbit (orbit-ml)
Downloading: Greykite (greykite)
Downloading: Kats (kats)
Downloading: PyFlux (pyflux)
Downloading: tsfresh (tsfresh)
Downloading: TSFEL (tsfel)

Total daily observations: 1810

=================================================================
CLASS 4 — DATA COVERAGE
=================================================================
StatsForecast: 2026-07-03 to 2026-12-30
HierarchicalForecast: 2026-07-03 to 2026-12-30
TimeGPT: 2026-07-03 to 2026-12-30
Merlion: 2026-07-03 to 2026-12-30
Orbit: 2026-07-03 to 2026-12-30
Greykite: 2026-07-03 to 2026-12-30
Kats: 2026-07-03 to 2026-12-30
PyFlux: 2026-07-03 to 2026-12-30
tsfresh: 2026-07-03 to 2026-12-30
TSFEL: 2026-07-03 to 2026-12-30

=================================================================
CLASS 4 — ADOPTION MOMENTUM HEATMAP
=================================================================
Category: Specialized Forecasting Frameworks
Libraries: 10
Period: August–December 2026
Growth baseline: Previous month
December comparison: Matching days in November
CSV: class_4_adoption_momentum_aug_dec_2026.csv
HTML: class_4_adoption_momentum_aug_dec_2026.html

=================================================================
CLASS 4 — ADOPTION MOMENTUM HEATMAP
=================================================================

Monthly download growth (%)
                      2026-08  2026-09  2026-10  2026-11  2026-12
StatsForecast            0.53   -16.81    24.52     1.26     7.89
HierarchicalForecast   -10.59   -36.77    61.89    -8.04   -13.05
TimeGPT                -45.34    -3.38    53.75    -7.81   -11.52
Merlion                 -4.92     0.44     7.07     2.94    38.28
Orbit                   28.66   -38.07    24.06   -34.65    28.64
Greykite               -16.15   -32.83     1.29     3.73    10.28
Kats                     5.14    -6.94    19.82     4.80   -19.34
PyFlux                 -29.40    21.45   -80.19   -96.96    28.37
tsfresh                  0.17   -39.63    -3.34     1.06    22.44
TSFEL                   40.15   -73.65   -17.07    -4.75    -9.59

Monthly download volumes
month                 2026-07  2026-08  2026-09  2026-10  2026-11  2026-12
library                                                                   
StatsForecast         1747954  1757242  1461783  1820225  1843234  1988631
HierarchicalForecast   296706   265295   167738   271557   249717   217121
TimeGPT                112536    61514    59435    91381    84246    74541
Merlion                 10990    10449    10495    11237    11567    15995
Orbit                   15492    19932    12344    15314    10007    12873
Greykite                10750     9014     6055     6133     6362     7016
Kats                     9078     9545     8883    10644    11155     8998
PyFlux                  80508    56840    69034    13675      416      534
tsfresh                340343   340932   205828   198950   201066   246194
TSFEL                   27085    37959    10003     8295     7901     7143
