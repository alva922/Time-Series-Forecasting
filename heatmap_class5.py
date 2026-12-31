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

from calendar import monthrange
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


# ============================================================
# CONFIGURATION
# ============================================================

PYPI_STATS_API = "https://pypistats.org/api/packages"

START_MONTH = "2026-08"
END_MONTH = "2026-12"

# July is required to calculate August growth.
FETCH_START = "2026-07-01"
FETCH_END = "2026-12-31"

OUTPUT_CSV = "class_5_adoption_momentum_aug_dec_2026.csv"
OUTPUT_HTML = "class_5_adoption_momentum_aug_dec_2026.html"

LIBRARIES = {
    "SciPy": "scipy",
    "PyWavelets": "pywavelets",
    "Spectrum": "spectrum",
    "Ruptures": "ruptures",
    "ADTK": "adtk",
    "PyOD": "pyod",
    "STUMPY": "stumpy",
    "sktime-dl": "sktime-dl",
    "aeon": "aeon",
    "tslearn": "tslearn"
}

DISPLAY_MONTHS = pd.period_range(
    START_MONTH,
    END_MONTH,
    freq="M"
)

DISPLAY_LABELS = [
    str(month) for month in DISPLAY_MONTHS
]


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

        df["date"] = df["date"].dt.normalize()

        # Keep only July-December 2026.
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
# COLLECT LIBRARY DATA
# ============================================================

all_data = []

for library, package in LIBRARIES.items():

    print(f"Downloading: {library}")

    df = get_download_history(package)

    if df is not None:

        df["library"] = library

        all_data.append(df)

if not all_data:
    raise RuntimeError("No PyPI data retrieved.")

daily_data = pd.concat(
    all_data,
    ignore_index=True
)

print("\nDaily observations:", len(daily_data))


# ============================================================
# VALIDATE DATA COVERAGE
# ============================================================

print("\nDATA COVERAGE")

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
# AGGREGATE INTO CALENDAR MONTHS
# ============================================================

daily_data["month"] = (
    daily_data["date"].dt.to_period("M")
)

monthly_data = (
    daily_data
    .groupby(["library", "month"])["downloads"]
    .sum()
    .reset_index()
)

monthly_data["month"] = (
    monthly_data["month"].astype(str)
)


# ============================================================
# CREATE MONTHLY DOWNLOAD MATRIX
# ============================================================

ALL_MONTHS = [
    "2026-07",
    "2026-08",
    "2026-09",
    "2026-10",
    "2026-11",
    "2026-12"
]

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

# Keep missing observations as NaN.
# Do not convert missing data into zero.

# Monthly growth compared with previous month.
growth_matrix = (
    volume_matrix.pct_change(
        axis=1,
        fill_method=None
    ) * 100
)

# Display August-December only.
volume_matrix = volume_matrix[
    DISPLAY_LABELS
]

growth_matrix = growth_matrix[
    DISPLAY_LABELS
]


# ============================================================
# FORMAT MONTHLY DOWNLOAD VOLUME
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


volume_labels = volume_matrix.map(
    format_downloads
)

growth_values = growth_matrix.to_numpy(
    dtype=float
)

volume_text = volume_labels.values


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
# CUSTOM HOVER INFORMATION
# ============================================================

customdata = np.empty(
    growth_values.shape + (2,),
    dtype=object
)

for i in range(growth_values.shape[0]):

    for j in range(growth_values.shape[1]):

        value = growth_values[i, j]

        if np.isfinite(value):

            growth_text = f"{value:+.2f}%"

        else:

            growth_text = "N/A"

        volume = volume_matrix.iloc[i, j]

        customdata[i, j, 0] = (
            f"{volume:,.0f}"
            if pd.notna(volume)
            else "Unavailable"
        )

        customdata[i, j, 1] = growth_text


# ============================================================
# BUILD HEATMAP
# ============================================================

fig = go.Figure(

    data=go.Heatmap(

        z=growth_values,

        x=DISPLAY_LABELS,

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
# LAYOUT
# ============================================================

fig.update_layout(

    title=dict(

        text=(
            "<b>CLASS 5 — SIGNAL PROCESSING, ANALYSIS "
            "& ANOMALY DETECTION</b>"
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

    width=1450,
    height=780,

    margin=dict(
        l=140,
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
            y=-0.18,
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
    .rename_axis(index="library", columns="month")
    .stack(future_stack=True)
    .rename("monthly_growth_pct")
    .reset_index()
)

export_data = monthly_data[
    monthly_data["month"].isin(DISPLAY_LABELS)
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
print("CLASS 5 — ADOPTION MOMENTUM HEATMAP")
print("=" * 65)

print("Libraries:", len(LIBRARIES))

print("Period: August–December 2026")

print("Growth baseline: July 2026")

print("Displayed months:", len(DISPLAY_LABELS))

print("CSV:", OUTPUT_CSV)

print("HTML:", OUTPUT_HTML)

print("=" * 65)
print("\n" + "=" * 65)
print("CLASS 5 — ADOPTION MOMENTUM HEATMAP")
print("=" * 65)

print("\nMonthly download growth (%)")
print(growth_matrix.round(2).to_string())

print("\nMonthly download volumes")
print(volume_matrix.round(0).to_string())

###################################################

Downloading: SciPy
Downloading: PyWavelets
Downloading: Spectrum
Downloading: Ruptures
Downloading: ADTK
Downloading: PyOD
Downloading: STUMPY
Downloading: sktime-dl
Downloading: aeon
Downloading: tslearn

Daily observations: 1750

DATA COVERAGE
SciPy: 2026-07-03 to 2026-12-30
PyWavelets: 2026-07-03 to 2026-12-30
Spectrum: 2026-07-03 to 2026-12-30
Ruptures: 2026-07-03 to 2026-12-30
ADTK: 2026-07-03 to 2026-12-30
PyOD: 2026-07-03 to 2026-12-30
STUMPY: 2026-07-03 to 2026-12-30
sktime-dl: 2026-07-03 to 2026-12-30
aeon: 2026-07-03 to 2026-12-30
tslearn: 2026-07-03 to 2026-12-30

=================================================================
CLASS 5 — ADOPTION MOMENTUM HEATMAP
=================================================================
Libraries: 10
Period: August–December 2026
Growth baseline: July 2026
Displayed months: 5
CSV: class_5_adoption_momentum_aug_dec_2026.csv
HTML: class_5_adoption_momentum_aug_dec_2026.html
=================================================================

=================================================================
CLASS 5 — ADOPTION MOMENTUM HEATMAP
=================================================================

Monthly download growth (%)
month       2026-08  2026-09  2026-10  2026-11  2026-12
library                                                
SciPy         -1.38   -27.36    21.56    17.78     5.61
PyWavelets   -16.34    28.68    -5.76    -7.84   -13.24
Spectrum      -5.93    -6.25    13.95    17.24    17.31
Ruptures      -4.95   -14.57    14.54    -7.74    -8.52
ADTK          -0.72   -51.32    -4.09    -3.09    -1.27
PyOD          -1.26   -39.76     6.42     6.27    -5.35
STUMPY         5.75   -32.05    -0.69    -3.87     6.35
sktime-dl     63.16   -35.48   -53.33    46.43    68.29
aeon         -23.52   -46.15   102.64    22.55   -16.10
tslearn      -14.57   -12.04    33.89   -11.58   -19.12

Monthly download volumes
month         2026-08    2026-09    2026-10    2026-11    2026-12
library                                                          
SciPy       403948689  293442309  356720913  420146320  443735424
PyWavelets   11569578   14888038   14030292   12930635   11218165
Spectrum        28368      26596      30305      35529      41678
Ruptures      1342416    1146827    1313569    1211914    1108716
ADTK           485440     236308     226635     219628     216833
PyOD          4645107    2798421    2978166    3164792    2995335
STUMPY         461568     313638     311468     299405     318423
sktime-dl          93         60         28         41         69
aeon            49937      26891      54491      66780      56026
tslearn        239573     210736     282145     249477     201770
