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

mport time
import requests
import pandas as pd
import numpy as np
import plotly.graph_objects as go

from datetime import datetime, timezone


# ============================================================
# CONFIGURATION
# ============================================================

LIBRARIES = {
    "statsmodels": "statsmodels",
    "pmdarima": "pmdarima",
    "ARCH": "arch",
    "linearmodels": "linearmodels",
    "Prophet": "prophet",
    "TBATS": "tbats",
    "FilterPy": "filterpy",
    "PyKalman": "pykalman",
    "Darts": "darts",
    "sktime": "sktime"
}

FETCH_START = "2026-07-01"
FETCH_END = "2026-12-31"

DISPLAY_MONTHS = [
    "2026-08",
    "2026-09",
    "2026-10",
    "2026-11",
    "2026-12"
]

ALL_MONTHS = ["2026-07"] + DISPLAY_MONTHS

OUTPUT_CSV = "class_1_adoption_momentum_aug_dec_2026.csv"
OUTPUT_HTML = "class_1_adoption_momentum_aug_dec_2026.html"

API_BASE = "https://pypistats.org/api/packages"

REQUEST_TIMEOUT = 30
REQUEST_DELAY = 0.5


# ============================================================
# FETCH DAILY PYPI DOWNLOAD DATA
# ============================================================

def fetch_package_data(package):

    url = f"{API_BASE}/{package}/overall"

    params = {
        "mirrors": "false"
    }

    try:
        response = requests.get(
            url,
            params=params,
            timeout=REQUEST_TIMEOUT
        )

        response.raise_for_status()

        data = response.json().get("data", [])

        if not data:
            print(f"[WARNING] No data returned for {package}")
            return pd.DataFrame()

        df = pd.DataFrame(data)

        df["date"] = pd.to_datetime(df["date"])
        df["downloads"] = pd.to_numeric(
            df["downloads"],
            errors="coerce"
        )

        df = df.dropna(subset=["date", "downloads"])

        df = df[
            (df["date"] >= FETCH_START) &
            (df["date"] <= FETCH_END)
        ]

        df["month"] = df["date"].dt.to_period("M").astype(str)

        return df.sort_values("date")

    except requests.RequestException as e:
        print(f"[ERROR] {package}: {e}")
        return pd.DataFrame()

    except (ValueError, KeyError) as e:
        print(f"[ERROR] Invalid response for {package}: {e}")
        return pd.DataFrame()


# ============================================================
# FETCH ALL PACKAGES
# ============================================================

daily_data = {}

print("\nFetching PyPI daily download statistics")
print("=" * 65)

for library, package in LIBRARIES.items():

    print(f"Fetching {library} ({package}) ...")

    df = fetch_package_data(package)

    if not df.empty:
        daily_data[library] = df
        print(
            f"  Records: {len(df):,} | "
            f"{df['date'].min().date()} to "
            f"{df['date'].max().date()}"
        )
    else:
        print("  No usable observations")

    time.sleep(REQUEST_DELAY)


# ============================================================
# MONTHLY DOWNLOAD TOTALS
# ============================================================

monthly_data = {}

for library in LIBRARIES:

    if library not in daily_data:
        continue

    df = daily_data[library].copy()

    monthly = (
        df.groupby("month")["downloads"]
        .sum()
    )

    monthly_data[library] = monthly


monthly_downloads = pd.DataFrame(monthly_data).T

monthly_downloads = monthly_downloads.reindex(
    columns=ALL_MONTHS
)

monthly_downloads.index.name = "Library"


# ============================================================
# MONTHLY GROWTH CALCULATION
# ============================================================

growth_matrix = pd.DataFrame(
    index=monthly_downloads.index,
    columns=DISPLAY_MONTHS,
    dtype=float
)

for library in monthly_downloads.index:

    df = daily_data.get(library)

    if df is None or df.empty:
        continue

    df = df.copy()

    df["date"] = pd.to_datetime(df["date"])

    for month in DISPLAY_MONTHS:

        current_period = pd.Period(month, freq="M")
        previous_period = current_period - 1

        current_days = df[
            df["date"].dt.to_period("M") == current_period
        ]

        previous_days = df[
            df["date"].dt.to_period("M") == previous_period
        ]

        if current_days.empty or previous_days.empty:
            continue

        # December: compare matching calendar days in November.
        if month == "2026-12":

            latest_day = current_days["date"].dt.day.max()

            current_days = current_days[
                current_days["date"].dt.day <= latest_day
            ]

            previous_days = previous_days[
                previous_days["date"].dt.day <= latest_day
            ]

        current_total = current_days["downloads"].sum()
        previous_total = previous_days["downloads"].sum()

        if previous_total > 0:

            growth = (
                (current_total / previous_total) - 1
            ) * 100

            growth_matrix.loc[library, month] = growth


# ============================================================
# CHECK DATA COVERAGE
# ============================================================

print("\nData coverage")
print("=" * 65)

for library, df in daily_data.items():

    print(
        f"{library:20s} "
        f"{df['date'].min().date()} → "
        f"{df['date'].max().date()} "
        f"({len(df)} daily records)"
    )


# ============================================================
# PREPARE HEATMAP DATA
# ============================================================

growth_matrix = growth_matrix.astype(float)

volume_matrix = monthly_downloads.reindex(
    columns=DISPLAY_MONTHS
)

# Missing observations remain blank.
valid_growth = growth_matrix.to_numpy().flatten()
valid_growth = valid_growth[np.isfinite(valid_growth)]

if len(valid_growth) == 0:
    raise ValueError(
        "No valid monthly growth observations were calculated."
    )

color_limit = max(
    100,
    np.nanpercentile(np.abs(valid_growth), 95)
)


# ============================================================
# COMPACT DOWNLOAD LABELS
# ============================================================

def format_downloads(value):

    if pd.isna(value):
        return ""

    value = float(value)

    if value >= 1_000_000:
        return f"{value / 1_000_000:.1f}M"

    if value >= 1_000:
        return f"{value / 1_000:.0f}K"

    return f"{value:.0f}"


# ============================================================
# HEATMAP ANNOTATIONS
# ============================================================

annotations = []

for row, library in enumerate(growth_matrix.index):

    for col, month in enumerate(DISPLAY_MONTHS):

        growth = growth_matrix.loc[library, month]
        volume = volume_matrix.loc[library, month]

        if pd.isna(growth):
            continue

        volume_label = format_downloads(volume)

        annotations.append(
            dict(
                x=month,
                y=library,
                text=volume_label,
                showarrow=False,
                font=dict(
                    size=10,
                    color="#111827"
                )
            )
        )


# ============================================================
# CUSTOM HOVER DATA
# ============================================================

hover_text = []

for library in growth_matrix.index:

    row = []

    for month in DISPLAY_MONTHS:

        growth = growth_matrix.loc[library, month]
        volume = volume_matrix.loc[library, month]

        if pd.isna(growth):

            row.append(
                f"<b>{library}</b><br>"
                f"Month: {month}<br>"
                f"Growth: unavailable<br>"
                f"Downloads: unavailable"
            )

        else:

            row.append(
                f"<b>{library}</b><br>"
                f"Month: {month}<br>"
                f"Download growth: {growth:+.2f}%<br>"
                f"Monthly downloads: {volume:,.0f}"
            )

    hover_text.append(row)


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


# ============================================================
# BUILD HEATMAP
# ============================================================

fig = go.Figure()

fig.add_trace(
    go.Heatmap(
        z=growth_matrix.values,
        x=DISPLAY_MONTHS,
        y=growth_matrix.index,
        colorscale=COLOR_SCALE,
        zmin=-color_limit,
        zmax=color_limit,
        zmid=0,
        colorbar=dict(
            title=dict(
                text="Monthly growth (%)",
                side="right"
            ),
            ticksuffix="%",
            thickness=16,
            len=0.85
        ),
        text=hover_text,
        hovertemplate="%{text}<extra></extra>",
        xgap=4,
        ygap=4,
        hoverongaps=False
    )
)


# ============================================================
# LAYOUT
# ============================================================

fig.update_layout(

    title=dict(
        text=(
            "<b>CLASS 1 — CLASSICAL STATISTICS & ECONOMETRICS</b>"
            "<br>"
            "<span style='font-size:15px;color:#AAB4C3'>"
            "Adoption Momentum — Monthly Download Growth"
            "</span>"
            "<br>"
            "<span style='font-size:11px;color:#7F8C9A'>"
            "August–December 2026 | Cell labels show monthly downloads"
            "</span>"
        ),
        x=0.5,
        xanchor="center"
    ),

    annotations=annotations,

    template="plotly_dark",

    paper_bgcolor="#111827",
    plot_bgcolor="#111827",

    width=1250,
    height=750,

    margin=dict(
        l=180,
        r=100,
        t=125,
        b=90
    ),

    font=dict(
        family="Arial",
        size=12,
        color="#E5E7EB"
    )
)


fig.update_xaxes(
    title="Month",
    side="bottom",
    tickfont=dict(size=12),
    showgrid=False
)

fig.update_yaxes(
    title="",
    autorange="reversed",
    tickfont=dict(size=12),
    showgrid=False
)


# ============================================================
# EXPORT MONTHLY DATA
# ============================================================

export_data = growth_matrix.copy()

export_data.columns = [
    f"{month}_growth_pct"
    for month in DISPLAY_MONTHS
]

for month in DISPLAY_MONTHS:

    export_data[f"{month}_downloads"] = (
        volume_matrix[month]
    )

export_data.to_csv(OUTPUT_CSV)


# ============================================================
# EXPORT INTERACTIVE HTML
# ============================================================

fig.write_html(
    OUTPUT_HTML,
    include_plotlyjs=True,
    full_html=True
)


# ============================================================
# DISPLAY RESULTS
# ============================================================

print("\n" + "=" * 65)
print("CLASS 1 — CLASSICAL STATISTICS & ECONOMETRICS")
print("=" * 65)

print("\nMonthly download growth (%)")
print(growth_matrix.round(2).to_string())

print("\nMonthly download volumes")
print(volume_matrix.round(0).to_string())

print("\nExported files:")
print(f"CSV : {OUTPUT_CSV}")
print(f"HTML: {OUTPUT_HTML}")

fig.show()

#####################################################


Fetching PyPI daily download statistics
=================================================================
Fetching statsmodels (statsmodels) ...
  Records: 181 | 2026-07-02 to 2026-12-29
Fetching pmdarima (pmdarima) ...
  Records: 181 | 2026-07-02 to 2026-12-29
Fetching ARCH (arch) ...
  Records: 181 | 2026-07-02 to 2026-12-29
Fetching linearmodels (linearmodels) ...
  Records: 181 | 2026-07-02 to 2026-12-29
Fetching Prophet (prophet) ...
  Records: 181 | 2026-07-02 to 2026-12-29
Fetching TBATS (tbats) ...
  Records: 181 | 2026-07-02 to 2026-12-29
Fetching FilterPy (filterpy) ...
  Records: 181 | 2026-07-02 to 2026-12-29
Fetching PyKalman (pykalman) ...
  Records: 181 | 2026-07-02 to 2026-12-29
Fetching Darts (darts) ...
  Records: 181 | 2026-07-02 to 2026-12-29
Fetching sktime (sktime) ...
  Records: 181 | 2026-07-02 to 2026-12-29

Data coverage
=================================================================
statsmodels          2026-07-02 → 2026-12-29 (181 daily records)
pmdarima             2026-07-02 → 2026-12-29 (181 daily records)
ARCH                 2026-07-02 → 2026-12-29 (181 daily records)
linearmodels         2026-07-02 → 2026-12-29 (181 daily records)
Prophet              2026-07-02 → 2026-12-29 (181 daily records)
TBATS                2026-07-02 → 2026-12-29 (181 daily records)
FilterPy             2026-07-02 → 2026-12-29 (181 daily records)
PyKalman             2026-07-02 → 2026-12-29 (181 daily records)
Darts                2026-07-02 → 2026-12-29 (181 daily records)
sktime               2026-07-02 → 2026-12-29 (181 daily records)

=================================================================
CLASS 1 — CLASSICAL STATISTICS & ECONOMETRICS
=================================================================

Monthly download growth (%)
              2026-08  2026-09  2026-10  2026-11  2026-12
Library                                                  
statsmodels     -4.08   -17.53    14.12    16.38    -3.90
pmdarima       -14.28   -39.20     4.25    -5.14     2.68
ARCH            -2.75    -1.37    19.84    -3.20    16.21
linearmodels    -4.82   -11.78    24.82    24.48    -1.49
Prophet         -6.40   -35.77     0.61    -3.76   -10.82
TBATS           -6.26   -34.59     8.97   -15.94     7.84
FilterPy        -0.49     5.19     9.00    -8.03    -9.39
PyKalman       -20.51   -32.89    23.19     0.03    14.04
Darts           -4.87   -41.50    21.90     0.15     2.15
sktime          -3.96     9.92   -36.77   -13.55     6.93

Monthly download volumes
month          2026-08   2026-09   2026-10   2026-11   2026-12
Library                                                       
statsmodels   38949460  32121744  36657518  42660955  39566804
pmdarima       2696282   1639318   1708948   1621102   1611104
ARCH            953668    940624   1127286   1091205   1218615
linearmodels    383368    338224    422183    525513    498096
Prophet        6329175   4065388   4090295   3936599   3393463
TBATS           641050    419292    456907    384061    400058
FilterPy       2043991   2150125   2343647   2155541   1893848
PyKalman        202334    135782    167270    167318    183410
Darts           269944    157912    192496    192784    189543
sktime         1084426   1192030    753675    651566    670270

Exported files:
CSV : class_1_adoption_momentum_aug_dec_2026.csv
HTML: class_1_adoption_momentum_aug_dec_2026.html
