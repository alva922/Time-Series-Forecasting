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



import os
import time
import requests
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from datetime import datetime, timezone

# ============================================================
# CONFIGURATION
# ============================================================

GITHUB_API = "https://api.github.com"
PYPI_STATS_API = "https://pypistats.org/api/packages"

OUTPUT_CSV = "github_class1_adoption_maturity.csv"
OUTPUT_HTML = "github_class1_adoption_maturity.html"

# Optional: use the token already loaded in your environment.
# Public repository data can also be requested without authentication.
GITHUB_TOKEN = os.getenv("GITHUB_TOKEN", "")

HEADERS = {
    "Accept": "application/vnd.github+json",
    "X-GitHub-Api-Version": "2022-11-28",
}

if GITHUB_TOKEN:
    HEADERS["Authorization"] = f"Bearer {GITHUB_TOKEN}"

# ============================================================
# CLASS 1 — CLASSICAL STATISTICS & ECONOMETRICS
# ============================================================

REPOSITORIES = [
    {
        "library": "statsmodels",
        "repo": "statsmodels/statsmodels",
        "package": "statsmodels",
        "category": "Statistical Modeling",
    },
    {
        "library": "pmdarima",
        "repo": "alkaline-ml/pmdarima",
        "package": "pmdarima",
        "category": "Statistical Modeling",
    },
    {
        "library": "arch",
        "repo": "bashtage/arch",
        "package": "arch",
        "category": "Econometrics",
    },
    {
        "library": "linearmodels",
        "repo": "bashtage/linearmodels",
        "package": "linearmodels",
        "category": "Econometrics",
    },
    {
        "library": "prophet",
        "repo": "facebook/prophet",
        "package": "prophet",
        "category": "Forecasting",
    },
    {
        "library": "tbats",
        "repo": "intivesp/tbats",
        "package": "tbats",
        "category": "Forecasting",
    },
    {
        "library": "filterpy",
        "repo": "rlabbe/filterpy",
        "package": "filterpy",
        "category": "Filtering",
    },
    {
        "library": "pykalman",
        "repo": "pykalman/pykalman",
        "package": "pykalman",
        "category": "Filtering",
    },
    {
        "library": "darts",
        "repo": "unit8co/darts",
        "package": "u8darts",
        "category": "Forecasting",
    },
    {
        "library": "sktime",
        "repo": "sktime/sktime",
        "package": "sktime",
        "category": "Forecasting",
    },
]

# ============================================================
# HTTP SESSION
# ============================================================

session = requests.Session()
session.headers.update(HEADERS)

def request_json(url, params=None, retries=3):
    """GET request with basic retry handling."""

    for attempt in range(retries):

        try:
            response = session.get(
                url,
                params=params,
                timeout=30
            )

            if response.status_code == 404:
                return None

            if response.status_code in (403, 429):
                remaining = response.headers.get(
                    "X-RateLimit-Remaining"
                )

                if remaining == "0":
                    reset = int(
                        response.headers.get(
                            "X-RateLimit-Reset", time.time() + 60
                        )
                    )
                    wait = max(1, reset - time.time() + 2)
                    print(f"GitHub rate limit reached. Waiting {wait:.0f}s.")
                    time.sleep(wait)
                    continue

                print(
                    f"Request restricted: {response.status_code} "
                    f"| {response.text[:200]}"
                )
                return None

            response.raise_for_status()
            return response.json()

        except requests.RequestException as exc:

            if attempt == retries - 1:
                print(f"Request failed: {url} | {exc}")
                return None

            time.sleep(2 ** attempt)

    return None


# ============================================================
# GITHUB REPOSITORY METADATA
# ============================================================

def get_github_data(repo):

    url = f"{GITHUB_API}/repos/{repo}"

    data = request_json(url)

    if not data:
        return None

    return {
        "github_stars": data.get("stargazers_count", 0),
        "github_forks": data.get("forks_count", 0),
        "github_open_issues": data.get("open_issues_count", 0),
        "github_watchers": data.get("subscribers_count", 0),
        "github_created": data.get("created_at"),
        "github_updated": data.get("updated_at"),
        "github_url": data.get("html_url"),
        "github_description": data.get("description"),
        "github_language": data.get("language"),
    }


# ============================================================
# PYPI DAILY DOWNLOAD HISTORY
# ============================================================

def get_pypi_daily_downloads(package):

    url = f"{PYPI_STATS_API}/{package}/overall"

    data = request_json(
        url,
        params={"mirrors": "false"}
    )

    if not data or not isinstance(data.get("data"), list):
        return None

    df = pd.DataFrame(data["data"])

    if df.empty:
        return None

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["downloads"] = pd.to_numeric(
        df["downloads"], errors="coerce"
    )

    df = df.dropna(subset=["date", "downloads"])

    # Exclude mirror traffic.
    if "category" in df.columns:
        df = df[df["category"] == "without_mirrors"]

    return (
        df.sort_values("date")
        .drop_duplicates("date", keep="last")
        .set_index("date")["downloads"]
    )


# ============================================================
# CALCULATE ADOPTION METRICS
# ============================================================

def calculate_pypi_metrics(package):

    daily = get_pypi_daily_downloads(package)

    if daily is None or daily.empty:
        return {
            "pypi_downloads_30d": np.nan,
            "pypi_downloads_90d": np.nan,
            "monthly_download_growth_pct": np.nan,
        }

    # Use the latest available date in the API data.
    latest_date = daily.index.max()

    current_30 = daily.loc[
        daily.index > latest_date - pd.Timedelta(days=30)
    ]

    current_90 = daily.loc[
        daily.index > latest_date - pd.Timedelta(days=90)
    ]

    previous_30 = daily.loc[
        (daily.index <= latest_date - pd.Timedelta(days=30)) &
        (daily.index > latest_date - pd.Timedelta(days=60))
    ]

    downloads_30d = current_30.sum()
    downloads_90d = current_90.sum()
    previous_downloads_30d = previous_30.sum()

    if previous_downloads_30d > 0:
        growth = (
            downloads_30d / previous_downloads_30d - 1
        ) * 100
    else:
        growth = np.nan

    return {
        "pypi_downloads_30d": int(downloads_30d),
        "pypi_downloads_90d": int(downloads_90d),
        "monthly_download_growth_pct": growth,
    }


# ============================================================
# COLLECT DATA
# ============================================================

records = []

print("=" * 70)
print("CLASS 1 — CLASSICAL STATISTICS & ECONOMETRICS")
print("GITHUB ADOPTION MATURITY ANALYSIS")
print("=" * 70)

for i, item in enumerate(REPOSITORIES, start=1):

    library = item["library"]
    repo = item["repo"]
    package = item["package"]

    print(f"\n[{i}/{len(REPOSITORIES)}] {library}")

    github = get_github_data(repo)

    if github is None:
        print(f"  Skipping: GitHub repository unavailable ({repo})")
        continue

    pypi = calculate_pypi_metrics(package)

    record = {
        "library": library,
        "repository": repo,
        "package": package,
        "category": item["category"],
        **github,
        **pypi,
    }

    # Derived popularity KPI.
    stars = record["github_stars"]
    downloads = record["pypi_downloads_30d"]

    if pd.notna(downloads) and stars > 0:
        record["downloads_to_stars_ratio"] = downloads / stars
    else:
        record["downloads_to_stars_ratio"] = np.nan

    records.append(record)

    print(
        f"  Stars: {stars:,} | "
        f"30d downloads: "
        f"{downloads:,.0f}" if pd.notna(downloads)
        else f"  Stars: {stars:,} | 30d downloads: unavailable"
    )

    time.sleep(0.3)


# ============================================================
# BUILD DATAFRAME
# ============================================================

df = pd.DataFrame(records)

if df.empty:
    raise RuntimeError("No repository data was successfully collected.")

df["github_stars"] = pd.to_numeric(
    df["github_stars"], errors="coerce"
)

df["pypi_downloads_30d"] = pd.to_numeric(
    df["pypi_downloads_30d"], errors="coerce"
)

df["pypi_downloads_90d"] = pd.to_numeric(
    df["pypi_downloads_90d"], errors="coerce"
)

df["monthly_download_growth_pct"] = pd.to_numeric(
    df["monthly_download_growth_pct"], errors="coerce"
)

# ============================================================
# SAVE DATA
# ============================================================

df.to_csv(OUTPUT_CSV, index=False)

print("\nData saved:", OUTPUT_CSV)


# ============================================================
# QUADRANT CHART — ADOPTION MATURITY
# ============================================================

plot_df = df.dropna(
    subset=["github_stars", "pypi_downloads_30d"]
).copy()

plot_df = plot_df[
    (plot_df["github_stars"] > 0) &
    (plot_df["pypi_downloads_30d"] > 0)
].copy()

if len(plot_df) < 2:
    raise RuntimeError(
        "Not enough valid observations to construct the quadrant chart."
    )

# Median thresholds separate the four quadrants.
x_threshold = plot_df["github_stars"].median()
y_threshold = plot_df["pypi_downloads_30d"].median()

# Bubble sizing based on 90-day downloads.
# Use a minimum bubble size when historical data is unavailable.
plot_df["bubble_size"] = (
    plot_df["pypi_downloads_90d"]
    .fillna(plot_df["pypi_downloads_30d"] * 3)
    .clip(lower=1)
)

# Logarithmic bubble sizing.
plot_df["bubble_size_plot"] = np.log1p(
    plot_df["bubble_size"]
)

# Quadrant classification.
def classify_quadrant(row):

    high_interest = row["github_stars"] >= x_threshold
    high_usage = row["pypi_downloads_30d"] >= y_threshold

    if high_interest and high_usage:
        return "Established Adoption"

    elif high_interest and not high_usage:
        return "High Visibility / Lower Usage"

    elif not high_interest and high_usage:
        return "Strong Practical Adoption"

    return "Emerging / Limited Adoption"


plot_df["adoption_segment"] = plot_df.apply(
    classify_quadrant, axis=1
)

# ============================================================
# PLOTLY FIGURE
# ============================================================

fig = px.scatter(
    plot_df,
    x="github_stars",
    y="pypi_downloads_30d",
    size="bubble_size_plot",
    color="monthly_download_growth_pct",
    color_continuous_scale="RdYlGn",
    hover_name="library",
    text="library",
    custom_data=[
        "repository",
        "category",
        "github_stars",
        "pypi_downloads_30d",
        "pypi_downloads_90d",
        "monthly_download_growth_pct",
        "downloads_to_stars_ratio",
        "adoption_segment",
        "github_url",
    ],
    size_max=48,
    log_x=True,
    log_y=True,
    title=(
        "CLASS 1 — CLASSICAL STATISTICS & ECONOMETRICS"
        "<br><sup>GitHub Interest vs. PyPI Package Adoption</sup>"
    ),
    labels={
        "github_stars": "GitHub Stars (log scale)",
        "pypi_downloads_30d": "PyPI Downloads — 30 Days (log scale)",
        "monthly_download_growth_pct": "Download Growth (%)",
    },
)

fig.update_traces(
    marker=dict(
        opacity=0.85,
        line=dict(color="white", width=1),
        sizemode="area",
    ),
    textposition="top center",
    textfont=dict(size=11, color="white"),
    hovertemplate=(
        "<b>%{hovertext}</b><br>"
        "Repository: %{customdata[0]}<br>"
        "Category: %{customdata[1]}<br>"
        "GitHub stars: %{customdata[2]:,.0f}<br>"
        "PyPI downloads (30d): %{customdata[3]:,.0f}<br>"
        "PyPI downloads (90d): %{customdata[4]:,.0f}<br>"
        "Monthly growth: %{customdata[5]:.2f}%<br>"
        "Downloads / star: %{customdata[6]:.2f}<br>"
        "Segment: %{customdata[7]}<br>"
        "<extra></extra>"
    ),
)

# ============================================================
# QUADRANT LINES
# ============================================================

fig.add_vline(
    x=x_threshold,
    line_dash="dash",
    line_color="#AAAAAA",
    line_width=1.5,
)

fig.add_hline(
    y=y_threshold,
    line_dash="dash",
    line_color="#AAAAAA",
    line_width=1.5,
)

# ============================================================
# QUADRANT LABELS
# ============================================================

x_min = plot_df["github_stars"].min()
x_max = plot_df["github_stars"].max()

y_min = plot_df["pypi_downloads_30d"].min()
y_max = plot_df["pypi_downloads_30d"].max()

x_left = np.sqrt(x_min * x_threshold)
x_right = np.sqrt(x_threshold * x_max)

y_bottom = np.sqrt(y_min * y_threshold)
y_top = np.sqrt(y_threshold * y_max)

quadrant_labels = [
    (x_left, y_top, "HIGH VISIBILITY<br>LOWER USAGE"),
    (x_right, y_top, "ESTABLISHED<br>ADOPTION"),
    (x_left, y_bottom, "EMERGING /<br>LIMITED ADOPTION"),
    (x_right, y_bottom, "STRONG PRACTICAL<br>ADOPTION"),
]

for x, y, label in quadrant_labels:

    fig.add_annotation(
        x=x,
        y=y,
        text=label,
        showarrow=False,
        font=dict(
            size=11,
            color="rgba(220,220,220,0.65)"
        ),
        align="center",
    )

# ============================================================
# LAYOUT
# ============================================================

fig.update_layout(
    template="plotly_dark",
    width=1550,
    height=1000,
    paper_bgcolor="#111111",
    plot_bgcolor="#171717",
    font=dict(
        family="Arial",
        size=12,
        color="white"
    ),
    title=dict(
        x=0.5,
        xanchor="center",
        font=dict(size=21)
    ),
    legend_title_text="",
    coloraxis_colorbar=dict(
        title="Monthly<br>Growth (%)",
        ticksuffix="%",
    ),
    margin=dict(
        l=100,
        r=100,
        t=120,
        b=100
    ),
)

fig.update_xaxes(
    showgrid=True,
    gridcolor="rgba(255,255,255,0.10)",
    zeroline=False,
    title_font=dict(size=14),
)

fig.update_yaxes(
    showgrid=True,
    gridcolor="rgba(255,255,255,0.10)",
    zeroline=False,
    title_font=dict(size=14),
)

# ============================================================
# EXPORT
# ============================================================

fig.write_html(
    OUTPUT_HTML,
    include_plotlyjs=True,
    full_html=True
)

fig.show()

print("\n" + "=" * 70)
print("ADOPTION MATURITY SUMMARY")
print("=" * 70)

print(f"Repositories plotted: {len(plot_df)}")
print(f"Median GitHub stars: {x_threshold:,.0f}")
print(f"Median 30d downloads: {y_threshold:,.0f}")

print("\nQuadrant classification:")

print(
    plot_df[
        ["library", "github_stars", "pypi_downloads_30d",
         "monthly_download_growth_pct", "adoption_segment"]
    ]
    .sort_values("pypi_downloads_30d", ascending=False)
    .to_string(index=False)
)

print("\nHTML saved:", OUTPUT_HTML)
print("CSV saved:", OUTPUT_CSV)

####################################################

======================================================================
CLASS 1 — CLASSICAL STATISTICS & ECONOMETRICS
GITHUB ADOPTION MATURITY ANALYSIS
======================================================================

[1/10] statsmodels
  Stars: 11,854 | 30d downloads: 41,055,349

[2/10] pmdarima
  Stars: 1,744 | 30d downloads: 1,663,151

[3/10] arch
  Stars: 1,758 | 30d downloads: 1,261,220

[4/10] linearmodels
  Stars: 1,103 | 30d downloads: 517,959

[5/10] prophet
  Stars: 20,576 | 30d downloads: 3,524,848

[6/10] tbats
  Skipping: GitHub repository unavailable (intivesp/tbats)

[7/10] filterpy
  Stars: 3,918 | 30d downloads: 1,959,270

[8/10] pykalman
  Stars: 1,348 | 30d downloads: 189,899

[9/10] darts
  Stars: 9,644 | 30d downloads: 48,240

[10/10] sktime
  Stars: 10,177 | 30d downloads: 694,986

Data saved: github_class1_adoption_maturity.csv
