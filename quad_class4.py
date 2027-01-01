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

###########################################

import os
import time
import requests
import pandas as pd
import numpy as np
import plotly.express as px

from datetime import datetime, timezone


# ============================================================
# CONFIGURATION
# ============================================================

GITHUB_API = "https://api.github.com"
PYPI_STATS_API = "https://pypistats.org/api/packages"

OUTPUT_CSV = "github_class4_adoption_maturity.csv"
OUTPUT_HTML = "github_class4_adoption_maturity.html"

REQUEST_TIMEOUT = 30
MAX_RETRIES = 3

# Token should already be configured in an earlier notebook cell.
GITHUB_TOKEN = os.environ.get("GITHUB_TOKEN", "")

HEADERS = {
    "Accept": "application/vnd.github+json",
    "X-GitHub-Api-Version": "2022-11-28",
}

if GITHUB_TOKEN:
    HEADERS["Authorization"] = f"Bearer {GITHUB_TOKEN}"


# ============================================================
# LIBRARY UNIVERSE
# ============================================================

LIBRARIES = [
    {
        "library": "StatsForecast",
        "category": "Statistical Forecasting",
        "github_repo": "Nixtla/statsforecast",
        "pypi_package": "statsforecast",
    },
    {
        "library": "HierarchicalForecast",
        "category": "Hierarchical Forecasting",
        "github_repo": "Nixtla/hierarchicalforecast",
        "pypi_package": "hierarchicalforecast",
    },
    {
        "library": "TimeGPT (Nixtla SDK)",
        "category": "Foundation Model API",
        "github_repo": "Nixtla/nixtla",
        "pypi_package": "nixtla",
    },
    {
        "library": "Merlion",
        "category": "Forecasting and Anomaly Detection",
        "github_repo": "salesforce/Merlion",
        "pypi_package": "salesforce-merlion",
    },
    {
        "library": "Orbit",
        "category": "Bayesian Forecasting",
        "github_repo": "uber/orbit",
        "pypi_package": "orbit-ml",
    },
    {
        "library": "Greykite",
        "category": "Automated Forecasting",
        "github_repo": "linkedin/greykite",
        "pypi_package": "greykite",
    },
    {
        "library": "Kats",
        "category": "Time-Series Analysis",
        "github_repo": "facebookresearch/Kats",
        "pypi_package": "kats",
    },
    {
        "library": "PyFlux",
        "category": "Bayesian and Classical Modeling",
        "github_repo": "RJT1990/pyflux",
        "pypi_package": "pyflux",
    },
    {
        "library": "tsfresh",
        "category": "Automated Feature Extraction",
        "github_repo": "blue-yonder/tsfresh",
        "pypi_package": "tsfresh",
    },
    {
        "library": "TSFEL",
        "category": "Feature Extraction",
        "github_repo": "fenoyernet/tsfel",
        "pypi_package": "tsfel",
    },
]


# ============================================================
# HTTP SESSION AND REQUEST HANDLING
# ============================================================

SESSION = requests.Session()


def request_json(url, headers=None, params=None):
    """
    Request JSON data with retry handling for transient errors
    and API rate limits.
    """

    for attempt in range(MAX_RETRIES):

        try:
            response = SESSION.get(
                url,
                headers=headers,
                params=params,
                timeout=REQUEST_TIMEOUT,
            )

            if response.status_code == 404:
                return None

            if response.status_code in (403, 429):

                remaining = response.headers.get(
                    "X-RateLimit-Remaining"
                )

                reset = response.headers.get(
                    "X-RateLimit-Reset"
                )

                if remaining == "0" and reset:
                    wait_seconds = max(
                        1,
                        int(reset) - int(time.time()) + 2
                    )
                else:
                    wait_seconds = 5 * (attempt + 1)

                if attempt < MAX_RETRIES - 1:
                    print(
                        f"Rate limit or access restriction. "
                        f"Waiting {wait_seconds}s..."
                    )
                    time.sleep(wait_seconds)
                    continue

                response.raise_for_status()

            if response.status_code >= 500:

                if attempt < MAX_RETRIES - 1:
                    time.sleep(2 ** attempt)
                    continue

                response.raise_for_status()

            response.raise_for_status()

            return response.json()

        except requests.exceptions.RequestException as exc:

            if attempt < MAX_RETRIES - 1:
                time.sleep(2 ** attempt)
                continue

            print(f"Request failed: {url}")
            print(f"Reason: {exc}")

            return None

        except ValueError as exc:

            print(f"Invalid JSON response: {url}")
            print(f"Reason: {exc}")

            return None

    return None


# ============================================================
# GITHUB REPOSITORY METADATA
# ============================================================

def get_github_data(repo):

    url = f"{GITHUB_API}/repos/{repo}"

    data = request_json(
        url,
        headers=HEADERS,
    )

    if not data:
        return {
            "github_stars": np.nan,
            "github_forks": np.nan,
            "github_open_issues": np.nan,
            "github_subscribers": np.nan,
            "github_created": None,
            "github_updated": None,
            "github_url": f"https://github.com/{repo}",
            "github_description": None,
            "github_language": None,
            "github_archived": None,
        }

    return {
        "github_stars": data.get("stargazers_count", np.nan),
        "github_forks": data.get("forks_count", np.nan),
        "github_open_issues": data.get("open_issues_count", np.nan),
        "github_subscribers": data.get("subscribers_count", np.nan),
        "github_created": data.get("created_at"),
        "github_updated": data.get("updated_at"),
        "github_url": data.get("html_url"),
        "github_description": data.get("description"),
        "github_language": data.get("language"),
        "github_archived": data.get("archived"),
    }


# ============================================================
# PYPI DAILY DOWNLOAD DATA
# ============================================================

def get_pypi_daily_downloads(package):

    url = f"{PYPI_STATS_API}/{package}/overall"

    data = request_json(
        url,
        params={"mirrors": "false"},
    )

    if not data or "data" not in data:
        return pd.DataFrame(columns=["date", "downloads"])

    df = pd.DataFrame(data["data"])

    if df.empty or "date" not in df.columns:
        return pd.DataFrame(columns=["date", "downloads"])

    if "downloads" not in df.columns:
        return pd.DataFrame(columns=["date", "downloads"])

    # Prefer downloads excluding known mirrors.
    if "category" in df.columns:

        without_mirrors = df[
            df["category"] == "without_mirrors"
        ]

        if not without_mirrors.empty:
            df = without_mirrors

    df["date"] = pd.to_datetime(
        df["date"],
        errors="coerce",
        utc=True,
    ).dt.date

    df["downloads"] = pd.to_numeric(
        df["downloads"],
        errors="coerce",
    )

    df = df.dropna(
        subset=["date", "downloads"]
    )

    df = (
        df.groupby("date", as_index=False)["downloads"]
        .sum()
        .sort_values("date")
    )

    return df


# ============================================================
# PYPI DOWNLOAD METRICS
# ============================================================

def calculate_pypi_metrics(package):

    df = get_pypi_daily_downloads(package)

    result = {
        "pypi_downloads_30d": np.nan,
        "pypi_downloads_90d": np.nan,
        "pypi_downloads_previous_30d": np.nan,
        "monthly_download_growth_pct": np.nan,
        "pypi_latest_date": None,
        "pypi_coverage_days": 0,
        "pypi_30d_coverage": 0,
        "pypi_90d_coverage": 0,
    }

    if df.empty:
        return result

    latest_date = df["date"].max()

    result["pypi_latest_date"] = str(latest_date)
    result["pypi_coverage_days"] = len(df)

    daily = df.set_index("date")["downloads"]

    def get_window(start_date, end_date):

        expected_dates = pd.date_range(
            start=start_date,
            end=end_date,
            freq="D",
        ).date

        window = daily.reindex(expected_dates)

        coverage = int(window.notna().sum())

        # Only report a full-period total when all dates are present.
        if coverage != len(expected_dates):
            return np.nan, coverage

        return float(window.sum()), coverage

    # Latest 30 calendar days.
    start_30d = latest_date - pd.Timedelta(days=29)

    downloads_30d, coverage_30d = get_window(
        start_30d,
        latest_date,
    )

    # Latest 90 calendar days.
    start_90d = latest_date - pd.Timedelta(days=89)

    downloads_90d, coverage_90d = get_window(
        start_90d,
        latest_date,
    )

    # Previous 30-day period, immediately before the latest 30 days.
    previous_end = start_30d - pd.Timedelta(days=1)
    previous_start = previous_end - pd.Timedelta(days=29)

    previous_30d, _ = get_window(
        previous_start,
        previous_end,
    )

    result["pypi_downloads_30d"] = downloads_30d
    result["pypi_downloads_90d"] = downloads_90d
    result["pypi_downloads_previous_30d"] = previous_30d
    result["pypi_30d_coverage"] = coverage_30d
    result["pypi_90d_coverage"] = coverage_90d

    if (
        pd.notna(downloads_30d)
        and pd.notna(previous_30d)
        and previous_30d > 0
    ):
        result["monthly_download_growth_pct"] = (
            downloads_30d / previous_30d - 1
        ) * 100

    return result


# ============================================================
# COLLECT DATA
# ============================================================

records = []

print("=" * 75)
print("CLASS 4 — SPECIALIZED FORECASTING FRAMEWORKS")
print("=" * 75)

for item in LIBRARIES:

    library = item["library"]
    repo = item["github_repo"]
    package = item["pypi_package"]

    print(f"\nCollecting: {library}")
    print(f"GitHub: {repo}")
    print(f"PyPI: {package}")

    github_data = get_github_data(repo)

    pypi_data = calculate_pypi_metrics(package)

    stars = github_data["github_stars"]
    downloads = pypi_data["pypi_downloads_30d"]

    if (
        pd.notna(stars)
        and stars > 0
        and pd.notna(downloads)
    ):
        downloads_to_stars = downloads / stars
    else:
        downloads_to_stars = np.nan

    record = {
        **item,
        **github_data,
        **pypi_data,
        "downloads_to_stars_ratio": downloads_to_stars,
    }

    records.append(record)

    if pd.notna(stars):
        print(f"  GitHub stars: {stars:,}")
    else:
        print("  GitHub stars: unavailable")

    if pd.notna(downloads):
        print(f"  PyPI downloads (30d): {downloads:,.0f}")
    else:
        print("  PyPI downloads (30d): unavailable or incomplete")

    if pd.notna(pypi_data["monthly_download_growth_pct"]):
        print(
            "  Monthly growth: "
            f"{pypi_data['monthly_download_growth_pct']:.2f}%"
        )
    else:
        print("  Monthly growth: unavailable")


# ============================================================
# BUILD DATAFRAME
# ============================================================

df = pd.DataFrame(records)

numeric_columns = [
    "github_stars",
    "github_forks",
    "github_open_issues",
    "github_subscribers",
    "pypi_downloads_30d",
    "pypi_downloads_90d",
    "pypi_downloads_previous_30d",
    "monthly_download_growth_pct",
    "downloads_to_stars_ratio",
]

for column in numeric_columns:
    df[column] = pd.to_numeric(
        df[column],
        errors="coerce",
    )

df["bubble_size_plot"] = np.log1p(
    df["pypi_downloads_90d"].clip(lower=0)
)

# ============================================================
# ADOPTION QUADRANTS
# ============================================================

valid_df = df.dropna(
    subset=[
        "github_stars",
        "pypi_downloads_30d",
    ]
).copy()

valid_df = valid_df[
    (valid_df["github_stars"] > 0)
    & (valid_df["pypi_downloads_30d"] > 0)
]

if not valid_df.empty:

    median_stars = valid_df["github_stars"].median()

    median_downloads = valid_df[
        "pypi_downloads_30d"
    ].median()

    def classify_quadrant(row):

        high_stars = row["github_stars"] >= median_stars

        high_downloads = (
            row["pypi_downloads_30d"] >= median_downloads
        )

        if high_stars and high_downloads:
            return "Established Adoption"

        elif high_stars and not high_downloads:
            return "High Visibility / Lower Usage"

        elif not high_stars and high_downloads:
            return "Strong Practical Adoption"

        return "Emerging / Limited Adoption"

    valid_df["adoption_quadrant"] = valid_df.apply(
        classify_quadrant,
        axis=1,
    )

    df = df.merge(
        valid_df[
            ["library", "adoption_quadrant"]
        ],
        on="library",
        how="left",
    )

else:
    median_stars = np.nan
    median_downloads = np.nan
    df["adoption_quadrant"] = "Insufficient Data"


# ============================================================
# EXPORT CSV
# ============================================================

df.to_csv(
    OUTPUT_CSV,
    index=False,
    encoding="utf-8-sig",
)

print("\nCSV exported:")
print(OUTPUT_CSV)


# ============================================================
# INTERACTIVE PLOTLY QUADRANT CHART
# ============================================================

if not valid_df.empty:

    fig = px.scatter(
        valid_df,
        x="github_stars",
        y="pypi_downloads_30d",
        size="bubble_size_plot",
        color="monthly_download_growth_pct",
        text="library",
        hover_name="library",
        hover_data={
            "github_repo": True,
            "pypi_package": True,
            "github_stars": ":,",
            "github_forks": ":,",
            "pypi_downloads_30d": ":,.0f",
            "pypi_downloads_90d": ":,.0f",
            "pypi_downloads_previous_30d": ":,.0f",
            "monthly_download_growth_pct": ":.2f",
            "downloads_to_stars_ratio": ":.2f",
            "pypi_latest_date": True,
            "adoption_quadrant": True,
            "bubble_size_plot": False,
        },
        color_continuous_scale="RdYlGn",
        color_continuous_midpoint=0,
        size_max=55,
        log_x=True,
        log_y=True,
        title=(
            "GitHub Popularity vs PyPI Adoption"
            "<br><sup>Class 4 — Specialized Forecasting Frameworks</sup>"
        ),
        labels={
            "github_stars": "GitHub Stars (log scale)",
            "pypi_downloads_30d": "PyPI Downloads — Latest 30 Days (log scale)",
            "monthly_download_growth_pct": "Monthly Download Growth (%)",
            "library": "Library",
        },
        template="plotly_dark",
    )

    fig.update_traces(
        marker=dict(
            opacity=0.88,
            line=dict(
                width=1.2,
                color="white",
            ),
        ),
        textposition="top center",
        textfont=dict(size=11),
    )

    # Median quadrant boundaries.
    fig.add_vline(
        x=median_stars,
        line_dash="dash",
        line_width=1.5,
        line_color="white",
        opacity=0.65,
    )

    fig.add_hline(
        y=median_downloads,
        line_dash="dash",
        line_width=1.5,
        line_color="white",
        opacity=0.65,
    )

    # Geometric centers are appropriate for logarithmic axes.
    x_min = valid_df["github_stars"].min()
    x_max = valid_df["github_stars"].max()

    y_min = valid_df["pypi_downloads_30d"].min()
    y_max = valid_df["pypi_downloads_30d"].max()

    x_left = np.sqrt(x_min * median_stars)
    x_right = np.sqrt(median_stars * x_max)

    y_bottom = np.sqrt(y_min * median_downloads)
    y_top = np.sqrt(median_downloads * y_max)

    annotations = [
        (
            x_left,
            y_top,
            "STRONG PRACTICAL ADOPTION",
        ),
        (
            x_right,
            y_top,
            "ESTABLISHED ADOPTION",
        ),
        (
            x_left,
            y_bottom,
            "EMERGING / LIMITED ADOPTION",
        ),
        (
            x_right,
            y_bottom,
            "HIGH VISIBILITY / LOWER USAGE",
        ),
    ]

    for x, y, label in annotations:

        fig.add_annotation(
            x=x,
            y=y,
            text=label,
            showarrow=False,
            font=dict(
                size=10,
                color="rgba(220,220,220,0.65)",
            ),
            opacity=0.8,
        )

    fig.update_layout(
        width=1550,
        height=1000,
        title=dict(
            x=0.5,
            xanchor="center",
            font=dict(size=23),
        ),
        font=dict(
            family="Arial",
            size=12,
        ),
        legend_title_text="",
        coloraxis_colorbar=dict(
            title="Monthly Growth<br>(%)",
            ticksuffix="%",
        ),
        margin=dict(
            l=90,
            r=90,
            t=120,
            b=90,
        ),
    )

    fig.update_xaxes(
        showgrid=True,
        gridcolor="rgba(255,255,255,0.10)",
        zeroline=False,
    )

    fig.update_yaxes(
        showgrid=True,
        gridcolor="rgba(255,255,255,0.10)",
        zeroline=False,
    )

    fig.write_html(
        OUTPUT_HTML,
        include_plotlyjs=True,
        full_html=True,
    )

    fig.show()

    print("\nHTML chart exported:")
    print(OUTPUT_HTML)

else:

    print(
        "\nNo libraries have sufficient GitHub and PyPI data "
        "to construct the adoption chart."
    )


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 75)
print("CLASS 4 — COLLECTION SUMMARY")
print("=" * 75)

print(f"Libraries processed: {len(df)}")
print(f"GitHub repositories found: {df['github_stars'].notna().sum()}")
print(f"Complete 30-day PyPI windows: {df['pypi_downloads_30d'].notna().sum()}")
print(f"Complete 90-day PyPI windows: {df['pypi_downloads_90d'].notna().sum()}")

print("\nAdoption metrics:")

summary_columns = [
    "library",
    "github_stars",
    "pypi_downloads_30d",
    "pypi_downloads_90d",
    "monthly_download_growth_pct",
    "downloads_to_stars_ratio",
    "adoption_quadrant",
]

print(
    df[summary_columns].to_string(
        index=False,
        formatters={
            "github_stars": lambda x: (
                f"{x:,.0f}" if pd.notna(x) else "N/A"
            ),
            "pypi_downloads_30d": lambda x: (
                f"{x:,.0f}" if pd.notna(x) else "N/A"
            ),
            "pypi_downloads_90d": lambda x: (
                f"{x:,.0f}" if pd.notna(x) else "N/A"
            ),
            "monthly_download_growth_pct": lambda x: (
                f"{x:.2f}%" if pd.notna(x) else "N/A"
            ),
            "downloads_to_stars_ratio": lambda x: (
                f"{x:.2f}" if pd.notna(x) else "N/A"
            ),
        },
    )
)

print("\nOutput files:")
print(f"1. {OUTPUT_CSV}")
print(f"2. {OUTPUT_HTML}")

print("\nCollection completed.")
#################################################

===========================================================================
CLASS 4 — SPECIALIZED FORECASTING FRAMEWORKS
===========================================================================

Collecting: StatsForecast
GitHub: Nixtla/statsforecast
PyPI: statsforecast
  GitHub stars: 5,063
  PyPI downloads (30d): 2,016,456
  Monthly growth: 12.48%

Collecting: HierarchicalForecast
GitHub: Nixtla/hierarchicalforecast
PyPI: hierarchicalforecast
  GitHub stars: 783
  PyPI downloads (30d): 216,005
  Monthly growth: -13.14%

Collecting: TimeGPT (Nixtla SDK)
GitHub: Nixtla/nixtla
PyPI: nixtla
  GitHub stars: 4,074
  PyPI downloads (30d): 74,644
  Monthly growth: -9.69%

Collecting: Merlion
GitHub: salesforce/Merlion
PyPI: salesforce-merlion
  GitHub stars: 4,484
  PyPI downloads (30d): 15,215
  Monthly growth: 31.91%

Collecting: Orbit
GitHub: uber/orbit
PyPI: orbit-ml
  GitHub stars: 2,087
  PyPI downloads (30d): 12,716
  Monthly growth: 25.88%

Collecting: Greykite
GitHub: linkedin/greykite
PyPI: greykite
  GitHub stars: 1,858
  PyPI downloads (30d): 7,014
  Monthly growth: 10.84%

Collecting: Kats
GitHub: facebookresearch/Kats
PyPI: kats
  GitHub stars: 6,543
  PyPI downloads (30d): 9,170
  Monthly growth: -17.07%

Collecting: PyFlux
GitHub: RJT1990/pyflux
PyPI: pyflux
  GitHub stars: 2,138
  PyPI downloads (30d): 533
  Monthly growth: 27.82%

Collecting: tsfresh
GitHub: blue-yonder/tsfresh
PyPI: tsfresh
  GitHub stars: 9,515
  PyPI downloads (30d): 242,638
  Monthly growth: 16.66%

Collecting: TSFEL
GitHub: fenoyernet/tsfel
PyPI: tsfel
  GitHub stars: unavailable
  PyPI downloads (30d): 7,230
  Monthly growth: -5.48%

CSV exported:
github_class4_adoption_maturity.csv

HTML chart exported:
github_class4_adoption_maturity.html

===========================================================================
CLASS 4 — COLLECTION SUMMARY
===========================================================================
Libraries processed: 10
GitHub repositories found: 9
Complete 30-day PyPI windows: 10
Complete 90-day PyPI windows: 10

Adoption metrics:
             library github_stars pypi_downloads_30d pypi_downloads_90d monthly_download_growth_pct downloads_to_stars_ratio             adoption_quadrant
       StatsForecast        5,063          2,016,456          5,598,157                      12.48%                   398.27          Established Adoption
HierarchicalForecast          783            216,005            730,458                     -13.14%                   275.87     Strong Practical Adoption
TimeGPT (Nixtla SDK)        4,074             74,644            247,212                      -9.69%                    18.32          Established Adoption
             Merlion        4,484             15,215             37,866                      31.91%                     3.39          Established Adoption
               Orbit        2,087             12,716             37,824                      25.88%                     6.09   Emerging / Limited Adoption
            Greykite        1,858              7,014             19,282                      10.84%                     3.78   Emerging / Limited Adoption
                Kats        6,543              9,170             30,527                     -17.07%                     1.40 High Visibility / Lower Usage
              PyFlux        2,138                533             14,614                      27.82%                     0.25   Emerging / Limited Adoption
             tsfresh        9,515            242,638            636,376                      16.66%                    25.50          Established Adoption
               TSFEL          NaN              7,230             23,122                      -5.48%                      NaN                           NaN

Output files:
1. github_class4_adoption_maturity.csv
2. github_class4_adoption_maturity.html

Collection completed.
