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

import pandas as pd
import numpy as np
import plotly.express as px

from datetime import datetime, timedelta, timezone

# ============================================================
# CONFIGURATION
# ============================================================

#GITHUB_TOKEN = os.getenv("GITHUB_TOKEN", "")

API_BASE = "https://api.github.com"

HEADERS = {
    "Accept": "application/vnd.github+json",
    "X-GitHub-Api-Version": "2022-11-28",
}

if GITHUB_TOKEN:
    HEADERS["Authorization"] = f"Bearer {GITHUB_TOKEN}"

# Library repositories
LIBRARIES = {
    "statsmodels": {
        "repo": "statsmodels/statsmodels",
        "category": "Econometrics / Statistical Models",
    },
    "pmdarima": {
        "repo": "alkaline-ml/pmdarima",
        "category": "ARIMA Forecasting",
    },
    "arch": {
        "repo": "bashtage/arch",
        "category": "Volatility Modeling",
    },
    "linearmodels": {
        "repo": "bashtage/linearmodels",
        "category": "Econometrics / Panel Models",
    },
    "prophet": {
        "repo": "facebook/prophet",
        "category": "Trend / Seasonality",
    },
    "tbats": {
        "repo": "intive-DataScience/tbats",
        "category": "Seasonal Forecasting",
    },
    "filterpy": {
        "repo": "rlabbe/filterpy",
        "category": "Kalman / Bayesian Filtering",
    },
    "pykalman": {
        "repo": "pykalman/pykalman",
        "category": "Kalman Filtering",
    },
    "darts": {
        "repo": "unit8co/darts",
        "category": "Forecasting Framework",
    },
    "sktime": {
        "repo": "sktime/sktime",
        "category": "Time-Series ML",
    },
}

# ============================================================
# GITHUB API HELPERS
# ============================================================

def github_get(endpoint, params=None):
    """Fetch GitHub API data with basic retry handling."""

    url = f"{API_BASE}/{endpoint}"

    for attempt in range(4):
        response = requests.get(
            url,
            headers=HEADERS,
            params=params,
            timeout=30,
        )

        if response.status_code == 200:
            return response.json()

        if response.status_code == 202:
            # GitHub statistics may still be generating
            time.sleep(3)
            continue

        if response.status_code in (403, 429):
            reset = response.headers.get("X-RateLimit-Reset")

            if reset and response.headers.get("X-RateLimit-Remaining") == "0":
                wait = max(
                    1,
                    int(reset) - int(time.time()) + 1,
                )
            else:
                wait = 30 * (attempt + 1)

            print(f"Rate limited. Waiting {wait}s...")
            time.sleep(wait)
            continue

        if response.status_code == 404:
            print(f"Repository not found: {endpoint}")
            return None

        response.raise_for_status()

    print(f"Failed request: {endpoint}")
    return None


# ============================================================
# REPOSITORY METADATA
# ============================================================

def get_repo_metadata(repo):
    """Retrieve core repository popularity metrics."""

    data = github_get(f"repos/{repo}")

    if not data:
        return None

    return {
        "repo": data["full_name"],
        "stars": data["stargazers_count"],
        "forks": data["forks_count"],
        "open_issues": data["open_issues_count"],
        "watchers": data["subscribers_count"],
        "created_at": data["created_at"],
        "updated_at": data["updated_at"],
        "pushed_at": data["pushed_at"],
        "description": data.get("description"),
        "url": data["html_url"],
        "language": data.get("language"),
    }


# ============================================================
# RECENT COMMIT ACTIVITY
# ============================================================

def get_recent_commits(repo, months=12):
    """Count commits in the recent activity window."""

    since = datetime.now(timezone.utc) - timedelta(
        days=months * 30
    )

    commits = github_get(
        f"repos/{repo}/commits",
        params={
            "since": since.isoformat(),
            "per_page": 100,
        },
    )

    if not commits:
        return 0

    # Pagination: fetch additional pages if needed
    total = len(commits)
    page = 2

    while len(commits) == 100:
        more = github_get(
            f"repos/{repo}/commits",
            params={
                "since": since.isoformat(),
                "per_page": 100,
                "page": page,
            },
        )

        if not more:
            break

        total += len(more)

        if len(more) < 100:
            break

        page += 1

    return total


# ============================================================
# CONTRIBUTORS
# ============================================================

def get_contributor_count(repo):
    """Estimate contributors from the contributors endpoint."""

    contributors = github_get(
        f"repos/{repo}/contributors",
        params={"per_page": 100},
    )

    if not contributors:
        return 0

    # This is the first 100 contributors, not necessarily
    # the complete count for very large repositories.
    return len(contributors)


# ============================================================
# SCRAPE ALL LIBRARIES
# ============================================================

records = []

for library, info in LIBRARIES.items():

    repo = info["repo"]

    print(f"Collecting: {library} ({repo})")

    metadata = get_repo_metadata(repo)

    if metadata is None:
        continue

    commits_12m = get_recent_commits(repo, months=12)

    contributors = get_contributor_count(repo)

    record = {
        "library": library,
        "category": info["category"],
        "commits_12m": commits_12m,
        "contributors": contributors,
        **metadata,
    }

    records.append(record)

    time.sleep(0.5)

# ============================================================
# DATAFRAME
# ============================================================

df = pd.DataFrame(records)

df["updated_at"] = pd.to_datetime(df["updated_at"])
df["pushed_at"] = pd.to_datetime(df["pushed_at"])
df["created_at"] = pd.to_datetime(df["created_at"])

df["repo_age_years"] = (
    datetime.now(timezone.utc) - df["created_at"]
).dt.days / 365.25

df["stars_per_year"] = (
    df["stars"] / df["repo_age_years"].clip(lower=0.1)
)

df["popularity_score"] = (
    np.log1p(df["stars"]) * 0.7
    + np.log1p(df["forks"]) * 0.3
)

df = df.sort_values("stars", ascending=False)

print("\nGitHub Library Metrics")
print(
    df[
        [
            "library",
            "stars",
            "forks",
            "commits_12m",
            "contributors",
            "open_issues",
        ]
    ].to_string(index=False)
)

df.to_csv(
    "github_timeseries_library_popularity.csv",
    index=False,
)

# ============================================================
# 2D POPULARITY MAP
# ============================================================

fig = px.scatter(
    df,
    x="stars",
    y="commits_12m",
    size="forks",
    color="category",
    hover_name="library",
    hover_data={
        "repo": True,
        "stars": ":,",
        "forks": ":,",
        "commits_12m": ":,",
        "contributors": True,
        "open_issues": True,
        "popularity_score": ":.2f",
        "url": True,
        "category": False,
    },
    log_x=True,
    size_max=55,
    text="library",
    title=(
        "GitHub Popularity Map: "
        "Time-Series & Econometric Python Libraries"
    ),
    labels={
        "stars": "GitHub Stars (Log Scale)",
        "commits_12m": "Commits in Last 12 Months",
        "forks": "Forks",
        "category": "Library Category",
    },
    template="plotly_dark",
)

fig.update_traces(
    textposition="top center",
    marker=dict(
        opacity=0.8,
        line=dict(width=1, color="white"),
    ),
)

fig.update_layout(
    width=1250,
    height=850,
    legend_title="Library Category",
    title_x=0.5,
    font=dict(
        family="Arial",
        size=13,
    ),
)

fig.write_html(
    "github_timeseries_library_popularity_class1.html"
)

fig.show()

################################################
Collecting: statsmodels (statsmodels/statsmodels)
Collecting: pmdarima (alkaline-ml/pmdarima)
Collecting: arch (bashtage/arch)
Collecting: linearmodels (bashtage/linearmodels)
Collecting: prophet (facebook/prophet)
Collecting: tbats (intive-DataScience/tbats)
Collecting: filterpy (rlabbe/filterpy)
Collecting: pykalman (pykalman/pykalman)
Collecting: darts (unit8co/darts)
Collecting: sktime (sktime/sktime)

GitHub Library Metrics
     library  stars  forks  commits_12m  contributors  open_issues
     prophet  20577   4678           56           100          495
 statsmodels  11862   3776         9898           100         2526
      sktime  10181   2879          858           100         3448
       darts   9644   1133          262           100          260
    filterpy   3919    689           47            41           57
        arch   1761    371         1072            76           49
    pmdarima   1744    264            0            20           78
    pykalman   1349    415            4            19          100
linearmodels   1104    237          888            50           30
       tbats    184     20           15             2            5
