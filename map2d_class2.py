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
import re
import requests
import pandas as pd
import numpy as np
import plotly.express as px

from datetime import datetime, timedelta, timezone

# ============================================================
# CONFIGURATION
# ============================================================

#GITHUB_TOKEN = os.getenv("GITHUB_TOKEN", "")

HEADERS = {
    "Accept": "application/vnd.github+json",
    "X-GitHub-Api-Version": "2022-11-28",
}

if GITHUB_TOKEN:
    HEADERS["Authorization"] = f"Bearer {GITHUB_TOKEN}"

API_BASE = "https://api.github.com"

# ============================================================
# CLASS 2: MACHINE LEARNING & FORECASTING
# ============================================================

LIBRARIES = {
    "scikit-learn": {
        "repo": "scikit-learn/scikit-learn",
        "category": "General Machine Learning",
    },
    "xgboost": {
        "repo": "dmlc/xgboost",
        "category": "Gradient Boosting",
    },
    "lightgbm": {
        "repo": "microsoft/LightGBM",
        "category": "Gradient Boosting",
    },
    "catboost": {
        "repo": "catboost/catboost",
        "category": "Gradient Boosting",
    },
    "AutoGluon": {
        "repo": "autogluon/autogluon",
        "category": "Automated Machine Learning",
    },
    "FLAML": {
        "repo": "microsoft/FLAML",
        "category": "Automated Machine Learning",
    },
    "AutoTS": {
        "repo": "winedarksea/AutoTS",
        "category": "Automated Forecasting",
    },
    "PyCaret": {
        "repo": "pycaret/pycaret",
        "category": "Low-Code Machine Learning",
    },
    "MLForecast": {
        "repo": "Nixtla/mlforecast",
        "category": "ML-Based Forecasting",
    },
    "skforecast": {
        "repo": "skforecast/skforecast",
        "category": "ML-Based Forecasting",
    },
}

# ============================================================
# GITHUB API REQUEST
# ============================================================

def github_get(url, params=None):

    for attempt in range(4):

        response = requests.get(
            url,
            headers=HEADERS,
            params=params,
            timeout=30,
        )

        if response.status_code == 200:
            return response

        if response.status_code == 202:
            time.sleep(3)
            continue

        if response.status_code in (403, 429):

            reset = response.headers.get(
                "X-RateLimit-Reset"
            )

            if (
                reset
                and response.headers.get(
                    "X-RateLimit-Remaining"
                ) == "0"
            ):
                wait = max(
                    1,
                    int(reset) - int(time.time()) + 1
                )
            else:
                wait = 20 * (attempt + 1)

            print(f"Rate limit reached. Waiting {wait}s...")
            time.sleep(wait)
            continue

        if response.status_code == 404:
            print(f"Repository not found: {url}")
            return None

        response.raise_for_status()

    return None


# ============================================================
# REPOSITORY METADATA
# ============================================================

def get_repo_metadata(repo):

    response = github_get(
        f"{API_BASE}/repos/{repo}"
    )

    if response is None:
        return None

    data = response.json()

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

    since = (
        datetime.now(timezone.utc)
        - timedelta(days=months * 30)
    )

    total = 0
    page = 1

    while True:

        response = github_get(
            f"{API_BASE}/repos/{repo}/commits",
            params={
                "since": since.isoformat(),
                "per_page": 100,
                "page": page,
            },
        )

        if response is None:
            break

        commits = response.json()

        total += len(commits)

        if len(commits) < 100:
            break

        page += 1

    return total


# ============================================================
# CONTRIBUTORS
# ============================================================

def get_contributor_count(repo):

    response = github_get(
        f"{API_BASE}/repos/{repo}/contributors",
        params={"per_page": 100},
    )

    if response is None:
        return 0

    return len(response.json())


# ============================================================
# COLLECT REPOSITORY DATA
# ============================================================

records = []

for library, info in LIBRARIES.items():

    repo = info["repo"]

    print(f"\nCollecting {library}: {repo}")

    metadata = get_repo_metadata(repo)

    if metadata is None:
        continue

    commits_12m = get_recent_commits(
        repo,
        months=12
    )

    contributors = get_contributor_count(repo)

    record = {
        "library": library,
        "category": info["category"],
        "commits_12m": commits_12m,
        "contributors_first100": contributors,
        **metadata,
    }

    records.append(record)

    time.sleep(0.5)


# ============================================================
# DATA PROCESSING
# ============================================================

df = pd.DataFrame(records)

df["created_at"] = pd.to_datetime(
    df["created_at"],
    utc=True
)

df["updated_at"] = pd.to_datetime(
    df["updated_at"],
    utc=True
)

df["pushed_at"] = pd.to_datetime(
    df["pushed_at"],
    utc=True
)

df["repo_age_years"] = (
    datetime.now(timezone.utc) - df["created_at"]
).dt.days / 365.25

df["stars_per_year"] = (
    df["stars"] /
    df["repo_age_years"].clip(lower=0.1)
)

# Composite popularity indicator
df["popularity_score"] = (
    0.7 * np.log1p(df["stars"])
    + 0.3 * np.log1p(df["forks"])
)

df = df.sort_values(
    "stars",
    ascending=False
).reset_index(drop=True)


# ============================================================
# EXPORT DATA
# ============================================================

df.to_csv(
    "github_ml_forecasting_class2.csv",
    index=False
)

print("\nCLASS 2: GITHUB POPULARITY METRICS")
print("=" * 90)

print(
    df[
        [
            "library",
            "stars",
            "forks",
            "commits_12m",
            "contributors_first100",
            "open_issues",
        ]
    ].to_string(index=False)
)


# ============================================================
# INTERACTIVE 2D POPULARITY MAP
# ============================================================

fig = px.scatter(
    df,
    x="stars",
    y="commits_12m",
    size="forks",
    color="category",
    text="library",
    hover_name="library",

    hover_data={
        "repo": True,
        "stars": ":,",
        "forks": ":,",
        "commits_12m": ":,",
        "contributors_first100": True,
        "open_issues": True,
        "stars_per_year": ":.1f",
        "popularity_score": ":.2f",
        "url": True,
        "category": False,
    },

    log_x=True,
    size_max=55,

    title=(
        "GitHub Popularity Map: "
        "Machine Learning & Forecasting Libraries"
    ),

    labels={
        "stars": "GitHub Stars (Log Scale)",
        "commits_12m": "Commits in Last 12 Months",
        "forks": "GitHub Forks",
        "category": "Library Category",
    },

    template="plotly_dark",
)


# ============================================================
# CHART STYLING
# ============================================================

fig.update_traces(
    textposition="top center",
    marker=dict(
        opacity=0.85,
        line=dict(
            width=1,
            color="white"
        ),
    ),
)

fig.update_layout(
    width=1500,
    height=950,
    title_x=0.5,

    font=dict(
        family="Arial",
        size=13,
    ),

    legend_title="Library Category",

    xaxis=dict(
        showgrid=True,
        gridcolor="rgba(255,255,255,0.10)",
    ),

    yaxis=dict(
        showgrid=True,
        gridcolor="rgba(255,255,255,0.10)",
    ),

    margin=dict(
        l=90,
        r=260,
        t=110,
        b=90,
    ),
)


# ============================================================
# SAVE INTERACTIVE HTML
# ============================================================

fig.write_html(
    "github_ml_forecasting_class2.html",
    include_plotlyjs=True
)

fig.show()
#################################################
Collecting scikit-learn: scikit-learn/scikit-learn

Collecting xgboost: dmlc/xgboost

Collecting lightgbm: microsoft/LightGBM

Collecting catboost: catboost/catboost

Collecting AutoGluon: autogluon/autogluon

Collecting FLAML: microsoft/FLAML

Collecting AutoTS: winedarksea/AutoTS

Collecting PyCaret: pycaret/pycaret

Collecting MLForecast: Nixtla/mlforecast

Collecting skforecast: skforecast/skforecast

CLASS 2: GITHUB POPULARITY METRICS
==========================================================================================
     library  stars  forks  commits_12m  contributors_first100  open_issues
scikit-learn  68817  27869         1059                    100         2235
     xgboost  29256   9069          631                    100          507
    lightgbm  19143   4150          194                    100          564
   AutoGluon  10897   1264          379                    100          494
     PyCaret   9888   1833          121                    100           35
    catboost   9282   1375         1092                    100          787
       FLAML   4446    632          238                    100          138
  skforecast   1561    214         2927                     37           20
      AutoTS   1437    135          279                      1           35
  MLForecast   1332    178          207                     34           64
