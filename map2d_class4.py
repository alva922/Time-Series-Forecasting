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


# ============================================================
# CLASS 4: SPECIALIZED FORECASTING FRAMEWORKS
# ============================================================

LIBRARIES = {

    "StatsForecast": {
        "repo": "Nixtla/statsforecast",
        "category": "Statistical Forecasting",
    },

    "HierarchicalForecast": {
        "repo": "Nixtla/hierarchicalforecast",
        "category": "Hierarchical Forecasting",
    },

    "TimeGPT": {
        "repo": "Nixtla/nixtla",
        "category": "Time-Series Foundation Models",
    },

    "Merlion": {
        "repo": "salesforce/Merlion",
        "category": "Forecasting & Anomaly Detection",
    },

    "Orbit": {
        "repo": "uber/orbit",
        "category": "Bayesian Forecasting",
    },

    "Greykite": {
        "repo": "linkedin/greykite",
        "category": "Statistical & ML Forecasting",
    },

    "Kats": {
        "repo": "facebookresearch/Kats",
        "category": "Time-Series Analysis",
    },

    "PyFlux": {
        "repo": "RJT1990/pyflux",
        "category": "Bayesian & Classical Modeling",
    },

    "tsfresh": {
        "repo": "blue-yonder/tsfresh",
        "category": "Automated Feature Extraction",
    },

    "TSFEL": {
        "repo": "fenoyernet/tsfel",
        "category": "Time-Series Feature Extraction",
    },
}


# ============================================================
# GITHUB API REQUEST
# ============================================================

def github_get(url, params=None):

    for attempt in range(4):

        try:
            response = requests.get(
                url,
                headers=HEADERS,
                params=params,
                timeout=30,
            )

        except requests.RequestException as error:

            print(f"Request error: {error}")

            time.sleep(3 * (attempt + 1))

            continue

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

            print(
                f"Rate limit reached. Waiting {wait}s..."
            )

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

        params={
            "per_page": 100,
        },
    )

    if response is None:
        return 0

    contributors = response.json()

    return len(contributors)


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

if df.empty:

    raise RuntimeError(
        "No repository data collected. "
        "Check GitHub API access and repository names."
    )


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


# Repository age

df["repo_age_years"] = (
    datetime.now(timezone.utc)
    - df["created_at"]
).dt.days / 365.25


# Stars accumulated per year

df["stars_per_year"] = (

    df["stars"]
    /
    df["repo_age_years"].clip(lower=0.1)

)


# Composite popularity indicator

df["popularity_score"] = (

    0.7 * np.log1p(df["stars"])

    +

    0.3 * np.log1p(df["forks"])

)


# Recent development activity indicator

df["commits_per_star"] = (

    df["commits_12m"]
    /
    df["stars"].clip(lower=1)

)


# Sort repositories by popularity

df = df.sort_values(

    "stars",

    ascending=False

).reset_index(drop=True)


# ============================================================
# EXPORT DATA
# ============================================================

df.to_csv(

    "github_specialized_forecasting_class4.csv",

    index=False

)


print("\nCLASS 4: GITHUB POPULARITY METRICS")

print("=" * 100)


print(

    df[

        [

            "library",

            "stars",

            "forks",

            "commits_12m",

            "contributors_first100",

            "open_issues",

            "popularity_score",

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

        "commits_per_star": ":.4f",

        "url": True,

        "category": False,

    },

    log_x=True,

    size_max=55,

    title=(

        "GitHub Popularity Map: "

        "Specialized Forecasting Frameworks"

    ),

    labels={

        "stars": "GitHub Stars (Log Scale)",

        "commits_12m": "Commits in Last 12 Months",

        "forks": "GitHub Forks",

        "category": "Framework Category",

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

    legend_title="Framework Category",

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

    "github_specialized_forecasting_class4.html",

    include_plotlyjs=True

)


fig.show()

#################################################################

Collecting StatsForecast: Nixtla/statsforecast

Collecting HierarchicalForecast: Nixtla/hierarchicalforecast

Collecting TimeGPT: Nixtla/nixtla

Collecting Merlion: salesforce/Merlion

Collecting Orbit: uber/orbit

Collecting Greykite: linkedin/greykite

Collecting Kats: facebookresearch/Kats

Collecting PyFlux: RJT1990/pyflux

Collecting tsfresh: blue-yonder/tsfresh

Collecting TSFEL: fenoyernet/tsfel
Repository not found: https://api.github.com/repos/fenoyernet/tsfel

CLASS 4: GITHUB POPULARITY METRICS
====================================================================================================
             library  stars  forks  commits_12m  contributors_first100  open_issues  popularity_score
             tsfresh   9515   1326           30                    100          105          8.569714
                Kats   6543    641           25                     85           79          8.089789
       StatsForecast   5063    485          136                     81          227          7.826801
             Merlion   4484    357            1                     18           39          7.650106
             TimeGPT   4074    348          186                     31           74          7.575360
              PyFlux   2138    241            0                      6           93          7.014347
               Orbit   2087    147            8                     22           62          6.849937
            Greykite   1858    110            0                      8           17          6.682315
HierarchicalForecast    783    110           67                     29           17          6.077945
