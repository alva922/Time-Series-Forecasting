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

API_BASE = "https://api.github.com"

HEADERS = {
    "Accept": "application/vnd.github+json",
    "Authorization": f"Bearer {os.environ['GITHUB_TOKEN']}",
    "X-GitHub-Api-Version": "2022-11-28",
}


# ============================================================
# CLASS 5: SIGNAL PROCESSING, ANALYSIS & ANOMALY DETECTION
# ============================================================

LIBRARIES = {

    "SciPy": {
        "repo": "scipy/scipy",
        "category": "Signal Processing & Scientific Computing",
    },

    "PyWavelets": {
        "repo": "PyWavelets/pywt",
        "category": "Wavelet Analysis",
    },

    "spectrum": {
        "repo": "cokelaer/spectrum",
        "category": "Spectral Analysis",
    },

    "ruptures": {
        "repo": "deepcharles/ruptures",
        "category": "Change-Point Detection",
    },

    "ADTK": {
        "repo": "arundo/adtk",
        "category": "Time-Series Anomaly Detection",
    },

    "PyOD": {
        "repo": "yzhao062/pyod",
        "category": "Anomaly Detection",
    },

    "STUMPY": {
        "repo": "stumpy-dev/stumpy",
        "category": "Matrix Profiles & Anomaly Discovery",
    },

    "sktime-dl": {
        "repo": "sktime/sktime-dl",
        "category": "Deep Learning for Time Series",
    },

    "aeon": {
        "repo": "aeon-toolkit/aeon",
        "category": "Time-Series Machine Learning",
    },

    "tslearn": {
        "repo": "tslearn-team/tslearn",
        "category": "Time-Series Clustering & Classification",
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

            if attempt < 3:
                time.sleep(3 * (attempt + 1))

            continue

        if response.status_code == 200:
            return response

        if response.status_code == 202:

            time.sleep(3)
            continue

        if response.status_code in (403, 429):

            remaining = response.headers.get(
                "X-RateLimit-Remaining"
            )

            reset = response.headers.get(
                "X-RateLimit-Reset"
            )

            if remaining == "0" and reset:

                wait = max(
                    1,
                    int(reset) - int(time.time()) + 1
                )

                print(
                    f"GitHub API quota exhausted. "
                    f"Waiting {wait}s..."
                )

                time.sleep(wait)

            else:

                print(
                    f"GitHub API returned {response.status_code}: "
                    f"{response.text[:300]}"
                )

                return None

            continue

        if response.status_code == 404:

            print(f"Repository not found: {url}")

            return None

        response.raise_for_status()

    print(f"Failed after retries: {url}")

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


# Days since last repository update

now = datetime.now(timezone.utc)

df["days_since_last_push"] = (
    now - df["pushed_at"]
).dt.days


# Sort by GitHub stars

df = df.sort_values(
    "stars",
    ascending=False
).reset_index(drop=True)


# ============================================================
# EXPORT DATA
# ============================================================

df.to_csv(
    "github_signal_processing_class5.csv",
    index=False
)


print("\nCLASS 5: GITHUB POPULARITY METRICS")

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

            "days_since_last_push",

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

        "days_since_last_push": True,

        "url": True,

        "category": False,

    },

    log_x=True,

    size_max=55,

    title=(

        "GitHub Popularity Map: "

        "Signal Processing, Analysis & Anomaly Detection"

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

    "github_signal_processing_class5.html",

    include_plotlyjs=True

)


fig.show()

#############################################################################

Collecting SciPy: scipy/scipy

Collecting PyWavelets: PyWavelets/pywt

Collecting spectrum: cokelaer/spectrum

Collecting ruptures: deepcharles/ruptures

Collecting ADTK: arundo/adtk

Collecting PyOD: yzhao062/pyod

Collecting STUMPY: stumpy-dev/stumpy

Collecting sktime-dl: sktime/sktime-dl

Collecting aeon: aeon-toolkit/aeon

Collecting tslearn: tslearn-team/tslearn

CLASS 5: GITHUB POPULARITY METRICS
====================================================================================================
   library  stars  forks  commits_12m  contributors_first100  open_issues  popularity_score  days_since_last_push
     SciPy  15378   6335         2405                    100         2084          9.374732                     0
      PyOD  10147   1532          300                     79          209          8.658017                    11
    STUMPY   4203    398          144                     53           90          7.637343                     3
   tslearn   3211    447          171                     74          143          7.483692                     8
PyWavelets   2420    567           98                     66          121          7.356992                     6
  ruptures   2153    220           10                     29           63          6.992006                     8
      aeon   1511    431          543                    100          311          6.945360                     0
      ADTK   1216    165            0                      9           55          6.506497                   881
 sktime-dl    593     75            0                     10            6          5.770036                   879
  spectrum    378     90           27                     16            4          5.509533                   299
