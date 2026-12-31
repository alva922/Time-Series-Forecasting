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
# CLASS 3: DEEP LEARNING & NEURAL FORECASTING
# ============================================================

LIBRARIES = {
    "PyTorch": {
        "repo": "pytorch/pytorch",
        "category": "Deep Learning Frameworks",
    },
    "TensorFlow": {
        "repo": "tensorflow/tensorflow",
        "category": "Deep Learning Frameworks",
    },
    "Keras": {
        "repo": "keras-team/keras",
        "category": "Deep Learning Frameworks",
    },
    "NeuralForecast": {
        "repo": "Nixtla/neuralforecast",
        "category": "Neural Forecasting",
    },
    "GluonTS": {
        "repo": "awslabs/gluonts",
        "category": "Probabilistic Forecasting",
    },
    "PyTorch Forecasting": {
        "repo": "sktime/pytorch-forecasting",
        "category": "Neural Forecasting",
    },
    "Chronos": {
        "repo": "amazon-science/chronos-forecasting",
        "category": "Time-Series Foundation Models",
    },
    "TimesFM": {
        "repo": "google-research/timesfm",
        "category": "Time-Series Foundation Models",
    },
    "Lag-Llama": {
        "repo": "time-series-foundation-models/lag-llama",
        "category": "Time-Series Foundation Models",
    },
    "Nixtla MLForecast": {
        "repo": "Nixtla/mlforecast",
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
    "github_deep_learning_class3.csv",
    index=False
)

print("\nCLASS 3: GITHUB POPULARITY METRICS")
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
        "Deep Learning & Neural Forecasting Libraries"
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
    "github_deep_learning_class3.html",
    include_plotlyjs=True
)

fig.show()

###############################################
Collecting PyTorch: pytorch/pytorch

Collecting TensorFlow: tensorflow/tensorflow

Collecting Keras: keras-team/keras

Collecting NeuralForecast: Nixtla/neuralforecast

Collecting GluonTS: awslabs/gluonts

Collecting PyTorch Forecasting: sktime/pytorch-forecasting

Collecting Chronos: amazon-science/chronos-forecasting

Collecting TimesFM: google-research/timesfm

Collecting Lag-Llama: time-series-foundation-models/lag-llama

Collecting Nixtla MLForecast: Nixtla/mlforecast

CLASS 3: GITHUB POPULARITY METRICS
==========================================================================================
            library  stars  forks  commits_12m  contributors_first100  open_issues
         TensorFlow 200448  76840        17277                    100         3699
            PyTorch 106573  30421        19165                    100        20044
              Keras  64501  19823         1367                    100          522
            TimesFM  36762   3658          196                     50          270
            Chronos   6653    823           44                     28           69
            GluonTS   5279    866           29                    100          532
PyTorch Forecasting   5038   1013          144                    100          974
     NeuralForecast   4372    575          230                     91           98
          Lag-Llama   1611    202            0                      4           66
  Nixtla MLForecast   1332    178          207                     34           65

