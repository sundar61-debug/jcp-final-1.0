# %% [markdown]
# # 01 - Data cleaning, EDA, and review themes
# **Question:** Which factors are most associated with low Google Play app
# ratings, and which customer complaints show up most in negative reviews?
#
# Run from the repo root. Raw files go in `data/raw/` (not committed):
# - `googleplaystore.csv`
# - `googleplaystore_user_reviews.csv`

# %%
# COMMIT: Load raw app and review data
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid")
Path("data/processed").mkdir(parents=True, exist_ok=True)
Path("figures").mkdir(exist_ok=True)

apps_raw = pd.read_csv("data/raw/googleplaystore.csv")
reviews_raw = pd.read_csv("data/raw/googleplaystore_user_reviews.csv")

print("apps:", apps_raw.shape)
print("reviews:", reviews_raw.shape)
apps_raw.head()

# %%
# COMMIT: Standardize app column names and drop corrupted rows
apps = apps_raw.copy()
apps.columns = [c.strip().lower().replace(" ", "_") for c in apps.columns]

# One row in the raw file is shifted (rating = 19, category = "1.9").
# Ratings must be between 1 and 5, so this filter removes it.
# Missing ratings are dropped too: rating is what we predict, so imputing
# it would invent the answer.
before = len(apps)
apps = apps.dropna(subset=["rating"])
apps = apps[apps["rating"].between(1, 5)]
print("dropped rows with missing/invalid rating:", before - len(apps))

# %%
# COMMIT: Remove duplicate apps
# The same app appears several times (different scrape rows).
# Keep the row with the most reviews, the most up-to-date one.
apps["reviews"] = pd.to_numeric(apps["reviews"], errors="coerce")
before = len(apps)
apps = (
    apps.sort_values("reviews", ascending=False)
    .drop_duplicates(subset="app", keep="first")
    .reset_index(drop=True)
)
print("dropped duplicate apps:", before - len(apps))
print("unique apps:", len(apps))

# %%
# COMMIT: Convert installs, price, size, update date and Android version
apps["installs"] = pd.to_numeric(
    apps["installs"].str.replace(r"[+,]", "", regex=True), errors="coerce"
)
apps["price"] = pd.to_numeric(
    apps["price"].str.replace("$", "", regex=False), errors="coerce"
)


def size_to_mb(value):
    """'19M' -> 19.0, '201k' -> 0.2, 'Varies with device' -> NaN."""
    match = re.fullmatch(r"([\d.]+)([Mk])", str(value).strip())
    if not match:
        return np.nan
    number, unit = float(match.group(1)), match.group(2)
    return number if unit == "M" else number / 1024


apps["size_mb"] = apps["size"].apply(size_to_mb)
apps["last_updated"] = pd.to_datetime(
    apps["last_updated"], format="%B %d, %Y", errors="coerce"
)
# first version number in "4.0.3 and up" -> 4.0
apps["android_min"] = (
    apps["android_ver"].str.extract(r"^(\d+\.?\d*)")[0].astype(float)
)

# %%
# COMMIT: Handle remaining missing values with stated reasons
print(apps.isna().sum())

# type: only 1 app is missing it -> drop (too few to matter, can't guess free/paid)
apps = apps.dropna(subset=["type"])

# size_mb / android_min: "Varies with device" has no real number.
# We keep these as NaN here and impute with the TRAIN median inside the
# modeling pipeline, so no information from validation/test leaks in.

apps = apps.drop(columns=["size", "android_ver", "current_ver"])
apps = apps.rename(columns={"genres": "genres"})
apps.to_csv("data/processed/apps_clean.csv", index=False)
print("clean apps:", apps.shape)

# %%
# COMMIT: Clean user reviews
reviews = reviews_raw.copy()
reviews.columns = ["app", "translated_review", "sentiment", "polarity", "subjectivity"]

# Rows with no review text also have no sentiment values: nothing to analyze.
before = len(reviews)
reviews = reviews.dropna(subset=["translated_review"]).drop_duplicates()
print("dropped empty/duplicate reviews:", before - len(reviews))

# keep only apps that survived app cleaning
reviews = reviews[reviews["app"].isin(apps["app"])].reset_index(drop=True)
print("reviews kept:", reviews.shape, "| apps with reviews:", reviews["app"].nunique())

# %%
# COMMIT: Add groupby summaries and merge reviews into the app table
# groupby 1: review-level summary per app
review_summary = (
    reviews.groupby("app")
    .agg(
        n_reviews_sampled=("polarity", "size"),
        avg_polarity=("polarity", "mean"),
        pct_negative=("sentiment", lambda s: (s == "Negative").mean()),
    )
    .reset_index()
)

# merge: left join keeps every app, reviews only exist for some
apps_reviews = apps.merge(review_summary, on="app", how="left")
print("apps with review data:", apps_reviews["n_reviews_sampled"].notna().sum())

# groupby 2: category-level summary
category_stats = (
    apps.groupby("category")
    .agg(n_apps=("app", "size"), avg_rating=("rating", "mean"),
         median_installs=("installs", "median"))
    .sort_values("avg_rating")
)
category_stats.head()

# %% [markdown]
# ## EDA write-up
# **Granularity.** In `apps_clean`, one row = one app (after removing
# duplicate rows). In `reviews_clean`, one row = one user review. Reviews are
# a sample (at most ~100 per app), so review counts here are not the same as
# the `reviews` column in the app table.
#
# **Temporality.** Each app has only its *last updated* date. This is one
# snapshot scraped in August 2018, not a time series, so we cannot study how a
# rating changed over time. We use "days since last update" as a feature.
#
# **Faithfulness.** Ratings are limited to 1-5 and the corrupted row is gone.
# Duplicates were removed. Review text only exists for a small share of apps,
# so any review-based finding applies to that subset only. Apps with no
# rating were dropped, which may bias results toward apps with enough users to
# be rated.

# %%
# COMMIT: Check temporality and faithfulness in code
print("last_updated range:", apps["last_updated"].min().date(),
      "to", apps["last_updated"].max().date())
print("rating range:", apps["rating"].min(), "-", apps["rating"].max())
print("share of apps with review text:",
      round(apps_reviews["n_reviews_sampled"].notna().mean(), 3))
print("share of apps below 4.0 stars:", round((apps["rating"] < 4).mean(), 3))
print(reviews["sentiment"].value_counts(normalize=True).round(3))

# %%
# COMMIT: Add rating distribution histogram
fig, ax = plt.subplots(figsize=(7, 4))
sns.histplot(apps["rating"], bins=20, ax=ax)
ax.set_title("Distribution of app ratings")
ax.set_xlabel("Rating")
fig.tight_layout()
fig.savefig("figures/rating_hist.png", dpi=150)

# %%
# COMMIT: Add average rating by category bar chart
fig, ax = plt.subplots(figsize=(7, 8))
cs = category_stats.reset_index()
sns.barplot(data=cs, y="category", x="avg_rating", ax=ax, color="#4c72b0")
ax.set_xlim(3.5, 4.8)
ax.set_title("Average rating by category")
ax.set_xlabel("Average rating")
ax.set_ylabel("")
fig.tight_layout()
fig.savefig("figures/rating_by_category.png", dpi=150)

# %%
# COMMIT: Add free vs paid boxplot
fig, ax = plt.subplots(figsize=(5, 4))
sns.boxplot(data=apps, x="type", y="rating", ax=ax)
ax.set_title("Rating: free vs paid")
fig.tight_layout()
fig.savefig("figures/rating_free_paid.png", dpi=150)

# %%
# COMMIT: Add installs vs rating scatter plot
fig, ax = plt.subplots(figsize=(7, 4))
sns.scatterplot(
    x=np.log10(apps["installs"].clip(lower=1)),
    y=apps["rating"],
    alpha=0.2, s=12, ax=ax,
)
ax.set_title("Installs (log10) vs rating")
ax.set_xlabel("log10(installs)")
ax.set_ylabel("Rating")
fig.tight_layout()
fig.savefig("figures/installs_vs_rating.png", dpi=150)

# %%
# COMMIT: Add correlation heatmap
corr_df = pd.DataFrame({
    "rating": apps["rating"],
    "log_reviews": np.log1p(apps["reviews"]),
    "log_installs": np.log1p(apps["installs"]),
    "price": apps["price"],
    "size_mb": apps["size_mb"],
    "android_min": apps["android_min"],
    "days_since_update": (pd.Timestamp("2018-08-08") - apps["last_updated"]).dt.days,
})
fig, ax = plt.subplots(figsize=(7, 5))
sns.heatmap(corr_df.corr(), annot=True, fmt=".2f", cmap="vlag", center=0, ax=ax)
ax.set_title("Correlation heatmap")
fig.tight_layout()
fig.savefig("figures/correlation_heatmap.png", dpi=150)

# %%
# COMMIT: Add review sentiment counts
fig, ax = plt.subplots(figsize=(5, 4))
sns.countplot(data=reviews, x="sentiment",
              order=["Positive", "Neutral", "Negative"], ax=ax)
ax.set_title("Review sentiment")
fig.tight_layout()
fig.savefig("figures/sentiment_counts.png", dpi=150)

# %% [markdown]
# ## Regex theme tagging (elective: Regex / Text Features)
# Each review is tagged with the complaint themes it mentions. These are topic
# tags: a review can match several themes or none. We read them as
# *complaints* by looking at themes inside negative reviews.

# %%
# COMMIT: Define regex patterns for complaint themes
THEMES = {
    "usability": r"\b(?:interface|layout|navigat\w*|confus\w*|difficult|hard to use|complicated|menu|button|usability|intuitive|user[- ]friendly)\b",
    "bugs": r"\b(?:bug\w*|crash\w*|freez\w*|froze|glitch\w*|error\w*|not working|doesn'?t work|does not work|won'?t (?:open|load|work)|stuck|force close)\b",
    "performance": r"\b(?:slow\w*|lag\w*|load\w*|battery|drain\w*|memory|storage|heavy|speed|takes forever)\b",
    "pricing": r"\b(?:price\w*|pay\w*|paid|subscri\w*|expensive|cost\w*|money|premium|purchase\w*|refund\w*|charge\w*)\b",
    "ads": r"\b(?:ads?|advert\w*|pop-?ups?|commercials?|banner\w*)\b",
}

theme_cols = [f"theme_{name}" for name in THEMES]

# %%
# COMMIT: Tag every review with theme flags
for name, pattern in THEMES.items():
    reviews[f"theme_{name}"] = reviews["translated_review"].str.contains(
        pattern, flags=re.IGNORECASE, regex=True
    )

print(reviews[theme_cols].mean().round(3))

# %%
# COMMIT: Compare theme frequency in negative vs all reviews
negative = reviews[reviews["sentiment"] == "Negative"]
theme_compare = pd.DataFrame({
    "all_reviews": reviews[theme_cols].mean(),
    "negative_reviews": negative[theme_cols].mean(),
})
theme_compare.index = [c.replace("theme_", "") for c in theme_compare.index]

fig, ax = plt.subplots(figsize=(7, 4))
theme_compare.plot.bar(ax=ax, rot=0)
ax.set_title("Share of reviews mentioning each theme")
ax.set_ylabel("Share of reviews")
fig.tight_layout()
fig.savefig("figures/themes_negative_vs_all.png", dpi=150)
theme_compare.round(3)

# %%
# COMMIT: Roll theme flags up to the app level and save processed data
app_themes = reviews.groupby("app")[theme_cols].mean().reset_index()
apps_reviews = apps_reviews.merge(app_themes, on="app", how="left")

apps_reviews.to_csv("data/processed/apps_with_reviews.csv", index=False)
reviews.to_csv("data/processed/reviews_themes.csv", index=False)
print(apps_reviews.shape, reviews.shape)
