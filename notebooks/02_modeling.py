# %% [markdown]
# # 02 - Features, modeling, and evaluation
# **Task:** classify apps as low rated (rating below 4.0) from app
# characteristics. Run from the repo root after `01_cleaning_eda` has created
# `data/processed/`.

# %%
# COMMIT: Load cleaned apps and define the low-rating target
import json
import os
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold,
                                     cross_val_score, train_test_split)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

sys.path.append(os.getcwd())
from src.features import LOW_RATING_CUTOFF, build_features

sns.set_theme(style="whitegrid")
for folder in ["outputs", "models", "figures"]:
    Path(folder).mkdir(exist_ok=True)

apps = pd.read_csv("data/processed/apps_clean.csv", parse_dates=["last_updated"])
apps["low_rating"] = (apps["rating"] < LOW_RATING_CUTOFF).astype(int)

print("apps:", len(apps))
print("share low rated:", round(apps["low_rating"].mean(), 3))

# %%
# COMMIT: Build features (one-hot + engineered columns)
X = build_features(apps)
y = apps["low_rating"]
print(X.shape)
X.head()

# %% [markdown]
# ## Features
# - **One-hot:** `category`, `content_rating`
# - **Log transforms:** reviews, installs, price (all heavily right skewed)
# - **Ratio:** `reviews_per_install` (how many installers leave a review)
# - **Date part:** `days_since_update` (staleness at the August 2018 snapshot)
#
# Missing `size_mb` / `android_min` ("Varies with device") are imputed with the
# median **inside each pipeline**, so the median comes from training data only.

# %%
# COMMIT: Split into train / validation / test (60/20/20)
X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42
)
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.25, stratify=y_temp, random_state=42
)
print(len(X_train), len(X_val), len(X_test))

# %%
# COMMIT: Add evaluation helper and constant baseline
def score(model, X_eval, y_eval):
    """Metrics for the 'low rating' class (the one a company cares about)."""
    pred = model.predict(X_eval)
    return {
        "accuracy": accuracy_score(y_eval, pred),
        "precision": precision_score(y_eval, pred, zero_division=0),
        "recall": recall_score(y_eval, pred, zero_division=0),
        "f1": f1_score(y_eval, pred, zero_division=0),
    }


baseline = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
baseline_val = score(baseline, X_val, y_val)
print("baseline (always predicts 'not low'):", {k: round(v, 3) for k, v in baseline_val.items()})

# %% [markdown]
# ## Baseline note
# The constant model always predicts "not low rated". It gets a high accuracy
# only because most apps are rated 4.0+, and it has **zero recall** on low
# rated apps. Since the goal is to find low rated apps, we compare models with
# precision, recall and F1 on the low class, not accuracy alone. Models trained
# with balanced class weights may have *lower accuracy* than the baseline but
# are much better at the actual task.

# %%
# COMMIT: Define candidate models and hyperparameter grids
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
imputer = SimpleImputer(strategy="median")

candidates = {
    "Logistic Regression": (
        Pipeline([("imp", imputer), ("scale", StandardScaler()),
                  ("model", LogisticRegression(max_iter=2000, class_weight="balanced"))]),
        {"model__C": [0.01, 0.1, 1, 10]},
    ),
    "KNN": (
        Pipeline([("imp", imputer), ("scale", StandardScaler()),
                  ("model", KNeighborsClassifier())]),
        {"model__n_neighbors": [5, 11, 21, 41]},
    ),
    "Decision Tree": (
        Pipeline([("imp", imputer),
                  ("model", DecisionTreeClassifier(class_weight="balanced", random_state=42))]),
        {"model__max_depth": [3, 5, 8, 12]},
    ),
    "Random Forest": (
        Pipeline([("imp", imputer),
                  ("model", RandomForestClassifier(class_weight="balanced",
                                                   random_state=42, n_jobs=-1))]),
        {"model__n_estimators": [100, 200], "model__max_depth": [6, 10, 15]},
    ),
}

# %%
# COMMIT: Tune each model with 5-fold cross-validation on the training set
fitted = {}
rows = [{"model": "Constant baseline", "best_params": "-", "cv_f1": np.nan, **baseline_val}]

for name, (pipe, grid) in candidates.items():
    search = GridSearchCV(pipe, grid, cv=cv, scoring="f1", n_jobs=-1)
    search.fit(X_train, y_train)
    fitted[name] = search.best_estimator_
    val = score(search.best_estimator_, X_val, y_val)
    rows.append({
        "model": name,
        "best_params": str({k.replace("model__", ""): v for k, v in search.best_params_.items()}),
        "cv_f1": search.best_score_,
        **val,
    })
    print(name, "->", search.best_params_, "cv f1:", round(search.best_score_, 3))

results = pd.DataFrame(rows)
results.round(3)

# %%
# COMMIT: Save validation results table
results.round(4).to_csv("outputs/model_results.csv", index=False)
results.round(3)

# %% [markdown]
# ## Reading the validation results
# Every tuned model should beat the baseline on recall and F1 for low rated
# apps. If one has a lower accuracy than the baseline, that is expected
# (balanced class weights trade some accuracy for catching low rated apps).
# Write 2-3 sentences here in your own words about which model won and why you
# think it did.

# %%
# COMMIT: Pick best model on validation F1
model_rows = results[results["model"] != "Constant baseline"]
best_name = model_rows.sort_values("f1", ascending=False).iloc[0]["model"]
best_model = fitted[best_name]
print("best model on validation:", best_name)

# %%
# COMMIT: Evaluate on the test set (run this cell ONCE)
test_scores = score(best_model, X_test, y_test)
print(best_name, {k: round(v, 3) for k, v in test_scores.items()})

fig, ax = plt.subplots(figsize=(4.5, 4))
ConfusionMatrixDisplay.from_estimator(
    best_model, X_test, y_test,
    display_labels=["Not low", "Low"], cmap="Blues", ax=ax, colorbar=False,
)
ax.set_title(f"Test confusion matrix: {best_name}")
fig.tight_layout()
fig.savefig("figures/test_confusion_matrix.png", dpi=150)

with open("outputs/test_metrics.json", "w") as f:
    json.dump({"model": best_name, **test_scores}, f, indent=2)

# %%
# COMMIT: Save best model and feature column list for the dashboard
joblib.dump(best_model, "models/best_model.joblib", compress=3)
with open("models/model_columns.json", "w") as f:
    json.dump(list(X.columns), f)

# %% [markdown]
# ## Feature importance (elective)
# Random forest importances show which app characteristics the forest relies
# on most to separate low rated apps from the rest.

# %%
# COMMIT: Plot random forest feature importances
rf = fitted["Random Forest"].named_steps["model"]
importances = (
    pd.DataFrame({"feature": X.columns, "importance": rf.feature_importances_})
    .sort_values("importance", ascending=False)
    .reset_index(drop=True)
)
importances.to_csv("outputs/feature_importance.csv", index=False)

top = importances.head(15)
fig, ax = plt.subplots(figsize=(7, 5))
sns.barplot(data=top, y="feature", x="importance", color="#4c72b0", ax=ax)
ax.set_title("Top 15 random forest feature importances")
ax.set_ylabel("")
fig.tight_layout()
fig.savefig("figures/feature_importance.png", dpi=150)
top

# %% [markdown]
# ## Adding review-based features (apps that have review text)
# Only some apps have sampled reviews, so this is a smaller, separate check.
# Question: do review features (sentiment, complaint themes) add signal beyond
# app characteristics? Note review sentiment is partly a *result* of how happy
# users are, so it is not available before an app has reviews. We use 5-fold
# cross-validation only (no test set involved).

# %%
# COMMIT: Build the reviewed-apps subset with theme features
ar = pd.read_csv("data/processed/apps_with_reviews.csv", parse_dates=["last_updated"])
sub = ar[ar["n_reviews_sampled"] >= 10].copy().reset_index(drop=True)
sub["low_rating"] = (sub["rating"] < LOW_RATING_CUTOFF).astype(int)

theme_cols = [c for c in sub.columns if c.startswith("theme_")]
review_cols = ["avg_polarity", "pct_negative"] + theme_cols

X_app_only = build_features(sub)
X_with_reviews = pd.concat([X_app_only, sub[review_cols]], axis=1)
y_sub = sub["low_rating"]
print("apps in subset:", len(sub), "| share low:", round(y_sub.mean(), 3))

# %%
# COMMIT: Compare random forest with and without review features
rf_pipe = Pipeline([
    ("imp", SimpleImputer(strategy="median")),
    ("model", RandomForestClassifier(n_estimators=200, max_depth=8,
                                     class_weight="balanced", random_state=42, n_jobs=-1)),
])
f1_app = cross_val_score(rf_pipe, X_app_only, y_sub, cv=cv, scoring="f1").mean()
f1_rev = cross_val_score(rf_pipe, X_with_reviews, y_sub, cv=cv, scoring="f1").mean()
print("CV F1 app features only:   ", round(f1_app, 3))
print("CV F1 + review features:   ", round(f1_rev, 3))

# %%
# COMMIT: Save importances that include review themes
rf_pipe.fit(X_with_reviews, y_sub)
imp_rev = (
    pd.DataFrame({
        "feature": X_with_reviews.columns,
        "importance": rf_pipe.named_steps["model"].feature_importances_,
    })
    .sort_values("importance", ascending=False)
    .reset_index(drop=True)
)
imp_rev.to_csv("outputs/feature_importance_reviews.csv", index=False)

pd.DataFrame({
    "feature_set": ["App features only", "App + review features"],
    "cv_f1": [f1_app, f1_rev],
    "n_apps": [len(sub), len(sub)],
}).round(4).to_csv("outputs/review_feature_comparison.csv", index=False)
imp_rev.head(15)
