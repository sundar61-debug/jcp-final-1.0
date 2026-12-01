import json

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

from src.features import LOW_RATING_CUTOFF, SNAPSHOT, build_features

st.set_page_config(page_title="Play Store Feedback Analytics", layout="wide")
sns.set_theme(style="whitegrid")

THEMES = ["usability", "bugs", "performance", "pricing", "ads"]
THEME_COLS = [f"theme_{t}" for t in THEMES]


# ---------- data loading ----------
@st.cache_data
def load_data():
    apps = pd.read_csv("data/processed/apps_clean.csv", parse_dates=["last_updated"])
    apps_rev = pd.read_csv("data/processed/apps_with_reviews.csv", parse_dates=["last_updated"])
    reviews = pd.read_csv("data/processed/reviews_themes.csv")
    importances = pd.read_csv("outputs/feature_importance.csv")
    importances_rev = pd.read_csv("outputs/feature_importance_reviews.csv")
    results = pd.read_csv("outputs/model_results.csv")
    comparison = pd.read_csv("outputs/review_feature_comparison.csv")
    with open("outputs/test_metrics.json") as f:
        test_metrics = json.load(f)
    return apps, apps_rev, reviews, importances, importances_rev, results, comparison, test_metrics


@st.cache_resource
def load_model():
    model = joblib.load("models/best_model.joblib")
    with open("models/model_columns.json") as f:
        columns = json.load(f)
    return model, columns


(apps, apps_rev, reviews, importances, importances_rev,
 results, comparison, test_metrics) = load_data()
model, model_columns = load_model()

# ---------- sidebar ----------
st.sidebar.title("Play Store Feedback")
page = st.sidebar.radio(
    "Section",
    ["Overview", "Categories", "Customer complaints", "Rating model", "Recommendations"],
)
st.sidebar.caption("Data: Google Play Store Apps (Kaggle), August 2018 snapshot.")


# ---------- pages ----------
if page == "Overview":
    st.title("What drives low app ratings?")
    st.write(
        "This dashboard turns Google Play app data and user reviews into "
        "feedback insights: which app traits go with lower ratings, and what "
        "customers complain about most."
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Apps analyzed", f"{len(apps):,}")
    c2.metric("Average rating", f"{apps['rating'].mean():.2f}")
    c3.metric(f"Apps below {LOW_RATING_CUTOFF} stars", f"{(apps['rating'] < LOW_RATING_CUTOFF).mean():.0%}")
    c4.metric("Reviews analyzed", f"{len(reviews):,}")

    fig, ax = plt.subplots(figsize=(8, 3.5))
    sns.histplot(apps["rating"], bins=20, ax=ax, color="#4c72b0")
    ax.axvline(LOW_RATING_CUTOFF, color="#c44e52", linestyle="--")
    ax.set_xlabel("Rating")
    ax.set_title("Most apps are rated well; the red line marks our low-rating cutoff")
    st.pyplot(fig)

elif page == "Categories":
    st.title("Ratings by category")

    left, right = st.columns(2)
    app_type = left.radio("Pricing", ["All", "Free", "Paid"], horizontal=True)
    min_installs = right.select_slider(
        "Minimum installs",
        options=[0, 1_000, 10_000, 100_000, 1_000_000, 10_000_000],
        value=0,
    )

    data = apps[apps["installs"] >= min_installs]
    if app_type != "All":
        data = data[data["type"] == app_type]

    stats = (
        data.groupby("category")
        .agg(apps=("app", "size"), avg_rating=("rating", "mean"),
             pct_low=("rating", lambda s: (s < LOW_RATING_CUTOFF).mean()))
        .query("apps >= 20")
        .sort_values("avg_rating")
        .reset_index()
    )

    if stats.empty:
        st.info("No categories have enough apps for these filters.")
    else:
        fig, ax = plt.subplots(figsize=(8, 8))
        sns.barplot(data=stats, y="category", x="avg_rating", color="#4c72b0", ax=ax)
        ax.set_xlim(3.5, 4.8)
        ax.set_xlabel("Average rating")
        ax.set_ylabel("")
        st.pyplot(fig)
        st.caption("Categories with fewer than 20 apps are hidden.")
        st.dataframe(
            stats.rename(columns={"avg_rating": "avg rating", "pct_low": "share low rated"})
            .style.format({"avg rating": "{:.2f}", "share low rated": "{:.0%}"}),
            use_container_width=True,
        )

elif page == "Customer complaints":
    st.title("What customers complain about")
    st.write(
        "Each review is tagged with themes using keyword patterns (regex). "
        "Below: how often each theme appears in negative reviews."
    )

    with_reviews = apps_rev[apps_rev["n_reviews_sampled"].notna()]
    categories = ["All categories"] + sorted(with_reviews["category"].unique())
    category = st.selectbox("Category", categories)

    app_names = with_reviews["app"]
    if category != "All categories":
        app_names = with_reviews.loc[with_reviews["category"] == category, "app"]

    rev = reviews[reviews["app"].isin(app_names)]
    neg = rev[rev["sentiment"] == "Negative"]

    if len(neg) == 0:
        st.info("No negative reviews for this selection.")
    else:
        share = neg[THEME_COLS].mean().rename(lambda c: c.replace("theme_", ""))
        fig, ax = plt.subplots(figsize=(7, 3.5))
        share.sort_values().plot.barh(ax=ax, color="#c44e52")
        ax.set_xlabel("Share of negative reviews mentioning theme")
        st.pyplot(fig)
        st.caption(f"Based on {len(neg):,} negative reviews.")

    st.subheader("Read the reviews")
    c1, c2 = st.columns(2)
    app_choice = c1.selectbox("App", sorted(app_names.unique()))
    theme_choice = c2.selectbox("Theme", ["any"] + THEMES)

    app_rev = reviews[(reviews["app"] == app_choice) & (reviews["sentiment"] == "Negative")]
    if theme_choice != "any":
        app_rev = app_rev[app_rev[f"theme_{theme_choice}"]]

    row = apps_rev[apps_rev["app"] == app_choice].iloc[0]
    st.write(f"**{app_choice}**: rating {row['rating']:.1f}, category {row['category']}")
    if app_rev.empty:
        st.info("No negative reviews match.")
    else:
        for text in app_rev["translated_review"].head(8):
            st.write(f"- {text}")

elif page == "Rating model":
    st.title("Predicting low-rated apps")
    st.write(
        f"We train models to flag apps likely to be rated below {LOW_RATING_CUTOFF}. "
        "A constant baseline that always says \"not low\" catches zero low-rated apps."
    )

    st.subheader("Model comparison (validation set)")
    st.dataframe(
        results.drop(columns=["best_params"]).style.format(
            {c: "{:.3f}" for c in ["cv_f1", "accuracy", "precision", "recall", "f1"]},
            na_rep="-",
        ),
        use_container_width=True,
    )
    st.caption(
        f"Selected model: {test_metrics['model']}. "
        f"Test set: accuracy {test_metrics['accuracy']:.2f}, "
        f"precision {test_metrics['precision']:.2f}, "
        f"recall {test_metrics['recall']:.2f}, F1 {test_metrics['f1']:.2f}."
    )

    st.subheader("What drives low ratings (random forest)")
    feature_set = st.radio(
        "Features", ["App characteristics", "App + review themes (reviewed apps only)"],
        horizontal=True,
    )
    top_n = st.slider("Features to show", 5, 25, 12)
    imp = importances if feature_set == "App characteristics" else importances_rev
    fig, ax = plt.subplots(figsize=(7, 0.35 * top_n + 1))
    sns.barplot(data=imp.head(top_n), y="feature", x="importance", color="#4c72b0", ax=ax)
    ax.set_ylabel("")
    st.pyplot(fig)
    if feature_set != "App characteristics":
        st.dataframe(comparison, use_container_width=True)

    st.subheader("Try the model")
    c1, c2, c3 = st.columns(3)
    category = c1.selectbox("Category", sorted(apps["category"].unique()))
    content = c1.selectbox("Content rating", sorted(apps["content_rating"].unique()))
    app_type = c2.radio("Pricing", ["Free", "Paid"], horizontal=True)
    price = c2.number_input("Price (USD)", 0.0, 400.0, 0.99) if app_type == "Paid" else 0.0
    installs = c2.select_slider(
        "Installs", options=[1_000, 10_000, 100_000, 1_000_000, 10_000_000, 100_000_000], value=100_000
    )
    reviews_count = c3.number_input("Number of reviews", 0, 100_000_000, 1_000)
    size_mb = c3.slider("App size (MB)", 1, 100, 20)
    days = c3.slider("Days since last update", 0, 2000, 90)

    row = pd.DataFrame([{
        "category": category, "content_rating": content, "type": app_type,
        "price": price, "installs": installs, "reviews": reviews_count,
        "size_mb": size_mb, "android_min": 4.1,
        "last_updated": SNAPSHOT - pd.Timedelta(days=days),
    }])
    X_row = build_features(row).reindex(columns=model_columns, fill_value=0)
    prob = model.predict_proba(X_row)[0, 1]
    st.metric(f"Chance of a rating below {LOW_RATING_CUTOFF}", f"{prob:.0%}")

elif page == "Recommendations":
    st.title("What to fix first")

    with_reviews = apps_rev[apps_rev["n_reviews_sampled"] >= 10]
    neg = reviews[reviews["sentiment"] == "Negative"]

    rows = []
    for theme in THEMES:
        col = f"theme_{theme}"
        q75 = with_reviews[col].quantile(0.75)
        high = with_reviews[with_reviews[col] >= q75]
        low = with_reviews[with_reviews[col] < q75]
        gap = high["rating"].mean() - low["rating"].mean() if len(low) and len(high) else np.nan
        rows.append({
            "theme": theme,
            "mentioned in negative reviews": neg[col].mean(),
            "rating gap (heavy vs light mentions)": gap,
        })
    table = pd.DataFrame(rows).sort_values("mentioned in negative reviews", ascending=False)

    st.dataframe(
        table.style.format({
            "mentioned in negative reviews": "{:.0%}",
            "rating gap (heavy vs light mentions)": "{:+.2f}",
        }, na_rep="-"),
        use_container_width=True,
        hide_index=True,
    )
    st.caption(
        "Rating gap = average rating of apps in the top quarter for that theme "
        "minus the rest. Negative means apps with more of these complaints are rated lower."
    )

    top = table.iloc[0]
    worst = table.sort_values("rating gap (heavy vs light mentions)").iloc[0]
    st.subheader("Takeaways")
    st.write(
        f"- **{top['theme'].title()}** shows up most in negative reviews "
        f"({top['mentioned in negative reviews']:.0%})."
    )
    st.write(
        f"- Apps with heavy **{worst['theme']}** complaints have the largest rating gap "
        f"({worst['rating gap (heavy vs light mentions)']:+.2f} stars)."
    )
    if worst["rating gap (heavy vs light mentions)"] < 0:
        st.write(
            f"- **Recommendation: fix {worst['theme']} first.** Apps with heavy "
            f"{worst['theme']} complaints are rated "
            f"{abs(worst['rating gap (heavy vs light mentions)']):.2f} stars lower than apps "
            f"with light complaints, and {worst['mentioned in negative reviews']:.0%} of "
            "negative reviews mention it. Reducing these complaints is the most likely way "
            "to lift ratings."
        )
    if top["theme"] != worst["theme"] and top["rating gap (heavy vs light mentions)"] >= 0:
        st.write(
            f"- **{top['theme'].title()}** is the most common complaint, but apps with heavy "
            f"{top['theme']} complaints are not rated lower "
            f"({top['rating gap (heavy vs light mentions)']:+.2f} stars), so it ranks below "
            "the fix above."
        )
