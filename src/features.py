"""Feature engineering shared by the modeling notebook and the dashboard."""
import numpy as np
import pandas as pd

# The Kaggle data is a snapshot from August 2018
SNAPSHOT = pd.Timestamp("2018-08-08")

# An app counts as "low rated" below this star rating
LOW_RATING_CUTOFF = 4.0

ONE_HOT_COLUMNS = ["category", "content_rating"]


def build_features(df):
    """Turn the cleaned app table into a numeric feature table.

    Needs columns: reviews, installs, price, type, size_mb, android_min,
    last_updated, category, content_rating.
    """
    out = pd.DataFrame(index=df.index)

    # log transforms for heavily skewed counts
    out["log_reviews"] = np.log1p(df["reviews"])
    out["log_installs"] = np.log1p(df["installs"])
    out["log_price"] = np.log1p(df["price"])

    # ratio: share of installs that left a review (engagement)
    out["reviews_per_install"] = (
        df["reviews"] / df["installs"].replace(0, np.nan)
    ).clip(upper=1)

    out["is_paid"] = (df["type"] == "Paid").astype(int)
    out["size_mb"] = df["size_mb"]
    out["android_min"] = df["android_min"]

    # date part: how stale is the app at snapshot time
    out["days_since_update"] = (
        SNAPSHOT - pd.to_datetime(df["last_updated"])
    ).dt.days

    # one-hot encode categorical columns
    dummies = pd.get_dummies(df[ONE_HOT_COLUMNS], dtype=int)

    return pd.concat([out, dummies], axis=1)
