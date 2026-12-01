"""Segmentation steps used by the Airflow DAG.

Each function reads its inputs from files and returns a small JSON-friendly
dict, so tasks pass file paths through XCom instead of pickled data.
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from kneed import KneeLocator
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

COUNT_FEATURES = [
    "Administrative",
    "Administrative_Duration",
    "Informational",
    "Informational_Duration",
    "ProductRelated",
    "ProductRelated_Duration",
    "PageValues",
]
RATE_FEATURES = ["BounceRates", "ExitRates"]
FEATURES = COUNT_FEATURES + RATE_FEATURES
REQUIRED_COLUMNS = FEATURES + ["Month", "Revenue"]
NEW_MONTHS = ["Nov", "Dec"]
SEED = 42
SILHOUETTE_SAMPLE = 3000


def load_sessions(source, run_dir, simulate_bad_data=False):
    """Copy the raw sessions into this run's folder."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(source)
    if simulate_bad_data:
        # an upstream bug: some durations arrive negative and some page values go missing
        df.loc[df.sample(n=50, random_state=SEED).index, "ProductRelated_Duration"] = -1.0
        df.loc[df.sample(n=50, random_state=SEED + 1).index, "PageValues"] = np.nan
    path = run_dir / "sessions.csv"
    df.to_csv(path, index=False)
    return {"path": str(path), "rows": len(df)}


def check_data(path, min_rows=1000):
    """Return a list of problems with the sessions file. An empty list means it's fine."""
    df = pd.read_csv(path)
    problems = []
    missing_columns = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_columns:
        return [f"missing columns: {missing_columns}"]
    if len(df) < min_rows:
        problems.append(f"only {len(df)} rows, expected at least {min_rows}")
    nulls = df[REQUIRED_COLUMNS].isna().sum()
    for column, count in nulls[nulls > 0].items():
        problems.append(f"{column} has {count} missing values")
    negatives = (df[FEATURES] < 0).sum()
    for column, count in negatives[negatives > 0].items():
        problems.append(f"{column} has {count} negative values")
    for column in RATE_FEATURES:
        if (df[column] > 1).any():
            problems.append(f"{column} has values above 1")
    history = ~df["Month"].isin(NEW_MONTHS)
    if history.sum() == 0 or (~history).sum() == 0:
        problems.append("need sessions both before and during November and December")
    return problems


def build_preprocessor():
    """log1p for the skewed counts and durations, then standard scaling for everything."""
    log_counts = make_pipeline(FunctionTransformer(np.log1p, feature_names_out="one-to-one"), StandardScaler())
    return ColumnTransformer([("counts", log_counts, COUNT_FEATURES), ("rates", StandardScaler(), RATE_FEATURES)])


def prepare_features(path, run_dir):
    """Split history (February to October) from new sessions and fit the preprocessing on history."""
    run_dir = Path(run_dir)
    df = pd.read_csv(path)
    df["row"] = df.index
    is_new = df["Month"].isin(NEW_MONTHS)
    history, new = df[~is_new], df[is_new]

    preprocessor = build_preprocessor().fit(history[FEATURES])
    features = run_dir / "history_features.npy"
    np.save(features, preprocessor.transform(history[FEATURES]))
    joblib.dump(preprocessor, run_dir / "preprocessor.joblib")
    history.to_csv(run_dir / "history.csv", index=False)
    new.to_csv(run_dir / "new_sessions.csv", index=False)
    return {
        "history_features": str(features),
        "preprocessor": str(run_dir / "preprocessor.joblib"),
        "history": str(run_dir / "history.csv"),
        "new_sessions": str(run_dir / "new_sessions.csv"),
        "history_rows": int(len(history)),
        "new_rows": int(len(new)),
    }


def fit_kmeans(features_path, k):
    """Fit K-Means for one k and report its SSE and silhouette score."""
    X = np.load(features_path)
    model = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(X)
    sample = min(SILHOUETTE_SAMPLE, len(X))
    silhouette = silhouette_score(X, model.labels_, sample_size=sample, random_state=SEED)
    # rounded so reruns match exactly; multithreaded math can differ in the last digits
    return {"k": int(k), "sse": round(float(model.inertia_), 2), "silhouette": round(float(silhouette), 4)}


def choose_k(results):
    """Pick k with the elbow method, like the original, and report the best silhouette too."""
    table = sorted(results, key=lambda r: r["k"])
    ks = [r["k"] for r in table]
    sse = [r["sse"] for r in table]
    elbow = KneeLocator(ks, sse, curve="convex", direction="decreasing").elbow
    best_silhouette = max(table, key=lambda r: r["silhouette"])["k"]
    chosen = int(elbow) if elbow is not None else int(best_silhouette)
    return {
        "elbow_k": None if elbow is None else int(elbow),
        "best_silhouette_k": int(best_silhouette),
        "chosen_k": chosen,
        "rule": "elbow" if elbow is not None else "silhouette (no clear elbow)",
        "table": table,
    }


def train_final_model(prepared, k, run_dir):
    """Fit K-Means with the chosen k and save it together with its preprocessing."""
    X = np.load(prepared["history_features"])
    kmeans = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(X)
    model = Pipeline([("prep", joblib.load(prepared["preprocessor"])), ("kmeans", kmeans)])
    path = Path(run_dir) / f"kmeans_k{k}.joblib"
    joblib.dump(model, path)
    return {"model_path": str(path), "k": int(k), "sse": float(kmeans.inertia_)}


def assign_segments(model_path, prepared, run_dir):
    """Segment the history and the new sessions from their raw features with the saved model."""
    model = joblib.load(model_path)
    rows = []
    for period, key in [("history", "history"), ("new", "new_sessions")]:
        df = pd.read_csv(prepared[key])
        rows.append(df[["row", "Month", "Revenue"] + FEATURES].assign(period=period, segment=model.predict(df[FEATURES])))
    segments = pd.concat(rows, ignore_index=True)
    path = Path(run_dir) / "segments.csv"
    segments.to_csv(path, index=False)
    return {"segments": str(path), "rows": int(len(segments))}


def profile_segments(segments_path):
    """Size, behaviour and purchase rate of each segment, for history and new sessions."""
    df = pd.read_csv(segments_path)
    df["Revenue"] = df["Revenue"].astype(str).str.upper().eq("TRUE")
    profiles = []
    for segment, group in df.groupby("segment"):
        history = group[group["period"] == "history"]
        new = group[group["period"] == "new"]
        profiles.append(
            {
                "segment": int(segment),
                "history_sessions": int(len(history)),
                "history_share": round(float(len(history) / (df["period"] == "history").sum()), 4),
                "new_sessions": int(len(new)),
                "new_share": round(float(len(new) / max((df["period"] == "new").sum(), 1)), 4),
                "mean_admin_pages": round(float(history["Administrative"].mean()), 2),
                "mean_info_pages": round(float(history["Informational"].mean()), 2),
                "median_product_pages": float(history["ProductRelated"].median()),
                "median_product_minutes": round(float(history["ProductRelated_Duration"].median()) / 60, 2),
                "mean_bounce_rate": round(float(history["BounceRates"].mean()), 4),
                "mean_page_value": round(float(history["PageValues"].mean()), 2),
                "history_purchase_rate": round(float(history["Revenue"].mean()), 4) if len(history) else None,
                "new_purchase_rate": round(float(new["Revenue"].mean()), 4) if len(new) else None,
            }
        )
    overall = {
        "history_purchase_rate": round(float(df.loc[df["period"] == "history", "Revenue"].mean()), 4),
        "new_purchase_rate": round(float(df.loc[df["period"] == "new", "Revenue"].mean()), 4),
    }
    return {"segments": profiles, "overall": overall}


def save_json(data, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
