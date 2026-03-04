# ml/train_tps.py
import os, json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold, KFold
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge
import joblib

DATA_FILE = "data/training_history.csv"
ARTIF_DIR = Path("ml/artifacts")
MODEL_PATH = ARTIF_DIR / "tps_model.joblib"
META_PATH  = ARTIF_DIR / "tps_meta.json"

MIN_ROWS = 5  # <-- relaxed so you can train with 5+ rows

def _skill_overlap(row) -> int:
    req = str(row.get("job_required_skill", "") or "")
    tech = str(row.get("tech_skills", "") or "")
    reqs = {s.strip().lower() for s in req.split("|") if s.strip()}
    techs = {s.strip().lower() for s in tech.split("|") if s.strip()}
    return len(reqs & techs) if reqs and techs else 0

def _build_target(df: pd.DataFrame) -> pd.Series:
    """
    Technician Performance Score (TPS).
    Higher is better. We reward first-time-fix, penalize rework, and prefer lower time.
    """
    ttc = pd.to_numeric(df["time_to_complete_min"], errors="coerce")
    ftf = pd.to_numeric(df.get("first_time_fix", 0), errors="coerce").fillna(0)
    sat = pd.to_numeric(df.get("satisfaction", 3), errors="coerce").fillna(3)
    re  = pd.to_numeric(df.get("rework_needed", 0), errors="coerce").fillna(0)
    tps = (-ttc) + 15 * ftf - 10 * re + 2 * (sat - 3)
    return tps

def load_training() -> pd.DataFrame:
    if not os.path.exists(DATA_FILE):
        raise FileNotFoundError(f"Missing {DATA_FILE}. Use the Log Completion tab to append rows first.")

    df = pd.read_csv(DATA_FILE)

    # Basic checks
    if "time_to_complete_min" not in df.columns:
        raise ValueError("Column 'time_to_complete_min' not found in training_history.csv")
    if "technician_name" not in df.columns:
        df["technician_name"] = "UNKNOWN"

    # Feature engineering
    df["distance_km"]      = pd.to_numeric(df.get("distance_km"), errors="coerce")
    df["job_complexity"]   = pd.to_numeric(df.get("job_complexity"), errors="coerce").fillna(3)
    df["tech_experience"]  = pd.to_numeric(df.get("tech_experience"), errors="coerce").fillna(0)
    df["skill_overlap"]    = df.apply(_skill_overlap, axis=1)

    # Build target
    df["TPS"] = _build_target(df)

    # Keep only rows with a target + time
    df = df[~df["time_to_complete_min"].isna() & ~df["TPS"].isna()].copy()

    # If distance is missing for some rows, fill with median (tiny datasets often have blanks)
    if df["distance_km"].isna().any():
        df["distance_km"] = df["distance_km"].fillna(df["distance_km"].median())

    return df

def train():
    df = load_training()
    n = len(df)
    if n < MIN_ROWS:
        raise ValueError(f"Need at least ~{MIN_ROWS} completed jobs to train; found {n}.")

    # Features / target
    y = df["TPS"].values
    num_features = ["tech_experience", "job_complexity", "distance_km", "skill_overlap"]
    cat_features = ["job_required_skill"]

    X_num = df[num_features].copy()
    X_cat = df[cat_features].astype(str).fillna("")

    # Preprocess
    pre = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(with_mean=True, with_std=True), num_features),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_features),
        ]
    )

    # Small-data-friendly model choice:
    # For very small n (<=10), a linear model is more stable; otherwise use GBDT.
    base_model = Ridge(alpha=1.0) if n <= 10 else GradientBoostingRegressor(random_state=42)

    pipe = Pipeline(steps=[
        ("pre", pre),
        ("model", base_model)
    ])

    # Choose CV strategy
    groups = df.get("technician_name").astype(str).fillna("UNKNOWN")
    grp_sizes = groups.value_counts()
    use_group = (grp_sizes.index.nunique() >= 2) and (grp_sizes.max() >= 2)

    # Determine folds robustly for tiny datasets
    max_folds = min(5, n)                 # never exceed n folds
    min_folds = 2 if n >= 5 else 2        # at least 2
    k = max(min_folds, min(max_folds, 3)) # usually 3, but adapts to n

    scores = []
    if use_group:
        # GroupKFold needs n_splits <= number of groups
        n_splits = min(k, groups.nunique())
        gkf = GroupKFold(n_splits=n_splits)
        for tr_idx, te_idx in gkf.split(df, y, groups):
            pipe.fit(pd.concat([X_num.iloc[tr_idx], X_cat.iloc[tr_idx]], axis=1), y[tr_idx])
            y_pred = pipe.predict(pd.concat([X_num.iloc[te_idx], X_cat.iloc[te_idx]], axis=1))
            scores.append(r2_score(y[te_idx], y_pred))
    else:
        kf = KFold(n_splits=k, shuffle=True, random_state=42)
        for tr_idx, te_idx in kf.split(df):
            pipe.fit(pd.concat([X_num.iloc[tr_idx], X_cat.iloc[tr_idx]], axis=1), y[tr_idx])
            y_pred = pipe.predict(pd.concat([X_num.iloc[te_idx], X_cat.iloc[te_idx]], axis=1))
            scores.append(r2_score(y[te_idx], y_pred))

    cv_r2_mean = float(np.mean(scores)) if scores else float("nan")

    # Fit on all data
    pipe.fit(pd.concat([X_num, X_cat], axis=1), y)

    # Save artifacts
    ARTIF_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"pipeline": pipe, "num_features": num_features, "cat_features": cat_features},
        MODEL_PATH
    )
    meta = {
        "cv_r2_mean": cv_r2_mean,
        "n_rows": int(n),
        "used_groupkfold": bool(use_group),
        "model_type": "Ridge" if n <= 10 else "GradientBoostingRegressor",
        "timestamp": pd.Timestamp.now().isoformat(timespec="seconds"),
    }
    with open(META_PATH, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"Trained TPS model on {n} rows. CV R²={cv_r2_mean:.3f}. Saved to {MODEL_PATH}.")

if __name__ == "__main__":
    train()
