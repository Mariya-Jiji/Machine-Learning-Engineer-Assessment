"""Freight-rate modelling, chronological validation, data-quality audit and final predictions.

Run from the repository root:
    python train_predict.py

The script first evaluates a model trained before 1 October 2025 on the
October 2025 holdout. It then refits the same model on all labelled data and
creates the validation and fixed-December prediction files.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
CUTOFF = pd.Timestamp("2025-10-01")
MODEL_PARAMS = dict(
    iterations=180,
    depth=6,
    learning_rate=0.06,
    loss_function="MAE",
    l2_leaf_reg=8,
    random_seed=42,
    verbose=False,
    allow_writing_files=False,
    thread_count=4,
)


def feature_engineering(frame):
    """Build model features without using IDs or target/prediction columns."""
    x = frame.drop(
        columns=["load_id", "posted_rate", "predicted_rate"], errors="ignore"
    ).copy()
    dt = pd.to_datetime(x.pop("date"), errors="coerce")
    x["month"] = dt.dt.month
    x["day"] = dt.dt.day
    x["dayofweek"] = dt.dt.dayofweek
    x["dayofyear"] = dt.dt.dayofyear
    x["is_weekend"] = (dt.dt.dayofweek >= 5).astype(int)

    x["route"] = (
        x["pickup"].fillna("Unknown").astype(str)
        + "__"
        + x["delivery"].fillna("Unknown").astype(str)
    )
    for col in ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]:
        if col not in x:
            x[col] = np.nan
    x["lat_diff"] = x["delivery_lat"] - x["pickup_lat"]
    x["lon_diff"] = x["delivery_lon"] - x["pickup_lon"]
    x["abs_lat_diff"] = x["lat_diff"].abs()
    x["abs_lon_diff"] = x["lon_diff"].abs()

    for col in ["distance", "weight"]:
        if col not in x:
            x[col] = np.nan
        x[col] = pd.to_numeric(x[col], errors="coerce")
    distance_for_ratio = x["distance"].replace(0, np.nan)
    x["weight_per_mile"] = x["weight"] / distance_for_ratio
    x["distance_log"] = np.log1p(x["distance"].clip(lower=0))

    categorical = [c for c in ["pickup", "delivery", "equipment", "route"] if c in x]
    for col in categorical:
        x[col] = x[col].fillna("Unknown").astype(str)
    for col in x.columns:
        if col not in categorical:
            x[col] = pd.to_numeric(x[col], errors="coerce")
    return x, categorical


def data_quality_audit(train, validation):
    """Print and save factual quality checks for both supplied datasets."""
    rows = []
    for name, df in [("train_test", train), ("validation", validation)]:
        dates = pd.to_datetime(df["date"], errors="coerce")
        rows.append({
            "dataset": name,
            "rows": int(len(df)),
            "columns": int(df.shape[1]),
            "exact_duplicate_rows": int(df.duplicated().sum()),
            "missing_weight": int(df["weight"].isna().sum()),
            "missing_market_index": int(df["market_index"].isna().sum()),
            "negative_weight": int((pd.to_numeric(df["weight"], errors="coerce") < 0).sum()),
            "zero_or_negative_distance": int((pd.to_numeric(df["distance"], errors="coerce") <= 0).sum()),
            "invalid_dates": int(dates.isna().sum()),
            "date_min": str(dates.min().date()) if dates.notna().any() else "",
            "date_max": str(dates.max().date()) if dates.notna().any() else "",
        })
    audit = pd.DataFrame(rows)
    audit.to_csv(ROOT / "data_quality_audit.csv", index=False)
    print("\nDATA-QUALITY AUDIT")
    print(audit.to_string(index=False))
    print("Handling: missing numeric values are retained as NaN for CatBoost's native handling;")
    print("negative weights are flagged and retained unchanged (not converted to positive values).")
    print("Exact duplicate rows and invalid dates are checked and reported above.")
    return audit


def make_model():
    return CatBoostRegressor(**MODEL_PARAMS)


def main():
    train = pd.read_csv(DATA / "train_test.csv")
    validation = pd.read_csv(DATA / "validation.csv")
    template = pd.read_csv(DATA / "validation_predictions_template.csv")
    december = pd.read_csv(DATA / "december_chart_inputs.csv")

    required_train = {"load_id", "date", "posted_rate"}
    required_validation = {"load_id", "date"}
    if not required_train.issubset(train.columns):
        raise ValueError(f"Training data is missing columns: {required_train - set(train.columns)}")
    if not required_validation.issubset(validation.columns):
        raise ValueError(f"Validation data is missing columns: {required_validation - set(validation.columns)}")
    if train["load_id"].duplicated().any() or validation["load_id"].duplicated().any():
        raise ValueError("load_id must be unique in both datasets")
    if train["posted_rate"].isna().any() or (train["posted_rate"] <= 0).any():
        raise ValueError("Training targets must be present and positive")

    data_quality_audit(train, validation)

    # Chronological validation: no October observations are used for fitting.
    train_dates = pd.to_datetime(train["date"], errors="coerce")
    fit_mask = train_dates < CUTOFF
    holdout_mask = (train_dates >= CUTOFF) & (train_dates < pd.Timestamp("2025-11-01"))
    fit_df = train.loc[fit_mask].copy()
    holdout_df = train.loc[holdout_mask].copy()
    if fit_df.empty or holdout_df.empty:
        raise ValueError("Chronological split produced an empty training or holdout set")

    X_fit, categorical = feature_engineering(fit_df)
    X_holdout, _ = feature_engineering(holdout_df)
    X_holdout = X_holdout.reindex(columns=X_fit.columns)
    holdout_model = make_model()
    holdout_model.fit(X_fit, fit_df["posted_rate"].astype(float), cat_features=categorical)
    holdout_pred = np.maximum(holdout_model.predict(X_holdout), 0.01)
    metrics = {
        "split": "Train dates before 2025-10-01; holdout dates 2025-10-01 through 2025-10-31",
        "training_rows": int(len(fit_df)),
        "holdout_rows": int(len(holdout_df)),
        "mae": float(mean_absolute_error(holdout_df["posted_rate"], holdout_pred)),
        "rmse": float(np.sqrt(mean_squared_error(holdout_df["posted_rate"], holdout_pred))),
        "r2": float(r2_score(holdout_df["posted_rate"], holdout_pred)),
    }
    (ROOT / "holdout_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print("\nCHRONOLOGICAL HOLDOUT EVALUATION")
    print(json.dumps(metrics, indent=2))

    # Refit the same configuration on every labelled row for final predictions.
    X_all, categorical_all = feature_engineering(train)
    X_validation, _ = feature_engineering(validation)
    X_validation = X_validation.reindex(columns=X_all.columns)
    X_december, _ = feature_engineering(december)
    X_december = X_december.reindex(columns=X_all.columns)
    final_model = make_model()
    final_model.fit(X_all, train["posted_rate"].astype(float), cat_features=categorical_all)

    validation_pred = np.maximum(final_model.predict(X_validation), 0.01)
    prediction_map = pd.Series(validation_pred, index=validation["load_id"]).to_dict()
    if template["load_id"].duplicated().any():
        raise ValueError("Prediction template contains duplicate load_id values")
    result = template[["load_id"]].copy()
    result["predicted_rate"] = result["load_id"].map(prediction_map)
    if len(result) != len(validation) or result["predicted_rate"].isna().any():
        raise ValueError("Some validation IDs are missing from the prediction output")
    if set(result["load_id"]) != set(validation["load_id"]):
        raise ValueError("Template IDs do not exactly match validation IDs")
    result.to_csv(ROOT / "validation_predictions.csv", index=False)

    december["predicted_rate"] = np.maximum(final_model.predict(X_december), 0.01)
    december.to_csv(DATA / "december_chart_inputs.csv", index=False)

    print("\nOUTPUT CHECKS")
    print(f"Validation predictions: {len(result):,} rows; all rates positive: {(result.predicted_rate > 0).all()}")
    print(f"December predictions: {len(december):,} rows")
    print("Created: validation_predictions.csv, data_quality_audit.csv, holdout_metrics.json")


if __name__ == "__main__":
    main()
