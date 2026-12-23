"""Leakage-free ML training & XAI precomputation pipeline for GO-Concrete CS Predictor.

Trains all 6 benchmark models using exact locked hyperparameters on the 200-sample
Graphene Oxide-modified concrete dataset (80/20 leakage-free split, 5-fold CV strictly
on the 160 training samples), exports serialized models and metrics JSON, and precomputes
global TreeSHAP, 1D-PDP/ICE grids, and interaction metadata for fast Streamlit Cloud
execution on low-RAM hardware.
"""

from __future__ import annotations

import json
import shutil
import warnings
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import partial_dependence
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

from src.config import (
    ALL_COLS,
    DATA_DIR,
    DATA_PATH,
    FEATURE_COLS,
    METRICS_PATH,
    MODEL_FILES,
    MODELS_DIR,
    RANDOM_STATE,
    REPO_ROOT,
    TARGET_COL,
    XAI_CACHE_PATH,
)

warnings.filterwarnings("ignore")


def locate_and_prepare_dataset() -> Path:
    """Locate data/dataset for machine learning.csv or fall back to any CSV with CS column."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if DATA_PATH.exists():
        return DATA_PATH

    search_roots = [REPO_ROOT, REPO_ROOT.parent]
    for root in search_roots:
        if not root.exists():
            continue
        for candidate in root.rglob("*.csv"):
            if ".venv" in candidate.parts or "venv" in candidate.parts:
                continue
            try:
                head = pd.read_csv(candidate, nrows=5)
                cols = [str(c).strip() for c in head.columns]
                if TARGET_COL in cols and all(f in cols for f in FEATURE_COLS):
                    shutil.copy2(candidate, DATA_PATH)
                    print(f"[INFO] Copied dataset from {candidate} -> {DATA_PATH}")
                    return DATA_PATH
            except Exception:
                continue

    raise FileNotFoundError(
        f"Could not locate '{DATA_PATH}' or any CSV containing {ALL_COLS}."
    )


def load_and_clean_dataset(csv_path: Path) -> pd.DataFrame:
    """Clean column whitespace, drop empty rows/cols, coerce numeric, verify (200, 8)."""
    df = pd.read_csv(csv_path)
    df.columns = [str(c).strip() for c in df.columns]
    df = df.dropna(how="all").dropna(axis=1, how="all")

    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna().reset_index(drop=True)

    missing_cols = [c for c in ALL_COLS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Dataset missing required columns: {missing_cols}")

    df = df[ALL_COLS].copy()
    if df.shape != (200, 8):
        raise ValueError(f"Expected cleaned dataset shape (200, 8), got {df.shape}")

    return df


def build_models() -> Dict[str, Any]:
    """Instantiate all 6 models with exact locked hyperparameters."""
    return {
        "SVR": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", SVR(kernel="rbf", C=100, gamma="scale", epsilon=0.1)),
            ]
        ),
        "KNN": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", KNeighborsRegressor(n_neighbors=5, weights="distance")),
            ]
        ),
        "DT": DecisionTreeRegressor(
            max_depth=5,
            min_samples_leaf=3,
            random_state=RANDOM_STATE,
        ),
        "RF": RandomForestRegressor(
            n_estimators=200,
            max_depth=8,
            min_samples_leaf=2,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "XGBoost": xgb.XGBRegressor(
            n_estimators=150,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=1.0,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbosity=0,
        ),
        "PSO-XGBoost": xgb.XGBRegressor(
            n_estimators=305,
            max_depth=5,
            learning_rate=0.1564,
            subsample=0.9162,
            colsample_bytree=0.6897,
            reg_alpha=1.1388,
            reg_lambda=1.05,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbosity=0,
        ),
    }


def diagnose_fit(test_r2: float, gap: float) -> str:
    """Return standardized fit diagnosis based on unseen Test R² and Train-Test R² gap."""
    if test_r2 < 0.70:
        return "Underfitting / Poor Fit"
    if gap > 0.12:
        return "Overfitting"
    if gap > 0.06:
        return "Mild Overfitting"
    return "Well-Generalized"


def safe_float_expected_value(val: Any) -> float:
    """Safely cast TreeExplainer expected_value (scalar or 1-element ndarray) to float."""
    arr = np.asarray(val, dtype=float).ravel()
    return float(arr[0])


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    csv_path = locate_and_prepare_dataset()
    df = load_and_clean_dataset(csv_path)
    print(f"Loaded & cleaned dataset from: {csv_path}")
    print(f"Verified shape: {df.shape} | Columns: {list(df.columns)}")

    X = df[FEATURE_COLS].copy()
    y = df[TARGET_COL].copy()

    # Descriptive statistics (Table 1)
    desc = df.describe().T[["count", "mean", "std", "min", "25%", "50%", "75%", "max"]]
    desc.columns = ["Count", "Mean", "SD", "Min", "25%", "Median", "75%", "Max"]
    descriptive_stats: List[Dict[str, Any]] = []
    for param, row in desc.iterrows():
        descriptive_stats.append(
            {
                "Parameter": str(param),
                "Count": int(round(float(row["Count"]))),
                "Mean": round(float(row["Mean"]), 4),
                "SD": round(float(row["SD"]), 4),
                "Min": round(float(row["Min"]), 4),
                "25%": round(float(row["25%"]), 4),
                "Median": round(float(row["Median"]), 4),
                "75%": round(float(row["75%"]), 4),
                "Max": round(float(row["Max"]), 4),
            }
        )

    # Exact leakage-free 80/20 split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE
    )
    print(f"Leakage-free split -> Train: {len(X_train)}, Unseen Test: {len(X_test)}")

    # 5-fold CV strictly on training set
    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    models = build_models()

    metrics_list: List[Dict[str, Any]] = []
    preds_train: Dict[str, np.ndarray] = {}
    preds_test: Dict[str, np.ndarray] = {}

    for name, model in models.items():
        cv_r2_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="r2")
        cv_neg_mse = cross_val_score(
            model, X_train, y_train, cv=cv, scoring="neg_mean_squared_error"
        )
        cv_rmse_scores = np.sqrt(-cv_neg_mse)

        # Fit strictly on X_train, y_train
        model.fit(X_train, y_train)

        y_pred_tr = model.predict(X_train)
        y_pred_te = model.predict(X_test)
        preds_train[name] = np.asarray(y_pred_tr, dtype=float)
        preds_test[name] = np.asarray(y_pred_te, dtype=float)

        tr_r2 = float(r2_score(y_train, y_pred_tr))
        tr_rmse = float(np.sqrt(mean_squared_error(y_train, y_pred_tr)))
        tr_mae = float(mean_absolute_error(y_train, y_pred_tr))

        te_r2 = float(r2_score(y_test, y_pred_te))
        te_rmse = float(np.sqrt(mean_squared_error(y_test, y_pred_te)))
        te_mae = float(mean_absolute_error(y_test, y_pred_te))

        r2_gap = tr_r2 - te_r2
        diagnosis = diagnose_fit(te_r2, r2_gap)

        metrics_list.append(
            {
                "Model": name,
                "Train_R2": round(tr_r2, 4),
                "Train_RMSE": round(tr_rmse, 4),
                "Train_MAE": round(tr_mae, 4),
                "CV_R2_Mean": round(float(cv_r2_scores.mean()), 4),
                "CV_R2_Std": round(float(cv_r2_scores.std()), 4),
                "CV_RMSE_Mean": round(float(cv_rmse_scores.mean()), 4),
                "Test_R2": round(te_r2, 4),
                "Test_RMSE": round(te_rmse, 4),
                "Test_MAE": round(te_mae, 4),
                "R2_Gap": round(r2_gap, 4),
                "Fit_Diagnosis": diagnosis,
            }
        )

        # Persist trained model artifact
        out_file = MODELS_DIR / MODEL_FILES[name]
        joblib.dump(model, out_file, compress=3)
        print(
            f"  [{name:11s}] Train R²={tr_r2:.4f} | CV R²={cv_r2_scores.mean():.4f}±{cv_r2_scores.std():.4f} "
            f"| Test R²={te_r2:.4f} | Test RMSE={te_rmse:.4f} | Test MAE={te_mae:.4f} | {diagnosis}"
        )

    # Sort benchmark table by unseen Test R² descending
    metrics_list.sort(key=lambda r: r["Test_R2"], reverse=True)
    metrics_by_model = {row["Model"]: row for row in metrics_list}

    # Precompute heavy TreeSHAP + 1D-PDP/ICE artifacts on PSO-XGBoost
    print("\nPrecomputing TreeSHAP, 1D-PDP/ICE grids, and interaction partners...")
    pso_model = models["PSO-XGBoost"]
    explainer = shap.TreeExplainer(pso_model)
    expected_value = safe_float_expected_value(explainer.expected_value)
    shap_values_all = np.asarray(explainer.shap_values(X), dtype=float)
    shap_values_test = np.asarray(explainer.shap_values(X_test), dtype=float)
    mean_abs_shap = np.abs(shap_values_all).mean(axis=0)

    # Top-4 SHAP features & strongest auto-detected interaction partner
    top4_idx = [int(i) for i in np.argsort(mean_abs_shap)[::-1][:4]]
    top4_interactions: List[Dict[str, Any]] = []
    for f_idx in top4_idx:
        f_name = FEATURE_COLS[f_idx]
        corrs = []
        for j, col_name in enumerate(FEATURE_COLS):
            if j == f_idx:
                corrs.append(-1.0)
            else:
                c_val = np.corrcoef(X[col_name].values, shap_values_all[:, f_idx])[0, 1]
                corrs.append(0.0 if np.isnan(c_val) else abs(float(c_val)))
        partner_idx = int(np.argmax(corrs))
        top4_interactions.append(
            {
                "feature_idx": f_idx,
                "feature_name": f_name,
                "partner_idx": partner_idx,
                "partner_name": FEATURE_COLS[partner_idx],
                "interaction_corr": round(float(corrs[partner_idx]), 4),
            }
        )

    # Precompute 1D-PDP & ICE grids (grid_resolution=35) safely across sklearn versions
    pdp_ice: Dict[str, Dict[str, np.ndarray]] = {}
    for feat in FEATURE_COLS:
        res = partial_dependence(
            pso_model, X_train, [feat], kind="both", grid_resolution=35
        )
        grid_vals = res["grid_values"][0] if "grid_values" in res else res["values"][0]
        pdp_ice[feat] = {
            "grid": np.asarray(grid_vals, dtype=float),
            "average": np.asarray(res["average"][0], dtype=float),
            "individual": np.asarray(res["individual"][0], dtype=float),
        }

    precomputed_xai = {
        "df_clean": df,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "preds_train": preds_train,
        "preds_test": preds_test,
        "expected_value": expected_value,
        "shap_values_all": shap_values_all,
        "shap_values_test": shap_values_test,
        "mean_abs_shap": mean_abs_shap,
        "top4_idx": top4_idx,
        "top4_interactions": top4_interactions,
        "pdp_ice": pdp_ice,
        "feature_cols": FEATURE_COLS,
        "target_col": TARGET_COL,
    }
    joblib.dump(precomputed_xai, XAI_CACHE_PATH, compress=3)

    # Save metrics_summary.json
    summary_payload = {
        "dataset": {
            "n_samples": int(len(df)),
            "n_features": int(len(FEATURE_COLS)),
            "n_train": int(len(X_train)),
            "n_test": int(len(X_test)),
            "test_size": 0.20,
            "cv_folds": 5,
            "random_state": RANDOM_STATE,
            "features": FEATURE_COLS,
            "target": TARGET_COL,
        },
        "best_model": metrics_list[0]["Model"],
        "models_ranked": metrics_list,
        "models_by_name": metrics_by_model,
        "descriptive_stats": descriptive_stats,
        "pso_hyperparameters": {
            "n_estimators": 305,
            "max_depth": 5,
            "learning_rate": 0.1564,
            "subsample": 0.9162,
            "colsample_bytree": 0.6897,
            "reg_alpha": 1.1388,
            "reg_lambda": 1.05,
        },
        "shap_expected_value": round(expected_value, 4),
        "top4_shap_features": [FEATURE_COLS[i] for i in top4_idx],
    }

    with open(METRICS_PATH, "w", encoding="utf-8") as fh:
        json.dump(summary_payload, fh, indent=2)

    print(f"\nSaved metrics summary -> {METRICS_PATH}")
    print(f"Saved precomputed XAI -> {XAI_CACHE_PATH}")
    print("Top-4 SHAP features & interactions:")
    for item in top4_interactions:
        print(
            f"  {item['feature_name']} (colored by {item['partner_name']}, |r|={item['interaction_corr']:.3f})"
        )
    print("\nTraining & precomputation pipeline completed successfully!")


if __name__ == "__main__":
    main()
