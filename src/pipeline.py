"""Shared leakage-free ML training, evaluation, and XAI computation pipeline.

Single source of truth imported by both `train_models.py` (offline artifact export)
and `app.py` (automatic version-proof in-memory fallback when cross-version `.joblib`
loading fails, e.g., Windows Python 3.12 pickles loaded on Linux Python 3.14).
"""

from __future__ import annotations

import shutil
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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
    RANDOM_STATE,
    REPO_ROOT,
    TARGET_COL,
)

warnings.filterwarnings("ignore")

PSO_XGB_PARAMS: Dict[str, Any] = {
    "n_estimators": 305,
    "max_depth": 5,
    "learning_rate": 0.1564,
    "subsample": 0.9162,
    "colsample_bytree": 0.6897,
    "reg_alpha": 1.1388,
    "reg_lambda": 1.05,
}


def locate_and_prepare_dataset(copy_if_fallback: bool = True) -> Path:
    """Locate `data/dataset for machine learning.csv` or fall back to any CSV with CS."""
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
                    if copy_if_fallback:
                        try:
                            DATA_DIR.mkdir(parents=True, exist_ok=True)
                            shutil.copy2(candidate, DATA_PATH)
                            return DATA_PATH
                        except OSError:
                            return candidate
                    return candidate
            except Exception:
                continue

    raise FileNotFoundError(
        f"Could not locate '{DATA_PATH}' or any CSV containing {ALL_COLS}."
    )


def load_and_clean_dataset(csv_path: Optional[Path] = None) -> pd.DataFrame:
    """Clean column whitespace, drop empty rows/cols, coerce numeric, verify shape."""
    path = csv_path if csv_path is not None else locate_and_prepare_dataset(copy_if_fallback=False)
    df = pd.read_csv(path)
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
    """Instantiate all 6 benchmark models with exact locked hyperparameters."""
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
            **PSO_XGB_PARAMS,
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


def build_shap_explainer(pso_model: Any, background_X: pd.DataFrame) -> Any:
    """Construct a TreeSHAP explainer with version-safe fallbacks across XGBoost/SHAP releases."""
    try:
        return shap.TreeExplainer(pso_model)
    except Exception:
        pass
    try:
        return shap.TreeExplainer(pso_model.get_booster())
    except Exception:
        pass
    # Ultimate version-proof fallback using model-agnostic Exact/Permutation explainer
    return shap.Explainer(pso_model.predict, background_X)


def compute_shap_values_matrix(explainer: Any, X_df: pd.DataFrame) -> Tuple[float, np.ndarray]:
    """Compute (expected_value, shap_matrix) cleanly across TreeExplainer and generic Explainer."""
    if hasattr(explainer, "shap_values") and hasattr(explainer, "expected_value"):
        try:
            vals = np.asarray(explainer.shap_values(X_df), dtype=float)
            exp_val = safe_float_expected_value(explainer.expected_value)
            return exp_val, vals
        except Exception:
            pass
    exp = explainer(X_df)
    vals = np.asarray(exp.values, dtype=float)
    exp_val = safe_float_expected_value(exp.base_values)
    return exp_val, vals


def train_and_compute_artifacts(
    df: Optional[pd.DataFrame] = None,
    verbose: bool = False,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any], pd.DataFrame]:
    """Train all 6 models and compute metrics_summary + precomputed_xai in memory.

    Returns:
        (models, metrics_summary, precomputed_xai, df_clean)
    """
    df_clean = df.copy() if df is not None else load_and_clean_dataset()

    X = df_clean[FEATURE_COLS].copy()
    y = df_clean[TARGET_COL].copy()

    # Table 1 descriptive statistics
    desc = df_clean.describe().T[["count", "mean", "std", "min", "25%", "50%", "75%", "max"]]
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
    if verbose:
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

        y_pred_tr = np.asarray(model.predict(X_train), dtype=float)
        y_pred_te = np.asarray(model.predict(X_test), dtype=float)
        preds_train[name] = y_pred_tr
        preds_test[name] = y_pred_te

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

        if verbose:
            print(
                f"  [{name:11s}] Train R²={tr_r2:.4f} | CV R²={cv_r2_scores.mean():.4f}±{cv_r2_scores.std():.4f} "
                f"| Test R²={te_r2:.4f} | Test RMSE={te_rmse:.4f} | Test MAE={te_mae:.4f} | {diagnosis}"
            )

    metrics_list.sort(key=lambda r: r["Test_R2"], reverse=True)
    metrics_by_model = {row["Model"]: row for row in metrics_list}

    # Global TreeSHAP + Top-4 interactions + 1D-PDP/ICE grids on PSO-XGBoost
    if verbose:
        print("\nComputing TreeSHAP, 1D-PDP/ICE grids, and interaction partners...")

    pso_model = models["PSO-XGBoost"]
    explainer = build_shap_explainer(pso_model, X_train)
    expected_value, shap_values_all = compute_shap_values_matrix(explainer, X)
    _, shap_values_test = compute_shap_values_matrix(explainer, X_test)
    mean_abs_shap = np.abs(shap_values_all).mean(axis=0)

    top4_idx = [int(i) for i in np.argsort(mean_abs_shap)[::-1][:4]]
    top4_interactions: List[Dict[str, Any]] = []
    for f_idx in top4_idx:
        f_name = FEATURE_COLS[f_idx]
        corrs: List[float] = []
        for j, col_name in enumerate(FEATURE_COLS):
            if j == f_idx:
                corrs.append(-1.0)
            else:
                x_col = X[col_name].to_numpy(dtype=float)
                s_col = shap_values_all[:, f_idx]
                if np.std(x_col) < 1e-12 or np.std(s_col) < 1e-12:
                    corrs.append(0.0)
                else:
                    c_val = np.corrcoef(x_col, s_col)[0, 1]
                    corrs.append(0.0 if not np.isfinite(c_val) else abs(float(c_val)))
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

    # 1D-PDP & ICE grids (grid_resolution=35), safe across all scikit-learn versions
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

    precomputed_xai: Dict[str, Any] = {
        "df_clean": df_clean,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "preds_train": preds_train,
        "preds_test": preds_test,
        "expected_value": float(expected_value),
        "shap_values_all": shap_values_all,
        "shap_values_test": shap_values_test,
        "mean_abs_shap": mean_abs_shap,
        "top4_idx": top4_idx,
        "top4_interactions": top4_interactions,
        "pdp_ice": pdp_ice,
        "feature_cols": list(FEATURE_COLS),
        "target_col": TARGET_COL,
    }

    metrics_summary: Dict[str, Any] = {
        "dataset": {
            "n_samples": int(len(df_clean)),
            "n_features": int(len(FEATURE_COLS)),
            "n_train": int(len(X_train)),
            "n_test": int(len(X_test)),
            "test_size": 0.20,
            "cv_folds": 5,
            "random_state": RANDOM_STATE,
            "features": list(FEATURE_COLS),
            "target": TARGET_COL,
        },
        "best_model": metrics_list[0]["Model"],
        "models_ranked": metrics_list,
        "models_by_name": metrics_by_model,
        "descriptive_stats": descriptive_stats,
        "pso_hyperparameters": dict(PSO_XGB_PARAMS),
        "shap_expected_value": round(float(expected_value), 4),
        "top4_shap_features": [FEATURE_COLS[i] for i in top4_idx],
    }

    return models, metrics_summary, precomputed_xai, df_clean
