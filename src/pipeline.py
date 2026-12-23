"""Shared leakage-free ML training, portable JSON/NPZ persistence, and XAI pipeline.

Zero-pickle architecture designed for cross-version Python (3.11 / 3.12 / 3.14) and
low-CPU Streamlit Community Cloud containers:
- XGBoost & PSO-XGBoost are saved/loaded using native XGBoost JSON (`save_model`/`load_model`).
- Precomputed splits, predictions, TreeSHAP matrices, and 1D-PDP/ICE grids are stored in a
  compressed NumPy archive (`models/precomputed_xai.npz`, `allow_pickle=False`) paired with
  `models/xai_meta.json` and `models/metrics_summary.json`.
- Lightweight scikit-learn baselines (SVR, KNN, DT, RF) are fit directly in memory on the
  160-row training split with `n_jobs=1` (~100 ms total, zero pickle errors, zero CPU spike).
"""

from __future__ import annotations

import json
import shutil
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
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
    FEATURE_META,
    METRICS_PATH,
    MODEL_ORDER,
    MODELS_DIR,
    PSO_XGB_JSON_PATH,
    RANDOM_STATE,
    REPO_ROOT,
    TARGET_COL,
    XAI_META_PATH,
    XAI_NPZ_PATH,
    XGB_JSON_PATH,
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

XGB_PARAMS: Dict[str, Any] = {
    "n_estimators": 150,
    "max_depth": 4,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
}

SKLEARN_MODEL_NAMES: Tuple[str, ...] = ("SVR", "KNN", "DT", "RF")


def _safe_key(name: str) -> str:
    return name.lower().replace("-", "_").replace(" ", "_")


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


def build_sklearn_models() -> Dict[str, Any]:
    """Instantiate the 4 lightweight scikit-learn baselines strictly with n_jobs=1."""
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
                ("model", KNeighborsRegressor(n_neighbors=5, weights="distance", n_jobs=1)),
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
            n_jobs=1,
        ),
    }


def build_xgboost_models() -> Dict[str, xgb.XGBRegressor]:
    """Instantiate XGBoost & PSO-XGBoost with locked hyperparameters and n_jobs=1."""
    return {
        "XGBoost": xgb.XGBRegressor(
            **XGB_PARAMS,
            random_state=RANDOM_STATE,
            n_jobs=1,
            verbosity=0,
        ),
        "PSO-XGBoost": xgb.XGBRegressor(
            **PSO_XGB_PARAMS,
            random_state=RANDOM_STATE,
            n_jobs=1,
            verbosity=0,
        ),
    }


def build_models() -> Dict[str, Any]:
    """Instantiate all 6 benchmark models with exact locked hyperparameters (n_jobs=1)."""
    models: Dict[str, Any] = {}
    models.update(build_sklearn_models())
    models.update(build_xgboost_models())
    return models


def load_or_fit_models_fast(
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> Dict[str, Any]:
    """Load XGBoost models from native JSON and fit the 4 tiny sklearn baselines in memory.

    - Zero `joblib.load()` or pickle calls.
    - Strictly `n_jobs=1` everywhere to prevent Streamlit Cloud CPU throttling.
    - Fits SVR, KNN, DT, RF on 160 rows in ~100 ms.
    """
    models: Dict[str, Any] = {}

    # 1. Load native JSON XGBoost models (zero pickle, ~5 ms)
    xgb_specs = [
        ("PSO-XGBoost", PSO_XGB_JSON_PATH, PSO_XGB_PARAMS),
        ("XGBoost", XGB_JSON_PATH, XGB_PARAMS),
    ]
    smoke_row = X_train.iloc[[0]]
    for name, json_path, params in xgb_specs:
        loaded_ok = False
        if json_path.exists():
            try:
                reg = xgb.XGBRegressor(
                    **params, random_state=RANDOM_STATE, n_jobs=1, verbosity=0
                )
                reg.load_model(str(json_path))
                reg.set_params(n_jobs=1)
                pred = np.asarray(reg.predict(smoke_row), dtype=float).ravel()
                if pred.size == 1 and np.isfinite(pred[0]):
                    models[name] = reg
                    loaded_ok = True
            except Exception:
                loaded_ok = False
        if not loaded_ok:
            reg = xgb.XGBRegressor(
                **params, random_state=RANDOM_STATE, n_jobs=1, verbosity=0
            )
            reg.fit(X_train, y_train)
            models[name] = reg

    # 2. Fit the 4 lightweight sklearn baselines directly in memory (160 rows, n_jobs=1)
    sk_models = build_sklearn_models()
    for name, est in sk_models.items():
        est.fit(X_train, y_train)
        models[name] = est

    return {name: models[name] for name in MODEL_ORDER}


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
    """Lazily import shap and construct a version-safe TreeSHAP explainer."""
    import shap

    try:
        return shap.TreeExplainer(pso_model)
    except Exception:
        pass
    try:
        return shap.TreeExplainer(pso_model.get_booster())
    except Exception:
        pass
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


def save_portable_artifacts(
    models: Dict[str, Any],
    metrics_summary: Dict[str, Any],
    precomputed_xai: Dict[str, Any],
) -> None:
    """Persist zero-pickle portable artifacts: XGBoost JSON, NPZ archive, and JSON metadata."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Native XGBoost JSON models
    models["PSO-XGBoost"].save_model(str(PSO_XGB_JSON_PATH))
    models["XGBoost"].save_model(str(XGB_JSON_PATH))

    # 2. Compressed NumPy archive (pure numeric arrays — readable with allow_pickle=False)
    npz_payload: Dict[str, np.ndarray] = {
        "X_train": precomputed_xai["X_train"].to_numpy(dtype=np.float64),
        "X_test": precomputed_xai["X_test"].to_numpy(dtype=np.float64),
        "X_train_index": np.asarray(precomputed_xai["X_train"].index.to_numpy(), dtype=np.int64),
        "X_test_index": np.asarray(precomputed_xai["X_test"].index.to_numpy(), dtype=np.int64),
        "y_train": np.asarray(precomputed_xai["y_train"].to_numpy(), dtype=np.float64),
        "y_test": np.asarray(precomputed_xai["y_test"].to_numpy(), dtype=np.float64),
        "expected_value": np.asarray([float(precomputed_xai["expected_value"])], dtype=np.float64),
        "shap_values_all": np.asarray(precomputed_xai["shap_values_all"], dtype=np.float64),
        "shap_values_test": np.asarray(precomputed_xai["shap_values_test"], dtype=np.float64),
        "mean_abs_shap": np.asarray(precomputed_xai["mean_abs_shap"], dtype=np.float64),
        "top4_idx": np.asarray(precomputed_xai["top4_idx"], dtype=np.int64),
    }

    for name in MODEL_ORDER:
        sk = _safe_key(name)
        npz_payload[f"preds_train_{sk}"] = np.asarray(
            precomputed_xai["preds_train"][name], dtype=np.float64
        )
        npz_payload[f"preds_test_{sk}"] = np.asarray(
            precomputed_xai["preds_test"][name], dtype=np.float64
        )

    for idx, feat in enumerate(FEATURE_COLS):
        pdp_item = precomputed_xai["pdp_ice"][feat]
        npz_payload[f"pdp_grid_{idx}"] = np.asarray(pdp_item["grid"], dtype=np.float64)
        npz_payload[f"pdp_avg_{idx}"] = np.asarray(pdp_item["average"], dtype=np.float64)
        npz_payload[f"pdp_ind_{idx}"] = np.asarray(pdp_item["individual"], dtype=np.float64)

    np.savez_compressed(str(XAI_NPZ_PATH), **npz_payload)

    # 3. Companion XAI JSON metadata (labels, interactions, scalar values)
    xai_meta = {
        "feature_cols": list(FEATURE_COLS),
        "target_col": TARGET_COL,
        "model_order": list(MODEL_ORDER),
        "expected_value": float(precomputed_xai["expected_value"]),
        "top4_idx": [int(i) for i in precomputed_xai["top4_idx"]],
        "top4_interactions": precomputed_xai["top4_interactions"],
    }
    with open(XAI_META_PATH, "w", encoding="utf-8") as fh:
        json.dump(xai_meta, fh, indent=2)

    # 4. Precomputed metrics summary JSON
    with open(METRICS_PATH, "w", encoding="utf-8") as fh:
        json.dump(metrics_summary, fh, indent=2)


def load_portable_xai(df_clean: pd.DataFrame) -> Optional[Dict[str, Any]]:
    """Load precomputed XAI arrays from `precomputed_xai.npz` + `xai_meta.json` (zero pickle)."""
    if not (XAI_NPZ_PATH.exists() and XAI_META_PATH.exists()):
        return None
    try:
        with open(XAI_META_PATH, "r", encoding="utf-8") as fh:
            meta = json.load(fh)

        feature_cols: List[str] = list(meta["feature_cols"])
        target_col: str = str(meta["target_col"])
        model_order: List[str] = list(meta["model_order"])

        with np.load(str(XAI_NPZ_PATH), allow_pickle=False) as data:
            train_idx = data["X_train_index"].tolist()
            test_idx = data["X_test_index"].tolist()

            X_train = pd.DataFrame(data["X_train"], index=train_idx, columns=feature_cols)
            X_test = pd.DataFrame(data["X_test"], index=test_idx, columns=feature_cols)
            y_train = pd.Series(data["y_train"], index=train_idx, name=target_col)
            y_test = pd.Series(data["y_test"], index=test_idx, name=target_col)

            preds_train = {
                name: np.asarray(data[f"preds_train_{_safe_key(name)}"], dtype=float)
                for name in model_order
            }
            preds_test = {
                name: np.asarray(data[f"preds_test_{_safe_key(name)}"], dtype=float)
                for name in model_order
            }

            pdp_ice: Dict[str, Dict[str, np.ndarray]] = {}
            for idx, feat in enumerate(feature_cols):
                pdp_ice[feat] = {
                    "grid": np.asarray(data[f"pdp_grid_{idx}"], dtype=float),
                    "average": np.asarray(data[f"pdp_avg_{idx}"], dtype=float),
                    "individual": np.asarray(data[f"pdp_ind_{idx}"], dtype=float),
                }

            return {
                "df_clean": df_clean,
                "X_train": X_train,
                "X_test": X_test,
                "y_train": y_train,
                "y_test": y_test,
                "preds_train": preds_train,
                "preds_test": preds_test,
                "expected_value": float(data["expected_value"].ravel()[0]),
                "shap_values_all": np.asarray(data["shap_values_all"], dtype=float),
                "shap_values_test": np.asarray(data["shap_values_test"], dtype=float),
                "mean_abs_shap": np.asarray(data["mean_abs_shap"], dtype=float),
                "top4_idx": [int(i) for i in data["top4_idx"].tolist()],
                "top4_interactions": meta["top4_interactions"],
                "pdp_ice": pdp_ice,
                "feature_cols": feature_cols,
                "target_col": target_col,
            }
    except Exception:
        return None


def train_and_compute_artifacts(
    df: Optional[pd.DataFrame] = None,
    verbose: bool = False,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any], pd.DataFrame]:
    """Train all 6 models (n_jobs=1) and compute metrics_summary + precomputed_xai."""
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

    # 5-fold CV strictly on training set (n_jobs=1 to avoid thread explosion)
    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    models = build_models()

    metrics_list: List[Dict[str, Any]] = []
    preds_train: Dict[str, np.ndarray] = {}
    preds_test: Dict[str, np.ndarray] = {}

    for name, model in models.items():
        cv_r2_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="r2", n_jobs=1)
        cv_neg_mse = cross_val_score(
            model, X_train, y_train, cv=cv, scoring="neg_mean_squared_error", n_jobs=1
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

    # Precompute median mix predictions for zero-ML-load Launch / Tutorial screen
    median_df = pd.DataFrame(
        [[float(FEATURE_META[f]["default"]) for f in FEATURE_COLS]], columns=FEATURE_COLS
    )
    default_median_preds = {
        name: round(float(models[name].predict(median_df)[0]), 4) for name in MODEL_ORDER
    }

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
        "default_median_preds": default_median_preds,
        "descriptive_stats": descriptive_stats,
        "pso_hyperparameters": dict(PSO_XGB_PARAMS),
        "shap_expected_value": round(float(expected_value), 4),
        "top4_shap_features": [FEATURE_COLS[i] for i in top4_idx],
    }

    return models, metrics_summary, precomputed_xai, df_clean
