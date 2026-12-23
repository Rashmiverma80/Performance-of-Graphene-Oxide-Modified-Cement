"""Configuration, feature metadata, exact dataset bounds, and colorblind-safe palettes."""

from pathlib import Path
from typing import Any, Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
DATA_PATH = DATA_DIR / "dataset for machine learning.csv"
MODELS_DIR = REPO_ROOT / "models"
METRICS_PATH = MODELS_DIR / "metrics_summary.json"
PSO_XGB_JSON_PATH = MODELS_DIR / "pso_xgboost.json"
XGB_JSON_PATH = MODELS_DIR / "xgboost.json"
XAI_NPZ_PATH = MODELS_DIR / "precomputed_xai.npz"
XAI_META_PATH = MODELS_DIR / "xai_meta.json"

RANDOM_STATE = 42
TARGET_COL = "CS"
FEATURE_COLS: List[str] = ["SC", "GD", "GT", "GC", "w/b", "US", "CA"]
ALL_COLS: List[str] = FEATURE_COLS + [TARGET_COL]

# Exact dataset bounds and medians (200-sample GO-modified concrete dataset)
FEATURE_META: Dict[str, Dict[str, Any]] = {
    "SC": {
        "short": "SC",
        "name": "Sand-to-Cement Ratio",
        "label": "SC — Sand-to-Cement Ratio",
        "unit": "ratio",
        "min": 0.000,
        "max": 3.000,
        "default": 1.690,
        "step": 0.01,
        "format": "%.2f",
        "description": "Mass ratio of fine aggregate (sand) to cementitious binder (0 for paste, up to 3 for mortar/concrete).",
    },
    "GD": {
        "short": "GD",
        "name": "GO Lateral Diameter",
        "label": "GD — GO Lateral Diameter",
        "unit": "µm",
        "min": 0.072,
        "max": 50.000,
        "default": 2.000,
        "step": 0.01,
        "format": "%.3f",
        "description": "Average lateral sheet size (diameter) of graphene oxide nanosheets in micrometers.",
    },
    "GT": {
        "short": "GT",
        "name": "GO Nanosheet Thickness",
        "label": "GT — GO Sheet Thickness",
        "unit": "nm",
        "min": 0.700,
        "max": 27.600,
        "default": 2.000,
        "step": 0.05,
        "format": "%.2f",
        "description": "Average thickness of graphene oxide nanosheets in nanometers.",
    },
    "GC": {
        "short": "GC",
        "name": "GO Dosage Content",
        "label": "GC — GO Content",
        "unit": "wt.%",
        "min": 0.000,
        "max": 6.400,
        "default": 0.050,
        "step": 0.005,
        "format": "%.3f",
        "description": "Graphene oxide dosage as a weight percentage of cementitious binder.",
    },
    "w/b": {
        "short": "w/b",
        "name": "Water-to-Binder Ratio",
        "label": "w/b — Water-to-Binder Ratio",
        "unit": "ratio",
        "min": 0.200,
        "max": 0.720,
        "default": 0.400,
        "step": 0.01,
        "format": "%.2f",
        "description": "Mass ratio of mixing water to total cementitious binder.",
    },
    "US": {
        "short": "US",
        "name": "Ultrasonication Duration",
        "label": "US — Ultrasonication Time",
        "unit": "h",
        "min": 0.000,
        "max": 3.000,
        "default": 0.500,
        "step": 0.05,
        "format": "%.2f",
        "description": "Ultrasonication dispersion duration (hours) applied to GO suspension before mixing.",
    },
    "CA": {
        "short": "CA",
        "name": "Curing Age",
        "label": "CA — Curing Age",
        "unit": "days",
        "min": 1.000,
        "max": 90.000,
        "default": 28.000,
        "step": 1.0,
        "format": "%.0f",
        "description": "Hydration and moist curing duration in days prior to compressive strength testing.",
    },
}

TARGET_META: Dict[str, Any] = {
    "short": "CS",
    "name": "Compressive Strength",
    "unit": "MPa",
    "min": 14.60,
    "max": 94.30,
    "median": 47.20,
    "mean": 47.3805,
    "sd": 18.1938,
}

# Models in benchmark performance order & canonical notebook order
MODEL_ORDER: List[str] = ["PSO-XGBoost", "XGBoost", "RF", "DT", "KNN", "SVR"]
NOTEBOOK_MODEL_ORDER: List[str] = ["SVR", "KNN", "DT", "RF", "XGBoost", "PSO-XGBoost"]

MODEL_FILES: Dict[str, str] = {
    "PSO-XGBoost": "pso_xgboost.joblib",
    "XGBoost": "xgboost.joblib",
    "RF": "rf.joblib",
    "DT": "dt.joblib",
    "KNN": "knn_pipeline.joblib",
    "SVR": "svr_pipeline.joblib",
}

MODEL_DESCRIPTIONS: Dict[str, str] = {
    "PSO-XGBoost": "Particle Swarm-Optimized Extreme Gradient Boosting (7 tuned hyperparameters via 5-fold Train CV)",
    "XGBoost": "Baseline Extreme Gradient Boosting Regressor (150 trees, depth 4, lr 0.05)",
    "RF": "Random Forest Regressor (200 trees, depth 8, min_samples_leaf 2)",
    "DT": "CART Decision Tree Regressor (max_depth 5, min_samples_leaf 3)",
    "KNN": "Distance-Weighted K-Nearest Neighbors with StandardScaler Pipeline (k = 5)",
    "SVR": "RBF Support Vector Regression with StandardScaler Pipeline (C = 100, ε = 0.1)",
}

# Colorblind-safe Okabe-Ito publication palette (ZERO red-green pairs)
MODEL_COLORS: Dict[str, str] = {
    "SVR": "#5D6D7E",
    "KNN": "#56B4E9",
    "DT": "#CC79A7",
    "RF": "#E69F00",
    "XGBoost": "#0072B2",
    "PSO-XGBoost": "#D55E00",
}

MODEL_MARKERS: Dict[str, str] = {
    "SVR": "o",
    "KNN": "s",
    "DT": "^",
    "RF": "D",
    "XGBoost": "P",
    "PSO-XGBoost": "*",
}

# Colorblind-safe directional SHAP/LIME accents
SHAP_POS_LIGHT = "#0072B2"
SHAP_NEG_LIGHT = "#D55E00"
SHAP_POS_DARK = "#38BDF8"
SHAP_NEG_DARK = "#FB923C"

# Tab navigation identifiers
TABS: List[Dict[str, str]] = [
    {"id": "Live Predictor", "label": "Live Predictor", "icon": "⚡", "desc": "Real-time CS Prediction & What-If"},
    {"id": "Benchmarking", "label": "Benchmarking", "icon": "📊", "desc": "6-Model Parity, REC & Taylor Diagnostics"},
    {"id": "XAI Lab", "label": "XAI Lab", "icon": "🔬", "desc": "TreeSHAP, LIME & 1D-PDP/ICE"},
    {"id": "Dataset Explorer", "label": "Dataset Explorer", "icon": "🗂️", "desc": "200-Sample Data, Stats, Correlation & KDE"},
]


def classify_strength(cs_mpa: float) -> Tuple[str, str]:
    """Return engineering concrete strength class label and badge tone."""
    if cs_mpa >= 70.0:
        return "Ultra-High Strength (≥70 MPa)", "teal"
    if cs_mpa >= 55.0:
        return "High-Strength Structural (55–70 MPa)", "blue"
    if cs_mpa >= 40.0:
        return "Standard Structural (40–55 MPa)", "amber"
    return "Early-Age / Normal Grade (<40 MPa)", "slate"
