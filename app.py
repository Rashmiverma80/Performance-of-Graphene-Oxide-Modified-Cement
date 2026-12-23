"""GO-Concrete CS Lab — Publication-Grade Compressive Strength Predictor & XAI Platform.

Clean, restrained scientific web application backed by zero-pickle portable artifacts:
- Native XGBoost JSON models (`pso_xgboost.json`, `xgboost.json`)
- Portable compressed NumPy archive (`precomputed_xai.npz`, `allow_pickle=False`)
- Precomputed generalization metrics (`metrics_summary.json`)
- Single-threaded (`n_jobs=1`) lightweight sklearn baselines & lazy TreeSHAP / LIME explainers
"""

from __future__ import annotations

import importlib
import json
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import streamlit as st

import src.config as _src_config

# Guard against Streamlit Community Cloud hot-reloads keeping stale submodules in sys.modules
if not hasattr(_src_config, "XAI_NPZ_PATH"):
    importlib.reload(_src_config)

import src.pipeline as _src_pipeline

if not hasattr(_src_pipeline, "load_or_fit_models_fast"):
    importlib.reload(_src_pipeline)

from src.config import (
    DATA_PATH,
    FEATURE_COLS,
    FEATURE_META,
    METRICS_PATH,
    MODEL_DESCRIPTIONS,
    MODEL_ORDER,
    RANDOM_STATE,
    TARGET_COL,
    TARGET_META,
    classify_strength,
)
from src.pipeline import (
    build_shap_explainer,
    compute_shap_values_matrix,
    load_and_clean_dataset,
    load_or_fit_models_fast,
    load_portable_xai,
    train_and_compute_artifacts,
)
from src.plots import (
    make_6model_comparison_plotly,
    make_6model_comparison_png,
    make_correlation_heatmap_png,
    make_kde_grid_png,
    make_lime_bar_png,
    make_live_shap_waterfall_plotly,
    make_live_shap_waterfall_png,
    make_parallel_coordinates_plotly,
    make_parity_grid_png,
    make_pdp_ice_grid_png,
    make_rec_curves_plotly,
    make_rec_curves_png,
    make_shap_beeswarm_png,
    make_shap_global_bar_plotly,
    make_shap_global_bar_png,
    make_shap_top4_interactions_png,
    make_taylor_diagram_png,
    make_whatif_sensitivity_plotly,
    make_whatif_sensitivity_png,
)
from src.theme import get_theme_css, render_html

# ------------------------------------------------------------------------------
# PAGE CONFIG
# ------------------------------------------------------------------------------
st.set_page_config(
    page_title="GO-Concrete CS Lab",
    page_icon="🧪",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ------------------------------------------------------------------------------
# ZERO-PICKLE, SINGLE-THREADED CACHED LOADERS & LAZY EXPLAINERS
# ------------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_dataset() -> pd.DataFrame:
    """Load and clean the 200-sample GO-modified concrete dataset."""
    return load_and_clean_dataset(DATA_PATH if DATA_PATH.exists() else None)


@st.cache_data(show_spinner=False)
def load_metrics_summary() -> Dict[str, Any]:
    """Load precomputed Train/CV/Test metrics from JSON (never runs CV on boot)."""
    if METRICS_PATH.exists():
        with open(METRICS_PATH, "r", encoding="utf-8") as fh:
            return json.load(fh)
    return _fallback_full_bundle()["metrics"]


@st.cache_resource(show_spinner=False)
def _fallback_full_bundle() -> Dict[str, Any]:
    """Self-healing single-threaded fallback only if portable JSON/NPZ artifacts are missing."""
    df = load_dataset()
    models, metrics, xai, df_clean = train_and_compute_artifacts(df=df, verbose=False)
    return {"models": models, "metrics": metrics, "xai": xai, "df": df_clean}


@st.cache_resource(show_spinner=False)
def load_precomputed_xai() -> Dict[str, Any]:
    """Load global SHAP, 1D-PDP/ICE grids, splits & predictions from portable NPZ/JSON."""
    df = load_dataset()
    xai = load_portable_xai(df)
    if xai is not None:
        return xai
    return _fallback_full_bundle()["xai"]


@st.cache_resource(show_spinner=False)
def load_all_models() -> Dict[str, Any]:
    """Load XGBoost models from native JSON and fit 4 tiny sklearn baselines (n_jobs=1)."""
    xai = load_precomputed_xai()
    return load_or_fit_models_fast(xai["X_train"], xai["y_train"])


@st.cache_resource(show_spinner=False)
def get_tree_explainer() -> Any:
    """Lazily initialize & cache TreeSHAP explainer on demand."""
    models = load_all_models()
    xai = load_precomputed_xai()
    return build_shap_explainer(models["PSO-XGBoost"], xai["X_train"])


@st.cache_resource(show_spinner=False)
def get_lime_explainer() -> Any:
    """Lazily import & initialize LIME tabular explainer ONLY when Specimen Audit opens."""
    from lime.lime_tabular import LimeTabularExplainer

    xai = load_precomputed_xai()
    return LimeTabularExplainer(
        training_data=xai["X_train"].to_numpy(dtype=float),
        feature_names=FEATURE_COLS,
        mode="regression",
        random_state=RANDOM_STATE,
    )


@st.cache_data(show_spinner=False)
def compute_lime_for_test_specimen(specimen_pos: int) -> List[Tuple[str, float]]:
    """Compute and cache LIME local surrogate weights for a held-out test specimen."""
    xai = load_precomputed_xai()
    models = load_all_models()
    lime_exp = get_lime_explainer()
    row_vals = xai["X_test"].iloc[specimen_pos].to_numpy(dtype=float)
    pso = models["PSO-XGBoost"]

    def _predict_fn(arr: np.ndarray) -> np.ndarray:
        return np.asarray(pso.predict(pd.DataFrame(arr, columns=FEATURE_COLS)), dtype=float)

    explanation = lime_exp.explain_instance(
        row_vals, _predict_fn, num_features=len(FEATURE_COLS)
    )
    return [(str(k), float(v)) for k, v in explanation.as_list()]


@st.cache_data(show_spinner=False)
def cached_parity_png(split_key: str, show_band: bool, dark: bool) -> bytes:
    xai = load_precomputed_xai()
    if split_key == "Training (n = 160)":
        return make_parity_grid_png(
            xai["y_train"], xai["preds_train"], "Training", show_band, dark
        )
    return make_parity_grid_png(
        xai["y_test"], xai["preds_test"], "Unseen Testing", show_band, dark
    )


@st.cache_data(show_spinner=False)
def cached_taylor_png(dark: bool) -> bytes:
    xai = load_precomputed_xai()
    return make_taylor_diagram_png(
        xai["y_train"], xai["preds_train"], xai["y_test"], xai["preds_test"], dark
    )


@st.cache_data(show_spinner=False)
def cached_beeswarm_png(dark: bool) -> bytes:
    xai = load_precomputed_xai()
    return make_shap_beeswarm_png(
        xai["shap_values_all"], xai["df_clean"][FEATURE_COLS], dark
    )


@st.cache_data(show_spinner=False)
def cached_top4_interactions_png(dark: bool) -> bytes:
    xai = load_precomputed_xai()
    return make_shap_top4_interactions_png(
        xai["shap_values_all"],
        xai["df_clean"][FEATURE_COLS],
        xai["top4_interactions"],
        dark,
    )


@st.cache_data(show_spinner=False)
def cached_pdp_ice_png(show_ice: bool, dark: bool) -> bytes:
    xai = load_precomputed_xai()
    return make_pdp_ice_grid_png(xai["pdp_ice"], FEATURE_COLS, show_ice, dark)


@st.cache_data(show_spinner=False)
def cached_corr_png(dark: bool) -> bytes:
    df = load_dataset()
    return make_correlation_heatmap_png(df, dark)


@st.cache_data(show_spinner=False)
def cached_kde_png(dark: bool) -> bytes:
    df = load_dataset()
    return make_kde_grid_png(df, FEATURE_COLS, dark)


# ------------------------------------------------------------------------------
# SESSION STATE, PRESETS & SYNCED SLIDER CALLBACKS
# ------------------------------------------------------------------------------
PRESET_OPTIONS = [
    "Dataset Median",
    "High-Strength Example",
    "Low-GO Example",
    "Random Unseen Test Specimen",
]


def init_session_state() -> None:
    defaults: Dict[str, Any] = {
        "dark_mode": True,
        "active_model": "PSO-XGBoost",
        "mix_preset": "Dataset Median",
        "show_parity_band": True,
        "parity_split": "Unseen Testing (n = 40)",
        "pdp_show_ice": True,
        "whatif_feat": "w/b",
        "batch_results_df": None,
        "preset_rng_seed": 7,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

    if "mix_vals" not in st.session_state:
        st.session_state["mix_vals"] = {
            f: float(FEATURE_META[f]["default"]) for f in FEATURE_COLS
        }

    for f in FEATURE_COLS:
        val = float(st.session_state["mix_vals"][f])
        if f"slider_{f}" not in st.session_state:
            st.session_state[f"slider_{f}"] = val
        if f"num_{f}" not in st.session_state:
            st.session_state[f"num_{f}"] = val


def _apply_mix_dict(values: Dict[str, float]) -> None:
    for f in FEATURE_COLS:
        lo, hi = float(FEATURE_META[f]["min"]), float(FEATURE_META[f]["max"])
        v = float(np.clip(float(values[f]), lo, hi))
        st.session_state["mix_vals"][f] = v
        st.session_state[f"slider_{f}"] = v
        st.session_state[f"num_{f}"] = v


def _sync_from_slider(feat: str) -> None:
    val = float(st.session_state[f"slider_{feat}"])
    st.session_state[f"num_{feat}"] = val
    st.session_state["mix_vals"][feat] = val


def _sync_from_num(feat: str) -> None:
    val = float(st.session_state[f"num_{feat}"])
    st.session_state[f"slider_{feat}"] = val
    st.session_state["mix_vals"][feat] = val


def _reset_to_median() -> None:
    st.session_state["mix_preset"] = "Dataset Median"
    _apply_mix_dict({f: float(FEATURE_META[f]["default"]) for f in FEATURE_COLS})


def _on_preset_change() -> None:
    preset = st.session_state["mix_preset"]
    xai = load_precomputed_xai()
    if preset == "Dataset Median":
        _apply_mix_dict({f: float(FEATURE_META[f]["default"]) for f in FEATURE_COLS})
    elif preset == "High-Strength Example":
        top_pos = int(np.argmax(xai["y_train"].to_numpy(dtype=float)))
        row = xai["X_train"].iloc[top_pos]
        _apply_mix_dict({f: float(row[f]) for f in FEATURE_COLS})
    elif preset == "Low-GO Example":
        X_tr = xai["X_train"]
        low_gc = X_tr.sort_values(by=["GC", "CA"], ascending=[True, False]).iloc[0]
        _apply_mix_dict({f: float(low_gc[f]) for f in FEATURE_COLS})
    elif preset == "Random Unseen Test Specimen":
        st.session_state["preset_rng_seed"] += 1
        rng = np.random.default_rng(st.session_state["preset_rng_seed"])
        idx = int(rng.integers(0, len(xai["X_test"])))
        row = xai["X_test"].iloc[idx]
        _apply_mix_dict({f: float(row[f]) for f in FEATURE_COLS})


# ------------------------------------------------------------------------------
# DOMAIN ENVELOPE & DATA HELPERS
# ------------------------------------------------------------------------------
def predict_all_models(
    models: Dict[str, Any], input_dict: Dict[str, float]
) -> Dict[str, float]:
    """Run inference across all 6 models for the current mix vector."""
    row_df = pd.DataFrame([[input_dict[f] for f in FEATURE_COLS]], columns=FEATURE_COLS)
    return {name: float(models[name].predict(row_df)[0]) for name in MODEL_ORDER}


def evaluate_training_envelope(
    X_train: pd.DataFrame, input_dict: Dict[str, float]
) -> Tuple[str, bool, float, List[str]]:
    """Compute standardized nearest-neighbor distance and min/max boundary status."""
    X_arr = X_train[FEATURE_COLS].to_numpy(dtype=float)
    mu = X_arr.mean(axis=0)
    sd = np.where(X_arr.std(axis=0) > 1e-9, X_arr.std(axis=0), 1.0)
    z_train = (X_arr - mu) / sd
    z_cur = (np.array([input_dict[f] for f in FEATURE_COLS], dtype=float) - mu) / sd
    dists = np.linalg.norm(z_train - z_cur, axis=1)
    nn_dist = float(np.min(dists))

    out_of_train_range: List[str] = []
    for f in FEATURE_COLS:
        lo_tr = float(X_train[f].min())
        hi_tr = float(X_train[f].max())
        v = input_dict[f]
        if v < lo_tr - 1e-9 or v > hi_tr + 1e-9:
            out_of_train_range.append(f)

    if out_of_train_range or nn_dist > 2.2:
        return "Extrapolating", False, nn_dist, out_of_train_range
    return "Inside Envelope", True, nn_dist, out_of_train_range


def filter_dataframe_by_query(df: pd.DataFrame, query: str) -> pd.DataFrame:
    """Filter dataset by numeric comparison (e.g., CS > 70, CA = 28) or substring."""
    q = (query or "").strip()
    if not q:
        return df

    for op in [">=", "<=", "!=", "=", ">", "<"]:
        if op in q:
            parts = q.split(op, 1)
            col_cand = parts[0].strip()
            val_str = parts[1].strip()
            matched_col = next(
                (c for c in df.columns if c.lower() == col_cand.lower()), None
            )
            if matched_col is not None:
                try:
                    num = float(val_str)
                    s = df[matched_col]
                    if op == ">=":
                        return df[s >= num]
                    if op == "<=":
                        return df[s <= num]
                    if op == "!=":
                        return df[s != num]
                    if op == "=":
                        return df[np.isclose(s, num, atol=1e-4)]
                    if op == ">":
                        return df[s > num]
                    if op == "<":
                        return df[s < num]
                except ValueError:
                    pass

    ql = q.lower()
    mask = df.astype(str).apply(lambda r: ql in " ".join(r.to_numpy()).lower(), axis=1)
    idx_mask = df.index.astype(str).str.contains(ql, regex=False)
    return df[mask | idx_mask]


# ------------------------------------------------------------------------------
# METHODOLOGY & GUIDE DIALOG (WITH POPOVER FALLBACK)
# ------------------------------------------------------------------------------
def _render_guide_body(metrics: Dict[str, Any]) -> None:
    best = metrics["models_ranked"][0]
    ds = metrics["dataset"]
    st.markdown(
        f"""
**Dataset & Protocol**
- **{ds['n_samples']} samples** (172 literature + 28 experimental) across 7 mix parameters (`SC`, `GD`, `GT`, `GC`, `w/b`, `US`, `CA`) predicting compressive strength (`CS`, MPa).
- Strict **leakage-free 80/20 split** ({ds['n_train']} training / {ds['n_test']} unseen holdout test, `random_state=42`).
- **5-fold cross-validation** evaluated strictly on the {ds['n_train']} training samples; scaling pipelines fit inside each fold.

**Lead Model — {best['Model']}**
- Unseen Test $R^2$ = `{best['Test_R2']:.4f}` · Test RMSE = `{best['Test_RMSE']:.4f} MPa` · Test MAE = `{best['Test_MAE']:.4f} MPa`
- 5-Fold CV $R^2$ = `{best['CV_R2_Mean']:.4f} ± {best['CV_R2_Std']:.4f}` · Fit Diagnosis: **{best['Fit_Diagnosis']}**

**How to Use This Platform**
1. **Sidebar**: Select a preset or tune the 7 mix parameters within exact experimental bounds.
2. **Predict**: Inspect predicted CS, compare all 6 models, review live TreeSHAP attributions, run 1D sensitivity curves, or score batch CSV files.
3. **Benchmarks**: Audit generalization metrics, parity plots (±20% band), REC curves, and 2-panel Taylor diagrams.
4. **Explainability**: Explore global TreeSHAP rankings, Top-4 interactions, 1D-PDP/ICE grids, and per-specimen SHAP + LIME audits on the 40 unseen test specimens.
5. **Dataset**: Filter raw records, export Table 1 descriptive statistics, inspect Pearson correlations, and brush parallel coordinates.
"""
    )


if hasattr(st, "dialog"):

    @st.dialog("Methodology & Guide", width="large")
    def _open_guide_dialog(metrics: Dict[str, Any]) -> None:
        _render_guide_body(metrics)


# ------------------------------------------------------------------------------
# TAB 1 — PREDICT
# ------------------------------------------------------------------------------
def render_tab_predict(
    models: Dict[str, Any],
    metrics: Dict[str, Any],
    xai: Dict[str, Any],
    df: pd.DataFrame,
    dark: bool,
) -> None:
    input_vals = st.session_state["mix_vals"]
    preds = predict_all_models(models, input_vals)
    median_cs = float(TARGET_META["median"])

    # TOP ROW: 3 EQUAL-HEIGHT NATIVE BORDERED KPI CARDS
    c1, c2, c3 = st.columns(3, gap="medium")

    with c2:
        with st.container(border=True, height=230):
            render_html('<div class="go-card-label">Model Accuracy</div>')
            active_model = st.selectbox(
                "Prediction Model",
                options=MODEL_ORDER,
                key="active_model",
                label_visibility="collapsed",
            )
            m = metrics["models_by_name"][active_model]
            render_html(
                f"""
                <div class="go-kv-row"><span class="go-kv-k">Test R²</span><span class="go-kv-v">{m['Test_R2']:.4f}</span></div>
                <div class="go-kv-row"><span class="go-kv-k">Test RMSE / MAE</span><span class="go-kv-v">{m['Test_RMSE']:.2f} / {m['Test_MAE']:.2f} MPa</span></div>
                <div class="go-kv-row"><span class="go-kv-k">5-Fold CV R²</span><span class="go-kv-v">{m['CV_R2_Mean']:.4f} ± {m['CV_R2_Std']:.4f}</span></div>
                """
            )

    active_cs = preds[active_model]
    delta_med = active_cs - median_cs
    delta_cls = "go-delta-pos" if delta_med >= 0 else "go-delta-neg"
    strength_cls, _ = classify_strength(active_cs)

    with c1:
        with st.container(border=True, height=230):
            render_html(
                f"""
                <div class="go-card-label">Predicted Compressive Strength</div>
                <div class="go-hero-number">{active_cs:.2f} <span class="go-hero-unit">MPa</span></div>
                <div class="{delta_cls}">{delta_med:+.2f} MPa vs. median ({median_cs:.2f} MPa)</div>
                <div style="margin-top:12px;">
                    <div class="go-kv-row"><span class="go-kv-k">Active Model</span><span class="go-kv-v">{active_model}</span></div>
                    <div class="go-kv-row"><span class="go-kv-k">Strength Class</span><span class="go-kv-v" style="font-size:0.75rem;">{strength_cls}</span></div>
                </div>
                """
            )

    env_label, env_ok, nn_dist, out_cols = evaluate_training_envelope(
        xai["X_train"], input_vals
    )
    tag_cls = "go-status-ok" if env_ok else "go-status-warn"
    env_note = (
        f"Nearest train dist: {nn_dist:.2f} σ"
        if not out_cols
        else f"Outside train range: {', '.join(out_cols)}"
    )

    with c3:
        with st.container(border=True, height=230):
            render_html(
                f"""
                <div class="go-card-label">Training Envelope Check</div>
                <span class="go-status-tag {tag_cls}">{env_label}</span>
                <div class="go-kv-row"><span class="go-kv-k">Proximity</span><span class="go-kv-v" style="font-size:0.76rem;">{env_note}</span></div>
                <div class="go-kv-row"><span class="go-kv-k">w/b · GC</span><span class="go-kv-v">{input_vals['w/b']:.2f} · {input_vals['GC']:.3f} wt.%</span></div>
                <div class="go-kv-row"><span class="go-kv-k">CA · SC</span><span class="go-kv-v">{input_vals['CA']:.0f} d · {input_vals['SC']:.2f}</span></div>
                """
            )

    # MIDDLE ROW: 6-MODEL COMPARISON + LIVE TREESHAP WATERFALL
    m_left, m_right = st.columns(2, gap="medium")

    with m_left:
        with st.container(border=True):
            h1, h2 = st.columns([7.5, 2.5], vertical_alignment="center")
            with h1:
                render_html(
                    '<div class="go-panel-title">6-Model Live Comparison</div>'
                    '<div class="go-panel-sub">Active model accented against remaining benchmarks</div>'
                )
            with h2:
                png_6m = make_6model_comparison_png(preds, active_model, median_cs, dark)
                st.download_button(
                    "PNG",
                    data=png_6m,
                    file_name="GO_Concrete_6Model_Comparison_300dpi.png",
                    mime="image/png",
                    key="dl_6model_png",
                    width="stretch",
                )
            fig_6m = make_6model_comparison_plotly(preds, active_model, median_cs, dark)
            st.plotly_chart(fig_6m, width="stretch", theme=None)

    with m_right:
        with st.container(border=True):
            explainer = get_tree_explainer()
            x_cur_df = pd.DataFrame(
                [[input_vals[f] for f in FEATURE_COLS]], columns=FEATURE_COLS
            )
            _, cur_shap_mat = compute_shap_values_matrix(explainer, x_cur_df)
            cur_shap = cur_shap_mat.ravel()
            base_val = float(xai["expected_value"])
            pso_pred = preds["PSO-XGBoost"]
            cur_vals_list = [input_vals[f] for f in FEATURE_COLS]

            h1, h2 = st.columns([7.5, 2.5], vertical_alignment="center")
            with h1:
                render_html(
                    '<div class="go-panel-title">Local Feature Contribution (SHAP)</div>'
                    f'<div class="go-panel-sub">PSO-XGBoost: E[f(X)] = {base_val:.2f} MPa → {pso_pred:.2f} MPa</div>'
                )
            with h2:
                png_wf = make_live_shap_waterfall_png(
                    cur_shap, FEATURE_COLS, cur_vals_list, base_val, pso_pred, dark
                )
                st.download_button(
                    "PNG",
                    data=png_wf,
                    file_name="GO_Concrete_Local_SHAP_Waterfall_300dpi.png",
                    mime="image/png",
                    key="dl_local_shap_png",
                    width="stretch",
                )
            fig_wf = make_live_shap_waterfall_plotly(
                cur_shap, FEATURE_COLS, cur_vals_list, base_val, pso_pred, dark
            )
            st.plotly_chart(fig_wf, width="stretch", theme=None)

    # BOTTOM SECTION: 2 CLEAN EXPANDABLE PANELS (KEEPING TOP VIEWPORT UNCLUTTERED)
    with st.expander("What-If Sensitivity Curve (1D Parameter Sweep)", expanded=False):
        s_col1, s_col2 = st.columns([4.5, 5.5], vertical_alignment="center")
        with s_col1:
            feat_choice = st.selectbox(
                "Parameter to Sweep",
                options=FEATURE_COLS,
                format_func=lambda f: FEATURE_META[f]["label"],
                key="whatif_feat",
            )
        f_meta = FEATURE_META[feat_choice]
        grid_x = np.linspace(f_meta["min"], f_meta["max"], 70)
        sweep_rows = pd.DataFrame(
            [[input_vals[f] for f in FEATURE_COLS]] * len(grid_x),
            columns=FEATURE_COLS,
        )
        sweep_rows[feat_choice] = grid_x
        pred_y = np.asarray(models[active_model].predict(sweep_rows), dtype=float)

        with s_col2:
            st.caption(
                f"Model: **{active_model}** · Sweep `{f_meta['min']:g}` – `{f_meta['max']:g} {f_meta['unit']}` · "
                f"Predicted CS span: `{float(pred_y.min()):.2f}` – `{float(pred_y.max()):.2f} MPa`"
            )
            png_wi = make_whatif_sensitivity_png(
                feat_choice,
                f_meta["name"],
                f_meta["unit"],
                grid_x,
                pred_y,
                input_vals[feat_choice],
                active_cs,
                active_model,
                dark,
            )
            st.download_button(
                "Download 300 DPI PNG",
                data=png_wi,
                file_name=f"GO_Concrete_WhatIf_{feat_choice.replace('/', '_')}_300dpi.png",
                mime="image/png",
                key="dl_whatif_png",
            )
        fig_wi = make_whatif_sensitivity_plotly(
            feat_choice,
            f_meta["name"],
            f_meta["unit"],
            grid_x,
            pred_y,
            input_vals[feat_choice],
            active_cs,
            active_model,
            dark,
        )
        st.plotly_chart(fig_wi, width="stretch", theme=None)

    with st.expander("Batch CSV Prediction", expanded=False):
        st.caption(
            "Upload a CSV containing columns `SC, GD, GT, GC, w/b, US, CA` to score multiple mixes across all 6 models."
        )
        b_col1, b_col2 = st.columns([3.5, 6.5], vertical_alignment="center")
        with b_col1:
            sample_csv = df[FEATURE_COLS].head(5).to_csv(index=False).encode("utf-8")
            st.download_button(
                "Download Sample Template CSV",
                data=sample_csv,
                file_name="GO_Concrete_Batch_Template.csv",
                mime="text/csv",
                key="dl_batch_template",
                width="stretch",
            )
        with b_col2:
            uploaded = st.file_uploader(
                "Upload Mix Design CSV",
                type=["csv"],
                key="batch_csv_uploader",
                label_visibility="collapsed",
            )

        if st.button(
            f"Run Batch Prediction ({active_model} + All 6 Models)",
            type="primary",
            key="btn_run_batch",
            disabled=(uploaded is None),
        ):
            try:
                raw_batch = pd.read_csv(uploaded)
                raw_batch.columns = [str(c).strip() for c in raw_batch.columns]
                missing = [c for c in FEATURE_COLS if c not in raw_batch.columns]
                if missing:
                    st.error(f"Missing required columns: {missing}")
                else:
                    clean_batch = raw_batch[FEATURE_COLS].apply(
                        pd.to_numeric, errors="coerce"
                    )
                    n_dropped = int(clean_batch.isna().any(axis=1).sum())
                    clean_batch = clean_batch.dropna().reset_index(drop=True)
                    if clean_batch.empty:
                        st.error("No valid numeric rows remained after cleaning.")
                    else:
                        out_df = clean_batch.copy()
                        out_df[f"Pred_{active_model}_MPa"] = np.round(
                            models[active_model].predict(clean_batch), 3
                        )
                        for m_name in MODEL_ORDER:
                            col_k = f"Pred_{m_name}_MPa"
                            if col_k not in out_df.columns:
                                out_df[col_k] = np.round(
                                    models[m_name].predict(clean_batch), 3
                                )
                        st.session_state["batch_results_df"] = out_df
                        if n_dropped > 0:
                            st.warning(
                                f"Scored {len(out_df)} rows ({n_dropped} invalid rows skipped)."
                            )
            except Exception as exc:
                st.error(f"Could not parse CSV: {exc}")

        if st.session_state["batch_results_df"] is not None:
            res_df: pd.DataFrame = st.session_state["batch_results_df"]
            st.dataframe(res_df, width="stretch", height=220)
            st.download_button(
                "Download Predicted CSV",
                data=res_df.to_csv(index=False).encode("utf-8"),
                file_name="GO_Concrete_Batch_Predictions.csv",
                mime="text/csv",
                key="dl_batch_results",
            )


# ------------------------------------------------------------------------------
# TAB 2 — BENCHMARKS
# ------------------------------------------------------------------------------
def render_tab_benchmarks(
    metrics: Dict[str, Any],
    xai: Dict[str, Any],
    dark: bool,
) -> None:
    diag_df = pd.DataFrame(metrics["models_ranked"])

    with st.container(border=True):
        c_h1, c_h2 = st.columns([7.5, 2.5], vertical_alignment="center")
        with c_h1:
            render_html(
                '<div class="go-panel-title">Generalization & Overfitting Diagnostics</div>'
                '<div class="go-panel-sub">Sorted by Unseen Test R² (80/20 leakage-free split; 5-fold CV on training set only)</div>'
            )
        with c_h2:
            st.download_button(
                "Export Table CSV",
                data=diag_df.to_csv(index=False).encode("utf-8"),
                file_name="Table4_Generalization_Diagnostics.csv",
                mime="text/csv",
                key="dl_bench_csv",
                width="stretch",
            )

        st.dataframe(
            diag_df[
                [
                    "Model",
                    "Train_R2",
                    "CV_R2_Mean",
                    "CV_R2_Std",
                    "CV_RMSE_Mean",
                    "Test_R2",
                    "Test_RMSE",
                    "Test_MAE",
                    "R2_Gap",
                    "Fit_Diagnosis",
                ]
            ],
            width="stretch",
            hide_index=True,
            column_config={
                "Model": st.column_config.TextColumn("Model"),
                "Train_R2": st.column_config.NumberColumn("Train R²", format="%.4f"),
                "CV_R2_Mean": st.column_config.NumberColumn("CV R² Mean", format="%.4f"),
                "CV_R2_Std": st.column_config.NumberColumn("CV R² SD", format="%.4f"),
                "CV_RMSE_Mean": st.column_config.NumberColumn("CV RMSE (MPa)", format="%.4f"),
                "Test_R2": st.column_config.NumberColumn("Test R²", format="%.4f"),
                "Test_RMSE": st.column_config.NumberColumn("Test RMSE (MPa)", format="%.4f"),
                "Test_MAE": st.column_config.NumberColumn("Test MAE (MPa)", format="%.4f"),
                "R2_Gap": st.column_config.NumberColumn("R² Gap (Tr−Te)", format="%.4f"),
                "Fit_Diagnosis": st.column_config.TextColumn("Fit Diagnosis"),
            },
        )

    sub_parity, sub_rec, sub_taylor = st.tabs(
        ["Parity Plots", "REC Curves", "Taylor Diagrams"]
    )

    with sub_parity:
        with st.container(border=True):
            p1, p2, p3 = st.columns([3.5, 3.5, 3.0], vertical_alignment="center")
            with p1:
                split_choice = st.selectbox(
                    "Evaluation Split",
                    options=["Unseen Testing (n = 40)", "Training (n = 160)"],
                    key="parity_split",
                )
            with p2:
                show_band = st.checkbox(
                    "Show ±20% Error Band",
                    key="show_parity_band",
                )
            parity_png = cached_parity_png(split_choice, show_band, dark)
            with p3:
                st.download_button(
                    "Download 300 DPI PNG",
                    data=parity_png,
                    file_name=f"GO_Concrete_Parity_{'Test' if 'Test' in split_choice else 'Train'}_300dpi.png",
                    mime="image/png",
                    key="dl_parity_png",
                    width="stretch",
                )
            st.image(parity_png, width="stretch")

    with sub_rec:
        with st.container(border=True):
            r1, r2 = st.columns([7.5, 2.5], vertical_alignment="center")
            with r1:
                render_html(
                    '<div class="go-panel-title">Regression Error Characteristic (REC) Curves</div>'
                    '<div class="go-panel-sub">Cumulative prediction accuracy (%) vs. absolute error tolerance (0–22 MPa)</div>'
                )
            rec_png = make_rec_curves_png(
                xai["y_train"], xai["preds_train"], xai["y_test"], xai["preds_test"], dark
            )
            with r2:
                st.download_button(
                    "Download 300 DPI PNG",
                    data=rec_png,
                    file_name="GO_Concrete_REC_Curves_300dpi.png",
                    mime="image/png",
                    key="dl_rec_png",
                    width="stretch",
                )
            fig_rec = make_rec_curves_plotly(
                xai["y_train"], xai["preds_train"], xai["y_test"], xai["preds_test"], dark
            )
            st.plotly_chart(fig_rec, width="stretch", theme=None)

    with sub_taylor:
        with st.container(border=True):
            t1, t2 = st.columns([7.5, 2.5], vertical_alignment="center")
            with t1:
                render_html(
                    '<div class="go-panel-title">2-Panel Taylor Diagram</div>'
                    '<div class="go-panel-sub">Standard Deviation (radial), Pearson Correlation r (azimuthal), and Centered RMSD arcs</div>'
                )
            taylor_png = cached_taylor_png(dark)
            with t2:
                st.download_button(
                    "Download 300 DPI PNG",
                    data=taylor_png,
                    file_name="GO_Concrete_Taylor_Diagram_300dpi.png",
                    mime="image/png",
                    key="dl_taylor_png",
                    width="stretch",
                )
            st.image(taylor_png, width="stretch")


# ------------------------------------------------------------------------------
# TAB 3 — EXPLAINABILITY
# ------------------------------------------------------------------------------
def render_tab_explainability(
    xai: Dict[str, Any],
    dark: bool,
) -> None:
    sub_global, sub_dep, sub_pdp, sub_local = st.tabs(
        ["Global SHAP", "Feature Dependence", "PDP & ICE", "Local Specimen Audit"]
    )

    with sub_global:
        g1, g2 = st.columns([1.0, 1.15], gap="medium")
        with g1:
            with st.container(border=True):
                h1, h2 = st.columns([7.2, 2.8], vertical_alignment="center")
                with h1:
                    render_html(
                        '<div class="go-panel-title">Mean |SHAP| Importance</div>'
                        '<div class="go-panel-sub">Global feature ranking (PSO-XGBoost)</div>'
                    )
                bar_png = make_shap_global_bar_png(
                    xai["mean_abs_shap"], FEATURE_COLS, dark
                )
                with h2:
                    st.download_button(
                        "PNG",
                        data=bar_png,
                        file_name="GO_Concrete_SHAP_Importance_300dpi.png",
                        mime="image/png",
                        key="dl_shap_bar_png",
                        width="stretch",
                    )
                fig_bar = make_shap_global_bar_plotly(
                    xai["mean_abs_shap"], FEATURE_COLS, dark
                )
                st.plotly_chart(fig_bar, width="stretch", theme=None)

        with g2:
            with st.container(border=True):
                h1, h2 = st.columns([7.2, 2.8], vertical_alignment="center")
                with h1:
                    render_html(
                        '<div class="go-panel-title">SHAP Summary Beeswarm (n = 200)</div>'
                        '<div class="go-panel-sub">Directional impact of high vs. low feature values</div>'
                    )
                bee_png = cached_beeswarm_png(dark)
                with h2:
                    st.download_button(
                        "PNG",
                        data=bee_png,
                        file_name="GO_Concrete_SHAP_Beeswarm_300dpi.png",
                        mime="image/png",
                        key="dl_shap_bee_png",
                        width="stretch",
                    )
                st.image(bee_png, width="stretch")

    with sub_dep:
        with st.container(border=True):
            pairs_txt = " · ".join(
                f"{it['feature_name']} × {it['partner_name']}"
                for it in xai["top4_interactions"]
            )
            h1, h2 = st.columns([7.5, 2.5], vertical_alignment="center")
            with h1:
                render_html(
                    '<div class="go-panel-title">Top-4 SHAP Main-Effect & Interaction Plots</div>'
                    f'<div class="go-panel-sub">Auto-detected interaction partners: {pairs_txt}</div>'
                )
            top4_png = cached_top4_interactions_png(dark)
            with h2:
                st.download_button(
                    "Download 300 DPI PNG",
                    data=top4_png,
                    file_name="GO_Concrete_SHAP_Top4_Interactions_300dpi.png",
                    mime="image/png",
                    key="dl_shap_top4_png",
                    width="stretch",
                )
            st.image(top4_png, width="stretch")

    with sub_pdp:
        with st.container(border=True):
            c_left, c_right = st.columns([7.2, 2.8], vertical_alignment="center")
            with c_left:
                show_ice = st.checkbox(
                    "Overlay Individual Conditional Expectation (ICE) Curves",
                    key="pdp_show_ice",
                )
            pdp_png = cached_pdp_ice_png(show_ice, dark)
            with c_right:
                st.download_button(
                    "Download 300 DPI PNG",
                    data=pdp_png,
                    file_name=f"GO_Concrete_{'ICE_PDP' if show_ice else '1D_PDP'}_300dpi.png",
                    mime="image/png",
                    key="dl_pdp_png",
                    width="stretch",
                )
            st.image(pdp_png, width="stretch")

    with sub_local:
        with st.container(border=True):
            render_html(
                '<div class="go-panel-title">Held-Out Test Specimen Audit (n = 40)</div>'
                '<div class="go-panel-sub">Inspect TreeSHAP and lazy-computed LIME local surrogate weights on unseen test specimens</div>'
            )

            y_test_vals = np.asarray(xai["y_test"], dtype=float)
            pred_test_pso = np.asarray(xai["preds_test"]["PSO-XGBoost"], dtype=float)
            X_test_df: pd.DataFrame = xai["X_test"]

            specimen_records = [
                {
                    "pos": i,
                    "label": f"Test #{i + 1:02d} (Row {X_test_df.index[i]}) — Obs: {y_test_vals[i]:.1f} MPa | Pred: {pred_test_pso[i]:.1f} MPa",
                    "obs": float(y_test_vals[i]),
                    "pred": float(pred_test_pso[i]),
                }
                for i in range(len(y_test_vals))
            ]

            f_col1, f_col2 = st.columns([3.5, 6.5], vertical_alignment="center")
            with f_col1:
                spec_query = st.text_input(
                    "Filter Specimens",
                    value="",
                    placeholder="Filter by #ID or CS (e.g. #05, 75)...",
                    key="xai_spec_filter",
                )
            q_clean = spec_query.strip().lower()
            filtered_specs = (
                [r for r in specimen_records if q_clean in r["label"].lower()]
                if q_clean
                else specimen_records
            )
            if not filtered_specs:
                st.warning(f"No test specimens matched '{spec_query}'. Showing all 40.")
                filtered_specs = specimen_records

            with f_col2:
                chosen = st.selectbox(
                    "Select Held-Out Test Specimen",
                    options=filtered_specs,
                    format_func=lambda r: r["label"],
                    key="xai_spec_select",
                )

            spec_pos = int(chosen["pos"])
            spec_row = X_test_df.iloc[spec_pos]
            spec_label = f"Test Specimen #{spec_pos + 1:02d}"
            obs_cs = chosen["obs"]
            pred_cs = chosen["pred"]
            residual = pred_cs - obs_cs
            abs_err = abs(residual)
            pct_err = 100.0 * abs_err / max(obs_cs, 1e-6)

            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Observed CS", f"{obs_cs:.2f} MPa")
            k2.metric("PSO-XGBoost Predicted", f"{pred_cs:.2f} MPa", delta=f"{residual:+.2f} MPa")
            k3.metric("Absolute Error", f"{abs_err:.2f} MPa", delta=f"{pct_err:.1f}%", delta_color="off")
            k4.metric(
                "Mix Summary",
                f"w/b {spec_row['w/b']:.2f} · CA {spec_row['CA']:.0f}d",
                delta=f"GC {spec_row['GC']:.3f}% · SC {spec_row['SC']:.2f}",
                delta_color="off",
            )

            loc1, loc2 = st.columns(2, gap="medium")
            with loc1:
                spec_shap = np.asarray(xai["shap_values_test"][spec_pos], dtype=float)
                shap_loc_png = make_live_shap_waterfall_png(
                    spec_shap,
                    FEATURE_COLS,
                    [float(spec_row[f]) for f in FEATURE_COLS],
                    float(xai["expected_value"]),
                    pred_cs,
                    dark,
                    title=f"TreeSHAP — {spec_label} (Obs: {obs_cs:.1f} MPa)",
                )
                st.image(shap_loc_png, width="stretch")
                st.download_button(
                    "Download SHAP PNG",
                    data=shap_loc_png,
                    file_name=f"GO_Concrete_SHAP_Specimen_{spec_pos + 1:02d}_300dpi.png",
                    mime="image/png",
                    key=f"dl_loc_shap_{spec_pos}",
                )

            with loc2:
                lime_list = compute_lime_for_test_specimen(spec_pos)
                lime_png = make_lime_bar_png(
                    lime_list, f"{spec_label} (Obs: {obs_cs:.1f} MPa)", dark
                )
                st.image(lime_png, width="stretch")
                st.download_button(
                    "Download LIME PNG",
                    data=lime_png,
                    file_name=f"GO_Concrete_LIME_Specimen_{spec_pos + 1:02d}_300dpi.png",
                    mime="image/png",
                    key=f"dl_loc_lime_{spec_pos}",
                )


# ------------------------------------------------------------------------------
# TAB 4 — DATASET
# ------------------------------------------------------------------------------
def render_tab_dataset(
    df: pd.DataFrame,
    metrics: Dict[str, Any],
    dark: bool,
) -> None:
    sub_table, sub_stats, sub_corr, sub_dist = st.tabs(
        ["Data Table", "Descriptive Stats", "Correlations", "Distributions"]
    )

    with sub_table:
        with st.container(border=True):
            f1, f2, f3 = st.columns([5.5, 2.2, 2.3], vertical_alignment="center")
            with f1:
                ds_query = st.text_input(
                    "Filter Dataset",
                    value="",
                    placeholder="Expression (CS > 70, CA = 28, w/b <= 0.35) or value...",
                    key="ds_filter_input",
                    label_visibility="collapsed",
                )
            filtered_df = filter_dataframe_by_query(df, ds_query)
            with f2:
                st.caption(f"Showing **{len(filtered_df)}** / **{len(df)}** rows")
            with f3:
                st.download_button(
                    "Download CSV",
                    data=filtered_df.to_csv(index=False).encode("utf-8"),
                    file_name="GO_Concrete_Dataset_Filtered.csv",
                    mime="text/csv",
                    key="dl_ds_filtered_csv",
                    width="stretch",
                )
            st.dataframe(filtered_df, width="stretch", height=420)

    with sub_stats:
        with st.container(border=True):
            s1, s2 = st.columns([7.5, 2.5], vertical_alignment="center")
            with s1:
                render_html(
                    '<div class="go-panel-title">Table 1 — Descriptive Statistics (n = 200)</div>'
                    '<div class="go-panel-sub">Manuscript summary across all 7 input features and Compressive Strength (CS)</div>'
                )
            stats_df = pd.DataFrame(metrics["descriptive_stats"])
            with s2:
                st.download_button(
                    "Export Table 1 CSV",
                    data=stats_df.to_csv(index=False).encode("utf-8"),
                    file_name="Table1_Descriptive_Stats.csv",
                    mime="text/csv",
                    key="dl_table1_csv",
                    width="stretch",
                )
            st.dataframe(
                stats_df,
                width="stretch",
                hide_index=True,
                column_config={
                    "Parameter": st.column_config.TextColumn("Parameter"),
                    "Count": st.column_config.NumberColumn("Count", format="%d"),
                    "Mean": st.column_config.NumberColumn("Mean", format="%.4f"),
                    "SD": st.column_config.NumberColumn("SD", format="%.4f"),
                    "Min": st.column_config.NumberColumn("Min", format="%.4f"),
                    "25%": st.column_config.NumberColumn("25%", format="%.4f"),
                    "Median": st.column_config.NumberColumn("Median", format="%.4f"),
                    "75%": st.column_config.NumberColumn("75%", format="%.4f"),
                    "Max": st.column_config.NumberColumn("Max", format="%.4f"),
                },
            )

    with sub_corr:
        with st.container(border=True):
            c1, c2 = st.columns([7.5, 2.5], vertical_alignment="center")
            with c1:
                render_html(
                    '<div class="go-panel-title">Pearson Linear Correlation Matrix</div>'
                    '<div class="go-panel-sub">Centered at r = 0 (RdBu_r), annotated to 2 decimal places</div>'
                )
            corr_png = cached_corr_png(dark)
            with c2:
                st.download_button(
                    "Download 300 DPI PNG",
                    data=corr_png,
                    file_name="GO_Concrete_Pearson_Correlation_300dpi.png",
                    mime="image/png",
                    key="dl_corr_png",
                    width="stretch",
                )
            st.image(corr_png, width="stretch")

    with sub_dist:
        with st.container(border=True):
            render_html(
                '<div class="go-panel-title">Parallel Coordinates (Brushable Mix Design Windows)</div>'
                '<div class="go-panel-sub">Drag along any vertical axis (e.g., CS ≥ 70 MPa) to isolate high-strength regions</div>'
            )
            fig_pc = make_parallel_coordinates_plotly(df, dark)
            st.plotly_chart(fig_pc, width="stretch", theme=None)

        with st.container(border=True):
            d1, d2 = st.columns([7.5, 2.5], vertical_alignment="center")
            with d1:
                render_html(
                    '<div class="go-panel-title">Bivariate KDE Density Contours</div>'
                    '<div class="go-panel-sub">Joint empirical density (YlGnBu) overlaid with all 200 samples vs. CS (MPa)</div>'
                )
            kde_png = cached_kde_png(dark)
            with d2:
                st.download_button(
                    "Download 300 DPI PNG",
                    data=kde_png,
                    file_name="GO_Concrete_KDE_Contours_300dpi.png",
                    mime="image/png",
                    key="dl_kde_png",
                    width="stretch",
                )
            st.image(kde_png, width="stretch")


# ------------------------------------------------------------------------------
# MAIN APPLICATION ENTRYPOINT
# ------------------------------------------------------------------------------
def main() -> None:
    init_session_state()

    dark = bool(st.session_state["dark_mode"])
    st.markdown(get_theme_css(dark), unsafe_allow_html=True)

    # Zero-pickle, single-threaded, cached loaders (~0.3s cold boot)
    metrics = load_metrics_summary()
    df = load_dataset()
    xai = load_precomputed_xai()
    models = load_all_models()

    # --------------------------------------------------------------------------
    # CLEAN SINGLE-PURPOSE SIDEBAR (MIX INPUTS ONLY)
    # --------------------------------------------------------------------------
    with st.sidebar:
        render_html(
            '<div class="go-wordmark">GO-Concrete CS Lab</div>'
            '<div class="go-wordmark-sub">Graphene Oxide-Modified Concrete · XAI</div>'
        )

        st.toggle("Dark Mode", key="dark_mode")

        st.selectbox(
            "Mix Preset",
            options=PRESET_OPTIONS,
            key="mix_preset",
            on_change=_on_preset_change,
        )

        st.divider()
        st.caption("MIX DESIGN PARAMETERS")

        for feat in FEATURE_COLS:
            meta = FEATURE_META[feat]
            cur_val = float(st.session_state["mix_vals"][feat])
            fmt_val = f"{cur_val:.0f}" if meta["format"] == "%.0f" else (
                f"{cur_val:.3f}" if meta["format"] == "%.3f" else f"{cur_val:.2f}"
            )
            render_html(
                f'<div class="go-param-row">'
                f'<span class="go-param-label">{meta["short"]} · {meta["name"]}</span>'
                f'<span class="go-param-val">{fmt_val} {meta["unit"]}</span>'
                f'</div>'
            )
            sc1, sc2 = st.columns([6.2, 3.8], vertical_alignment="center")
            with sc1:
                st.slider(
                    label=meta["label"],
                    min_value=float(meta["min"]),
                    max_value=float(meta["max"]),
                    step=float(meta["step"]),
                    key=f"slider_{feat}",
                    on_change=_sync_from_slider,
                    args=(feat,),
                    label_visibility="collapsed",
                    help=meta["description"],
                )
            with sc2:
                st.number_input(
                    label=f"{feat} exact",
                    min_value=float(meta["min"]),
                    max_value=float(meta["max"]),
                    step=float(meta["step"]),
                    format=meta["format"],
                    key=f"num_{feat}",
                    on_change=_sync_from_num,
                    args=(feat,),
                    label_visibility="collapsed",
                )

        st.divider()
        st.button(
            "Reset to Median",
            key="btn_reset_median",
            on_click=_reset_to_median,
            width="stretch",
        )

    # --------------------------------------------------------------------------
    # MINIMAL SINGLE-LINE TOP HEADER + NATIVE PRIMARY TABS
    # --------------------------------------------------------------------------
    best_model = metrics["best_model"]
    best_r2 = float(metrics["models_by_name"][best_model]["Test_R2"])
    n_samples = int(metrics["dataset"]["n_samples"])

    hdr_l, hdr_r = st.columns([8.2, 1.8], vertical_alignment="center")
    with hdr_l:
        render_html(
            f'<div class="go-header-title">GO-Concrete CS Lab</div>'
            f'<div class="go-header-meta">Compressive Strength Prediction &amp; Explainable AI · '
            f'n = {n_samples} · Lead Model: {best_model} (Test R² = {best_r2:.4f})</div>'
        )
    with hdr_r:
        if hasattr(st, "dialog"):
            if st.button("Methodology & Guide", key="btn_open_guide", width="stretch"):
                _open_guide_dialog(metrics)
        else:
            with st.popover("Methodology & Guide", width="stretch"):
                _render_guide_body(metrics)

    tab_predict, tab_bench, tab_xai, tab_data = st.tabs(
        ["Predict", "Benchmarks", "Explainability", "Dataset"]
    )

    with tab_predict:
        render_tab_predict(models, metrics, xai, df, dark)
    with tab_bench:
        render_tab_benchmarks(metrics, xai, dark)
    with tab_xai:
        render_tab_explainability(xai, dark)
    with tab_data:
        render_tab_dataset(df, metrics, dark)


if __name__ == "__main__":
    main()
