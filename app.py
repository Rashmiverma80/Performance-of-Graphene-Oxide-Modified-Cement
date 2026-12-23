"""GO-Concrete CS Predictor & XAI Lab — Main Streamlit Application.

Publication-grade interactive scientific dashboard for Graphene Oxide-Modified Concrete
Compressive Strength Prediction & Explainable AI (TreeSHAP, LIME, 1D-PDP/ICE, REC, Taylor).
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from lime.lime_tabular import LimeTabularExplainer

from src.config import (
    ALL_COLS,
    DATA_PATH,
    FEATURE_COLS,
    FEATURE_META,
    METRICS_PATH,
    MODEL_DESCRIPTIONS,
    MODEL_FILES,
    MODEL_ORDER,
    MODELS_DIR,
    RANDOM_STATE,
    TABS,
    TARGET_COL,
    TARGET_META,
    XAI_CACHE_PATH,
    classify_strength,
)
from src.interactions import fx_marker, inject_interaction_engine, render_tilt_card_html
from src.pipeline import (
    build_shap_explainer,
    compute_shap_values_matrix,
    load_and_clean_dataset,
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
from src.theme import get_theme_css, get_theme_tokens
from src.tutorial import render_interactive_tutorial

# ------------------------------------------------------------------------------
# PAGE CONFIG
# ------------------------------------------------------------------------------
st.set_page_config(
    page_title="GO-Concrete CS Predictor & XAI Lab",
    page_icon="🧪",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ------------------------------------------------------------------------------
# VERSION-PROOF CACHED LOADERS & EXPLAINERS (LOW-RAM & PYTHON 3.14 SAFE)
# ------------------------------------------------------------------------------
def _try_load_bundle_from_disk(df: pd.DataFrame) -> Dict[str, Any] | None:
    """Attempt to load pre-trained .joblib models, metrics JSON, and XAI cache.

    Returns None on ANY missing file or cross-version pickle/joblib error
    (TypeError, ValueError, ModuleNotFoundError, AttributeError, EOFError, etc.),
    including post-unpickle ABI smoke-test failures.
    """
    try:
        if not (METRICS_PATH.exists() and XAI_CACHE_PATH.exists()):
            return None

        loaded_models: Dict[str, Any] = {}
        smoke_row = df[FEATURE_COLS].iloc[[0]]
        for name in MODEL_ORDER:
            path = MODELS_DIR / MODEL_FILES[name]
            if not path.exists():
                return None
            model = joblib.load(path)
            # Smoke-test inference to catch silent cross-version sklearn/xgboost ABI mismatches
            pred = np.asarray(model.predict(smoke_row), dtype=float).ravel()
            if pred.size != 1 or not np.isfinite(pred[0]):
                return None
            loaded_models[name] = model

        with open(METRICS_PATH, "r", encoding="utf-8") as fh:
            loaded_metrics = json.load(fh)

        loaded_xai = joblib.load(XAI_CACHE_PATH)
        required_xai_keys = {
            "df_clean",
            "X_train",
            "X_test",
            "y_train",
            "y_test",
            "preds_train",
            "preds_test",
            "expected_value",
            "shap_values_all",
            "shap_values_test",
            "mean_abs_shap",
            "top4_interactions",
            "pdp_ice",
        }
        if not isinstance(loaded_xai, dict) or not required_xai_keys.issubset(loaded_xai.keys()):
            return None

        # Verify expected_value & matrices coerce cleanly under current NumPy/Pandas
        _ = float(np.asarray(loaded_xai["expected_value"], dtype=float).ravel()[0])
        _ = np.asarray(loaded_xai["shap_values_all"], dtype=float)
        _ = np.asarray(loaded_xai["shap_values_test"], dtype=float)

        return {
            "models": loaded_models,
            "metrics": loaded_metrics,
            "xai": loaded_xai,
            "df": df,
            "source": "disk",
        }
    except Exception:
        return None


@st.cache_data(show_spinner=False)
def load_dataset() -> pd.DataFrame:
    """Load and clean the 200-sample experimental & literature dataset."""
    return load_and_clean_dataset(DATA_PATH if DATA_PATH.exists() else None)


@st.cache_resource(show_spinner="Initializing GO-Concrete ML models & XAI engine...")
def load_runtime_bundle() -> Dict[str, Any]:
    """Load models/metrics/XAI from disk, or transparently train once in memory on fallback."""
    df = load_dataset()
    disk_bundle = _try_load_bundle_from_disk(df)
    if disk_bundle is not None:
        return disk_bundle

    # Cross-version joblib incompatibility (e.g., Python 3.14) or missing artifact:
    # Train all 6 models + metrics + TreeSHAP + 1D-PDP/ICE once in memory.
    models, metrics, xai, df_clean = train_and_compute_artifacts(df=df, verbose=False)
    return {
        "models": models,
        "metrics": metrics,
        "xai": xai,
        "df": df_clean,
        "source": "in_memory_fallback",
    }


def load_all_models() -> Dict[str, Any]:
    """Return all 6 trained regression models (disk-cached or in-memory fallback)."""
    return load_runtime_bundle()["models"]


def load_metrics_summary() -> Dict[str, Any]:
    """Return Train/CV/Test metrics and Table 1 descriptive statistics."""
    return load_runtime_bundle()["metrics"]


def load_precomputed_xai() -> Dict[str, Any]:
    """Return global TreeSHAP, 1D-PDP/ICE grids, splits, and predictions."""
    return load_runtime_bundle()["xai"]


@st.cache_resource(show_spinner=False)
def get_tree_explainer() -> Any:
    """Cache version-safe TreeSHAP explainer for live PSO-XGBoost local explanations."""
    bundle = load_runtime_bundle()
    return build_shap_explainer(bundle["models"]["PSO-XGBoost"], bundle["xai"]["X_train"])


@st.cache_resource(show_spinner=False)
def get_lime_explainer() -> LimeTabularExplainer:
    """Cache LIME tabular explainer fitted strictly on X_train."""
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
    if split_key == "Training (n=160)":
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
        xai["shap_values_all"], xai["df_clean"][FEATURE_COLS], xai["top4_interactions"], dark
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
# SESSION STATE & SYNCED SLIDER CALLBACKS
# ------------------------------------------------------------------------------
def init_session_state() -> None:
    defaults = {
        "tutorial_done": False,
        "dark_mode": True,
        "active_tab": "Live Predictor",
        "active_model": "PSO-XGBoost",
        "show_median_line": True,
        "show_parity_band": True,
        "parity_split": "Unseen Testing (n=40)",
        "pdp_show_ice": True,
        "whatif_feat": "w/b",
        "batch_results_df": None,
        "batch_uploader_key": 0,
        "predict_pulse_count": 0,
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


def _sync_from_slider(feat: str) -> None:
    val = float(st.session_state[f"slider_{feat}"])
    st.session_state[f"num_{feat}"] = val
    st.session_state["mix_vals"][feat] = val


def _sync_from_num(feat: str) -> None:
    val = float(st.session_state[f"num_{feat}"])
    st.session_state[f"slider_{feat}"] = val
    st.session_state["mix_vals"][feat] = val


def _reset_all_sliders() -> None:
    for f in FEATURE_COLS:
        med = float(FEATURE_META[f]["default"])
        st.session_state["mix_vals"][f] = med
        st.session_state[f"slider_{f}"] = med
        st.session_state[f"num_{f}"] = med


def _clear_batch_csv() -> None:
    st.session_state["batch_results_df"] = None
    st.session_state["batch_uploader_key"] += 1


def _sync_tab_from_sidebar() -> None:
    st.session_state["active_tab"] = st.session_state["sidebar_tab_radio"]
    st.session_state["top_tab_radio"] = st.session_state["active_tab"]


def _sync_tab_from_top() -> None:
    st.session_state["active_tab"] = st.session_state["top_tab_radio"]
    st.session_state["sidebar_tab_radio"] = st.session_state["active_tab"]


def _sync_model_from_sidebar() -> None:
    st.session_state["active_model"] = st.session_state["sidebar_model_select"]
    st.session_state["top_model_radio"] = st.session_state["active_model"]


def _sync_model_from_top() -> None:
    st.session_state["active_model"] = st.session_state["top_model_radio"]
    st.session_state["sidebar_model_select"] = st.session_state["active_model"]


def _on_predict_analyze_click() -> None:
    st.session_state["predict_pulse_count"] += 1
    st.session_state["active_tab"] = "Live Predictor"
    st.session_state["top_tab_radio"] = "Live Predictor"
    st.session_state["sidebar_tab_radio"] = "Live Predictor"
    st.session_state["show_predict_toast"] = True


# ------------------------------------------------------------------------------
# HELPER UI COMPONENTS
# ------------------------------------------------------------------------------
def chart_header_with_menu(
    title: str,
    subtitle: str,
    menu_key: str,
    png_bytes: bytes | None = None,
    png_filename: str = "figure_300dpi.png",
    extra_toggle_label: str | None = None,
    extra_toggle_state_key: str | None = None,
) -> None:
    """Render a crisp chart title paired with an Origin-Aware top-right action popover."""
    c_title, c_menu = st.columns([8.5, 1.5], vertical_alignment="center")
    with c_title:
        st.markdown(
            f'<div class="go-section-title">{title}</div>'
            f'<div class="go-section-sub">{subtitle}</div>',
            unsafe_allow_html=True,
        )
    with c_menu:
        fx_marker("origin-menu")
        with st.popover("⋮ Actions", width="stretch"):
            st.caption("Chart Controls & Export")
            if extra_toggle_label and extra_toggle_state_key:
                st.toggle(
                    extra_toggle_label,
                    key=extra_toggle_state_key,
                )
            if png_bytes is not None:
                fx_marker("btn-progress", id=f"dl_{menu_key}")
                st.download_button(
                    label="⬇ Download 300 DPI PNG",
                    data=png_bytes,
                    file_name=png_filename,
                    mime="image/png",
                    key=f"dl_btn_{menu_key}",
                    width="stretch",
                )


def predict_all_models(
    models: Dict[str, Any], input_dict: Dict[str, float]
) -> Dict[str, float]:
    """Run real-time inference across all 6 models on the current mix vector."""
    row_df = pd.DataFrame([[input_dict[f] for f in FEATURE_COLS]], columns=FEATURE_COLS)
    return {name: float(models[name].predict(row_df)[0]) for name in MODEL_ORDER}


def check_mix_domain_status(df: pd.DataFrame, input_dict: Dict[str, float]) -> Tuple[str, str, List[str]]:
    """Evaluate whether the current mix lies inside the core empirical 5th–95th distribution."""
    near_edge: List[str] = []
    for f in FEATURE_COLS:
        lo, hi = FEATURE_META[f]["min"], FEATURE_META[f]["max"]
        span = max(hi - lo, 1e-9)
        val = input_dict[f]
        if (val - lo) / span <= 0.02 or (hi - val) / span <= 0.02:
            near_edge.append(f)
    if not near_edge:
        return "In-Distribution (Core Empirical Envelope)", "Optimal Reliability", []
    if len(near_edge) <= 2:
        return f"Near Boundary ({', '.join(near_edge)})", "Boundary Caution", near_edge
    return f"Multi-Boundary Regime ({', '.join(near_edge)})", "Edge Extrapolation Risk", near_edge


def filter_dataframe_by_query(df: pd.DataFrame, query: str) -> pd.DataFrame:
    """Smart search filter supporting numeric comparisons (e.g. 'CS>60', 'CA=28') or substring."""
    q = (query or "").strip()
    if not q:
        return df

    # Check column comparison syntax like "CS > 60", "w/b <= 0.35", "CA=28"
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

    # Fallback: substring match across formatted row values or row index
    ql = q.lower()
    mask = df.astype(str).apply(lambda r: ql in " ".join(r.to_numpy()).lower(), axis=1)
    idx_mask = df.index.astype(str).str.contains(ql, regex=False)
    return df[mask | idx_mask]


# ------------------------------------------------------------------------------
# TAB RENDERERS
# ------------------------------------------------------------------------------
def render_tab_live_predictor(
    models: Dict[str, Any],
    metrics: Dict[str, Any],
    xai: Dict[str, Any],
    df: pd.DataFrame,
    dark: bool,
) -> None:
    input_vals = st.session_state["mix_vals"]
    active_model = st.session_state["active_model"]
    preds = predict_all_models(models, input_vals)
    active_cs = preds[active_model]
    median_cs = float(TARGET_META["median"])
    delta_med = active_cs - median_cs
    delta_sign = "+" if delta_med >= 0 else ""
    strength_cls, _ = classify_strength(active_cs)
    m_stats = metrics["models_by_name"][active_model]
    domain_msg, domain_badge, _ = check_mix_domain_status(df, input_vals)

    # TOP ROW: 3 VELOCITY-TILT KPI CARDS
    k1, k2, k3 = st.columns([1.25, 1.05, 1.0], gap="medium")
    with k1:
        render_tilt_card_html(
            eyebrow=f"Predicted Compressive Strength · {active_model}",
            badge_text=strength_cls,
            body_html=f"""
                <div class="go-kpi-hero-val">{active_cs:.2f} <span class="go-kpi-unit">MPa</span></div>
                <div class="go-kpi-sub">
                    <strong>{delta_sign}{delta_med:.2f} MPa</strong> vs. dataset median ({median_cs:.2f} MPa)
                    &nbsp;·&nbsp; PSO-XGBoost ref: <strong>{preds['PSO-XGBoost']:.2f} MPa</strong>
                </div>
            """,
        )

    with k2:
        diag = m_stats["Fit_Diagnosis"]
        render_tilt_card_html(
            eyebrow=f"Generalization Metrics · {active_model}",
            badge_text=diag,
            body_html=f"""
                <div class="go-kpi-grid">
                    <div>
                        <div class="go-kpi-mini-label">Unseen Test R²</div>
                        <div class="go-kpi-mini-val">{m_stats['Test_R2']:.4f}</div>
                    </div>
                    <div>
                        <div class="go-kpi-mini-label">Test RMSE / MAE</div>
                        <div class="go-kpi-mini-val">{m_stats['Test_RMSE']:.2f} / {m_stats['Test_MAE']:.2f}</div>
                    </div>
                    <div>
                        <div class="go-kpi-mini-label">5-Fold CV R²</div>
                        <div class="go-kpi-mini-val">{m_stats['CV_R2_Mean']:.4f} ± {m_stats['CV_R2_Std']:.4f}</div>
                    </div>
                    <div>
                        <div class="go-kpi-mini-label">Train–Test R² Gap</div>
                        <div class="go-kpi-mini-val">{m_stats['R2_Gap']:.4f}</div>
                    </div>
                </div>
            """,
        )

    with k3:
        render_tilt_card_html(
            eyebrow="Current Mix Profile & Envelope",
            badge_text=domain_badge,
            body_html=f"""
                <div class="go-kpi-grid">
                    <div>
                        <div class="go-kpi-mini-label">w/b &amp; SC</div>
                        <div class="go-kpi-mini-val">{input_vals['w/b']:.2f} / {input_vals['SC']:.2f}</div>
                    </div>
                    <div>
                        <div class="go-kpi-mini-label">GO Content (GC)</div>
                        <div class="go-kpi-mini-val">{input_vals['GC']:.3f} wt.%</div>
                    </div>
                    <div>
                        <div class="go-kpi-mini-label">Curing Age (CA)</div>
                        <div class="go-kpi-mini-val">{input_vals['CA']:.0f} days</div>
                    </div>
                    <div>
                        <div class="go-kpi-mini-label">GD / GT / US</div>
                        <div class="go-kpi-mini-val" style="font-size:0.88rem;">{input_vals['GD']:.2g}µm · {input_vals['GT']:.2g}nm · {input_vals['US']:.2g}h</div>
                    </div>
                </div>
                <div class="go-kpi-sub" style="margin-top:6px;">{domain_msg}</div>
            """,
        )

    st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)

    # MIDDLE ROW: 6-MODEL COMPARISON + LIVE TREESHAP WATERFALL
    col_m1, col_m2 = st.columns(2, gap="medium")

    with col_m1:
        with st.container(border=True):
            png_6m = make_6model_comparison_png(
                preds,
                active_model,
                median_cs,
                dark,
                show_median_line=st.session_state["show_median_line"],
            )
            chart_header_with_menu(
                title="6-Model Live Prediction Comparison",
                subtitle="Simultaneous inference across all 6 trained pipelines for your current mix",
                menu_key="live_6model",
                png_bytes=png_6m,
                png_filename="GO_Concrete_6Model_Live_Comparison_300dpi.png",
                extra_toggle_label="Show Dataset Median Line (47.20 MPa)",
                extra_toggle_state_key="show_median_line",
            )
            fig_6m = make_6model_comparison_plotly(
                preds,
                active_model,
                median_cs,
                dark,
                show_median_line=st.session_state["show_median_line"],
            )
            fx_marker("skeleton-handoff")
            st.plotly_chart(fig_6m, width="stretch", theme=None)

    with col_m2:
        with st.container(border=True):
            explainer = get_tree_explainer()
            x_cur_df = pd.DataFrame([[input_vals[f] for f in FEATURE_COLS]], columns=FEATURE_COLS)
            _, cur_shap_mat = compute_shap_values_matrix(explainer, x_cur_df)
            cur_shap = cur_shap_mat.ravel()
            base_val = float(xai["expected_value"])
            pso_pred = preds["PSO-XGBoost"]
            cur_vals_list = [input_vals[f] for f in FEATURE_COLS]

            png_wf = make_live_shap_waterfall_png(
                cur_shap, FEATURE_COLS, cur_vals_list, base_val, pso_pred, dark
            )
            chart_header_with_menu(
                title="Live TreeSHAP Local Waterfall (PSO-XGBoost)",
                subtitle=f"Additive feature attribution from base E[f(X)] = {base_val:.2f} MPa → {pso_pred:.2f} MPa",
                menu_key="live_shap_wf",
                png_bytes=png_wf,
                png_filename="GO_Concrete_Live_TreeSHAP_Waterfall_300dpi.png",
            )
            fig_wf = make_live_shap_waterfall_plotly(
                cur_shap, FEATURE_COLS, cur_vals_list, base_val, pso_pred, dark
            )
            fx_marker("skeleton-handoff")
            st.plotly_chart(fig_wf, width="stretch", theme=None)

    # BOTTOM ROW: 1D WHAT-IF SENSITIVITY + BATCH CSV PREDICTION ENGINE
    col_b1, col_b2 = st.columns(2, gap="medium")

    with col_b1:
        with st.container(border=True):
            c_hdr, c_sel = st.columns([5.5, 4.5], vertical_alignment="center")
            with c_hdr:
                st.markdown(
                    '<div class="go-section-title">1D What-If Sensitivity Curve</div>'
                    '<div class="go-section-sub">Sweep one parameter Min→Max while holding the other 6 fixed</div>',
                    unsafe_allow_html=True,
                )
            with c_sel:
                feat_choice = st.selectbox(
                    "Sweep Parameter",
                    options=FEATURE_COLS,
                    format_func=lambda f: FEATURE_META[f]["label"],
                    key="whatif_feat",
                    label_visibility="collapsed",
                )

            f_meta = FEATURE_META[feat_choice]
            grid_x = np.linspace(f_meta["min"], f_meta["max"], 70)
            sweep_rows = pd.DataFrame(
                [[input_vals[f] for f in FEATURE_COLS]] * len(grid_x),
                columns=FEATURE_COLS,
            )
            sweep_rows[feat_choice] = grid_x
            pred_y = np.asarray(models[active_model].predict(sweep_rows), dtype=float)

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
            c_meta_info, c_pop = st.columns([8.2, 1.8], vertical_alignment="center")
            with c_meta_info:
                st.caption(
                    f"Active model: **{active_model}** · Range: `{f_meta['min']}` – `{f_meta['max']} {f_meta['unit']}` · "
                    f"Span ΔCS: `{float(pred_y.max() - pred_y.min()):.2f} MPa`"
                )
            with c_pop:
                fx_marker("origin-menu")
                with st.popover("⋮ PNG", width="stretch"):
                    fx_marker("btn-progress", id="dl_whatif")
                    st.download_button(
                        "⬇ 300 DPI PNG",
                        data=png_wi,
                        file_name=f"GO_Concrete_WhatIf_{feat_choice.replace('/', '_')}_300dpi.png",
                        mime="image/png",
                        key="dl_whatif_btn",
                        width="stretch",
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
            fx_marker("skeleton-handoff")
            st.plotly_chart(fig_wi, width="stretch", theme=None)

    with col_b2:
        with st.container(border=True):
            st.markdown(
                '<div class="go-section-title">Batch CSV Prediction Engine</div>'
                '<div class="go-section-sub">Upload multiple concrete mixes (SC, GD, GT, GC, w/b, US, CA) for instant 6-model scoring</div>',
                unsafe_allow_html=True,
            )
            sample_template = df[FEATURE_COLS].head(5).to_csv(index=False).encode("utf-8")
            t_col1, t_col2 = st.columns([5, 5])
            with t_col1:
                fx_marker("btn-progress", id="dl_template_csv")
                st.download_button(
                    "📄 Download Sample Template CSV",
                    data=sample_template,
                    file_name="GO_Concrete_Batch_Template.csv",
                    mime="text/csv",
                    key="dl_sample_template",
                    width="stretch",
                )
            with t_col2:
                fx_marker("hold-confirm")
                st.button(
                    "⏱ Hold to Clear Batch CSV",
                    key="btn_hold_clear_batch",
                    on_click=_clear_batch_csv,
                    width="stretch",
                    help="Press and hold for 0.8 seconds to clear uploaded CSV & predictions.",
                )

            uploaded = st.file_uploader(
                "Upload Mix Design CSV",
                type=["csv"],
                key=f"batch_csv_uploader_{st.session_state['batch_uploader_key']}",
                label_visibility="collapsed",
            )

            fx_marker("btn-progress", id="run_batch_predict")
            run_batch = st.button(
                f"🚀 Run Batch CSV Prediction ({active_model} + All 6 Models)",
                type="primary",
                key="btn_run_batch_csv",
                width="stretch",
                disabled=(uploaded is None),
            )

            if run_batch and uploaded is not None:
                try:
                    raw_batch = pd.read_csv(uploaded)
                    raw_batch.columns = [str(c).strip() for c in raw_batch.columns]
                    missing = [c for c in FEATURE_COLS if c not in raw_batch.columns]
                    if missing:
                        st.error(f"Uploaded CSV is missing required columns: {missing}")
                    else:
                        clean_batch = raw_batch[FEATURE_COLS].apply(pd.to_numeric, errors="coerce")
                        n_dropped = int(clean_batch.isna().any(axis=1).sum())
                        clean_batch = clean_batch.dropna().reset_index(drop=True)
                        if clean_batch.empty:
                            st.error("No valid numeric rows remained after cleaning.")
                        else:
                            out_df = clean_batch.copy()
                            out_df[f"Pred_CS_{active_model}_MPa"] = np.round(
                                models[active_model].predict(clean_batch), 3
                            )
                            for m_name in MODEL_ORDER:
                                col_k = f"Pred_{m_name}_MPa"
                                if col_k != f"Pred_CS_{active_model}_MPa":
                                    out_df[col_k] = np.round(
                                        models[m_name].predict(clean_batch), 3
                                    )
                            st.session_state["batch_results_df"] = out_df
                            if n_dropped > 0:
                                st.warning(f"Predicted {len(out_df)} rows ({n_dropped} invalid rows skipped).")
                            else:
                                st.success(f"Predicted {len(out_df)} mix designs across all 6 models.")
                except Exception as exc:
                    st.error(f"Could not parse uploaded CSV: {exc}")

            if st.session_state["batch_results_df"] is not None:
                res_df: pd.DataFrame = st.session_state["batch_results_df"]
                st.dataframe(res_df.head(8), width="stretch", height=180)
                fx_marker("btn-progress", id="dl_batch_results")
                st.download_button(
                    "⬇ Download Predicted Batch CSV",
                    data=res_df.to_csv(index=False).encode("utf-8"),
                    file_name="GO_Concrete_Batch_Predictions.csv",
                    mime="text/csv",
                    key="dl_batch_res_btn",
                    width="stretch",
                )
            else:
                st.info(
                    "Upload a CSV (or download the 5-row sample template above) to run batch compressive strength predictions."
                )


def render_tab_benchmarking(
    metrics: Dict[str, Any],
    xai: Dict[str, Any],
    dark: bool,
) -> None:
    best = metrics["models_ranked"][0]
    runner = metrics["models_ranked"][1]

    # Top Benchmarking Velocity-Tilt KPI Row
    b1, b2, b3, b4 = st.columns(4, gap="medium")
    with b1:
        render_tilt_card_html(
            eyebrow="Top Generalizing Model",
            badge_text=best["Fit_Diagnosis"],
            body_html=f"""
                <div class="go-kpi-hero-val" style="font-size:1.75rem;">{best['Model']}</div>
                <div class="go-kpi-sub">Unseen Test R² = <strong>{best['Test_R2']:.4f}</strong> (vs. {runner['Model']} {runner['Test_R2']:.4f})</div>
            """,
        )
    with b2:
        render_tilt_card_html(
            eyebrow="Unseen Test Error (PSO-XGBoost)",
            badge_text="n = 40 Holdout",
            body_html=f"""
                <div class="go-kpi-hero-val" style="font-size:1.95rem;">{best['Test_RMSE']:.2f} <span class="go-kpi-unit">MPa</span></div>
                <div class="go-kpi-sub">Test RMSE · Test MAE = <strong>{best['Test_MAE']:.2f} MPa</strong></div>
            """,
        )
    with b3:
        render_tilt_card_html(
            eyebrow="5-Fold CV Stability (Train Only)",
            badge_text="Leakage-Free",
            body_html=f"""
                <div class="go-kpi-hero-val" style="font-size:1.85rem;">{best['CV_R2_Mean']:.4f}</div>
                <div class="go-kpi-sub">± {best['CV_R2_Std']:.4f} SD · CV RMSE = <strong>{best['CV_RMSE_Mean']:.2f} MPa</strong></div>
            """,
        )
    with b4:
        render_tilt_card_html(
            eyebrow="Overfitting Guard (Train − Test)",
            badge_text="ΔR² ≤ 0.06",
            body_html=f"""
                <div class="go-kpi-hero-val" style="font-size:1.95rem;">{best['R2_Gap']:.4f}</div>
                <div class="go-kpi-sub">Train R² = {best['Train_R2']:.4f} · Test R² = {best['Test_R2']:.4f}</div>
            """,
        )

    st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)

    # Full Generalization & Overfitting Diagnostics Table
    with st.container(border=True):
        c_t1, c_t2 = st.columns([7.5, 2.5], vertical_alignment="center")
        with c_t1:
            st.markdown(
                '<div class="go-section-title">Generalization & Overfitting Diagnostics Table (Sorted by Unseen Test R²)</div>'
                '<div class="go-section-sub">Strict 80/20 leakage-free split (160 train / 40 unseen test); 5-fold CV evaluated on training data only</div>',
                unsafe_allow_html=True,
            )
        diag_df = pd.DataFrame(metrics["models_ranked"])
        diag_display = pd.DataFrame(
            {
                "Model": diag_df["Model"],
                "Train R²": diag_df["Train_R2"].map(lambda v: f"{v:.4f}"),
                "5-Fold CV R² (Mean ± SD)": [
                    f"{m:.4f} ± {s:.4f}" for m, s in zip(diag_df["CV_R2_Mean"], diag_df["CV_R2_Std"])
                ],
                "CV RMSE (MPa)": diag_df["CV_RMSE_Mean"].map(lambda v: f"{v:.4f}"),
                "Test R²": diag_df["Test_R2"].map(lambda v: f"{v:.4f}"),
                "Test RMSE (MPa)": diag_df["Test_RMSE"].map(lambda v: f"{v:.4f}"),
                "Test MAE (MPa)": diag_df["Test_MAE"].map(lambda v: f"{v:.4f}"),
                "R² Gap (Tr−Te)": diag_df["R2_Gap"].map(lambda v: f"{v:.4f}"),
                "Fit Diagnosis": diag_df["Fit_Diagnosis"],
            }
        )
        with c_t2:
            fx_marker("btn-progress", id="export_bench_csv")
            st.download_button(
                "⬇ Export Publication Table (CSV)",
                data=diag_df.to_csv(index=False).encode("utf-8"),
                file_name="Table4_Generalization_Diagnostics.csv",
                mime="text/csv",
                key="dl_bench_table_csv",
                width="stretch",
            )
        st.dataframe(diag_display, width="stretch", hide_index=True)

    # Actual vs Predicted Parity Scatter Plots (2x3 Grid)
    with st.container(border=True):
        c_p1, c_p2 = st.columns([6.5, 3.5], vertical_alignment="center")
        with c_p1:
            st.markdown(
                '<div class="go-section-title">Actual vs. Predicted Parity Scatter Grid (All 6 Models)</div>'
                '<div class="go-section-sub">1:1 ideal fit line, toggleable ±20% error envelope, and per-model R² / RMSE / MAE annotations</div>',
                unsafe_allow_html=True,
            )
        with c_p2:
            fx_marker("pill-glide", group="parity_split_toggle")
            st.radio(
                "Evaluation Split",
                options=["Unseen Testing (n=40)", "Training (n=160)"],
                horizontal=True,
                key="parity_split",
                label_visibility="collapsed",
            )

        parity_png = cached_parity_png(
            st.session_state["parity_split"],
            st.session_state["show_parity_band"],
            dark,
        )
        chart_header_with_menu(
            title=f"Parity Plot — {st.session_state['parity_split']}",
            subtitle="Use the corner menu to toggle the ±20% error band or export 300 DPI PNG",
            menu_key="parity_grid",
            png_bytes=parity_png,
            png_filename=f"GO_Concrete_Parity_{'Test' if 'Test' in st.session_state['parity_split'] else 'Train'}_300dpi.png",
            extra_toggle_label="Show ±20% Error Band",
            extra_toggle_state_key="show_parity_band",
        )
        fx_marker("skeleton-handoff")
        st.image(parity_png, width="stretch")

    # REC Curves + 2-Panel Taylor Diagram
    with st.container(border=True):
        rec_png = make_rec_curves_png(
            xai["y_train"], xai["preds_train"], xai["y_test"], xai["preds_test"], dark
        )
        chart_header_with_menu(
            title="Regression Error Characteristic (REC) Curves",
            subtitle="Cumulative prediction accuracy (%) across absolute error tolerances from 0 to 22 MPa",
            menu_key="rec_curves",
            png_bytes=rec_png,
            png_filename="GO_Concrete_REC_Curves_300dpi.png",
        )
        fig_rec = make_rec_curves_plotly(
            xai["y_train"], xai["preds_train"], xai["y_test"], xai["preds_test"], dark
        )
        fx_marker("skeleton-handoff")
        st.plotly_chart(fig_rec, width="stretch", theme=None)

    with st.container(border=True):
        taylor_png = cached_taylor_png(dark)
        chart_header_with_menu(
            title="2-Panel Taylor Diagram (Training & Unseen Testing)",
            subtitle="Simultaneous comparison of Standard Deviation (radial), Pearson Correlation r (azimuthal), and Centered RMSD arcs",
            menu_key="taylor_diagram",
            png_bytes=taylor_png,
            png_filename="GO_Concrete_Taylor_Diagram_300dpi.png",
        )
        fx_marker("skeleton-handoff")
        st.image(taylor_png, width="stretch")


def render_tab_xai_lab(
    models: Dict[str, Any],
    xai: Dict[str, Any],
    dark: bool,
) -> None:
    # ROW 1: Global TreeSHAP Importance + Beeswarm
    c1, c2 = st.columns([1.0, 1.15], gap="medium")
    with c1:
        with st.container(border=True):
            bar_png = make_shap_global_bar_png(xai["mean_abs_shap"], FEATURE_COLS, dark)
            chart_header_with_menu(
                title="Global TreeSHAP Feature Importance",
                subtitle="Mean |SHAP| impact (MPa) and relative percentage contribution (PSO-XGBoost)",
                menu_key="shap_global_bar",
                png_bytes=bar_png,
                png_filename="GO_Concrete_SHAP_Global_Importance_300dpi.png",
            )
            fig_bar = make_shap_global_bar_plotly(xai["mean_abs_shap"], FEATURE_COLS, dark)
            fx_marker("skeleton-handoff")
            st.plotly_chart(fig_bar, width="stretch", theme=None)

    with c2:
        with st.container(border=True):
            bee_png = cached_beeswarm_png(dark)
            chart_header_with_menu(
                title="SHAP Summary Beeswarm Plot (n = 200)",
                subtitle="Directional effect of high (yellow) vs. low (indigo) feature values on predicted CS (plasma)",
                menu_key="shap_beeswarm",
                png_bytes=bee_png,
                png_filename="GO_Concrete_SHAP_Beeswarm_300dpi.png",
            )
            fx_marker("skeleton-handoff")
            st.image(bee_png, width="stretch")

    # ROW 2: Top-4 SHAP Main-Effect & Interaction Plots
    with st.container(border=True):
        top4_png = cached_top4_interactions_png(dark)
        pairs_txt = " · ".join(
            f"{it['feature_name']} × {it['partner_name']}"
            for it in xai["top4_interactions"]
        )
        chart_header_with_menu(
            title="Top-4 SHAP Main-Effect & Interaction Plots",
            subtitle=f"Auto-detected strongest interaction partners: {pairs_txt}",
            menu_key="shap_top4_int",
            png_bytes=top4_png,
            png_filename="GO_Concrete_SHAP_Top4_Interactions_300dpi.png",
        )
        fx_marker("skeleton-handoff")
        st.image(top4_png, width="stretch")

    # ROW 3: Interactive Local Explanations (SHAP + LIME) for Held-Out Test Specimens (n=40)
    with st.container(border=True):
        st.markdown(
            '<div class="go-section-title">Interactive Local Explanations (TreeSHAP + LIME) — Held-Out Test Specimens (n = 40)</div>'
            '<div class="go-section-sub">Click the magnifying-glass pill to filter test specimens by ID (#1–#40) or observed CS (MPa)</div>',
            unsafe_allow_html=True,
        )

        y_test_vals = np.asarray(xai["y_test"], dtype=float)
        pred_test_pso = np.asarray(xai["preds_test"]["PSO-XGBoost"], dtype=float)
        X_test_df: pd.DataFrame = xai["X_test"]

        specimen_records = [
            {
                "pos": i,
                "label": f"Test #{i+1:02d} (Row {X_test_df.index[i]}) — Obs: {y_test_vals[i]:.1f} MPa | Pred: {pred_test_pso[i]:.1f} MPa",
                "obs": y_test_vals[i],
                "pred": pred_test_pso[i],
                "err": pred_test_pso[i] - y_test_vals[i],
            }
            for i in range(len(y_test_vals))
        ]

        s_col1, s_col2 = st.columns([3.5, 6.5], vertical_alignment="center")
        with s_col1:
            fx_marker("search-expand")
            spec_query = st.text_input(
                "Search Test Specimens",
                value="",
                placeholder="Filter by #ID or CS (e.g. #05, 75, 24)...",
                key="xai_specimen_search",
                label_visibility="collapsed",
            )
        q_clean = spec_query.strip().lower()
        filtered_specs = (
            [r for r in specimen_records if q_clean in r["label"].lower()]
            if q_clean
            else specimen_records
        )
        if not filtered_specs:
            st.warning(f"No held-out test specimens matched '{spec_query}'. Showing all 40 specimens.")
            filtered_specs = specimen_records

        with s_col2:
            chosen = st.selectbox(
                "Select Held-Out Test Specimen",
                options=filtered_specs,
                format_func=lambda r: r["label"],
                key="xai_specimen_picker",
                label_visibility="collapsed",
            )

        spec_pos = int(chosen["pos"])
        spec_row = X_test_df.iloc[spec_pos]
        spec_label = f"Test Specimen #{spec_pos+1:02d}"
        obs_cs = float(chosen["obs"])
        pred_cs = float(chosen["pred"])
        abs_err = abs(pred_cs - obs_cs)
        pct_err = 100.0 * abs_err / max(obs_cs, 1e-6)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Observed CS (Lab)", f"{obs_cs:.2f} MPa")
        m2.metric("PSO-XGBoost Predicted", f"{pred_cs:.2f} MPa", delta=f"{pred_cs - obs_cs:+.2f} MPa")
        m3.metric("Absolute Error", f"{abs_err:.2f} MPa", delta=f"{pct_err:.1f}%", delta_color="off")
        m4.metric(
            "Key Mix",
            f"w/b {spec_row['w/b']:.2f} · CA {spec_row['CA']:.0f}d",
            delta=f"GC {spec_row['GC']:.3f}% · SC {spec_row['SC']:.2f}",
            delta_color="off",
        )

        loc_c1, loc_c2 = st.columns(2, gap="medium")
        with loc_c1:
            spec_shap = np.asarray(xai["shap_values_test"][spec_pos], dtype=float)
            shap_loc_png = make_live_shap_waterfall_png(
                spec_shap,
                FEATURE_COLS,
                [float(spec_row[f]) for f in FEATURE_COLS],
                float(xai["expected_value"]),
                pred_cs,
                dark,
                title=f"TreeSHAP Local Explanation — {spec_label} (Obs: {obs_cs:.1f} MPa)",
            )
            chart_header_with_menu(
                title=f"SHAP Local Breakdown ({spec_label})",
                subtitle="Exact TreeSHAP additive attribution for this unseen specimen",
                menu_key=f"local_shap_{spec_pos}",
                png_bytes=shap_loc_png,
                png_filename=f"GO_Concrete_SHAP_Specimen_{spec_pos+1:02d}_300dpi.png",
            )
            fx_marker("skeleton-handoff")
            st.image(shap_loc_png, width="stretch")

        with loc_c2:
            lime_list = compute_lime_for_test_specimen(spec_pos)
            lime_png = make_lime_bar_png(lime_list, f"{spec_label} (Obs: {obs_cs:.1f} MPa)", dark)
            chart_header_with_menu(
                title=f"LIME Local Surrogate ({spec_label})",
                subtitle="Local interpretable linear surrogate weights (fitted on training distribution)",
                menu_key=f"local_lime_{spec_pos}",
                png_bytes=lime_png,
                png_filename=f"GO_Concrete_LIME_Specimen_{spec_pos+1:02d}_300dpi.png",
            )
            fx_marker("skeleton-handoff")
            st.image(lime_png, width="stretch")

    # ROW 4: 1D-PDP & ICE PLOTS (3x3 GRID)
    with st.container(border=True):
        pdp_png = cached_pdp_ice_png(st.session_state["pdp_show_ice"], dark)
        mode_lbl = "ICE + 1D-PDP Overlay" if st.session_state["pdp_show_ice"] else "1D-PDP Average Only"
        chart_header_with_menu(
            title=f"1D Partial Dependence & ICE Grid — {mode_lbl}",
            subtitle="Marginal effect across all 7 mix design features (toggle ICE overlay via top-right menu)",
            menu_key="pdp_ice_grid",
            png_bytes=pdp_png,
            png_filename=f"GO_Concrete_{'ICE_PDP' if st.session_state['pdp_show_ice'] else '1D_PDP'}_300dpi.png",
            extra_toggle_label="Overlay Individual Conditional Expectation (ICE) Curves",
            extra_toggle_state_key="pdp_show_ice",
        )
        fx_marker("skeleton-handoff")
        st.image(pdp_png, width="stretch")


def render_tab_dataset_explorer(
    df: pd.DataFrame,
    metrics: Dict[str, Any],
    dark: bool,
) -> None:
    # ROW 1: Search Expand Filterable Dataset Table
    with st.container(border=True):
        st.markdown(
            '<div class="go-section-title">Interactive GO-Modified Concrete Dataset (n = 200)</div>'
            '<div class="go-section-sub">Click the magnifying-glass pill to filter by numeric expressions (e.g., CS>70, CA=28, w/b<=0.35) or values</div>',
            unsafe_allow_html=True,
        )
        f1, f2, f3 = st.columns([5.0, 2.5, 2.5], vertical_alignment="center")
        with f1:
            fx_marker("search-expand")
            ds_query = st.text_input(
                "Filter Dataset",
                value="",
                placeholder="Try: CS > 70, CA = 28, w/b <= 0.35, or any number...",
                key="dataset_search_input",
                label_visibility="collapsed",
            )
        filtered_df = filter_dataframe_by_query(df, ds_query)
        with f2:
            st.caption(f"Showing **{len(filtered_df)}** of **{len(df)}** samples")
        with f3:
            fx_marker("btn-progress", id="dl_filtered_dataset")
            st.download_button(
                "⬇ Download Filtered CSV",
                data=filtered_df.to_csv(index=False).encode("utf-8"),
                file_name="GO_Concrete_Dataset_Filtered.csv",
                mime="text/csv",
                key="dl_ds_csv_btn",
                width="stretch",
            )
        st.dataframe(filtered_df, width="stretch", height=300)

    # ROW 2: Table 1 Descriptive Statistics + Pearson Correlation Heatmap
    d_col1, d_col2 = st.columns([1.05, 1.0], gap="medium")
    with d_col1:
        with st.container(border=True):
            st.markdown(
                '<div class="go-section-title">Table 1 — Descriptive Statistics</div>'
                '<div class="go-section-sub">Manuscript summary across all 7 input features and CS target (n = 200)</div>',
                unsafe_allow_html=True,
            )
            stats_df = pd.DataFrame(metrics["descriptive_stats"])
            st.dataframe(stats_df, width="stretch", hide_index=True, height=330)
            fx_marker("btn-progress", id="dl_table1_stats")
            st.download_button(
                "⬇ Export Table 1 (CSV)",
                data=stats_df.to_csv(index=False).encode("utf-8"),
                file_name="Table1_Descriptive_Stats.csv",
                mime="text/csv",
                key="dl_table1_btn",
                width="stretch",
            )

    with d_col2:
        with st.container(border=True):
            corr_png = cached_corr_png(dark)
            chart_header_with_menu(
                title="Pearson Linear Correlation Matrix",
                subtitle="Centered at r = 0 (RdBu_r) annotated to 2 decimal places",
                menu_key="corr_heatmap",
                png_bytes=corr_png,
                png_filename="GO_Concrete_Pearson_Correlation_300dpi.png",
            )
            fx_marker("skeleton-handoff")
            st.image(corr_png, width="stretch")

    # ROW 3: Interactive Parallel Coordinates (Brushable High-Strength Mix Windows)
    with st.container(border=True):
        st.markdown(
            '<div class="go-section-title">Interactive Parallel Coordinate Plot (Brushable Mix Design Windows)</div>'
            '<div class="go-section-sub">Drag directly along any vertical axis (e.g., CS ≥ 70 MPa) to isolate high-performance graphene oxide mix windows</div>',
            unsafe_allow_html=True,
        )
        fig_pc = make_parallel_coordinates_plotly(df, dark)
        fx_marker("skeleton-handoff")
        st.plotly_chart(fig_pc, width="stretch", theme=None)

    # ROW 4: Bivariate KDE Density Contours (3x3 Grid)
    with st.container(border=True):
        kde_png = cached_kde_png(dark)
        chart_header_with_menu(
            title="Bivariate KDE Density Contours — Input Features vs. CS (MPa)",
            subtitle="Joint empirical density contours (YlGnBu) overlaid with all 200 laboratory & literature specimens",
            menu_key="kde_grid",
            png_bytes=kde_png,
            png_filename="GO_Concrete_KDE_Density_Contours_300dpi.png",
        )
        fx_marker("skeleton-handoff")
        st.image(kde_png, width="stretch")


# ------------------------------------------------------------------------------
# MAIN APPLICATION ENTRYPOINT
# ------------------------------------------------------------------------------
def main() -> None:
    init_session_state()

    # Load cached assets
    models = load_all_models()
    metrics = load_metrics_summary()
    xai = load_precomputed_xai()
    df = load_dataset()

    dark = bool(st.session_state["dark_mode"])

    # Inject synchronized Dark/Light CSS & single idempotent parent-DOM interaction engine
    st.markdown(get_theme_css(dark), unsafe_allow_html=True)
    inject_interaction_engine()

    # FIRST-LOAD INTERACTIVE START MORPH & 6-STEP GUIDED BUILD OVERLAY
    if not st.session_state["tutorial_done"]:
        default_mix = {f: float(FEATURE_META[f]["default"]) for f in FEATURE_COLS}
        default_preds = predict_all_models(models, default_mix)
        pso_stats = metrics["models_by_name"]["PSO-XGBoost"]
        render_interactive_tutorial(
            dark=dark,
            live_default_cs=default_preds["PSO-XGBoost"],
            best_test_r2=float(pso_stats["Test_R2"]),
            best_test_rmse=float(pso_stats["Test_RMSE"]),
            model_preds_default=default_preds,
        )
        return

    # --------------------------------------------------------------------------
    # SIDEBAR: BRANDING, THEME TOGGLE SQUASH, TAB NAV, MODEL & 7 MIX SLIDERS
    # --------------------------------------------------------------------------
    with st.sidebar:
        st.markdown(
            """
            <div class="go-sidebar-brand">
                <div class="go-sidebar-logo">🧪 GO-Concrete CS &amp; XAI Lab</div>
                <div class="go-sidebar-meta">Graphene Oxide-Modified Cementitious Composites · n = 200</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # 1. TOGGLE SQUASH — Dark / Light Mode Switch
        fx_marker("toggle-squash")
        st.toggle(
            "Obsidian Dark Mode" if dark else "Academic Light Mode",
            key="dark_mode",
            help="Dynamically switches both the Streamlit UI and every Plotly/Matplotlib figure.",
        )

        # 2. TAP PILL GLIDE — Sidebar Tab Navigation
        st.caption("NAVIGATION")
        tab_ids = [tab["id"] for tab in TABS]
        if "sidebar_tab_radio" not in st.session_state:
            st.session_state["sidebar_tab_radio"] = st.session_state["active_tab"]
        fx_marker("pill-glide", group="sidebar_tabs", variant="sidebar")
        st.radio(
            "Sidebar Navigation",
            options=tab_ids,
            key="sidebar_tab_radio",
            on_change=_sync_tab_from_sidebar,
            horizontal=True,
            label_visibility="collapsed",
        )

        # Active Model Selector + Quick Badge
        st.caption("ACTIVE PREDICTION MODEL")
        if "sidebar_model_select" not in st.session_state:
            st.session_state["sidebar_model_select"] = st.session_state["active_model"]
        st.selectbox(
            "Model",
            options=MODEL_ORDER,
            key="sidebar_model_select",
            on_change=_sync_model_from_sidebar,
            label_visibility="collapsed",
        )
        cur_m = st.session_state["active_model"]
        cur_m_stats = metrics["models_by_name"][cur_m]
        st.markdown(
            f"""
            <div class="go-model-badge">
                <span>{cur_m}</span>
                <strong>Test R²: {cur_m_stats['Test_R2']:.4f}</strong>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # 7 Mix Design Inputs (Synced Slider + Precise Numeric Input)
        st.caption("MIX DESIGN PARAMETERS (EXACT BOUNDS)")
        for feat in FEATURE_COLS:
            meta = FEATURE_META[feat]
            st.markdown(
                f"""
                <div class="go-feat-label">
                    <span class="go-feat-name">{meta['short']} · {meta['name']}</span>
                    <span class="go-feat-range">{meta['min']:g}–{meta['max']:g} {meta['unit']}</span>
                </div>
                """,
                unsafe_allow_html=True,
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

        # 7. HOLD TO CONFIRM — Hold to Reset All Sliders (0.8s)
        fx_marker("hold-confirm")
        st.button(
            "⏱ Hold to Reset All Sliders",
            key="btn_hold_reset_sliders",
            on_click=_reset_all_sliders,
            width="stretch",
            help="Press and hold for 0.8 seconds to reset all 7 mix parameters to dataset medians.",
        )

        # Replay Interactive Build
        if st.button(
            "✨ Replay Interactive Build",
            key="btn_replay_tutorial",
            width="stretch",
        ):
            st.session_state["tutorial_done"] = False
            st.rerun()

    # --------------------------------------------------------------------------
    # MAIN WORKSPACE TOP BAR, GLIDE NAVIGATION & MAGNETIC CTA
    # --------------------------------------------------------------------------
    pso_r2 = metrics["models_by_name"]["PSO-XGBoost"]["Test_R2"]
    st.markdown(
        f"""
        <div class="go-topbar">
            <div>
                <div class="go-topbar-title">GO-Concrete CS Predictor &amp; XAI Lab</div>
                <div class="go-topbar-sub">
                    Graphene Oxide-Modified Concrete Compressive Strength Prediction &amp; Explainable AI Platform
                </div>
            </div>
            <div class="go-chip-row">
                <span class="go-chip"><span class="go-chip-dot"></span>PSO-XGBoost Test R² = {pso_r2:.4f}</span>
                <span class="go-chip">200 Samples (160 Train / 40 Test)</span>
                <span class="go-chip">{'Obsidian Dark' if dark else 'Academic Light'}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Top Tap Pill Glide Nav + Magnetic Primary CTA
    nav_c1, nav_c2 = st.columns([7.8, 2.2], vertical_alignment="center")
    with nav_c1:
        if "top_tab_radio" not in st.session_state:
            st.session_state["top_tab_radio"] = st.session_state["active_tab"]
        fx_marker("pill-glide", group="main_top_tabs")
        st.radio(
            "Primary Workspace Tabs",
            options=[tab["id"] for tab in TABS],
            format_func=lambda tid: next(
                f"{t['icon']}  {t['label']}" for t in TABS if t["id"] == tid
            ),
            horizontal=True,
            key="top_tab_radio",
            on_change=_sync_tab_from_top,
            label_visibility="collapsed",
        )
    with nav_c2:
        fx_marker("magnetic")
        st.button(
            "⚡ Predict & Analyze",
            type="primary",
            key="btn_magnetic_predict",
            on_click=_on_predict_analyze_click,
            width="stretch",
            help="Jump to Live Predictor and refresh mix inference & TreeSHAP attribution.",
        )
        if st.session_state.pop("show_predict_toast", False):
            st.toast(
                f"Analyzed mix with {st.session_state['active_model']} — TreeSHAP & What-If synced!",
                icon="⚡",
            )

    # Secondary Tap Pill Glide: 6-Model Quick Selector Bar
    if "top_model_radio" not in st.session_state:
        st.session_state["top_model_radio"] = st.session_state["active_model"]
    fx_marker("pill-glide", group="main_model_selector")
    st.radio(
        "Active Model Selector",
        options=MODEL_ORDER,
        horizontal=True,
        key="top_model_radio",
        on_change=_sync_model_from_top,
        label_visibility="collapsed",
    )
    st.caption(
        f"**{st.session_state['active_model']}** — {MODEL_DESCRIPTIONS[st.session_state['active_model']]}"
    )

    # ROUTE ACTIVE TAB
    active_tab = st.session_state["active_tab"]
    if active_tab == "Live Predictor":
        render_tab_live_predictor(models, metrics, xai, df, dark)
    elif active_tab == "Benchmarking":
        render_tab_benchmarking(metrics, xai, dark)
    elif active_tab == "XAI Lab":
        render_tab_xai_lab(models, xai, dark)
    else:
        render_tab_dataset_explorer(df, metrics, dark)


if __name__ == "__main__":
    main()
