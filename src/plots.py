"""Publication-grade dark/light-aware Plotly & Matplotlib charts with 300 DPI PNG export.

Every Matplotlib figure is rendered with an explicit theme palette, exported cleanly
to PNG bytes, and immediately closed via plt.close(fig) inside a finally block to
guarantee zero memory leaks on 8GB RAM laptops and Streamlit Community Cloud.
"""

from __future__ import annotations

import io
from typing import Any, Dict, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.config import FEATURE_COLS, MODEL_COLORS, MODEL_MARKERS, NOTEBOOK_MODEL_ORDER, TARGET_COL
from src.theme import get_theme_tokens


# ------------------------------------------------------------------------------
# SHARED MATPLOTLIB / PLOTLY HELPERS
# ------------------------------------------------------------------------------
def fig_to_png_bytes(fig: plt.Figure, dpi: int = 300, facecolor: str | None = None) -> bytes:
    """Serialize a Matplotlib figure to PNG bytes and ALWAYS close it immediately."""
    buf = io.BytesIO()
    try:
        fig.savefig(
            buf,
            format="png",
            dpi=dpi,
            bbox_inches="tight",
            facecolor=facecolor if facecolor is not None else fig.get_facecolor(),
            edgecolor="none",
        )
        buf.seek(0)
        return buf.getvalue()
    finally:
        plt.close(fig)


def _style_ax(ax: plt.Axes, t: Dict[str, str], keep_grid: bool = True) -> None:
    """Apply clean publication spines, grid, and tick colors for Dark or Light mode."""
    ax.set_facecolor(t["plot_bg"])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(t["spine"])
    ax.spines["bottom"].set_color(t["spine"])
    ax.spines["left"].set_linewidth(0.95)
    ax.spines["bottom"].set_linewidth(0.95)
    ax.tick_params(colors=t["text"], labelsize=9)
    ax.xaxis.label.set_color(t["text"])
    ax.yaxis.label.set_color(t["text"])
    ax.title.set_color(t["text_strong"])
    if keep_grid:
        ax.grid(True, linestyle="--", linewidth=0.65, alpha=0.45, color=t["grid"])
    else:
        ax.grid(False)


def _plotly_layout(fig: go.Figure, t: Dict[str, str], title: str = "", height: int = 380) -> go.Figure:
    """Apply synchronized dark/light theme styling to any Plotly figure."""
    fig.update_layout(
        template=t["plotly_template"],
        title=dict(text=title, font=dict(size=14, color=t["text_strong"]), x=0.01, xanchor="left")
        if title
        else None,
        paper_bgcolor=t["plot_paper"],
        plot_bgcolor=t["plot_bg"],
        font=dict(family="Inter, Segoe UI, sans-serif", color=t["text"], size=12),
        height=height,
        margin=dict(l=16, r=18, t=42 if title else 18, b=28),
        hoverlabel=dict(
            bgcolor=t["card_solid"],
            bordercolor=t["border_strong"],
            font=dict(color=t["text_strong"], size=12),
        ),
    )
    return fig


# ------------------------------------------------------------------------------
# TAB 1: 6-MODEL LIVE PREDICTION COMPARISON
# ------------------------------------------------------------------------------
def make_6model_comparison_plotly(
    preds_dict: Dict[str, float],
    active_model: str,
    median_cs: float,
    dark: bool,
    show_median_line: bool = True,
) -> go.Figure:
    t = get_theme_tokens(dark)
    ordered = sorted(preds_dict.items(), key=lambda kv: kv[1])
    names = [k for k, _ in ordered]
    vals = [float(v) for _, v in ordered]
    colors = [
        t["accent"] if (k == active_model and dark) else MODEL_COLORS[k]
        for k in names
    ]
    line_widths = [2.6 if k == active_model else 0.8 for k in names]
    line_colors = [t["text_strong"] if k == active_model else t["border"] for k in names]

    fig = go.Figure(
        go.Bar(
            x=vals,
            y=names,
            orientation="h",
            marker=dict(color=colors, line=dict(color=line_colors, width=line_widths)),
            text=[f"<b>{v:.2f} MPa</b>" if k == active_model else f"{v:.2f} MPa" for k, v in ordered],
            textposition="outside",
            textfont=dict(color=t["text"], size=11),
            hovertemplate="<b>%{y}</b><br>Predicted CS: %{x:.2f} MPa<extra></extra>",
        )
    )
    if show_median_line:
        fig.add_vline(
            x=median_cs,
            line_width=1.6,
            line_dash="dash",
            line_color=t["muted"],
            annotation_text=f"Dataset Median ({median_cs:.2f} MPa)",
            annotation_position="top right",
            annotation_font=dict(color=t["muted"], size=11),
        )
    max_x = max(vals + [median_cs]) * 1.18
    fig.update_xaxes(title_text="Predicted Compressive Strength (MPa)", range=[0, max_x], gridcolor=t["grid"], zerolinecolor=t["spine"])
    fig.update_yaxes(title_text="", gridcolor="rgba(0,0,0,0)")
    return _plotly_layout(fig, t, height=340)


def make_6model_comparison_png(
    preds_dict: Dict[str, float],
    active_model: str,
    median_cs: float,
    dark: bool,
    show_median_line: bool = True,
) -> bytes:
    t = get_theme_tokens(dark)
    ordered = sorted(preds_dict.items(), key=lambda kv: kv[1])
    names = [k for k, _ in ordered]
    vals = [float(v) for _, v in ordered]

    fig, ax = plt.subplots(figsize=(8.2, 4.4), facecolor=t["plot_paper"])
    colors = [t["accent"] if (k == active_model and dark) else MODEL_COLORS[k] for k in names]
    edges = [t["text_strong"] if k == active_model else t["spine"] for k in names]
    lws = [2.0 if k == active_model else 0.7 for k in names]

    bars = ax.barh(names, vals, color=colors, edgecolor=edges, linewidth=lws, height=0.6)
    if show_median_line:
        ax.axvline(median_cs, linestyle="--", color=t["muted"], linewidth=1.4, label=f"Dataset Median ({median_cs:.2f} MPa)")
        ax.legend(loc="lower right", facecolor=t["legend_bg"], edgecolor=t["legend_edge"], labelcolor=t["text"])
    for bar, val, name in zip(bars, vals, names):
        ax.text(
            val + max(vals) * 0.018,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.2f} MPa" + (" ★" if name == active_model else ""),
            va="center",
            ha="left",
            fontsize=9.2,
            fontweight="bold" if name == active_model else "normal",
            color=t["text_strong"] if name == active_model else t["text"],
        )
    ax.set_xlim(0, max(vals + [median_cs]) * 1.22)
    ax.set_xlabel("Predicted Compressive Strength, CS (MPa)", fontweight="bold")
    ax.set_title("Live 6-Model Compressive Strength Comparison", fontweight="bold", pad=10)
    _style_ax(ax, t)
    fig.tight_layout()
    return fig_to_png_bytes(fig, dpi=300, facecolor=t["plot_paper"])


# ------------------------------------------------------------------------------
# TAB 1: LIVE TREESHAP WATERFALL (CURRENT INPUTS)
# ------------------------------------------------------------------------------
def make_live_shap_waterfall_plotly(
    shap_vals: np.ndarray,
    feature_names: Sequence[str],
    feature_vals: Sequence[float],
    base_value: float,
    pred_cs: float,
    dark: bool,
) -> go.Figure:
    t = get_theme_tokens(dark)
    order = np.argsort(np.abs(shap_vals))[::-1]
    labels = [f"{feature_names[i]} = {feature_vals[i]:g}" for i in order]
    deltas = [float(shap_vals[i]) for i in order]

    measures = ["absolute"] + ["relative"] * len(deltas) + ["total"]
    x_labels = ["Base E[f(X)]"] + labels + ["Predicted CS"]
    y_vals = [float(base_value)] + deltas + [float(pred_cs)]
    text_labels = (
        [f"{base_value:.2f}"]
        + [f"{d:+.2f}" for d in deltas]
        + [f"<b>{pred_cs:.2f}</b>"]
    )

    fig = go.Figure(
        go.Waterfall(
            orientation="v",
            measure=measures,
            x=x_labels,
            y=y_vals,
            text=text_labels,
            textposition="outside",
            textfont=dict(size=10.5, color=t["text"]),
            connector=dict(line=dict(color=t["spine"], width=1.0, dash="dot")),
            increasing=dict(marker=dict(color=t["shap_pos"])),
            decreasing=dict(marker=dict(color=t["shap_neg"])),
            totals=dict(marker=dict(color=t["accent"])),
            hovertemplate="<b>%{x}</b><br>Contribution: %{text} MPa<extra></extra>",
        )
    )
    y_min = min(base_value, pred_cs, base_value + float(np.min(np.cumsum(deltas)))) - 6.0
    y_max = max(base_value, pred_cs, base_value + float(np.max(np.cumsum(deltas)))) + 8.0
    fig.update_yaxes(title_text="Compressive Strength (MPa)", range=[max(0, y_min), y_max], gridcolor=t["grid"])
    fig.update_xaxes(tickangle=-25, gridcolor="rgba(0,0,0,0)")
    return _plotly_layout(fig, t, height=340)


def make_live_shap_waterfall_png(
    shap_vals: np.ndarray,
    feature_names: Sequence[str],
    feature_vals: Sequence[float],
    base_value: float,
    pred_cs: float,
    dark: bool,
    title: str = "Live TreeSHAP Feature Contributions (PSO-XGBoost)",
) -> bytes:
    t = get_theme_tokens(dark)
    order = np.argsort(np.abs(shap_vals))
    labels = [f"{feature_names[i]} = {feature_vals[i]:g}" for i in order]
    vals = [float(shap_vals[i]) for i in order]
    colors = [t["shap_pos"] if v >= 0 else t["shap_neg"] for v in vals]

    fig, ax = plt.subplots(figsize=(8.2, 4.4), facecolor=t["plot_paper"])
    bars = ax.barh(labels, vals, color=colors, edgecolor=t["spine"], linewidth=0.7, height=0.62)
    ax.axvline(0, color=t["text"], linewidth=1.0)
    span = max(abs(min(vals)), abs(max(vals)), 1.0)
    for bar, v in zip(bars, vals):
        offset = span * 0.03 if v >= 0 else -span * 0.03
        ha = "left" if v >= 0 else "right"
        ax.text(
            v + offset,
            bar.get_y() + bar.get_height() / 2,
            f"{v:+.2f} MPa",
            va="center",
            ha=ha,
            fontsize=8.8,
            fontweight="bold",
            color=t["text"],
        )
    ax.set_xlim(-span * 1.28, span * 1.28)
    ax.set_xlabel("SHAP Contribution to Predicted CS (MPa)", fontweight="bold")
    ax.set_title(
        f"{title}\nBase E[f(X)] = {base_value:.2f} MPa  →  Predicted CS = {pred_cs:.2f} MPa",
        fontweight="bold",
        fontsize=10.5,
        pad=10,
    )
    _style_ax(ax, t)
    fig.tight_layout()
    return fig_to_png_bytes(fig, dpi=300, facecolor=t["plot_paper"])


# ------------------------------------------------------------------------------
# TAB 1: 1D WHAT-IF SENSITIVITY CURVE
# ------------------------------------------------------------------------------
def make_whatif_sensitivity_plotly(
    feat_name: str,
    feat_label: str,
    feat_unit: str,
    grid_x: np.ndarray,
    pred_y: np.ndarray,
    cur_x: float,
    cur_y: float,
    active_model: str,
    dark: bool,
) -> go.Figure:
    t = get_theme_tokens(dark)
    line_col = t["accent"] if dark else MODEL_COLORS[active_model]
    fill_rgba = "rgba(45, 212, 191, 0.14)" if dark else "rgba(0, 114, 178, 0.12)"

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=grid_x,
            y=pred_y,
            mode="lines",
            name=f"{active_model} Response",
            line=dict(color=line_col, width=3.0),
            fill="tozeroy",
            fillcolor=fill_rgba,
            hovertemplate=f"{feat_name}: %{{x:.3g}} {feat_unit}<br>Predicted CS: %{{y:.2f}} MPa<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[cur_x],
            y=[cur_y],
            mode="markers+text",
            name="Current Mix",
            marker=dict(size=13, color=t["accent_warm"], symbol="diamond", line=dict(color=t["text_strong"], width=1.8)),
            text=[f"  Current: {cur_y:.2f} MPa"],
            textposition="top right",
            textfont=dict(color=t["text_strong"], size=11),
            hovertemplate=f"<b>Current Mix</b><br>{feat_name} = {cur_x:g} {feat_unit}<br>CS = {cur_y:.2f} MPa<extra></extra>",
        )
    )
    y_pad = max(3.0, (float(np.max(pred_y)) - float(np.min(pred_y))) * 0.18)
    fig.update_xaxes(title_text=f"{feat_label} ({feat_unit})", gridcolor=t["grid"])
    fig.update_yaxes(
        title_text="Predicted CS (MPa)",
        range=[max(0, float(np.min(pred_y)) - y_pad), float(np.max(pred_y)) + y_pad],
        gridcolor=t["grid"],
    )
    fig.update_layout(legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0))
    return _plotly_layout(fig, t, height=340)


def make_whatif_sensitivity_png(
    feat_name: str,
    feat_label: str,
    feat_unit: str,
    grid_x: np.ndarray,
    pred_y: np.ndarray,
    cur_x: float,
    cur_y: float,
    active_model: str,
    dark: bool,
) -> bytes:
    t = get_theme_tokens(dark)
    line_col = t["accent"] if dark else MODEL_COLORS[active_model]
    fig, ax = plt.subplots(figsize=(8.0, 4.3), facecolor=t["plot_paper"])
    ax.plot(grid_x, pred_y, color=line_col, linewidth=2.4, label=f"{active_model} Response")
    ax.fill_between(grid_x, pred_y, float(np.min(pred_y)) * 0.92, color=line_col, alpha=0.14)
    ax.scatter([cur_x], [cur_y], color=t["accent_warm"], s=95, marker="D", edgecolors=t["text_strong"], linewidths=1.2, zorder=6, label=f"Current ({cur_x:g} → {cur_y:.2f} MPa)")
    ax.set_xlabel(f"{feat_label} ({feat_unit})", fontweight="bold")
    ax.set_ylabel("Predicted CS (MPa)", fontweight="bold")
    ax.set_title(f"1D What-If Sensitivity: {feat_name} ({active_model})", fontweight="bold", pad=10)
    ax.legend(loc="best", facecolor=t["legend_bg"], edgecolor=t["legend_edge"], labelcolor=t["text"])
    _style_ax(ax, t)
    fig.tight_layout()
    return fig_to_png_bytes(fig, dpi=300, facecolor=t["plot_paper"])


# ------------------------------------------------------------------------------
# TAB 2: ACTUAL VS PREDICTED PARITY SCATTER PLOTS (2x3 GRID)
# ------------------------------------------------------------------------------
def make_parity_grid_png(
    y_true: np.ndarray,
    preds_dict: Dict[str, np.ndarray],
    split_label: str,
    show_error_band: bool,
    dark: bool,
    dpi: int = 240,
) -> bytes:
    t = get_theme_tokens(dark)
    y_arr = np.asarray(y_true, dtype=float)
    fig, axes = plt.subplots(2, 3, figsize=(14.2, 8.8), facecolor=t["plot_paper"])
    axes_flat = axes.flatten()
    panel_labels = ["(a)", "(b)", "(c)", "(d)", "(e)", "(f)"]

    lo = min(float(y_arr.min()), min(float(np.min(p)) for p in preds_dict.values())) - 4.0
    hi = max(float(y_arr.max()), max(float(np.max(p)) for p in preds_dict.values())) + 4.0
    line_x = np.linspace(lo, hi, 200)

    for idx, name in enumerate(NOTEBOOK_MODEL_ORDER):
        ax = axes_flat[idx]
        y_pred = np.asarray(preds_dict[name], dtype=float)
        r2 = r2_score(y_arr, y_pred)
        rmse = float(np.sqrt(mean_squared_error(y_arr, y_pred)))
        mae = float(mean_absolute_error(y_arr, y_pred))

        if show_error_band:
            ax.fill_between(
                line_x,
                0.80 * line_x,
                1.20 * line_x,
                color=t["error_band_mpl"],
                alpha=0.68 if not dark else 0.55,
                label="±20% Error Band",
            )
            ax.plot(line_x, 0.80 * line_x, linestyle="--", color=t["muted"], linewidth=0.95)
            ax.plot(line_x, 1.20 * line_x, linestyle="--", color=t["muted"], linewidth=0.95)

        ax.plot(line_x, line_x, color=t["ideal_line"], linewidth=1.65, label="1:1 Ideal Fit")
        ax.scatter(
            y_arr,
            y_pred,
            s=40,
            color=MODEL_COLORS[name],
            alpha=0.90,
            edgecolors=t["scatter_edge"],
            linewidths=0.55,
            label=f"{split_label} (n = {len(y_arr)})",
            zorder=5,
        )
        ax.text(
            0.04,
            0.94,
            f"$R^2$ = {r2:.4f}\nRMSE = {rmse:.2f} MPa\nMAE = {mae:.2f} MPa",
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=8.8,
            color=t["text_strong"],
            bbox=dict(
                boxstyle="round,pad=0.35",
                facecolor=t["legend_bg"],
                edgecolor=t["legend_edge"],
                alpha=0.94,
            ),
        )
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_xlabel("Observed CS (MPa)", fontweight="bold")
        ax.set_ylabel("Predicted CS (MPa)", fontweight="bold")
        ax.set_title(f"{panel_labels[idx]} {name}", fontweight="bold", pad=8)
        _style_ax(ax, t)
        if idx == 0:
            ax.legend(
                loc="lower right",
                fontsize=8.0,
                facecolor=t["legend_bg"],
                edgecolor=t["legend_edge"],
                labelcolor=t["text"],
            )

    fig.suptitle(
        f"Actual vs. Predicted Compressive Strength — {split_label} Set (n = {len(y_arr)})",
        fontsize=13,
        fontweight="bold",
        color=t["text_strong"],
        y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    return fig_to_png_bytes(fig, dpi=dpi, facecolor=t["plot_paper"])


# ------------------------------------------------------------------------------
# TAB 2: REGRESSION ERROR CHARACTERISTIC (REC) CURVES
# ------------------------------------------------------------------------------
def make_rec_curves_plotly(
    y_train: np.ndarray,
    preds_train: Dict[str, np.ndarray],
    y_test: np.ndarray,
    preds_test: Dict[str, np.ndarray],
    dark: bool,
) -> go.Figure:
    t = get_theme_tokens(dark)
    tol = np.linspace(0, 22, 220)
    fig = make_subplots(
        rows=1,
        cols=2,
        shared_yaxes=True,
        subplot_titles=(f"(a) Training Set (n = {len(y_train)})", f"(b) Unseen Testing Set (n = {len(y_test)})"),
        horizontal_spacing=0.06,
    )
    for col_idx, (y_true, p_dict) in enumerate([(y_train, preds_train), (y_test, preds_test)], start=1):
        y_arr = np.asarray(y_true, dtype=float)
        for name in NOTEBOOK_MODEL_ORDER:
            abs_err = np.abs(y_arr - np.asarray(p_dict[name], dtype=float))
            acc = [(abs_err <= eps).mean() * 100.0 for eps in tol]
            lw = 3.2 if name == "PSO-XGBoost" else 1.8
            fig.add_trace(
                go.Scatter(
                    x=tol,
                    y=acc,
                    mode="lines",
                    name=name,
                    legendgroup=name,
                    showlegend=(col_idx == 1),
                    line=dict(color=MODEL_COLORS[name], width=lw),
                    hovertemplate=f"<b>{name}</b><br>Tolerance: %{{x:.1f}} MPa<br>Accuracy: %{{y:.1f}}%<extra></extra>",
                ),
                row=1,
                col=col_idx,
            )
    fig.update_xaxes(title_text="Absolute Error Tolerance (MPa)", range=[0, 22], gridcolor=t["grid"])
    fig.update_yaxes(title_text="Cumulative Accuracy (%)", range=[0, 103], gridcolor=t["grid"], row=1, col=1)
    fig.update_yaxes(range=[0, 103], gridcolor=t["grid"], row=1, col=2)
    fig.update_layout(legend=dict(orientation="h", yanchor="bottom", y=-0.22, xanchor="center", x=0.5))
    return _plotly_layout(fig, t, height=400)


def make_rec_curves_png(
    y_train: np.ndarray,
    preds_train: Dict[str, np.ndarray],
    y_test: np.ndarray,
    preds_test: Dict[str, np.ndarray],
    dark: bool,
) -> bytes:
    t = get_theme_tokens(dark)
    tol = np.linspace(0, 22, 300)
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.0), sharey=True, facecolor=t["plot_paper"])
    for ax, y_true, p_dict, sub_title in [
        (axes[0], y_train, preds_train, f"(a) Training Set (n = {len(y_train)})"),
        (axes[1], y_test, preds_test, f"(b) Unseen Testing Set (n = {len(y_test)})"),
    ]:
        y_arr = np.asarray(y_true, dtype=float)
        for name in NOTEBOOK_MODEL_ORDER:
            abs_err = np.abs(y_arr - np.asarray(p_dict[name], dtype=float))
            acc = [(abs_err <= eps).mean() * 100.0 for eps in tol]
            lw = 2.8 if name == "PSO-XGBoost" else 1.7
            ax.plot(tol, acc, color=MODEL_COLORS[name], linewidth=lw, label=name)
        ax.set_xlabel("Absolute Error Tolerance (MPa)", fontweight="bold")
        ax.set_title(sub_title, fontweight="bold", pad=10)
        ax.set_xlim(0, 22)
        ax.set_ylim(0, 103)
        _style_ax(ax, t)
        ax.legend(loc="lower right", fontsize=8.8, facecolor=t["legend_bg"], edgecolor=t["legend_edge"], labelcolor=t["text"])

    axes[0].set_ylabel("Cumulative Accuracy (%)", fontweight="bold")
    fig.suptitle("Regression Error Characteristic (REC) Curves", fontsize=13, fontweight="bold", color=t["text_strong"], y=1.01)
    fig.tight_layout()
    return fig_to_png_bytes(fig, dpi=300, facecolor=t["plot_paper"])


# ------------------------------------------------------------------------------
# TAB 2: 2-PANEL TAYLOR DIAGRAM (TRAINING & TESTING)
# ------------------------------------------------------------------------------
def make_taylor_diagram_png(
    y_train: np.ndarray,
    preds_train: Dict[str, np.ndarray],
    y_test: np.ndarray,
    preds_test: Dict[str, np.ndarray],
    dark: bool,
    dpi: int = 260,
) -> bytes:
    t = get_theme_tokens(dark)
    fig, axes = plt.subplots(
        1, 2, figsize=(13.4, 6.2), subplot_kw={"projection": "polar"}, facecolor=t["plot_paper"]
    )
    panels = [
        (axes[0], np.asarray(y_train, dtype=float), preds_train, f"(a) Training Set (n = {len(y_train)})"),
        (axes[1], np.asarray(y_test, dtype=float), preds_test, f"(b) Unseen Testing Set (n = {len(y_test)})"),
    ]
    corrs = [0.0, 0.2, 0.4, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0]
    theta_line = np.linspace(0, np.pi / 2, 200)
    handles, labels = [], []

    for idx, (ax, y_true, p_dict, sub_title) in enumerate(panels):
        ax.set_facecolor(t["plot_bg"])
        ref_std = float(np.std(y_true, ddof=1))
        max_std = ref_std * 1.40

        ax.set_thetamin(0)
        ax.set_thetamax(90)
        ax.set_rlim(0, max_std)
        ax.set_theta_zero_location("E")
        ax.set_thetagrids(np.degrees(np.arccos(corrs)), labels=[str(c) for c in corrs], fontsize=8.8, color=t["text"])
        ax.tick_params(axis="y", colors=t["text"], labelsize=8.8)
        ax.spines["polar"].set_color(t["spine"])
        ax.set_xlabel("Standard Deviation (MPa)", labelpad=12, fontweight="bold", color=t["text"])
        ax.set_title(sub_title, pad=18, fontsize=11.5, fontweight="bold", color=t["text_strong"])
        ax.grid(True, linestyle="--", alpha=0.45, color=t["grid"])

        # Observed Reference Star & Arc
        h_ref = ax.plot(
            0,
            ref_std,
            marker="*",
            markersize=16,
            color=t["ref_color"],
            linestyle="None",
            label="Observed Reference",
            zorder=10,
        )[0]
        ax.plot(
            theta_line,
            np.full_like(theta_line, ref_std),
            linestyle="--",
            color=t["ref_color"],
            linewidth=1.15,
            alpha=0.72,
        )

        # Centered RMSD contours
        for rms_frac in [0.25, 0.50, 0.75]:
            r_c = ref_std * rms_frac
            circle_t = np.linspace(0, 2 * np.pi, 360)
            x_c = ref_std + r_c * np.cos(circle_t)
            y_c = r_c * np.sin(circle_t)
            r_pol = np.sqrt(x_c**2 + y_c**2)
            t_pol = np.arctan2(y_c, x_c)
            mask = (t_pol >= 0) & (t_pol <= np.pi / 2) & (r_pol <= max_std)
            ax.plot(t_pol[mask], r_pol[mask], linestyle=":", color=t["muted"], linewidth=0.95, alpha=0.75)

        if idx == 0:
            handles.append(h_ref)
            labels.append("Observed Reference")

        for name in NOTEBOOK_MODEL_ORDER:
            p = np.asarray(p_dict[name], dtype=float)
            std_p = float(np.std(p, ddof=1))
            r_p = float(np.corrcoef(y_true, p)[0, 1])
            theta_p = float(np.arccos(np.clip(r_p, -1.0, 1.0)))
            ms = 14 if name == "PSO-XGBoost" else 9
            h = ax.plot(
                theta_p,
                std_p,
                marker=MODEL_MARKERS[name],
                markersize=ms,
                color=MODEL_COLORS[name],
                markeredgecolor=t["scatter_edge"],
                markeredgewidth=0.9,
                linestyle="None",
                label=name,
                zorder=9 if name == "PSO-XGBoost" else 7,
            )[0]
            if idx == 0:
                handles.append(h)
                labels.append(name)

        ax.text(
            0.78,
            0.85,
            "Correlation (r)",
            transform=ax.transAxes,
            fontsize=9.2,
            fontweight="bold",
            color=t["muted"],
            rotation=-45,
        )

    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=4,
        frameon=True,
        facecolor=t["legend_bg"],
        edgecolor=t["legend_edge"],
        labelcolor=t["text"],
        fontsize=9.2,
        bbox_to_anchor=(0.5, -0.02),
    )
    fig.suptitle(
        "2-Panel Taylor Diagram — Standard Deviation, Correlation (r) & Centered RMSD",
        fontsize=13,
        fontweight="bold",
        color=t["text_strong"],
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0.08, 1, 0.94])
    return fig_to_png_bytes(fig, dpi=dpi, facecolor=t["plot_paper"])


# ------------------------------------------------------------------------------
# TAB 3: GLOBAL SHAP IMPORTANCE BAR PLOT
# ------------------------------------------------------------------------------
def make_shap_global_bar_plotly(
    mean_abs_shap: np.ndarray,
    feature_names: Sequence[str],
    dark: bool,
) -> go.Figure:
    t = get_theme_tokens(dark)
    order = np.argsort(mean_abs_shap)
    sorted_feats = [feature_names[i] for i in order]
    sorted_vals = [float(mean_abs_shap[i]) for i in order]
    total = sum(sorted_vals) or 1.0
    pcts = [100.0 * v / total for v in sorted_vals]

    palette = [
        "#38BDF8" if i == len(sorted_vals) - 1 else (t["accent"] if dark else "#0072B2")
        for i in range(len(sorted_vals))
    ]
    fig = go.Figure(
        go.Bar(
            x=sorted_vals,
            y=sorted_feats,
            orientation="h",
            marker=dict(color=palette, line=dict(color=t["border"], width=0.8)),
            text=[f"<b>{v:.3f} MPa</b> ({p:.1f}%)" for v, p in zip(sorted_vals, pcts)],
            textposition="outside",
            textfont=dict(color=t["text"], size=11),
            hovertemplate="<b>%{y}</b><br>Mean |SHAP|: %{x:.3f} MPa<extra></extra>",
        )
    )
    fig.update_xaxes(title_text="Mean |SHAP Value| (Average Impact on CS, MPa)", range=[0, max(sorted_vals) * 1.32], gridcolor=t["grid"])
    fig.update_yaxes(title_text="", gridcolor="rgba(0,0,0,0)")
    return _plotly_layout(fig, t, height=360)


def make_shap_global_bar_png(
    mean_abs_shap: np.ndarray,
    feature_names: Sequence[str],
    dark: bool,
) -> bytes:
    t = get_theme_tokens(dark)
    order = np.argsort(mean_abs_shap)
    sorted_feats = [feature_names[i] for i in order]
    sorted_vals = np.asarray(mean_abs_shap[order], dtype=float)
    total_shap = float(sorted_vals.sum()) or 1.0
    colors_bar = matplotlib.colormaps["viridis"](np.linspace(0.26, 0.88, len(sorted_feats)))

    fig, ax = plt.subplots(figsize=(8.8, 4.8), facecolor=t["plot_paper"])
    bars = ax.barh(sorted_feats, sorted_vals, color=colors_bar, edgecolor=t["spine"], linewidth=0.7, height=0.62)
    for bar, val in zip(bars, sorted_vals):
        pct = 100.0 * val / total_shap
        ax.text(
            val + max(sorted_vals) * 0.02,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.3f} MPa ({pct:.1f}%)",
            va="center",
            ha="left",
            fontsize=9.2,
            fontweight="bold",
            color=t["text"],
        )
    ax.set_xlim(0, max(sorted_vals) * 1.34)
    ax.set_xlabel("Mean |SHAP Value| (Average Impact on Predicted CS, MPa)", fontweight="bold")
    ax.set_title("Global Feature Importance Ranking via TreeSHAP (PSO-XGBoost)", fontweight="bold", pad=12)
    _style_ax(ax, t)
    fig.tight_layout()
    return fig_to_png_bytes(fig, dpi=300, facecolor=t["plot_paper"])


# ------------------------------------------------------------------------------
# TAB 3: SHAP SUMMARY BEESWARM (DARK/LIGHT-AWARE, PLASMA COLORMAP)
# ------------------------------------------------------------------------------
def make_shap_beeswarm_png(
    shap_values_all: np.ndarray,
    X_df: pd.DataFrame,
    dark: bool,
    dpi: int = 260,
) -> bytes:
    """Publication-grade dark/light-aware TreeSHAP beeswarm plot (plasma colormap)."""
    t = get_theme_tokens(dark)
    feature_names = list(X_df.columns)
    mean_abs = np.abs(shap_values_all).mean(axis=0)
    order = np.argsort(mean_abs)  # bottom -> top (most important on top)

    fig, ax = plt.subplots(figsize=(9.4, 5.4), facecolor=t["plot_paper"])
    cmap = matplotlib.colormaps["plasma"]
    rng = np.random.default_rng(42)

    ax.axvline(0, color=t["muted"], linewidth=1.1, linestyle="--", zorder=1)

    for row_idx, f_idx in enumerate(order):
        sv = np.asarray(shap_values_all[:, f_idx], dtype=float)
        fv = X_df.iloc[:, f_idx].to_numpy(dtype=float)
        # Robust percentile normalization for visual color spread
        lo_p, hi_p = np.percentile(fv, 3), np.percentile(fv, 97)
        if hi_p - lo_p < 1e-12:
            norm_fv = np.full_like(fv, 0.5)
        else:
            norm_fv = np.clip((fv - lo_p) / (hi_p - lo_p), 0.0, 1.0)

        # Density-aware beeswarm vertical offsets
        nbins = 28
        bins = np.linspace(sv.min() - 1e-6, sv.max() + 1e-6, nbins + 1)
        y_offsets = np.zeros_like(sv)
        for b in range(nbins):
            mask = (sv >= bins[b]) & (sv < bins[b + 1])
            idxs = np.where(mask)[0]
            k = len(idxs)
            if k > 1:
                spread = min(0.32, 0.032 * k)
                offsets = np.linspace(-spread, spread, k)
                rng.shuffle(offsets)
                y_offsets[idxs] = offsets

        ax.scatter(
            sv,
            row_idx + y_offsets,
            c=norm_fv,
            cmap=cmap,
            vmin=0.0,
            vmax=1.0,
            s=22,
            alpha=0.86,
            edgecolors="none",
            zorder=3,
        )

    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([feature_names[i] for i in order], fontweight="bold", fontsize=10)
    ax.set_xlabel("SHAP Value (Directional Impact on Predicted CS, MPa)", fontweight="bold")
    ax.set_title("SHAP Summary Beeswarm Plot — Directional Feature Effects (n = 200)", fontweight="bold", pad=12)
    _style_ax(ax, t)

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=0, vmax=1))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, pad=0.025, fraction=0.035)
    cbar.set_ticks([0.0, 1.0])
    cbar.set_ticklabels(["Low", "High"])
    cbar.set_label("Feature Value", fontweight="bold", color=t["text"])
    cbar.ax.tick_params(colors=t["text"], labelsize=9)
    cbar.outline.set_edgecolor(t["spine"])

    fig.tight_layout()
    return fig_to_png_bytes(fig, dpi=dpi, facecolor=t["plot_paper"])


# ------------------------------------------------------------------------------
# TAB 3: TOP-4 SHAP MAIN-EFFECT & INTERACTION PLOTS (2x2 GRID)
# ------------------------------------------------------------------------------
def make_shap_top4_interactions_png(
    shap_values_all: np.ndarray,
    X_df: pd.DataFrame,
    top4_interactions: List[Dict[str, Any]],
    dark: bool,
    dpi: int = 240,
) -> bytes:
    t = get_theme_tokens(dark)
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 8.8), facecolor=t["plot_paper"])
    axes_flat = axes.flatten()
    panels = ["(a)", "(b)", "(c)", "(d)"]

    for i, item in enumerate(top4_interactions[:4]):
        ax = axes_flat[i]
        f_idx = int(item["feature_idx"])
        f_name = item["feature_name"]
        int_name = item["partner_name"]

        sc = ax.scatter(
            X_df[f_name],
            shap_values_all[:, f_idx],
            c=X_df[int_name],
            cmap="plasma",
            s=40,
            alpha=0.90,
            edgecolors=t["scatter_edge"],
            linewidths=0.45,
        )
        ax.axhline(0, linestyle="--", color=t["muted"], linewidth=1.05)
        cbar = fig.colorbar(sc, ax=ax, pad=0.03, fraction=0.046)
        cbar.set_label(int_name, fontsize=9, fontweight="bold", color=t["text"])
        cbar.ax.tick_params(colors=t["text"], labelsize=8.5)
        cbar.outline.set_edgecolor(t["spine"])

        ax.set_xlabel(f_name, fontweight="bold")
        ax.set_ylabel(f"SHAP Value for {f_name} (MPa)", fontweight="bold")
        ax.set_title(f"{panels[i]} SHAP Dependence: {f_name} (colored by {int_name})", fontweight="bold", pad=9)
        _style_ax(ax, t)

    fig.suptitle(
        "Top-4 SHAP Main-Effect & Auto-Detected Interaction Plots (PSO-XGBoost)",
        fontsize=13,
        fontweight="bold",
        color=t["text_strong"],
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.955], h_pad=2.2, w_pad=2.4)
    return fig_to_png_bytes(fig, dpi=dpi, facecolor=t["plot_paper"])


# ------------------------------------------------------------------------------
# TAB 3: LOCAL SPECIMEN LIME SURROGATE BAR PLOT
# ------------------------------------------------------------------------------
def make_lime_bar_png(
    lime_list: List[Tuple[str, float]],
    specimen_label: str,
    dark: bool,
    dpi: int = 260,
) -> bytes:
    t = get_theme_tokens(dark)
    ordered = sorted(lime_list, key=lambda x: abs(x[1]))
    labels = [x[0] for x in ordered]
    vals = [float(x[1]) for x in ordered]
    cols = [t["shap_pos"] if v >= 0 else t["shap_neg"] for v in vals]

    fig, ax = plt.subplots(figsize=(8.2, 4.4), facecolor=t["plot_paper"])
    bars = ax.barh(labels, vals, color=cols, edgecolor=t["spine"], linewidth=0.7, height=0.62)
    ax.axvline(0, color=t["text"], linewidth=1.0)
    span = max(abs(min(vals)), abs(max(vals)), 1.0)
    for bar, v in zip(bars, vals):
        offset = span * 0.03 if v >= 0 else -span * 0.03
        ha = "left" if v >= 0 else "right"
        ax.text(
            v + offset,
            bar.get_y() + bar.get_height() / 2,
            f"{v:+.2f}",
            va="center",
            ha=ha,
            fontsize=8.6,
            fontweight="bold",
            color=t["text"],
        )
    ax.set_xlim(-span * 1.26, span * 1.26)
    ax.set_xlabel("LIME Local Contribution to Predicted CS (MPa)", fontweight="bold")
    ax.set_title(f"LIME Local Surrogate Explanation — {specimen_label}", fontweight="bold", fontsize=10.5, pad=10)
    _style_ax(ax, t)
    fig.tight_layout()
    return fig_to_png_bytes(fig, dpi=dpi, facecolor=t["plot_paper"])


# ------------------------------------------------------------------------------
# TAB 3: 1D-PDP & ICE PLOTS (3x3 GRID, 7 ACTIVE PANELS)
# ------------------------------------------------------------------------------
def make_pdp_ice_grid_png(
    pdp_ice: Dict[str, Dict[str, np.ndarray]],
    feature_names: Sequence[str],
    show_ice: bool,
    dark: bool,
    dpi: int = 230,
) -> bytes:
    t = get_theme_tokens(dark)
    fig, axes = plt.subplots(3, 3, figsize=(13.2, 9.4), facecolor=t["plot_paper"])
    axes_flat = axes.flatten()
    p_labels = ["(a)", "(b)", "(c)", "(d)", "(e)", "(f)", "(g)"]

    ice_col = "#38BDF8" if dark else "#56B4E9"
    pdp_col = "#FB923C" if show_ice else (t["accent"] if dark else "#0072B2")

    for idx, feat in enumerate(feature_names):
        ax = axes_flat[idx]
        item = pdp_ice[feat]
        grid_vals = item["grid"]
        avg_vals = item["average"]
        indiv = item["individual"]

        if show_ice:
            for line in indiv:
                ax.plot(grid_vals, line, color=ice_col, alpha=0.18 if dark else 0.22, linewidth=0.75)
            ax.plot(grid_vals, avg_vals, color=pdp_col, linestyle="--", linewidth=2.5, label="Average (1D-PDP)")
            ax.set_ylabel("Predicted CS (MPa)", fontweight="bold")
            ax.set_title(f"{p_labels[idx]} ICE + PDP: {feat}", fontweight="bold", pad=8)
            if idx == 0:
                ax.legend(loc="best", fontsize=8.5, facecolor=t["legend_bg"], edgecolor=t["legend_edge"], labelcolor=t["text"])
        else:
            ax.plot(grid_vals, avg_vals, color=pdp_col, linewidth=2.4)
            ax.fill_between(grid_vals, avg_vals, float(np.min(avg_vals)) - 1.5, color=pdp_col, alpha=0.10)
            ax.set_ylabel("Partial Dependence (MPa)", fontweight="bold")
            ax.set_title(f"{p_labels[idx]} 1D-PDP: {feat}", fontweight="bold", pad=8)

        ax.set_xlabel(feat, fontweight="bold")
        _style_ax(ax, t)

    for j in range(len(feature_names), len(axes_flat)):
        axes_flat[j].axis("off")

    title_str = (
        "Individual Conditional Expectation (ICE) + 1D-PDP Overlay — All 7 Features"
        if show_ice
        else "One-Dimensional Partial Dependence Plots (1D-PDP) — All 7 Features"
    )
    fig.suptitle(title_str, fontsize=13, fontweight="bold", color=t["text_strong"], y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    return fig_to_png_bytes(fig, dpi=dpi, facecolor=t["plot_paper"])


# ------------------------------------------------------------------------------
# TAB 4: PEARSON CORRELATION HEATMAP (RdBu_r CENTERED AT 0)
# ------------------------------------------------------------------------------
def make_correlation_heatmap_png(df: pd.DataFrame, dark: bool, dpi: int = 260) -> bytes:
    t = get_theme_tokens(dark)
    cols = FEATURE_COLS + [TARGET_COL]
    corr = df[cols].corr()

    fig, ax = plt.subplots(figsize=(8.6, 7.0), facecolor=t["plot_paper"])
    ax.set_facecolor(t["plot_bg"])
    hm = sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        vmin=-1.0,
        vmax=1.0,
        center=0.0,
        square=True,
        linewidths=0.9,
        linecolor=t["plot_paper"],
        annot_kws={"size": 9.8, "weight": "bold"},
        cbar_kws={"label": "Pearson Correlation Coefficient (r)", "shrink": 0.85},
        ax=ax,
    )
    ax.set_title("Pearson Linear Correlation Matrix (n = 200)", fontweight="bold", color=t["text_strong"], pad=14)
    ax.tick_params(colors=t["text"], labelsize=9.8)
    plt.setp(ax.get_xticklabels(), rotation=28, ha="right", fontweight="bold", color=t["text"])
    plt.setp(ax.get_yticklabels(), rotation=0, fontweight="bold", color=t["text"])

    cbar = hm.collections[0].colorbar
    cbar.ax.yaxis.label.set_color(t["text"])
    cbar.ax.yaxis.label.set_fontweight("bold")
    cbar.ax.tick_params(colors=t["text"], labelsize=9)
    cbar.outline.set_edgecolor(t["spine"])

    fig.tight_layout()
    return fig_to_png_bytes(fig, dpi=dpi, facecolor=t["plot_paper"])


# ------------------------------------------------------------------------------
# TAB 4: INTERACTIVE PARALLEL COORDINATES (PLOTLY VIRIDIS)
# ------------------------------------------------------------------------------
def make_parallel_coordinates_plotly(df: pd.DataFrame, dark: bool) -> go.Figure:
    t = get_theme_tokens(dark)
    cols = FEATURE_COLS + [TARGET_COL]
    dims = [
        dict(
            label=c,
            values=df[c].to_numpy(dtype=float),
            range=[float(df[c].min()), float(df[c].max())],
        )
        for c in cols
    ]
    fig = go.Figure(
        data=go.Parcoords(
            line=dict(
                color=df[TARGET_COL].to_numpy(dtype=float),
                colorscale="Viridis",
                showscale=True,
                cmin=float(df[TARGET_COL].min()),
                cmax=float(df[TARGET_COL].max()),
                colorbar=dict(
                    title=dict(text="CS (MPa)", font=dict(color=t["text"])),
                    tickfont=dict(color=t["text"]),
                ),
            ),
            dimensions=dims,
            labelfont=dict(color=t["text_strong"], size=12),
            tickfont=dict(color=t["muted"], size=10),
            rangefont=dict(color=t["accent"], size=10),
        )
    )
    fig = _plotly_layout(fig, t, height=440)
    fig.update_layout(margin=dict(l=38, r=38, t=42, b=24))
    return fig


# ------------------------------------------------------------------------------
# TAB 4: BIVARIATE KDE DENSITY CONTOURS (3x3 GRID, YlGnBu)
# ------------------------------------------------------------------------------
def make_kde_grid_png(
    df: pd.DataFrame,
    feature_names: Sequence[str],
    dark: bool,
    dpi: int = 230,
) -> bytes:
    t = get_theme_tokens(dark)
    fig, axes = plt.subplots(3, 3, figsize=(13.6, 10.0), facecolor=t["plot_paper"])
    axes_flat = axes.flatten()
    p_labels = ["(a)", "(b)", "(c)", "(d)", "(e)", "(f)", "(g)"]
    pt_color = "#E2E8F0" if dark else "#34495E"

    for idx, feat in enumerate(feature_names):
        ax = axes_flat[idx]
        try:
            sns.kdeplot(
                x=df[feat],
                y=df[TARGET_COL],
                fill=True,
                cmap="YlGnBu",
                levels=10,
                thresh=0.06,
                alpha=0.82 if not dark else 0.78,
                ax=ax,
            )
        except Exception:
            pass
        ax.scatter(
            df[feat],
            df[TARGET_COL],
            s=20,
            color=pt_color,
            alpha=0.62,
            edgecolors=t["scatter_edge"],
            linewidths=0.35,
            zorder=4,
        )
        ax.set_xlabel(feat, fontweight="bold")
        ax.set_ylabel("CS (MPa)", fontweight="bold")
        ax.set_title(f"{p_labels[idx]} {feat} vs. CS", fontweight="bold", pad=8)
        _style_ax(ax, t)

    for j in range(len(feature_names), len(axes_flat)):
        axes_flat[j].axis("off")

    fig.suptitle(
        "Bivariate KDE Density Contours — Input Features vs. Compressive Strength (n = 200)",
        fontsize=13,
        fontweight="bold",
        color=t["text_strong"],
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    return fig_to_png_bytes(fig, dpi=dpi, facecolor=t["plot_paper"])
