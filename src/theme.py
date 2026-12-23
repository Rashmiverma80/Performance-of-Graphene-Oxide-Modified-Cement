"""Restrained publication-grade Dark (Obsidian Slate) & Light (Academic) design system."""

from __future__ import annotations

from typing import Dict

import streamlit as st


def render_html(markup: str) -> None:
    """Render minimal inline HTML safely without CommonMark 4-space code block parsing."""
    collapsed = "".join(line.strip() for line in markup.splitlines() if line.strip())
    st.markdown(collapsed, unsafe_allow_html=True)


def get_theme_tokens(dark: bool = True) -> Dict[str, str]:
    """Return synchronized color tokens for CSS, Plotly, and Matplotlib."""
    if dark:
        return {
            "mode": "dark",
            "bg": "#0D1117",
            "bg_elevated": "#1C2128",
            "bg_sidebar": "#161B22",
            "card": "#161B22",
            "card_solid": "#161B22",
            "surface": "#1C2128",
            "border": "#30363D",
            "border_strong": "#484F58",
            "accent": "#3B82F6",
            "accent_hover": "#2563EB",
            "accent_soft": "rgba(59, 130, 246, 0.14)",
            "positive": "#3FB950",
            "warning": "#D29922",
            "text": "#E6EDF3",
            "text_strong": "#F0F6FC",
            "muted": "#8B949E",
            "bar_muted": "#484F58",
            "input_bg": "#0D1117",
            "grid": "#21262D",
            "spine": "#484F58",
            "plot_bg": "#161B22",
            "plot_paper": "#161B22",
            "error_band_mpl": "#21262D",
            "ideal_line": "#F87171",
            "shap_pos": "#38BDF8",
            "shap_neg": "#FB923C",
            "ref_color": "#E6EDF3",
            "scatter_edge": "#0D1117",
            "legend_bg": "#161B22",
            "legend_edge": "#30363D",
            "plotly_template": "plotly_dark",
        }
    return {
        "mode": "light",
        "bg": "#F8FAFC",
        "bg_elevated": "#F1F5F9",
        "bg_sidebar": "#F1F5F9",
        "card": "#FFFFFF",
        "card_solid": "#FFFFFF",
        "surface": "#F1F5F9",
        "border": "#E2E8F0",
        "border_strong": "#CBD5E1",
        "accent": "#0F4C81",
        "accent_hover": "#0C3D69",
        "accent_soft": "rgba(15, 76, 129, 0.10)",
        "positive": "#0F766E",
        "warning": "#B45309",
        "text": "#0F172A",
        "text_strong": "#020617",
        "muted": "#475569",
        "bar_muted": "#94A3B8",
        "input_bg": "#FFFFFF",
        "grid": "#E2E8F0",
        "spine": "#334155",
        "plot_bg": "#FFFFFF",
        "plot_paper": "#FFFFFF",
        "error_band_mpl": "#EAECEE",
        "ideal_line": "#C0392B",
        "shap_pos": "#0072B2",
        "shap_neg": "#D55E00",
        "ref_color": "#0F172A",
        "scatter_edge": "#FFFFFF",
        "legend_bg": "#FFFFFF",
        "legend_edge": "#CBD5E1",
        "plotly_template": "plotly_white",
    }


def get_theme_css(dark: bool = True) -> str:
    """Build crisp, restrained CSS (Inter + JetBrains Mono, 1px borders, zero gimmicks)."""
    t = get_theme_tokens(dark)
    return f"""<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600;700&display=swap');

:root {{
    --go-bg: {t['bg']};
    --go-sidebar: {t['bg_sidebar']};
    --go-card: {t['card']};
    --go-surface: {t['surface']};
    --go-border: {t['border']};
    --go-border-strong: {t['border_strong']};
    --go-accent: {t['accent']};
    --go-accent-hover: {t['accent_hover']};
    --go-accent-soft: {t['accent_soft']};
    --go-positive: {t['positive']};
    --go-warning: {t['warning']};
    --go-text: {t['text']};
    --go-text-strong: {t['text_strong']};
    --go-muted: {t['muted']};
    --go-input-bg: {t['input_bg']};
}}

/* Global Canvas & Typography */
html, body, [data-testid="stAppViewContainer"], .stApp {{
    background-color: var(--go-bg) !important;
    color: var(--go-text) !important;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif !important;
}}

[data-testid="stHeader"] {{
    background-color: var(--go-bg) !important;
    border-bottom: 1px solid transparent !important;
}}

.block-container {{
    padding-top: 1.5rem !important;
    padding-bottom: 2.5rem !important;
    max-width: 1280px !important;
}}

/* Sidebar */
[data-testid="stSidebar"] {{
    background-color: var(--go-sidebar) !important;
    border-right: 1px solid var(--go-border) !important;
}}
[data-testid="stSidebar"] * {{
    color: var(--go-text);
}}
[data-testid="stSidebar"] .stCaption, [data-testid="stSidebar"] small {{
    color: var(--go-muted) !important;
}}

/* Typography & Tabular Numerals */
h1, h2, h3, h4, h5, h6, .stMarkdown p, .stMarkdown li {{
    color: var(--go-text) !important;
}}
.stCaption, [data-testid="stCaptionContainer"] p {{
    color: var(--go-muted) !important;
}}
.go-mono {{
    font-family: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace !important;
    font-variant-numeric: tabular-nums !important;
}}

/* Crisp 1px Bordered Containers */
[data-testid="stVerticalBlockBorderWrapper"] {{
    background-color: var(--go-card) !important;
    border: 1px solid var(--go-border) !important;
    border-radius: 10px !important;
}}

/* Native Streamlit Tabs */
.stTabs [data-baseweb="tab-list"] {{
    gap: 4px;
    border-bottom: 1px solid var(--go-border) !important;
    background: transparent !important;
}}
.stTabs [data-baseweb="tab"] {{
    background: transparent !important;
    color: var(--go-muted) !important;
    font-weight: 500 !important;
    font-size: 0.90rem !important;
    padding: 0.5rem 0.9rem !important;
    border-radius: 6px 6px 0 0 !important;
}}
.stTabs [data-baseweb="tab"]:hover {{
    color: var(--go-text-strong) !important;
    background-color: var(--go-surface) !important;
}}
.stTabs [aria-selected="true"] {{
    color: var(--go-text-strong) !important;
    font-weight: 600 !important;
}}
.stTabs [data-baseweb="tab-highlight"] {{
    background-color: var(--go-accent) !important;
    height: 2px !important;
}}

/* Inputs, Selects, Popovers, Dialogs - Explicit Dark & Light Contrast */
[data-testid="stNumberInput"] input,
[data-testid="stTextInput"] input,
[data-baseweb="input"] input,
[data-baseweb="base-input"] {{
    background-color: var(--go-input-bg) !important;
    color: var(--go-text) !important;
    font-variant-numeric: tabular-nums !important;
}}
[data-baseweb="input"] {{
    background-color: var(--go-input-bg) !important;
    border: 1px solid var(--go-border) !important;
    border-radius: 8px !important;
}}
[data-baseweb="input"]:focus-within {{
    border-color: var(--go-accent) !important;
    box-shadow: 0 0 0 1px var(--go-accent) !important;
}}
[data-testid="stNumberInput"] button {{
    background-color: var(--go-surface) !important;
    color: var(--go-text) !important;
    border-color: var(--go-border) !important;
}}
[data-baseweb="select"] > div {{
    background-color: var(--go-input-bg) !important;
    color: var(--go-text) !important;
    border: 1px solid var(--go-border) !important;
    border-radius: 8px !important;
}}
[data-baseweb="popover"], [data-baseweb="menu"], ul[role="listbox"], [data-testid="stPopoverBody"] {{
    background-color: var(--go-card) !important;
    color: var(--go-text) !important;
    border: 1px solid var(--go-border) !important;
    border-radius: 10px !important;
}}
ul[role="listbox"] li {{
    color: var(--go-text) !important;
}}
ul[role="listbox"] li:hover {{
    background-color: var(--go-surface) !important;
}}
[data-testid="stDialog"] [role="dialog"] {{
    background-color: var(--go-card) !important;
    color: var(--go-text) !important;
    border: 1px solid var(--go-border) !important;
    border-radius: 12px !important;
}}
[data-testid="stWidgetLabel"] p {{
    color: var(--go-text) !important;
    font-weight: 500 !important;
    font-size: 0.84rem !important;
}}

/* Sliders: Hide redundant floating thumb value tooltip so labels never overlap */
div[data-testid="stSliderThumbValue"],
div[data-testid="stThumbValue"] {{
    display: none !important;
}}
[data-testid="stSlider"] {{
    padding-top: 0.15rem !important;
    padding-bottom: 0.25rem !important;
}}
[data-testid="stSlider"] [data-baseweb="slider"] [role="slider"] {{
    background-color: var(--go-accent) !important;
    border: 2px solid var(--go-card) !important;
}}
[data-testid="stSlider"] [data-testid="stTickBarMin"],
[data-testid="stSlider"] [data-testid="stTickBarMax"] {{
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.68rem !important;
    color: var(--go-muted) !important;
    padding-top: 0.15rem !important;
}}

/* File Uploader & Expanders */
[data-testid="stFileUploaderDropzone"] {{
    background-color: var(--go-surface) !important;
    border: 1px dashed var(--go-border-strong) !important;
    border-radius: 8px !important;
    color: var(--go-text) !important;
}}
[data-testid="stFileUploaderDropzone"] * {{
    color: var(--go-text) !important;
}}
[data-testid="stExpander"] {{
    background-color: var(--go-card) !important;
    border: 1px solid var(--go-border) !important;
    border-radius: 10px !important;
}}
[data-testid="stExpander"] summary {{
    color: var(--go-text-strong) !important;
    font-weight: 600 !important;
}}

/* Buttons - High WCAG Contrast */
.stButton > button, .stDownloadButton > button, [data-testid="stPopover"] > button {{
    background-color: var(--go-surface) !important;
    color: var(--go-text) !important;
    border: 1px solid var(--go-border) !important;
    border-radius: 8px !important;
    font-weight: 500 !important;
    font-size: 0.85rem !important;
    transition: background-color 0.15s ease, border-color 0.15s ease !important;
}}
.stButton > button:hover, .stDownloadButton > button:hover, [data-testid="stPopover"] > button:hover {{
    border-color: var(--go-border-strong) !important;
    background-color: var(--go-card) !important;
    color: var(--go-text-strong) !important;
}}
.stButton > button[kind="primary"] {{
    background-color: var(--go-accent) !important;
    color: #FFFFFF !important;
    border: 1px solid var(--go-accent) !important;
    font-weight: 600 !important;
}}
.stButton > button[kind="primary"]:hover,
.stButton > button[kind="primary"]:focus-visible {{
    background-color: var(--go-accent-hover) !important;
    border-color: var(--go-accent-hover) !important;
    color: #FFFFFF !important;
}}
.stButton > button[kind="primary"] p,
.stButton > button[kind="primary"] span,
.stButton > button[kind="primary"] div {{
    color: #FFFFFF !important;
    font-weight: 600 !important;
}}

/* Minimal Semantic UI Elements */
.go-wordmark {{
    font-size: 1.05rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: var(--go-text-strong);
    line-height: 1.2;
}}
.go-wordmark-sub {{
    font-size: 0.76rem;
    color: var(--go-muted);
    margin-top: 2px;
    margin-bottom: 10px;
}}
.go-header-title {{
    font-size: 1.45rem;
    font-weight: 700;
    letter-spacing: -0.025em;
    color: var(--go-text-strong);
    margin: 0;
    line-height: 1.2;
}}
.go-header-meta {{
    font-size: 0.84rem;
    color: var(--go-muted);
    margin-top: 3px;
}}
.go-param-row {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: 8px;
    margin-top: 8px;
    margin-bottom: 2px;
}}
.go-param-label {{
    font-size: 0.80rem;
    font-weight: 600;
    color: var(--go-text);
}}
.go-param-val {{
    font-family: 'JetBrains Mono', monospace;
    font-variant-numeric: tabular-nums;
    font-size: 0.78rem;
    font-weight: 600;
    color: var(--go-accent);
    white-space: nowrap;
}}
.go-card-label {{
    font-size: 0.74rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--go-muted);
    margin-bottom: 6px;
}}
.go-hero-number {{
    font-family: 'JetBrains Mono', monospace;
    font-variant-numeric: tabular-nums;
    font-size: 2.35rem;
    font-weight: 700;
    letter-spacing: -0.03em;
    color: var(--go-text-strong);
    line-height: 1.1;
    margin: 2px 0 6px 0;
}}
.go-hero-unit {{
    font-size: 1.05rem;
    font-weight: 500;
    color: var(--go-muted);
}}
.go-delta-pos {{
    font-family: 'JetBrains Mono', monospace;
    font-variant-numeric: tabular-nums;
    font-size: 0.82rem;
    font-weight: 600;
    color: var(--go-positive);
}}
.go-delta-neg {{
    font-family: 'JetBrains Mono', monospace;
    font-variant-numeric: tabular-nums;
    font-size: 0.82rem;
    font-weight: 600;
    color: var(--go-muted);
}}
.go-kv-row {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    padding: 4px 0;
    border-bottom: 1px solid var(--go-border);
    font-size: 0.82rem;
}}
.go-kv-row:last-child {{
    border-bottom: none;
}}
.go-kv-k {{
    color: var(--go-muted);
}}
.go-kv-v {{
    font-family: 'JetBrains Mono', monospace;
    font-variant-numeric: tabular-nums;
    font-weight: 600;
    color: var(--go-text-strong);
}}
.go-status-tag {{
    display: inline-block;
    padding: 2px 8px;
    border-radius: 6px;
    font-size: 0.74rem;
    font-weight: 600;
    border: 1px solid var(--go-border);
    background-color: var(--go-surface);
    color: var(--go-text);
    margin-bottom: 6px;
}}
.go-status-ok {{
    color: var(--go-positive);
    border-color: var(--go-positive);
}}
.go-status-warn {{
    color: var(--go-warning);
    border-color: var(--go-warning);
}}
.go-panel-title {{
    font-size: 0.94rem;
    font-weight: 600;
    color: var(--go-text-strong);
    margin-bottom: 2px;
}}
.go-panel-sub {{
    font-size: 0.80rem;
    color: var(--go-muted);
    margin-bottom: 8px;
}}

/* Scrollbar */
::-webkit-scrollbar {{
    width: 7px;
    height: 7px;
}}
::-webkit-scrollbar-track {{
    background: var(--go-bg);
}}
::-webkit-scrollbar-thumb {{
    background: var(--go-border-strong);
    border-radius: 4px;
}}
</style>"""
