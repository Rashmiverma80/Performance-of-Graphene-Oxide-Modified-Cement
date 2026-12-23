"""Dynamic Obsidian Dark & Academic Light visual design system and CSS animations."""

from __future__ import annotations

from typing import Dict

import streamlit as st


def render_html(markup: str) -> None:
    """Render HTML cleanly without CommonMark treating indented lines as <pre><code> blocks."""
    collapsed = "".join(line.strip() for line in markup.splitlines() if line.strip())
    st.markdown(collapsed, unsafe_allow_html=True)


def get_theme_tokens(dark: bool = True) -> Dict[str, str]:
    """Return synchronized color tokens for Streamlit CSS, Plotly, and Matplotlib."""
    if dark:
        return {
            "mode": "dark",
            "bg": "#05070A",
            "bg_elevated": "#0A0F16",
            "bg_sidebar": "#070B11",
            "card": "rgba(14, 19, 26, 0.86)",
            "card_solid": "#0E131A",
            "card_hover": "#131B26",
            "border": "#1E293B",
            "border_strong": "#334155",
            "accent": "#2DD4BF",
            "accent_alt": "#38BDF8",
            "accent_warm": "#FB923C",
            "accent_soft": "rgba(45, 212, 191, 0.14)",
            "accent_glow": "rgba(45, 212, 191, 0.32)",
            "text": "#F1F5F9",
            "text_strong": "#FFFFFF",
            "muted": "#94A3B8",
            "input_bg": "#0B1118",
            "grid": "#1E293B",
            "spine": "#475569",
            "plot_bg": "#0E131A",
            "plot_paper": "#0E131A",
            "error_band": "rgba(148, 163, 184, 0.15)",
            "error_band_mpl": "#1E293B",
            "ideal_line": "#F87171",
            "shap_pos": "#38BDF8",
            "shap_neg": "#FB923C",
            "ref_color": "#F8FAFC",
            "scatter_edge": "#05070A",
            "legend_bg": "#0E131A",
            "legend_edge": "#334155",
            "skeleton_a": "#0E131A",
            "skeleton_b": "#1B2636",
            "sheen": "rgba(56, 189, 248, 0.14)",
            "badge_bg": "rgba(45, 212, 191, 0.14)",
            "badge_text": "#5EEAD4",
            "shadow": "0 12px 32px rgba(0, 0, 0, 0.48)",
            "plotly_template": "plotly_dark",
        }
    return {
        "mode": "light",
        "bg": "#F8FAFC",
        "bg_elevated": "#F1F5F9",
        "bg_sidebar": "#F1F5F9",
        "card": "rgba(255, 255, 255, 0.96)",
        "card_solid": "#FFFFFF",
        "card_hover": "#F8FAFC",
        "border": "#E2E8F0",
        "border_strong": "#CBD5E1",
        "accent": "#0072B2",
        "accent_alt": "#0F766E",
        "accent_warm": "#D55E00",
        "accent_soft": "rgba(0, 114, 178, 0.10)",
        "accent_glow": "rgba(0, 114, 178, 0.22)",
        "text": "#0F172A",
        "text_strong": "#020617",
        "muted": "#475569",
        "input_bg": "#FFFFFF",
        "grid": "#CBD5E1",
        "spine": "#2C3E50",
        "plot_bg": "#FFFFFF",
        "plot_paper": "#FFFFFF",
        "error_band": "rgba(203, 213, 225, 0.55)",
        "error_band_mpl": "#EAECEE",
        "ideal_line": "#C0392B",
        "shap_pos": "#0072B2",
        "shap_neg": "#D55E00",
        "ref_color": "#0F172A",
        "scatter_edge": "#FFFFFF",
        "legend_bg": "#FFFFFF",
        "legend_edge": "#CBD5E1",
        "skeleton_a": "#E2E8F0",
        "skeleton_b": "#F8FAFC",
        "sheen": "rgba(0, 114, 178, 0.10)",
        "badge_bg": "rgba(0, 114, 178, 0.10)",
        "badge_text": "#0072B2",
        "shadow": "0 10px 28px rgba(15, 23, 42, 0.08)",
        "plotly_template": "plotly_white",
    }


def get_theme_css(dark: bool = True) -> str:
    """Build complete dark/light CSS stylesheet + keyframes for all 9 micro-interactions."""
    t = get_theme_tokens(dark)
    hero_grad = (
        "linear-gradient(135deg, #2DD4BF 0%, #38BDF8 55%, #818CF8 100%)"
        if dark
        else "linear-gradient(135deg, #0072B2 0%, #0F766E 65%, #0284C7 100%)"
    )
    ambient_bg = (
        "radial-gradient(circle at 12% 8%, rgba(45, 212, 191, 0.07), transparent 36%), "
        "radial-gradient(circle at 88% 12%, rgba(56, 189, 248, 0.07), transparent 40%), "
        f"{t['bg']}"
        if dark
        else "radial-gradient(circle at 12% 8%, rgba(0, 114, 178, 0.05), transparent 38%), "
        "radial-gradient(circle at 88% 12%, rgba(15, 118, 110, 0.05), transparent 40%), "
        f"{t['bg']}"
    )

    primary_btn_bg = (
        "linear-gradient(135deg, #2DD4BF 0%, #14B8A6 100%)"
        if dark
        else "linear-gradient(135deg, #0072B2 0%, #0F766E 100%)"
    )
    primary_btn_bg_hover = (
        "linear-gradient(135deg, #5EEAD4 0%, #2DD4BF 100%)"
        if dark
        else "linear-gradient(135deg, #0369A1 0%, #115E59 100%)"
    )
    primary_btn_fg = "#05070A" if dark else "#FFFFFF"
    pill_active_bg = "#2DD4BF" if dark else "#0072B2"
    pill_active_fg = "#05070A" if dark else "#FFFFFF"
    pill_active_border = "#5EEAD4" if dark else "#005A8D"

    return f"""
<style>
:root {{
    --go-bg: {t['bg']};
    --go-bg-elevated: {t['bg_elevated']};
    --go-sidebar: {t['bg_sidebar']};
    --go-card: {t['card']};
    --go-card-solid: {t['card_solid']};
    --go-card-hover: {t['card_hover']};
    --go-border: {t['border']};
    --go-border-strong: {t['border_strong']};
    --go-accent: {t['accent']};
    --go-accent-alt: {t['accent_alt']};
    --go-accent-warm: {t['accent_warm']};
    --go-accent-soft: {t['accent_soft']};
    --go-accent-glow: {t['accent_glow']};
    --go-text: {t['text']};
    --go-text-strong: {t['text_strong']};
    --go-muted: {t['muted']};
    --go-input-bg: {t['input_bg']};
    --go-skeleton-a: {t['skeleton_a']};
    --go-skeleton-b: {t['skeleton_b']};
    --go-sheen: {t['sheen']};
    --go-badge-bg: {t['badge_bg']};
    --go-badge-text: {t['badge_text']};
    --go-shadow: {t['shadow']};
    --go-spring: cubic-bezier(0.34, 1.56, 0.64, 1);
    --go-ease: cubic-bezier(0.22, 1, 0.36, 1);
}}

/* Global Canvas & Typography */
html, body, [data-testid="stAppViewContainer"], .stApp {{
    background: {ambient_bg} !important;
    color: var(--go-text) !important;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif !important;
}}

[data-testid="stHeader"] {{
    background: transparent !important;
    border-bottom: 1px solid transparent !important;
}}

[data-testid="stToolbar"] {{
    color: var(--go-muted) !important;
}}

.block-container {{
    padding-top: 1.4rem !important;
    padding-bottom: 3rem !important;
    max-width: 1460px !important;
}}

/* Sidebar Styling */
[data-testid="stSidebar"] {{
    background: var(--go-sidebar) !important;
    border-right: 1px solid var(--go-border) !important;
}}
[data-testid="stSidebar"] * {{
    color: var(--go-text);
}}
[data-testid="stSidebar"] .stCaption, [data-testid="stSidebar"] small {{
    color: var(--go-muted) !important;
}}

/* Headings & Text */
h1, h2, h3, h4, h5, h6, .stMarkdown p, .stMarkdown li {{
    color: var(--go-text) !important;
}}
.stCaption, [data-testid="stCaptionContainer"] p {{
    color: var(--go-muted) !important;
}}

/* Custom Scrollbar */
::-webkit-scrollbar {{
    width: 8px;
    height: 8px;
}}
::-webkit-scrollbar-track {{
    background: var(--go-bg);
}}
::-webkit-scrollbar-thumb {{
    background: var(--go-border-strong);
    border-radius: 999px;
}}
::-webkit-scrollbar-thumb:hover {{
    background: var(--go-accent);
}}

/* Streamlit Native Widgets - Force Clean Dark & Light Contrast */
[data-testid="stNumberInput"] input,
[data-testid="stTextInput"] input,
[data-baseweb="input"] input,
[data-baseweb="base-input"] {{
    background-color: var(--go-input-bg) !important;
    color: var(--go-text) !important;
    border-color: var(--go-border) !important;
}}
[data-baseweb="input"] {{
    background-color: var(--go-input-bg) !important;
    border: 1px solid var(--go-border) !important;
    border-radius: 10px !important;
}}
[data-baseweb="input"]:focus-within {{
    border-color: var(--go-accent) !important;
    box-shadow: 0 0 0 2px var(--go-accent-soft) !important;
}}
[data-testid="stNumberInput"] button {{
    background-color: var(--go-bg-elevated) !important;
    color: var(--go-text) !important;
    border-color: var(--go-border) !important;
}}
[data-baseweb="select"] > div {{
    background-color: var(--go-input-bg) !important;
    color: var(--go-text) !important;
    border: 1px solid var(--go-border) !important;
    border-radius: 10px !important;
}}
[data-baseweb="popover"], [data-baseweb="menu"], ul[role="listbox"] {{
    background-color: var(--go-card-solid) !important;
    color: var(--go-text) !important;
    border: 1px solid var(--go-border) !important;
    border-radius: 12px !important;
    box-shadow: var(--go-shadow) !important;
}}
ul[role="listbox"] li {{
    color: var(--go-text) !important;
}}
ul[role="listbox"] li:hover {{
    background-color: var(--go-accent-soft) !important;
}}
[data-testid="stWidgetLabel"] p {{
    color: var(--go-text) !important;
    font-weight: 500 !important;
}}
[data-testid="stSlider"] [data-baseweb="slider"] [role="slider"] {{
    background-color: var(--go-accent) !important;
    border: 2px solid var(--go-card-solid) !important;
    box-shadow: 0 0 10px var(--go-accent-glow) !important;
}}
/* Hide redundant floating slider thumb value so it never overlaps sidebar labels */
div[data-testid="stSliderThumbValue"],
div[data-testid="stThumbValue"] {{
    display: none !important;
}}
[data-testid="stSlider"] {{
    padding-top: 0.25rem !important;
    padding-bottom: 0.1rem !important;
}}
[data-testid="stSlider"] [data-testid="stTickBarMin"],
[data-testid="stSlider"] [data-testid="stTickBarMax"] {{
    font-size: 0.68rem !important;
    color: var(--go-muted) !important;
    padding-top: 0.2rem !important;
}}
[data-testid="stFileUploaderDropzone"] {{
    background: var(--go-card-solid) !important;
    border: 1.5px dashed var(--go-border-strong) !important;
    border-radius: 14px !important;
    color: var(--go-text) !important;
}}
[data-testid="stFileUploaderDropzone"] * {{
    color: var(--go-text) !important;
}}
[data-testid="stDataFrame"], .stDataFrame {{
    border: 1px solid var(--go-border) !important;
    border-radius: 12px !important;
    overflow: hidden;
}}

/* Streamlit Buttons */
.stButton > button, .stDownloadButton > button {{
    background: var(--go-card-solid) !important;
    color: var(--go-text) !important;
    border: 1px solid var(--go-border-strong) !important;
    border-radius: 11px !important;
    font-weight: 600 !important;
    transition: transform 0.22s var(--go-spring), border-color 0.2s ease, box-shadow 0.2s ease, background 0.2s ease !important;
    position: relative;
    overflow: hidden;
}}
.stButton > button:hover, .stDownloadButton > button:hover {{
    border-color: var(--go-accent) !important;
    box-shadow: 0 0 16px var(--go-accent-soft) !important;
    color: var(--go-text-strong) !important;
}}
.stButton > button[kind="primary"] {{
    background: {primary_btn_bg} !important;
    color: {primary_btn_fg} !important;
    border: 1px solid {pill_active_border} !important;
    font-weight: 700 !important;
    box-shadow: 0 8px 24px var(--go-accent-glow) !important;
}}
.stButton > button[kind="primary"]:hover,
.stButton > button[kind="primary"]:focus-visible {{
    background: {primary_btn_bg_hover} !important;
    color: {primary_btn_fg} !important;
    border-color: {pill_active_border} !important;
    box-shadow: 0 0 22px var(--go-accent-glow) !important;
}}
.stButton > button[kind="primary"] p,
.stButton > button[kind="primary"] span,
.stButton > button[kind="primary"] div {{
    color: {primary_btn_fg} !important;
    font-weight: 700 !important;
}}

/* Top Banner */
.go-topbar {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 12px;
    padding: 14px 20px;
    border-radius: 16px;
    background: var(--go-card);
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    border: 1px solid var(--go-border);
    box-shadow: var(--go-shadow);
    margin-bottom: 16px;
}}
.go-topbar-title {{
    font-size: 1.38rem;
    font-weight: 800;
    letter-spacing: -0.02em;
    background: {hero_grad};
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: 0;
    line-height: 1.2;
}}
.go-topbar-sub {{
    font-size: 0.84rem;
    color: var(--go-muted);
    margin-top: 2px;
}}
.go-chip-row {{
    display: flex;
    gap: 8px;
    flex-wrap: wrap;
    align-items: center;
}}
.go-chip {{
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 5px 11px;
    border-radius: 999px;
    font-size: 0.76rem;
    font-weight: 600;
    background: var(--go-badge-bg);
    color: var(--go-badge-text);
    border: 1px solid var(--go-border);
}}
.go-chip-dot {{
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: var(--go-accent);
    box-shadow: 0 0 8px var(--go-accent);
}}

/* Glassmorphic Section & Chart Cards */
.go-section-card {{
    background: var(--go-card);
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    border: 1px solid var(--go-border);
    border-radius: 16px;
    padding: 16px 18px;
    box-shadow: var(--go-shadow);
    margin-bottom: 14px;
}}
.go-section-title {{
    font-size: 0.98rem;
    font-weight: 700;
    color: var(--go-text-strong);
    margin: 0 0 2px 0;
    letter-spacing: -0.01em;
}}
.go-section-sub {{
    font-size: 0.80rem;
    color: var(--go-muted);
    margin: 0;
}}

/* Sidebar Brand Card */
.go-sidebar-brand {{
    padding: 14px 14px 12px 14px;
    border-radius: 14px;
    background: var(--go-card);
    border: 1px solid var(--go-border);
    margin-bottom: 12px;
}}
.go-sidebar-logo {{
    font-size: 1.02rem;
    font-weight: 800;
    background: {hero_grad};
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    letter-spacing: -0.01em;
}}
.go-sidebar-meta {{
    font-size: 0.74rem;
    color: var(--go-muted);
    margin-top: 3px;
}}
.go-model-badge {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 8px 12px;
    border-radius: 11px;
    background: var(--go-accent-soft);
    border: 1px solid var(--go-border-strong);
    margin: 6px 0 12px 0;
    font-size: 0.80rem;
}}
.go-model-badge strong {{
    color: var(--go-accent) !important;
    font-weight: 700;
}}

/* Feature Slider Header */
.go-feat-label {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: 8px;
    margin-top: 10px;
    margin-bottom: 2px;
    min-width: 0;
}}
.go-feat-name {{
    font-size: 0.79rem;
    font-weight: 700;
    color: var(--go-text);
    overflow-wrap: break-word;
}}
.go-feat-range {{
    font-size: 0.69rem;
    color: var(--go-muted);
    white-space: nowrap;
}}

/* ============================================================================
   MICRO-INTERACTION 1: TOGGLE SQUASH (Dark/Light Mode Switch)
   ============================================================================ */
.go-toggle-squash-ready [data-baseweb="checkbox"] > div:first-child {{
    transition: background-color 0.28s ease, box-shadow 0.28s ease !important;
    border: 1px solid var(--go-border-strong) !important;
}}
.go-toggle-squash-ready [data-baseweb="checkbox"] > div:first-child > div {{
    transition: transform 0.34s var(--go-spring), width 0.24s var(--go-spring) !important;
    will-change: transform;
}}
.go-toggle-squash-ready.go-squashing [data-baseweb="checkbox"] > div:first-child > div {{
    animation: goThumbSquash 0.42s var(--go-spring) forwards;
}}
@keyframes goThumbSquash {{
    0%   {{ transform: scaleX(1) scaleY(1); }}
    32%  {{ transform: scaleX(1.42) scaleY(0.74); }}
    68%  {{ transform: scaleX(0.88) scaleY(1.12); }}
    100% {{ transform: scaleX(1) scaleY(1); }}
}}

/* ============================================================================
   MICRO-INTERACTION 2: TAP PILL GLIDE (CSS-Only Polished Pills + JS Glide)
   ============================================================================ */
div[data-testid="stRadio"] > div[role="radiogroup"],
.go-pill-container [role="radiogroup"] {{
    position: relative !important;
    display: flex !important;
    flex-direction: row !important;
    flex-wrap: wrap !important;
    gap: 6px !important;
    padding: 5px !important;
    background: var(--go-card) !important;
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    border: 1px solid var(--go-border) !important;
    border-radius: 14px !important;
    width: 100% !important;
    box-sizing: border-box !important;
}}
div[data-testid="stRadio"] > div[role="radiogroup"] > label,
.go-pill-container [role="radiogroup"] > label {{
    position: relative !important;
    z-index: 2 !important;
    margin: 0 !important;
    padding: 7px 14px !important;
    border-radius: 10px !important;
    border: 1px solid var(--go-border) !important;
    background: transparent !important;
    cursor: pointer !important;
    flex: 1 1 auto !important;
    display: inline-flex !important;
    align-items: center !important;
    justify-content: center !important;
    transition: background-color 0.2s ease, border-color 0.2s ease, color 0.2s ease, box-shadow 0.2s ease !important;
}}
/* Completely hide circular radio button dot/input/SVG while preserving accessibility */
div[data-testid="stRadio"] > div[role="radiogroup"] > label > div:first-child,
div[data-testid="stRadio"] > div[role="radiogroup"] > label input[type="radio"],
div[data-testid="stRadio"] > div[role="radiogroup"] > label svg,
.go-pill-container [role="radiogroup"] > label > div:first-child {{
    display: none !important;
}}
div[data-testid="stRadio"] > div[role="radiogroup"] > label p,
div[data-testid="stRadio"] > div[role="radiogroup"] > label span,
.go-pill-container [role="radiogroup"] > label p {{
    font-size: 0.84rem !important;
    font-weight: 600 !important;
    color: var(--go-muted) !important;
    margin: 0 !important;
    white-space: nowrap !important;
    transition: color 0.2s ease !important;
}}
div[data-testid="stRadio"] > div[role="radiogroup"] > label:hover,
.go-pill-container [role="radiogroup"] > label:hover {{
    border-color: var(--go-accent) !important;
    background: var(--go-accent-soft) !important;
}}
div[data-testid="stRadio"] > div[role="radiogroup"] > label:hover p,
div[data-testid="stRadio"] > div[role="radiogroup"] > label:hover span,
.go-pill-container [role="radiogroup"] > label:hover p {{
    color: var(--go-text-strong) !important;
}}
/* Pure CSS active pill state (works even if parent-DOM JS is restricted) */
div[data-testid="stRadio"] > div[role="radiogroup"] > label:has(input:checked),
div[data-testid="stRadio"] > div[role="radiogroup"] > label[data-go-active="1"],
.go-pill-container [role="radiogroup"] > label[data-go-active="1"] {{
    background: {pill_active_bg} !important;
    border-color: {pill_active_border} !important;
    box-shadow: 0 0 16px var(--go-accent-glow) !important;
}}
div[data-testid="stRadio"] > div[role="radiogroup"] > label:has(input:checked) p,
div[data-testid="stRadio"] > div[role="radiogroup"] > label:has(input:checked) span,
div[data-testid="stRadio"] > div[role="radiogroup"] > label[data-go-active="1"] p,
div[data-testid="stRadio"] > div[role="radiogroup"] > label[data-go-active="1"] span,
.go-pill-container [role="radiogroup"] > label[data-go-active="1"] p {{
    color: {pill_active_fg} !important;
    font-weight: 700 !important;
}}
.go-glide-indicator {{
    position: absolute;
    top: 0;
    left: 0;
    z-index: 1;
    border-radius: 10px;
    background: {pill_active_bg};
    border: 1px solid {pill_active_border};
    box-shadow: 0 0 18px var(--go-accent-glow);
    pointer-events: none;
    opacity: 0.28;
    transition: transform 0.36s var(--go-spring), width 0.36s var(--go-spring), height 0.36s var(--go-spring), opacity 0.2s ease;
    will-change: transform, width, height;
}}

/* ============================================================================
   MICRO-INTERACTION 3: SKELETON HANDOFF (Chart Shimmer -> Reveal)
   ============================================================================ */
.go-skeleton-host {{
    position: relative !important;
    border-radius: 14px;
    overflow: hidden;
}}
.go-skeleton-veil {{
    position: absolute;
    inset: 0;
    z-index: 8;
    border-radius: 14px;
    background: linear-gradient(
        105deg,
        var(--go-skeleton-a) 22%,
        var(--go-skeleton-b) 45%,
        var(--go-skeleton-a) 68%
    );
    background-size: 220% 100%;
    animation: goShimmerSweep 1.35s linear infinite;
    opacity: 0.88;
    transition: opacity 0.42s var(--go-ease), visibility 0.42s ease;
    pointer-events: none;
}}
.go-skeleton-host.go-chart-mounted .go-skeleton-veil {{
    opacity: 0 !important;
    visibility: hidden !important;
}}
.go-skeleton-host > div {{
    transition: opacity 0.42s var(--go-ease), transform 0.42s var(--go-ease);
}}
.go-skeleton-host:not(.go-chart-mounted) > div {{
    opacity: 0.25;
    transform: translateY(6px);
}}
.go-skeleton-host.go-chart-mounted > div {{
    opacity: 1;
    transform: translateY(0);
}}
@keyframes goShimmerSweep {{
    0%   {{ background-position: 200% 0; }}
    100% {{ background-position: -200% 0; }}
}}

/* ============================================================================
   MICRO-INTERACTION 4: BUTTON TO PROGRESS (Batch Predict & Export)
   ============================================================================ */
.go-btn-progress-ready {{
    position: relative !important;
    overflow: hidden !important;
}}
.go-btn-prog-bar {{
    position: absolute;
    left: 0;
    bottom: 0;
    height: 3.5px;
    width: 0%;
    background: {hero_grad};
    box-shadow: 0 0 10px var(--go-accent-glow);
    transition: width 0.55s var(--go-ease), opacity 0.3s ease;
    pointer-events: none;
}}
.go-btn-progress-ready.go-prog-running .go-btn-prog-bar {{
    width: 100%;
}}
.go-btn-prog-badge {{
    position: absolute;
    right: 10px;
    top: 50%;
    transform: translateY(-50%) scale(0.7);
    opacity: 0;
    font-size: 0.72rem;
    font-weight: 800;
    padding: 2px 7px;
    border-radius: 999px;
    background: var(--go-accent);
    color: #05070A !important;
    transition: opacity 0.25s ease, transform 0.32s var(--go-spring);
    pointer-events: none;
}}
.go-btn-progress-ready.go-prog-done .go-btn-prog-badge {{
    opacity: 1;
    transform: translateY(-50%) scale(1);
}}

/* ============================================================================
   MICRO-INTERACTION 5: MAGNETIC BUTTON
   ============================================================================ */
.go-magnetic-ready {{
    will-change: transform;
    transition: transform 0.26s var(--go-spring), box-shadow 0.24s ease !important;
}}

/* ============================================================================
   MICRO-INTERACTION 6: VELOCITY TILT KPI CARDS
   ============================================================================ */
.go-tilt-card {{
    position: relative;
    border-radius: 16px;
    padding: 18px 20px;
    background: var(--go-card);
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    border: 1px solid var(--go-border);
    box-shadow: var(--go-shadow);
    overflow: hidden;
    transform-style: preserve-3d;
    will-change: transform;
    transition: transform 0.28s var(--go-spring), border-color 0.24s ease, box-shadow 0.24s ease;
    min-height: 158px;
    min-width: 0;
    width: 100%;
    box-sizing: border-box;
    overflow-wrap: break-word;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
}}
.go-tilt-card:hover {{
    border-color: var(--go-accent);
}}
.go-tilt-card::before {{
    content: "";
    position: absolute;
    inset: 0;
    background: radial-gradient(
        260px circle at var(--mx, 50%) var(--my, 50%),
        var(--go-sheen),
        transparent 72%
    );
    opacity: var(--sheen-op, 0);
    transition: opacity 0.26s ease;
    pointer-events: none;
}}
.go-kpi-eyebrow {{
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    font-weight: 700;
    color: var(--go-muted);
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 6px;
    min-width: 0;
}}
.go-kpi-hero-val {{
    font-size: 2.5rem;
    font-weight: 900;
    letter-spacing: -0.03em;
    line-height: 1.08;
    background: {hero_grad};
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: 6px 0 4px 0;
    overflow-wrap: break-word;
}}
.go-kpi-unit {{
    font-size: 1.05rem;
    font-weight: 700;
    opacity: 0.88;
}}
.go-kpi-sub {{
    font-size: 0.80rem;
    color: var(--go-muted);
    line-height: 1.4;
    overflow-wrap: break-word;
}}
.go-kpi-grid {{
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 8px 12px;
    margin-top: 8px;
    min-width: 0;
}}
.go-kpi-grid > div {{
    min-width: 0;
    overflow-wrap: break-word;
}}
.go-kpi-mini-label {{
    font-size: 0.69rem;
    color: var(--go-muted);
    text-transform: uppercase;
    letter-spacing: 0.05em;
    overflow-wrap: break-word;
}}
.go-kpi-mini-val {{
    font-size: 1.0rem;
    font-weight: 800;
    color: var(--go-text-strong);
    overflow-wrap: break-word;
}}
.go-pill-badge {{
    display: inline-flex;
    align-items: center;
    gap: 5px;
    font-size: 0.71rem;
    font-weight: 700;
    padding: 3px 9px;
    border-radius: 999px;
    background: var(--go-badge-bg);
    color: var(--go-badge-text);
    border: 1px solid var(--go-border);
    max-width: 100%;
    overflow-wrap: break-word;
}}

/* ============================================================================
   MICRO-INTERACTION 7: HOLD TO CONFIRM (0.8s Press-and-Hold Safety Buttons)
   ============================================================================ */
.go-hold-ready {{
    position: relative !important;
    overflow: hidden !important;
    user-select: none !important;
    -webkit-user-select: none !important;
}}
.go-hold-fill {{
    position: absolute;
    left: 0;
    top: 0;
    bottom: 0;
    width: 0%;
    background: linear-gradient(90deg, rgba(213, 94, 0, 0.30), rgba(45, 212, 191, 0.44));
    pointer-events: none;
    z-index: 0;
    transition: width 0.14s ease-out;
}}
.go-hold-ready.go-holding .go-hold-fill {{
    transition: none;
}}
.go-hold-ready.go-hold-confirmed {{
    border-color: var(--go-accent) !important;
    box-shadow: 0 0 18px var(--go-accent-glow) !important;
}}
.go-hold-ready.go-hold-cancel {{
    animation: goHoldShake 0.28s ease;
}}
.go-hold-ready > div, .go-hold-ready p {{
    position: relative;
    z-index: 2;
}}
@keyframes goHoldShake {{
    0%, 100% {{ transform: translateX(0); }}
    25%      {{ transform: translateX(-3px); }}
    75%      {{ transform: translateX(3px); }}
}}

/* ============================================================================
   MICRO-INTERACTION 8: ORIGIN-AWARE MENU (Chart Action Popover)
   ============================================================================ */
.go-origin-menu-host [data-testid="stPopover"] > button {{
    min-height: 32px !important;
    padding: 4px 10px !important;
    border-radius: 9px !important;
    font-size: 0.78rem !important;
    background: var(--go-card-solid) !important;
    border: 1px solid var(--go-border) !important;
    color: var(--go-muted) !important;
}}
.go-origin-menu-host [data-testid="stPopover"] > button:hover {{
    border-color: var(--go-accent) !important;
    color: var(--go-accent) !important;
}}
[data-testid="stPopoverBody"] {{
    background: var(--go-card-solid) !important;
    border: 1px solid var(--go-border-strong) !important;
    border-radius: 14px !important;
    box-shadow: var(--go-shadow) !important;
    transform-origin: top right !important;
    animation: goOriginPop 0.26s var(--go-spring) forwards !important;
}}
@keyframes goOriginPop {{
    0%   {{ opacity: 0; transform: scale(0.84) translateY(-6px); }}
    100% {{ opacity: 1; transform: scale(1) translateY(0); }}
}}

/* ============================================================================
   MICRO-INTERACTION 9: SEARCH EXPAND (Compact Magnifying Pill -> Full Input)
   ============================================================================ */
.go-search-expand-ready {{
    width: 48px !important;
    min-width: 48px !important;
    max-width: 100% !important;
    transition: width 0.36s var(--go-spring) !important;
    cursor: pointer;
}}
.go-search-expand-ready.go-search-open {{
    width: 100% !important;
}}
.go-search-expand-ready [data-baseweb="input"] {{
    border-radius: 999px !important;
    padding-left: 10px !important;
    transition: border-color 0.24s ease, box-shadow 0.24s ease !important;
}}
.go-search-expand-ready:not(.go-search-open) [data-baseweb="input"] input {{
    cursor: pointer !important;
    color: transparent !important;
    caret-color: transparent !important;
}}
.go-search-expand-ready:not(.go-search-open) [data-baseweb="input"] input::placeholder {{
    color: transparent !important;
}}
.go-search-icon-tag {{
    position: absolute;
    left: 15px;
    top: 50%;
    transform: translateY(-50%);
    font-size: 0.92rem;
    pointer-events: none;
    z-index: 3;
    opacity: 0.85;
}}
.go-search-expand-ready.go-search-open [data-baseweb="input"] input {{
    padding-left: 26px !important;
}}

/* Fit Diagnosis Badges */
.go-diag-good {{ color: #2DD4BF; font-weight: 700; }}
.go-diag-mild {{ color: #E69F00; font-weight: 700; }}
.go-diag-bad  {{ color: #D55E00; font-weight: 700; }}

/* Accessibility: Reduced Motion */
@media (prefers-reduced-motion: reduce) {{
    *, *::before, *::after {{
        animation-duration: 0.01ms !important;
        animation-iteration-count: 1 !important;
        transition-duration: 0.01ms !important;
        scroll-behavior: auto !important;
    }}
}}
</style>
"""
