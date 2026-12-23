"""Interactive 'START' Morph & 6-Step Guided UI Construction Overlay.

Renders on first session load (st.session_state.tutorial_done == False) with:
- Full-viewport launch stage, magnetic circular 'START INTERACTIVE BUILD' button,
  0.6s press-and-hold radial SVG ignition ring + instant-click fallback, and Skip Intro.
- Smooth GPU-accelerated 6-step interactive build sequence with Next / Back / Auto-Play / Skip
  controls that previews the real app skeleton, 7 mix-design sliders, Dark/Light Squash toggle,
  3D Velocity-Tilt Hero CS Card (counting up to live default prediction), 6-Model Comparison
  & TreeSHAP Waterfall cross-fade, and completion badge transitioning cleanly into the live app.
"""

from __future__ import annotations

import json
from typing import Dict

import streamlit as st
import streamlit.components.v1 as components

from src.theme import get_theme_tokens


def render_interactive_tutorial(
    dark: bool,
    live_default_cs: float,
    best_test_r2: float,
    best_test_rmse: float,
    model_preds_default: Dict[str, float],
) -> None:
    """Render the interactive START morph & 6-step guided UI build stage."""
    t = get_theme_tokens(dark)

    # Fallback / programmatic trigger button that cleanly exits tutorial into live dashboard
    c_left, c_mid, c_right = st.columns([3, 2, 3])
    with c_mid:
        if st.button(
            "Launch Live Dashboard →",
            key="go_tutorial_enter_live_btn",
            width="stretch",
        ):
            st.session_state.tutorial_done = True
            st.rerun()

    preds_json = json.dumps(
        [
            {"name": k, "val": round(float(v), 2)}
            for k, v in model_preds_default.items()
        ]
    )

    is_dark_js = "true" if dark else "false"
    accent_grad = (
        "linear-gradient(135deg, #2DD4BF, #38BDF8)"
        if dark
        else "linear-gradient(135deg, #0072B2, #0F766E)"
    )

    html = f"""
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<style>
  :root {{
    --bg: {t['bg']};
    --card: {t['card_solid']};
    --card-glass: {t['card']};
    --border: {t['border']};
    --border-strong: {t['border_strong']};
    --accent: {t['accent']};
    --accent-alt: {t['accent_alt']};
    --accent-soft: {t['accent_soft']};
    --accent-glow: {t['accent_glow']};
    --text: {t['text']};
    --muted: {t['muted']};
    --spring: cubic-bezier(0.34, 1.56, 0.64, 1);
    --ease: cubic-bezier(0.22, 1, 0.36, 1);
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    background: transparent;
    color: var(--text);
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    overflow: hidden;
    user-select: none;
  }}

  .stage {{
    position: relative;
    width: 100%;
    height: 700px;
    border-radius: 22px;
    background:
      radial-gradient(circle at 20% 15%, var(--accent-soft), transparent 42%),
      radial-gradient(circle at 82% 80%, rgba(56, 189, 248, 0.12), transparent 45%),
      var(--bg);
    border: 1px solid var(--border);
    overflow: hidden;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    box-shadow: 0 24px 64px rgba(0, 0, 0, {0.55 if dark else 0.12});
  }}

  /* Subtle animated grid backdrop */
  .grid-bg {{
    position: absolute;
    inset: 0;
    background-image:
      linear-gradient(var(--border) 1px, transparent 1px),
      linear-gradient(90deg, var(--border) 1px, transparent 1px);
    background-size: 46px 46px;
    opacity: {0.22 if dark else 0.36};
    mask-image: radial-gradient(circle at center, black 35%, transparent 82%);
    -webkit-mask-image: radial-gradient(circle at center, black 35%, transparent 82%);
    pointer-events: none;
  }}

  /* LAUNCH VIEW */
  .launch-view {{
    position: relative;
    z-index: 5;
    display: flex;
    flex-direction: column;
    align-items: center;
    text-align: center;
    padding: 28px;
    max-width: 760px;
    transition: opacity 0.5s var(--ease), transform 0.6s var(--spring);
  }}
  .launch-view.hidden {{
    opacity: 0;
    transform: scale(0.86) translateY(-16px);
    pointer-events: none;
    position: absolute;
  }}
  .eyebrow {{
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 6px 14px;
    border-radius: 999px;
    background: var(--accent-soft);
    border: 1px solid var(--border-strong);
    color: var(--accent);
    font-size: 0.76rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    margin-bottom: 18px;
  }}
  .dot-live {{
    width: 8px; height: 8px; border-radius: 50%;
    background: var(--accent);
    box-shadow: 0 0 10px var(--accent);
    animation: pulseDot 1.8s infinite;
  }}
  @keyframes pulseDot {{
    0%, 100% {{ transform: scale(1); opacity: 1; }}
    50% {{ transform: scale(1.4); opacity: 0.5; }}
  }}
  .hero-title {{
    font-size: 2.35rem;
    font-weight: 900;
    letter-spacing: -0.03em;
    line-height: 1.12;
    background: {accent_grad};
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 10px;
  }}
  .hero-sub {{
    font-size: 0.96rem;
    color: var(--muted);
    max-width: 600px;
    line-height: 1.5;
    margin-bottom: 34px;
  }}

  /* Circular Magnetic Ignition Button */
  .ignite-wrap {{
    position: relative;
    width: 196px;
    height: 196px;
    display: flex;
    align-items: center;
    justify-content: center;
    margin-bottom: 24px;
  }}
  .ignite-pulse {{
    position: absolute;
    inset: -12px;
    border-radius: 50%;
    border: 1.5px solid var(--accent);
    opacity: 0.35;
    animation: ringPulse 2.4s ease-out infinite;
    pointer-events: none;
  }}
  @keyframes ringPulse {{
    0%   {{ transform: scale(0.92); opacity: 0.55; }}
    100% {{ transform: scale(1.22); opacity: 0; }}
  }}
  .ignite-btn {{
    position: relative;
    width: 184px;
    height: 184px;
    border-radius: 50%;
    border: 2px solid var(--accent);
    background: radial-gradient(circle at 32% 28%, var(--accent-soft), var(--card) 72%);
    box-shadow: 0 0 42px var(--accent-glow), inset 0 0 24px var(--accent-soft);
    color: var(--text);
    cursor: pointer;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    gap: 6px;
    transition: transform 0.24s var(--spring), box-shadow 0.25s ease;
    will-change: transform;
  }}
  .ignite-btn:hover {{
    box-shadow: 0 0 58px var(--accent-glow), inset 0 0 30px var(--accent-soft);
  }}
  .ignite-btn.ignited {{
    animation: igniteMorph 0.65s var(--spring) forwards;
  }}
  @keyframes igniteMorph {{
    0%   {{ transform: scale(1); opacity: 1; }}
    45%  {{ transform: scale(0.74); opacity: 0.9; }}
    100% {{ transform: scale(2.4); opacity: 0; }}
  }}
  .ignite-svg {{
    position: absolute;
    inset: -6px;
    width: 196px;
    height: 196px;
    transform: rotate(-90deg);
    pointer-events: none;
  }}
  .ignite-ring-bg {{
    fill: none;
    stroke: var(--border);
    stroke-width: 4;
  }}
  .ignite-ring-fg {{
    fill: none;
    stroke: var(--accent);
    stroke-width: 5;
    stroke-linecap: round;
    stroke-dasharray: 578;
    stroke-dashoffset: 578;
    filter: drop-shadow(0 0 8px var(--accent));
  }}
  .ignite-label {{
    font-size: 0.88rem;
    font-weight: 800;
    letter-spacing: 0.06em;
    line-height: 1.25;
  }}
  .ignite-hint {{
    font-size: 0.70rem;
    color: var(--muted);
    font-weight: 600;
  }}
  .skip-link {{
    background: transparent;
    border: 1px solid var(--border);
    color: var(--muted);
    padding: 8px 18px;
    border-radius: 999px;
    font-size: 0.80rem;
    font-weight: 600;
    cursor: pointer;
    transition: color 0.2s ease, border-color 0.2s ease, background 0.2s ease;
  }}
  .skip-link:hover {{
    color: var(--text);
    border-color: var(--accent);
    background: var(--accent-soft);
  }}

  /* 6-STEP BUILD THEATRE */
  .theatre {{
    position: absolute;
    inset: 0;
    z-index: 6;
    display: flex;
    flex-direction: column;
    padding: 20px 24px 18px 24px;
    opacity: 0;
    pointer-events: none;
    transform: scale(0.96);
    transition: opacity 0.45s var(--ease), transform 0.55s var(--spring);
  }}
  .theatre.active {{
    opacity: 1;
    pointer-events: auto;
    transform: scale(1);
  }}

  /* Stepper Header */
  .theatre-top {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    margin-bottom: 14px;
  }}
  .step-pills {{
    display: flex;
    gap: 6px;
    align-items: center;
  }}
  .step-pill {{
    height: 7px;
    width: 34px;
    border-radius: 999px;
    background: var(--border);
    transition: width 0.35s var(--spring), background 0.3s ease;
  }}
  .step-pill.done {{
    background: var(--accent-alt);
  }}
  .step-pill.current {{
    width: 62px;
    background: {accent_grad};
    box-shadow: 0 0 12px var(--accent-glow);
  }}
  .theatre-controls {{
    display: flex;
    gap: 8px;
    align-items: center;
  }}
  .ctrl-btn {{
    background: var(--card);
    color: var(--text);
    border: 1px solid var(--border-strong);
    padding: 6px 13px;
    border-radius: 9px;
    font-size: 0.78rem;
    font-weight: 700;
    cursor: pointer;
    transition: all 0.2s ease;
  }}
  .ctrl-btn:hover {{
    border-color: var(--accent);
    color: var(--accent);
  }}
  .ctrl-btn.primary {{
    background: {accent_grad};
    color: #FFFFFF;
    border: none;
    box-shadow: 0 6px 18px var(--accent-glow);
  }}
  .ctrl-btn.primary:hover {{
    color: #FFFFFF;
    transform: translateY(-1px);
  }}

  /* Mockup App Frame constructed step by step */
  .app-frame {{
    flex: 1;
    display: grid;
    grid-template-columns: 235px 1fr;
    gap: 14px;
    border-radius: 16px;
    border: 1px solid var(--border);
    background: var(--card-glass);
    padding: 14px;
    overflow: hidden;
    position: relative;
    transition: transform 0.6s var(--spring), opacity 0.45s ease;
  }}

  /* Sidebar preview */
  .mock-sidebar {{
    border-radius: 12px;
    border: 1px solid var(--border);
    background: var(--bg);
    padding: 12px;
    display: flex;
    flex-direction: column;
    gap: 8px;
    opacity: 0;
    transform: translateX(-36px);
    transition: opacity 0.5s var(--ease), transform 0.55s var(--spring);
  }}
  .mock-sidebar.show {{
    opacity: 1;
    transform: translateX(0);
  }}
  .mock-toggle-row {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    font-size: 0.74rem;
    font-weight: 700;
    padding: 6px 8px;
    border-radius: 9px;
    background: var(--card);
    border: 1px solid var(--border);
  }}
  .mock-toggle-track {{
    width: 36px; height: 20px; border-radius: 999px;
    background: var(--accent);
    padding: 2px;
    display: flex;
    justify-content: flex-end;
  }}
  .mock-toggle-thumb {{
    width: 16px; height: 16px; border-radius: 50%;
    background: #FFFFFF;
    animation: miniSquash 2.2s var(--spring) infinite;
  }}
  @keyframes miniSquash {{
    0%, 70%, 100% {{ transform: scaleX(1); }}
    82% {{ transform: scaleX(1.38) scaleY(0.76); }}
  }}
  .slider-row {{
    display: flex;
    flex-direction: column;
    gap: 3px;
    opacity: 0;
    transform: translateX(-14px);
    transition: opacity 0.35s ease, transform 0.45s var(--spring);
  }}
  .mock-sidebar.show .slider-row {{
    opacity: 1;
    transform: translateX(0);
  }}
  .slider-meta {{
    display: flex; justify-content: space-between;
    font-size: 0.70rem; color: var(--muted); font-weight: 600;
  }}
  .slider-meta strong {{ color: var(--text); }}
  .slider-bar {{
    height: 6px; border-radius: 999px;
    background: var(--border); overflow: hidden;
  }}
  .slider-fill {{
    height: 100%; border-radius: 999px;
    background: {accent_grad};
  }}

  /* Main canvas preview */
  .mock-main {{
    display: flex;
    flex-direction: column;
    gap: 12px;
    position: relative;
  }}
  .skeleton-grid {{
    display: grid;
    grid-template-columns: 1.2fr 1fr;
    gap: 12px;
  }}
  .skel-box {{
    border-radius: 14px;
    border: 1px solid var(--border);
    background: linear-gradient(105deg, var(--card) 25%, var(--border) 50%, var(--card) 75%);
    background-size: 220% 100%;
    animation: skelSweep 1.4s linear infinite;
    min-height: 145px;
    opacity: 0;
    transform: translateY(18px) scale(0.96);
    transition: opacity 0.45s ease, transform 0.5s var(--spring);
  }}
  .skel-box.show {{
    opacity: 1;
    transform: translateY(0) scale(1);
  }}
  @keyframes skelSweep {{
    0% {{ background-position: 200% 0; }}
    100% {{ background-position: -200% 0; }}
  }}

  /* Hero KPI Card */
  .hero-card-mock {{
    position: relative;
    border-radius: 14px;
    border: 1px solid var(--accent);
    background: var(--card);
    padding: 16px 18px;
    box-shadow: 0 12px 32px var(--accent-glow);
    opacity: 0;
    transform: perspective(900px) rotateX(18deg) translateY(20px) scale(0.92);
    transition: opacity 0.55s ease, transform 0.65s var(--spring);
    display: none;
  }}
  .hero-card-mock.show {{
    display: block;
    opacity: 1;
    transform: perspective(900px) rotateX(0deg) translateY(0) scale(1);
  }}
  .hero-num {{
    font-size: 2.35rem;
    font-weight: 900;
    background: {accent_grad};
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    line-height: 1.05;
    margin: 6px 0;
  }}
  .kpi-small {{
    border-radius: 14px;
    border: 1px solid var(--border);
    background: var(--card);
    padding: 14px 16px;
    display: none;
    opacity: 0;
    transform: translateY(16px);
    transition: opacity 0.5s ease, transform 0.55s var(--spring);
  }}
  .kpi-small.show {{
    display: block;
    opacity: 1;
    transform: translateY(0);
  }}

  /* Charts Row */
  .charts-row {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 12px;
    flex: 1;
  }}
  .chart-card {{
    border-radius: 14px;
    border: 1px solid var(--border);
    background: var(--card);
    padding: 12px 14px;
    display: flex;
    flex-direction: column;
    justify-content: center;
    gap: 7px;
    opacity: 0;
    transform: translateY(14px);
    transition: opacity 0.55s ease, transform 0.55s var(--spring);
  }}
  .chart-card.show {{
    opacity: 1;
    transform: translateY(0);
  }}
  .chart-hdr {{
    font-size: 0.74rem;
    font-weight: 800;
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: 0.06em;
    margin-bottom: 2px;
  }}
  .bar-row {{
    display: grid;
    grid-template-columns: 78px 1fr 44px;
    align-items: center;
    gap: 8px;
    font-size: 0.72rem;
  }}
  .bar-track {{
    height: 10px;
    border-radius: 999px;
    background: var(--border);
    overflow: hidden;
  }}
  .bar-fill {{
    height: 100%;
    border-radius: 999px;
    transition: width 0.75s var(--spring);
  }}

  /* Floating Callout Banner */
  .callout-bar {{
    margin-top: 12px;
    padding: 12px 16px;
    border-radius: 14px;
    background: var(--card);
    border: 1px solid var(--accent);
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 14px;
    box-shadow: 0 8px 26px var(--accent-soft);
  }}
  .callout-step {{
    font-size: 0.72rem;
    font-weight: 800;
    color: var(--accent);
    text-transform: uppercase;
    letter-spacing: 0.08em;
  }}
  .callout-title {{
    font-size: 0.96rem;
    font-weight: 800;
    margin: 2px 0;
  }}
  .callout-desc {{
    font-size: 0.80rem;
    color: var(--muted);
    line-height: 1.4;
  }}

  /* Step 6 Completion Overlay */
  .ready-overlay {{
    position: absolute;
    inset: 0;
    z-index: 20;
    background: rgba(5, 7, 10, {0.82 if dark else 0.76});
    backdrop-filter: blur(8px);
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    gap: 14px;
    opacity: 0;
    pointer-events: none;
    transition: opacity 0.45s ease;
  }}
  .ready-overlay.show {{
    opacity: 1;
    pointer-events: auto;
  }}
  .ready-badge {{
    padding: 14px 26px;
    border-radius: 999px;
    background: {accent_grad};
    color: #FFFFFF;
    font-size: 0.96rem;
    font-weight: 900;
    letter-spacing: 0.06em;
    box-shadow: 0 0 42px var(--accent-glow);
    transform: scale(0.84);
    transition: transform 0.55s var(--spring);
  }}
  .ready-overlay.show .ready-badge {{
    transform: scale(1);
  }}
</style>
</head>
<body>
<div class="stage" id="stage">
  <div class="grid-bg"></div>

  <!-- LAUNCH VIEW -->
  <div class="launch-view" id="launchView">
    <div class="eyebrow"><span class="dot-live"></span> 200-Sample Experimental & Literature ML Engine</div>
    <div class="hero-title">GO-Concrete CS Predictor &amp; XAI Lab</div>
    <div class="hero-sub">
      Graphene Oxide-Modified Concrete Compressive Strength Prediction &amp; Explainable AI Platform —
      powered by PSO-XGBoost (Unseen Test R² = {best_test_r2:.4f}, RMSE = {best_test_rmse:.2f} MPa).
    </div>

    <div class="ignite-wrap">
      <div class="ignite-pulse"></div>
      <svg class="ignite-svg" viewBox="0 0 196 196">
        <circle class="ignite-ring-bg" cx="98" cy="98" r="92"></circle>
        <circle class="ignite-ring-fg" id="ringFg" cx="98" cy="98" r="92"></circle>
      </svg>
      <button class="ignite-btn" id="igniteBtn" type="button">
        <span style="font-size:1.5rem;">⚡</span>
        <span class="ignite-label">START<br/>INTERACTIVE BUILD</span>
        <span class="ignite-hint" id="igniteHint">Hold 0.6s or Click</span>
      </button>
    </div>

    <button class="skip-link" id="skipLaunchBtn" type="button">Skip Intro &amp; Open Dashboard →</button>
  </div>

  <!-- 6-STEP GUIDED BUILD THEATRE -->
  <div class="theatre" id="theatre">
    <div class="theatre-top">
      <div class="step-pills" id="stepPills">
        <div class="step-pill" data-s="1"></div>
        <div class="step-pill" data-s="2"></div>
        <div class="step-pill" data-s="3"></div>
        <div class="step-pill" data-s="4"></div>
        <div class="step-pill" data-s="5"></div>
        <div class="step-pill" data-s="6"></div>
      </div>
      <div class="theatre-controls">
        <button class="ctrl-btn" id="btnPrev" type="button">← Back</button>
        <button class="ctrl-btn" id="btnAuto" type="button">▶ Auto-Play</button>
        <button class="ctrl-btn primary" id="btnNext" type="button">Next →</button>
        <button class="ctrl-btn" id="btnSkip" type="button">Skip</button>
      </div>
    </div>

    <div class="app-frame">
      <!-- Mock Sidebar -->
      <div class="mock-sidebar" id="mockSidebar">
        <div class="mock-toggle-row">
          <span>Dark / Light Squash</span>
          <div class="mock-toggle-track"><div class="mock-toggle-thumb"></div></div>
        </div>
        <div class="slider-row" style="transition-delay:0.05s"><div class="slider-meta"><span>SC (ratio)</span><strong>1.69</strong></div><div class="slider-bar"><div class="slider-fill" style="width:56%"></div></div></div>
        <div class="slider-row" style="transition-delay:0.10s"><div class="slider-meta"><span>GD (µm)</span><strong>2.00</strong></div><div class="slider-bar"><div class="slider-fill" style="width:24%"></div></div></div>
        <div class="slider-row" style="transition-delay:0.15s"><div class="slider-meta"><span>GT (nm)</span><strong>2.00</strong></div><div class="slider-bar"><div class="slider-fill" style="width:18%"></div></div></div>
        <div class="slider-row" style="transition-delay:0.20s"><div class="slider-meta"><span>GC (wt.%)</span><strong>0.050</strong></div><div class="slider-bar"><div class="slider-fill" style="width:28%"></div></div></div>
        <div class="slider-row" style="transition-delay:0.25s"><div class="slider-meta"><span>w/b (ratio)</span><strong>0.40</strong></div><div class="slider-bar"><div class="slider-fill" style="width:42%"></div></div></div>
        <div class="slider-row" style="transition-delay:0.30s"><div class="slider-meta"><span>US (h)</span><strong>0.50</strong></div><div class="slider-bar"><div class="slider-fill" style="width:22%"></div></div></div>
        <div class="slider-row" style="transition-delay:0.35s"><div class="slider-meta"><span>CA (days)</span><strong>28</strong></div><div class="slider-bar"><div class="slider-fill" style="width:48%"></div></div></div>
      </div>

      <!-- Mock Main Canvas -->
      <div class="mock-main">
        <div class="skeleton-grid">
          <div class="skel-box" id="skel1"></div>
          <div class="skel-box" id="skel2" style="transition-delay:0.12s"></div>

          <div class="hero-card-mock" id="heroCard">
            <div style="font-size:0.70rem;font-weight:800;letter-spacing:0.08em;color:var(--muted);text-transform:uppercase;">
              Predicted Compressive Strength · PSO-XGBoost
            </div>
            <div class="hero-num"><span id="csCounter">0.00</span> <span style="font-size:1.05rem;">MPa</span></div>
            <div style="font-size:0.76rem;color:var(--muted);">
              Unseen Test R² = {best_test_r2:.4f} · Test RMSE = {best_test_rmse:.2f} MPa
            </div>
          </div>

          <div class="kpi-small" id="kpiCard">
            <div style="font-size:0.70rem;font-weight:800;letter-spacing:0.08em;color:var(--muted);text-transform:uppercase;margin-bottom:8px;">
              Leakage-Free Benchmark Status
            </div>
            <div style="display:grid;grid-template-columns:1fr 1fr;gap:10px;">
              <div><div style="font-size:0.68rem;color:var(--muted);">UNSEEN TEST R²</div><div style="font-size:1.15rem;font-weight:800;color:var(--accent);">{best_test_r2:.4f}</div></div>
              <div><div style="font-size:0.68rem;color:var(--muted);">TEST RMSE</div><div style="font-size:1.15rem;font-weight:800;">{best_test_rmse:.2f} MPa</div></div>
              <div><div style="font-size:0.68rem;color:var(--muted);">SPLIT</div><div style="font-size:0.90rem;font-weight:700;">160 / 40</div></div>
              <div><div style="font-size:0.68rem;color:var(--muted);">DIAGNOSIS</div><div style="font-size:0.86rem;font-weight:700;color:var(--accent);">Well-Generalized</div></div>
            </div>
          </div>
        </div>

        <div class="charts-row">
          <div class="chart-card" id="chartBars">
            <div class="chart-hdr">6-Model Live Prediction Comparison</div>
            <div id="barsMount"></div>
          </div>
          <div class="chart-card" id="chartShap" style="transition-delay:0.12s">
            <div class="chart-hdr">TreeSHAP Local Feature Contributions</div>
            <div class="bar-row"><span>w/b = 0.40</span><div class="bar-track"><div class="bar-fill" style="width:76%;background:#38BDF8;"></div></div><span style="color:#38BDF8;font-weight:700;">+4.8</span></div>
            <div class="bar-row"><span>CA = 28 d</span><div class="bar-track"><div class="bar-fill" style="width:68%;background:#38BDF8;"></div></div><span style="color:#38BDF8;font-weight:700;">+3.9</span></div>
            <div class="bar-row"><span>GT = 2.0 nm</span><div class="bar-track"><div class="bar-fill" style="width:46%;background:#38BDF8;"></div></div><span style="color:#38BDF8;font-weight:700;">+2.1</span></div>
            <div class="bar-row"><span>GC = 0.05%</span><div class="bar-track"><div class="bar-fill" style="width:32%;background:#FB923C;"></div></div><span style="color:#FB923C;font-weight:700;">-1.2</span></div>
            <div class="bar-row"><span>SC = 1.69</span><div class="bar-track"><div class="bar-fill" style="width:24%;background:#FB923C;"></div></div><span style="color:#FB923C;font-weight:700;">-0.9</span></div>
          </div>
        </div>
      </div>

      <!-- Step 6 Ready Overlay -->
      <div class="ready-overlay" id="readyOverlay">
        <div class="ready-badge">✓ TUTORIAL COMPLETE — READY FOR MIX DESIGN</div>
        <div style="font-size:0.88rem;color:#E2E8F0;">Entering interactive GO-Concrete CS Predictor &amp; XAI Lab…</div>
        <button class="ctrl-btn primary" id="enterNowBtn" type="button" style="padding:10px 22px;font-size:0.86rem;">
          Open Live Dashboard →
        </button>
      </div>
    </div>

    <!-- Step Callout -->
    <div class="callout-bar">
      <div>
        <div class="callout-step" id="calloutStep">STEP 01 / 06 — IGNITION &amp; CORE ENGINE</div>
        <div class="callout-title" id="calloutTitle">Initializing PSO-XGBoost &amp; XAI Pipeline</div>
        <div class="callout-desc" id="calloutDesc">
          Pre-trained models and leakage-free evaluation artifacts lock into the interactive canvas.
        </div>
      </div>
    </div>
  </div>
</div>

<script>
(function () {{
  const TARGET_CS = {live_default_cs:.2f};
  const PREDS = {preds_json};
  const MODEL_COLORS = {{
    "PSO-XGBoost": "#D55E00",
    "XGBoost": "#0072B2",
    "RF": "#E69F00",
    "DT": "#CC79A7",
    "KNN": "#56B4E9",
    "SVR": "#5D6D7E"
  }};

  const STEPS = [
    {{
      step: "STEP 01 / 06 — IGNITION & CORE ENGINE",
      title: "Ignition & Pre-Trained Engine Ready",
      desc: "The Start trigger morphs into the workspace frame and mounts all 6 serialized regression pipelines trained on the 200-sample GO-concrete dataset."
    }},
    {{
      step: "STEP 02 / 06 — SKELETON HANDOFF",
      title: "Shimmering Dashboard Grid Unfurls",
      desc: "Skeleton containers stage the KPI & visual layout with staggered spring transitions so heavy XAI plots cross-fade cleanly without visual flicker."
    }},
    {{
      step: "STEP 03 / 06 — MIX DESIGN CONTROLS",
      title: "7 Mix Parameters & Dark/Light Squash Toggle",
      desc: "Tune SC, GD, GT, GC, w/b, US, and CA within exact experimental bounds using synced sliders or numeric inputs, and flip Obsidian Dark / Academic Light themes anytime."
    }},
    {{
      step: "STEP 04 / 06 — LIVE PREDICTION ENGINE",
      title: "PSO-XGBoost Hero Prediction (Unseen Test R² = {best_test_r2:.4f})",
      desc: "The 3D Velocity-Tilt Hero Card predicts compressive strength in real time, comparing your mix against the 47.20 MPa dataset median and concrete strength class."
    }},
    {{
      step: "STEP 05 / 06 — EXPLAINABLE AI & BENCHMARKS",
      title: "6-Model Comparison, TreeSHAP, LIME, PDP/ICE & Taylor Diagrams",
      desc: "Inspect positive (blue) and negative (vermilion) SHAP feature contributions live, or explore Benchmarking, XAI Lab, and Dataset Explorer tabs with 300 DPI exports."
    }},
    {{
      step: "STEP 06 / 06 — LAUNCH READY",
      title: "Tutorial Complete — Entering Live Mix Design Lab",
      desc: "Everything is loaded and cached. You can replay this guided build anytime from the sidebar footer."
    }}
  ];

  const launchView = document.getElementById("launchView");
  const theatre = document.getElementById("theatre");
  const igniteBtn = document.getElementById("igniteBtn");
  const igniteHint = document.getElementById("igniteHint");
  const ringFg = document.getElementById("ringFg");
  const skipLaunchBtn = document.getElementById("skipLaunchBtn");
  const btnPrev = document.getElementById("btnPrev");
  const btnNext = document.getElementById("btnNext");
  const btnAuto = document.getElementById("btnAuto");
  const btnSkip = document.getElementById("btnSkip");
  const enterNowBtn = document.getElementById("enterNowBtn");

  const mockSidebar = document.getElementById("mockSidebar");
  const skel1 = document.getElementById("skel1");
  const skel2 = document.getElementById("skel2");
  const heroCard = document.getElementById("heroCard");
  const kpiCard = document.getElementById("kpiCard");
  const chartBars = document.getElementById("chartBars");
  const chartShap = document.getElementById("chartShap");
  const readyOverlay = document.getElementById("readyOverlay");
  const csCounter = document.getElementById("csCounter");
  const barsMount = document.getElementById("barsMount");

  // Populate 6-model preview bars
  const maxPred = Math.max(...PREDS.map(p => p.val), 65);
  barsMount.innerHTML = PREDS.map(p => `
    <div class="bar-row">
      <span style="font-weight:${{p.name === 'PSO-XGBoost' ? 800 : 600}}">${{p.name}}</span>
      <div class="bar-track"><div class="bar-fill" style="width:${{Math.min(100, (p.val/maxPred)*100).toFixed(1)}}%;background:${{MODEL_COLORS[p.name] || '#2DD4BF'}};"></div></div>
      <span style="font-weight:700;">${{p.val.toFixed(1)}}</span>
    </div>
  `).join("");

  function enterStreamlitDashboard() {{
    try {{
      const pdoc = window.parent.document;
      const buttons = Array.from(pdoc.querySelectorAll("button"));
      const trigger = buttons.find(b => b.innerText && b.innerText.includes("Launch Live Dashboard"));
      if (trigger) {{
        trigger.click();
        return;
      }}
    }} catch (e) {{}}
  }}

  // Magnetic pull on circular START button
  igniteBtn.addEventListener("pointermove", (e) => {{
    const r = igniteBtn.getBoundingClientRect();
    const dx = Math.max(-8, Math.min(8, ((e.clientX - (r.left + r.width/2)) / (r.width/2)) * 8));
    const dy = Math.max(-8, Math.min(8, ((e.clientY - (r.top + r.height/2)) / (r.height/2)) * 8));
    igniteBtn.style.transform = `translate3d(${{dx.toFixed(1)}}px, ${{dy.toFixed(1)}}px, 0)`;
  }});
  igniteBtn.addEventListener("pointerleave", () => {{
    igniteBtn.style.transform = "translate3d(0,0,0)";
  }});

  // 0.6s press-and-hold radial ring OR instant click fallback
  const HOLD_MS = 600;
  const CIRC = 578;
  let holdStart = 0;
  let holdRaf = null;
  let ignited = false;

  function triggerIgnition() {{
    if (ignited) return;
    ignited = true;
    if (holdRaf) cancelAnimationFrame(holdRaf);
    ringFg.style.strokeDashoffset = "0";
    igniteBtn.classList.add("ignited");
    setTimeout(() => {{
      launchView.classList.add("hidden");
      theatre.classList.add("active");
      applyStep(1);
      startAutoPlay();
    }}, 460);
  }}

  igniteBtn.addEventListener("pointerdown", () => {{
    if (ignited) return;
    holdStart = performance.now();
    igniteHint.textContent = "Igniting…";
    const tick = (now) => {{
      const frac = Math.min(1, (now - holdStart) / HOLD_MS);
      ringFg.style.strokeDashoffset = String(CIRC * (1 - frac));
      if (frac >= 1) {{
        triggerIgnition();
        return;
      }}
      holdRaf = requestAnimationFrame(tick);
    }};
    holdRaf = requestAnimationFrame(tick);
  }});

  igniteBtn.addEventListener("pointerup", () => {{
    if (ignited) return;
    // Instant-click fallback so click/tap users never get stuck
    triggerIgnition();
  }});
  igniteBtn.addEventListener("click", () => triggerIgnition());

  // 6-step state machine
  let curStep = 1;
  let autoTimer = null;
  let countAnimated = false;

  function animateCounter() {{
    if (countAnimated) {{
      csCounter.textContent = TARGET_CS.toFixed(2);
      return;
    }}
    countAnimated = true;
    const t0 = performance.now();
    const dur = 820;
    const tick = (now) => {{
      const p = Math.min(1, (now - t0) / dur);
      const eased = 1 - Math.pow(1 - p, 3);
      csCounter.textContent = (TARGET_CS * eased).toFixed(2);
      if (p < 1) requestAnimationFrame(tick);
    }};
    requestAnimationFrame(tick);
  }}

  function applyStep(s) {{
    curStep = Math.max(1, Math.min(6, s));
    const meta = STEPS[curStep - 1];
    document.getElementById("calloutStep").textContent = meta.step;
    document.getElementById("calloutTitle").textContent = meta.title;
    document.getElementById("calloutDesc").textContent = meta.desc;

    document.querySelectorAll(".step-pill").forEach((el) => {{
      const idx = Number(el.dataset.s);
      el.classList.toggle("done", idx < curStep);
      el.classList.toggle("current", idx === curStep);
    }});

    btnPrev.disabled = curStep === 1;
    btnNext.textContent = curStep === 6 ? "Enter Live App →" : "Next →";

    // Step 2: Skeletons unfurl
    const showSkel = curStep >= 2 && curStep < 4;
    skel1.style.display = showSkel ? "block" : "none";
    skel2.style.display = showSkel ? "block" : "none";
    skel1.classList.toggle("show", curStep >= 2);
    skel2.classList.toggle("show", curStep >= 2);

    // Step 3: Sidebar + 7 sliders slide in
    mockSidebar.classList.toggle("show", curStep >= 3);

    // Step 4: Hero Card & KPI Card snap in + count up
    heroCard.classList.toggle("show", curStep >= 4);
    kpiCard.classList.toggle("show", curStep >= 4);
    if (curStep >= 4) animateCounter();

    // Step 5: 6-Model Bars & TreeSHAP cross-fade in
    chartBars.classList.toggle("show", curStep >= 5);
    chartShap.classList.toggle("show", curStep >= 5);

    // Step 6: Completion badge + auto-enter dashboard
    readyOverlay.classList.toggle("show", curStep === 6);
    if (curStep === 6) {{
      stopAutoPlay();
      setTimeout(() => enterStreamlitDashboard(), 1800);
    }}
  }}

  function startAutoPlay() {{
    stopAutoPlay();
    btnAuto.textContent = "⏸ Pause";
    autoTimer = setInterval(() => {{
      if (curStep < 6) applyStep(curStep + 1);
      else stopAutoPlay();
    }}, 2500);
  }}
  function stopAutoPlay() {{
    if (autoTimer) {{
      clearInterval(autoTimer);
      autoTimer = null;
    }}
    btnAuto.textContent = "▶ Auto-Play";
  }}

  btnPrev.addEventListener("click", () => {{ stopAutoPlay(); applyStep(curStep - 1); }});
  btnNext.addEventListener("click", () => {{
    stopAutoPlay();
    if (curStep === 6) enterStreamlitDashboard();
    else applyStep(curStep + 1);
  }});
  btnAuto.addEventListener("click", () => {{
    if (autoTimer) stopAutoPlay();
    else startAutoPlay();
  }});
  btnSkip.addEventListener("click", () => {{ stopAutoPlay(); enterStreamlitDashboard(); }});
  skipLaunchBtn.addEventListener("click", () => enterStreamlitDashboard());
  enterNowBtn.addEventListener("click", () => enterStreamlitDashboard());
}})();
</script>
</body>
</html>
"""
    if hasattr(st, "iframe"):
        st.iframe(html, height=720)
    else:
        components.html(html, height=720, scrolling=False)
