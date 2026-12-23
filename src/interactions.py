"""Idempotent parent-DOM MutationObserver JS engine for all 9 tactile micro-interactions.

Streamlit sanitizes <script> tags in st.markdown(). This module injects a single,
idempotent controller via streamlit.components.v1.html(..., height=0) that binds cleanly
to window.parent.document using a MutationObserver + data-go-bound="1" guards, while
honoring prefers-reduced-motion.
"""

from __future__ import annotations

from typing import Optional

import streamlit as st
import streamlit.components.v1 as components

from src.theme import render_html


def inject_interaction_engine() -> None:
    """Inject the single idempotent parent-DOM micro-interaction controller."""
    js = r"""
    <script>
    (function () {
      const parentWin = window.parent;
      const doc = parentWin && parentWin.document;
      if (!doc) return;

      const VERSION = "go-xai-engine-v1.0";
      const prefersReduced = () =>
        parentWin.matchMedia &&
        parentWin.matchMedia("(prefers-reduced-motion: reduce)").matches;

      parentWin.__goPillRects = parentWin.__goPillRects || {};
      parentWin.__goBtnDone = parentWin.__goBtnDone || {};

      function findWidgetHost(marker, selector) {
        let cur = marker.closest('[data-testid="stMarkdown"]');
        if (!cur) return null;
        let container = cur.parentElement;
        if (!container) return null;
        // Prefer immediate following sibling block inside same container
        let sib = cur.nextElementSibling;
        while (sib) {
          const hit = selector ? sib.querySelector(selector) : sib;
          if (hit) return { block: sib, target: hit };
          sib = sib.nextElementSibling;
        }
        // Fallback: search within parent container
        const fallback = selector ? container.querySelector(selector) : container;
        if (fallback) return { block: container, target: fallback };
        return null;
      }

      /* ----------------------------------------------------------------------
         1. TOGGLE SQUASH
         ---------------------------------------------------------------------- */
      function bindToggleSquash() {
        doc.querySelectorAll('.go-fx-marker[data-go-fx="toggle-squash"]').forEach((m) => {
          const res = findWidgetHost(m, '[data-testid="stCheckbox"], [data-baseweb="checkbox"]');
          if (!res) return;
          const host = res.block;
          host.classList.add("go-toggle-squash-ready");
          if (host.dataset.goBound === "1") return;
          host.dataset.goBound = "1";

          const triggerSquash = () => {
            if (prefersReduced()) return;
            host.classList.remove("go-squashing");
            void host.offsetWidth;
            host.classList.add("go-squashing");
            setTimeout(() => host.classList.remove("go-squashing"), 460);
          };
          host.addEventListener("pointerdown", triggerSquash, true);
          host.addEventListener("change", triggerSquash, true);
        });
      }

      /* ----------------------------------------------------------------------
         2. TAP PILL GLIDE
         ---------------------------------------------------------------------- */
      function positionPill(group, groupId, animateFromPrev) {
        const labels = Array.from(group.querySelectorAll(":scope > label"));
        if (!labels.length) return;
        let activeLabel = null;
        labels.forEach((lbl) => {
          const inp = lbl.querySelector('input[type="radio"]');
          const isChecked = inp ? inp.checked : false;
          lbl.setAttribute("data-go-active", isChecked ? "1" : "0");
          if (isChecked) activeLabel = lbl;
        });
        if (!activeLabel) activeLabel = labels[0];

        let pill = group.querySelector(":scope > .go-glide-indicator");
        if (!pill) {
          pill = doc.createElement("div");
          pill.className = "go-glide-indicator";
          group.insertBefore(pill, group.firstChild);
        }

        const nextRect = {
          x: activeLabel.offsetLeft,
          y: activeLabel.offsetTop,
          w: activeLabel.offsetWidth,
          h: activeLabel.offsetHeight,
        };
        if (nextRect.w === 0 || nextRect.h === 0) return;

        const prevRect = parentWin.__goPillRects[groupId];
        if (animateFromPrev && prevRect && !prefersReduced()) {
          const oldTrans = pill.style.transition;
          pill.style.transition = "none";
          pill.style.transform = `translate3d(${prevRect.x}px, ${prevRect.y}px, 0)`;
          pill.style.width = `${prevRect.w}px`;
          pill.style.height = `${prevRect.h}px`;
          void pill.offsetWidth;
          pill.style.transition = oldTrans || "";
        }

        pill.style.transform = `translate3d(${nextRect.x}px, ${nextRect.y}px, 0)`;
        pill.style.width = `${nextRect.w}px`;
        pill.style.height = `${nextRect.h}px`;
        parentWin.__goPillRects[groupId] = nextRect;
      }

      function bindTapPillGlide() {
        doc.querySelectorAll('.go-fx-marker[data-go-fx="pill-glide"]').forEach((m) => {
          const groupId = m.dataset.goGroup || "default-pill";
          const variant = m.dataset.goVariant || "";
          const res = findWidgetHost(m, '[role="radiogroup"]');
          if (!res) return;
          const block = res.block;
          const group = res.target;
          block.classList.add("go-pill-container");
          if (variant === "sidebar") block.classList.add("go-pill-sidebar");

          const firstBind = group.dataset.goBound !== "1";
          positionPill(group, groupId, firstBind);

          if (firstBind) {
            group.dataset.goBound = "1";
            group.addEventListener("click", () => {
              requestAnimationFrame(() => positionPill(group, groupId, false));
            });
            group.addEventListener("change", () => {
              requestAnimationFrame(() => positionPill(group, groupId, false));
            });
            if (parentWin.ResizeObserver) {
              const ro = new parentWin.ResizeObserver(() =>
                positionPill(group, groupId, false)
              );
              ro.observe(group);
            }
          }
        });
      }

      /* ----------------------------------------------------------------------
         3. SKELETON HANDOFF
         ---------------------------------------------------------------------- */
      function bindSkeletonHandoff() {
        doc.querySelectorAll('.go-fx-marker[data-go-fx="skeleton-handoff"]').forEach((m) => {
          const cur = m.closest('[data-testid="stMarkdown"]');
          if (!cur) return;
          let sib = cur.nextElementSibling;
          if (!sib) return;
          sib.classList.add("go-skeleton-host");
          if (!sib.querySelector(":scope > .go-skeleton-veil")) {
            const veil = doc.createElement("div");
            veil.className = "go-skeleton-veil";
            sib.appendChild(veil);
          }
          const hasChart = sib.querySelector(
            ".js-plotly-plot, img, canvas, svg.main-svg, [data-testid='stImage']"
          );
          if (hasChart && !sib.classList.contains("go-chart-mounted")) {
            const delay = prefersReduced() ? 0 : 120;
            setTimeout(() => sib.classList.add("go-chart-mounted"), delay);
          }
        });
      }

      /* ----------------------------------------------------------------------
         4. BUTTON TO PROGRESS
         ---------------------------------------------------------------------- */
      function bindButtonToProgress() {
        doc.querySelectorAll('.go-fx-marker[data-go-fx="btn-progress"]').forEach((m) => {
          const btnId = m.dataset.goId || "prog-btn";
          const res = findWidgetHost(m, "button");
          if (!res) return;
          const btn = res.target;
          btn.classList.add("go-btn-progress-ready");

          if (!btn.querySelector(".go-btn-prog-bar")) {
            const bar = doc.createElement("span");
            bar.className = "go-btn-prog-bar";
            btn.appendChild(bar);
          }
          if (!btn.querySelector(".go-btn-prog-badge")) {
            const badge = doc.createElement("span");
            badge.className = "go-btn-prog-badge";
            badge.textContent = "✓ Done";
            btn.appendChild(badge);
          }

          // Re-display confirmation briefly if clicked just before rerun
          const lastTs = parentWin.__goBtnDone[btnId] || 0;
          if (Date.now() - lastTs < 2400 && !btn.classList.contains("go-prog-done")) {
            btn.classList.add("go-prog-running", "go-prog-done");
            setTimeout(() => {
              btn.classList.remove("go-prog-running", "go-prog-done");
            }, Math.max(400, 2400 - (Date.now() - lastTs)));
          }

          if (btn.dataset.goProgBound === "1") return;
          btn.dataset.goProgBound = "1";
          btn.addEventListener("click", () => {
            parentWin.__goBtnDone[btnId] = Date.now();
            btn.classList.remove("go-prog-done");
            btn.classList.add("go-prog-running");
            setTimeout(() => {
              btn.classList.add("go-prog-done");
            }, prefersReduced() ? 10 : 480);
            setTimeout(() => {
              btn.classList.remove("go-prog-running", "go-prog-done");
            }, 2600);
          });
        });
      }

      /* ----------------------------------------------------------------------
         5. MAGNETIC BUTTON (±6px Damped Cursor Pull)
         ---------------------------------------------------------------------- */
      function bindMagneticButtons() {
        doc.querySelectorAll('.go-fx-marker[data-go-fx="magnetic"]').forEach((m) => {
          const res = findWidgetHost(m, "button");
          if (!res) return;
          const btn = res.target;
          btn.classList.add("go-magnetic-ready");
          if (btn.dataset.goMagBound === "1") return;
          btn.dataset.goMagBound = "1";

          btn.addEventListener("pointermove", (e) => {
            if (prefersReduced()) return;
            const r = btn.getBoundingClientRect();
            const nx = (e.clientX - (r.left + r.width / 2)) / (r.width / 2 || 1);
            const ny = (e.clientY - (r.top + r.height / 2)) / (r.height / 2 || 1);
            const dx = Math.max(-6, Math.min(6, nx * 6));
            const dy = Math.max(-6, Math.min(6, ny * 6));
            btn.style.transform = `translate3d(${dx.toFixed(2)}px, ${dy.toFixed(2)}px, 0)`;
          });
          btn.addEventListener("pointerleave", () => {
            btn.style.transform = "translate3d(0px, 0px, 0)";
          });
        });
      }

      /* ----------------------------------------------------------------------
         6. VELOCITY TILT (3D Perspective KPI Cards ±6deg + Specular Sheen)
         ---------------------------------------------------------------------- */
      function bindVelocityTilt() {
        doc.querySelectorAll(".go-tilt-card").forEach((card) => {
          if (card.dataset.goTiltBound === "1") return;
          card.dataset.goTiltBound = "1";
          let lastX = null;
          let lastY = null;
          let lastT = null;

          card.addEventListener("pointermove", (e) => {
            if (prefersReduced()) return;
            const r = card.getBoundingClientRect();
            const px = (e.clientX - r.left) / (r.width || 1);
            const py = (e.clientY - r.top) / (r.height || 1);
            const now = performance.now();
            let vBoost = 1.0;
            if (lastX !== null && lastT !== null) {
              const dt = Math.max(8, now - lastT);
              const speed = Math.hypot(e.clientX - lastX, e.clientY - lastY) / dt;
              vBoost = Math.min(1.35, 0.85 + speed * 0.42);
            }
            lastX = e.clientX;
            lastY = e.clientY;
            lastT = now;

            const rotY = Math.max(-6, Math.min(6, (px - 0.5) * 11.0 * vBoost));
            const rotX = Math.max(-6, Math.min(6, -(py - 0.5) * 11.0 * vBoost));

            card.style.setProperty("--mx", `${(px * 100).toFixed(1)}%`);
            card.style.setProperty("--my", `${(py * 100).toFixed(1)}%`);
            card.style.setProperty("--sheen-op", "1");
            card.style.transform =
              `perspective(900px) rotateX(${rotX.toFixed(2)}deg) rotateY(${rotY.toFixed(2)}deg) translateZ(2px)`;
          });

          card.addEventListener("pointerleave", () => {
            lastX = null;
            lastY = null;
            lastT = null;
            card.style.setProperty("--sheen-op", "0");
            card.style.transform = "perspective(900px) rotateX(0deg) rotateY(0deg) translateZ(0px)";
          });
        });
      }

      /* ----------------------------------------------------------------------
         7. HOLD TO CONFIRM (0.8s Press-and-Hold Safety Buttons)
         ---------------------------------------------------------------------- */
      function bindHoldToConfirm() {
        doc.querySelectorAll('.go-fx-marker[data-go-fx="hold-confirm"]').forEach((m) => {
          const res = findWidgetHost(m, "button");
          if (!res) return;
          const btn = res.target;
          btn.classList.add("go-hold-ready");

          let fill = btn.querySelector(".go-hold-fill");
          if (!fill) {
            fill = doc.createElement("span");
            fill.className = "go-hold-fill";
            btn.insertBefore(fill, btn.firstChild);
          }

          if (btn.dataset.goHoldBound === "1") return;
          btn.dataset.goHoldBound = "1";

          const HOLD_MS = 800;
          let rafId = null;
          let startTs = 0;
          let completed = false;

          const cancelHold = (shake) => {
            if (rafId) {
              parentWin.cancelAnimationFrame(rafId);
              rafId = null;
            }
            btn.classList.remove("go-holding");
            fill.style.width = "0%";
            if (shake && !completed) {
              btn.classList.remove("go-hold-cancel");
              void btn.offsetWidth;
              btn.classList.add("go-hold-cancel");
              setTimeout(() => btn.classList.remove("go-hold-cancel"), 300);
            }
          };

          btn.addEventListener(
            "click",
            (e) => {
              if (btn.dataset.goHoldApproved === "1") {
                btn.dataset.goHoldApproved = "0";
                return;
              }
              // Allow keyboard activation (detail === 0) gracefully
              if (e.detail === 0) return;
              e.preventDefault();
              e.stopImmediatePropagation();
            },
            true
          );

          btn.addEventListener("pointerdown", (e) => {
            if (e.button !== 0) return;
            completed = false;
            startTs = performance.now();
            btn.classList.add("go-holding");

            const step = (now) => {
              const elapsed = now - startTs;
              const pct = Math.min(100, (elapsed / HOLD_MS) * 100);
              fill.style.width = `${pct.toFixed(1)}%`;
              if (elapsed >= HOLD_MS) {
                completed = true;
                rafId = null;
                btn.classList.remove("go-holding");
                btn.classList.add("go-hold-confirmed");
                setTimeout(() => {
                  btn.classList.remove("go-hold-confirmed");
                  fill.style.width = "0%";
                }, 420);
                btn.dataset.goHoldApproved = "1";
                btn.click();
                return;
              }
              rafId = parentWin.requestAnimationFrame(step);
            };
            rafId = parentWin.requestAnimationFrame(step);
          });

          btn.addEventListener("pointerup", () => {
            if (!completed && rafId) cancelHold(true);
          });
          btn.addEventListener("pointerleave", () => {
            if (!completed && rafId) cancelHold(false);
          });
          btn.addEventListener("pointercancel", () => {
            if (!completed && rafId) cancelHold(false);
          });
        });
      }

      /* ----------------------------------------------------------------------
         8. ORIGIN-AWARE MENU
         ---------------------------------------------------------------------- */
      function bindOriginAwareMenu() {
        doc.querySelectorAll('.go-fx-marker[data-go-fx="origin-menu"]').forEach((m) => {
          const res = findWidgetHost(m, '[data-testid="stPopover"]');
          if (!res) return;
          res.block.classList.add("go-origin-menu-host");
        });
      }

      /* ----------------------------------------------------------------------
         9. SEARCH EXPAND
         ---------------------------------------------------------------------- */
      function bindSearchExpand() {
        doc.querySelectorAll('.go-fx-marker[data-go-fx="search-expand"]').forEach((m) => {
          const res = findWidgetHost(m, '[data-testid="stTextInput"], [data-baseweb="input"]');
          if (!res) return;
          const block = res.block;
          const inp = block.querySelector("input");
          if (!inp) return;
          block.classList.add("go-search-expand-ready");

          const baseInput = block.querySelector('[data-baseweb="input"]');
          if (baseInput && !baseInput.querySelector(".go-search-icon-tag")) {
            baseInput.style.position = "relative";
            const ic = doc.createElement("span");
            ic.className = "go-search-icon-tag";
            ic.textContent = "🔍";
            baseInput.insertBefore(ic, baseInput.firstChild);
          }

          const syncState = () => {
            const open = doc.activeElement === inp || (inp.value && inp.value.trim().length > 0);
            block.classList.toggle("go-search-open", open);
          };
          syncState();

          if (inp.dataset.goSearchBound === "1") return;
          inp.dataset.goSearchBound = "1";

          block.addEventListener("click", () => {
            block.classList.add("go-search-open");
            inp.focus();
          });
          inp.addEventListener("focus", syncState);
          inp.addEventListener("blur", () => setTimeout(syncState, 120));
          inp.addEventListener("input", syncState);
        });
      }

      function runAllBindings() {
        bindToggleSquash();
        bindTapPillGlide();
        bindSkeletonHandoff();
        bindButtonToProgress();
        bindMagneticButtons();
        bindVelocityTilt();
        bindHoldToConfirm();
        bindOriginAwareMenu();
        bindSearchExpand();
      }

      // Run immediately and attach a single idempotent MutationObserver
      runAllBindings();

      if (parentWin.__GO_XAI_ENGINE_VERSION__ !== VERSION) {
        parentWin.__GO_XAI_ENGINE_VERSION__ = VERSION;
        if (parentWin.__GO_XAI_OBSERVER__) {
          try { parentWin.__GO_XAI_OBSERVER__.disconnect(); } catch (e) {}
        }
        let scheduled = false;
        const observer = new parentWin.MutationObserver(() => {
          if (scheduled) return;
          scheduled = true;
          parentWin.requestAnimationFrame(() => {
            scheduled = false;
            runAllBindings();
          });
        });
        observer.observe(doc.body, { childList: true, subtree: true });
        parentWin.__GO_XAI_OBSERVER__ = observer;
      }
    })();
    </script>
    """
    if hasattr(st, "iframe"):
        st.iframe(js, height=1)
    else:
        components.html(js, height=0, width=0)


def fx_marker(fx: str, **attrs: str) -> None:
    """Emit an invisible DOM marker directly preceding a Streamlit widget."""
    extra = " ".join(f'data-go-{k.replace("_", "-")}="{v}"' for k, v in attrs.items())
    render_html(
        f'<span class="go-fx-marker" data-go-fx="{fx}" {extra} style="display:none;"></span>'
    )


def render_tilt_card_html(
    eyebrow: str,
    body_html: str,
    badge_text: Optional[str] = None,
) -> None:
    """Render a glassmorphic Velocity-Tilt KPI card using indentation-safe render_html."""
    badge = f'<span class="go-pill-badge">{badge_text}</span>' if badge_text else ""
    render_html(
        f"""
        <div class="go-tilt-card">
            <div class="go-kpi-eyebrow">
                <span>{eyebrow}</span>
                {badge}
            </div>
            {body_html}
        </div>
        """
    )
