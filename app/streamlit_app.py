"""DijitalDenge Studio — Nixtio-Inspired Digital Fatigue, Screen Time & XGBoost Wellness App."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

# Ensure project root is importable when launched via `streamlit run app/streamlit_app.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import DAILY_USAGE_ORDER, FIGURES_DIR
from src.data_loader import KNOWN_PLATFORMS
from src.predictor import DigitalFatigueEngine, UserProfileInput
from src.screen_time import (
    PLATFORM_STIMULATION_WEIGHT,
    ScreenTimeProfile,
    build_daily_rhythm_spectrum,
    build_seven_day_detox_plan,
    compute_life_impact_metrics,
    estimate_habits_from_screen_time,
    generate_detox_ics,
    generate_detox_markdown_report,
    generate_sample_screen_time_csv,
    parse_screen_time_upload,
    screen_time_to_user_profile,
)

# ---------------------------------------------------------------------------
# Page Config & Nixtio-Inspired Midnight Ocean-Teal Wellness Theme
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="DijitalDenge · Ekran Süresi ve XGBoost Yorgunluk Stüdyosu",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="collapsed",
)

GITHUB_REPO_URL = "https://github.com/Muhammed4477/dijitalYorgunluk-VeriMadenciligi"

NAV_PAGES = [
    ("Panel", "panel"),
    ("Ekran Süresi", "screentime"),
    ("Risk & Test", "analyzer"),
    ("Detoks Planı", "detox"),
    ("Bilim & XGBoost", "science"),
]

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@500;600;700;800&display=swap');

:root {
    --teal-950: #041A20;
    --teal-900: #08333D;
    --teal-700: #115E63;
    --teal-500: #1F8A85;
    --mint-200: #B9E1DA;
    --canvas-light: #F3F6F5;
    --surface: #FFFFFF;
    --ink: #0B1418;
    --ink-2: #475569;
    --ink-muted: #8492A6;
    --border-soft: rgba(15, 23, 42, 0.06);
    --emerald: #0D9488;
    --coral: #E05A47;
    --amber: #D97706;
}

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    color: var(--ink);
    -webkit-font-smoothing: antialiased;
}

/* Full-bleed Nixtio-style atmospheric gradient melting smoothly into airy off-white */
.stApp {
    background: linear-gradient(
        180deg,
        #041A20 0px,
        #083640 130px,
        #115E63 275px,
        #228883 405px,
        #8CCAC1 520px,
        #DCEEEB 620px,
        #F3F6F5 735px,
        #F3F6F5 100%
    ) !important;
    background-attachment: local !important;
}

header[data-testid="stHeader"],
#MainMenu,
footer,
div[data-testid="stToolbar"],
div[data-testid="stDecoration"],
div[data-testid="stStatusWidget"] {
    visibility: hidden !important;
    display: none !important;
}

.block-container {
    max-width: 1240px;
    padding-top: 1.05rem !important;
    padding-bottom: 3rem !important;
    padding-left: 1.6rem !important;
    padding-right: 1.6rem !important;
}

/* ---------------- Floating Glass Top Navigation (Directly on Gradient) ---------------- */
div[data-testid="stVerticalBlock"]:has(> div.element-container .topbar-anchor) {
    background: transparent !important;
    border: none !important;
    padding: 0.1rem 0 0.8rem 0 !important;
    margin-bottom: 0.55rem !important;
    gap: 0 !important;
}
div[data-testid="stVerticalBlock"]:has(> div.element-container .topbar-anchor) div[data-testid="stHorizontalBlock"] {
    align-items: center !important;
}
div[data-testid="stVerticalBlock"]:has(> div.element-container .topbar-anchor) button[kind="tertiary"] {
    color: rgba(255, 255, 255, 0.78) !important;
    background: transparent !important;
    border-radius: 999px !important;
    font-size: 0.87rem !important;
    font-weight: 500 !important;
    padding: 0.45rem 0.6rem !important;
    min-height: 2.35rem !important;
    transition: all 0.18s ease !important;
    width: 100% !important;
}
div[data-testid="stVerticalBlock"]:has(> div.element-container .topbar-anchor) button[kind="tertiary"]:hover {
    color: #FFFFFF !important;
    background: rgba(255, 255, 255, 0.12) !important;
}
div[data-testid="stVerticalBlock"]:has(> div.element-container .topbar-anchor) button[kind="primary"] {
    background: rgba(255, 255, 255, 0.21) !important;
    backdrop-filter: blur(12px) !important;
    -webkit-backdrop-filter: blur(12px) !important;
    color: #FFFFFF !important;
    border: 1px solid rgba(255, 255, 255, 0.24) !important;
    border-radius: 999px !important;
    font-size: 0.87rem !important;
    font-weight: 600 !important;
    padding: 0.45rem 0.6rem !important;
    min-height: 2.35rem !important;
    box-shadow: 0 4px 14px rgba(0, 0, 0, 0.12) !important;
    width: 100% !important;
}

.brand-mark-wrap {
    display: flex;
    align-items: center;
    gap: 0.6rem;
}
.brand-word {
    font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
    font-size: 1.05rem;
    font-weight: 700;
    color: #FFFFFF;
    letter-spacing: -0.02em;
}
.topbar-actions {
    display: flex;
    align-items: center;
    justify-content: flex-end;
    gap: 0.5rem;
}
.glass-circle-btn {
    width: 38px;
    height: 38px;
    border-radius: 50%;
    background: rgba(255, 255, 255, 0.16);
    border: 1px solid rgba(255, 255, 255, 0.2);
    backdrop-filter: blur(10px);
    display: inline-flex;
    align-items: center;
    justify-content: center;
    color: #FFFFFF !important;
    text-decoration: none !important;
    transition: all 0.16s ease;
}
.glass-circle-btn:hover {
    background: rgba(255, 255, 255, 0.28);
    transform: translateY(-1px);
}
.dark-circle-badge {
    width: 38px;
    height: 38px;
    border-radius: 50%;
    background: #081216;
    border: 1px solid rgba(255, 255, 255, 0.22);
    display: inline-flex;
    align-items: center;
    justify-content: center;
    color: #FFFFFF !important;
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: 0.78rem;
    font-weight: 800;
    text-decoration: none !important;
}

/* ---------------- Hero Zone (Nixtio Left Greeting + Pill Buttons | Right Stacked Glass Card) ---------------- */
div[data-testid="stVerticalBlock"]:has(> div.element-container .hero-zone-anchor) {
    background: transparent !important;
    padding: 0.35rem 0 1.45rem 0 !important;
    margin-bottom: 0.2rem !important;
}
/* Crisp Pure-White Nixtio Pill Buttons inside Hero */
div[data-testid="stVerticalBlock"]:has(> div.element-container .hero-zone-anchor) button[kind="secondary"],
div[data-testid="stVerticalBlock"]:has(> div.element-container .hero-zone-anchor) button[kind="primary"] {
    background: #FFFFFF !important;
    color: #0B1418 !important;
    border: none !important;
    border-radius: 999px !important;
    font-family: 'Inter', sans-serif !important;
    font-size: 0.88rem !important;
    font-weight: 600 !important;
    padding: 0.62rem 1.25rem !important;
    min-height: 2.85rem !important;
    box-shadow: 0 8px 24px rgba(4, 26, 32, 0.16) !important;
    transition: all 0.18s ease !important;
}
div[data-testid="stVerticalBlock"]:has(> div.element-container .hero-zone-anchor) button:hover {
    background: #F0FAF8 !important;
    transform: translateY(-1.5px);
    box-shadow: 0 12px 28px rgba(4, 26, 32, 0.22) !important;
}

.hero-subline {
    font-size: 0.92rem;
    color: rgba(255, 255, 255, 0.80);
    margin: 0 0 0.4rem 0;
    font-weight: 400;
}
.hero-greeting,
[data-testid="stMarkdownContainer"] h1.hero-greeting {
    font-family: 'Plus Jakarta Sans', 'Inter', sans-serif !important;
    font-size: 2.8rem !important;
    font-weight: 700 !important;
    color: #FFFFFF !important;
    letter-spacing: -0.03em !important;
    line-height: 1.12 !important;
    margin: 0 0 1.35rem 0 !important;
    padding: 0 !important;
}

/* Stacked 3-Layer Frosted Glass Wellness Card (Nixtio Visa Card Adaptation) */
.glass-stack {
    position: relative;
    padding-top: 20px;
    max-width: 440px;
    margin-left: auto;
}
.glass-layer-2 {
    position: absolute;
    top: 0;
    left: 26px;
    right: 26px;
    height: 36px;
    border-radius: 20px 20px 0 0;
    background: rgba(255, 255, 255, 0.10);
    border: 1px solid rgba(255, 255, 255, 0.14);
}
.glass-layer-1 {
    position: absolute;
    top: 10px;
    left: 14px;
    right: 14px;
    height: 36px;
    border-radius: 22px 22px 0 0;
    background: rgba(255, 255, 255, 0.15);
    border: 1px solid rgba(255, 255, 255, 0.18);
}
.glass-front {
    position: relative;
    z-index: 2;
    background: linear-gradient(135deg, rgba(255, 255, 255, 0.24) 0%, rgba(255, 255, 255, 0.11) 100%);
    backdrop-filter: blur(22px);
    -webkit-backdrop-filter: blur(22px);
    border: 1px solid rgba(255, 255, 255, 0.28);
    border-radius: 24px;
    padding: 1.35rem 1.65rem 1.45rem 1.65rem;
    box-shadow: 0 20px 44px rgba(4, 26, 32, 0.22);
    color: #FFFFFF;
}
.glass-card-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 0.82rem;
    color: rgba(255, 255, 255, 0.86);
    margin-bottom: 1.05rem;
    letter-spacing: 0.03em;
}
.glass-brand-stamp {
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-weight: 800;
    font-style: italic;
    font-size: 0.95rem;
    letter-spacing: 0.06em;
    color: rgba(255, 255, 255, 0.92);
}
.glass-big-val {
    text-align: center;
    font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
    font-size: 2.85rem;
    font-weight: 700;
    letter-spacing: -0.03em;
    font-variant-numeric: tabular-nums;
    line-height: 1.08;
    color: #FFFFFF;
}
.glass-big-dec {
    font-size: 2.1rem;
    font-weight: 500;
    color: rgba(255, 255, 255, 0.65);
}
.glass-pill-delta {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    background: rgba(255, 255, 255, 0.19);
    border: 1px solid rgba(255, 255, 255, 0.2);
    border-radius: 999px;
    padding: 0.28rem 0.82rem;
    font-size: 0.78rem;
    font-weight: 500;
    color: #FFFFFF;
    margin-top: 0.72rem;
}

/* Sub-page compact dark header */
.subpage-header {
    padding: 0.35rem 0 1.25rem 0;
}
.subpage-title,
[data-testid="stMarkdownContainer"] h1.subpage-title {
    font-family: 'Plus Jakarta Sans', 'Inter', sans-serif !important;
    font-size: 2.1rem !important;
    font-weight: 700 !important;
    color: #FFFFFF !important;
    letter-spacing: -0.025em !important;
    margin: 0 0 0.35rem 0 !important;
    padding: 0 !important;
}
.subpage-desc {
    font-size: 0.92rem;
    color: rgba(255, 255, 255, 0.80);
    margin: 0;
}

/* ---------------- Floating White Sculptural Bento Cards (26px Radius) ---------------- */
div[data-testid="stVerticalBlock"]:has(> div.element-container .white-card-anchor) {
    background-color: #FFFFFF !important;
    border: 1px solid rgba(15, 23, 42, 0.055) !important;
    border-radius: 26px !important;
    box-shadow: 0 10px 34px rgba(6, 30, 36, 0.065) !important;
    padding: 1.45rem 1.55rem 1.35rem 1.55rem !important;
    margin-bottom: 1.05rem !important;
}

.nix-card {
    background: #FFFFFF;
    border: 1px solid rgba(15, 23, 42, 0.055);
    border-radius: 26px;
    padding: 1.45rem 1.55rem;
    box-shadow: 0 10px 34px rgba(6, 30, 36, 0.065);
    margin-bottom: 1.05rem;
}

/* Nixtio 2x2 Utility Metric Tiles */
.nix-tile {
    background: #FFFFFF;
    border: 1px solid rgba(15, 23, 42, 0.055);
    border-radius: 24px;
    padding: 1.35rem 1.4rem;
    box-shadow: 0 10px 30px rgba(6, 30, 36, 0.06);
    min-height: 176px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    margin-bottom: 0.95rem;
    transition: transform 0.18s ease, box-shadow 0.18s ease;
}
.nix-tile:hover {
    transform: translateY(-2px);
    box-shadow: 0 14px 36px rgba(6, 30, 36, 0.09);
}
.nix-tile-top {
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 0.5rem;
}
.nix-tile-title {
    font-size: 0.96rem;
    font-weight: 500;
    color: #1E293B;
    line-height: 1.3;
}
.nix-tile-icon {
    color: #64748B;
    opacity: 0.85;
}
.split-num {
    font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
    font-size: 2.08rem;
    font-weight: 700;
    letter-spacing: -0.03em;
    font-variant-numeric: tabular-nums;
    color: #0B1418;
    line-height: 1.1;
}
.split-dec {
    font-size: 1.38rem;
    font-weight: 500;
    color: #94A3B8;
}
.nix-trend {
    font-size: 0.78rem;
    font-weight: 500;
    margin-top: 0.42rem;
    display: flex;
    align-items: center;
    gap: 0.28rem;
}
.trend-warn { color: #D9534F; }
.trend-good { color: #0D9488; }
.trend-muted { color: #8492A6; font-weight: 400; }

/* Card Headings & Action Rows */
.card-kicker {
    font-size: 0.96rem;
    font-weight: 600;
    color: #0B1418;
    margin-bottom: 0.18rem;
}
.card-sub {
    font-size: 0.8rem;
    color: #8492A6;
    margin-bottom: 0.65rem;
}
.tx-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.8rem;
    padding: 0.82rem 0.25rem;
    border-bottom: 1px solid #F1F5F4;
}
.tx-row:last-child { border-bottom: none; }
.tx-left {
    display: flex;
    align-items: center;
    gap: 0.8rem;
    min-width: 0;
}
.app-avatar {
    width: 40px;
    height: 40px;
    border-radius: 13px;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-weight: 800;
    font-size: 0.88rem;
    flex-shrink: 0;
}
.tx-name {
    font-size: 0.9rem;
    font-weight: 600;
    color: #0B1418;
}
.tx-meta {
    font-size: 0.76rem;
    color: #8492A6;
}
.status-pill {
    font-size: 0.73rem;
    font-weight: 600;
    padding: 0.22rem 0.68rem;
    border-radius: 999px;
    white-space: nowrap;
}
.tx-val {
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: 0.92rem;
    font-weight: 700;
    font-variant-numeric: tabular-nums;
    text-align: right;
    min-width: 82px;
}

/* Detox Performance Vertical Capsule Columns (Nixtio Investment Performance Adaptation) */
.capsule-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 0.75rem;
    margin-top: 1.15rem;
    align-items: end;
    height: 184px;
}
.capsule-col {
    height: 100%;
    border-radius: 16px;
    background: linear-gradient(180deg, #F6FAF9 0%, #EDF5F3 100%);
    padding: 0.65rem 0.4rem;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    align-items: center;
    position: relative;
}
.capsule-col.active {
    background: linear-gradient(180deg, #D5EFEA 0%, #F0F9F7 100%);
    border: 1px solid #A7DDD3;
}
.capsule-val {
    font-size: 0.75rem;
    font-weight: 700;
    color: #0F172A;
    font-variant-numeric: tabular-nums;
}
.capsule-black-pill {
    background: #0B1418;
    color: #FFFFFF;
    font-size: 0.73rem;
    font-weight: 700;
    padding: 0.28rem 0.65rem;
    border-radius: 999px;
    box-shadow: 0 6px 14px rgba(11, 20, 24, 0.22);
    white-space: nowrap;
}
.capsule-bar-base {
    width: 64%;
    height: 3px;
    border-radius: 99px;
    background: #0B1418;
}
.capsule-lbl {
    font-size: 0.72rem;
    color: #64748B;
    font-weight: 500;
    text-align: center;
}

/* Detox 7-Day Timeline Step Cards */
.day-card {
    background: #FAFDFC;
    border: 1px solid #E2ECEA;
    border-left: 4px solid #0E5A63;
    border-radius: 16px;
    padding: 1rem 1.2rem;
    margin-bottom: 0.75rem;
}
.day-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 0.5rem;
    margin-bottom: 0.3rem;
}
.day-pill {
    font-size: 0.72rem;
    font-weight: 700;
    color: #0E5A63;
    background: #E2F3F0;
    padding: 0.2rem 0.65rem;
    border-radius: 999px;
    white-space: nowrap;
    flex-shrink: 0;
}
.day-title {
    font-size: 0.94rem;
    font-weight: 700;
    color: #0B1418;
}
.day-task {
    font-size: 0.84rem;
    color: #475569;
    line-height: 1.5;
}
.day-impact {
    font-size: 0.76rem;
    font-weight: 600;
    color: #0D9488;
    margin-top: 0.38rem;
}

/* Clean Borderless Tables (for Science & XGBoost tab) */
.clean-table {
    width: 100%;
    border-collapse: collapse;
    border: none !important;
}
.clean-table th, .clean-table td {
    border: none !important;
    padding: 0.68rem 0.45rem;
    font-size: 0.84rem;
}
.clean-table th {
    text-align: left;
    color: #8492A6;
    font-weight: 600;
    font-size: 0.75rem;
    border-bottom: 1px solid #EBF1F0 !important;
}
.clean-table td {
    color: #334155;
    border-bottom: 1px solid #F3F7F6 !important;
}
.clean-table th.num, .clean-table td.num {
    text-align: right;
    font-variant-numeric: tabular-nums;
}
.clean-table tr.xgb-hl td { background: #F1FAF8; }
.clean-table tr:last-child td { border-bottom: none !important; }
.model-tag {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    padding: 0.24rem 0.65rem;
    border-radius: 999px;
    border: 1px solid #DDE7E5;
    background: #FFFFFF;
    font-weight: 600;
    font-size: 0.8rem;
    color: #0B1418;
}
.model-tag-xgb {
    background: #0B1418;
    color: #FFFFFF;
    border-color: #0B1418;
}

/* Segmented control styling */
div[data-testid="stSegmentedControl"] {
    background: #F1F5F4;
    border-radius: 999px;
    padding: 2px;
}

/* Viral Life-Impact Shock Card */
.shock-box {
    background: linear-gradient(135deg, #06252D 0%, #0F4F56 100%);
    color: #FFFFFF;
    border-radius: 22px;
    padding: 1.4rem 1.55rem;
    margin-bottom: 1rem;
}
.shock-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 0.75rem;
    margin-top: 1rem;
}
.shock-stat {
    background: rgba(255, 255, 255, 0.11);
    border: 1px solid rgba(255, 255, 255, 0.16);
    border-radius: 14px;
    padding: 0.8rem 0.85rem;
    text-align: center;
}
.shock-num {
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: 1.42rem;
    font-weight: 800;
    color: #FFFFFF;
}
.shock-lbl {
    font-size: 0.73rem;
    color: rgba(255, 255, 255, 0.78);
    margin-top: 0.2rem;
}

.page-footer {
    margin-top: 2rem;
    padding-top: 1rem;
    border-top: 1px solid #E2EAE8;
    display: flex;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 0.5rem;
    font-size: 0.77rem;
    color: #7D8E8C;
}
</style>
"""


def render_html(markup: str) -> None:
    cleaned = "\n".join(line.strip() for line in markup.splitlines() if line.strip())
    st.markdown(cleaned, unsafe_allow_html=True)


def fmt_tr(value: float, decimals: int = 1) -> str:
    return f"{value:,.{decimals}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def split_number_tr(value: float, decimals: int = 1) -> tuple[str, str]:
    s = fmt_tr(value, decimals)
    if "," in s:
        whole, frac = s.split(",", 1)
        return whole, f",{frac}"
    return s, ""


def white_card():
    box = st.container()
    with box:
        render_html('<span class="white-card-anchor"></span>')
    return box


# ---------------------------------------------------------------------------
# Crisp Minimal SVG Icons (Nixtio Line Icon Aesthetic)
# ---------------------------------------------------------------------------
BRAND_PRISM_SVG = """
<svg width="26" height="26" viewBox="0 0 28 28" fill="none" xmlns="http://www.w3.org/2000/svg">
  <path d="M14 2L25 23.5H18.8L14 13.8L9.2 23.5H3L14 2Z" fill="#FFFFFF"/>
  <circle cx="14" cy="21.5" r="2.7" fill="#5EEAD4"/>
</svg>
"""

ICONS = {
    "clock": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><polyline points="12 6 12 12 16 14"/></svg>',
    "zap": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"/></svg>',
    "moon": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"/></svg>',
    "leaf": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M11 20A7 7 0 0 1 9.8 6.1C15.5 5 17 4.48 19 2c1 2 2 4.18 2 8 0 5.5-4.78 10-10 10Z"/><path d="M2 21c0-3 1.85-5.36 5.08-6C9.5 14.52 12 13 13 12"/></svg>',
    "bell": '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="M18 8A6 6 0 0 0 6 8c0 7-3 9-3 9h18s-3-2-3-9"/><path d="M13.73 21a2 2 0 0 1-3.46 0"/></svg>',
    "code": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="16 18 22 12 16 6"/><polyline points="8 6 2 12 8 18"/></svg>',
}

APP_STYLE: dict[str, tuple[str, str, str]] = {
    "Instagram": ("IG", "#FDF2F8", "#DB2777"),
    "TikTok": ("TT", "#F1F5F9", "#0F172A"),
    "YouTube": ("YT", "#FEF2F2", "#DC2626"),
    "Snapchat": ("SC", "#FEFCE8", "#CA8A04"),
    "Discord": ("DC", "#EEF2FF", "#4F46E5"),
    "Twitter": ("X", "#F0F9FF", "#0284C7"),
    "Reddit": ("RD", "#FFF7ED", "#EA580C"),
    "Facebook": ("FB", "#EFF6FF", "#2563EB"),
    "Pinterest": ("PN", "#FEF2F2", "#B91C1C"),
}

GENDER_LABELS_TR = {"Female": "Kadın", "Male": "Erkek", "Other / Non-binary": "Diğer"}
GENDER_TR_TO_EN = {v: k for k, v in GENDER_LABELS_TR.items()}
OCC_LABELS_TR = {
    "University Student": "Üniversite Öğrencisi",
    "Salaried Worker": "Maaşlı Çalışan",
    "School Student": "Lise / Okul Öğrencisi",
    "Retired": "Emekli",
}
OCC_TR_TO_EN = {v: k for k, v in OCC_LABELS_TR.items()}
REL_LABELS_TR = {
    "Single": "Bekar",
    "In a relationship": "İlişkisi Var",
    "Married": "Evli",
    "Divorced": "Boşanmış",
}
REL_TR_TO_EN = {v: k for k, v in REL_LABELS_TR.items()}


@st.cache_resource(show_spinner=False)
def load_engine() -> DigitalFatigueEngine:
    return DigitalFatigueEngine()


# ---------------------------------------------------------------------------
# Shared Session State (Syncs Screen Time, Habits & Live XGBoost Across All Pages)
# ---------------------------------------------------------------------------
def init_session_state() -> None:
    if "active_page" not in st.session_state:
        st.session_state["active_page"] = "panel"
    if "screen_time" not in st.session_state:
        st.session_state["screen_time"] = ScreenTimeProfile()
    if "demographics" not in st.session_state:
        st.session_state["demographics"] = {
            "age": 22,
            "gender": "Female",
            "relationship_status": "Single",
            "occupation_status": "University Student",
        }
    if "habit_overrides" not in st.session_state:
        st.session_state["habit_overrides"] = estimate_habits_from_screen_time(st.session_state["screen_time"])
    if "engine_mode" not in st.session_state:
        st.session_state["engine_mode"] = "xgboost"


def get_current_prediction(engine: DigitalFatigueEngine) -> tuple[ScreenTimeProfile, UserProfileInput, dict[str, Any], dict[str, Any]]:
    st_prof: ScreenTimeProfile = st.session_state["screen_time"]
    demo = st.session_state["demographics"]
    user_input = screen_time_to_user_profile(
        st_prof,
        age=demo["age"],
        gender=demo["gender"],
        relationship_status=demo["relationship_status"],
        occupation_status=demo["occupation_status"],
        habit_overrides=st.session_state["habit_overrides"],
    )
    pred = engine.predict(user_input, engine_mode=st.session_state["engine_mode"])
    impact = compute_life_impact_metrics(st_prof, pred)
    return st_prof, user_input, pred, impact


# ---------------------------------------------------------------------------
# Top Floating Glass Navbar (Nixtio Header Style)
# ---------------------------------------------------------------------------
def render_navbar() -> str:
    active = st.session_state["active_page"]
    with st.container():
        render_html('<span class="topbar-anchor"></span>')
        c_logo, c_nav, c_right = st.columns([1.45, 3.9, 1.15], vertical_alignment="center")

        with c_logo:
            render_html(
                f"""
                <div class="brand-mark-wrap">
                    {BRAND_PRISM_SVG}
                    <span class="brand-word">DijitalDenge</span>
                </div>
                """
            )

        with c_nav:
            cols = st.columns(len(NAV_PAGES))
            for col, (label, key) in zip(cols, NAV_PAGES):
                btype = "primary" if active == key else "tertiary"
                if col.button(label, key=f"nav_{key}", type=btype, use_container_width=True):
                    st.session_state["active_page"] = key
                    st.rerun()

        with c_right:
            render_html(
                f"""
                <div class="topbar-actions">
                    <a class="glass-circle-btn" href="{GITHUB_REPO_URL}" target="_blank" title="GitHub Kaynak Kodu">{ICONS['code']}</a>
                    <a class="dark-circle-badge" href="{GITHUB_REPO_URL}" target="_blank" title="XGBoost Engine">XG</a>
                </div>
                """
            )

    return st.session_state["active_page"]


# ---------------------------------------------------------------------------
# Signature Nixtio Charts (Vertical Fine-Line Spectrum + Jet-Black Callout Pill)
# ---------------------------------------------------------------------------
def build_nixtio_spectrum_chart(st_prof: ScreenTimeProfile, engine: DigitalFatigueEngine, mode: str) -> go.Figure:
    """Nixtio-style vertical fine-line spectrum chart with highlighted peak window & black callout."""
    if mode == "24 Saat":
        spec = build_daily_rhythm_spectrum(st_prof)
        x_vals = spec["labels"]
        y_vals = spec["values"]
        h_start, h_end = spec["highlight_range"]
        peak_idx = spec["peak_idx"]
        colors = ["#0B1418" if h_start <= i <= h_end else "#DDE5E4" for i in range(len(y_vals))]
        tick_idx = [0, 8, 16, 24, 32, 40, 46]
        tick_vals = [x_vals[i] for i in tick_idx]
        tick_text = ["00:00", "04:00", "08:00", "12:00", "16:00", "20:00", "23:00"]
        callout_title = f"<b>{spec['peak_label']} Zirve</b>"
        callout_sub = f"Yük: {fmt_tr(spec['peak_value'], 0)}/100 · Gece Akışı"
        y_max = max(max(y_vals) * 1.38, 95)
        bar_w = 0.44
    else:
        cohorts = engine.eda_summary.get("cohort_breakdowns", {}).get("by_usage_band", [])
        x_vals = [r["label_tr"] for r in cohorts]
        y_vals = [r["high_risk_pct"] for r in cohorts]
        peak_idx = int(np.argmax(y_vals)) if y_vals else 0
        colors = ["#0B1418" if i == peak_idx else "#D7E3E1" for i in range(len(y_vals))]
        tick_vals = x_vals
        tick_text = x_vals
        peak_row = cohorts[peak_idx]
        callout_title = f"<b>%{fmt_tr(peak_row['high_risk_pct'], 1)} Risk</b>"
        callout_sub = f"{peak_row['label_tr']} · Skor {fmt_tr(peak_row['mean_fatigue'], 2)}/5"
        y_max = 98
        bar_w = 0.36

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=x_vals,
            y=y_vals,
            marker=dict(color=colors, line=dict(width=0)),
            width=bar_w,
            hovertemplate="<b>%{x}</b><br>Değer: %{y:.1f}<extra></extra>",
        )
    )
    # Peak marker dot (exact Nixtio dark dot with crisp white ring)
    fig.add_trace(
        go.Scatter(
            x=[x_vals[peak_idx]],
            y=[y_vals[peak_idx]],
            mode="markers",
            marker=dict(color="#0B1418", size=10, line=dict(color="#FFFFFF", width=2.5)),
            hoverinfo="skip",
            showlegend=False,
        )
    )
    # Sleek jet-black callout pill floating over the peak
    fig.add_annotation(
        x=x_vals[peak_idx],
        y=y_vals[peak_idx] + (y_max * 0.12),
        text=f" {callout_title} <br><span style='font-size:10px;color:#CBD5E1'> {callout_sub} </span>",
        showarrow=True,
        arrowhead=0,
        arrowwidth=1.5,
        arrowcolor="#0B1418",
        ax=0 if mode == "24 Saat" and peak_idx < 38 else -58,
        ay=-32,
        bgcolor="#0B1418",
        bordercolor="#0B1418",
        borderpad=11,
        font=dict(color="#FFFFFF", size=12, family="Plus Jakarta Sans, Inter, sans-serif"),
    )

    fig.update_layout(
        height=242,
        margin=dict(l=4, r=10, t=22, b=18),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(family="Inter, sans-serif", size=11, color="#8492A6"),
        xaxis=dict(
            showgrid=False,
            zeroline=False,
            tickmode="array",
            tickvals=tick_vals,
            ticktext=tick_text,
            tickfont=dict(size=10.5, color="#8492A6"),
        ),
        yaxis=dict(
            range=[0, y_max],
            gridcolor="#F1F5F4",
            zeroline=False,
            nticks=4,
            tickfont=dict(size=10.5, color="#94A3B8"),
        ),
        showlegend=False,
        bargap=0.2,
    )
    return fig


def build_user_shap_chart(top_factors: list[dict[str, Any]]) -> go.Figure:
    items = list(reversed(top_factors[:8]))
    labels = [f["label_tr"] for f in items]
    vals = [f["shap_value"] for f in items]
    colors = ["#E05A47" if v > 0 else "#0D9488" for v in vals]
    texts = [f"{v:+.3f}" for v in vals]
    max_abs = max((abs(v) for v in vals), default=0.5)
    pad = max(max_abs * 1.35, 0.3)

    fig = go.Figure(
        go.Bar(
            y=labels,
            x=vals,
            orientation="h",
            marker=dict(color=colors),
            text=texts,
            textposition="outside",
            textfont=dict(size=11, color="#334155"),
            width=0.56,
            hovertemplate="<b>%{y}</b><br>TreeSHAP (log-odds): <b>%{x:+.4f}</b><extra></extra>",
        )
    )
    fig.add_vline(x=0, line_color="#CBD5E1", line_width=1.4)
    fig.update_layout(
        height=295,
        margin=dict(l=8, r=36, t=10, b=28),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(family="Inter, sans-serif", size=11.5, color="#334155"),
        xaxis=dict(
            range=[-pad, pad],
            gridcolor="#F1F5F4",
            zeroline=False,
            title=dict(text="← Yorgunluğu Azaltan (Yeşil)  |  Yorgunluğu Artıran (Mercan) →", font=dict(size=10.5, color="#64748B")),
        ),
        yaxis=dict(showgrid=False),
    )
    return fig


def build_benchmark_chart(user_habits: dict[str, float], balanced_habits: dict[str, float]) -> go.Figure:
    keys = [
        ("purposeless_use", "Amaçsız Gezinme"),
        ("distracted_while_busy", "Meşgulken Dikkat Dağılması"),
        ("restless_without_sm", "Kullanmayınca Huzursuzluk"),
        ("social_comparison_freq", "Sosyal Kıyaslama"),
        ("validation_seeking", "Onay Arayışı"),
    ]
    labels = [lbl for _, lbl in keys][::-1]
    u_vals = [user_habits[k] for k, _ in keys][::-1]
    b_vals = [balanced_habits[k] for k, _ in keys][::-1]

    fig = go.Figure()
    for lbl, b_val, u_val in zip(labels, b_vals, u_vals):
        fig.add_trace(
            go.Scatter(
                x=[b_val, u_val],
                y=[lbl, lbl],
                mode="lines",
                line=dict(color="#E05A47" if u_val > b_val + 0.65 else "#CBD5E1", width=2.8),
                showlegend=False,
                hoverinfo="skip",
            )
        )
    fig.add_trace(
        go.Scatter(
            x=b_vals,
            y=labels,
            mode="markers",
            name="Dengeli Grup Ortalaması",
            marker=dict(color="#0D9488", size=11, line=dict(color="#FFFFFF", width=2)),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=u_vals,
            y=labels,
            mode="markers",
            name="Sizin Profiliniz",
            marker=dict(color="#0B1418", size=12, line=dict(color="#FFFFFF", width=2)),
        )
    )
    fig.update_layout(
        height=260,
        margin=dict(l=8, r=16, t=12, b=24),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(family="Inter, sans-serif", size=11.5, color="#334155"),
        xaxis=dict(range=[0.7, 5.3], tickvals=[1, 2, 3, 4, 5], gridcolor="#F1F5F4", title="Likert (1: Hiç — 5: Her Zaman)"),
        yaxis=dict(showgrid=False),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    )
    return fig


def build_interactive_roc(model_metrics: dict[str, Any], curve_type: str = "roc") -> go.Figure:
    models = model_metrics["classification"]["models"]
    curves = model_metrics["classification"]["roc_curves" if curve_type == "roc" else "pr_curves"]
    palette = {
        "XGBoost": "#0B1418",
        "SVM (RBF/Linear)": "#0D9488",
        "Logistic Regression": "#D97706",
        "Random Forest": "#2563EB",
        "Gradient Boosting": "#E05A47",
        "MLP Neural Net": "#7C3AED",
        "Decision Tree": "#94A3B8",
    }
    fig = go.Figure()
    for name in sorted(models.keys(), key=lambda k: (k != "XGBoost", -models[k]["test_roc_auc"])):
        c = curves[name]
        is_xgb = name == "XGBoost"
        x, y = (c["fpr"], c["tpr"]) if curve_type == "roc" else (c["recall"], c["precision"])
        tag = f"AUC={models[name]['test_roc_auc']:.3f}" if curve_type == "roc" else f"AP={models[name]['test_pr_auc']:.3f}"
        fig.add_trace(
            go.Scatter(
                x=x,
                y=y,
                mode="lines",
                name=f"{name} ({tag})",
                line=dict(color=palette.get(name, "#64748B"), width=3.4 if is_xgb else 1.8),
                opacity=1.0 if is_xgb else 0.78,
            )
        )
    if curve_type == "roc":
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Rastgele", line=dict(color="#CBD5E1", dash="dash")))
    fig.update_layout(
        height=330,
        margin=dict(l=8, r=12, t=12, b=34),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(family="Inter, sans-serif", size=11.5, color="#334155"),
        xaxis=dict(title="False Positive Rate" if curve_type == "roc" else "Recall", gridcolor="#F1F5F4"),
        yaxis=dict(title="True Positive Rate" if curve_type == "roc" else "Precision", gridcolor="#F1F5F4"),
        legend=dict(font=dict(size=10.5), bgcolor="rgba(255,255,255,0.9)"),
    )
    return fig


# ---------------------------------------------------------------------------
# PAGE 1: PANEL (Nixtio-Inspired Executive Personal Wellness Hub)
# ---------------------------------------------------------------------------
def page_panel(engine: DigitalFatigueEngine) -> None:
    st_prof, _, pred, impact = get_current_prediction(engine)

    bat_whole, bat_dec = split_number_tr(impact["digital_battery_score"], 1)
    top_act_drop = pred["recommended_actions"][0]["proba_drop_pct"] if pred["recommended_actions"] else 0.0

    # --- HERO SECTION (Left Greeting + 2 Crisp White Pill Buttons | Right Stacked Glass Card) ---
    with st.container():
        render_html('<span class="hero-zone-anchor"></span>')
        h_left, h_right = st.columns([1.28, 1.0], gap="large", vertical_alignment="center")

        with h_left:
            render_html(
                """
                <p class="hero-subline">Ekran süreni bağla, zihinsel pilini ve günlük odak kaybını tek yerden yönet</p>
                <h1 class="hero-greeting">Hoş Geldin, Odak Zamanı!</h1>
                """
            )
            b1, b2, _ = st.columns([1.05, 1.05, 0.7], gap="small")
            if b1.button("⏱  Ekran Süreni Bağla", key="hero_btn_st", use_container_width=True):
                st.session_state["active_page"] = "screentime"
                st.rerun()
            if b2.button("⚡  30 Sn Risk Testi", key="hero_btn_test", use_container_width=True):
                st.session_state["active_page"] = "analyzer"
                st.rerun()

        with h_right:
            pill_txt = (
                f"↗ +{fmt_tr(top_act_drop, 1)} puan odak kazanılabilir"
                if top_act_drop > 0
                else "✓ Dengeli dijital ritim korunuyor"
            )
            render_html(
                f"""
                <div class="glass-stack">
                    <div class="glass-layer-2"></div>
                    <div class="glass-layer-1"></div>
                    <div class="glass-front">
                        <div class="glass-card-top">
                            <span>•••• XGBOOST &nbsp;&nbsp; {impact['daily_hours_int']}s {impact['daily_minutes_rem']:02d}dk/gün</span>
                            <span class="glass-brand-stamp">ODAK PİLİ</span>
                        </div>
                        <div class="glass-big-val">
                            %{bat_whole}<span class="glass-big-dec">{bat_dec}</span>
                        </div>
                        <div style="text-align:center;">
                            <span class="glass-pill-delta">{pill_txt}</span>
                        </div>
                    </div>
                </div>
                """
            )

    # --- ROW 1: Spectrum Overview Card (Left) + 2x2 Life-Impact Tiles (Right) ---
    r1_left, r1_right = st.columns([1.22, 1.0], gap="medium")

    with r1_left:
        with white_card():
            c_top_l, c_top_r = st.columns([1.15, 1.0], vertical_alignment="top")
            with c_top_l:
                render_html(
                    f"""
                    <div class="card-kicker" style="color:#64748B; font-weight:500;">Günlük Ekran &amp; Yorgunluk Ritmi</div>
                    <div class="split-num" style="margin-top:0.15rem;">
                        {impact['daily_hours_int']}s {impact['daily_minutes_rem']:02d}<span class="split-dec"> dk/gün</span>
                    </div>
                    """
                )
            with c_top_r:
                spec_mode = st.segmented_control(
                    "Mod",
                    options=["24 Saat", "Süre Etkisi"],
                    default="24 Saat",
                    label_visibility="collapsed",
                    key="panel_spec_mode",
                ) or "24 Saat"

            st.plotly_chart(
                build_nixtio_spectrum_chart(st_prof, engine, spec_mode),
                use_container_width=True,
                config={"displayModeBar": False},
            )
            render_html(
                f"""
                <div style="display:flex; justify-content:space-between; align-items:center; font-size:0.78rem; color:#64748B; padding-top:0.2rem;">
                    <span>Aktif XGBoost Riski: <strong style="color:{pred['risk_band']['color']};">%{fmt_tr(pred['risk_probability_pct'], 1)} ({pred['risk_band']['label']})</strong></span>
                    <span>Persona: <strong style="color:#0B1418;">{pred['persona']['short_name']}</strong></span>
                </div>
                """
            )

    with r1_right:
        t1, t2 = st.columns(2, gap="medium")
        ann_w, ann_d = split_number_tr(impact["annual_full_days"], 1)
        slp_w, slp_d = split_number_tr(impact["estimated_sleep_strain"], 1)
        rec_w, rec_d = split_number_tr(impact["reclaimable_hours_day"], 1)

        with t1:
            render_html(
                f"""
                <div class="nix-tile">
                    <div class="nix-tile-top">
                        <div class="nix-tile-title">Yıllık Ekran<br/>Ömrü</div>
                        <span class="nix-tile-icon">{ICONS['clock']}</span>
                    </div>
                    <div>
                        <div class="split-num">{ann_w}<span class="split-dec">{ann_d} gün</span></div>
                        <div class="nix-trend trend-warn">↗ 10 yılda {fmt_tr(impact['ten_year_years'], 1)} tam yıl</div>
                    </div>
                </div>
                """
            )
        with t2:
            render_html(
                f"""
                <div class="nix-tile">
                    <div class="nix-tile-top">
                        <div class="nix-tile-title">Odak Bölünme<br/>Maliyeti</div>
                        <span class="nix-tile-icon">{ICONS['zap']}</span>
                    </div>
                    <div>
                        <div class="split-num">+{impact['focus_tax_min_day']}<span class="split-dec"> dk/gün</span></div>
                        <div class="nix-trend trend-warn">↗ {st_prof.daily_pickups} telefon açma · dikkat vergisi</div>
                    </div>
                </div>
                """
            )

        t3, t4 = st.columns(2, gap="medium")
        with t3:
            render_html(
                f"""
                <div class="nix-tile">
                    <div class="nix-tile-top">
                        <div class="nix-tile-title">Uyku Zorlanma<br/>Tahmini</div>
                        <span class="nix-tile-icon">{ICONS['moon']}</span>
                    </div>
                    <div>
                        <div class="split-num">{slp_w}<span class="split-dec">{slp_d} / 5</span></div>
                        <div class="nix-trend trend-warn">↗ Gece {st_prof.late_night_minutes} dk akış etkisi</div>
                    </div>
                </div>
                """
            )
        with t4:
            render_html(
                f"""
                <div class="nix-tile">
                    <div class="nix-tile-top">
                        <div class="nix-tile-title">Kurtarılabilir<br/>Özgür Süre</div>
                        <span class="nix-tile-icon">{ICONS['leaf']}</span>
                    </div>
                    <div>
                        <div class="split-num">{rec_w}<span class="split-dec">{rec_d} sa/gün</span></div>
                        <div class="nix-trend trend-good">↘ Yılda ~{impact['books_per_year']} kitap / {impact['workouts_per_year']} spor</div>
                    </div>
                </div>
                """
            )

    # --- ROW 2: App Fatigue Feed (Nixtio Recent Transactions) + Detox Gain Capsules (Nixtio Investment Performance) ---
    r2_left, r2_right = st.columns([1.22, 1.0], gap="medium")

    with r2_left:
        with white_card():
            rh_l, rh_r = st.columns([1.6, 0.7], vertical_alignment="center")
            with rh_l:
                render_html('<div class="card-kicker">Uygulama Bazlı Yorgunluk Akışı</div>')
            with rh_r:
                if st.button("Süreleri Düzenle →", key="panel_edit_st", type="tertiary", use_container_width=True):
                    st.session_state["active_page"] = "screentime"
                    st.rerun()

            plat_effects = engine.eda_summary.get("statistical_tests", {}).get("platform_effects", {})
            rows_html = []
            for app_name, mins in st_prof.top_apps[:4]:
                abbr, bg, fg = APP_STYLE.get(app_name, (app_name[:2].upper(), "#F1F5F9", "#0F172A"))
                eff = plat_effects.get(app_name, {})
                diff = float(eff.get("fatigue_diff", 0.0))
                if diff >= 0.35 or mins >= 60:
                    st_lbl, st_bg, st_fg = "Yüksek Yük", "#FEF2F2", "#DC2626"
                elif diff >= 0.15 or mins >= 30:
                    st_lbl, st_bg, st_fg = "Orta Etki", "#FFFBEB", "#D97706"
                else:
                    st_lbl, st_bg, st_fg = "Dengeli", "#ECFDF5", "#0D9488"
                share = round(mins / max(st_prof.total_daily_minutes, 1) * 100)
                rows_html.append(
                    f"""
                    <div class="tx-row">
                        <div class="tx-left">
                            <div class="app-avatar" style="background:{bg}; color:{fg};">{abbr}</div>
                            <div>
                                <div class="tx-name">{app_name}</div>
                                <div class="tx-meta">Ekran payı: %{share} · Veri etkisi: {diff:+.2f} puan</div>
                            </div>
                        </div>
                        <span class="status-pill" style="background:{st_bg}; color:{st_fg};">{st_lbl}</span>
                        <div class="tx-val" style="color:{'#DC2626' if mins >= 60 else '#0B1418'};">{mins} dk/gün</div>
                    </div>
                    """
                )
            render_html("".join(rows_html))

    with r2_right:
        with white_card():
            dh_l, dh_r = st.columns([1.55, 0.75], vertical_alignment="center")
            with dh_l:
                render_html('<div class="card-kicker">Detoks Kazanç Performansı</div>')
            with dh_r:
                if st.button("7 Günlük Plan →", key="panel_open_detox", type="tertiary", use_container_width=True):
                    st.session_state["active_page"] = "detox"
                    st.rerun()

            cur_p = pred["risk_probability_pct"]
            acts = pred["recommended_actions"]
            p_step1 = acts[0]["new_proba_pct"] if len(acts) >= 1 else max(cur_p - 8, 12)
            p_step2 = acts[1]["new_proba_pct"] if len(acts) >= 2 else max(cur_p - 15, 10)
            p_goal = max(min(p_step1, p_step2) - 11.5, 14.0)
            total_drop = max(cur_p - p_goal, 0.0)
            dw, dd = split_number_tr(total_drop, 1)

            render_html(
                f"""
                <div class="split-num" style="margin-top:0.15rem;">
                    −{dw}<span class="split-dec">{dd} puan risk</span>
                </div>
                <div class="capsule-grid">
                    <div class="capsule-col">
                        <div class="capsule-val">%{fmt_tr(cur_p, 0)}</div>
                        <div class="capsule-bar-base" style="opacity:0.28;"></div>
                        <div class="capsule-lbl">Bugün</div>
                    </div>
                    <div class="capsule-col active">
                        <div class="capsule-val">%{fmt_tr(p_step1, 0)}</div>
                        <div class="capsule-black-pill">↘ −{fmt_tr(max(cur_p - p_step1, 0), 1)}%</div>
                        <div class="capsule-lbl">Bildirim Yok</div>
                    </div>
                    <div class="capsule-col">
                        <div class="capsule-val">%{fmt_tr(p_step2, 0)}</div>
                        <div class="capsule-bar-base" style="opacity:0.45;"></div>
                        <div class="capsule-lbl">Süre Kilidi</div>
                    </div>
                    <div class="capsule-col">
                        <div class="capsule-val" style="color:#0D9488;">%{fmt_tr(p_goal, 0)}</div>
                        <div class="capsule-bar-base" style="background:#0D9488;"></div>
                        <div class="capsule-lbl">7. Gün Hedef</div>
                    </div>
                </div>
                <div style="margin-top:0.85rem; font-size:0.78rem; color:#64748B;">
                    En hızlı kazanım: <strong style="color:#0B1418;">{acts[0]['title'] if acts else 'Dengeli sınırı koruma'}</strong>
                </div>
                """
            )


# ---------------------------------------------------------------------------
# PAGE 2: EKRAN SÜRESİ (Real Practical Screen Time Connector & Life Calculator)
# ---------------------------------------------------------------------------
def page_screentime(engine: DigitalFatigueEngine) -> None:
    st_prof, _, pred, impact = get_current_prediction(engine)

    render_html(
        """
        <div class="subpage-header">
            <h1 class="subpage-title">Ekran Süreni Bağla &amp; Hayat Etkisini Gör</h1>
            <p class="subpage-desc">
                iPhone Ekran Süresi veya Android Dijital Denge verilerini gir ya da CSV/JSON aktar — XGBoost anında dijital pilini ve yılda kaç tam gününü ekranda geçirdiğini hesaplasın.
            </p>
        </div>
        """
    )

    c_left, c_right = st.columns([1.15, 1.05], gap="large")

    with c_left:
        with white_card():
            input_tab = st.segmented_control(
                "Veri giriş yöntemi",
                options=["Telefonundan Hızlı Gir", "CSV / JSON Dosyası Yükle"],
                default="Telefonundan Hızlı Gir",
                key="st_input_mode",
            ) or "Telefonundan Hızlı Gir"

            if input_tab == "Telefonundan Hızlı Gir":
                render_html('<div class="card-sub" style="margin-top:0.5rem;">iPhone: Ayarlar → Ekran Süresi · Android: Ayarlar → Dijital Denge bölümündeki günlük ortalama dakikaları girin.</div>')

                # 2-column compact daily app minutes grid
                new_mins = dict(st_prof.app_minutes)
                a1, a2 = st.columns(2, gap="small")
                primary_apps = ["Instagram", "TikTok", "YouTube", "Snapchat", "Twitter", "Discord", "Reddit", "Facebook"]
                for idx, app_name in enumerate(primary_apps):
                    target_col = a1 if idx % 2 == 0 else a2
                    new_mins[app_name] = target_col.number_input(
                        f"{app_name} (dk/gün)",
                        min_value=0,
                        max_value=480,
                        value=int(st_prof.app_minutes.get(app_name, 0)),
                        step=5,
                        key=f"st_min_{app_name}",
                    )

                render_html('<div style="height:1px;background:#EEF3F2;margin:0.75rem 0;"></div>')
                t1, t2, t3 = st.columns(3, gap="small")
                new_pickups = t1.number_input("Telefon Açma / gün", 5, 300, int(st_prof.daily_pickups), step=5)
                new_notifs = t2.number_input("Bildirim / gün", 0, 500, int(st_prof.daily_notifications), step=5)
                new_night = t3.number_input("23:00 Sonrası (dk)", 0, 240, int(st_prof.late_night_minutes), step=5)

                if st.button("✓ Ekran Süremi Uygula ve Paneli Güncelle", type="primary", use_container_width=True):
                    updated = ScreenTimeProfile(
                        app_minutes=new_mins,
                        daily_pickups=int(new_pickups),
                        daily_notifications=int(new_notifs),
                        late_night_minutes=int(new_night),
                    )
                    st.session_state["screen_time"] = updated
                    st.session_state["habit_overrides"] = estimate_habits_from_screen_time(updated)
                    st.success("Ekran süresi profiliniz XGBoost motoruna aktarıldı!")
                    st.rerun()
            else:
                render_html(
                    """
                    <div class="card-sub" style="margin-top:0.5rem;">
                        iOS Kestirmeler (Shortcuts), Android Digital Wellbeing / StayFree dışa aktarımı veya aşağıdaki örnek şablona uygun <code>.csv</code> / <code>.json</code> dosyanızı yükleyin.
                    </div>
                    """
                )
                uploaded = st.file_uploader("Ekran Süresi Dosyası Seç (.csv veya .json)", type=["csv", "json"])
                if uploaded is not None:
                    try:
                        parsed = parse_screen_time_upload(uploaded.getvalue(), uploaded.name)
                        st.session_state["screen_time"] = parsed
                        st.session_state["habit_overrides"] = estimate_habits_from_screen_time(parsed)
                        st.success(f"'{uploaded.name}' başarıyla içe aktarıldı: Günlük {parsed.total_daily_minutes} dk!")
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Dosya okunamadı: {exc}")

                st.download_button(
                    "📥 Örnek Ekran Süresi CSV Şablonunu İndir",
                    data=generate_sample_screen_time_csv(),
                    file_name="ornek_ekran_suresi.csv",
                    mime="text/csv",
                    use_container_width=True,
                )

                with st.expander("iPhone & Android'den Ekran Süresini 10 Saniyede Nasıl Alırsın?"):
                    render_html(
                        """
                        <div style="font-size:0.83rem; color:#475569; line-height:1.6;">
                            <strong>iPhone (iOS):</strong> Ayarlar → Ekran Süresi → Tüm Uygulama ve Web Sitesi Etkinliğini Gör → Günlük ortalamaları sol taraftaki kutulara yazın veya Kestirmeler ile CSV kaydedin.<br/>
                            <strong>Android:</strong> Ayarlar → Dijital Denge ve Ebeveyn Denetimleri → Gösterge Tablosu bölümünden uygulama dakikalarını ve kilit açma (pickup) sayısını girin.
                        </div>
                        """
                    )

    with c_right:
        # Curiosity / Viral "Life-Time Spent on Screen" Shock Card
        render_html(
            f"""
            <div class="shock-box">
                <div style="font-size:0.76rem; font-weight:700; letter-spacing:0.08em; color:#5EEAD4; text-transform:uppercase;">
                    HAYATINDAN NE KADAR ZAMAN GİDİYOR?
                </div>
                <div style="font-family:'Plus Jakarta Sans',sans-serif; font-size:1.55rem; font-weight:700; margin-top:0.35rem; line-height:1.25;">
                    Bu tempoyla yılda <span style="color:#5EEAD4;">{fmt_tr(impact['annual_full_days'], 1)} tam gün</span> kesintisiz sosyal medyadasın.
                </div>
                <div style="font-size:0.84rem; color:rgba(255,255,255,0.78); margin-top:0.35rem;">
                    Günde sadece <strong>{fmt_tr(impact['reclaimable_hours_day'], 1)} saat</strong> azaltarak dengeli seviyeye ({fmt_tr(impact['balanced_hours'], 1)} sa/gün) indiğinde 1 yılda kazanacağın özgür zaman:
                </div>
                <div class="shock-grid">
                    <div class="shock-stat">
                        <div class="shock-num">~{impact['books_per_year']}</div>
                        <div class="shock-lbl">Tam Kitap</div>
                    </div>
                    <div class="shock-stat">
                        <div class="shock-num">~{impact['workouts_per_year']}</div>
                        <div class="shock-lbl">Spor Antrenmanı</div>
                    </div>
                    <div class="shock-stat">
                        <div class="shock-num">{fmt_tr(impact['language_levels'], 1)} Seviye</div>
                        <div class="shock-lbl">Yabancı Dil</div>
                    </div>
                </div>
            </div>
            """
        )

        # App Share Horizontal Bar Chart
        with white_card():
            render_html(
                f"""
                <div class="card-kicker">Uygulama Süre Dağılımın ({st_prof.total_daily_minutes} dk/gün)</div>
                <div class="card-sub">XGBoost Riski: <strong style="color:{pred['risk_band']['color']};">%{fmt_tr(pred['risk_probability_pct'], 1)}</strong> · Dijital Pil: <strong>%{fmt_tr(impact['digital_battery_score'], 1)}</strong></div>
                """
            )
            top_apps = st_prof.top_apps[:6]
            if top_apps:
                names = [a[0] for a in top_apps][::-1]
                mins_v = [a[1] for a in top_apps][::-1]
                bar_cols = [
                    "#E05A47" if PLATFORM_STIMULATION_WEIGHT.get(n, 1.0) >= 1.15 else "#0E5A63"
                    for n in names
                ]
                fig_apps = go.Figure(
                    go.Bar(
                        y=names,
                        x=mins_v,
                        orientation="h",
                        marker=dict(color=bar_cols),
                        text=[f"{m} dk" for m in mins_v],
                        textposition="outside",
                        width=0.55,
                    )
                )
                fig_apps.update_layout(
                    height=240,
                    margin=dict(l=8, r=42, t=6, b=14),
                    paper_bgcolor="#FFFFFF",
                    plot_bgcolor="#FFFFFF",
                    xaxis=dict(showgrid=True, gridcolor="#F1F5F4", range=[0, max(mins_v) * 1.25], title="Günlük Dakika"),
                    yaxis=dict(showgrid=False),
                )
                st.plotly_chart(fig_apps, use_container_width=True, config={"displayModeBar": False})


# ---------------------------------------------------------------------------
# PAGE 3: RİSK & TEST (30-Second Personal Check + Live XGBoost TreeSHAP + What-If)
# ---------------------------------------------------------------------------
def page_analyzer(engine: DigitalFatigueEngine) -> None:
    st_prof, _, pred, impact = get_current_prediction(engine)

    render_html(
        """
        <div class="subpage-header">
            <h1 class="subpage-title">30 Saniyelik Kişisel Risk Testi &amp; TreeSHAP</h1>
            <p class="subpage-desc">
                Ekran sürenle senkronize çalışan alışkanlık testini ince ayarla; XGBoost'un seni en çok hangi alışkanlıktan dolayı yorgun gördüğünü canlı izle.
            </p>
        </div>
        """
    )

    col_form, col_rep = st.columns([1.0, 1.55], gap="large")

    with col_form:
        with white_card():
            render_html('<div class="card-kicker">Alışkanlıklarını İnce Ayarla</div><div class="card-sub">Değişiklikler anında XGBoost + TreeSHAP sonuçlarına yansır</div>')

            eng_choice = st.segmented_control(
                "Tahmin motoru",
                options=["XGBoost (Önerilen)", "SVM (CV Şampiyonu)"],
                default="XGBoost (Önerilen)" if st.session_state["engine_mode"] == "xgboost" else "SVM (CV Şampiyonu)",
                key="ana_engine_mode",
            ) or "XGBoost (Önerilen)"
            st.session_state["engine_mode"] = "xgboost" if "XGBoost" in eng_choice else "champion"

            demo = st.session_state["demographics"]
            c1, c2 = st.columns(2)
            age = c1.number_input("Yaş", 13, 75, int(demo["age"]), step=1, key="ana_age")
            gender_tr = c2.selectbox(
                "Cinsiyet",
                list(GENDER_LABELS_TR.values()),
                index=list(GENDER_LABELS_TR.values()).index(GENDER_LABELS_TR.get(demo["gender"], "Kadın")),
                key="ana_gender",
            )
            occ_tr = st.selectbox(
                "Meslek / Öğrenim",
                list(OCC_LABELS_TR.values()),
                index=list(OCC_LABELS_TR.values()).index(OCC_LABELS_TR.get(demo["occupation_status"], "Üniversite Öğrencisi")),
                key="ana_occ",
            )
            rel_tr = st.selectbox(
                "İlişki Durumu",
                list(REL_LABELS_TR.values()),
                index=list(REL_LABELS_TR.values()).index(REL_LABELS_TR.get(demo["relationship_status"], "Bekar")),
                key="ana_rel",
            )

            h = st.session_state["habit_overrides"]
            render_html('<div style="height:1px;background:#EEF3F2;margin:0.7rem 0;"></div>')
            purposeless = st.slider("Amaçsız gezinme (1–5)", 1, 5, int(h["purposeless_use"]), key="ana_purp")
            distracted = st.slider("Meşgulken dikkat dağılması (1–5)", 1, 5, int(h["distracted_while_busy"]), key="ana_dist")
            restless = st.slider("Kullanmayınca huzursuzluk (1–5)", 1, 5, int(h["restless_without_sm"]), key="ana_rest")
            comp_freq = st.slider("Başkalarıyla kendini kıyaslama (1–5)", 1, 5, int(h["social_comparison_freq"]), key="ana_compf")
            comp_feel = st.slider("Kıyaslama duygusu (1: Olumsuz — 5: Olumlu)", 1, 5, int(h["social_comparison_feeling"]), key="ana_compfeel")
            validation = st.slider("Beğeni / onay arayışı (1–5)", 1, 5, int(h["validation_seeking"]), key="ana_val")

            st.session_state["demographics"] = {
                "age": int(age),
                "gender": GENDER_TR_TO_EN[gender_tr],
                "occupation_status": OCC_TR_TO_EN[occ_tr],
                "relationship_status": REL_TR_TO_EN[rel_tr],
            }
            st.session_state["habit_overrides"] = {
                "purposeless_use": purposeless,
                "distracted_while_busy": distracted,
                "restless_without_sm": restless,
                "social_comparison_freq": comp_freq,
                "social_comparison_feeling": comp_feel,
                "validation_seeking": validation,
            }

    # Recompute fresh with latest slider values
    st_prof, _, pred, impact = get_current_prediction(engine)
    rb = pred["risk_band"]
    persona = pred["persona"]

    with col_rep:
        k1, k2, k3 = st.columns(3, gap="medium")
        rw, rd = split_number_tr(pred["risk_probability_pct"], 1)
        sw, sd = split_number_tr(pred["predicted_fatigue_score"], 2)
        with k1:
            render_html(
                f"""
                <div class="nix-tile" style="min-height:142px;">
                    <div class="nix-tile-title">Yüksek Risk ({pred['classifier_name']})</div>
                    <div>
                        <div class="split-num" style="color:{rb['color']};">%{rw}<span class="split-dec" style="color:{rb['color']};opacity:0.65;">{rd}</span></div>
                        <div class="nix-trend trend-muted">{rb['label']} · Eşik %50</div>
                    </div>
                </div>
                """
            )
        with k2:
            render_html(
                f"""
                <div class="nix-tile" style="min-height:142px;">
                    <div class="nix-tile-title">Yorgunluk Skoru</div>
                    <div>
                        <div class="split-num">{sw}<span class="split-dec">{sd} / 5</span></div>
                        <div class="nix-trend trend-muted">Dijital Pil: %{fmt_tr(impact['digital_battery_score'], 1)}</div>
                    </div>
                </div>
                """
            )
        with k3:
            render_html(
                f"""
                <div class="nix-tile" style="min-height:142px;">
                    <div class="nix-tile-title">Davranış Personan</div>
                    <div>
                        <div class="split-num" style="font-size:1.3rem; line-height:1.2;">{persona['short_name']}</div>
                        <div class="nix-trend trend-muted">Küme riski: %{fmt_tr(persona['external_high_fatigue_pct'], 1)}</div>
                    </div>
                </div>
                """
            )

        with white_card():
            render_html(
                """
                <div class="card-kicker">Seni En Çok Ne Yoruyor? (Canlı XGBoost TreeSHAP)</div>
                <div class="card-sub">Mercan çubuklar yorgunluk riskini artıran, yeşil çubuklar seni koruyan alışkanlıklarını gösterir.</div>
                """
            )
            st.plotly_chart(
                build_user_shap_chart(pred["shap_explanation"]["top_factors"]),
                use_container_width=True,
                config={"displayModeBar": False},
            )

        with white_card():
            render_html(
                """
                <div class="card-kicker">Dengeli Kullanıcılarla Karşılaştırman</div>
                <div class="card-sub">En düşük yorgunluğa sahip K-Means dengeli grubun ortalamasıyla arandaki fark</div>
                """
            )
            st.plotly_chart(
                build_benchmark_chart(pred["user_habits"], pred["balanced_benchmark"]),
                use_container_width=True,
                config={"displayModeBar": False},
            )


# ---------------------------------------------------------------------------
# PAGE 4: DETOKS PLANI (App Time Budget + 7-Day Plan + .ics Calendar Export)
# ---------------------------------------------------------------------------
def page_detox(engine: DigitalFatigueEngine) -> None:
    st_prof, _, pred, impact = get_current_prediction(engine)
    plan = build_seven_day_detox_plan(st_prof, pred)
    top_app_name = st_prof.top_apps[0][0] if st_prof.top_apps else "Sosyal Medya"

    render_html(
        """
        <div class="subpage-header">
            <h1 class="subpage-title">Kişisel Detoks Planın &amp; Süre Bütçesi</h1>
            <p class="subpage-desc">
                Uygulama bütçeni kısarak yeni XGBoost riskini anında test et, 7 günlük eylem planını ve telefon takvimine eklenebilir odak bloklarını indir.
            </p>
        </div>
        """
    )

    left, right = st.columns([1.05, 1.3], gap="large")

    with left:
        with white_card():
            render_html('<div class="card-kicker">Uygulama Süre Bütçesi Simülatörü</div><div class="card-sub">En çok vakit geçirdiğin uygulamalarda hedef limit belirle</div>')

            budget_mins = dict(st_prof.app_minutes)
            for app_name, cur_m in st_prof.top_apps[:4]:
                budget_mins[app_name] = st.slider(
                    f"{app_name} hedef limit (Şu an: {cur_m} dk)",
                    min_value=0,
                    max_value=max(cur_m, 60),
                    value=max(10, int(round(cur_m * 0.6))),
                    step=5,
                    key=f"budget_{app_name}",
                )
            sim_night = st.slider("Hedef 23:00 sonrası kullanım (dk)", 0, max(int(st_prof.late_night_minutes), 30), 10, step=5)
            sim_pickups = st.slider("Hedef günlük telefon açma", 10, max(int(st_prof.daily_pickups), 40), max(25, int(st_prof.daily_pickups * 0.55)), step=5)

            sim_st = ScreenTimeProfile(
                app_minutes=budget_mins,
                daily_pickups=sim_pickups,
                daily_notifications=max(15, int(st_prof.daily_notifications * 0.4)),
                late_night_minutes=sim_night,
            )
            demo = st.session_state["demographics"]
            sim_user = screen_time_to_user_profile(sim_st, **demo)
            sim_pred = engine.predict(sim_user, engine_mode=st.session_state["engine_mode"])
            sim_imp = compute_life_impact_metrics(sim_st, sim_pred)

            saved_min_day = max(st_prof.total_daily_minutes - sim_st.total_daily_minutes, 0)
            saved_days_yr = round((saved_min_day / 60.0) * 365.0 / 24.0, 1)
            risk_drop = pred["risk_probability_pct"] - sim_pred["risk_probability_pct"]
            bat_gain = sim_imp["digital_battery_score"] - impact["digital_battery_score"]

            render_html(
                f"""
                <div class="shock-box" style="margin-top:0.9rem; margin-bottom:0.4rem;">
                    <div style="font-size:0.75rem; font-weight:700; color:#5EEAD4; letter-spacing:0.06em;">YENİ BÜTÇE SONUCU (XGBOOST)</div>
                    <div class="shock-grid">
                        <div class="shock-stat">
                            <div class="shock-num">%{fmt_tr(sim_pred['risk_probability_pct'], 1)}</div>
                            <div class="shock-lbl">Yeni Risk ({-risk_drop:+.1f})</div>
                        </div>
                        <div class="shock-stat">
                            <div class="shock-num">%{fmt_tr(sim_imp['digital_battery_score'], 0)}</div>
                            <div class="shock-lbl">Dijital Pil ({bat_gain:+.1f})</div>
                        </div>
                        <div class="shock-stat">
                            <div class="shock-num">+{fmt_tr(saved_days_yr, 1)} gün</div>
                            <div class="shock-lbl">Yıllık Kazanç</div>
                        </div>
                    </div>
                </div>
                """
            )

        # Real Practical Downloads (.ics Calendar + .md Plan)
        with white_card():
            render_html('<div class="card-kicker">Telefonuna &amp; Takvimine Ekle</div><div class="card-sub">Apple Calendar ve Google Calendar uyumlu günlük odak + uyku bloğu oluştur</div>')
            fc1, fc2 = st.columns(2)
            focus_hr = fc1.selectbox("Günlük Derin Odak Saati", list(range(8, 20)), index=2, format_func=lambda x: f"{x:02d}:00")
            night_hr = fc2.selectbox("Ekransız Uyku Başlangıcı", [21, 22, 23], index=2, format_func=lambda x: f"{x:02d}:00")

            ics_data = generate_detox_ics(focus_hour=focus_hr, wind_down_hour=night_hr, top_app=top_app_name)
            md_data = generate_detox_markdown_report(st_prof, pred, impact, plan)

            st.download_button(
                "📅 7 Günlük Takvim Odak Bloğu İndir (.ics)",
                data=ics_data,
                file_name="dijital_denge_7gun_takvim.ics",
                mime="text/calendar",
                use_container_width=True,
                type="primary",
            )
            st.download_button(
                "📄 Kişisel Detoks Raporunu İndir (.md)",
                data=md_data,
                file_name="kisisel_dijital_detoks_raporu.md",
                mime="text/markdown",
                use_container_width=True,
            )

    with right:
        with white_card():
            render_html(
                f"""
                <div class="card-kicker">Sana Özel 7 Günlük Kademeli Detoks Planı</div>
                <div class="card-sub">En yoğun uygulaman (<strong>{top_app_name}</strong>) ve en güçlü XGBoost TreeSHAP faktörüne göre üretildi</div>
                """
            )
            for step in plan:
                render_html(
                    f"""
                    <div class="day-card">
                        <div class="day-head">
                            <span class="day-title">{step['day']} · {step['title']}</span>
                            <span class="day-pill">{step['focus']}</span>
                        </div>
                        <div class="day-task">{step['task']}</div>
                        <div class="day-impact">✓ {step['impact']}</div>
                    </div>
                    """
                )


# ---------------------------------------------------------------------------
# PAGE 5: BİLİM & XGBOOST (Academic Data Mining & CRISP-DM Transparency)
# ---------------------------------------------------------------------------
def page_science(engine: DigitalFatigueEngine) -> None:
    m = engine.model_metrics
    c_sum = engine.clustering_summary
    a_sum = engine.association_data
    xgb_cls = m["classification"]["models"]["XGBoost"]

    render_html(
        """
        <div class="subpage-header">
            <h1 class="subpage-title">Bilimsel Altyapı, XGBoost &amp; CRISP-DM</h1>
            <p class="subpage-desc">
                481 gerçek katılımcı üzerinde sıfır veri sızıntısı (Zero Data Leakage) garantisiyle eğitilen 7 sınıflandırıcı, 4 regresyon, K-Means ve FP-Growth sonuçları.
            </p>
        </div>
        """
    )

    k1, k2, k3, k4 = st.columns(4, gap="medium")
    tiles = [
        ("XGBoost Test AUC", fmt_tr(xgb_cls["test_roc_auc"], 3), f"PR-AUC: {fmt_tr(xgb_cls['test_pr_auc'], 3)} (#1)", "zap"),
        ("5-Katlı CV AUC", fmt_tr(xgb_cls["cv_roc_auc_mean"], 3), f"± {fmt_tr(xgb_cls['cv_roc_auc_std'], 3)} (Sıfır sızıntı)", "clock"),
        ("K-Means Ayrışma", f"H={fmt_tr(c_sum['external_validation']['fatigue_kruskal_H'], 1)}", f"p = {c_sum['external_validation']['fatigue_kruskal_p']:.2e}", "moon"),
        ("FP-Growth Kuralı", str(a_sum["total_actionable_rules"]), "Lift ≥ 1,25 · Güven ≥ %65", "leaf"),
    ]
    for col, (ttl, val, sub, ico) in zip((k1, k2, k3, k4), tiles):
        with col:
            render_html(
                f"""
                <div class="nix-tile" style="min-height:132px;">
                    <div class="nix-tile-top"><div class="nix-tile-title">{ttl}</div><span class="nix-tile-icon">{ICONS[ico]}</span></div>
                    <div>
                        <div class="split-num" style="font-size:1.65rem;">{val}</div>
                        <div class="nix-trend trend-muted">{sub}</div>
                    </div>
                </div>
                """
            )

    c_roc, c_tbl = st.columns([1.15, 1.1], gap="medium")
    with c_roc:
        with white_card():
            curve_t = st.segmented_control("Eğri", ["ROC Eğrisi", "PR Eğrisi"], default="ROC Eğrisi", label_visibility="collapsed") or "ROC Eğrisi"
            st.plotly_chart(
                build_interactive_roc(m, "roc" if "ROC" in curve_t else "pr"),
                use_container_width=True,
                config={"displayModeBar": False},
            )

    with c_tbl:
        cls_models = m["classification"]["models"]
        rows_html = []
        for name, vals in sorted(cls_models.items(), key=lambda kv: kv[1]["cv_roc_auc_mean"], reverse=True):
            is_xgb = name == "XGBoost"
            tag_cls = "model-tag model-tag-xgb" if is_xgb else "model-tag"
            rows_html.append(
                f"""
                <tr class="{'xgb-hl' if is_xgb else ''}">
                    <td><span class="{tag_cls}">{name}</span></td>
                    <td class="num">{fmt_tr(vals['cv_roc_auc_mean'], 3)}</td>
                    <td class="num"><strong>{fmt_tr(vals['test_roc_auc'], 3)}</strong></td>
                    <td class="num">{fmt_tr(vals['test_pr_auc'], 3)}</td>
                    <td class="num">%{fmt_tr(vals['test_accuracy']*100, 1)}</td>
                </tr>
                """
            )
        render_html(
            f"""
            <div class="nix-card">
                <div class="card-kicker">7 Algoritma Performans Karşılaştırması</div>
                <div class="card-sub">5-Katlı Stratified CV &amp; %20 Holdout Test (n = 97)</div>
                <table class="clean-table">
                    <thead><tr><th>Model</th><th class="num">CV AUC</th><th class="num">Test AUC</th><th class="num">PR-AUC</th><th class="num">Doğruluk</th></tr></thead>
                    <tbody>{"".join(rows_html)}</tbody>
                </table>
            </div>
            """
        )

    # Top FP-Growth Rules + High-Res Figures
    with white_card():
        render_html('<div class="card-kicker">Yayın Kalitesinde Analiz Görselleri (EDA, XGBoost TreeSHAP, K-Means &amp; FP-Growth)</div>')
        figure_catalog = {
            "7 Algoritma ROC / PR / F1 Karşılaştırması (XGBoost Dahil)": "07_model_comparison_roc_pr.png",
            "XGBoost Karmaşıklık Matrisi, Olasılık Ayrışımı ve Global TreeSHAP": "08_best_model_diagnostics.png",
            "Korelasyon Matrisi (Alışkanlıklar vs. Dijital Yorgunluk)": "03_correlation_heatmap.png",
            "Platform Bazlı Yorgunluk Farkları (Mann-Whitney U)": "06_platform_fatigue_comparison.png",
            "K-Means Kümeleme ve Dışsal Yorgunluk Doğrulaması": "09_kmeans_clustering_analysis.png",
            "FP-Growth Birliktelik Kuralları Analizi": "10_association_rules_analysis.png",
        }
        chosen = st.selectbox("Grafik seçin", list(figure_catalog.keys()), label_visibility="collapsed")
        fig_path = FIGURES_DIR / figure_catalog[chosen]
        if fig_path.exists():
            st.image(str(fig_path), use_container_width=True)


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------
def main() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    init_session_state()
    engine = load_engine()
    active_page = render_navbar()

    if active_page == "panel":
        page_panel(engine)
    elif active_page == "screentime":
        page_screentime(engine)
    elif active_page == "analyzer":
        page_analyzer(engine)
    elif active_page == "detox":
        page_detox(engine)
    else:
        page_science(engine)

    render_html(
        """
        <div class="page-footer">
            <span>DijitalDenge · Ekran Süresi, XGBoost &amp; CRISP-DM Veri Madenciliği Uygulaması (n = 481)</span>
            <span>İstatistiksel risk tahmini ve farkındalık amaçlıdır; tıbbi veya klinik tanı yerine geçmez.</span>
        </div>
        """
    )


if __name__ == "__main__":
    main()
