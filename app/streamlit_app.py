"""DijitalYorgunluk Analytics Studio — Senior SaaS Dashboard powered by XGBoost & TreeSHAP."""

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

# ---------------------------------------------------------------------------
# Page Setup & Executive SaaS Design System
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="DijitalYorgunluk · XGBoost Veri Madenciliği Stüdyosu",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed",
)

GITHUB_REPO_URL = "https://github.com/Muhammed4477/dijitalYorgunluk-VeriMadenciligi"

NAV_PAGES = [
    ("Genel bakış", "overview"),
    ("Risk analizörü", "analyzer"),
    ("Kümeleme", "clustering"),
    ("Birliktelik", "rules"),
    ("Yöntemler", "methods"),
]

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@600;700;800&display=swap');

:root {
    --bg-canvas: #F4F6FB;
    --bg-surface: #FFFFFF;
    --border-subtle: #E8ECF4;
    --border-hover: #D6DCF0;
    --ink-primary: #0F172A;
    --ink-secondary: #475569;
    --ink-muted: #64748B;
    --brand-500: #5B4CE6;
    --brand-600: #4838D1;
    --brand-soft: #EEF0FF;
    --emerald-500: #10B981;
    --emerald-soft: #ECFDF5;
    --amber-500: #F59E0B;
    --amber-soft: #FEF3C7;
    --coral-500: #F97316;
    --red-500: #EF4444;
    --sky-500: #3B82F6;
    --sky-soft: #EFF6FF;
}

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    color: var(--ink-primary);
    -webkit-font-smoothing: antialiased;
}

.stApp {
    background-color: var(--bg-canvas);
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
    max-width: 1260px;
    padding-top: 1.15rem !important;
    padding-bottom: 3rem !important;
    padding-left: 1.5rem !important;
    padding-right: 1.5rem !important;
}

/* ---------------- Top Navigation Bar ---------------- */
div[data-testid="stVerticalBlock"]:has(> div.element-container .topbar-anchor) {
    background: var(--bg-surface);
    border: 1px solid var(--border-subtle);
    border-radius: 16px;
    padding: 0.55rem 1.25rem;
    box-shadow: 0 2px 14px rgba(15, 23, 42, 0.035);
    margin-bottom: 1.25rem;
    gap: 0 !important;
}

div[data-testid="stVerticalBlock"]:has(> div.element-container .topbar-anchor) div[data-testid="stHorizontalBlock"] {
    align-items: center !important;
}

/* Style tertiary nav buttons cleanly inside Topbar */
div[data-testid="stVerticalBlock"]:has(> div.element-container .topbar-anchor) button[kind="tertiary"] {
    color: #526074 !important;
    font-family: 'Inter', sans-serif !important;
    font-size: 0.88rem !important;
    font-weight: 500 !important;
    padding: 0.45rem 0.35rem !important;
    border-radius: 8px !important;
    transition: all 0.16s ease !important;
    min-height: 2.3rem !important;
    width: 100% !important;
}
div[data-testid="stVerticalBlock"]:has(> div.element-container .topbar-anchor) button[kind="tertiary"]:hover {
    color: var(--brand-500) !important;
    background: #F5F6FF !important;
}
div[data-testid="stVerticalBlock"]:has(> div.element-container .topbar-anchor) button[kind="primary"] {
    background: transparent !important;
    color: var(--ink-primary) !important;
    border: none !important;
    border-bottom: 2.5px solid var(--brand-500) !important;
    border-radius: 0 !important;
    font-family: 'Inter', sans-serif !important;
    font-size: 0.88rem !important;
    font-weight: 700 !important;
    padding: 0.45rem 0.35rem !important;
    min-height: 2.3rem !important;
    box-shadow: none !important;
    width: 100% !important;
}
div[data-testid="stVerticalBlock"]:has(> div.element-container .topbar-anchor) button[kind="primary"]:hover {
    color: var(--brand-500) !important;
    background: transparent !important;
}

.brand-lockup {
    display: flex;
    align-items: center;
    gap: 0.65rem;
}
.brand-icon {
    width: 36px;
    height: 36px;
    border-radius: 11px;
    background: linear-gradient(135deg, #6E5BF5 0%, #4F46E5 100%);
    display: inline-flex;
    align-items: center;
    justify-content: center;
    box-shadow: 0 4px 12px rgba(91, 76, 230, 0.28);
    flex-shrink: 0;
}
.brand-name {
    font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
    font-size: 1.06rem;
    font-weight: 800;
    letter-spacing: -0.025em;
    color: var(--ink-primary);
    line-height: 1.1;
}
.brand-sub {
    font-size: 0.68rem;
    font-weight: 600;
    color: #6366F1;
    letter-spacing: 0.04em;
}
.topbar-right {
    display: flex;
    align-items: center;
    justify-content: flex-end;
    gap: 0.5rem;
}
.engine-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    padding: 0.34rem 0.72rem;
    border-radius: 999px;
    background: #F4F5FF;
    border: 1px solid #E0E3FA;
    font-size: 0.75rem;
    font-weight: 600;
    color: #4838D1;
    white-space: nowrap;
}
.engine-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: #10B981;
    box-shadow: 0 0 0 3px rgba(16, 185, 129, 0.18);
}
.icon-link-btn {
    width: 34px;
    height: 34px;
    border-radius: 50%;
    border: 1px solid var(--border-subtle);
    background: #FFFFFF;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    color: #475569 !important;
    text-decoration: none !important;
    transition: all 0.16s ease;
}
.icon-link-btn:hover {
    border-color: var(--brand-500);
    color: var(--brand-500) !important;
    background: #F5F6FF;
}

/* ---------------- Hero Banner Card ---------------- */
div[data-testid="stVerticalBlock"]:has(> div.element-container .hero-anchor) {
    background: linear-gradient(122deg, #F1EFFF 0%, #E7E5FF 48%, #F3EBFF 100%);
    border: 1px solid #E2DFFD;
    border-radius: 20px;
    padding: 1.65rem 2.1rem 1.55rem 2.1rem;
    margin-bottom: 1.25rem;
    box-shadow: 0 4px 20px rgba(91, 76, 230, 0.06);
}
div[data-testid="stVerticalBlock"]:has(> div.element-container .hero-anchor) button[kind="primary"] {
    background: linear-gradient(135deg, #6453F0 0%, #5241DE 100%) !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 11px !important;
    padding: 0.55rem 1.2rem !important;
    font-size: 0.88rem !important;
    font-weight: 600 !important;
    box-shadow: 0 6px 16px rgba(91, 76, 230, 0.28) !important;
    transition: all 0.18s ease !important;
}
div[data-testid="stVerticalBlock"]:has(> div.element-container .hero-anchor) button[kind="primary"]:hover {
    transform: translateY(-1px);
    box-shadow: 0 8px 20px rgba(91, 76, 230, 0.36) !important;
}

.hero-eyebrow {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.09em;
    color: #5B4CE6;
    text-transform: uppercase;
    margin-bottom: 0.45rem;
}
.hero-title {
    font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
    font-size: 2.05rem;
    font-weight: 800;
    letter-spacing: -0.03em;
    color: #0F172A;
    line-height: 1.18;
    margin: 0 0 0.45rem 0;
}
.hero-meta {
    font-size: 0.9rem;
    color: #526074;
    margin: 0 0 1rem 0;
    line-height: 1.5;
}

/* ---------------- KPI Stat Cards ---------------- */
.saas-kpi {
    background: var(--bg-surface);
    border: 1px solid var(--border-subtle);
    border-radius: 16px;
    padding: 1.15rem 1.25rem;
    box-shadow: 0 2px 10px rgba(15, 23, 42, 0.03);
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 0.75rem;
    min-height: 124px;
    transition: transform 0.16s ease, box-shadow 0.16s ease, border-color 0.16s ease;
    margin-bottom: 1rem;
}
.saas-kpi:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 22px rgba(15, 23, 42, 0.055);
    border-color: var(--border-hover);
}
.saas-kpi-label {
    font-size: 0.8rem;
    font-weight: 500;
    color: var(--ink-muted);
    margin-bottom: 0.35rem;
}
.saas-kpi-value {
    font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
    font-size: 1.82rem;
    font-weight: 800;
    font-variant-numeric: tabular-nums;
    letter-spacing: -0.03em;
    color: var(--ink-primary);
    line-height: 1.15;
}
.saas-kpi-sub {
    font-size: 0.75rem;
    color: #8492A6;
    margin-top: 0.4rem;
    line-height: 1.35;
}
.kpi-icon-box {
    width: 40px;
    height: 40px;
    border-radius: 12px;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
}

/* ---------------- White Bento Cards ---------------- */
div[data-testid="stVerticalBlock"]:has(> div.element-container .surface-card-anchor) {
    background-color: var(--bg-surface) !important;
    border: 1px solid var(--border-subtle) !important;
    border-radius: 18px !important;
    box-shadow: 0 2px 12px rgba(15, 23, 42, 0.03) !important;
    padding: 1.25rem 1.4rem 1.15rem 1.4rem !important;
    margin-bottom: 1rem !important;
}

.bento-card {
    background: var(--bg-surface);
    border: 1px solid var(--border-subtle);
    border-radius: 18px;
    padding: 1.35rem 1.45rem;
    box-shadow: 0 2px 12px rgba(15, 23, 42, 0.03);
    margin-bottom: 1rem;
}
.bento-header {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: 0.75rem;
    margin-bottom: 0.25rem;
}
.bento-title {
    font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
    font-size: 1.04rem;
    font-weight: 700;
    letter-spacing: -0.015em;
    color: var(--ink-primary);
    margin: 0;
}
.bento-subtitle {
    font-size: 0.8rem;
    color: var(--ink-muted);
    margin: 0 0 0.75rem 0;
}
.chart-callout {
    font-size: 0.83rem;
    font-weight: 600;
    color: var(--brand-500);
    margin-top: 0.35rem;
}
.chart-footnote {
    font-size: 0.76rem;
    color: #8492A6;
    margin-top: 0.18rem;
}

/* ---------------- Donut Legend Rows ---------------- */
.legend-list {
    margin-top: 0.25rem;
}
.legend-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 0.48rem 0.15rem;
    border-bottom: 1px solid #F1F5F9;
    font-size: 0.84rem;
}
.legend-row:last-child {
    border-bottom: none;
}
.legend-left {
    display: flex;
    align-items: center;
    gap: 0.55rem;
    color: #334155;
    font-weight: 500;
}
.legend-dot {
    width: 9px;
    height: 9px;
    border-radius: 50%;
    flex-shrink: 0;
}
.legend-right {
    display: flex;
    align-items: center;
    gap: 0.75rem;
    font-variant-numeric: tabular-nums;
}
.legend-count {
    font-weight: 700;
    color: var(--ink-primary);
}
.legend-pct {
    color: #8492A6;
    font-size: 0.79rem;
    min-width: 48px;
    text-align: right;
}

/* ---------------- Model Ranking Table (SmartBasket-inspired) ---------------- */
.rank-table {
    width: 100%;
    border-collapse: collapse;
    border: none !important;
    margin-top: 0.4rem;
}
.rank-table thead tr, .rank-table tbody tr {
    border: none !important;
}
.rank-table th {
    text-align: left;
    font-size: 0.75rem;
    font-weight: 600;
    color: #8492A6;
    padding: 0.5rem 0.45rem 0.65rem 0.45rem;
    border: none !important;
    border-bottom: 1px solid #EEF2F8 !important;
    background: transparent !important;
}
.rank-table th.num, .rank-table td.num {
    text-align: right;
    font-variant-numeric: tabular-nums;
}
.rank-table td {
    padding: 0.66rem 0.45rem;
    border: none !important;
    border-bottom: 1px solid #F3F6FB !important;
    font-size: 0.85rem;
    color: #334155;
    vertical-align: middle;
}
.rank-table tr.row-xgb td {
    background: #FAF9FF;
}
.rank-table tr:last-child td {
    border-bottom: none !important;
}
.rank-table tr:hover td {
    background: #F6F7FC;
}
.model-chip {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    padding: 0.28rem 0.68rem;
    border-radius: 9px;
    border: 1px solid #E2E8F0;
    background: #FFFFFF;
    font-size: 0.82rem;
    font-weight: 600;
    color: #1E293B;
}
.model-chip-xgb {
    border-color: #C7C2FA;
    background: linear-gradient(135deg, #F5F4FF 0%, #ECEAFF 100%);
    color: #4338CA;
}
.xgb-tag {
    font-size: 0.67rem;
    font-weight: 700;
    padding: 0.1rem 0.42rem;
    border-radius: 999px;
    background: #5B4CE6;
    color: #FFFFFF;
    letter-spacing: 0.02em;
}
.score-bar-cell {
    display: inline-flex;
    align-items: center;
    justify-content: flex-end;
    gap: 0.65rem;
    min-width: 138px;
}
.mini-track {
    width: 72px;
    height: 6px;
    border-radius: 999px;
    background: #ECEFF7;
    overflow: hidden;
    flex-shrink: 0;
}
.mini-fill {
    height: 100%;
    border-radius: 999px;
    background: linear-gradient(90deg, #6E5BF5 0%, #5B4CE6 100%);
}

/* ---------------- Progress Performance Card ---------------- */
.perf-row {
    margin-bottom: 1.02rem;
}
.perf-top {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    margin-bottom: 0.36rem;
    font-size: 0.84rem;
}
.perf-label {
    color: #334155;
    font-weight: 500;
}
.perf-val {
    font-weight: 700;
    color: var(--ink-primary);
    font-variant-numeric: tabular-nums;
}
.perf-track {
    width: 100%;
    height: 7px;
    background: #EEF1F8;
    border-radius: 999px;
    overflow: hidden;
}
.perf-fill {
    height: 100%;
    border-radius: 999px;
}

/* ---------------- Action Plan & Rule Cards ---------------- */
.action-card {
    background: #FFFFFF;
    border: 1px solid var(--border-subtle);
    border-left: 3.5px solid var(--brand-500);
    border-radius: 12px;
    padding: 0.95rem 1.15rem;
    margin-bottom: 0.7rem;
    box-shadow: 0 1px 6px rgba(15, 23, 42, 0.025);
}
.action-title {
    font-size: 0.92rem;
    font-weight: 700;
    color: var(--ink-primary);
    margin-bottom: 0.22rem;
}
.action-detail {
    font-size: 0.83rem;
    color: var(--ink-secondary);
    line-height: 1.48;
}
.action-delta {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    font-size: 0.76rem;
    font-weight: 600;
    color: #047857;
    background: #ECFDF5;
    border: 1px solid #D1FAE5;
    padding: 0.2rem 0.6rem;
    border-radius: 999px;
    margin-top: 0.5rem;
    font-variant-numeric: tabular-nums;
}

.rule-card {
    background: #FAFBFD;
    border: 1px solid var(--border-subtle);
    border-radius: 12px;
    padding: 0.85rem 1.05rem;
    margin-bottom: 0.6rem;
}
.rule-expr {
    font-size: 0.87rem;
    color: var(--ink-primary);
    line-height: 1.45;
}
.rule-badges {
    display: flex;
    flex-wrap: wrap;
    gap: 0.45rem;
    margin-top: 0.42rem;
}
.soft-badge {
    display: inline-block;
    font-size: 0.73rem;
    font-weight: 600;
    padding: 0.16rem 0.55rem;
    border-radius: 999px;
    font-variant-numeric: tabular-nums;
}

/* Segmented control polish */
div[data-testid="stSegmentedControl"] {
    background: #F4F6FB;
    border-radius: 10px;
    padding: 2px;
}

.page-footer {
    margin-top: 2.2rem;
    padding-top: 1rem;
    border-top: 1px solid var(--border-subtle);
    display: flex;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 0.5rem;
    font-size: 0.77rem;
    color: #8492A6;
}
</style>
"""


def render_html(markup: str) -> None:
    """Render HTML cleanly without Markdown accidental code-block indentation issues."""
    cleaned = "\n".join(line.strip() for line in markup.splitlines() if line.strip())
    st.markdown(cleaned, unsafe_allow_html=True)


def fmt_tr(value: float, decimals: int = 2) -> str:
    """Format floating-point numbers with Turkish decimal comma."""
    return f"{value:,.{decimals}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def fmt_int_tr(value: int) -> str:
    return f"{value:,}".replace(",", ".")


# ---------------------------------------------------------------------------
# Crisp Inline SVG Assets (Zero external broken links, Retina sharp)
# ---------------------------------------------------------------------------
BRAND_LOGO_SVG = """
<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#FFFFFF" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
  <path d="M22 12h-4l-3 9L9 3l-3 9H2"/>
</svg>
"""

GITHUB_SVG = """
<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
  <polyline points="16 18 22 12 16 6"/><polyline points="8 6 2 12 8 18"/>
</svg>
"""

KPI_ICONS = {
    "users": '<svg width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="#5B4CE6" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/><path d="M22 21v-2a4 4 0 0 0-3-3.87"/><path d="M16 3.13a4 4 0 0 1 0 7.75"/></svg>',
    "link": '<svg width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="#059669" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M10 13a5 5 0 0 0 7.54.54l3-3a5 5 0 0 0-7.07-7.07l-1.72 1.71"/><path d="M14 11a5 5 0 0 0-7.54-.54l-3 3a5 5 0 0 0 7.07 7.07l1.71-1.71"/></svg>',
    "cpu": '<svg width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="#D97706" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6"/><path d="M9 1v3M15 1v3M9 20v3M15 20v3M20 9h3M20 14h3M1 9h3M1 14h3"/></svg>',
    "target": '<svg width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="#2563EB" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/></svg>',
    "shield": '<svg width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="#059669" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/></svg>',
    "alert": '<svg width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="#DC2626" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>',
}

HERO_ARTWORK_SVG = """
<svg viewBox="0 0 380 185" width="100%" height="165" fill="none" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <linearGradient id="gMain" x1="120" y1="22" x2="265" y2="165" gradientUnits="userSpaceOnUse">
      <stop offset="0%" stop-color="#6F5CF7"/>
      <stop offset="100%" stop-color="#4838D1"/>
    </linearGradient>
    <linearGradient id="gCard" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#FFFFFF" stop-opacity="0.96"/>
      <stop offset="100%" stop-color="#F6F5FF" stop-opacity="0.9"/>
    </linearGradient>
    <linearGradient id="gMint" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#34D399"/>
      <stop offset="100%" stop-color="#059669"/>
    </linearGradient>
    <linearGradient id="gCoral" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#FB923C"/>
      <stop offset="100%" stop-color="#EA580C"/>
    </linearGradient>
    <filter id="softShadow" x="-20%" y="-20%" width="140%" height="140%">
      <feDropShadow dx="0" dy="8" stdDeviation="10" flood-color="#4F46E5" flood-opacity="0.16"/>
    </filter>
  </defs>

  <!-- Ambient concentric orbit arcs -->
  <circle cx="205" cy="96" r="78" stroke="#7C6DF8" stroke-opacity="0.14" stroke-width="1.5" stroke-dasharray="5 6"/>
  <circle cx="205" cy="96" r="54" stroke="#7C6DF8" stroke-opacity="0.10" stroke-width="1.2"/>

  <!-- Left floating bar analytics card -->
  <g filter="url(#softShadow)" transform="translate(24, 52) rotate(-6)">
    <rect x="0" y="0" width="96" height="72" rx="14" fill="url(#gCard)" stroke="#E3E0FC" stroke-width="1.2"/>
    <rect x="16" y="42" width="11" height="16" rx="4" fill="#818CF8"/>
    <rect x="33" y="30" width="11" height="28" rx="4" fill="#5B4CE6"/>
    <rect x="50" y="36" width="11" height="22" rx="4" fill="#34D399"/>
    <rect x="67" y="18" width="11" height="40" rx="4" fill="#4F46E5"/>
    <circle cx="20" cy="14" r="3" fill="#CBD5E1"/>
    <rect x="28" y="11" width="32" height="5" rx="2.5" fill="#E2E8F0"/>
  </g>

  <!-- Central XGBoost Digital Pulse Console -->
  <g filter="url(#softShadow)">
    <rect x="132" y="28" width="142" height="126" rx="22" fill="url(#gMain)"/>
    <rect x="142" y="38" width="122" height="106" rx="15" fill="#FFFFFF" fill-opacity="0.11"/>
    <!-- Header dots -->
    <circle cx="155" cy="52" r="3.5" fill="#A5B4FC"/>
    <circle cx="166" cy="52" r="3.5" fill="#34D399"/>
    <circle cx="177" cy="52" r="3.5" fill="#FDBA74"/>
    <rect x="218" y="48" width="34" height="8" rx="4" fill="#FFFFFF" fill-opacity="0.28"/>
    <!-- Smooth ECG / Cognitive Focus Curve -->
    <path d="M150 104 L170 104 L180 80 L194 122 L208 68 L222 108 L234 92 L256 92"
          stroke="#FFFFFF" stroke-width="3.6" stroke-linecap="round" stroke-linejoin="round"/>
    <circle cx="208" cy="68" r="5" fill="#34D399" stroke="#FFFFFF" stroke-width="2"/>
    <circle cx="256" cy="92" r="4.5" fill="#FB923C" stroke="#FFFFFF" stroke-width="2"/>
    <!-- Bottom mini metric pills -->
    <rect x="150" y="124" width="46" height="10" rx="5" fill="#FFFFFF" fill-opacity="0.25"/>
    <rect x="204" y="124" width="52" height="10" rx="5" fill="#34D399" fill-opacity="0.72"/>
  </g>

  <!-- Right floating trend badge -->
  <g filter="url(#softShadow)" transform="translate(274, 42) rotate(7)">
    <rect x="0" y="0" width="84" height="62" rx="14" fill="url(#gCard)" stroke="#E3E0FC" stroke-width="1.2"/>
    <path d="M15 44 L31 30 L45 36 L67 18" stroke="url(#gMint)" stroke-width="3.2" stroke-linecap="round" stroke-linejoin="round"/>
    <path d="M56 18 L67 18 L67 29" stroke="#059669" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>
  </g>

  <!-- Floating accent dots & 4-point sparkles -->
  <circle cx="116" cy="144" r="6.5" fill="url(#gCoral)"/>
  <circle cx="294" cy="136" r="5" fill="#34D399"/>
  <path d="M110 26 L113 34 L121 37 L113 40 L110 48 L107 40 L99 37 L107 34 Z" fill="#7C6DF8"/>
  <path d="M326 118 L328.5 125 L335.5 127.5 L328.5 130 L326 137 L323.5 130 L316.5 127.5 L323.5 125 Z" fill="#6366F1"/>
  <circle cx="62" cy="148" r="3.5" fill="#A5B4FC"/>
</svg>
"""

# ---------------------------------------------------------------------------
# Labels & Presets
# ---------------------------------------------------------------------------
USAGE_LABELS_TR = {
    "Less than an Hour": "1 saatten az",
    "Between 1 and 2 hours": "1 – 2 saat",
    "Between 2 and 3 hours": "2 – 3 saat",
    "Between 3 and 4 hours": "3 – 4 saat",
    "Between 4 and 5 hours": "4 – 5 saat",
    "More than 5 hours": "5 saatten fazla",
}
USAGE_TR_TO_EN = {v: k for k, v in USAGE_LABELS_TR.items()}

GENDER_LABELS_TR = {
    "Female": "Kadın",
    "Male": "Erkek",
    "Other / Non-binary": "Diğer / Belirtmek istemiyorum",
}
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

PRESETS = {
    "Üniversite Öğrencisi": {
        "age": 22,
        "gender": "Kadın",
        "occupation": "Üniversite Öğrencisi",
        "relationship": "Bekar",
        "usage": "3 – 4 saat",
        "platforms": ["YouTube", "Instagram", "TikTok", "Discord"],
        "purposeless": 4,
        "distracted": 4,
        "restless": 3,
        "comp_freq": 3,
        "comp_feel": 2,
        "validation": 3,
    },
    "Dengeli Çalışan": {
        "age": 31,
        "gender": "Erkek",
        "occupation": "Maaşlı Çalışan",
        "relationship": "Evli",
        "usage": "1 – 2 saat",
        "platforms": ["YouTube", "Twitter"],
        "purposeless": 2,
        "distracted": 2,
        "restless": 1,
        "comp_freq": 1,
        "comp_feel": 3,
        "validation": 1,
    },
    "Yoğun Ekran & Kıyaslama": {
        "age": 20,
        "gender": "Kadın",
        "occupation": "Üniversite Öğrencisi",
        "relationship": "Bekar",
        "usage": "5 saatten fazla",
        "platforms": ["Instagram", "TikTok", "Snapchat", "YouTube", "Twitter"],
        "purposeless": 5,
        "distracted": 5,
        "restless": 4,
        "comp_freq": 5,
        "comp_feel": 1,
        "validation": 4,
    },
}


@st.cache_resource(show_spinner=False)
def load_engine() -> DigitalFatigueEngine:
    return DigitalFatigueEngine()


# ---------------------------------------------------------------------------
# Reusable UI Components
# ---------------------------------------------------------------------------
def render_kpi_card(
    label: str,
    value: str,
    sub: str,
    icon_key: str,
    icon_bg: str,
    value_color: str = "#0F172A",
    value_size: str = "1.82rem",
) -> None:
    render_html(
        f"""
        <div class="saas-kpi">
            <div style="min-width:0;">
                <div class="saas-kpi-label">{label}</div>
                <div class="saas-kpi-value" style="color:{value_color}; font-size:{value_size};">{value}</div>
                <div class="saas-kpi-sub">{sub}</div>
            </div>
            <div class="kpi-icon-box" style="background:{icon_bg};">{KPI_ICONS[icon_key]}</div>
        </div>
        """
    )


def surface_card():
    """Create a pure-white SaaS card container matching .bento-card."""
    box = st.container()
    with box:
        render_html('<span class="surface-card-anchor"></span>')
    return box


def render_top_navbar() -> str:
    if "active_page" not in st.session_state:
        st.session_state["active_page"] = "overview"

    active = st.session_state["active_page"]
    with st.container():
        render_html('<span class="topbar-anchor"></span>')
        c_brand, c_nav, c_right = st.columns([1.55, 3.85, 1.45], vertical_alignment="center")

        with c_brand:
            render_html(
                f"""
                <div class="brand-lockup">
                    <div class="brand-icon">{BRAND_LOGO_SVG}</div>
                    <div>
                        <div class="brand-name">DijitalYorgunluk</div>
                        <div class="brand-sub">XGBOOST ANALYTICS</div>
                    </div>
                </div>
                """
            )

        with c_nav:
            nav_cols = st.columns(len(NAV_PAGES))
            for col, (label, key) in zip(nav_cols, NAV_PAGES):
                btn_type = "primary" if active == key else "tertiary"
                if col.button(label, key=f"nav_{key}", type=btn_type, use_container_width=True):
                    st.session_state["active_page"] = key
                    st.rerun()

        with c_right:
            render_html(
                f"""
                <div class="topbar-right">
                    <span class="engine-pill"><span class="engine-dot"></span>XGBoost Aktif</span>
                    <a class="icon-link-btn" href="{GITHUB_REPO_URL}" target="_blank" title="GitHub Deposu">
                        {GITHUB_SVG}
                    </a>
                </div>
                """
            )

    return st.session_state["active_page"]


# ---------------------------------------------------------------------------
# Plotly Charts (Executive SaaS Aesthetic)
# ---------------------------------------------------------------------------
def build_overview_trend_chart(engine: DigitalFatigueEngine, view_mode: str) -> tuple[go.Figure, str, str]:
    """Build smooth lavender-filled area/bar trend chart inspired by SmartBasket."""
    eda = engine.eda_summary
    cohorts = eda.get("cohort_breakdowns", {})

    if view_mode == "Günlük süre":
        rows = cohorts.get("by_usage_band", [])
        x_vals = [r["label_tr"] for r in rows]
        y_vals = [r["high_risk_pct"] for r in rows]
        custom = [f"Ort. skor: {fmt_tr(r['mean_fatigue'], 2)}/5 · n={r['count']}" for r in rows]
        peak_idx = int(np.argmax(y_vals)) if y_vals else 0
        peak_row = rows[peak_idx]
        callout = f"Zirve · {peak_row['label_tr']} · %{fmt_tr(peak_row['high_risk_pct'], 1)} yüksek risk ({fmt_tr(peak_row['mean_fatigue'], 2)} / 5,0)"
        footnote = "Turuncu nokta veri setinde dijital yorgunluk riskinin en yüksek olduğu kullanım dilimini gösterir (Kruskal-Wallis p = 4,37e-16)."
        y_title = "Yüksek Risk Oranı (%)"
        y_range = [0, 92]
        hover_tmpl = "<b>%{x}</b><br>Yüksek Risk: <b>%%{y:.1f}</b><br>%{customdata}<extra></extra>"
    elif view_mode == "Yaş grupları":
        rows = cohorts.get("by_age_group", [])
        x_vals = [r["label_tr"] for r in rows]
        y_vals = [r["high_risk_pct"] for r in rows]
        custom = [f"Ort. skor: {fmt_tr(r['mean_fatigue'], 2)}/5 · Ort. süre: {fmt_tr(r['mean_usage_hours'], 1)} s · n={r['count']}" for r in rows]
        peak_idx = int(np.argmax(y_vals)) if y_vals else 0
        peak_row = rows[peak_idx]
        callout = f"Zirve · {peak_row['label_tr']} yaş · %{fmt_tr(peak_row['high_risk_pct'], 1)} yüksek risk (Ort. {fmt_tr(peak_row['mean_usage_hours'], 1)} saat/gün)"
        footnote = "Genç yetişkin diliminde risk zirve yaparken yaş arttıkça yorgunluk anlamlı biçimde azalır (Spearman ρ = −0,269)."
        y_title = "Yüksek Risk Oranı (%)"
        y_range = [0, 82]
        hover_tmpl = "<b>%{x} Yaş</b><br>Yüksek Risk: <b>%%{y:.1f}</b><br>%{customdata}<extra></extra>"
    else:
        plat_dict = eda.get("statistical_tests", {}).get("platform_effects", {})
        sorted_plats = sorted(plat_dict.items(), key=lambda kv: kv[1]["fatigue_diff"], reverse=True)
        x_vals = [k for k, _ in sorted_plats]
        y_vals = [v["mean_fatigue_users"] for _, v in sorted_plats]
        custom = [f"Fark: {v['fatigue_diff']:+.2f} · p={v['fatigue_p_value']:.2e} · n={v['user_count']}" for _, v in sorted_plats]
        peak_idx = 0
        peak_name, peak_v = sorted_plats[0]
        callout = f"Zirve · {peak_name} · {fmt_tr(peak_v['mean_fatigue_users'], 2)} / 5,0 ortalama yorgunluk (+{fmt_tr(peak_v['fatigue_diff'], 2)} fark)"
        footnote = "Turuncu nokta Mann-Whitney U testinde en yüksek ortalama yorgunluk skoruna sahip platformu vurgular."
        y_title = "Ort. Yorgunluk Skoru (1–5)"
        y_range = [2.8, 4.0]
        hover_tmpl = "<b>%{x}</b><br>Ort. Yorgunluk: <b>%{y:.2f} / 5</b><br>%{customdata}<extra></extra>"

    marker_colors = ["#F97316" if i == peak_idx else "#635BFF" for i in range(len(x_vals))]
    marker_sizes = [11 if i == peak_idx else 8.5 for i in range(len(x_vals))]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=x_vals,
            y=y_vals,
            customdata=custom,
            mode="lines+markers",
            line=dict(color="#6D5CE7", width=2.8, shape="spline", smoothing=0.55),
            fill="tozeroy",
            fillcolor="rgba(109, 92, 231, 0.11)",
            marker=dict(
                color=marker_colors,
                size=marker_sizes,
                line=dict(color="#FFFFFF", width=2.2),
            ),
            cliponaxis=False,
            hovertemplate=hover_tmpl,
        )
    )
    fig.update_layout(
        height=275,
        margin=dict(l=8, r=24, t=14, b=16),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(family="Inter, sans-serif", size=12, color="#475569"),
        xaxis=dict(
            showgrid=False,
            zeroline=False,
            tickfont=dict(size=11.5, color="#64748B"),
        ),
        yaxis=dict(
            range=y_range,
            gridcolor="#F1F5F9",
            gridwidth=1,
            zeroline=False,
            title=dict(text=y_title, font=dict(size=11, color="#94A3B8")),
            tickfont=dict(size=11, color="#94A3B8"),
        ),
        hoverlabel=dict(bgcolor="#FFFFFF", bordercolor="#E2E8F0", font=dict(color="#0F172A", size=12)),
        showlegend=False,
    )
    return fig, callout, footnote


def build_persona_donut(clusters: list[dict[str, Any]]) -> go.Figure:
    ordered = sorted(clusters, key=lambda c: c["external_mean_fatigue_score"], reverse=True)
    labels = [c["short_name"] for c in ordered]
    counts = [c["count"] for c in ordered]
    colors = ["#635BFF", "#F59E0B", "#10B981"]

    fig = go.Figure(
        data=[
            go.Pie(
                labels=labels,
                values=counts,
                hole=0.71,
                sort=False,
                direction="clockwise",
                marker=dict(colors=colors, line=dict(color="#FFFFFF", width=3)),
                textinfo="none",
                hovertemplate="<b>%{label}</b><br>%{value} katılımcı (%{percent})<extra></extra>",
            )
        ]
    )
    fig.update_layout(
        height=210,
        margin=dict(l=4, r=4, t=6, b=6),
        paper_bgcolor="#FFFFFF",
        showlegend=False,
        annotations=[
            dict(
                text=f"<b>{fmt_int_tr(sum(counts))}</b><br><span style='font-size:11px;color:#8492A6'>Katılımcı</span>",
                x=0.5,
                y=0.5,
                font=dict(size=22, family="Plus Jakarta Sans, Inter, sans-serif", color="#0F172A"),
                showarrow=False,
            )
        ],
        hoverlabel=dict(bgcolor="#FFFFFF", bordercolor="#E2E8F0", font=dict(color="#0F172A", size=12)),
    )
    return fig


def build_user_shap_chart(top_factors: list[dict[str, Any]]) -> go.Figure:
    """Interactive diverging bar chart for live per-user XGBoost exact TreeSHAP values."""
    items = list(reversed(top_factors[:8]))
    labels = [f["label_tr"] for f in items]
    vals = [f["shap_value"] for f in items]
    colors = ["#EF4444" if v > 0 else "#10B981" for v in vals]
    texts = [f"{v:+.3f}" for v in vals]

    max_abs = max((abs(v) for v in vals), default=0.5)
    pad = max(max_abs * 1.32, 0.3)

    fig = go.Figure(
        go.Bar(
            y=labels,
            x=vals,
            orientation="h",
            marker=dict(color=colors, line=dict(width=0)),
            text=texts,
            textposition="outside",
            textfont=dict(size=11, color="#334155"),
            width=0.58,
            hovertemplate="<b>%{y}</b><br>TreeSHAP Katkısı (log-odds): <b>%{x:+.4f}</b><extra></extra>",
        )
    )
    fig.add_vline(x=0, line_color="#CBD5E1", line_width=1.4)
    fig.update_layout(
        height=300,
        margin=dict(l=8, r=36, t=10, b=28),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(family="Inter, sans-serif", size=11.5, color="#334155"),
        xaxis=dict(
            range=[-pad, pad],
            gridcolor="#F1F5F9",
            zeroline=False,
            title=dict(text="← Riski Azaltan (Yeşil)  |  Riski Artıran (Kırmızı) →  (Log-Odds)", font=dict(size=10.5, color="#64748B")),
        ),
        yaxis=dict(showgrid=False),
        hoverlabel=dict(bgcolor="#FFFFFF", bordercolor="#E2E8F0", font=dict(color="#0F172A", size=12)),
    )
    return fig


def build_benchmark_chart(user_habits: dict[str, float], balanced_habits: dict[str, float]) -> go.Figure:
    """Crisp horizontal dumbbell chart comparing User Profile vs Balanced Cluster Mean."""
    keys = [
        ("purposeless_use", "Amaçsız Gezinme"),
        ("distracted_while_busy", "Meşgulken Dikkat Dağılması"),
        ("restless_without_sm", "Kullanmayınca Huzursuzluk"),
        ("social_comparison_freq", "Sosyal Kıyaslama Sıklığı"),
        ("validation_seeking", "Onay Arayışı"),
    ]
    labels = [lbl for _, lbl in keys][::-1]
    u_vals = [user_habits[k] for k, _ in keys][::-1]
    b_vals = [balanced_habits[k] for k, _ in keys][::-1]

    fig = go.Figure()
    for lbl, b_val, u_val in zip(labels, b_vals, u_vals):
        line_color = "#EF4444" if u_val > b_val + 0.65 else "#CBD5E1"
        fig.add_trace(
            go.Scatter(
                x=[b_val, u_val],
                y=[lbl, lbl],
                mode="lines",
                line=dict(color=line_color, width=2.8),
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
            marker=dict(color="#10B981", size=11, line=dict(color="#FFFFFF", width=2)),
            hovertemplate="%{y}: %{x:.2f} / 5<extra>Dengeli Grup</extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=u_vals,
            y=labels,
            mode="markers",
            name="Sizin Profiliniz",
            marker=dict(color="#5B4CE6", size=12.5, line=dict(color="#FFFFFF", width=2)),
            hovertemplate="%{y}: %{x:.1f} / 5<extra>Sizin Puanınız</extra>",
        )
    )

    fig.update_layout(
        height=265,
        margin=dict(l=8, r=16, t=12, b=26),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(family="Inter, sans-serif", size=11.5, color="#334155"),
        xaxis=dict(
            range=[0.7, 5.3],
            tickvals=[1, 2, 3, 4, 5],
            title=dict(text="Likert Ölçeği (1: Hiç — 5: Her Zaman)", font=dict(size=10.5, color="#64748B")),
            gridcolor="#F1F5F9",
            zeroline=False,
        ),
        yaxis=dict(gridcolor="#F8FAFC"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, font=dict(size=11)),
        hoverlabel=dict(bgcolor="#FFFFFF", bordercolor="#E2E8F0", font=dict(color="#0F172A", size=12)),
    )
    return fig


def build_simulator_chart(current_pct: float, target_pct: float) -> go.Figure:
    fig = go.Figure(
        data=[
            go.Bar(
                y=["Hedef Senaryo", "Mevcut Profil"],
                x=[target_pct, current_pct],
                orientation="h",
                marker_color=["#10B981" if target_pct <= current_pct else "#EF4444", "#5B4CE6"],
                text=[f"%{fmt_tr(target_pct, 1)}", f"%{fmt_tr(current_pct, 1)}"],
                textposition="outside",
                width=0.45,
            )
        ]
    )
    fig.add_vline(
        x=50,
        line_dash="dot",
        line_color="#EF4444",
        annotation_text="Karar Eşiği (%50)",
        annotation_position="top right",
        annotation_font=dict(size=10.5, color="#EF4444"),
    )
    fig.update_layout(
        height=190,
        margin=dict(l=8, r=45, t=22, b=18),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(family="Inter, sans-serif", size=12, color="#334155"),
        xaxis=dict(range=[0, 108], title="Yüksek Risk Olasılığı (%)", gridcolor="#F1F5F9"),
        yaxis=dict(showgrid=False),
    )
    return fig


def build_interactive_roc_pr(model_metrics: dict[str, Any], curve_type: str = "roc") -> go.Figure:
    models = model_metrics["classification"]["models"]
    curves = model_metrics["classification"]["roc_curves" if curve_type == "roc" else "pr_curves"]
    palette = {
        "XGBoost": "#5B4CE6",
        "SVM (RBF/Linear)": "#10B981",
        "Logistic Regression": "#F59E0B",
        "Random Forest": "#3B82F6",
        "Gradient Boosting": "#EC4899",
        "MLP Neural Net": "#8B5CF6",
        "Decision Tree": "#94A3B8",
    }

    fig = go.Figure()
    sorted_names = sorted(models.keys(), key=lambda k: (k != "XGBoost", -models[k]["test_roc_auc"]))
    for name in sorted_names:
        c = curves[name]
        is_xgb = name == "XGBoost"
        if curve_type == "roc":
            x, y = c["fpr"], c["tpr"]
            score_txt = f"AUC={models[name]['test_roc_auc']:.3f}"
        else:
            x, y = c["recall"], c["precision"]
            score_txt = f"AP={models[name]['test_pr_auc']:.3f}"

        fig.add_trace(
            go.Scatter(
                x=x,
                y=y,
                mode="lines",
                name=f"{name} ({score_txt})",
                line=dict(color=palette.get(name, "#64748B"), width=3.4 if is_xgb else 1.8),
                opacity=1.0 if is_xgb else 0.78,
            )
        )

    if curve_type == "roc":
        fig.add_trace(
            go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode="lines",
                name="Rastgele (0.500)",
                line=dict(color="#CBD5E1", dash="dash", width=1.4),
            )
        )
        x_title, y_title = "False Positive Rate", "True Positive Rate"
    else:
        x_title, y_title = "Recall (Duyarlılık)", "Precision (Kesinlik)"

    fig.update_layout(
        height=350,
        margin=dict(l=8, r=12, t=12, b=36),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(family="Inter, sans-serif", size=11.5, color="#334155"),
        xaxis=dict(title=x_title, gridcolor="#F1F5F9", range=[0, 1.02]),
        yaxis=dict(title=y_title, gridcolor="#F1F5F9", range=[0, 1.04]),
        legend=dict(font=dict(size=10.5), bgcolor="rgba(255,255,255,0.88)", x=0.48 if curve_type == "roc" else 0.02, y=0.04),
        hoverlabel=dict(bgcolor="#FFFFFF", bordercolor="#E2E8F0", font=dict(color="#0F172A", size=11.5)),
    )
    return fig


def build_cv_stability_chart(model_metrics: dict[str, Any]) -> go.Figure:
    models = model_metrics["classification"]["models"]
    ordered = sorted(models.items(), key=lambda kv: kv[1]["cv_roc_auc_mean"])
    fig = go.Figure()

    for name, vals in ordered:
        folds = vals.get("cv_fold_roc_auc", [])
        color = "#5B4CE6" if name == "XGBoost" else "#64748B"
        fig.add_trace(
            go.Scatter(
                x=folds,
                y=[name] * len(folds),
                mode="markers",
                marker=dict(color=color, size=8, opacity=0.45),
                showlegend=False,
                hovertemplate=f"<b>{name}</b><br>Kat AUC: %{{x:.4f}}<extra></extra>",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=[vals["cv_roc_auc_mean"]],
                y=[name],
                mode="markers",
                marker=dict(
                    color="#5B4CE6" if name == "XGBoost" else "#0F172A",
                    size=13 if name == "XGBoost" else 10,
                    symbol="diamond",
                    line=dict(color="#FFFFFF", width=1.8),
                ),
                showlegend=False,
                hovertemplate=f"<b>{name}</b><br>5-Kat Ort: {vals['cv_roc_auc_mean']:.4f} ± {vals['cv_roc_auc_std']:.4f}<extra></extra>",
            )
        )

    fig.update_layout(
        height=310,
        margin=dict(l=8, r=18, t=12, b=30),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(family="Inter, sans-serif", size=11.5, color="#334155"),
        xaxis=dict(title="5-Katlı Stratified CV ROC-AUC (Noktalar: Katlar · Elmas: Ortalama)", gridcolor="#F1F5F9", range=[0.70, 0.92]),
        yaxis=dict(showgrid=False),
    )
    return fig


def build_cluster_comparison_chart(clusters: list[dict[str, Any]]) -> go.Figure:
    ordered = sorted(clusters, key=lambda c: c["external_mean_fatigue_score"])
    dims = [
        ("purposeless_use", "Amaçsız Gezinme"),
        ("distracted_while_busy", "Meşgulken Bölünme"),
        ("restless_without_sm", "Huzursuzluk"),
        ("social_comparison_freq", "Sosyal Kıyaslama"),
        ("validation_seeking", "Onay Arayışı"),
    ]
    colors = ["#10B981", "#F59E0B", "#635BFF"]
    fig = go.Figure()
    for c, col in zip(ordered, colors):
        fig.add_trace(
            go.Bar(
                name=c["short_name"],
                x=[lbl for _, lbl in dims],
                y=[c["mean_habits"][k] for k, _ in dims],
                marker=dict(color=col, line=dict(width=0)),
                text=[fmt_tr(c["mean_habits"][k], 2) for k, _ in dims],
                textposition="outside",
                textfont=dict(size=10.5),
            )
        )
    fig.update_layout(
        barmode="group",
        height=330,
        margin=dict(l=8, r=12, t=16, b=24),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(family="Inter, sans-serif", size=11.5, color="#334155"),
        yaxis=dict(range=[0, 5.1], title="Ortalama Puan (1–5)", gridcolor="#F1F5F9"),
        xaxis=dict(showgrid=False),
        legend=dict(orientation="h", yanchor="bottom", y=1.03, xanchor="left", x=0),
    )
    return fig


def build_rules_scatter(rules_df: pd.DataFrame) -> go.Figure:
    fig = go.Figure(
        go.Scatter(
            x=rules_df["support_pct"],
            y=rules_df["confidence_pct"],
            mode="markers",
            marker=dict(
                size=rules_df["lift"] * 10,
                color=rules_df["lift"],
                colorscale=[[0.0, "#818CF8"], [0.5, "#5B4CE6"], [1.0, "#F97316"]],
                showscale=True,
                colorbar=dict(title="Lift", thickness=12, len=0.75),
                line=dict(color="#FFFFFF", width=1.4),
                opacity=0.88,
            ),
            text=rules_df["rule_text"],
            hovertemplate="<b>%{text}</b><br>Destek: %{x:.1f}% · Güven: %{y:.1f}% · Lift: %{marker.color:.2f}x<extra></extra>",
        )
    )
    fig.update_layout(
        height=320,
        margin=dict(l=8, r=12, t=14, b=28),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(family="Inter, sans-serif", size=11.5, color="#334155"),
        xaxis=dict(title="Destek (Support %)", gridcolor="#F1F5F9"),
        yaxis=dict(title="Güven (Confidence %)", gridcolor="#F1F5F9"),
        hoverlabel=dict(bgcolor="#FFFFFF", bordercolor="#E2E8F0", font=dict(color="#0F172A", size=11.5)),
    )
    return fig


# ---------------------------------------------------------------------------
# PAGE 1: GENEL BAKIŞ (Executive Bento Dashboard)
# ---------------------------------------------------------------------------
def page_overview(engine: DigitalFatigueEngine) -> None:
    m = engine.model_metrics
    eda = engine.eda_summary
    c_sum = engine.clustering_summary
    a_sum = engine.association_data

    xgb_cls = m["classification"]["models"]["XGBoost"]
    target_dist = eda.get("target_distribution", {"high_fatigue_count": 231, "high_fatigue_pct": 48.02, "low_moderate_count": 250})
    alpha_val = eda.get("statistical_tests", {}).get("cronbach_alpha_outcome_6items", 0.8271)

    # 1. Hero Banner (SmartBasket-inspired pastel indigo gradient + custom SVG artwork)
    with st.container():
        render_html('<span class="hero-anchor"></span>')
        h_left, h_right = st.columns([1.48, 1.0], vertical_alignment="center")
        with h_left:
            render_html(
                f"""
                <div class="hero-eyebrow">
                    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="#5B4CE6" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"><polyline points="23 6 13.5 15.5 8.5 10.5 1 18"/><polyline points="17 6 23 6 23 12"/></svg>
                    XGBOOST · CRISP-DM VERİ MADENCİLİĞİ
                </div>
                <h1 class="hero-title">Dijital yorgunluk genel bakış</h1>
                <p class="hero-meta">
                    481 Gerçek Anket Katılımcısı · 7 Sınıflandırıcı &amp; 4 Regresyon · TreeSHAP XAI · K-Means &amp; FP-Growth
                </p>
                """
            )
            if st.button("Risk analizini başlat  →", key="hero_cta", type="primary"):
                st.session_state["active_page"] = "analyzer"
                st.rerun()
        with h_right:
            render_html(HERO_ARTWORK_SVG)

    # 2. Four Executive KPI Cards
    k1, k2, k3, k4 = st.columns(4, gap="medium")
    with k1:
        render_kpi_card(
            "İncelenen katılımcı",
            fmt_int_tr(eda.get("cleaned_shape", {}).get("rows", 481)),
            f"Cronbach α = {fmt_tr(alpha_val, 3)} · 21 ham sütun",
            "users",
            "#EEF0FF",
        )
    with k2:
        render_kpi_card(
            "Birliktelik kuralı",
            fmt_int_tr(a_sum["total_actionable_rules"]),
            "FP-Growth · Lift ≥ 1,25 · Güven ≥ %65",
            "link",
            "#ECFDF5",
        )
    with k3:
        render_kpi_card(
            "XGBoost Test AUC",
            fmt_tr(xgb_cls["test_roc_auc"], 3),
            f"5-Katlı CV: {fmt_tr(xgb_cls['cv_roc_auc_mean'], 3)} · 7 model",
            "cpu",
            "#FEF3C7",
        )
    with k4:
        render_kpi_card(
            "Yüksek risk oranı",
            f"%{fmt_tr(target_dist['high_fatigue_pct'], 2)}",
            f"{target_dist['high_fatigue_count']} yüksek · {target_dist['low_moderate_count']} dengeli/orta",
            "target",
            "#EFF6FF",
        )

    # 3. Main Bento Row 1: Trend Area Chart (Left) + Persona Donut Card (Right)
    row1_left, row1_right = st.columns([1.68, 1.0], gap="medium")

    with row1_left:
        with surface_card():
            hdr_l, hdr_r = st.columns([1.3, 1.25], vertical_alignment="center")
            with hdr_l:
                render_html('<div class="bento-title" style="padding-top:0.2rem;">Dijital yorgunluk eğilimi</div>')
            with hdr_r:
                trend_mode = st.segmented_control(
                    "Görünüm",
                    options=["Günlük süre", "Yaş grupları", "Platformlar"],
                    default="Günlük süre",
                    label_visibility="collapsed",
                    key="overview_trend_mode",
                ) or "Günlük süre"

            trend_fig, callout, footnote = build_overview_trend_chart(engine, trend_mode)
            st.plotly_chart(trend_fig, use_container_width=True, config={"displayModeBar": False})
            render_html(
                f"""
                <div class="chart-callout">{callout}</div>
                <div class="chart-footnote">{footnote}</div>
                """
            )

    with row1_right:
        with surface_card():
            render_html(
                """
                <div class="bento-title" style="padding-top:0.2rem;">Persona dağılımı</div>
                <div class="bento-subtitle">K-Means (k = 3) · Dışsal doğrulama p = 3,24e-31</div>
                """
            )
            st.plotly_chart(build_persona_donut(c_sum["clusters"]), use_container_width=True, config={"displayModeBar": False})

            ordered_c = sorted(c_sum["clusters"], key=lambda c: c["external_mean_fatigue_score"], reverse=True)
            dot_colors = ["#635BFF", "#F59E0B", "#10B981"]
            legend_rows_html = []
            for c, dcol in zip(ordered_c, dot_colors):
                legend_rows_html.append(
                    f"""
                    <div class="legend-row">
                        <div class="legend-left">
                            <span class="legend-dot" style="background:{dcol};"></span>
                            <span>{c['short_name']}</span>
                        </div>
                        <div class="legend-right">
                            <span class="legend-count">{c['count']}</span>
                            <span class="legend-pct">%{fmt_tr(c['pct'], 1)}</span>
                        </div>
                    </div>
                    """
                )
            render_html(f'<div class="legend-list">{"".join(legend_rows_html)}</div>')

    # 4. Main Bento Row 2: Model Sıralaması Table (Left) + XGBoost TreeSHAP Performance Bars (Right)
    row2_left, row2_right = st.columns([1.68, 1.0], gap="medium")

    with row2_left:
        cls_models = m["classification"]["models"]
        ranked = sorted(cls_models.items(), key=lambda kv: kv[1]["cv_roc_auc_mean"], reverse=True)
        tr_html = []
        for name, vals in ranked:
            is_xgb = name == "XGBoost"
            chip_cls = "model-chip model-chip-xgb" if is_xgb else "model-chip"
            tag_html = '<span class="xgb-tag">Aktif</span>' if is_xgb else ""
            bar_w = min(max((vals["test_roc_auc"] - 0.65) / 0.30 * 100.0, 12.0), 100.0)
            tr_html.append(
                f"""
                <tr class="{'row-xgb' if is_xgb else ''}">
                    <td><span class="{chip_cls}">{name} {tag_html}</span></td>
                    <td class="num">%{fmt_tr(vals['test_accuracy'] * 100, 2)}</td>
                    <td class="num">{fmt_tr(vals['cv_roc_auc_mean'], 3)}</td>
                    <td class="num">
                        <div class="score-bar-cell">
                            <div class="mini-track"><div class="mini-fill" style="width:{bar_w:.1f}%;"></div></div>
                            <strong>{fmt_tr(vals['test_roc_auc'], 3)}</strong>
                        </div>
                    </td>
                </tr>
                """
            )
        render_html(
            f"""
            <div class="bento-card">
                <div class="bento-header">
                    <div class="bento-title">Model sıralaması</div>
                    <div class="bento-subtitle" style="margin:0;">5-Katlı CV &amp; Holdout Test · ROC-AUC</div>
                </div>
                <table class="rank-table">
                    <thead>
                        <tr>
                            <th>Model</th>
                            <th class="num">Doğruluk</th>
                            <th class="num">CV AUC</th>
                            <th class="num">Test ROC-AUC</th>
                        </tr>
                    </thead>
                    <tbody>
                        {"".join(tr_html)}
                    </tbody>
                </table>
            </div>
            """
        )

    with row2_right:
        shap_top = m["classification"]["xgboost_xai"]["global_shap_top12"][:5]
        bar_palette = ["#5B4CE6", "#10B981", "#F97316", "#3B82F6", "#8B5CF6"]
        max_share = max((s["share_pct"] for s in shap_top), default=25.0)
        bars_html = []
        for item, col in zip(shap_top, bar_palette):
            width_pct = min((item["share_pct"] / max_share) * 100.0, 100.0)
            bars_html.append(
                f"""
                <div class="perf-row">
                    <div class="perf-top">
                        <span class="perf-label">{item['label_tr']}</span>
                        <span class="perf-val">%{fmt_tr(item['share_pct'], 1)}</span>
                    </div>
                    <div class="perf-track">
                        <div class="perf-fill" style="width:{width_pct:.1f}%; background:{col};"></div>
                    </div>
                </div>
                """
            )
        render_html(
            f"""
            <div class="bento-card">
                <div class="bento-title">XGBoost karar belirleyicileri</div>
                <div class="bento-subtitle">Exact TreeSHAP göreli etki payı (Holdout test seti)</div>
                <div style="margin-top:0.85rem;">
                    {"".join(bars_html)}
                </div>
                <div class="chart-footnote" style="margin-top:0.85rem;">
                    97 test gözlemi · 30 özellik türetimi · Sıfır veri sızıntısı garantisi
                </div>
            </div>
            """
        )


# ---------------------------------------------------------------------------
# PAGE 2: RİSK ANALİZÖRÜ (XGBoost Live Inference + TreeSHAP + What-If)
# ---------------------------------------------------------------------------
def page_analyzer(engine: DigitalFatigueEngine) -> None:
    col_form, col_report = st.columns([1.05, 1.65], gap="large")

    with col_form:
        with surface_card():
            render_html(
                """
                <div class="bento-title" style="padding-top:0.2rem;">Profil ve alışkanlık girişi</div>
                <div class="bento-subtitle">Hazır bir profil seçin veya değerleri kendinize göre ayarlayın</div>
                """
            )

            preset_choice = st.segmented_control(
                "Hızlı başlangıç profili",
                options=list(PRESETS.keys()),
                default="Üniversite Öğrencisi",
                key="preset_pill",
            ) or "Üniversite Öğrencisi"
            p = PRESETS[preset_choice]

            engine_label = st.segmented_control(
                "Aktif tahmin motoru",
                options=["XGBoost (Önerilen)", "SVM (CV Şampiyonu)"],
                default="XGBoost (Önerilen)",
                key="engine_selector",
            ) or "XGBoost (Önerilen)"
            engine_mode = "xgboost" if "XGBoost" in engine_label else "champion"

            c1, c2 = st.columns(2)
            age = c1.number_input("Yaş", min_value=13, max_value=75, value=p["age"], step=1)
            gender_tr = c2.selectbox(
                "Cinsiyet",
                options=list(GENDER_LABELS_TR.values()),
                index=list(GENDER_LABELS_TR.values()).index(p["gender"]),
            )
            occ_tr = st.selectbox(
                "Meslek / Öğrenim Durumu",
                options=list(OCC_LABELS_TR.values()),
                index=list(OCC_LABELS_TR.values()).index(p["occupation"]),
            )
            rel_tr = st.selectbox(
                "İlişki Durumu",
                options=list(REL_LABELS_TR.values()),
                index=list(REL_LABELS_TR.values()).index(p["relationship"]),
            )

            usage_options_tr = [USAGE_LABELS_TR[k] for k in DAILY_USAGE_ORDER]
            usage_tr = st.select_slider(
                "Günlük ortalama sosyal medya süresi",
                options=usage_options_tr,
                value=p["usage"],
            )
            selected_platforms = st.multiselect(
                "Düzenli kullandığınız platformlar",
                options=KNOWN_PLATFORMS,
                default=p["platforms"],
                placeholder="En az bir platform seçin",
            )
            if not selected_platforms:
                selected_platforms = ["YouTube"]

            render_html('<div style="height:1px;background:#EEF2F8;margin:0.85rem 0;"></div>')
            render_html('<div class="bento-title" style="font-size:0.9rem;margin-bottom:0.45rem;">Günlük alışkanlık ölçeği (1 = Hiç, 5 = Her Zaman)</div>')

            purposeless = st.slider("Belirli bir amaç olmadan gezinme", 1, 5, p["purposeless"])
            distracted = st.slider("Meşgulken sosyal medyadan dikkat dağılması", 1, 5, p["distracted"])
            restless = st.slider("Bir süre kullanmayınca huzursuzluk", 1, 5, p["restless"])
            comp_freq = st.slider("Başkalarıyla kendini kıyaslama sıklığı", 1, 5, p["comp_freq"])
            comp_feel = st.slider("Kıyaslamaların hissettirdiği (1: Olumsuz — 5: Olumlu)", 1, 5, p["comp_feel"])
            validation = st.slider("Beğeni ve etkileşimle onay arama", 1, 5, p["validation"])

    user_input = UserProfileInput(
        age=int(age),
        gender=GENDER_TR_TO_EN[gender_tr],
        relationship_status=REL_TR_TO_EN[rel_tr],
        occupation_status=OCC_TR_TO_EN[occ_tr],
        daily_usage_band=USAGE_TR_TO_EN[usage_tr],
        platforms=selected_platforms,
        purposeless_use=purposeless,
        distracted_while_busy=distracted,
        restless_without_sm=restless,
        social_comparison_freq=comp_freq,
        social_comparison_feeling=comp_feel,
        validation_seeking=validation,
    )
    res = engine.predict(user_input, engine_mode=engine_mode)
    rb = res["risk_band"]
    persona = res["persona"]

    with col_report:
        # Top 3 KPI Cards
        k1, k2, k3 = st.columns(3, gap="medium")
        with k1:
            render_kpi_card(
                f"Yüksek risk ({res['classifier_name']})",
                f"%{fmt_tr(res['risk_probability_pct'], 1)}",
                f"{rb['label']} · Karar eşiği %50",
                "alert" if rb["tone"] == "high" else "shield",
                rb["bg"],
                value_color=rb["color"],
            )
        with k2:
            score_diff = res["predicted_fatigue_score"] - 3.50
            diff_txt = f"Eşiğin {fmt_tr(abs(score_diff), 2)} puan {'üzerinde' if score_diff >= 0 else 'altında'}"
            render_kpi_card(
                "Tahmini yorgunluk skoru",
                f"{fmt_tr(res['predicted_fatigue_score'], 2)} / 5",
                f"{diff_txt} ({res['regressor_name'].replace(' Regressor', '')})",
                "cpu",
                "#EEF0FF",
            )
        with k3:
            render_kpi_card(
                "K-Means kullanıcı personası",
                persona["short_name"],
                f"Küme riski: %{fmt_tr(persona['external_high_fatigue_pct'], 1)} · Uyku: {fmt_tr(persona['external_mean_sleep_issues'], 2)}/5",
                "users",
                "#ECFDF5",
                value_size="1.26rem",
            )

        # Executive Summary Callout
        render_html(
            f"""
            <div class="bento-card" style="padding:1rem 1.25rem; border-left:4px solid {rb['color']};">
                <div style="font-size:0.87rem; color:#1E293B; line-height:1.58;">
                    <strong>Özet Değerlendirme ({persona['persona_name']}):</strong> {rb['note']} {persona['summary']}
                </div>
            </div>
            """
        )

        # Live XGBoost TreeSHAP + Dumbbell Benchmark (2 side-by-side or stacked clean cards)
        with surface_card():
            render_html(
                """
                <div class="bento-header">
                    <div class="bento-title" style="padding-top:0.15rem;">Canlı XGBoost TreeSHAP açıklaması</div>
                    <div class="bento-subtitle" style="margin:0;">Kişiye özel karar katkıları</div>
                </div>
                <div class="bento-subtitle">
                    Her çubuk, o alışkanlığınızın yüksek yorgunluk olasılığını ne yönde ittiğini (exact Shapley log-odds) gösterir.
                </div>
                """
            )
            st.plotly_chart(
                build_user_shap_chart(res["shap_explanation"]["top_factors"]),
                use_container_width=True,
                config={"displayModeBar": False},
            )

        with surface_card():
            render_html(
                """
                <div class="bento-title" style="padding-top:0.15rem;">Alışkanlık profiliniz vs. dengeli grup ortalaması</div>
                <div class="bento-subtitle">En düşük yorgunluğa sahip K-Means dengeli küme ortalamasıyla farkınız</div>
                """
            )
            st.plotly_chart(
                build_benchmark_chart(res["user_habits"], res["balanced_benchmark"]),
                use_container_width=True,
                config={"displayModeBar": False},
            )

        # Counterfactual Action Plan
        render_html('<div class="bento-title" style="margin:0.85rem 0 0.5rem 0.1rem;">Öncelikli eylem planı (Model tabanlı karşı-olgusal etki)</div>')
        if res["recommended_actions"]:
            for idx, act in enumerate(res["recommended_actions"], start=1):
                render_html(
                    f"""
                    <div class="action-card">
                        <div class="action-title">{idx}. {act['title']}</div>
                        <div class="action-detail">{act['detail']}</div>
                        <div class="action-delta">
                            Tahmini risk düşüşü: −{fmt_tr(act['proba_drop_pct'], 1)} puan (Yeni risk: %{fmt_tr(act['new_proba_pct'], 1)}) · Skor: −{fmt_tr(act['score_drop'], 2)}
                        </div>
                    </div>
                    """
                )
        else:
            render_html(
                f"""
                <div class="action-card" style="border-left-color:#10B981;">
                    <div class="action-title">Mevcut dengeli alışkanlıklarınızı koruyun</div>
                    <div class="action-detail">{persona['advice']}</div>
                </div>
                """
            )

        # Inline Interactive What-If Simulator
        with st.expander("Canlı What-If (Ya Şöyle Olsaydı?) Alışkanlık Simülatörü", expanded=False):
            sc1, sc2 = st.columns([1.0, 1.3], gap="medium")
            with sc1:
                sim_usage_tr = st.select_slider(
                    "Hedef günlük süre",
                    options=[USAGE_LABELS_TR[k] for k in DAILY_USAGE_ORDER],
                    value=usage_tr,
                    key="sim_usage",
                )
                sim_distracted = st.slider("Hedef meşgulken bölünme", 1, 5, max(1, distracted - 1), key="sim_dist")
                sim_purposeless = st.slider("Hedef amaçsız gezinme", 1, 5, max(1, purposeless - 1), key="sim_purp")
                sim_comp = st.slider("Hedef sosyal kıyaslama", 1, 5, max(1, comp_freq - 1), key="sim_comp")
                sim_restless = st.slider("Hedef huzursuzluk", 1, 5, max(1, restless - 1), key="sim_rest")

            sim_input = UserProfileInput(
                age=int(age),
                gender=GENDER_TR_TO_EN[gender_tr],
                relationship_status=REL_TR_TO_EN[rel_tr],
                occupation_status=OCC_TR_TO_EN[occ_tr],
                daily_usage_band=USAGE_TR_TO_EN[sim_usage_tr],
                platforms=selected_platforms,
                purposeless_use=sim_purposeless,
                distracted_while_busy=sim_distracted,
                restless_without_sm=sim_restless,
                social_comparison_freq=sim_comp,
                social_comparison_feeling=comp_feel,
                validation_seeking=validation,
            )
            sim_res = engine.predict(sim_input, engine_mode=engine_mode)
            delta_p = sim_res["risk_probability_pct"] - res["risk_probability_pct"]
            delta_s = sim_res["predicted_fatigue_score"] - res["predicted_fatigue_score"]

            with sc2:
                render_html(
                    f"""
                    <div style="display:flex; gap:0.8rem; margin-bottom:0.75rem;">
                        <div class="bento-card" style="flex:1; margin:0; padding:0.85rem 1rem;">
                            <div class="saas-kpi-label">Simüle risk</div>
                            <div class="saas-kpi-value" style="font-size:1.5rem;color:{sim_res['risk_band']['color']};">%{fmt_tr(sim_res['risk_probability_pct'], 1)}</div>
                            <div class="saas-kpi-sub">Değişim: <strong>{delta_p:+.1f} puan</strong></div>
                        </div>
                        <div class="bento-card" style="flex:1; margin:0; padding:0.85rem 1rem;">
                            <div class="saas-kpi-label">Simüle skor</div>
                            <div class="saas-kpi-value" style="font-size:1.5rem;">{fmt_tr(sim_res['predicted_fatigue_score'], 2)} / 5</div>
                            <div class="saas-kpi-sub">Değişim: <strong>{delta_s:+.2f}</strong> · {sim_res['persona']['short_name']}</div>
                        </div>
                    </div>
                    """
                )
                st.plotly_chart(
                    build_simulator_chart(res["risk_probability_pct"], sim_res["risk_probability_pct"]),
                    use_container_width=True,
                    config={"displayModeBar": False},
                )

        # Matched FP-Growth Rules
        render_html('<div class="bento-title" style="margin:0.85rem 0 0.5rem 0.1rem;">Profilinizle eşleşen FP-Growth birliktelik kuralları</div>')
        if res["matched_rules"]:
            for r in res["matched_rules"]:
                ant_clean = " + ".join(a.replace("Platform: ", "").replace(" (4-5)", "") for a in r["antecedents"])
                render_html(
                    f"""
                    <div class="rule-card">
                        <div class="rule-expr"><strong>{ant_clean}</strong> &rarr; <span style="color:#DC2626;font-weight:700;">{r['consequent']}</span></div>
                        <div class="rule-badges">
                            <span class="soft-badge" style="background:#EEF0FF;color:#4338CA;">Güven: %{fmt_tr(r['confidence']*100, 1)}</span>
                            <span class="soft-badge" style="background:#FEF3C7;color:#B45309;">Lift: {fmt_tr(r['lift'], 2)}x</span>
                            <span class="soft-badge" style="background:#F1F5F9;color:#475569;">Destek: %{fmt_tr(r['support']*100, 1)}</span>
                        </div>
                    </div>
                    """
                )
        else:
            render_html(
                """
                <div class="bento-card" style="padding:0.9rem 1.15rem; border-left:3.5px solid #10B981;">
                    <div style="font-size:0.85rem; color:#047857; font-weight:500;">
                        Mevcut profiliniz yüksek risk üreten (Lift ≥ 1,25, Güven ≥ %65) hiçbir FP-Growth risk kombinasyonuyla eşleşmiyor.
                    </div>
                </div>
                """
            )


# ---------------------------------------------------------------------------
# PAGE 3: KÜMELEME (K-Means Persona Segmentation)
# ---------------------------------------------------------------------------
def page_clustering(engine: DigitalFatigueEngine) -> None:
    c_sum = engine.clustering_summary
    clusters = sorted(c_sum["clusters"], key=lambda c: c["external_mean_fatigue_score"])
    ext = c_sum["external_validation"]

    render_html(
        """
        <div class="bento-title" style="font-size:1.4rem; margin-bottom:0.2rem;">K-Means kullanıcı segmentasyonu</div>
        <div class="bento-subtitle" style="margin-bottom:1.1rem;">
            Psikolojik çıktı değişkenleri kullanılmadan yalnızca 7 davranışsal alışkanlıkla keşfedilen 3 gözetimsiz dijital kullanıcı personası
        </div>
        """
    )

    accents = [
        ("#10B981", "#ECFDF5", "Düşük Risk Segmenti"),
        ("#F59E0B", "#FFFBEB", "Orta Risk Segmenti"),
        ("#5B4CE6", "#EEF0FF", "Yüksek Risk Segmenti"),
    ]
    cols = st.columns(3, gap="medium")
    for col, c, (accent, soft_bg, tag) in zip(cols, clusters, accents):
        with col:
            render_html(
                f"""
                <div class="bento-card" style="border-top:4px solid {accent}; min-height:275px;">
                    <span class="soft-badge" style="background:{soft_bg}; color:{accent}; margin-bottom:0.55rem;">{tag}</span>
                    <div class="bento-title" style="font-size:1.06rem; margin-bottom:0.35rem;">{c['persona_name']}</div>
                    <div style="font-size:0.82rem; color:#64748B; margin-bottom:0.85rem; line-height:1.48;">{c['summary']}</div>
                    <div class="legend-list">
                        <div class="legend-row">
                            <span class="legend-left">Katılımcı payı</span>
                            <span class="legend-count">{c['count']} (%{fmt_tr(c['pct'], 1)})</span>
                        </div>
                        <div class="legend-row">
                            <span class="legend-left">Ort. günlük süre</span>
                            <span class="legend-count">{fmt_tr(c['mean_habits']['daily_usage_hours'], 2)} saat</span>
                        </div>
                        <div class="legend-row">
                            <span class="legend-left">Dışsal yorgunluk skoru</span>
                            <span class="legend-count" style="color:{accent};">{fmt_tr(c['external_mean_fatigue_score'], 2)} / 5</span>
                        </div>
                        <div class="legend-row">
                            <span class="legend-left">Yüksek risk oranı</span>
                            <span class="legend-count">%{fmt_tr(c['external_high_fatigue_pct'], 1)}</span>
                        </div>
                    </div>
                </div>
                """
            )

    left, right = st.columns([1.45, 1.0], gap="medium")
    with left:
        with surface_card():
            render_html(
                """
                <div class="bento-title" style="padding-top:0.15rem;">Kümelere göre alışkanlık profili karşılaştırması</div>
                <div class="bento-subtitle">5 temel Likert davranış göstergesinin 3 persona üzerindeki ortalamaları</div>
                """
            )
            st.plotly_chart(build_cluster_comparison_chart(clusters), use_container_width=True, config={"displayModeBar": False})

    with right:
        with surface_card():
            render_html(
                f"""
                <div class="bento-title" style="padding-top:0.15rem;">Küme sayısı (k) ve dışsal doğrulama</div>
                <div class="bento-subtitle">Kruskal-Wallis H = {fmt_tr(ext['fatigue_kruskal_H'], 2)} (p = {ext['fatigue_kruskal_p']:.2e})</div>
                """
            )
            k_df = pd.DataFrame(c_sum["k_evaluation"])
            fig_k = go.Figure()
            fig_k.add_trace(
                go.Scatter(
                    x=k_df["k"],
                    y=k_df["silhouette"],
                    mode="lines+markers",
                    name="Silhouette Skoru",
                    line=dict(color="#5B4CE6", width=2.8),
                    marker=dict(size=[12 if k == 3 else 8 for k in k_df["k"]], color=["#F97316" if k == 3 else "#5B4CE6" for k in k_df["k"]], line=dict(color="#FFFFFF", width=2)),
                )
            )
            fig_k.update_layout(
                height=260,
                margin=dict(l=8, r=12, t=10, b=24),
                paper_bgcolor="#FFFFFF",
                plot_bgcolor="#FFFFFF",
                font=dict(family="Inter, sans-serif", size=11.5, color="#334155"),
                xaxis=dict(title="Küme Sayısı (k)", dtick=1, showgrid=False),
                yaxis=dict(title="Silhouette Skoru", gridcolor="#F1F5F9"),
            )
            st.plotly_chart(fig_k, use_container_width=True, config={"displayModeBar": False})
            render_html(
                f"""
                <div class="chart-footnote">
                    2B PCA açıklanan varyans: <strong>%{fmt_tr(c_sum['pca_explained_variance_2d']*100, 1)}</strong> ·
                    Uyku sorunu ayrışması: <strong>H = {fmt_tr(ext['sleep_kruskal_H'], 2)} (p = {ext['sleep_kruskal_p']:.2e})</strong>
                </div>
                """
            )


# ---------------------------------------------------------------------------
# PAGE 4: BİRLİKTELİK ANALİZİ (FP-Growth Explorer)
# ---------------------------------------------------------------------------
def page_rules(engine: DigitalFatigueEngine) -> None:
    a_sum = engine.association_data
    raw_rules = a_sum["top_rules"]

    rows = []
    for r in raw_rules:
        ant = " + ".join(a.replace("Platform: ", "").replace(" (4-5)", "") for a in r["antecedents"])
        rows.append(
            {
                "Öncül (Alışkanlık / Platform)": ant,
                "Sonuç": r["consequent"],
                "rule_text": f"{ant} → {r['consequent']}",
                "support_pct": round(r["support"] * 100, 1),
                "confidence_pct": round(r["confidence"] * 100, 1),
                "lift": round(r["lift"], 2),
            }
        )
    df_rules = pd.DataFrame(rows)

    render_html(
        f"""
        <div class="bento-title" style="font-size:1.4rem; margin-bottom:0.2rem;">FP-Growth birliktelik kuralları gezgini</div>
        <div class="bento-subtitle" style="margin-bottom:1.1rem;">
            Toplam {a_sum['total_actionable_rules']} eyleme dönük risk kuralı arasından en güçlü {len(df_rules)} kombinasyonu canlı filtreleyin
        </div>
        """
    )

    with surface_card():
        f1, f2, f3, f4 = st.columns([1.15, 1.0, 1.0, 1.35], gap="medium")
        consequents = ["Tümü"] + sorted(df_rules["Sonuç"].unique().tolist())
        chosen_cons = f1.selectbox("Hedef risk sonucu", consequents)
        min_conf = f2.slider("Min. Güven (%)", 65, 90, 70)
        min_lift = f3.slider("Min. Lift (x)", 1.25, 1.85, 1.40, step=0.05)
        search_q = f4.text_input("Platform veya alışkanlık ara", placeholder="Örn: Instagram, Kıyaslama, TikTok...")

    filtered = df_rules[(df_rules["confidence_pct"] >= min_conf) & (df_rules["lift"] >= min_lift)]
    if chosen_cons != "Tümü":
        filtered = filtered[filtered["Sonuç"] == chosen_cons]
    if search_q.strip():
        filtered = filtered[filtered["rule_text"].str.contains(search_q.strip(), case=False, na=False)]

    left, right = st.columns([1.25, 1.25], gap="medium")
    with left:
        with surface_card():
            render_html(
                f"""
                <div class="bento-title" style="padding-top:0.15rem;">Destek vs. Güven dağılımı (Lift ölçekli)</div>
                <div class="bento-subtitle">Filtreyle eşleşen <strong>{len(filtered)}</strong> kural gösteriliyor</div>
                """
            )
            if not filtered.empty:
                st.plotly_chart(build_rules_scatter(filtered), use_container_width=True, config={"displayModeBar": False})
            else:
                st.info("Seçili eşiklerle eşleşen kural bulunamadı. Filtreleri biraz genişletin.")

    with right:
        with surface_card():
            render_html(
                """
                <div class="bento-title" style="padding-top:0.15rem;">En güçlü eşleşen kurallar</div>
                <div class="bento-subtitle">Lift ve Güven değerine göre sıralı</div>
                """
            )
            if not filtered.empty:
                top_show = filtered.sort_values(["lift", "confidence_pct"], ascending=False).head(8)
                for row in top_show.itertuples():
                    render_html(
                        f"""
                        <div class="rule-card">
                            <div class="rule-expr"><strong>{row._1}</strong> &rarr; <span style="color:#DC2626;font-weight:700;">{row.Sonuç}</span></div>
                            <div class="rule-badges">
                                <span class="soft-badge" style="background:#EEF0FF;color:#4338CA;">Güven: %{fmt_tr(row.confidence_pct, 1)}</span>
                                <span class="soft-badge" style="background:#FEF3C7;color:#B45309;">Lift: {fmt_tr(row.lift, 2)}x</span>
                                <span class="soft-badge" style="background:#F1F5F9;color:#475569;">Destek: %{fmt_tr(row.support_pct, 1)}</span>
                            </div>
                        </div>
                        """
                    )
            else:
                st.info("Gösterilecek kural yok.")


# ---------------------------------------------------------------------------
# PAGE 5: YÖNTEMLER & XAI (CRISP-DM, XGBoost Diagnostics, Zero-Leakage Audit)
# ---------------------------------------------------------------------------
def page_methods(engine: DigitalFatigueEngine) -> None:
    m = engine.model_metrics
    xgb_xai = m["classification"]["xgboost_xai"]
    xgb_cls = m["classification"]["models"]["XGBoost"]
    xgb_reg = m["regression"]["models"]["XGBoost Regressor"]

    render_html(
        """
        <div class="bento-title" style="font-size:1.4rem; margin-bottom:0.2rem;">Yöntemler, XGBoost XAI ve model şeffaflığı</div>
        <div class="bento-subtitle" style="margin-bottom:1.1rem;">
            7 sınıflandırma + 4 regresyon algoritmasının sızıntısız 5-katlı CV karşılaştırması, ROC/PR eğrileri ve hiperparametre denetimi
        </div>
        """
    )

    k1, k2, k3, k4 = st.columns(4, gap="medium")
    with k1:
        render_kpi_card("XGBoost Test ROC-AUC", fmt_tr(xgb_cls["test_roc_auc"], 4), f"Test PR-AUC: {fmt_tr(xgb_cls['test_pr_auc'], 4)}", "cpu", "#EEF0FF")
    with k2:
        render_kpi_card("XGBoost 5-Kat CV", fmt_tr(xgb_cls["cv_roc_auc_mean"], 4), f"± {fmt_tr(xgb_cls['cv_roc_auc_std'], 4)} (Sıfır sızıntı)", "target", "#ECFDF5")
    with k3:
        sens = xgb_xai["straight_liner_sensitivity"]
        render_kpi_card("Duyarlılık Testi (n=471)", fmt_tr(sens["cv_roc_auc_mean"], 4), "10 düz-çizgi kayıt çıkarıldığında", "shield", "#EFF6FF")
    with k4:
        render_kpi_card("XGBoost Regresyon RMSE", fmt_tr(xgb_reg["cv_rmse_mean"], 4), f"Test MAE: {fmt_tr(xgb_reg['test_mae'], 3)} · R²: {fmt_tr(xgb_reg['test_r2'], 3)}", "link", "#FEF3C7")

    # Interactive ROC & PR Curves
    c_roc, c_pr = st.columns(2, gap="medium")
    with c_roc:
        with surface_card():
            render_html('<div class="bento-title" style="padding-top:0.15rem;">İnteraktif ROC eğrileri (7 algoritma)</div><div class="bento-subtitle">XGBoost kalın mor çizgiyle vurgulanmıştır</div>')
            st.plotly_chart(build_interactive_roc_pr(m, "roc"), use_container_width=True, config={"displayModeBar": False})

    with c_pr:
        with surface_card():
            render_html('<div class="bento-title" style="padding-top:0.15rem;">İnteraktif Precision–Recall eğrileri</div><div class="bento-subtitle">Pozitif sınıf (Yüksek Dijital Yorgunluk) dengeli duyarlılık analizi</div>')
            st.plotly_chart(build_interactive_roc_pr(m, "pr"), use_container_width=True, config={"displayModeBar": False})

    # 5-Fold Stability + Regression Comparison
    c_cv, c_reg = st.columns([1.25, 1.0], gap="medium")
    with c_cv:
        with surface_card():
            render_html('<div class="bento-title" style="padding-top:0.15rem;">5-Katlı Stratified CV kararlılık analizi</div><div class="bento-subtitle">Her modelin 5 kat bazındaki ROC-AUC dağılımı ve ortalaması</div>')
            st.plotly_chart(build_cv_stability_chart(m), use_container_width=True, config={"displayModeBar": False})

    with c_reg:
        reg_rows = []
        for rname, rvals in sorted(m["regression"]["models"].items(), key=lambda kv: kv[1]["cv_rmse_mean"]):
            is_xgb = "XGBoost" in rname
            chip_cls = "model-chip model-chip-xgb" if is_xgb else "model-chip"
            reg_rows.append(
                f"""
                <tr>
                    <td><span class="{chip_cls}">{rname}</span></td>
                    <td class="num"><strong>{fmt_tr(rvals['cv_rmse_mean'], 4)}</strong></td>
                    <td class="num">{fmt_tr(rvals['test_rmse'], 4)}</td>
                    <td class="num">{fmt_tr(rvals['test_r2'], 3)}</td>
                </tr>
                """
            )
        xgb_params_str = ", ".join(f"<code>{k}={v}</code>" for k, v in xgb_cls["best_params"].items())
        render_html(
            f"""
            <div class="bento-card">
                <div class="bento-title">Regresyon algoritmaları (1,0–5,0 skor)</div>
                <div class="bento-subtitle">5-Katlı CV RMSE değerine göre sıralı</div>
                <table class="rank-table">
                    <thead>
                        <tr><th>Model</th><th class="num">CV RMSE</th><th class="num">Test RMSE</th><th class="num">Test R²</th></tr>
                    </thead>
                    <tbody>{"".join(reg_rows)}</tbody>
                </table>
                <div style="margin-top:1rem; padding-top:0.85rem; border-top:1px solid #EEF2F8; font-size:0.78rem; color:#475569; line-height:1.6;">
                    <strong>XGBoost Optimal Hiperparametreler:</strong><br/>{xgb_params_str}
                </div>
            </div>
            """
        )

    # High-res Publication Figures Gallery
    with surface_card():
        render_html('<div class="bento-title" style="padding-top:0.15rem;">Yayın kalitesinde analiz ve modelleme grafikleri</div><div class="bento-subtitle">CRISP-DM sürecinde üretilen yüksek çözünürlüklü EDA, XGBoost ve XAI çıktıları</div>')
        figure_catalog = {
            "7 Algoritma ROC / PR / F1 Karşılaştırması (XGBoost Dahil)": "07_model_comparison_roc_pr.png",
            "XGBoost Karmaşıklık Matrisi, Olasılık Ayrışımı ve Global TreeSHAP": "08_best_model_diagnostics.png",
            "Korelasyon Matrisi (Alışkanlıklar vs. Dijital Yorgunluk)": "03_correlation_heatmap.png",
            "Platform Bazlı Yorgunluk Farkları (Mann-Whitney U)": "06_platform_fatigue_comparison.png",
            "Günlük Süre ve Dikkat Dağılması Kutu Grafikleri": "05_habits_vs_fatigue_boxplots.png",
            "K-Means Kümeleme ve Dışsal Yorgunluk Doğrulaması": "09_kmeans_clustering_analysis.png",
            "FP-Growth Birliktelik Kuralları Analizi": "10_association_rules_analysis.png",
        }
        chosen_fig = st.selectbox("İncelemek istediğiniz grafiği seçin", list(figure_catalog.keys()), label_visibility="collapsed")
        fig_path = FIGURES_DIR / figure_catalog[chosen_fig]
        if fig_path.exists():
            st.image(str(fig_path), use_container_width=True)


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------
def main() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    engine = load_engine()
    active_page = render_top_navbar()

    if active_page == "overview":
        page_overview(engine)
    elif active_page == "analyzer":
        page_analyzer(engine)
    elif active_page == "clustering":
        page_clustering(engine)
    elif active_page == "rules":
        page_rules(engine)
    else:
        page_methods(engine)

    render_html(
        """
        <div class="page-footer">
            <span>DijitalYorgunluk · CRISP-DM &amp; XGBoost Veri Madenciliği Uygulaması (n = 481)</span>
            <span>Bu araç istatistiksel risk tahmini sunar; tıbbi veya psikolojik tanı yerine geçmez.</span>
        </div>
        """
    )


if __name__ == "__main__":
    main()
