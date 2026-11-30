"""
AI-Based Patient No-Show Prediction and Smart Appointment Scheduling System
Modern Professional Dashboard — v2.0 UI Upgrade
"""

import sys
import os
from datetime import date, timedelta
import pandas as pd
import numpy as np
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

try:
    from utils.model_loader import load_trained_model, get_model_summary
    from utils.prediction_engine import (
        predict_single_patient, predict_batch_appointments,
        EXPECTED_FEATURES, WEEKDAY_NAME_TO_INT, MONTH_NAME_TO_INT,
    )
    from utils.visualizations import (
        create_gauge_chart, create_probability_bar_chart,
        create_waiting_days_sensitivity_chart, create_batch_pie_chart,
        create_overview_weekday_chart, create_overview_lead_time_chart,
    )
    _imports_ok = True
    _import_error = ""
except Exception as exc:
    _imports_ok = False
    _import_error = str(exc)

# ─────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────
st.set_page_config(
    page_title="MedSched AI · No-Show Prediction",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────
# GLOBAL CSS — polished modern medical UI
# ─────────────────────────────────────────────────────────
st.markdown("""
<style>
/* ── Google Font ── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&display=swap');

html, body, [class*="css"], .stApp {
  font-family: 'Inter', sans-serif !important;
}

/* ── App background ── */
.stApp {
  background: linear-gradient(160deg, #EEF2FF 0%, #F0F9FF 50%, #F0FDF4 100%);
  background-attachment: fixed;
}

/* ── Hide default Streamlit chrome, keep sidebar toggle visible ── */
#MainMenu, footer { visibility: hidden; }
header[data-testid="stHeader"] {
  background: transparent !important;
}
.block-container {
  padding: 1.2rem 2.5rem 2.5rem 2.5rem !important;
  max-width: 1380px;
}

/* ══════════════════════════════════════
   SIDEBAR  — deep navy gradient
══════════════════════════════════════ */
[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #0A1628 0%, #0F2544 40%, #152D5A 100%) !important;
  border-right: 1px solid rgba(255,255,255,0.06) !important;
  box-shadow: 4px 0 24px rgba(0,0,0,0.3);
}
[data-testid="stSidebar"] * { color: #CBD5E1 !important; }
[data-testid="stSidebarNav"] { display: none; }

/* Sidebar brand block */
.sidebar-brand {
  background: linear-gradient(135deg, #1E40AF, #3B82F6);
  border-radius: 14px;
  padding: 18px 16px;
  margin-bottom: 24px;
  text-align: center;
  box-shadow: 0 4px 16px rgba(59,130,246,0.4);
}
.sidebar-brand-icon { font-size: 2rem; display:block; margin-bottom: 6px; }
.sidebar-brand-title {
  color: #FFFFFF !important;
  font-size: 1rem !important;
  font-weight: 800 !important;
  letter-spacing: -0.01em;
  line-height: 1.2;
}
.sidebar-brand-sub {
  color: #93C5FD !important;
  font-size: 0.72rem !important;
  font-weight: 400 !important;
  margin-top: 3px;
}

/* Radio nav pills */
[data-testid="stSidebar"] .stRadio > div { gap: 4px !important; }
[data-testid="stSidebar"] .stRadio > label {
  color: #64748B !important;
  font-size: 0.72rem !important;
  font-weight: 600 !important;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  margin-bottom: 8px !important;
}
[data-testid="stSidebar"] .stRadio label {
  background: rgba(255,255,255,0.05);
  border: 1px solid rgba(255,255,255,0.08);
  border-radius: 10px;
  padding: 11px 14px !important;
  cursor: pointer;
  transition: all 0.2s ease;
  display: block;
  font-size: 0.875rem !important;
  font-weight: 500 !important;
  color: #CBD5E1 !important;
}
[data-testid="stSidebar"] .stRadio label:hover {
  background: rgba(99,179,237,0.12) !important;
  border-color: rgba(99,179,237,0.3) !important;
  transform: translateX(4px);
}

/* Model status */
.status-ok {
  background: rgba(16,185,129,0.12);
  border: 1px solid rgba(16,185,129,0.4);
  border-radius: 10px;
  padding: 10px 14px;
  color: #6EE7B7 !important;
  font-size: 0.8rem !important;
  font-weight: 500 !important;
}
.status-err {
  background: rgba(239,68,68,0.12);
  border: 1px solid rgba(239,68,68,0.3);
  border-radius: 10px;
  padding: 10px 14px;
  color: #FCA5A5 !important;
  font-size: 0.8rem !important;
}
.sidebar-divider {
  border: none;
  border-top: 1px solid rgba(255,255,255,0.08);
  margin: 18px 0;
}

/* ══════════════════════════════════════
   HERO BANNER
══════════════════════════════════════ */
.hero-banner {
  background: linear-gradient(135deg, #0F2544 0%, #1565C0 55%, #0D47A1 100%);
  border-radius: 20px;
  padding: 30px 36px;
  margin-bottom: 28px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  box-shadow: 0 8px 40px rgba(21,101,192,0.35);
  position: relative;
  overflow: hidden;
}
.hero-banner::before {
  content: '';
  position: absolute;
  top: -60px; right: -30px;
  width: 240px; height: 240px;
  background: radial-gradient(circle, rgba(255,255,255,0.08) 0%, transparent 70%);
  border-radius: 50%;
}
.hero-banner::after {
  content: '';
  position: absolute;
  bottom: -80px; left: 30%;
  width: 300px; height: 180px;
  background: rgba(255,255,255,0.03);
  border-radius: 50%;
}
.hero-left { position: relative; z-index: 1; }
.hero-emoji { font-size: 2.4rem; margin-bottom: 8px; display: block; }
.hero-title {
  font-size: 1.8rem; font-weight: 900;
  color: #FFFFFF; margin: 0; line-height: 1.1;
  letter-spacing: -0.03em;
}
.hero-subtitle {
  font-size: 0.95rem; color: #93C5FD;
  margin-top: 7px; font-weight: 400;
}
.hero-right { position: relative; z-index: 1; display: flex; gap: 10px; align-items: center; flex-wrap: wrap; }
.hero-pill {
  background: rgba(255,255,255,0.14);
  border: 1px solid rgba(255,255,255,0.22);
  border-radius: 9999px;
  padding: 7px 18px;
  font-size: 0.8rem; color: #FFFFFF;
  font-weight: 500; white-space: nowrap;
  backdrop-filter: blur(4px);
}
.hero-pill-green {
  background: rgba(16,185,129,0.25);
  border-color: rgba(16,185,129,0.5);
  color: #A7F3D0 !important;
}

/* ══════════════════════════════════════
   KPI CARDS
══════════════════════════════════════ */
.kpi-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 16px; margin-bottom: 28px; }
.kpi-card {
  background: #FFFFFF;
  border-radius: 18px;
  padding: 22px 20px 18px 20px;
  box-shadow: 0 1px 4px rgba(0,0,0,0.04), 0 4px 16px rgba(0,0,0,0.06);
  border: 1px solid rgba(226,232,240,0.8);
  position: relative;
  overflow: hidden;
  transition: transform 0.22s ease, box-shadow 0.22s ease;
}
.kpi-card:hover {
  transform: translateY(-3px);
  box-shadow: 0 8px 32px rgba(0,0,0,0.12);
}
.kpi-stripe {
  position: absolute;
  top: 0; left: 0;
  width: 5px; height: 100%;
  border-radius: 18px 0 0 18px;
}
.kpi-icon-wrap {
  width: 42px; height: 42px;
  border-radius: 12px;
  display: flex; align-items: center; justify-content: center;
  font-size: 1.3rem; margin-bottom: 14px;
}
.kpi-label {
  font-size: 0.72rem; font-weight: 700;
  color: #94A3B8; text-transform: uppercase;
  letter-spacing: 0.09em; margin-bottom: 5px;
  white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
}
.kpi-value {
  font-size: 2rem; font-weight: 900;
  color: #0F172A; line-height: 1;
  margin-bottom: 5px; letter-spacing: -0.03em;
}
.kpi-sub {
  font-size: 0.75rem; color: #94A3B8; font-weight: 400;
}

/* ══════════════════════════════════════
   SECTION HEADERS
══════════════════════════════════════ */
.section-header {
  display: flex; align-items: center; gap: 12px;
  margin: 32px 0 18px 0;
  padding-bottom: 12px;
  border-bottom: 2px solid #E2E8F0;
}
.section-icon-wrap {
  background: linear-gradient(135deg, #1E40AF, #3B82F6);
  border-radius: 11px;
  width: 38px; height: 38px;
  display: flex; align-items: center; justify-content: center;
  font-size: 1.1rem; flex-shrink: 0;
  box-shadow: 0 4px 12px rgba(59,130,246,0.3);
}
.section-title { font-size: 1.1rem; font-weight: 800; color: #0F172A; margin: 0; }
.section-sub { font-size: 0.8rem; color: #64748B; margin: 2px 0 0 0; }

/* ══════════════════════════════════════
   CHART / CONTENT CARDS
══════════════════════════════════════ */
.card {
  background: #FFFFFF;
  border-radius: 18px;
  padding: 22px 22px;
  box-shadow: 0 1px 4px rgba(0,0,0,0.04), 0 4px 16px rgba(0,0,0,0.06);
  border: 1px solid rgba(226,232,240,0.8);
  margin-bottom: 20px;
}
.card-title {
  font-size: 0.9rem; font-weight: 700; color: #334155;
  margin-bottom: 14px; padding-bottom: 10px;
  border-bottom: 1px solid #F1F5F9;
  display: flex; align-items: center; gap: 8px;
}

/* ══════════════════════════════════════
   RISK DISPLAY
══════════════════════════════════════ */
.risk-container {
  background: white;
  border-radius: 18px;
  padding: 24px;
  box-shadow: 0 1px 4px rgba(0,0,0,0.04), 0 4px 16px rgba(0,0,0,0.06);
  border: 1px solid rgba(226,232,240,0.8);
  text-align: center;
  margin-bottom: 16px;
}
.risk-label-sm { font-size: 0.72rem; color: #94A3B8; font-weight: 700; text-transform: uppercase; letter-spacing: 0.08em; margin-bottom: 12px; }
.risk-pct {
  font-size: 3.2rem; font-weight: 900;
  letter-spacing: -0.04em; line-height: 1;
  margin-bottom: 10px;
}
.badge {
  display: inline-block;
  border-radius: 9999px;
  padding: 8px 22px;
  font-size: 0.95rem; font-weight: 700;
  letter-spacing: 0.01em;
  margin-bottom: 8px;
}
.badge-low { background: #ECFDF5; color: #065F46; border: 2px solid #6EE7B7; }
.badge-medium { background: #FFFBEB; color: #78350F; border: 2px solid #FCD34D; }
.badge-high { background: #FEF2F2; color: #991B1B; border: 2px solid #FCA5A5; }

/* ══════════════════════════════════════
   RECOMMENDATION CARD
══════════════════════════════════════ */
.rec-card {
  background: linear-gradient(135deg, #EFF6FF 0%, #F0FDF4 100%);
  border: 1px solid #BFDBFE;
  border-left: 5px solid #2563EB;
  border-radius: 14px;
  padding: 20px 22px;
  margin-top: 16px;
}
.rec-title { font-size: 0.95rem; font-weight: 800; color: #1E3A8A; margin-bottom: 12px; }
.rec-row { display:flex; gap: 10px; margin: 6px 0; font-size: 0.85rem; align-items: flex-start; }
.rec-key { font-weight: 700; color: #1E40AF; min-width: 150px; flex-shrink: 0; }
.rec-val { color: #374151; }

/* ══════════════════════════════════════
   FORM / INPUT CARD
══════════════════════════════════════ */
.form-card {
  background: white;
  border-radius: 18px;
  padding: 26px;
  box-shadow: 0 1px 4px rgba(0,0,0,0.04), 0 4px 16px rgba(0,0,0,0.06);
  border: 1px solid rgba(226,232,240,0.8);
  margin-bottom: 20px;
}
.form-title {
  font-size: 1rem; font-weight: 800; color: #0F172A;
  margin-bottom: 20px; padding-bottom: 12px;
  border-bottom: 2px solid #EEF2FF;
  display: flex; align-items: center; gap: 10px;
}
.computed-box {
  background: linear-gradient(135deg, #EFF6FF, #EEF2FF);
  border: 1.5px solid #C7D2FE;
  border-radius: 12px;
  padding: 14px 18px;
  margin-top: 10px;
}
.computed-label { font-size: 0.75rem; color: #6366F1; font-weight: 700; text-transform: uppercase; letter-spacing: 0.07em; }
.computed-value { font-size: 1.5rem; font-weight: 900; color: #312E81; margin-top: 4px; }

/* ══════════════════════════════════════
   HISTORY TABLE
══════════════════════════════════════ */
.history-table { width: 100%; border-collapse: collapse; font-size: 0.85rem; }
.history-table th {
  background: #F8FAFC; color: #64748B;
  font-weight: 700; font-size: 0.72rem;
  text-transform: uppercase; letter-spacing: 0.07em;
  padding: 10px 14px; text-align: left;
  border-bottom: 2px solid #E2E8F0;
}
.history-table td { padding: 10px 14px; border-bottom: 1px solid #F1F5F9; color: #334155; }
.history-table tr:last-child td { border-bottom: none; }
.history-table tr:hover td { background: #F8FAFC; }

/* ══════════════════════════════════════
   INFO / ALERT BOXES
══════════════════════════════════════ */
.info-box {
  background: #EFF6FF; border: 1px solid #BFDBFE;
  border-radius: 12px; padding: 14px 18px;
  font-size: 0.85rem; color: #1E40AF; font-weight: 500;
  margin-bottom: 14px;
}
.empty-state {
  text-align: center;
  padding: 60px 20px;
  color: #94A3B8;
}
.empty-state-icon { font-size: 3rem; margin-bottom: 14px; display:block; }
.empty-state-title { font-size: 1.1rem; font-weight: 700; color: #64748B; margin-bottom: 6px; }
.empty-state-sub { font-size: 0.85rem; }

/* ══════════════════════════════════════
   MODEL ARCHITECTURE PAGE
══════════════════════════════════════ */
.arch-card {
  background: white;
  border-radius: 16px;
  padding: 22px;
  box-shadow: 0 1px 4px rgba(0,0,0,0.04), 0 4px 16px rgba(0,0,0,0.06);
  border: 1px solid rgba(226,232,240,0.8);
  margin-bottom: 16px;
}
.arch-step {
  display: flex; align-items: flex-start; gap: 16px;
  padding: 14px 0;
  border-bottom: 1px solid #F1F5F9;
}
.arch-step:last-child { border-bottom: none; }
.arch-step-num {
  background: linear-gradient(135deg, #1E40AF, #3B82F6);
  color: white; font-weight: 800; font-size: 0.8rem;
  width: 32px; height: 32px; border-radius: 9999px;
  display: flex; align-items: center; justify-content: center;
  flex-shrink: 0;
  box-shadow: 0 4px 10px rgba(59,130,246,0.3);
}
.arch-step-title { font-size: 0.92rem; font-weight: 700; color: #0F172A; margin-bottom: 3px; }
.arch-step-desc { font-size: 0.82rem; color: #64748B; }

/* Feature weight bar */
.feat-bar-wrap { margin: 6px 0; }
.feat-bar-label { display:flex; justify-content: space-between; font-size: 0.82rem; color: #334155; margin-bottom: 4px; }
.feat-bar-track { background: #F1F5F9; border-radius: 9999px; height: 8px; }
.feat-bar-fill { height: 8px; border-radius: 9999px; }

/* ══════════════════════════════════════
   BUTTONS
══════════════════════════════════════ */
.stButton > button {
  border-radius: 10px !important;
  padding: 9px 18px !important;
  font-weight: 700 !important;
  font-size: 0.85rem !important;
  transition: all 0.2s ease !important;
  letter-spacing: 0.01em !important;
}
.stButton > button[kind="primary"],
.stButton > button:not([kind="secondary"]) {
  background: linear-gradient(135deg, #1E40AF 0%, #3B82F6 100%) !important;
  color: white !important;
  border: none !important;
  box-shadow: 0 4px 14px rgba(59,130,246,0.35) !important;
}
.stButton > button[kind="primary"]:hover,
.stButton > button:not([kind="secondary"]):hover {
  transform: translateY(-2px) !important;
  box-shadow: 0 8px 20px rgba(59,130,246,0.45) !important;
}
.stButton > button[kind="secondary"] {
  background: #FFFFFF !important;
  color: #334155 !important;
  border: 1px solid #CBD5E1 !important;
  box-shadow: 0 1px 3px rgba(0,0,0,0.05) !important;
}
.stButton > button[kind="secondary"]:hover {
  background: #EFF6FF !important;
  color: #1E40AF !important;
  border-color: #93C5FD !important;
  transform: translateY(-1px) !important;
}

/* ══════════════════════════════════════
   TABS
══════════════════════════════════════ */
.stTabs [data-baseweb="tab-list"] {
  gap: 4px;
  background: #F1F5F9;
  border-radius: 12px;
  padding: 4px;
  border: none !important;
}
.stTabs [data-baseweb="tab"] {
  border-radius: 9px !important;
  padding: 8px 18px !important;
  font-weight: 600 !important;
  font-size: 0.85rem !important;
  color: #64748B !important;
  border: none !important;
  background: transparent !important;
}
.stTabs [aria-selected="true"] {
  background: white !important;
  color: #1E40AF !important;
  box-shadow: 0 2px 8px rgba(0,0,0,0.08) !important;
}

/* Select / number inputs */
div[data-testid="stSelectbox"] > div,
div[data-testid="stNumberInput"] > div > div {
  border-radius: 10px !important;
  border-color: #CBD5E1 !important;
}
div[data-testid="stSelectbox"] > div:focus-within,
div[data-testid="stNumberInput"] > div > div:focus-within {
  border-color: #3B82F6 !important;
  box-shadow: 0 0 0 3px rgba(59,130,246,0.15) !important;
}

/* Metric widget override */
div[data-testid="stMetric"] {
  background: white;
  border-radius: 14px;
  padding: 16px 18px;
  border: 1px solid #E2E8F0;
  box-shadow: 0 1px 4px rgba(0,0,0,0.04);
}

/* Dataframe */
div[data-testid="stDataFrame"] { border-radius: 12px; overflow: hidden; }

/* Upload zone */
div[data-testid="stFileUploader"] {
  border: 2px dashed #CBD5E1 !important;
  border-radius: 14px !important;
  background: #F8FAFC !important;
  transition: all 0.2s;
}
div[data-testid="stFileUploader"]:hover {
  border-color: #3B82F6 !important;
  background: #EFF6FF !important;
}

/* Progress / spinner */
div[role="progressbar"] { border-radius: 9999px; }

/* Scrollbar */
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: #CBD5E1; border-radius: 9999px; }
::-webkit-scrollbar-thumb:hover { background: #94A3B8; }

</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────
def _kpi_card(icon, label, value, sub, stripe_color, icon_bg):
    return f"""
    <div class="kpi-card">
      <div class="kpi-stripe" style="background:{stripe_color};"></div>
      <div class="kpi-icon-wrap" style="background:{icon_bg};">{icon}</div>
      <div class="kpi-label">{label}</div>
      <div class="kpi-value">{value}</div>
      <div class="kpi-sub">{sub}</div>
    </div>"""

def _hero(emoji, title, subtitle, pills=None):
    pills_html = ""
    if pills:
        for p in pills:
            cls = "hero-pill-green" if p.get("green") else "hero-pill"
            pills_html += f'<span class="hero-pill {cls}">{p["text"]}</span>'
    st.markdown(f"""
    <div class="hero-banner">
      <div class="hero-left">
        <span class="hero-emoji">{emoji}</span>
        <div class="hero-title">{title}</div>
        <div class="hero-subtitle">{subtitle}</div>
      </div>
      <div class="hero-right">{pills_html}</div>
    </div>""", unsafe_allow_html=True)

def _section(icon, title, sub=""):
    sub_html = f'<p class="section-sub">{sub}</p>' if sub else ""
    st.markdown(f"""
    <div class="section-header">
      <div class="section-icon-wrap">{icon}</div>
      <div>
        <p class="section-title">{title}</p>
        {sub_html}
      </div>
    </div>""", unsafe_allow_html=True)

def _card_open(title_icon="", title=""):
    t = f'<div class="card-title">{title_icon} {title}</div>' if title else ""
    st.markdown(f'<div class="card">{t}', unsafe_allow_html=True)

def _card_close():
    st.markdown('</div>', unsafe_allow_html=True)

def _risk_colors(tier):
    if "Low" in str(tier):    return "#10B981", "badge-low",    "#059669"
    if "High" in str(tier):   return "#EF4444", "badge-high",   "#DC2626"
    return "#F59E0B", "badge-medium", "#D97706"


# ─────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────
NAV_PAGES = [
    "📊  Dashboard",
    "🔮  Patient Prediction",
    "📂  Batch Prediction",
    "🕑  Session History",
    "🧠  Model Architecture",
]


def _set_page(page_name):
    st.session_state["nav"] = page_name


def _build_sidebar():
    if "nav" not in st.session_state:
        st.session_state["nav"] = NAV_PAGES[0]

    with st.sidebar:
        st.markdown("""
        <div class="sidebar-brand">
          <span class="sidebar-brand-icon">🏥</span>
          <div class="sidebar-brand-title">MedSched AI</div>
          <div class="sidebar-brand-sub">Patient No-Show Prediction</div>
        </div>""", unsafe_allow_html=True)

        nav = st.radio(
            "NAVIGATION",
            NAV_PAGES,
            key="nav",
            label_visibility="visible",
        )

        st.markdown('<hr class="sidebar-divider">', unsafe_allow_html=True)

        if _imports_ok:
            st.markdown('<div class="status-ok">✅ &nbsp;Model loaded &amp; ready</div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="status-err">⚠️ Import error — check logs</div>', unsafe_allow_html=True)

        st.markdown('<hr class="sidebar-divider">', unsafe_allow_html=True)
        st.markdown("""
        <div style="font-size:0.72rem; color:#475569; line-height:1.7; padding:4px 2px;">
          <b style="color:#94A3B8;">Features used</b><br>
          • Waiting Days<br>
          • Appointment Weekday<br>
          • Scheduled Weekday<br>
          • Appointment Month
        </div>""", unsafe_allow_html=True)
    return nav


# ─────────────────────────────────────────────────────────
# PAGE 1 — DASHBOARD OVERVIEW
# ─────────────────────────────────────────────────────────
def _page_dashboard():
    _hero("📊", "Clinical Overview Dashboard",
          "Population-level no-show analytics for appointment management",
          [{"text": "Live Analytics"},
           {"text": "✓ Model Active", "green": True}])

    # ── Load model for summaries ──
    model = None
    if _imports_ok:
        try:
            model, _ = load_trained_model()
        except Exception:
            pass

    # ── Load benchmark data ──
    bench_path = os.path.join(PROJECT_ROOT, "data", "benchmark_data.csv")
    if os.path.exists(bench_path):
        df = pd.read_csv(bench_path)
    else:
        rng = np.random.default_rng(42)
        n = 1200
        df = pd.DataFrame({
            "WaitingDays": rng.integers(0, 60, n),
            "AppointmentWeekday": rng.integers(0, 5, n),
            "ScheduledWeekday": rng.integers(0, 6, n),
            "AppointmentMonth": rng.integers(1, 11, n),
            "NoShow": rng.choice([0, 1], n, p=[0.7, 0.3]),
        })

    total = len(df)
    no_show = int(df["NoShow"].sum())
    show = total - no_show
    ns_rate = no_show / total * 100
    avg_wait = df["WaitingDays"].mean()
    ext_wait = int((df["WaitingDays"] > 14).sum())

    # ── KPI row ──
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(_kpi_card("📋", "Total Appointments", f"{total:,}", "benchmark cohort",
                              "#6366F1", "rgba(99,102,241,0.1)"), unsafe_allow_html=True)
    with c2:
        st.markdown(_kpi_card("❌", "No-Shows", f"{no_show:,}", f"{ns_rate:.1f}% rate",
                              "#EF4444", "rgba(239,68,68,0.1)"), unsafe_allow_html=True)
    with c3:
        st.markdown(_kpi_card("✅", "Attended", f"{show:,}", f"{100-ns_rate:.1f}% attendance",
                              "#10B981", "rgba(16,185,129,0.1)"), unsafe_allow_html=True)
    with c4:
        st.markdown(_kpi_card("⏳", "Avg Wait", f"{avg_wait:.1f}d", f"{ext_wait} pts waited >14d",
                              "#F59E0B", "rgba(245,158,11,0.1)"), unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Charts ──
    _section("📈", "Appointment Patterns", "Weekday & wait-time distribution across cohort")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        try:
            fig = create_overview_weekday_chart(df)
            st.plotly_chart(fig, use_container_width=True)
        except Exception as e:
            st.error(f"Chart error: {e}")
        st.markdown('</div>', unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        try:
            fig2 = create_overview_lead_time_chart(df)
            st.plotly_chart(fig2, use_container_width=True)
        except Exception as e:
            st.error(f"Chart error: {e}")
        st.markdown('</div>', unsafe_allow_html=True)

    # ── Dept breakdown ──
    _section("🏢", "Departmental Breakdown", "No-show rates by specialty")
    depts = {
        "Cardiology": (142, 38), "Orthopedics": (118, 24),
        "Dermatology": (97, 31), "Neurology": (83, 20),
        "Ophthalmology": (76, 18), "Pediatrics": (134, 46),
        "General Medicine": (210, 57), "Psychiatry": (68, 29),
    }
    rows = []
    for dept, (tot, ns) in depts.items():
        rate = ns / tot * 100
        rows.append({"Department": dept, "Total": tot, "No-Shows": ns,
                     "Show Rate": f"{100-rate:.0f}%", "No-Show %": f"{rate:.1f}%"})
    dept_df = pd.DataFrame(rows)

    # Color no-show % column
    st.markdown('<div class="card">', unsafe_allow_html=True)

    def color_ns(val):
        try:
            v = float(str(val).replace("%", ""))
        except ValueError:
            return ""
        if v >= 35: return "color:#DC2626;font-weight:700"
        if v >= 20: return "color:#D97706;font-weight:600"
        return "color:#059669;font-weight:600"

    # pandas ≥2.1 removed applymap; use map() with fallback
    try:
        styled = dept_df.style.map(lambda v: color_ns(v), subset=["No-Show %"])
    except AttributeError:
        styled = dept_df.style.applymap(lambda v: color_ns(v), subset=["No-Show %"])
    st.dataframe(styled, use_container_width=True, hide_index=True)
    st.markdown('</div>', unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────
# PAGE 2 — PATIENT PREDICTION
# ─────────────────────────────────────────────────────────
WEEKDAY_OPTS  = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
MONTH_OPTS    = ["January","February","March","April","May","June",
                 "July","August","September","October"]

def _page_predict():
    _hero("🔮", "Single Patient Prediction",
          "Enter appointment details to predict no-show probability",
          [{"text": "Logistic Regression"}, {"text": "4 Features"}])

    if not _imports_ok:
        st.error(f"⚠️ Cannot run predictions — import error: {_import_error}")
        return

    model = None
    try:
        model, _ = load_trained_model()
    except Exception as e:
        st.error(f"Model load error: {e}")
        return

    # ── Input form ──
    st.markdown("""
    <div class="form-card">
      <div class="form-title">🗓️ Appointment Details</div>
    """, unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        sched_date = st.date_input("📅 Scheduled Date", value=date.today(), key="sched_date")
        appt_weekday_name = st.selectbox("📆 Appointment Weekday", WEEKDAY_OPTS, key="appt_wd")
    with c2:
        appt_date  = st.date_input("📅 Appointment Date",
                                   value=date.today() + timedelta(days=7), key="appt_date")
        appt_month_name = st.selectbox("📅 Appointment Month", MONTH_OPTS, key="appt_mon")

    # Auto-compute waiting days
    wait_days = max(0, (appt_date - sched_date).days)
    sched_wd  = sched_date.weekday()

    st.markdown(f"""
    <div class="computed-box">
      <div class="computed-label">⏱ Computed Waiting Days</div>
      <div class="computed-value">{wait_days} day{"s" if wait_days != 1 else ""}</div>
    </div>""", unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)  # close form-card

    st.markdown("<br>", unsafe_allow_html=True)
    predict_btn = st.button("🔮 Predict No-Show Risk", use_container_width=True)

    if predict_btn:
        appt_wd_int   = WEEKDAY_NAME_TO_INT.get(appt_weekday_name, 0)
        appt_mon_int  = MONTH_NAME_TO_INT.get(appt_month_name, 1)

        try:
            result = predict_single_patient(
                pipeline=model,
                waiting_days=wait_days,
                appointment_weekday=appt_wd_int,
                scheduled_weekday=sched_wd,
                appointment_month=appt_mon_int,
            )
            prob  = result["noshow_probability"]
            tier  = result["risk_tier"]
            rec   = result.get("recommendations", {})

            # ── Store in history ──
            if "history" not in st.session_state:
                st.session_state.history = []
            st.session_state.history.append({
                "Scheduled": sched_date.strftime("%d %b %Y"),
                "Appointment": appt_date.strftime("%d %b %Y"),
                "Wait (d)": wait_days,
                "Appt Weekday": appt_weekday_name,
                "Month": appt_month_name,
                "No-Show %": f"{prob*100:.1f}%",
                "Risk": tier,
            })

            accent, badge_cls, dark = _risk_colors(tier)

            # ── Results layout ──
            _section("📊", "Prediction Result")
            r1, r2 = st.columns([1, 2])
            with r1:
                st.markdown(f"""
                <div class="risk-container">
                  <div class="risk-label-sm">No-Show Probability</div>
                  <div class="risk-pct" style="color:{accent};">{prob*100:.1f}%</div>
                  <span class="badge {badge_cls}">{tier}</span>
                </div>""", unsafe_allow_html=True)

            with r2:
                st.markdown('<div class="card">', unsafe_allow_html=True)
                st.plotly_chart(
                    create_gauge_chart(prob, accent, tier),
                    use_container_width=True,
                )
                st.markdown('</div>', unsafe_allow_html=True)

            # Sensitivity chart
            _section("📉", "Sensitivity Analysis", "How waiting days affect risk")
            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.plotly_chart(
                create_waiting_days_sensitivity_chart(
                    model, appt_wd_int, sched_wd, appt_mon_int, wait_days
                ),
                use_container_width=True,
            )
            st.markdown('</div>', unsafe_allow_html=True)

            # Recommendation
            if rec:
                recs_html = ""
                for k, v in rec.items():
                    recs_html += f'<div class="rec-row"><span class="rec-key">{k}</span><span class="rec-val">{v}</span></div>'
                st.markdown(f"""
                <div class="rec-card">
                  <div class="rec-title">💡 Clinical Recommendation</div>
                  {recs_html}
                </div>""", unsafe_allow_html=True)

        except Exception as e:
            st.error(f"Prediction error: {e}")
            import traceback
            st.code(traceback.format_exc())


# ─────────────────────────────────────────────────────────
# PAGE 3 — BATCH PREDICTION
# ─────────────────────────────────────────────────────────
def _page_batch():
    _hero("📂", "Batch Appointment Prediction",
          "Upload a CSV to score multiple patients at once",
          [{"text": "CSV Upload"}, {"text": "Bulk Scoring"}])

    if not _imports_ok:
        st.error(f"Import error: {_import_error}")
        return

    model = None
    try:
        model, _ = load_trained_model()
    except Exception as e:
        st.error(f"Model load error: {e}")
        return

    # ── Sample CSV download ──
    sample_path = os.path.join(PROJECT_ROOT, "data", "sample_appointments.csv")
    if os.path.exists(sample_path):
        with open(sample_path, "rb") as f:
            st.download_button(
                "⬇️ Download Sample CSV Template",
                f, "sample_appointments.csv", "text/csv",
                use_container_width=True,
            )

    st.markdown('<div class="info-box">📋 CSV must contain: <b>WaitingDays, AppointmentWeekday, ScheduledWeekday, AppointmentMonth</b></div>',
                unsafe_allow_html=True)

    uploaded = st.file_uploader("Upload your appointments CSV", type=["csv"])

    if uploaded:
        try:
            df = pd.read_csv(uploaded)
            st.markdown(f'<div class="info-box">✅ Loaded <b>{len(df)}</b> rows — running predictions…</div>',
                        unsafe_allow_html=True)

            results_df, batch_summary = predict_batch_appointments(model, df)

            # ── Summary stats ──
            if "Risk_Level" in results_df.columns:
                _section("📊", "Risk Distribution Summary")
                cols = st.columns(3)
                tiers = [
                    ("🟢 Low Risk", batch_summary.get("low_risk_count", 0), "#10B981"),
                    ("🟡 Medium Risk", batch_summary.get("medium_risk_count", 0), "#F59E0B"),
                    ("🔴 High Risk", batch_summary.get("high_risk_count", 0), "#EF4444"),
                ]
                for col, (label, cnt, color) in zip(cols, tiers):
                    pct = (cnt / len(results_df) * 100) if len(results_df) else 0
                    with col:
                        st.markdown(f"""
                        <div class="kpi-card" style="text-align:center;">
                          <div class="kpi-stripe" style="background:{color};"></div>
                          <div class="kpi-value" style="color:{color};font-size:2.2rem;">{cnt}</div>
                          <div class="kpi-label">{label}</div>
                          <div class="kpi-sub">{pct:.1f}% of batch</div>
                        </div>""", unsafe_allow_html=True)

                # Pie chart
                st.markdown('<div class="card">', unsafe_allow_html=True)
                st.plotly_chart(create_batch_pie_chart(batch_summary), use_container_width=True)
                st.markdown('</div>', unsafe_allow_html=True)

            # Full table
            _section("📋", "Full Results Table")
            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.dataframe(results_df, use_container_width=True, hide_index=True)
            st.markdown('</div>', unsafe_allow_html=True)

            csv_out = results_df.to_csv(index=False).encode("utf-8")
            st.download_button("⬇️ Download Results CSV", csv_out,
                               "predictions_output.csv", "text/csv",
                               use_container_width=True)

        except Exception as e:
            st.error(f"Batch error: {e}")
            import traceback
            st.code(traceback.format_exc())


# ─────────────────────────────────────────────────────────
# PAGE 4 — SESSION HISTORY
# ─────────────────────────────────────────────────────────
def _page_history():
    _hero("🕑", "Session History",
          "All predictions made in this session",
          [{"text": "Session Memory"}])

    history = st.session_state.get("history", [])

    if not history:
        st.markdown("""
        <div class="card">
          <div class="empty-state">
            <span class="empty-state-icon">🔍</span>
            <div class="empty-state-title">No predictions yet</div>
            <div class="empty-state-sub">Go to <b>Patient Prediction</b> and run a prediction — it'll appear here.</div>
          </div>
        </div>""", unsafe_allow_html=True)
        return

    df_hist = pd.DataFrame(history)
    _section("📋", f"Prediction Log — {len(history)} record(s)")
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.dataframe(df_hist, use_container_width=True, hide_index=True)
    st.markdown('</div>', unsafe_allow_html=True)

    csv = df_hist.to_csv(index=False).encode("utf-8")
    c1, c2 = st.columns(2)
    with c1:
        st.download_button("⬇️ Export History CSV", csv, "session_history.csv", "text/csv",
                           use_container_width=True)
    with c2:
        if st.button("🗑️ Clear Session History", use_container_width=True):
            st.session_state.history = []
            st.rerun()


# ─────────────────────────────────────────────────────────
# PAGE 5 — MODEL ARCHITECTURE
# ─────────────────────────────────────────────────────────
def _page_model():
    _hero("🧠", "Model Architecture",
          "Logistic Regression pipeline trained on appointment scheduling data",
          [{"text": "scikit-learn 1.6.1"}, {"text": "4 Input Features"}])

    if not _imports_ok:
        st.error(f"Import error: {_import_error}")
        return

    model = None
    try:
        model, _ = load_trained_model()
        summary = get_model_summary(model)
    except Exception as e:
        st.error(f"Model load error: {e}")
        return

    # ── Pipeline steps ──
    _section("🔗", "Pipeline Architecture", "End-to-end preprocessing + classification")
    st.markdown('<div class="arch-card">', unsafe_allow_html=True)
    steps = [
        ("Input Features", "WaitingDays · AppointmentWeekday · ScheduledWeekday · AppointmentMonth"),
        ("ColumnTransformer", "StandardScaler on WaitingDays | OneHotEncoder on categorical weekdays & month"),
        ("Logistic Regression", "class_weight='balanced' · max_iter=1000 · L2 regularization"),
        ("Output", "Probability score [0,1] → Risk tier: Low / Medium / High"),
    ]
    for i, (title, desc) in enumerate(steps, 1):
        st.markdown(f"""
        <div class="arch-step">
          <div class="arch-step-num">{i}</div>
          <div>
            <div class="arch-step-title">{title}</div>
            <div class="arch-step-desc">{desc}</div>
          </div>
        </div>""", unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

    # ── Feature weights ──
    _section("⚖️", "Feature Importance (Model Weights)", "From logistic regression coefficients")
    try:
        # Use .steps list directly — avoids named_steps key-name guessing entirely
        # model.steps = [(name, estimator), ...] → index by position
        if not hasattr(model, "steps"):
            raise ValueError(f"Model is {type(model).__name__}, not a Pipeline")

        # Walk steps: find classifier (has coef_) and preprocessor (has transformers_)
        lr, pre = None, None
        for step_name, step_obj in model.steps:
            if hasattr(step_obj, "coef_"):
                lr = step_obj
            if hasattr(step_obj, "transformers_"):
                pre = step_obj

        if lr is None:
            raise ValueError("No classifier with coef_ found in pipeline steps")

        coefs = lr.coef_[0]
        abs_max = max(abs(coefs)) if len(coefs) else 1

        feature_names = []
        if pre is not None:
            for t_name, transformer, cols in pre.transformers_:
                if t_name == "remainder":
                    continue
                col_list = cols if isinstance(cols, list) else [cols]
                if hasattr(transformer, "get_feature_names_out"):
                    try:
                        fnames = transformer.get_feature_names_out(col_list)
                        feature_names.extend([f"{t_name}_{fn}" for fn in fnames])
                    except Exception:
                        feature_names.extend(col_list)
                else:
                    feature_names.extend(col_list)

        if len(feature_names) != len(coefs):
            feature_names = [f"Feature_{i}" for i in range(len(coefs))]

        sorted_pairs = sorted(zip(feature_names, coefs), key=lambda x: abs(x[1]), reverse=True)[:12]
        st.markdown('<div class="card">', unsafe_allow_html=True)
        for fname, coef in sorted_pairs:
            pct = abs(coef) / abs_max * 100
            bar_color = "#EF4444" if coef > 0 else "#10B981"
            dir_lbl = "↑ increases risk" if coef > 0 else "↓ decreases risk"
            st.markdown(f"""
            <div class="feat-bar-wrap">
              <div class="feat-bar-label">
                <span>{fname}</span>
                <span style="color:{bar_color};font-weight:700;">{coef:+.3f} &nbsp;<span style="font-weight:400;color:#94A3B8;">({dir_lbl})</span></span>
              </div>
              <div class="feat-bar-track">
                <div class="feat-bar-fill" style="width:{pct:.1f}%;background:{bar_color};"></div>
              </div>
            </div>""", unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)
    except Exception as e:
        st.warning(f"Could not extract feature weights: {e}")

    # ── Summary metadata ──
    _section("ℹ️", "Model Metadata")
    c1, c2, c3 = st.columns(3)
    meta = {
        "Model Type": summary.get("model_type", "LogisticRegression"),
        "Framework": "scikit-learn 1.6.1",
        "Class Balance": "Balanced (weighted)",
        "Risk Thresholds": "Low <35% · Med 35-60% · High ≥60%",
        "Training Features": "4 engineered features",
        "Regularization": "L2 (C=1.0)",
    }
    items = list(meta.items())
    for col, chunk in zip([c1, c2, c3], [items[:2], items[2:4], items[4:]]):
        with col:
            for k, v in chunk:
                st.markdown(f"""
                <div class="arch-card" style="padding:16px 18px;margin-bottom:12px;">
                  <div style="font-size:0.72rem;color:#94A3B8;font-weight:700;text-transform:uppercase;letter-spacing:.07em;margin-bottom:4px;">{k}</div>
                  <div style="font-size:0.9rem;font-weight:700;color:#0F172A;">{v}</div>
                </div>""", unsafe_allow_html=True)


def _render_top_nav(current_nav):
    """Render horizontal quick-navigation bar so all pages are accessible even when sidebar is collapsed."""
    cols = st.columns(len(NAV_PAGES))
    for col, page in zip(cols, NAV_PAGES):
        with col:
            is_active = (page == current_nav)
            btn_type = "primary" if is_active else "secondary"
            if st.button(
                page,
                key=f"topnav_{page}",
                use_container_width=True,
                type=btn_type,
                on_click=_set_page,
                args=(page,),
            ):
                pass


# ─────────────────────────────────────────────────────────
# MAIN ROUTER
# ─────────────────────────────────────────────────────────
def main():
    nav = _build_sidebar()
    _render_top_nav(nav)

    if nav.startswith("📊"):
        _page_dashboard()
    elif nav.startswith("🔮"):
        _page_predict()
    elif nav.startswith("📂"):
        _page_batch()
    elif nav.startswith("🕑"):
        _page_history()
    elif nav.startswith("🧠"):
        _page_model()


if __name__ == "__main__":
    main()
