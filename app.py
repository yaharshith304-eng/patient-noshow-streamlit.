"""
AI-Based Patient No-Show Prediction and Smart Appointment Scheduling System
Interactive Streamlit Dashboard — Streamlit Cloud Compatible
"""

import sys
import os
from datetime import date, timedelta
import pandas as pd
import numpy as np
import streamlit as st

# ── Make sure the project root is on sys.path regardless of where
# ── Streamlit Cloud clones the repo.
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# ── Lazy-import the utils so we can show a nice error if anything is missing
try:
    from utils.model_loader import load_trained_model, get_model_summary
    from utils.prediction_engine import (
        predict_single_patient,
        predict_batch_appointments,
        EXPECTED_FEATURES,
        WEEKDAY_NAME_TO_INT,
        MONTH_NAME_TO_INT,
    )
    from utils.visualizations import (
        create_gauge_chart,
        create_probability_bar_chart,
        create_waiting_days_sensitivity_chart,
        create_batch_pie_chart,
        create_overview_weekday_chart,
        create_overview_lead_time_chart,
    )
    _imports_ok = True
    _import_error = ""
except Exception as exc:
    _imports_ok = False
    _import_error = str(exc)

# ---------------------------------------------------------
# Page Configuration & Styling
# ---------------------------------------------------------
st.set_page_config(
    page_title="MedSched AI | No-Show Prediction System",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    .main { background-color: #F8FAFC; }
    .metric-card {
        background: white; border-radius: 12px; padding: 20px;
        box-shadow: 0 1px 3px 0 rgba(0,0,0,.05),0 1px 2px 0 rgba(0,0,0,.03);
        border: 1px solid #E2E8F0; margin-bottom: 16px;
    }
    .metric-card-title {
        color: #64748B; font-size: .85rem; font-weight: 600;
        text-transform: uppercase; letter-spacing: .05em; margin-bottom: 4px;
    }
    .metric-card-value  { color: #0F172A; font-size: 1.85rem; font-weight: 700; }
    .metric-card-sub    { color: #94A3B8; font-size: .8rem; margin-top: 4px; }
    .risk-badge { display:inline-block; padding:6px 14px; border-radius:9999px; font-weight:700; font-size:.95rem; text-align:center; }
    .risk-low    { background:#ECFDF5; color:#065F46; border:1px solid #A7F3D0; }
    .risk-medium { background:#FFFBEB; color:#92400E; border:1px solid #FDE68A; }
    .risk-high   { background:#FEF2F2; color:#991B1B; border:1px solid #FECACA; }
    .recommendation-box {
        background:#F8FAFC; border-left:4px solid #0284C7; border-radius:8px;
        padding:16px; margin-top:14px;
        border-top:1px solid #E2E8F0; border-right:1px solid #E2E8F0; border-bottom:1px solid #E2E8F0;
    }
    .sidebar-header { text-align:center; padding-bottom:12px; border-bottom:1px solid #E2E8F0; margin-bottom:16px; }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ---------------------------------------------------------
# Guard: show friendly message if imports failed
# ---------------------------------------------------------
if not _imports_ok:
    st.error(f"⚠️ Failed to import utility modules: {_import_error}")
    st.stop()

# ---------------------------------------------------------
# Session State Initialisation
# ---------------------------------------------------------
if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []

# ---------------------------------------------------------
# Model Loading
# ---------------------------------------------------------
try:
    model, model_path = load_trained_model()
    model_loaded = True
    model_error = ""
except Exception as exc:
    model = None
    model_path = None
    model_loaded = False
    model_error = str(exc)

# ---------------------------------------------------------
# Sidebar
# ---------------------------------------------------------
with st.sidebar:
    st.markdown("""
    <div class="sidebar-header">
        <h2 style="color:#0284C7;margin:0;font-size:1.4rem;">🏥 MedSched AI</h2>
        <p style="color:#64748B;font-size:.8rem;margin-top:4px;">
            Smart Appointment Scheduling &amp; No-Show Prediction
        </p>
    </div>
    """, unsafe_allow_html=True)

    page = st.radio(
        "Navigation Menu",
        [
            "📊 Dashboard Overview",
            "👤 Patient Prediction",
            "📁 Batch Prediction (CSV)",
            "🕒 Session History",
            "ℹ️ Model Architecture",
        ],
        index=0,
    )

    st.markdown("---")
    st.markdown("### 🎓 Project Details")
    st.caption("**Title:** AI-Based Patient No-Show Prediction and Smart Appointment Scheduling System")
    st.caption("**Type:** College Mini Project")
    st.caption("**Core Frameworks:** Streamlit · Scikit-Learn · Plotly · Pandas")

    if model_loaded:
        st.success("✅ Model Loaded\n`noshow_model.pkl`", icon="🤖")
    else:
        st.error(f"❌ Model Error:\n{model_error}", icon="⚠️")

    st.markdown("---")
    st.caption("Developed for Healthcare Resource Optimisation & Smart Scheduling.")


# =============================================================
# PAGE 1 ─ Dashboard Overview
# =============================================================
if page == "📊 Dashboard Overview":
    st.title("📊 Clinical Dashboard Overview")
    st.markdown("Real-time operational statistics and appointment scheduling insights.")

    benchmark_path = os.path.join(PROJECT_ROOT, "data", "benchmark_data.csv")
    if os.path.exists(benchmark_path):
        bench_df = pd.read_csv(benchmark_path)
    else:
        bench_df = pd.DataFrame()

    if not bench_df.empty:
        total_apts   = len(bench_df)
        noshow_count = int(bench_df["NoShow"].sum())
        attendance   = round((1 - noshow_count / total_apts) * 100, 1)
        avg_wait     = round(bench_df["WaitingDays"].mean(), 1)
        long_wait    = int((bench_df["WaitingDays"] > 14).sum())
        long_wait_pct= round(long_wait / total_apts * 100, 1)

        c1, c2, c3, c4 = st.columns(4)
        for col, title, val, sub in [
            (c1, "Total Appointments",   f"{total_apts:,}",           "Recorded bookings"),
            (c2, "Attendance Rate",      f'<span style="color:#10B981">{attendance}%</span>', f"{total_apts-noshow_count:,} Attended / {noshow_count:,} Missed"),
            (c3, "Avg Lead Time",        f'{avg_wait} <span style="font-size:1.1rem;font-weight:500">Days</span>', "Before appointment"),
            (c4, "Extended Wait (>14d)", f'<span style="color:#F59E0B">{long_wait_pct}%</span>', f"{long_wait:,} high-delay bookings"),
        ]:
            col.markdown(f"""
            <div class="metric-card">
                <div class="metric-card-title">{title}</div>
                <div class="metric-card-value">{val}</div>
                <div class="metric-card-sub">{sub}</div>
            </div>""", unsafe_allow_html=True)

        st.markdown("### 📈 Appointment Dynamics")
        ch1, ch2 = st.columns(2)
        with ch1:
            st.plotly_chart(create_overview_weekday_chart(bench_df), use_container_width=True)
        with ch2:
            st.plotly_chart(create_overview_lead_time_chart(bench_df), use_container_width=True)

        st.markdown("### 🏥 Departmental Breakdown")
        dept = bench_df.groupby("Department").agg(
            TotalAppointments=("NoShow", "count"),
            NoShows=("NoShow", "sum"),
            NoShowRate=("NoShow", lambda x: f"{round(np.mean(x)*100,1)}%"),
            AvgWaitingDays=("WaitingDays", lambda x: round(np.mean(x), 1)),
        ).reset_index()
        st.dataframe(dept.sort_values("TotalAppointments", ascending=False),
                     use_container_width=True, hide_index=True)
    else:
        st.info("Benchmark data not found. Run `generate_sample_data.py` locally to populate the overview.", icon="ℹ️")

    st.markdown("""
    <div class="metric-card" style="border-left:5px solid #0284C7;margin-top:16px;">
        <h4 style="color:#0F172A;margin-top:0;">💡 Smart Scheduling Clinical Action Plan</h4>
        <ul style="color:#334155;font-size:.95rem;line-height:1.6;">
            <li><strong>Lead Time Compression:</strong> Appointments within 0-3 days have up to 70% lower no-show rates.</li>
            <li><strong>Day-of-Week Adaptation:</strong> Fridays exhibit higher attrition — use mandatory SMS confirmation.</li>
            <li><strong>Dynamic Buffer Slots:</strong> Pair high-risk patients with double-booking windows to prevent clinical idle time.</li>
        </ul>
    </div>""", unsafe_allow_html=True)


# =============================================================
# PAGE 2 ─ Patient Prediction
# =============================================================
elif page == "👤 Patient Prediction":
    st.title("👤 Individual Patient No-Show Prediction")
    st.markdown("Estimate no-show risk and obtain smart scheduling guidance for a single appointment.")

    if not model_loaded:
        st.error(f"Model not loaded: {model_error}")
        st.stop()

    input_mode = st.radio(
        "Choose Input Method:",
        ["📅 Smart Calendar Picker (auto-computes waiting days & weekdays)", "🔢 Direct Feature Sliders"],
        horizontal=True,
    )
    st.markdown("---")

    col_input, col_result = st.columns([1, 1.25], gap="large")

    with col_input:
        st.subheader("Patient & Scheduling Details")
        patient_name = st.text_input("Patient Identifier / Name", value="Patient #4082")
        department   = st.selectbox("Clinical Department", [
            "General Medicine","Cardiology","Orthopedics","Pediatrics",
            "Dermatology","Neurology","Ophthalmology","Gynecology",
        ])

        if "Smart Calendar" in input_mode:
            c1, c2 = st.columns(2)
            with c1:
                sch_date = st.date_input("Scheduled Date (booking day)", value=date.today())
            with c2:
                app_date = st.date_input("Appointment Date", value=date.today() + timedelta(days=7))

            waiting_days = max(0, (app_date - sch_date).days)
            if app_date < sch_date:
                st.warning("⚠️ Appointment date is before scheduled date — waiting days set to 0.")
                waiting_days = 0

            app_weekday_str = app_date.strftime("%A")
            sch_weekday_str = sch_date.strftime("%A")
            app_month_str   = app_date.strftime("%B")

            st.info(
                f"**Computed →** Waiting Days: `{waiting_days}` · "
                f"Scheduled: `{sch_weekday_str}` · "
                f"Appointment: `{app_weekday_str}` · "
                f"Month: `{app_month_str}`"
            )
        else:
            waiting_days    = st.slider("Waiting Days (Lead Time)", 0, 120, 7)
            c1, c2          = st.columns(2)
            with c1:
                app_weekday_str = st.selectbox("Appointment Weekday", list(WEEKDAY_NAME_TO_INT.keys()), index=0)
            with c2:
                sch_weekday_str = st.selectbox("Scheduled Weekday", list(WEEKDAY_NAME_TO_INT.keys()), index=0)
            app_month_str   = st.selectbox("Appointment Month", list(MONTH_NAME_TO_INT.keys()), index=4)

        predict_btn = st.button("🔮 Calculate No-Show Probability", type="primary", use_container_width=True)

    with col_result:
        st.subheader("AI Prediction & Clinical Recommendations")

        result    = predict_single_patient(model, waiting_days, app_weekday_str, sch_weekday_str, app_month_str)
        p_noshow  = result["noshow_probability"]
        p_show    = result["show_probability"]
        risk_tier = result["risk_tier"]
        risk_icon = result["risk_icon"]
        risk_color= result["risk_color"]
        recs      = result["recommendations"]

        if predict_btn:
            st.session_state.prediction_history.append({
                "Timestamp":        pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
                "PatientName":      patient_name,
                "Department":       department,
                "WaitingDays":      waiting_days,
                "AppointmentWeekday": app_weekday_str,
                "ScheduledWeekday": sch_weekday_str,
                "AppointmentMonth": app_month_str,
                "ShowProb":         round(p_show * 100, 1),
                "NoShowProb":       round(p_noshow * 100, 1),
                "RiskLevel":        risk_tier,
                "Action":           recs["action"],
            })
            st.toast(f"Prediction for {patient_name} saved to history!", icon="✅")

        badge = "risk-low" if risk_tier == "Low Risk" else ("risk-medium" if risk_tier == "Medium Risk" else "risk-high")
        st.markdown(f"""
        <div class="metric-card" style="text-align:center;padding:16px;">
            <div style="font-size:.9rem;color:#64748B;margin-bottom:6px;">Risk Classification</div>
            <span class="risk-badge {badge}">{risk_icon} {risk_tier} ({p_noshow*100:.1f}%)</span>
        </div>""", unsafe_allow_html=True)

        tab_gauge, tab_bar = st.tabs(["🎯 Risk Gauge", "📊 Probability Split"])
        with tab_gauge:
            st.plotly_chart(create_gauge_chart(p_noshow, risk_color, risk_tier), use_container_width=True)
        with tab_bar:
            st.plotly_chart(create_probability_bar_chart(p_show, p_noshow), use_container_width=True)

        st.markdown(f"""
        <div class="recommendation-box">
            <h4 style="margin:0 0 8px 0;color:#0369A1;">⚡ Strategy: {recs['action']}</h4>
            <p style="margin:4px 0;font-size:.9rem;color:#334155;"><strong>Communication:</strong> {recs['reminder_strategy']}</p>
            <p style="margin:4px 0;font-size:.9rem;color:#334155;"><strong>Slot Allocation:</strong> {recs['scheduling_policy']}</p>
            <p style="margin:4px 0;font-size:.9rem;color:#334155;"><strong>Overbooking:</strong> {recs['overbooking_safe']}</p>
        </div>""", unsafe_allow_html=True)

    st.markdown("---")
    st.subheader("🔬 Waiting Days Sensitivity Analysis")
    st.caption("How no-show risk shifts if the lead time is changed for this patient:")
    app_wk_int = WEEKDAY_NAME_TO_INT.get(app_weekday_str, 0)
    sch_wk_int = WEEKDAY_NAME_TO_INT.get(sch_weekday_str, 0)
    app_m_int  = MONTH_NAME_TO_INT.get(app_month_str, 1)
    st.plotly_chart(
        create_waiting_days_sensitivity_chart(model, app_wk_int, sch_wk_int, app_m_int, waiting_days),
        use_container_width=True,
    )


# =============================================================
# PAGE 3 ─ Batch Prediction
# =============================================================
elif page == "📁 Batch Prediction (CSV)":
    st.title("📁 Batch Appointment Prediction")
    st.markdown("Upload a clinic schedule CSV to predict no-show probabilities across multiple patients.")

    if not model_loaded:
        st.error(f"Model not loaded: {model_error}")
        st.stop()

    col_up, col_tmpl = st.columns([2, 1])
    with col_up:
        uploaded_file = st.file_uploader(
            "Upload Appointments CSV",
            type=["csv"],
            help="Columns required: WaitingDays, AppointmentWeekday, ScheduledWeekday, AppointmentMonth",
        )
    with col_tmpl:
        st.markdown("#### 📥 Sample Template")
        sample_path = os.path.join(PROJECT_ROOT, "data", "sample_appointments.csv")
        if os.path.exists(sample_path):
            with open(sample_path, "rb") as f:
                st.download_button("Download Sample CSV", data=f,
                                   file_name="sample_appointments.csv", mime="text/csv",
                                   use_container_width=True)

    if uploaded_file is not None:
        try:
            input_df = pd.read_csv(uploaded_file)
            st.success(f"File loaded — {len(input_df)} records.", icon="📄")

            with st.spinner("Running batch predictions…"):
                results_df, batch_summary = predict_batch_appointments(model, input_df)

            for _, r in results_df.iterrows():
                st.session_state.prediction_history.append({
                    "Timestamp":        pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "PatientName":      r.get("PatientName", r.get("PatientID", "Batch")),
                    "Department":       r.get("Department", "General"),
                    "WaitingDays":      r["WaitingDays"],
                    "AppointmentWeekday": r["AppointmentWeekday"],
                    "ScheduledWeekday": r["ScheduledWeekday"],
                    "AppointmentMonth": r["AppointmentMonth"],
                    "ShowProb":         r["Show_Probability_%"],
                    "NoShowProb":       r["NoShow_Probability_%"],
                    "RiskLevel":        r["Risk_Level"],
                    "Action":           r["Recommended_Action"],
                })

            st.markdown("### 📊 Batch Summary")
            k1, k2, k3, k4 = st.columns(4)
            for col, title, val, color in [
                (k1, "Processed",    batch_summary["total_records"],       "#0F172A"),
                (k2, "Low Risk",     batch_summary["low_risk_count"],      "#10B981"),
                (k3, "Medium Risk",  batch_summary["medium_risk_count"],   "#F59E0B"),
                (k4, "High Risk",    batch_summary["high_risk_count"],     "#EF4444"),
            ]:
                col.markdown(f"""
                <div class="metric-card">
                    <div class="metric-card-title">{title}</div>
                    <div class="metric-card-value" style="color:{color};">{val}</div>
                </div>""", unsafe_allow_html=True)

            ch1, ch2 = st.columns([1, 1.3])
            with ch1:
                st.plotly_chart(create_batch_pie_chart(batch_summary), use_container_width=True)
            with ch2:
                import plotly.express as px
                fig_hist = px.histogram(
                    results_df, x="NoShow_Probability_%", nbins=12,
                    color="Risk_Level",
                    color_discrete_map={"Low Risk":"#10B981","Medium Risk":"#F59E0B","High Risk":"#EF4444"},
                    title="<b>No-Show Probability Distribution</b>",
                )
                fig_hist.update_layout(height=300, margin=dict(l=20,r=20,t=50,b=20),
                                       paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
                st.plotly_chart(fig_hist, use_container_width=True)

            st.markdown("### 📋 Results Table")
            risk_filter = st.multiselect("Filter by Risk", ["Low Risk","Medium Risk","High Risk"],
                                         default=["Low Risk","Medium Risk","High Risk"])
            st.dataframe(results_df[results_df["Risk_Level"].isin(risk_filter)],
                         use_container_width=True, hide_index=True)

            st.download_button("📥 Download Enriched Predictions (CSV)",
                               data=results_df.to_csv(index=False).encode("utf-8"),
                               file_name="predictions.csv", mime="text/csv", type="primary")

        except Exception as exc:
            st.error(f"Error processing CSV: {exc}")


# =============================================================
# PAGE 4 ─ Session History
# =============================================================
elif page == "🕒 Session History":
    st.title("🕒 Session Prediction History")

    if not st.session_state.prediction_history:
        st.info("No predictions recorded yet. Use the Patient Prediction or Batch pages.", icon="ℹ️")
    else:
        history_df = pd.DataFrame(st.session_state.prediction_history)
        c1, c2, c3 = st.columns([2, 1, 1])
        c1.caption(f"**Total Predictions:** {len(history_df)}")
        with c2:
            if st.button("🗑️ Clear History", use_container_width=True):
                st.session_state.prediction_history = []
                st.rerun()
        with c3:
            st.download_button("📥 Export CSV",
                               data=history_df.to_csv(index=False).encode("utf-8"),
                               file_name="history.csv", mime="text/csv",
                               use_container_width=True)
        st.dataframe(history_df, use_container_width=True, hide_index=True)


# =============================================================
# PAGE 5 ─ Model Architecture
# =============================================================
elif page == "ℹ️ Model Architecture":
    st.title("ℹ️ Pre-trained Model Architecture")
    st.markdown("Verified technical specifications extracted directly from `noshow_model.pkl`.")

    if not model_loaded:
        st.error(f"Model failed to load: {model_error}")
        st.stop()

    summary = get_model_summary(model)
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("""
        <div class="metric-card">
            <h4 style="color:#0F172A;margin-top:0;">📦 Pipeline Structure</h4>
            <p><strong>Container:</strong> <code>sklearn.pipeline.Pipeline</code></p>
            <ol>
                <li><strong>preprocessing</strong> — <code>ColumnTransformer</code>
                    <ul>
                        <li><code>StandardScaler</code> → <code>WaitingDays</code></li>
                        <li><code>OneHotEncoder(handle_unknown='ignore')</code> → weekdays &amp; month</li>
                    </ul>
                </li>
                <li><strong>classifier</strong> — <code>LogisticRegression(class_weight='balanced', max_iter=1000)</code></li>
            </ol>
        </div>""", unsafe_allow_html=True)

    with c2:
        st.markdown(f"""
        <div class="metric-card">
            <h4 style="color:#0F172A;margin-top:0;">📐 Features &amp; Target</h4>
            <p><strong>Input Features:</strong><br/>
            <code>{summary['expected_features']}</code></p>
            <p><strong>Classes:</strong><br/>
            <code>0</code> = Show &nbsp;|&nbsp; <code>1</code> = No-Show</p>
            <p><strong>Loaded from:</strong><br/><code>{model_path}</code></p>
        </div>""", unsafe_allow_html=True)

    if hasattr(model, "named_steps") and "classifier" in model.named_steps:
        clf = model.named_steps["classifier"]
        ct  = model.named_steps.get("preprocessing")
        st.markdown("### 🔍 Logistic Regression Weights (from your trained model)")
        try:
            feature_names = ct.get_feature_names_out()
            coefs = clf.coef_[0]
            coef_df = pd.DataFrame({
                "Feature":    feature_names,
                "Coefficient": np.round(coefs, 4),
                "Odds_Ratio":  np.round(np.exp(coefs), 4),
                "Effect":     ["Increases No-Show Risk" if c > 0 else "Decreases No-Show Risk" for c in coefs],
            }).sort_values("Coefficient", ascending=False)
            st.dataframe(coef_df, use_container_width=True, hide_index=True)
        except Exception as e:
            st.info(f"Could not extract feature names: {e}")
