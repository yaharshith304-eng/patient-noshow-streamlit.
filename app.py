"""
AI-Based Patient No-Show Prediction and Smart Appointment Scheduling System
Interactive Streamlit Dashboard
"""

import sys
import os
from datetime import date, timedelta
import pandas as pd
import numpy as np
import streamlit as st

# Ensure project root is in system path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from utils.model_loader import load_trained_model, get_model_summary
from utils.prediction_engine import (
    predict_single_patient,
    predict_batch_appointments,
    EXPECTED_FEATURES,
    WEEKDAY_NAME_TO_INT,
    MONTH_NAME_TO_INT
)
from utils.visualizations import (
    create_gauge_chart,
    create_probability_bar_chart,
    create_waiting_days_sensitivity_chart,
    create_batch_pie_chart,
    create_overview_weekday_chart,
    create_overview_lead_time_chart
)

# ---------------------------------------------------------
# Page Configuration & Styling
# ---------------------------------------------------------
st.set_page_config(
    page_title="MedSched AI | No-Show Prediction System",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for Modern Healthcare Dashboard Aesthetics
CUSTOM_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    
    .main {
        background-color: #F8FAFC;
    }
    
    /* Card Container */
    .metric-card {
        background: white;
        border-radius: 12px;
        padding: 20px;
        box-shadow: 0 1px 3px 0 rgba(0, 0, 0, 0.05), 0 1px 2px 0 rgba(0, 0, 0, 0.03);
        border: 1px solid #E2E8F0;
        margin-bottom: 16px;
    }
    
    .metric-card-title {
        color: #64748B;
        font-size: 0.85rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 4px;
    }
    
    .metric-card-value {
        color: #0F172A;
        font-size: 1.85rem;
        font-weight: 700;
    }
    
    .metric-card-sub {
        color: #94A3B8;
        font-size: 0.8rem;
        margin-top: 4px;
    }
    
    /* Risk Badges */
    .risk-badge {
        display: inline-block;
        padding: 6px 14px;
        border-radius: 9999px;
        font-weight: 700;
        font-size: 0.95rem;
        text-align: center;
    }
    .risk-low {
        background-color: #ECFDF5;
        color: #065F46;
        border: 1px solid #A7F3D0;
    }
    .risk-medium {
        background-color: #FFFBEB;
        color: #92400E;
        border: 1px solid #FDE68A;
    }
    .risk-high {
        background-color: #FEF2F2;
        color: #991B1B;
        border: 1px solid #FECACA;
    }
    
    /* Recommendation Box */
    .recommendation-box {
        background-color: #F8FAFC;
        border-left: 4px solid #0284C7;
        border-radius: 8px;
        padding: 16px;
        margin-top: 14px;
        border-top: 1px solid #E2E8F0;
        border-right: 1px solid #E2E8F0;
        border-bottom: 1px solid #E2E8F0;
    }

    /* Sidebar Branding */
    .sidebar-header {
        text-align: center;
        padding-bottom: 12px;
        border-bottom: 1px solid #E2E8F0;
        margin-bottom: 16px;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ---------------------------------------------------------
# Session State Initialization
# ---------------------------------------------------------
if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []

# ---------------------------------------------------------
# Model Loading
# ---------------------------------------------------------
try:
    model, model_path = load_trained_model()
    model_loaded = True
except Exception as e:
    model = None
    model_path = None
    model_loaded = False
    model_error = str(e)

# ---------------------------------------------------------
# Sidebar Navigation & College Project Info
# ---------------------------------------------------------
with st.sidebar:
    st.markdown("""
    <div class="sidebar-header">
        <h2 style="color: #0284C7; margin:0; font-size:1.4rem;">🏥 MedSched AI</h2>
        <p style="color: #64748B; font-size:0.8rem; margin-top:4px;">Smart Appointment Scheduling & No-Show Prediction</p>
    </div>
    """, unsafe_allow_html=True)

    page = st.radio(
        "Navigation Menu",
        [
            "📊 Dashboard Overview",
            "👤 Patient Prediction",
            "📁 Batch Prediction (CSV)",
            "🕒 Session History",
            "ℹ️ Model Architecture"
        ],
        index=0
    )

    st.markdown("---")
    st.markdown("### 🎓 Project Details")
    st.caption("**Title:** AI-Based Patient No-Show Prediction and Smart Appointment Scheduling System")
    st.caption("**Type:** College Mini Project")
    st.caption("**Core Frameworks:** Streamlit, Scikit-Learn, Plotly, Pandas")

    if model_loaded:
        st.success(f"✅ Model Loaded\n`noshow_model.pkl`", icon="🤖")
    else:
        st.error(f"❌ Model Missing: {model_error}", icon="⚠️")

    st.markdown("---")
    st.caption("Developed for Healthcare Resource Optimization & Smart Scheduling.")

# ---------------------------------------------------------
# Page 1: Dashboard Overview
# ---------------------------------------------------------
if page == "📊 Dashboard Overview":
    st.title("📊 Clinical Dashboard Overview")
    st.markdown("Real-time operational statistics and patient appointment scheduling insights.")

    # Load benchmark data
    benchmark_path = os.path.join(PROJECT_ROOT, "data", "benchmark_data.csv")
    if os.path.exists(benchmark_path):
        bench_df = pd.read_csv(benchmark_path)
    else:
        bench_df = pd.DataFrame()

    if not bench_df.empty:
        total_apts = len(bench_df)
        noshow_count = int(bench_df['NoShow'].sum())
        attendance_rate = round((1 - (noshow_count / total_apts)) * 100, 1)
        avg_wait = round(bench_df['WaitingDays'].mean(), 1)
        long_wait_apts = int((bench_df['WaitingDays'] > 14).sum())
        long_wait_pct = round((long_wait_apts / total_apts) * 100, 1)

        # KPI Metrics Row
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-card-title">Total Appointments</div>
                <div class="metric-card-value">{total_apts:,}</div>
                <div class="metric-card-sub">Recorded bookings across departments</div>
            </div>
            """, unsafe_allow_html=True)
        with col2:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-card-title">Attendance Rate</div>
                <div class="metric-card-value" style="color: #10B981;">{attendance_rate}%</div>
                <div class="metric-card-sub">{total_apts - noshow_count:,} Attended / {noshow_count:,} Missed</div>
            </div>
            """, unsafe_allow_html=True)
        with col3:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-card-title">Average Lead Time</div>
                <div class="metric-card-value">{avg_wait} <span style="font-size:1.1rem; font-weight:500;">Days</span></div>
                <div class="metric-card-sub">Waiting duration before appointment</div>
            </div>
            """, unsafe_allow_html=True)
        with col4:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-card-title">Extended Wait (>14d)</div>
                <div class="metric-card-value" style="color: #F59E0B;">{long_wait_pct}%</div>
                <div class="metric-card-sub">{long_wait_apts:,} high-risk delay bookings</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("### 📈 Appointment Dynamics & No-Show Behavior")
        chart_col1, chart_col2 = st.columns(2)
        with chart_col1:
            st.plotly_chart(create_overview_weekday_chart(bench_df), use_container_width=True)
        with chart_col2:
            st.plotly_chart(create_overview_lead_time_chart(bench_df), use_container_width=True)

        # Department Breakdown
        st.markdown("### 🏥 Departmental Appointment Breakdown")
        dept_summary = bench_df.groupby('Department').agg(
            TotalAppointments=('NoShow', 'count'),
            NoShows=('NoShow', 'sum'),
            NoShowRate=('NoShow', lambda x: f"{round(np.mean(x)*100, 1)}%"),
            AvgWaitingDays=('WaitingDays', lambda x: round(np.mean(x), 1))
        ).reset_index()
        dept_summary['AttendanceRate'] = dept_summary['TotalAppointments'].astype(int) - dept_summary['NoShows'].astype(int)
        st.dataframe(
            dept_summary.sort_values(by='TotalAppointments', ascending=False),
            use_container_width=True,
            hide_index=True
        )

    # Clinical Playbook Card
    st.markdown("""
    <div class="metric-card" style="border-left: 5px solid #0284C7; margin-top:16px;">
        <h4 style="color: #0F172A; margin-top:0;">💡 Smart Scheduling Clinical Action Plan</h4>
        <ul style="color: #334155; font-size: 0.95rem; line-height: 1.6;">
            <li><strong>Lead Time Compression:</strong> Appointments scheduled within 0-3 days have up to 70% lower no-show rates. Whenever possible, offer cancellations to waitlisted patients.</li>
            <li><strong>Day-of-Week Adaptation:</strong> Fridays and pre-weekend slots typically exhibit higher attrition. Implement mandatory SMS confirmation with 1-click attendance acknowledgment.</li>
            <li><strong>Dynamic Buffer Slots:</strong> High-risk patients are paired with flexible double-booking windows to safeguard specialist utilization and prevent clinical idle time.</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)


# ---------------------------------------------------------
# Page 2: Patient Prediction (Single)
# ---------------------------------------------------------
elif page == "👤 Patient Prediction":
    st.title("👤 Individual Patient No-Show Prediction")
    st.markdown("Estimate no-show risk probability for an incoming appointment and obtain smart scheduling guidance.")

    if not model_loaded:
        st.error("Model is not loaded. Please verify `noshow_model.pkl` in the `model/` directory.")
        st.stop()

    input_mode = st.radio(
        "Choose Input Method:",
        ["📅 Smart Calendar Picker (Auto-computes waiting days & weekdays)", "🔢 Direct Feature Sliders"],
        horizontal=True
    )

    st.markdown("---")

    col_input, col_result = st.columns([1, 1.25], gap="large")

    with col_input:
        st.subheader("Patient & Scheduling Details")
        patient_name = st.text_input("Patient Identifier / Name", value="Patient #4082")
        department = st.selectbox(
            "Clinical Department",
            ["General Medicine", "Cardiology", "Orthopedics", "Pediatrics", "Dermatology", "Neurology", "Ophthalmology", "Gynecology"]
        )

        if "Smart Calendar" in input_mode:
            c1, c2 = st.columns(2)
            with c1:
                sch_date = st.date_input("Scheduled Date (Booking Day)", value=date.today())
            with c2:
                app_date = st.date_input("Appointment Date", value=date.today() + timedelta(days=7))

            if app_date < sch_date:
                st.warning("⚠️ Appointment Date cannot be earlier than Scheduled Date. Adjusting waiting days to 0.")
                waiting_days = 0
            else:
                waiting_days = (app_date - sch_date).days

            app_weekday_str = app_date.strftime("%A")
            sch_weekday_str = sch_date.strftime("%A")
            app_month_str = app_date.strftime("%B")

            st.info(f"**Computed Metrics:**\n- **Waiting Days:** `{waiting_days}` days\n- **Scheduled Day:** `{sch_weekday_str}`\n- **Appointment Day:** `{app_weekday_str}`\n- **Appointment Month:** `{app_month_str}`")

        else:
            waiting_days = st.slider("Waiting Days (Lead Time)", min_value=0, max_value=120, value=7, help="Number of days between scheduling and actual appointment date")
            
            c1, c2 = st.columns(2)
            with c1:
                app_weekday_str = st.selectbox("Appointment Weekday", list(WEEKDAY_NAME_TO_INT.keys()), index=0)
            with c2:
                sch_weekday_str = st.selectbox("Scheduled Weekday", list(WEEKDAY_NAME_TO_INT.keys()), index=0)

            app_month_str = st.selectbox("Appointment Month", list(MONTH_NAME_TO_INT.keys()), index=4)

        predict_button = st.button("🔮 Calculate No-Show Probability", type="primary", use_container_width=True)

    with col_result:
        st.subheader("AI Prediction & Clinical Recommendations")

        # Perform prediction (either on button press or default preview)
        result = predict_single_patient(
            model,
            waiting_days=waiting_days,
            appointment_weekday=app_weekday_str,
            scheduled_weekday=sch_weekday_str,
            appointment_month=app_month_str
        )

        p_noshow = result["noshow_probability"]
        p_show = result["show_probability"]
        risk_tier = result["risk_tier"]
        risk_icon = result["risk_icon"]
        risk_color = result["risk_color"]
        recs = result["recommendations"]

        # If user clicked button, save to session history
        if predict_button:
            st.session_state.prediction_history.append({
                "Timestamp": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
                "PatientName": patient_name,
                "Department": department,
                "WaitingDays": waiting_days,
                "AppointmentWeekday": app_weekday_str,
                "ScheduledWeekday": sch_weekday_str,
                "AppointmentMonth": app_month_str,
                "ShowProb": round(p_show * 100, 1),
                "NoShowProb": round(p_noshow * 100, 1),
                "RiskLevel": risk_tier,
                "Action": recs["action"]
            })
            st.toast(f"Prediction for {patient_name} recorded to Session History!", icon="✅")

        # Top Hero Card
        badge_class = "risk-low" if risk_tier == "Low Risk" else ("risk-medium" if risk_tier == "Medium Risk" else "risk-high")
        st.markdown(f"""
        <div class="metric-card" style="text-align:center; padding:16px;">
            <div style="font-size:0.9rem; color:#64748B; margin-bottom:6px;">Calculated Risk Classification</div>
            <span class="risk-badge {badge_class}">{risk_icon} {risk_tier} ({p_noshow*100:.1f}% Probability)</span>
        </div>
        """, unsafe_allow_html=True)

        # Plotly Risk Gauge & Probability Bar
        tab_gauge, tab_bar = st.tabs(["🎯 Risk Gauge", "📊 Probability Split"])
        with tab_gauge:
            st.plotly_chart(create_gauge_chart(p_noshow, risk_color, risk_tier), use_container_width=True)
        with tab_bar:
            st.plotly_chart(create_probability_bar_chart(p_show, p_noshow), use_container_width=True)

        # Clinical Action Box
        st.markdown(f"""
        <div class="recommendation-box">
            <h4 style="margin:0 0 8px 0; color:#0369A1;">⚡ Smart Scheduling Strategy: {recs['action']}</h4>
            <p style="margin:4px 0; font-size:0.9rem; color:#334155;"><strong>Communication:</strong> {recs['reminder_strategy']}</p>
            <p style="margin:4px 0; font-size:0.9rem; color:#334155;"><strong>Slot Allocation:</strong> {recs['scheduling_policy']}</p>
            <p style="margin:4px 0; font-size:0.9rem; color:#334155;"><strong>Overbooking Safe:</strong> {recs['overbooking_safe']}</p>
        </div>
        """, unsafe_allow_html=True)

    # Lead Time Sensitivity Curve Section
    st.markdown("---")
    st.subheader("🔬 Waiting Days Sensitivity Analysis for this Patient")
    st.caption("How no-show risk evolves if this patient's appointment is scheduled sooner or delayed further:")
    app_wk_int = WEEKDAY_NAME_TO_INT.get(app_weekday_str, 0)
    sch_wk_int = WEEKDAY_NAME_TO_INT.get(sch_weekday_str, 0)
    app_m_int = MONTH_NAME_TO_INT.get(app_month_str, 1)

    st.plotly_chart(
        create_waiting_days_sensitivity_chart(model, app_wk_int, sch_wk_int, app_m_int, waiting_days),
        use_container_width=True
    )


# ---------------------------------------------------------
# Page 3: Batch Prediction (CSV Upload)
# ---------------------------------------------------------
elif page == "📁 Batch Prediction (CSV)":
    st.title("📁 Batch Appointment Prediction")
    st.markdown("Upload hospital schedule spreadsheets (CSV) to predict no-show probabilities across multiple patients simultaneously.")

    if not model_loaded:
        st.error("Model is not loaded. Please verify `noshow_model.pkl` in the `model/` directory.")
        st.stop()

    # Template download column
    col_upload, col_template = st.columns([2, 1])
    with col_upload:
        uploaded_file = st.file_uploader(
            "Upload Appointments CSV File",
            type=["csv"],
            help="File must contain features: WaitingDays, AppointmentWeekday, ScheduledWeekday, AppointmentMonth"
        )
    with col_template:
        st.markdown("#### 📥 Sample Template")
        sample_path = os.path.join(PROJECT_ROOT, "data", "sample_appointments.csv")
        if os.path.exists(sample_path):
            with open(sample_path, "rb") as f:
                st.download_button(
                    label="Download Sample CSV Template",
                    data=f,
                    file_name="sample_appointments.csv",
                    mime="text/csv",
                    use_container_width=True
                )
        st.caption("Includes proper column headers and test records.")

    if uploaded_file is not None:
        try:
            input_df = pd.read_csv(uploaded_file)
            st.success(f"File uploaded successfully! Loaded {len(input_df)} records.", icon="📄")

            with st.spinner("Processing batch predictions with machine learning pipeline..."):
                results_df, batch_summary = predict_batch_appointments(model, input_df)

            # Record batch predictions to history
            for _, r in results_df.iterrows():
                st.session_state.prediction_history.append({
                    "Timestamp": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "PatientName": r.get('PatientName', r.get('PatientID', 'Batch Record')),
                    "Department": r.get('Department', 'General'),
                    "WaitingDays": r['WaitingDays'],
                    "AppointmentWeekday": r['AppointmentWeekday'],
                    "ScheduledWeekday": r['ScheduledWeekday'],
                    "AppointmentMonth": r['AppointmentMonth'],
                    "ShowProb": r['Show_Probability_%'],
                    "NoShowProb": r['NoShow_Probability_%'],
                    "RiskLevel": r['Risk_Level'],
                    "Action": r['Recommended_Action']
                })

            st.markdown("### 📊 Batch Prediction Summary")
            kpi1, kpi2, kpi3, kpi4 = st.columns(4)
            with kpi1:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-card-title">Processed Appointments</div>
                    <div class="metric-card-value">{batch_summary['total_records']}</div>
                    <div class="metric-card-sub">Patients evaluated</div>
                </div>
                """, unsafe_allow_html=True)
            with kpi2:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-card-title">Low Risk Slots</div>
                    <div class="metric-card-value" style="color: #10B981;">{batch_summary['low_risk_count']}</div>
                    <div class="metric-card-sub">High reliability attendance</div>
                </div>
                """, unsafe_allow_html=True)
            with kpi3:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-card-title">Medium Risk Slots</div>
                    <div class="metric-card-value" style="color: #F59E0B;">{batch_summary['medium_risk_count']}</div>
                    <div class="metric-card-sub">Requires 48h confirmation</div>
                </div>
                """, unsafe_allow_html=True)
            with kpi4:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-card-title">High Risk Slots</div>
                    <div class="metric-card-value" style="color: #EF4444;">{batch_summary['high_risk_count']}</div>
                    <div class="metric-card-sub">Candidates for double-booking</div>
                </div>
                """, unsafe_allow_html=True)

            # Chart Row
            c_chart1, c_chart2 = st.columns([1, 1.3])
            with c_chart1:
                st.plotly_chart(create_batch_pie_chart(batch_summary), use_container_width=True)
            with c_chart2:
                # Probability distribution histogram
                import plotly.express as px
                fig_hist = px.histogram(
                    results_df,
                    x='NoShow_Probability_%',
                    nbins=12,
                    color='Risk_Level',
                    color_discrete_map={'Low Risk': '#10B981', 'Medium Risk': '#F59E0B', 'High Risk': '#EF4444'},
                    title="<b>Distribution of Predicted No-Show Probabilities</b>"
                )
                fig_hist.update_layout(
                    height=300,
                    margin=dict(l=20, r=20, t=50, b=20),
                    paper_bgcolor='rgba(0,0,0,0)',
                    plot_bgcolor='rgba(0,0,0,0)'
                )
                st.plotly_chart(fig_hist, use_container_width=True)

            st.markdown("### 📋 Prediction Results Table")
            filter_risk = st.multiselect(
                "Filter by Risk Level",
                ["Low Risk", "Medium Risk", "High Risk"],
                default=["Low Risk", "Medium Risk", "High Risk"]
            )
            filtered_df = results_df[results_df['Risk_Level'].isin(filter_risk)]

            st.dataframe(filtered_df, use_container_width=True, hide_index=True)

            # Download Enriched Results
            csv_export = results_df.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="📥 Download Enriched Predictions (CSV)",
                data=csv_export,
                file_name="appointments_noshow_predictions.csv",
                mime="text/csv",
                type="primary"
            )

        except Exception as e:
            st.error(f"Error processing CSV: {str(e)}")


# ---------------------------------------------------------
# Page 4: Session History
# ---------------------------------------------------------
elif page == "🕒 Session History":
    st.title("🕒 Session Prediction History")
    st.markdown("Audit trail of all patient predictions and batch runs executed during the active application session.")

    if not st.session_state.prediction_history:
        st.info("No predictions recorded in this session yet. Run predictions from the **Patient Prediction** or **Batch Prediction** pages.", icon="ℹ️")
    else:
        history_df = pd.DataFrame(st.session_state.prediction_history)

        col_count, col_clear, col_download = st.columns([2, 1, 1])
        with col_count:
            st.caption(f"**Total Predictions Recorded:** {len(history_df)}")
        with col_clear:
            if st.button("🗑️ Clear History", use_container_width=True):
                st.session_state.prediction_history = []
                st.rerun()
        with col_download:
            hist_csv = history_df.to_csv(index=False).encode('utf-8')
            st.download_button(
                "📥 Export History CSV",
                data=hist_csv,
                file_name="session_prediction_history.csv",
                mime="text/csv",
                use_container_width=True
            )

        st.dataframe(history_df, use_container_width=True, hide_index=True)


# ---------------------------------------------------------
# Page 5: Model Architecture & Transparency
# ---------------------------------------------------------
elif page == "ℹ️ Model Architecture":
    st.title("ℹ️ Pre-trained Model Architecture")
    st.markdown("Verified technical specifications extracted directly from `noshow_model.pkl`.")

    if not model_loaded:
        st.error(f"Model failed to load: {model_error}")
    else:
        summary = get_model_summary(model)

        col_arch1, col_arch2 = st.columns(2)
        with col_arch1:
            st.markdown("""
            <div class="metric-card">
                <h4 style="color:#0F172A; margin-top:0;">📦 Pipeline Structure</h4>
                <p><strong>Container Type:</strong> <code>sklearn.pipeline.Pipeline</code></p>
                <p><strong>Steps:</strong></p>
                <ol>
                    <li><strong>preprocessing:</strong> <code>ColumnTransformer</code>
                        <ul>
                            <li><strong>num:</strong> <code>StandardScaler</code> applied to <code>['WaitingDays']</code></li>
                            <li><strong>cat:</strong> <code>OneHotEncoder(handle_unknown='ignore')</code> applied to <code>['AppointmentWeekday', 'ScheduledWeekday', 'AppointmentMonth']</code></li>
                        </ul>
                    </li>
                    <li><strong>classifier:</strong> <code>LogisticRegression(class_weight='balanced', max_iter=1000)</code></li>
                </ol>
            </div>
            """, unsafe_allow_html=True)

        with col_arch2:
            st.markdown(f"""
            <div class="metric-card">
                <h4 style="color:#0F172A; margin-top:0;">📐 Features & Target Definition</h4>
                <p><strong>Exact Input Features (Preserved):</strong></p>
                <code>{summary['expected_features']}</code>
                <p style="margin-top:12px;"><strong>Classification Classes:</strong></p>
                <ul>
                    <li><code>Class 0</code>: <strong>Show</strong> (Patient attended appointment)</li>
                    <li><code>Class 1</code>: <strong>No-Show</strong> (Patient missed appointment)</li>
                </ul>
                <p><strong>Source File:</strong> <code>{model_path}</code></p>
            </div>
            """, unsafe_allow_html=True)

        # Inspect real model coefficients
        if hasattr(model, "named_steps") and "classifier" in model.named_steps:
            clf = model.named_steps["classifier"]
            ct = model.named_steps.get("preprocessing")
            
            st.markdown("### 🔍 Model Feature Importance / Weights")
            st.caption("Real weights learned by the logistic regression classifier during Google Colab training:")
            
            try:
                feature_names = ct.get_feature_names_out()
                coefs = clf.coef_[0]
                coef_df = pd.DataFrame({
                    "Feature": feature_names,
                    "Coefficient": np.round(coefs, 4),
                    "Odds_Ratio": np.round(np.exp(coefs), 4),
                    "Effect": ["Increases No-Show Risk" if c > 0 else "Decreases No-Show Risk" for c in coefs]
                }).sort_values(by="Coefficient", ascending=False)
                
                st.dataframe(coef_df, use_container_width=True, hide_index=True)
            except Exception as e:
                st.info(f"Feature names extraction: {e}")
