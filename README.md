# AI-Based Patient No-Show Prediction and Smart Appointment Scheduling System 🏥

A college mini project implementing a machine learning-driven clinical decision support and scheduling optimization dashboard using **Streamlit**, **Scikit-Learn**, **Plotly**, **Pandas**, and **Joblib**.

---

## 🌟 Key Features

1. **Pre-Trained Pipeline Integration:**
   - Directly loads the pre-trained model pipeline `model/noshow_model.pkl` trained in Google Colab.
   - Preserves exact feature names: `['WaitingDays', 'AppointmentWeekday', 'ScheduledWeekday', 'AppointmentMonth']`.
   - Preprocessing includes `StandardScaler` for lead time and `OneHotEncoder` for weekdays and months.

2. **📊 Clinical Dashboard Overview:**
   - Real-time KPI metrics: Total Bookings, Attendance Rate, Average Lead Time, and Extended Wait Rate.
   - Interactive Plotly visualizations: Booking volume vs. No-show rate by weekday, and waiting duration brackets impact.
   - Department-wise attendance breakdowns.
   - Smart scheduling clinical action plans.

3. **👤 Individual Patient Prediction:**
   - Dual input modes:
     - **📅 Smart Calendar Picker:** Automatically calculates waiting days, booking day of week, appointment day of week, and appointment month from dates.
     - **🔢 Direct Feature Sliders:** Fine-tune `WaitingDays` (0-120), `AppointmentWeekday`, `ScheduledWeekday`, and `AppointmentMonth`.
   - **Risk Classification:**
     - 🟢 **Low Risk:** (< 35% probability)
     - 🟡 **Medium Risk:** (35% - 60% probability)
     - 🔴 **High Risk:** (≥ 60% probability)
   - **Interactive Visualizations:** Medical Gauge chart and Show vs. No-Show probability comparison bar chart.
   - **Clinical Decision Support:** Tailored communication strategies (SMS, automated phone calls, telehealth offers, and double-booking advice).
   - **Lead Time Sensitivity Analysis:** Real-time simulation curve showing how changing lead time alters no-show risk.

4. **📁 Batch Prediction (CSV Upload & Download):**
   - Upload clinic schedule spreadsheets (`.csv`).
   - Built-in **Download Sample CSV Template** button.
   - Generates predictions across all appointments with risk tags and scheduling recommendations.
   - Download enriched CSV with predicted probabilities and actionable scheduling plans.

5. **🕒 Session Prediction History:**
   - Complete audit trail of single and batch predictions performed during the session.
   - Export session history to CSV or clear session records.

6. **ℹ️ Model Architecture & Transparency:**
   - Full pipeline breakdown: inspects preprocessing transformations, logistic regression weights, and odds ratios without fabricated metrics.

---

## 📁 Project Directory Structure

```text
new project/
├── app.py                         # Main Streamlit application
├── requirements.txt               # Dependencies
├── README.md                      # Project documentation
├── model/
│   ├── noshow_model.pkl           # Pre-trained ML pipeline
│   └── logistic_regression_model.joblib
├── utils/
│   ├── __init__.py
│   ├── model_loader.py            # Model loading with st.cache_resource
│   ├── prediction_engine.py       # Single & batch prediction logic
│   └── visualizations.py          # Plotly gauge, bar, sensitivity & overview charts
├── data/
│   ├── sample_appointments.csv    # Ready-to-use batch upload template
│   └── benchmark_data.csv         # Benchmark dataset for Dashboard Overview
```

---

## 🚀 How to Run the Application

### 1. Install Requirements
Make sure you have Python 3.10+ installed. Install the dependencies:
```bash
pip install -r requirements.txt
```
*(Note: scikit-learn==1.6.1 is pinned to match the model's Google Colab training environment).*

### 2. Launch Streamlit
Run the dashboard from the project directory:
```bash
streamlit run app.py
```

The application will open in your default browser at `http://localhost:8501`.
