"""
Prediction Engine Utility
Handles single patient and batch predictions, input validation,
risk tier categorization, and smart scheduling recommendations.
"""

import pandas as pd
import numpy as np

# Exact feature names and order required by the pre-trained pipeline
EXPECTED_FEATURES = ['WaitingDays', 'AppointmentWeekday', 'ScheduledWeekday', 'AppointmentMonth']

WEEKDAY_NAME_TO_INT = {
    'Monday': 0,
    'Tuesday': 1,
    'Wednesday': 2,
    'Thursday': 3,
    'Friday': 4,
    'Saturday': 5,
    'Sunday': 6
}

INT_TO_WEEKDAY_NAME = {v: k for k, v in WEEKDAY_NAME_TO_INT.items()}

MONTH_NAME_TO_INT = {
    'January': 1,
    'February': 2,
    'March': 3,
    'April': 4,
    'May': 5,
    'June': 6,
    'July': 7,
    'August': 8,
    'September': 9,
    'October': 10,
    'November': 11,
    'December': 12
}

INT_TO_MONTH_NAME = {v: k for k, v in MONTH_NAME_TO_INT.items()}


def normalize_weekday(val):
    """Converts weekday name or number to valid integer (0-6)."""
    if isinstance(val, (int, float, np.integer)):
        val_int = int(val)
        return max(0, min(6, val_int))
    elif isinstance(val, str):
        val_clean = val.strip().capitalize()
        if val_clean in WEEKDAY_NAME_TO_INT:
            return WEEKDAY_NAME_TO_INT[val_clean]
        try:
            return max(0, min(6, int(val_clean)))
        except ValueError:
            return 0
    return 0


def normalize_month(val):
    """Converts month name or number to valid integer (1-12)."""
    if isinstance(val, (int, float, np.integer)):
        val_int = int(val)
        return max(1, min(12, val_int))
    elif isinstance(val, str):
        val_clean = val.strip().capitalize()
        if val_clean in MONTH_NAME_TO_INT:
            return MONTH_NAME_TO_INT[val_clean]
        try:
            return max(1, min(12, int(val_clean)))
        except ValueError:
            return 1
    return 1


def categorize_risk(no_show_prob):
    """
    Classifies no-show probability into Low Risk, Medium Risk, and High Risk.
    Thresholds:
      - Low Risk:    < 35% (< 0.35)
      - Medium Risk: 35% - 60% (0.35 - 0.60)
      - High Risk:   >= 60% (>= 0.60)
    """
    if no_show_prob < 0.35:
        return "Low Risk", "🟢", "#10B981"
    elif no_show_prob < 0.60:
        return "Medium Risk", "🟡", "#F59E0B"
    else:
        return "High Risk", "🔴", "#EF4444"


def generate_scheduling_recommendation(risk_tier, waiting_days, no_show_prob):
    """
    Generates smart, clinically actionable scheduling recommendations.
    """
    if risk_tier == "Low Risk":
        return {
            "action": "Standard Slot Confirmation",
            "reminder_strategy": "Single SMS reminder 24 hours prior to appointment.",
            "scheduling_policy": "Reserve standard consultation slot. Minimal risk of clinic downtime.",
            "overbooking_safe": "No overbooking required."
        }
    elif risk_tier == "Medium Risk":
        actions = []
        if waiting_days > 14:
            actions.append("Lead time is extended (>14 days); schedule intermediate check-in.")
        return {
            "action": "Enhanced Reminder & Flexible Window",
            "reminder_strategy": "2-step communication: Interactive SMS at 48h + IVR confirmation call 24h prior.",
            "scheduling_policy": "Allocate to mid-morning or early-afternoon buffer slots. Send pre-visit digital intake form.",
            "overbooking_safe": "Eligible for secondary standby queue or soft double-booking with minor procedure."
        }
    else:  # High Risk
        return {
            "action": "Proactive Intervention & Double-Booking Flag",
            "reminder_strategy": "Multi-channel escalation: SMS at 72h, automated phone call at 48h, and WhatsApp/email reminder with 1-click confirmation.",
            "scheduling_policy": "Suggest offering an earlier date or converting to a Telehealth / Virtual consultation. If in-person is necessary, pair with an urgent walk-in slot.",
            "overbooking_safe": "Recommended for clinical double-booking to prevent physician idle time."
        }


def predict_single_patient(pipeline, waiting_days, appointment_weekday, scheduled_weekday, appointment_month):
    """
    Predicts no-show probability for a single patient using exact feature structure.
    """
    # Normalize inputs
    wk_app = normalize_weekday(appointment_weekday)
    wk_sch = normalize_weekday(scheduled_weekday)
    m_app = normalize_month(appointment_month)
    wd = max(0, float(waiting_days))

    # Construct input dataframe with exact feature names and order
    input_df = pd.DataFrame([{
        'WaitingDays': wd,
        'AppointmentWeekday': wk_app,
        'ScheduledWeekday': wk_sch,
        'AppointmentMonth': m_app
    }], columns=EXPECTED_FEATURES)

    # Predict probabilities: [P(Show / Class 0), P(No-Show / Class 1)]
    probabilities = pipeline.predict_proba(input_df)[0]
    p_show = float(probabilities[0])
    p_noshow = float(probabilities[1])

    risk_label, icon, color = categorize_risk(p_noshow)
    recommendations = generate_scheduling_recommendation(risk_label, wd, p_noshow)

    return {
        "show_probability": p_show,
        "noshow_probability": p_noshow,
        "risk_tier": risk_label,
        "risk_icon": icon,
        "risk_color": color,
        "recommendations": recommendations,
        "formatted_input": {
            "WaitingDays": int(wd),
            "AppointmentWeekday": INT_TO_WEEKDAY_NAME.get(wk_app, str(wk_app)),
            "ScheduledWeekday": INT_TO_WEEKDAY_NAME.get(wk_sch, str(wk_sch)),
            "AppointmentMonth": INT_TO_MONTH_NAME.get(m_app, str(m_app))
        }
    }


def predict_batch_appointments(pipeline, df):
    """
    Processes an uploaded DataFrame, validates required features,
    and returns predictions and risk categories.
    """
    df = df.copy()

    # Verify column existence (case-insensitive check)
    col_map = {}
    for req in EXPECTED_FEATURES:
        matched = [c for c in df.columns if c.strip().lower() == req.lower()]
        if not matched:
            raise ValueError(
                f"Missing required column: '{req}'. Uploaded CSV must contain: {', '.join(EXPECTED_FEATURES)}"
            )
        col_map[matched[0]] = req

    # Standardize column names
    df = df.rename(columns=col_map)

    # Preprocess columns to match model training expectations
    processed_df = pd.DataFrame()
    processed_df['WaitingDays'] = pd.to_numeric(df['WaitingDays'], errors='coerce').fillna(0).clip(lower=0)
    processed_df['AppointmentWeekday'] = df['AppointmentWeekday'].apply(normalize_weekday)
    processed_df['ScheduledWeekday'] = df['ScheduledWeekday'].apply(normalize_weekday)
    processed_df['AppointmentMonth'] = df['AppointmentMonth'].apply(normalize_month)

    # Ensure exact column order
    processed_df = processed_df[EXPECTED_FEATURES]

    # Model inference
    probabilities = pipeline.predict_proba(processed_df)
    p_shows = probabilities[:, 0]
    p_noshows = probabilities[:, 1]

    # Append results to original DataFrame
    df['Show_Probability_%'] = np.round(p_shows * 100, 1)
    df['NoShow_Probability_%'] = np.round(p_noshows * 100, 1)
    
    risks = [categorize_risk(p)[0] for p in p_noshows]
    df['Risk_Level'] = risks
    df['Recommended_Action'] = [
        generate_scheduling_recommendation(r, w, p)['action']
        for r, w, p in zip(risks, processed_df['WaitingDays'], p_noshows)
    ]

    return df, {
        "total_records": len(df),
        "low_risk_count": int(sum(df['Risk_Level'] == 'Low Risk')),
        "medium_risk_count": int(sum(df['Risk_Level'] == 'Medium Risk')),
        "high_risk_count": int(sum(df['Risk_Level'] == 'High Risk')),
        "avg_noshow_prob": float(np.mean(p_noshows) * 100)
    }
