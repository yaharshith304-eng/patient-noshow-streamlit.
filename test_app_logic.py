import sys
import os
import pandas as pd

sys.path.insert(0, r'c:\Users\ADMIN\Desktop\new project')

from utils.model_loader import load_trained_model, get_model_summary
from utils.prediction_engine import predict_single_patient, predict_batch_appointments
from utils.visualizations import (
    create_gauge_chart,
    create_probability_bar_chart,
    create_waiting_days_sensitivity_chart,
    create_batch_pie_chart
)

print('--- Test 1: Load Model ---')
model, path = load_trained_model()
print('Success! Model loaded from:', path)

print('\n--- Test 2: Model Summary ---')
summary = get_model_summary(model)
print('Summary:', summary)

print('\n--- Test 3: Single Patient Prediction ---')
res1 = predict_single_patient(model, 0, 'Monday', 'Monday', 'May')
print(f"Wait=0: {res1['risk_tier']}, NoShow={res1['noshow_probability']*100:.1f}%, Show={res1['show_probability']*100:.1f}%")

res2 = predict_single_patient(model, 20, 'Friday', 'Monday', 'June')
print(f"Wait=20: {res2['risk_tier']}, NoShow={res2['noshow_probability']*100:.1f}%, Show={res2['show_probability']*100:.1f}%")

res3 = predict_single_patient(model, 60, 'Thursday', 'Friday', 'October')
print(f"Wait=60: {res3['risk_tier']}, NoShow={res3['noshow_probability']*100:.1f}%, Show={res3['show_probability']*100:.1f}%")

print('\n--- Test 4: Batch Prediction ---')
df = pd.read_csv(r'c:\Users\ADMIN\Desktop\new project\data\sample_appointments.csv')
res_df, batch_sum = predict_batch_appointments(model, df)
print('Batch records processed:', len(res_df), 'Summary:', batch_sum)

print('\n--- Test 5: Visualizations Generation ---')
g = create_gauge_chart(res2['noshow_probability'], res2['risk_color'], res2['risk_tier'])
b = create_probability_bar_chart(res2['show_probability'], res2['noshow_probability'])
s = create_waiting_days_sensitivity_chart(model, 4, 0, 6, 20)
p = create_batch_pie_chart(batch_sum)
print('All 4 Plotly charts generated successfully!')
print('\n>>> ALL CORE TESTS PASSED SUCCESSFULLY! <<<')
