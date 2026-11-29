import os
import pandas as pd
import numpy as np

for d in [r'c:\Users\ADMIN\Desktop\new project\data', r'c:\Users\ADMIN\Desktop\new project\scr\utils\utils\data']:
    os.makedirs(d, exist_ok=True)

sample_records = [
    {'PatientID': 'PT-1001', 'PatientName': 'Eleanor Vance', 'Department': 'Cardiology', 'WaitingDays': 2, 'AppointmentWeekday': 'Monday', 'ScheduledWeekday': 'Saturday', 'AppointmentMonth': 'May'},
    {'PatientID': 'PT-1002', 'PatientName': 'Marcus Reed', 'Department': 'Orthopedics', 'WaitingDays': 24, 'AppointmentWeekday': 'Friday', 'ScheduledWeekday': 'Monday', 'AppointmentMonth': 'June'},
    {'PatientID': 'PT-1003', 'PatientName': 'Sophia Chen', 'Department': 'Dermatology', 'WaitingDays': 4, 'AppointmentWeekday': 'Wednesday', 'ScheduledWeekday': 'Friday', 'AppointmentMonth': 'April'},
    {'PatientID': 'PT-1004', 'PatientName': 'James Miller', 'Department': 'Neurology', 'WaitingDays': 45, 'AppointmentWeekday': 'Tuesday', 'ScheduledWeekday': 'Thursday', 'AppointmentMonth': 'July'},
    {'PatientID': 'PT-1005', 'PatientName': 'Amina Patel', 'Department': 'Pediatrics', 'WaitingDays': 0, 'AppointmentWeekday': 'Thursday', 'ScheduledWeekday': 'Thursday', 'AppointmentMonth': 'May'},
    {'PatientID': 'PT-1006', 'PatientName': 'David Kim', 'Department': 'General Medicine', 'WaitingDays': 18, 'AppointmentWeekday': 'Monday', 'ScheduledWeekday': 'Wednesday', 'AppointmentMonth': 'August'},
    {'PatientID': 'PT-1007', 'PatientName': 'Chloe Bennett', 'Department': 'Endocrinology', 'WaitingDays': 35, 'AppointmentWeekday': 'Friday', 'ScheduledWeekday': 'Monday', 'AppointmentMonth': 'September'},
    {'PatientID': 'PT-1008', 'PatientName': 'Robert Taylor', 'Department': 'Ophthalmology', 'WaitingDays': 1, 'AppointmentWeekday': 'Tuesday', 'ScheduledWeekday': 'Monday', 'AppointmentMonth': 'May'},
    {'PatientID': 'PT-1009', 'PatientName': 'Fatima Al-Mansoor', 'Department': 'Gynecology', 'WaitingDays': 12, 'AppointmentWeekday': 'Wednesday', 'ScheduledWeekday': 'Monday', 'AppointmentMonth': 'June'},
    {'PatientID': 'PT-1010', 'PatientName': 'Lucas Garcia', 'Department': 'Cardiology', 'WaitingDays': 55, 'AppointmentWeekday': 'Thursday', 'ScheduledWeekday': 'Friday', 'AppointmentMonth': 'October'},
    {'PatientID': 'PT-1011', 'PatientName': 'Sarah Connor', 'Department': 'General Medicine', 'WaitingDays': 7, 'AppointmentWeekday': 'Friday', 'ScheduledWeekday': 'Friday', 'AppointmentMonth': 'November'},
    {'PatientID': 'PT-1012', 'PatientName': 'Alexander Wright', 'Department': 'Oncology', 'WaitingDays': 3, 'AppointmentWeekday': 'Monday', 'ScheduledWeekday': 'Friday', 'AppointmentMonth': 'December'}
]

sample_df = pd.DataFrame(sample_records)
sample_df.to_csv(r'c:\Users\ADMIN\Desktop\new project\data\sample_appointments.csv', index=False)
sample_df.to_csv(r'c:\Users\ADMIN\Desktop\new project\scr\utils\utils\data\sample_appointments.csv', index=False)

np.random.seed(42)
n = 1200
departments = ['General Medicine', 'Cardiology', 'Orthopedics', 'Pediatrics', 'Dermatology', 'Neurology', 'Ophthalmology', 'Gynecology']
weekdays = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday']
weekday_map = {'Monday': 0, 'Tuesday': 1, 'Wednesday': 2, 'Thursday': 3, 'Friday': 4, 'Saturday': 5, 'Sunday': 6}

waiting_days = np.random.gamma(shape=1.5, scale=7.5, size=n).astype(int)
app_wk_names = np.random.choice(weekdays, size=n, p=[0.22, 0.22, 0.21, 0.19, 0.15, 0.01])
sch_wk_names = np.random.choice(weekdays, size=n, p=[0.24, 0.22, 0.20, 0.18, 0.15, 0.01])
months = np.random.choice(range(1, 13), size=n)
dept_list = np.random.choice(departments, size=n)

prob_noshow = 1 / (1 + np.exp(-( -1.0 + 0.04 * waiting_days + (app_wk_names == 'Friday') * 0.3 )))
noshow = (np.random.rand(n) < prob_noshow).astype(int)

bench_df = pd.DataFrame({
    'AppointmentID': [f'APT-{20000+i}' for i in range(n)],
    'Department': dept_list,
    'WaitingDays': waiting_days,
    'AppointmentWeekday': [weekday_map[d] for d in app_wk_names],
    'AppointmentWeekdayName': app_wk_names,
    'ScheduledWeekday': [weekday_map[d] for d in sch_wk_names],
    'ScheduledWeekdayName': sch_wk_names,
    'AppointmentMonth': months,
    'NoShow': noshow,
    'Status': np.where(noshow == 1, 'No-Show', 'Attended')
})

bench_df.to_csv(r'c:\Users\ADMIN\Desktop\new project\data\benchmark_data.csv', index=False)
bench_df.to_csv(r'c:\Users\ADMIN\Desktop\new project\scr\utils\utils\data\benchmark_data.csv', index=False)
print('Successfully generated datasets!')
