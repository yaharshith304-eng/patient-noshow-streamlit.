"""
Visualizations Utility
Creates interactive Plotly charts for patient risk, sensitivity analysis,
batch summaries, and hospital dashboard overview analytics.
"""

import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np


def create_gauge_chart(noshow_prob, risk_color, risk_tier):
    """
    Creates an interactive, modern medical risk gauge chart.
    """
    prob_pct = round(noshow_prob * 100, 1)

    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=prob_pct,
        number={'suffix': "%", 'font': {'size': 38, 'color': '#1E293B', 'family': 'Inter, sans-serif'}},
        title={'text': f"<b>No-Show Risk Index</b><br><span style='color:{risk_color}; font-size:16px;'>{risk_tier}</span>",
               'font': {'size': 18, 'color': '#334155'}},
        gauge={
            'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "#94A3B8"},
            'bar': {'color': risk_color, 'thickness': 0.28},
            'bgcolor': "white",
            'borderwidth': 1,
            'bordercolor': "#E2E8F0",
            'steps': [
                {'range': [0, 35], 'color': 'rgba(16, 185, 129, 0.15)'},
                {'range': [35, 60], 'color': 'rgba(245, 158, 11, 0.18)'},
                {'range': [60, 100], 'color': 'rgba(239, 68, 68, 0.18)'}
            ],
            'threshold': {
                'line': {'color': risk_color, 'width': 4},
                'thickness': 0.8,
                'value': prob_pct
            }
        }
    ))

    fig.update_layout(
        height=280,
        margin=dict(l=25, r=25, t=55, b=20),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(family="Inter, sans-serif")
    )
    return fig


def create_probability_bar_chart(p_show, p_noshow):
    """
    Side-by-side probability comparison bar chart.
    """
    categories = ['Will Attend (Show)', 'Will Miss (No-Show)']
    values = [round(p_show * 100, 1), round(p_noshow * 100, 1)]
    colors = ['#10B981', '#EF4444']

    fig = go.Figure(data=[
        go.Bar(
            x=categories,
            y=values,
            text=[f"{v}%" for v in values],
            textposition='outside',
            marker=dict(
                color=colors,
                cornerradius=8,
                line=dict(color='rgba(0,0,0,0.05)', width=1)
            ),
            width=0.45
        )
    ])

    fig.update_layout(
        title="<b>Probability Distribution Comparison</b>",
        yaxis=dict(title="Probability (%)", range=[0, 110], gridcolor='#F1F5F9'),
        xaxis=dict(tickfont=dict(size=13, weight=600)),
        height=280,
        margin=dict(l=20, r=20, t=50, b=20),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)'
    )
    return fig


def create_waiting_days_sensitivity_chart(pipeline, app_weekday, sch_weekday, app_month, current_wait_days):
    """
    Plots the sensitivity curve of how Waiting Days directly alters the no-show probability.
    """
    test_days = list(range(0, 65, 2))
    sim_data = pd.DataFrame({
        'WaitingDays': test_days,
        'AppointmentWeekday': [app_weekday] * len(test_days),
        'ScheduledWeekday': [sch_weekday] * len(test_days),
        'AppointmentMonth': [app_month] * len(test_days)
    })

    sim_probs = pipeline.predict_proba(sim_data)[:, 1] * 100

    fig = go.Figure()

    # Probability line
    fig.add_trace(go.Scatter(
        x=test_days,
        y=sim_probs,
        mode='lines+markers',
        name='No-Show Prob Curve',
        line=dict(color='#0284C7', width=3, shape='spline'),
        marker=dict(size=4),
        fill='tozeroy',
        fillcolor='rgba(2, 132, 199, 0.08)'
    ))

    # Current patient marker
    curr_df = pd.DataFrame([{
        'WaitingDays': current_wait_days,
        'AppointmentWeekday': app_weekday,
        'ScheduledWeekday': sch_weekday,
        'AppointmentMonth': app_month
    }])
    curr_prob = float(pipeline.predict_proba(curr_df)[0][1] * 100)

    fig.add_trace(go.Scatter(
        x=[current_wait_days],
        y=[curr_prob],
        mode='markers+text',
        name='Current Patient',
        text=[f"Current: {current_wait_days}d ({curr_prob:.1f}%)"],
        textposition="top left",
        marker=dict(color='#DC2626', size=13, symbol='diamond')
    ))

    # Risk zones
    fig.add_hrect(y0=0, y1=35, line_width=0, fillcolor="#10B981", opacity=0.07, annotation_text="Low Risk Zone", annotation_position="bottom right")
    fig.add_hrect(y0=35, y1=60, line_width=0, fillcolor="#F59E0B", opacity=0.07, annotation_text="Medium Risk Zone", annotation_position="top right")
    fig.add_hrect(y0=60, y1=100, line_width=0, fillcolor="#EF4444", opacity=0.07, annotation_text="High Risk Zone", annotation_position="top right")

    fig.update_layout(
        title="<b>Impact of Lead Waiting Days on No-Show Likelihood</b>",
        xaxis=dict(title="Waiting Lead Time (Days)", gridcolor='#F1F5F9'),
        yaxis=dict(title="No-Show Probability (%)", range=[0, 105], gridcolor='#F1F5F9'),
        height=320,
        margin=dict(l=20, r=20, t=50, b=20),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        showlegend=False
    )
    return fig


def create_batch_pie_chart(summary):
    """
    Donut chart of batch prediction risk tiers.
    """
    labels = ['Low Risk', 'Medium Risk', 'High Risk']
    values = [
        summary.get('low_risk_count', 0),
        summary.get('medium_risk_count', 0),
        summary.get('high_risk_count', 0)
    ]
    colors = ['#10B981', '#F59E0B', '#EF4444']

    fig = go.Figure(data=[go.Pie(
        labels=labels,
        values=values,
        hole=0.55,
        marker=dict(colors=colors),
        textinfo='label+percent+value',
        textfont=dict(size=12)
    )])

    fig.update_layout(
        title="<b>Batch Risk Breakdown</b>",
        height=300,
        margin=dict(l=20, r=20, t=50, b=20),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        legend=dict(orientation="h", yanchor="bottom", y=-0.2, xanchor="center", x=0.5)
    )
    return fig


def create_overview_weekday_chart(df):
    """
    Plots appointment volume and attendance rate by weekday.
    """
    day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
    summary = df.groupby('AppointmentWeekdayName').agg(
        Total=('NoShow', 'count'),
        NoShowRate=('NoShow', lambda x: np.mean(x) * 100)
    ).reindex(day_order).fillna(0).reset_index()

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=summary['AppointmentWeekdayName'],
        y=summary['Total'],
        name='Total Bookings',
        marker_color='#38BDF8',
        opacity=0.85
    ))

    fig.add_trace(go.Scatter(
        x=summary['AppointmentWeekdayName'],
        y=summary['NoShowRate'],
        name='No-Show Rate (%)',
        yaxis='y2',
        mode='lines+markers',
        line=dict(color='#EF4444', width=3),
        marker=dict(size=8)
    ))

    fig.update_layout(
        title="<b>Booking Volume vs. No-Show Rate by Weekday</b>",
        yaxis=dict(title="Number of Appointments", gridcolor='#F1F5F9'),
        yaxis2=dict(
            title="No-Show Rate (%)",
            overlaying='y',
            side='right',
            range=[0, 60]
        ),
        xaxis=dict(title="Day of Week"),
        height=320,
        margin=dict(l=20, r=40, t=50, b=20),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    return fig


def create_overview_lead_time_chart(df):
    """
    Grouped lead time buckets vs No-Show rate.
    """
    bins = [0, 2, 7, 14, 30, 90, 365]
    labels = ['Same/Next Day (0-2d)', 'Short (3-7d)', 'Medium (8-14d)', 'Extended (15-30d)', 'Long (31-90d)', 'Very Long (>90d)']
    df['LeadCategory'] = pd.cut(df['WaitingDays'], bins=bins, labels=labels, include_lowest=True)

    summary = df.groupby('LeadCategory', observed=False).agg(
        Appointments=('NoShow', 'count'),
        NoShowRate=('NoShow', lambda x: np.mean(x) * 100)
    ).reset_index()

    fig = px.bar(
        summary,
        x='LeadCategory',
        y='NoShowRate',
        text='NoShowRate',
        color='NoShowRate',
        color_continuous_scale='Reds',
        title="<b>Lead Time Impact: No-Show Probability by Waiting Bracket</b>"
    )

    fig.update_traces(
        texttemplate='%{text:.1f}%',
        textposition='outside'
    )

    fig.update_layout(
        xaxis_title="Waiting Days Bracket",
        yaxis_title="Observed No-Show Rate (%)",
        yaxis=dict(range=[0, max(summary['NoShowRate'].max() * 1.25, 60)], gridcolor='#F1F5F9'),
        height=320,
        margin=dict(l=20, r=20, t=50, b=20),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        coloraxis_showscale=False
    )
    return fig
