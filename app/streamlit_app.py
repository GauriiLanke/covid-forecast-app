import streamlit as st
import pandas as pd
import joblib
import plotly.graph_objects as go
import plotly.express as px
from datetime import timedelta

# ------------------ PAGE CONFIG ------------------
st.set_page_config(page_title="COVID Forecast Dashboard", page_icon="🧫", layout="wide", initial_sidebar_state="expanded")

# ------------------ SIDEBAR & THEME ------------------
# 1. Best Image of COVID-19 at the top of the Sidebar
try:
    st.sidebar.image(r"C:\Users\SAINATH\.gemini\antigravity\brain\f07a36ce-61e3-428b-a9f0-aa5e243d36a4\covid_virus_render_1776100659468.png", use_container_width=True)
except:
    pass # Falback if image isn't found exactly

# 2. Night/Day Toggle in Sidebar (1 Button only)
st.sidebar.markdown("<br>", unsafe_allow_html=True)
is_night = st.sidebar.toggle("🌙 Night Mode", value=True)
theme = "Dark Mode" if is_night else "Light Mode"
st.sidebar.markdown("---")

# Dynamic Theme Variables
if theme == "Dark Mode":
    bg_color = "#0f172a"
    text_color = "#f8fafc"
    card_bg = "#1e293b"
    border_color = "#334155"
    title_color = "#38bdf8"
    plotly_template = "plotly_dark"
    shadow = "0px 10px 30px rgba(0,0,0,0.5)"
    chart_line_color = "#00f2fe"
    forecast_line_color = "#fb7185"
    table_cmap = "Purples"
else:
    bg_color = "#f8fafc"
    text_color = "#0f172a"
    card_bg = "#ffffff"
    border_color = "#e2e8f0"
    title_color = "#0ea5e9"
    plotly_template = "plotly_white"
    shadow = "0px 10px 30px rgba(0,0,0,0.05)"
    chart_line_color = "#0ea5e9"
    forecast_line_color = "#e11d48"
    table_cmap = "Blues"

# ------------------ DYNAMIC CSS INJECTION ------------------
st.markdown(f"""
<style>
/* Force global background */
[data-testid="stAppViewContainer"] {{
    background-color: {bg_color};
}}
[data-testid="stSidebar"] {{
    background-color: {card_bg};
    border-right: 1px solid {border_color};
}}
[data-testid="stSidebar"] * {{
    color: {text_color} !important;
}}

/* Header Styling */
.main-header {{
    background: {card_bg};
    padding: 35px 40px;
    border-radius: 20px;
    box-shadow: {shadow};
    margin-bottom: 30px;
    border: 1px solid {border_color};
}}
.main-title {{
    font-size: 40px;
    font-weight: 800;
    color: {title_color};
    margin: 0;
    line-height: 1.2;
}}
.main-subtitle {{
    color: #64748b;
    font-size: 18px;
    font-weight: 500;
    margin-top: 10px;
}}

/* Metric Cards with Hover Animation */
.metric-box {{
    background: {card_bg};
    padding: 25px 20px;
    border-radius: 20px;
    box-shadow: {shadow};
    text-align: center;
    border: 1px solid {border_color};
    transition: transform 0.3s ease, box-shadow 0.3s ease;
}}
.metric-box:hover {{
    transform: translateY(-8px);
    box-shadow: 0px 15px 35px rgba(0,0,0,0.25);
}}
.metric-label {{
    color: #64748b;
    font-size: 15px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 1.5px;
}}
.metric-value {{
    font-size: 38px;
    font-weight: 800;
    color: {text_color};
    margin-top: 12px;
}}

/* Section Titles */
.section-header {{
    font-size: 26px;
    font-weight: 800;
    color: {text_color};
    margin-top: 50px;
    margin-bottom: 25px;
    display: flex;
    align-items: center;
    gap: 12px;
}}
.section-icon {{
    background: {title_color};
    color: white;
    padding: 8px 12px;
    border-radius: 12px;
    font-size: 20px;
}}

/* Prominent Horizon Setup Box */
.horizon-box {{
    background: rgba(56, 189, 248, 0.08);
    border: 1px dashed {title_color};
    padding: 15px;
    border-radius: 12px;
    margin-bottom: 20px;
    text-align: center;
}}
.horizon-title {{
    color: {title_color};
    font-size: 16px;
    font-weight: bold;
    margin-bottom: -10px;
}}

/* St dataframe and text overrides */
[data-testid="stMarkdownContainer"] p {{
    color: {text_color};
}}
</style>
""", unsafe_allow_html=True)

# ------------------ LOAD DATA ------------------
@st.cache_resource(show_spinner=False)
def load_assets():
    model = joblib.load("../models/covid_model.joblib")
    df = pd.read_csv("../data/covid_data.csv")
    df['Date'] = pd.to_datetime(df['Date'], dayfirst=True)
    df = df[['Date', 'Daily Confirmed']]
    df.rename(columns={'Daily Confirmed': 'Cases'}, inplace=True)
    return model, df

with st.spinner("Loading AI Model and Data..."):
    model, df = load_assets()

# ------------------ SIDEBAR CRITICAL CONTROLS ------------------
st.sidebar.markdown(f"""
<div class="horizon-box">
    <div class="horizon-title">🎯 AI FORECAST HORIZON</div>
</div>
""", unsafe_allow_html=True)

# The most important input
days = st.sidebar.slider("Select Days into the Future:", min_value=1, max_value=30, value=14, step=1)
st.sidebar.markdown("---")
show_table = st.sidebar.toggle("📑 Show Forecast Data Table", value=True)


# ------------------ HEADER ------------------
st.markdown(f"""
<div class="main-header">
    <div class="main-title">🧫 COVID-19 Forecast Dashboard</div>
    <div class="main-subtitle">India • Advanced AI Forecasting • Interactive Analytics</div>
</div>
""", unsafe_allow_html=True)

# ------------------ KPI CARDS ------------------
col1, col2, col3 = st.columns(3)

with col1:
    st.markdown(f"""
    <div class="metric-box">
        <div class="metric-label">📊 Total Validated Cases</div>
        <div class="metric-value">{int(df["Cases"].sum()):,}</div>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown(f"""
    <div class="metric-box">
        <div class="metric-label">📈 Peak Daily Cases</div>
        <div class="metric-value">{int(df["Cases"].max()):,}</div>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown(f"""
    <div class="metric-box">
        <div class="metric-label">📅 Latest Reported Cases</div>
        <div class="metric-value">{int(df["Cases"].iloc[-1]):,}</div>
    </div>
    """, unsafe_allow_html=True)

# ------------------ HISTORICAL GRAPH ------------------
st.markdown(f"""
<div class="section-header">
    <span class="section-icon">📉</span> Historical COVID-19 Trend
</div>
""", unsafe_allow_html=True)

fig1 = px.area(
    df, x="Date", y="Cases",
    template=plotly_template
)
fig1.update_traces(
    line=dict(color=chart_line_color, width=2.5),
    fillcolor=chart_line_color,
    opacity=0.15
)
fig1.update_layout(
    paper_bgcolor='rgba(0,0,0,0)',
    plot_bgcolor='rgba(0,0,0,0)',
    margin=dict(l=0, r=0, t=20, b=0),
    xaxis=dict(showgrid=False, title=""),
    yaxis=dict(showgrid=True, gridcolor=border_color, title="Daily Cases", showline=False),
    hovermode="x unified"
)
st.plotly_chart(fig1, use_container_width=True)

# ------------------ ADDITIONAL INTERACTIVE GRAPH (MONTHLY BARS) ------------------
st.markdown(f"""
<div class="section-header">
    <span class="section-icon">📊</span> Monthly Cases Distribution
</div>
""", unsafe_allow_html=True)

df_monthly = df.copy()
df_monthly['Month_Year'] = df_monthly['Date'].dt.strftime('%b %Y')
# Preserving sorting while mapping string format
df_monthly['Sort_Key'] = df_monthly['Date'].dt.strftime('%Y-%m')

monthly_agg = df_monthly.groupby(['Sort_Key', 'Month_Year'])['Cases'].sum().reset_index()
monthly_agg = monthly_agg.sort_values('Sort_Key').tail(20) # Last 20 months

fig3 = px.bar(
    monthly_agg, x="Month_Year", y="Cases",
    template=plotly_template,
    color="Cases",
    color_continuous_scale=table_cmap
)
fig3.update_layout(
    paper_bgcolor='rgba(0,0,0,0)',
    plot_bgcolor='rgba(0,0,0,0)',
    margin=dict(l=0, r=0, t=10, b=0),
    xaxis=dict(showgrid=False, title=""),
    yaxis=dict(showgrid=True, gridcolor=border_color, title="Total Cases (Aggregated)"),
    coloraxis_showscale=False,
    hovermode="x unified"
)
st.plotly_chart(fig3, use_container_width=True)

# ------------------ FORECAST ENGINE ------------------
last_cases = list(df['Cases'].values[-7:])
last_date = df['Date'].iloc[-1]

future_dates = []
predictions = []

for i in range(days):
    lag1 = last_cases[-1]
    lag2 = last_cases[-2]
    lag7 = last_cases[0]
    rolling_mean = sum(last_cases) / 7

    input_data = pd.DataFrame([[lag1, lag2, lag7, rolling_mean]],
                              columns=['lag1','lag2','lag7','rolling_mean'])

    pred = model.predict(input_data)[0]
    # Prevent negative cases
    pred = max(0, pred)

    predictions.append(pred)
    last_cases.pop(0)
    last_cases.append(pred)

    future_dates.append(last_date + timedelta(days=i+1))

forecast_df = pd.DataFrame({
    "Date": future_dates,
    "Forecast": predictions
})

# ------------------ FORECAST GRAPH ------------------
st.markdown(f"""
<div class="section-header">
    <span class="section-icon">🔮</span> AI Future Forecast
</div>
""", unsafe_allow_html=True)

fig2 = go.Figure()

# Plot recent actuals (last 90 days for better zoom context)
recent_df = df.tail(90)
fig2.add_trace(go.Scatter(
    x=recent_df["Date"], y=recent_df["Cases"],
    mode="lines+markers", name="Actual",
    line=dict(color=chart_line_color, width=3),
    marker=dict(size=4)
))

# Plot future predictions
fig2.add_trace(go.Scatter(
    x=forecast_df["Date"], y=forecast_df["Forecast"],
    mode="lines+markers", name="Forecast",
    line=dict(color=forecast_line_color, width=3, dash="dot"),
    marker=dict(size=8, symbol="diamond")
))

fig2.update_layout(
    template=plotly_template,
    paper_bgcolor='rgba(0,0,0,0)',
    plot_bgcolor='rgba(0,0,0,0)',
    margin=dict(l=0, r=0, t=30, b=0),
    xaxis=dict(showgrid=False, title=""),
    yaxis=dict(showgrid=True, gridcolor=border_color, title="Predicted Cases"),
    hovermode="x unified",
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
)

st.plotly_chart(fig2, use_container_width=True)

# ------------------ GRID BREAKDOWN & EXPORT ------------------
if show_table:
    st.markdown(f"""
    <div class="section-header">
        <span class="section-icon">📅</span> Daily Forecast Breakdown
    </div>
    """, unsafe_allow_html=True)
    
    # Create an attractive grid of cards instead of a raw table
    cols_per_row = 5
    for i in range(0, len(forecast_df), cols_per_row):
        cols = st.columns(cols_per_row)
        for j, col in enumerate(cols):
            idx = i + j
            if idx < len(forecast_df):
                f_date = forecast_df.iloc[idx]['Date']
                f_val = forecast_df.iloc[idx]['Forecast']
                
                day_str = f_date.strftime('%d %b')
                day_name = f_date.strftime('%A')
                
                # Applying custom CSS directly to the card
                col.markdown(f"""
                <div style="background: {card_bg}; padding: 15px 10px; border-radius: 16px; box-shadow: {shadow}; text-align: center; border: 1px solid {border_color}; margin-bottom: 20px;">
                    <div style="color: #64748b; font-size: 12px; font-weight: 800; letter-spacing: 1px; text-transform: uppercase;">{day_name}</div>
                    <div style="color: {text_color}; font-size: 15px; font-weight: 600;">{day_str}</div>
                    <div style="color: {title_color}; font-size: 26px; font-weight: 800; margin-top: 8px;">{int(f_val):,}</div>
                </div>
                """, unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Keep the perfectly centered download button below the dynamic grid
    t_col1, t_col2, t_col3 = st.columns([1, 2, 1])
    with t_col2:
        csv_data = forecast_df.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="📥 Download Detailed Forecast CSV",
            data=csv_data,
            file_name='covid_forecast_export.csv',
            mime='text/csv',
            type="primary",
            use_container_width=True
        )