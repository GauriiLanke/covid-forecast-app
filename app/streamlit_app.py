import streamlit as st
import pandas as pd
import joblib
import plotly.graph_objects as go
import plotly.express as px
from datetime import timedelta

# ------------------ PAGE CONFIG ------------------
st.set_page_config(page_title="COVID Forecast", layout="wide")

# ------------------ CUSTOM CSS ------------------
st.markdown("""
<style>
body {
    background-color: #0f172a;
}
.big-title {
    font-size: 48px;
    font-weight: 800;
    color: #38bdf8;
}
.subtitle {
    color: #94a3b8;
    font-size: 18px;
}
.metric-card {
    background: rgba(255,255,255,0.05);
    padding: 20px;
    border-radius: 20px;
    backdrop-filter: blur(10px);
    text-align: center;
    box-shadow: 0px 4px 30px rgba(0,0,0,0.2);
}
</style>
""", unsafe_allow_html=True)

# ------------------ HEADER ------------------
st.markdown('<div class="big-title">🦠 COVID-19 Forecast Dashboard</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">India • AI Forecasting • Interactive Analytics</div>', unsafe_allow_html=True)
st.markdown("---")

# ------------------ LOAD DATA ------------------
model = joblib.load("../models/covid_model.joblib")

df = pd.read_csv("../data/covid_data.csv")
df['Date'] = pd.to_datetime(df['Date'], dayfirst=True)

df = df[['Date', 'Daily Confirmed']]
df.rename(columns={'Daily Confirmed': 'Cases'}, inplace=True)

# ------------------ SIDEBAR ------------------
st.sidebar.markdown("## ⚙️ Control Panel")
days = st.sidebar.slider("Forecast Days", 1, 30, 7)

show_table = st.sidebar.toggle("Show Data Table")

# ------------------ KPI CARDS ------------------
col1, col2, col3 = st.columns(3)

with col1:
    st.markdown(f"""
    <div class="metric-card">
        <h4>Total Cases</h4>
        <h2>{int(df["Cases"].sum()):,}</h2>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown(f"""
    <div class="metric-card">
        <h4>Peak Cases</h4>
        <h2>{int(df["Cases"].max()):,}</h2>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown(f"""
    <div class="metric-card">
        <h4>Latest Cases</h4>
        <h2>{int(df["Cases"].iloc[-1]):,}</h2>
    </div>
    """, unsafe_allow_html=True)

st.markdown(" ")

# ------------------ HISTORICAL GRAPH ------------------
st.markdown("### 📈 Historical Trend")

fig = px.area(
    df,
    x="Date",
    y="Cases",
    template="plotly_dark",
)

fig.update_traces(line=dict(color="#00f2fe"))
st.plotly_chart(fig, use_container_width=True)

# ------------------ FORECAST ------------------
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

    predictions.append(pred)
    last_cases.pop(0)
    last_cases.append(pred)

    future_dates.append(last_date + timedelta(days=i+1))

forecast_df = pd.DataFrame({
    "Date": future_dates,
    "Forecast": predictions
})

# ------------------ FORECAST GRAPH ------------------
st.markdown("### 🔮 Future Forecast")

fig2 = go.Figure()

fig2.add_trace(go.Scatter(
    x=df["Date"],
    y=df["Cases"],
    mode="lines",
    name="Actual",
    line=dict(color="#38bdf8", width=3)
))

fig2.add_trace(go.Scatter(
    x=forecast_df["Date"],
    y=forecast_df["Forecast"],
    mode="lines+markers",
    name="Forecast",
    line=dict(color="#f43f5e", width=3)
))

fig2.update_layout(
    template="plotly_dark",
    hovermode="x unified"
)

st.plotly_chart(fig2, use_container_width=True)

# ------------------ TABLE ------------------
if show_table:
    st.markdown("### 📊 Forecast Data")
    st.dataframe(forecast_df)

# ------------------ DOWNLOAD ------------------
st.download_button(
    "⬇ Download Forecast",
    forecast_df.to_csv(index=False),
    "forecast.csv"
)