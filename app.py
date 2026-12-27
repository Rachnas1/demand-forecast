"""Streamlit dashboard. Run with: streamlit run app.py"""
import json

import altair as alt
import pandas as pd
import streamlit as st

from demand.data import LOCAL_ZONE, load_hourly
from demand.models import BASELINES, score
from demand.train import RESULTS, run

DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
BLUE, ORANGE = "#1f5fa8", "#d1662b"

st.set_page_config(page_title="Electricity Demand Forecast", layout="wide")


def local_time(frame):
    """Melbourne clock time without a zone, so charts show it unchanged."""
    return frame.set_axis(frame.index.tz_convert(LOCAL_ZONE).tz_localize(None).rename("Time"))


@st.cache_data(show_spinner="Loading data")
def get_hourly():
    return local_time(load_hourly())


@st.cache_data(show_spinner="Training the models. This takes about a minute the first time.")
def get_results():
    saved = RESULTS / "predictions.csv"
    if not saved.exists():
        run()
    predictions = pd.read_csv(saved, parse_dates=["Time"], index_col="Time")
    return local_time(predictions), json.loads((RESULTS / "metrics.json").read_text())


def forecast_page(predictions, metrics):
    methods = list(metrics["test"])
    left, right = st.columns(2)
    method = left.selectbox("Forecast method", methods, index=methods.index(metrics["chosen_model"]))
    first, last = predictions.index[0].date(), predictions.index[-1].date()
    dates = right.date_input(
        "Dates", (pd.Timestamp("2014-06-16").date(), pd.Timestamp("2014-06-22").date()),
        min_value=first, max_value=last,
    )
    if len(dates) != 2:
        st.info("Choose an end date too.")
        return
    period = predictions.loc[str(dates[0]) : str(dates[1])]
    result = score(period["Actual"], period[method])
    for column, (name, value) in zip(st.columns(3), result.items()):
        column.metric(name, f"{value:.1f}%" if name == "MAPE" else f"{value:,.0f} MW")

    long = period[["Actual", method]].rename(columns={method: "Forecast"})
    long = long.reset_index().melt("Time", var_name="Series", value_name="MW")
    st.altair_chart(
        alt.Chart(long).mark_line().encode(
            x=alt.X("Time:T", title=None),
            y=alt.Y("MW:Q", scale=alt.Scale(zero=False), title="Demand (MW)"),
            color=alt.Color("Series:N", title=None, legend=alt.Legend(orient="top"),
                            scale=alt.Scale(domain=["Actual", "Forecast"], range=[BLUE, ORANGE])),
            tooltip=["Time:T", "Series:N", alt.Tooltip("MW:Q", format=",.0f")],
        ).properties(height=380).interactive(bind_y=False),
        width="stretch",
    )


def comparison_page(predictions, metrics):
    table = pd.DataFrame(metrics["test"]).T.rename_axis("Method").reset_index()
    table["Type"] = table["Method"].map(lambda m: "Baseline" if m in BASELINES else "Machine learning")
    st.write(
        f"Every method predicts all {metrics['test_hours']:,} hours of 2014. "
        f"**{metrics['chosen_model']}** was chosen using 2012 and 2013 only."
    )
    st.altair_chart(
        alt.Chart(table).mark_bar().encode(
            x=alt.X("MAE:Q", title="Average error, MAE (MW). Lower is better."),
            y=alt.Y("Method:N", sort="x", title=None, axis=alt.Axis(labelLimit=200, labelOverlap=False)),
            color=alt.Color("Type:N", title=None, legend=alt.Legend(orient="top"),
                            scale=alt.Scale(domain=["Baseline", "Machine learning"], range=["#8a97a5", BLUE])),
            tooltip=["Method", alt.Tooltip("MAE:Q", format=".1f"), alt.Tooltip("RMSE:Q", format=".1f")],
        ).properties(height=300),
        width="stretch",
    )
    st.dataframe(
        table[["Method", "MAE", "RMSE", "MAPE"]].sort_values("MAE"), hide_index=True, width="stretch",
        column_config={
            "MAE": st.column_config.NumberColumn("MAE (MW)", format="%.1f"),
            "RMSE": st.column_config.NumberColumn("RMSE (MW)", format="%.1f"),
            "MAPE": st.column_config.NumberColumn("MAPE", format="%.1f%%"),
        },
    )
    st.subheader("Hardest days")
    chosen = metrics["chosen_model"]
    error = (predictions["Actual"] - predictions[chosen]).abs()
    worst = error.groupby(error.index.date).mean().nlargest(5).rename("Average error (MW)")
    st.dataframe(worst.round(0).rename_axis("Day").reset_index(), hide_index=True)


def explore_page(hourly):
    left, right = st.columns(2)
    pattern = hourly.groupby([hourly.index.day_of_week, hourly.index.hour])["Demand"].mean()
    pattern = pattern.rename_axis(["Day", "Hour"]).reset_index()
    pattern["Day"] = pattern["Day"].map(dict(enumerate(DAYS)))
    left.subheader("Average demand through the week")
    left.altair_chart(
        alt.Chart(pattern).mark_rect().encode(
            x=alt.X("Hour:O", axis=alt.Axis(labelAngle=0)),
            y=alt.Y("Day:O", sort=DAYS, title=None),
            color=alt.Color("Demand:Q", title="MW", scale=alt.Scale(scheme="blues")),
            tooltip=["Day", "Hour", alt.Tooltip("Demand:Q", format=",.0f")],
        ).properties(height=320), width="stretch",
    )
    daily = hourly.resample("D").agg({"Demand": "mean", "Temperature": "mean"}).reset_index()
    right.subheader("Daily demand and temperature")
    right.altair_chart(
        alt.Chart(daily).mark_circle(size=30, opacity=0.45, color=BLUE).encode(
            x=alt.X("Temperature:Q", title="Average temperature (°C)", scale=alt.Scale(zero=False)),
            y=alt.Y("Demand:Q", title="Average demand (MW)", scale=alt.Scale(zero=False)),
            tooltip=[alt.Tooltip("Time:T", title="Day"), alt.Tooltip("Demand:Q", format=",.0f"),
                     alt.Tooltip("Temperature:Q", format=".1f")],
        ).properties(height=320), width="stretch",
    )
    st.write("Demand rises on both cold and hot days, when people heat or cool their homes.")


st.title("Electricity Demand Forecast")
st.write("Hourly demand in Victoria, Australia, predicted 24 hours ahead.")
predictions, metrics = get_results()
forecast_tab, comparison_tab, explore_tab = st.tabs(["Forecast", "Compare methods", "Explore the data"])
with forecast_tab:
    forecast_page(predictions, metrics)
with comparison_tab:
    comparison_page(predictions, metrics)
with explore_tab:
    explore_page(get_hourly())
