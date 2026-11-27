"""Smart energy analytics dashboard.

Reads the files written by run_pipeline.py (default folder: outputs/, override with the
ENERGY_OUT environment variable) and shows them in plain language:
  1. is the forecast any good?   2. where is energy being wasted?   3. when are the peaks?
Technical metrics (MAE, RMSE, ...) live in the "Model details" tab.

Run:  streamlit run app.py
"""
import json
import os
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

OUT = Path(os.environ.get("ENERGY_OUT", "outputs"))
METER_NAMES = {0: "electricity", 1: "chilled water", 2: "steam", 3: "hot water"}

# One colour per meaning, used on every chart: blue = what happened, teal = forecast, red = waste.
C_ACTUAL, C_FORECAST, C_WASTE, C_OPT = "#3D6FD9", "#1FB5A5", "#E8553D", "#9B6BDF"
SERIES_SCALE = alt.Scale(domain=["Actual use", "Forecast", "Flagged as waste"],
                         range=[C_ACTUAL, C_FORECAST, C_WASTE])
OPT_SCALE = alt.Scale(domain=["Original schedule", "Optimized schedule"], range=[C_ACTUAL, C_OPT])
SCEN_SCALE = alt.Scale(domain=["Planned (on forecast)", "Realized (on actual use)"], range=["#C9B8F0", C_OPT])
DASH_SCALE = alt.Scale(domain=["Actual use", "Forecast"], range=[[1, 0], [6, 4]])

FEATURE_LABELS = {
    "hour": "Hour of day", "hour_sin": "Hour of day (cycle)", "hour_cos": "Hour of day (cycle)",
    "dayofweek": "Day of week", "month": "Month", "dayofmonth": "Day of month",
    "is_weekend": "Weekend or weekday", "meter": "Meter type", "site_id": "Site",
    "primary_use_code": "Building type", "log_square_feet": "Building size",
    "building_age": "Building age", "floor_count": "Number of floors",
    "air_temperature": "Outdoor temperature", "dew_temperature": "Dew point",
    "cloud_coverage": "Cloud cover", "precip_depth_1_hr": "Rainfall",
    "sea_level_pressure": "Air pressure", "wind_speed": "Wind speed",
    "wind_dir_sin": "Wind direction", "wind_dir_cos": "Wind direction",
    "temp_dew_spread": "Humidity (temperature minus dew point)",
    "lag_24h": "Same hour yesterday", "lag_168h": "Same hour last week",
}

st.set_page_config(page_title="Smart energy analytics", page_icon="⚡", layout="wide")
alt.data_transformers.disable_max_rows()

st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Public+Sans:wght@400;500;600;700&display=swap');
.stApp, .stApp p, .stApp li, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp h4,
.kpi, .kpi * { font-family: 'Public Sans', system-ui, -apple-system, 'Segoe UI', sans-serif; }
.block-container { padding-top: 2.2rem; max-width: 1280px; }
.app-title { font-size: 2.3rem; font-weight: 700; margin: 0 0 .2rem 0; letter-spacing: -.01em; }
.lede { font-size: 1.05rem; line-height: 1.55; max-width: 75ch; opacity: .85; margin: 0 0 1.4rem 0; }
.kpi { background: rgba(127,127,127,.12); border-radius: 8px; padding: 16px 18px; min-height: 158px; }
.kpi .k-label { font-size: .9rem; font-weight: 600; opacity: .8; }
.kpi .k-value { font-size: 2.1rem; font-weight: 700; line-height: 1.2; margin: 4px 0 6px 0; }
.kpi .k-note { font-size: .85rem; line-height: 1.4; opacity: .75; }
.kpi.waste .k-value { color: #E8553D; }
.kpi.small { min-height: 0; }
.kpi.small .k-value { font-size: 1.6rem; }
h3 { margin-top: 1.6rem; }
</style>""", unsafe_allow_html=True)


# ---------------------------------------------------------------- helpers
def show(chart):
    try:
        st.altair_chart(chart, width="stretch")
    except TypeError:                       # older Streamlit versions
        st.altair_chart(chart, use_container_width=True)


def grid(df, **kw):
    try:
        st.dataframe(df, hide_index=True, width="stretch", **kw)
    except (TypeError, ValueError):         # older Streamlit versions
        st.dataframe(df, hide_index=True, use_container_width=True, **kw)


def fmt_energy(kwh):
    kwh = float(kwh)
    if abs(kwh) >= 1e6:
        return f"{kwh / 1e6:,.1f} GWh"
    if abs(kwh) >= 1e3:
        return f"{kwh / 1e3:,.1f} MWh"
    return f"{kwh:,.0f} kWh"


def fmt_money(v):
    v = float(v)
    return f"${v / 1e6:,.2f}M" if abs(v) >= 1e6 else f"${v:,.0f}"


def meter_name(m):
    return METER_NAMES.get(int(m), f"meter {int(m)}")


def kpi(label, value, note, tone=""):
    return (f'<div class="kpi {tone}"><div class="k-label">{label}</div>'
            f'<div class="k-value">{value}</div><div class="k-note">{note}</div></div>')


def series_lines(long, x, y_title, x_format):
    """Solid blue = actual, dashed teal = forecast. `long` has columns x, series, kWh."""
    return alt.Chart(long).mark_line().encode(
        x=alt.X(f"{x}:T", title=None),
        y=alt.Y("kWh:Q", title=y_title),
        color=alt.Color("series:N", scale=SERIES_SCALE,
                        legend=alt.Legend(title=None, orient="top")),
        strokeDash=alt.StrokeDash("series:N", scale=DASH_SCALE, legend=None),
        tooltip=[alt.Tooltip(f"{x}:T", title="Time", format=x_format),
                 alt.Tooltip("series:N", title="Series"),
                 alt.Tooltip("kWh:Q", title="kWh", format=",.1f")])


@st.cache_data
def load(out: str):
    out = Path(out)
    needed = ["predictions_scored.parquet", "metrics.json", "building_summary.csv",
              "daily_peaks.csv", "anomalies.csv"]
    missing = [f for f in needed if not (out / f).is_file()]
    if missing:
        return None, missing
    data = {
        "pred": pd.read_parquet(out / "predictions_scored.parquet"),
        "metrics": json.loads((out / "metrics.json").read_text()),
        "summary": pd.read_csv(out / "building_summary.csv"),
        "peaks": pd.read_csv(out / "daily_peaks.csv", parse_dates=["date", "peak_time"]),
        "anomalies": pd.read_csv(out / "anomalies.csv", parse_dates=["timestamp"]),
    }
    for key, fname in [("importance", "feature_importance.csv"),
                       ("per_building", "per_building_metrics.csv")]:
        f = out / fname
        data[key] = pd.read_csv(f) if f.is_file() else None
    return data, []


@st.cache_data
def load_opt(out: str):
    out = Path(out)
    needed = ["optimization_summary.json", "optimization_schedule.parquet", "optimization_daily.csv"]
    if not all((out / f).is_file() for f in needed):
        return None
    sc = out / "optimization_scenarios.csv"
    return {"summary": json.loads((out / needed[0]).read_text()),
            "schedule": pd.read_parquet(out / needed[1]),
            "daily": pd.read_csv(out / needed[2], parse_dates=["date"]),
            "scenarios": pd.read_csv(sc) if sc.is_file() else None}


# ---------------------------------------------------------------- sidebar
runs = {"Day-ahead model (also uses last week's readings)": OUT}
if (OUT / "nolag" / "predictions_scored.parquet").is_file():
    runs["Weather and calendar model (best for waste alerts)"] = OUT / "nolag"
run_dir = OUT
if len(runs) > 1:
    st.sidebar.markdown("### Forecast to show")
    run_dir = runs[st.sidebar.radio("Forecast to show", list(runs), label_visibility="collapsed")]

st.sidebar.markdown("### How to read this")
st.sidebar.markdown(
    "**Forecast**: how much energy the model expected a building to use in each hour, "
    "from the weather, the time of day and the day of the week.\n\n"
    "**Test period**: the last part of the data. The model never saw it while learning, "
    "so comparing forecast with reality here is a fair test.\n\n"
    "**Flagged as waste**: an hour where a building used far more than forecast "
    "(at least about 65% more, and unusual for that building).\n\n"
    "**Simple baseline**: a no-AI guess, such as repeating last week's use. "
    "The model has to beat it to be worth using.")

data, missing = load(str(run_dir))
st.markdown('<h1 class="app-title">Smart energy analytics</h1>', unsafe_allow_html=True)
if data is None:                            # failure handling: results not available
    st.error(f"No results found in '{run_dir}'. Missing files: {', '.join(missing)}.")
    st.markdown("Create them by running the pipeline, then reload this page:")
    st.code("python run_pipeline.py --data-dir data --both", language="bash")
    st.stop()

pred, metrics, summary, an = data["pred"], data["metrics"], data["summary"], data["anomalies"]
pb = metrics.get("per_building")            # absent in results from older runs

# ---------------------------------------------------------------- headline numbers
n_buildings = len(summary)
cutoff, t_end = pd.Timestamp(metrics["cutoff"]), pred["timestamp"].max()
meters_txt = " and ".join(meter_name(x) for x in sorted(pred["meter"].unique()))
total_kwh, excess_kwh = summary["total_kwh"].sum(), summary["excess_kwh"].sum()
above = pred[pred["is_anomaly"] & (pred["direction"] == "above expected")]
n_alert_hours, n_alert_buildings = len(above), int((summary["excess_kwh"] > 0).sum())

st.markdown(
    f'<p class="lede">From <b>{cutoff:%d %b %Y}</b> to <b>{t_end:%d %b %Y}</b> the model forecast '
    f'hourly <b>{meters_txt}</b> use for <b>{n_buildings} buildings</b>, then we compared the '
    f'forecast with what really happened. Below: how accurate it was, and where buildings used '
    f'much more energy than expected.</p>', unsafe_allow_html=True)

gain = metrics["mae_improvement_vs_best_baseline_%"]
c1, c2, c3, c4 = st.columns(4)
if pb:
    c1.markdown(kpi("Forecast accuracy", f"±{pb['model']['median_NMAE_%']:.0f}%",
                    "For a typical building, hourly forecasts are off by about this much "
                    "relative to its average hourly use."), unsafe_allow_html=True)
else:
    c1.markdown(kpi("Forecast accuracy", f"±{metrics['model']['MAE']:.1f} kWh",
                    "Average gap between forecast and actual use, per building-hour."),
                unsafe_allow_html=True)
c2.markdown(kpi("Better than a simple guess?", f"{abs(gain):.0f}% {'fewer' if gain >= 0 else 'more'} errors",
                "Compared with the best no-AI baseline, such as repeating last week's use."),
            unsafe_allow_html=True)
c3.markdown(kpi("Energy flagged as wasted", fmt_energy(excess_kwh),
                f"Extra use in flagged hours: {100 * excess_kwh / max(total_kwh, 1):.1f}% of all "
                "energy used in the test period.", "waste"), unsafe_allow_html=True)
c4.markdown(kpi("Buildings with alerts", f"{n_alert_buildings} of {n_buildings}",
                f"had at least one hour of unusually high use ({n_alert_hours:,} hours in total)."),
            unsafe_allow_html=True)

tab_over, tab_bld, tab_peak, tab_opt, tab_alert, tab_model = st.tabs(
    ["Overview", "Building forecast", "Peak demand", "Optimization", "Waste alerts", "Model details"])

# ---------------------------------------------------------------- overview
with tab_over:
    st.subheader("Actual vs forecast energy use")
    daily = (pred.groupby(pred["timestamp"].dt.normalize())[["actual", "predicted"]].sum()
                 .reset_index().rename(columns={"timestamp": "day", "actual": "Actual use",
                                                "predicted": "Forecast"})
                 .melt(id_vars="day", var_name="series", value_name="kWh"))
    show(series_lines(daily, "day", "Energy per day, all buildings (kWh)", "%d %b %Y").properties(height=300))
    st.caption("Each point is one day, adding up all buildings. The closer the dashed line "
               "follows the solid line, the better the forecast.")

    left, right = st.columns(2)
    with left:
        st.subheader("Buildings with the most wasted energy")
        top = summary[summary["excess_kwh"] > 0].head(10).assign(
            label=lambda d: [f"Building {int(b)} ({meter_name(m)})"
                             for b, m in zip(d["building_id"], d["meter"])])
        if top.empty:
            st.info("No hours were flagged as waste in this run.")
        else:
            show(alt.Chart(top).mark_bar(color=C_WASTE).encode(
                x=alt.X("excess_kwh:Q", title="Extra energy used (kWh)"),
                y=alt.Y("label:N", sort="-x", title=None, axis=alt.Axis(labelLimit=240)),
                tooltip=[alt.Tooltip("label:N", title="Building"),
                         alt.Tooltip("excess_kwh:Q", title="Extra kWh", format=",.0f"),
                         alt.Tooltip("anomalies:Q", title="Flagged hours")]).properties(height=300))
            st.caption("Extra energy = actual minus forecast, added up over the flagged hours.")
    with right:
        st.subheader("When do the alerts happen?")
        if above.empty:
            st.info("No hours were flagged as waste in this run.")
        else:
            by_hour = (above.groupby(above["timestamp"].dt.hour).size()
                            .reindex(range(24), fill_value=0).rename_axis("hour")
                            .reset_index(name="alerts"))
            show(alt.Chart(by_hour).mark_bar(color=C_WASTE).encode(
                x=alt.X("hour:O", title="Hour of day", axis=alt.Axis(labelAngle=0, labelOverlap=True)),
                y=alt.Y("alerts:Q", title="Flagged hours"),
                tooltip=[alt.Tooltip("hour:O", title="Hour"),
                         alt.Tooltip("alerts:Q", title="Flagged hours")]).properties(height=300))
            st.caption("Alerts bunched outside working hours often point to equipment left running.")

# ---------------------------------------------------------------- building explorer
with tab_bld:
    use_of = {(int(b), int(m)): u for b, m, u in
              pred.drop_duplicates(["building_id", "meter"])[["building_id", "meter", "primary_use"]]
                  .itertuples(index=False)}
    options = {f"Building {int(b)}, {use_of.get((int(b), int(m)), 'unknown use')}, {meter_name(m)}": (int(b), int(m))
               for b, m in zip(summary["building_id"], summary["meter"])}
    pick, win = st.columns([3, 2])
    choice = pick.selectbox("Building (most wasted energy first)", list(options))
    windows = {"Last 7 days": 7, "Last 14 days": 14, "Last 30 days": 30, "Whole test period": None}
    win_label = win.radio("Time window", list(windows), index=1, horizontal=True)
    b, mt = options[choice]

    sel = pred[(pred["building_id"] == b) & (pred["meter"] == mt)].sort_values("timestamp")
    flagged = sel[sel["is_anomaly"] & (sel["direction"] == "above expected")]
    days = windows[win_label]
    if days:
        start = sel["timestamp"].max() - pd.Timedelta(days=days)
        sel, flagged = sel[sel["timestamp"] > start], flagged[flagged["timestamp"] > start]

    row = summary[(summary["building_id"] == b) & (summary["meter"] == mt)].iloc[0]
    err_txt = "n/a"
    if data["per_building"] is not None:
        r = data["per_building"]
        r = r[(r["building_id"] == b) & (r["meter"] == mt)]
        if len(r) and pd.notna(r["model_NMAE_%"].iloc[0]):
            err_txt = f"±{r['model_NMAE_%'].iloc[0]:.0f}%"
    s1, s2, s3 = st.columns(3)
    s1.markdown(kpi("Energy used in test period", fmt_energy(row["total_kwh"]), "Whole test period.", "small"),
                unsafe_allow_html=True)
    s2.markdown(kpi("Forecast accuracy for this building", err_txt,
                    "Typical hourly error relative to its average use.", "small"), unsafe_allow_html=True)
    s3.markdown(kpi("Extra energy in flagged hours", fmt_energy(row["excess_kwh"]),
                    "Actual minus forecast, over hours flagged as waste.", "waste small"),
                unsafe_allow_html=True)

    long = (sel.rename(columns={"actual": "Actual use", "predicted": "Forecast"})
               .melt(id_vars="timestamp", value_vars=["Actual use", "Forecast"],
                     var_name="series", value_name="kWh"))
    layers = series_lines(long, "timestamp", "Energy per hour (kWh)", "%d %b %H:%M").properties(height=360)
    pts = alt.Chart(flagged.assign(series="Flagged as waste", kWh=flagged["actual"])).mark_point(
        filled=True, size=80).encode(
        x="timestamp:T", y="kWh:Q",
        color=alt.Color("series:N", scale=SERIES_SCALE, legend=alt.Legend(title=None, orient="top")),
        tooltip=[alt.Tooltip("timestamp:T", title="Time", format="%d %b %H:%M"),
                 alt.Tooltip("actual:Q", title="Actual kWh", format=",.1f"),
                 alt.Tooltip("predicted:Q", title="Forecast kWh", format=",.1f")])
    show((layers + pts).interactive(bind_y=False))
    st.caption("Solid line: what the building actually used. Dashed line: what the model expected. "
               "Red dots: hours well above expectation. Scroll to zoom, drag to pan.")

# ---------------------------------------------------------------- peaks
with tab_peak:
    peaks = data["peaks"]
    if "site_id" in peaks.columns:          # peaks are per site (sites are in different time zones)
        site = st.selectbox("Site", sorted(peaks["site_id"].unique()), format_func=lambda s: f"Site {s}")
        peaks = peaks[peaks["site_id"] == site]
    peaks = peaks.reset_index(drop=True)
    nz = peaks[peaks["actual"] > 0]
    busiest = peaks.loc[peaks["actual"].idxmax()]
    peak_err = 100 * ((nz["actual"] - nz["predicted"]).abs() / nz["actual"]).mean() if len(nz) else float("nan")
    p1, p2, p3 = st.columns(3)
    p1.markdown(kpi("Usual peak time", f"{int(peaks['peak_hour'].mode().iloc[0])}:00",
                    "The hour of the day when this site most often uses the most energy.", "small"),
                unsafe_allow_html=True)
    p2.markdown(kpi("Busiest hour in the period", fmt_energy(busiest["actual"]),
                    f"on {busiest['peak_time']:%d %b %Y at %H:%M}.", "small"), unsafe_allow_html=True)
    p3.markdown(kpi("Peak forecast accuracy", f"±{peak_err:.0f}%",
                    "How far off the forecast is on each day's busiest hour.", "small"),
                unsafe_allow_html=True)

    left, right = st.columns([3, 2])
    with left:
        st.subheader("Daily peak: actual vs forecast")
        pl = (peaks.rename(columns={"actual": "Actual use", "predicted": "Forecast"})
                   .melt(id_vars="date", value_vars=["Actual use", "Forecast"],
                         var_name="series", value_name="kWh"))
        show(series_lines(pl, "date", "Busiest hour of the day (kWh)", "%d %b %Y").properties(height=320))
        st.caption("A day's peak is the single hour with the highest combined use across the site's buildings.")
    with right:
        st.subheader("What time of day do peaks happen?")
        hist = (peaks["peak_hour"].value_counts().reindex(range(24), fill_value=0)
                     .rename_axis("hour").reset_index(name="days"))
        show(alt.Chart(hist).mark_bar(color=C_ACTUAL).encode(
            x=alt.X("hour:O", title="Hour of day", axis=alt.Axis(labelAngle=0, labelOverlap=True)),
            y=alt.Y("days:Q", title="Number of days"),
            tooltip=[alt.Tooltip("hour:O", title="Hour"), alt.Tooltip("days:Q", title="Days with peak")]
        ).properties(height=320))
        st.caption("Knowing when peaks happen shows when moving load would help most.")

# ---------------------------------------------------------------- optimization
with tab_opt:
    opt = load_opt(str(run_dir))
    if opt is None:
        st.info("No optimization results in this run yet. Run the pipeline again to create them:")
        st.code("python run_pipeline.py --data-dir data --both", language="bash")
    else:
        o, cfg = opt["summary"], opt["summary"]["settings"]
        pl, re_ = o["planned"], o["realized"]
        st.markdown(
            f'<p class="lede">What if part of each building\'s load moved out of the expensive hours? '
            f'For every building and day, a solver takes the forecast and a time-of-use tariff and finds the '
            f'cheapest way to shift up to <b>{cfg["flex"] * 100:.0f}%</b> of each hour\'s load. '
            f'<b>These savings are simulated</b>: the data has no controllable equipment, tariffs or solar '
            f'readings, so they depend on the assumptions listed at the bottom.</p>', unsafe_allow_html=True)
        if o["n_days_infeasible"]:
            st.warning(f"{o['n_days_infeasible']} days could not be optimized (constraints impossible) "
                       "and kept their original schedule.")

        k1, k2, k3, k4 = st.columns(4)
        k1.markdown(kpi("Electricity bill saving", f"{re_['saving_%']:.1f}%",
                        f"{fmt_money(re_['cost_before'] - re_['cost_after'])} less over {o['n_days']:,} "
                        f"building-days, tested against what buildings really used. "
                        f"On the forecast alone it looked like {pl['saving_%']:.1f}%."), unsafe_allow_html=True)
        k2.markdown(kpi("Daily peak draw cut", f"{o['peak_reduction_%']:.1f}%",
                        "Lower highest hourly draw from the grid each day, which cuts the demand charge."),
                    unsafe_allow_html=True)
        k3.markdown(kpi("Load moved", f"{o['shifted_share_%']:.1f}%",
                        "of all energy was shifted to a cheaper hour. Total energy used stays the same."),
                    unsafe_allow_html=True)
        k4.markdown(kpi("Days it paid off", f"{100 - re_['days_worse_than_baseline_%']:.0f}%",
                        "The rest cost slightly more because real use differed from the forecast."),
                    unsafe_allow_html=True)

        st.subheader("One building, one day")
        daily, sched = opt["daily"], opt["schedule"]
        pairs = daily[["building_id", "meter"]].drop_duplicates().sort_values(["building_id", "meter"])
        pair_list = [(int(b), int(m)) for b, m in zip(pairs["building_id"], pairs["meter"])]
        cb, cd = st.columns(2)
        ob, om = cb.selectbox("Building", pair_list, format_func=lambda p: f"Building {p[0]} ({meter_name(p[1])})")
        dd = (daily[(daily["building_id"] == ob) & (daily["meter"] == om)]
              .assign(saving=lambda d: d["plan_cost_before"] - d["plan_cost_after"])
              .sort_values("date").reset_index(drop=True))
        day_pick = cd.selectbox("Day (starts at the biggest planned saving)", list(dd["date"]),
                                index=int(dd["saving"].idxmax()), format_func=lambda d: f"{d:%a %d %b %Y}")
        drow = dd[dd["date"] == day_pick].iloc[0]
        day = (sched[(sched["building_id"] == ob) & (sched["meter"] == om)
                     & (sched["timestamp"].dt.normalize() == day_pick)]
               .sort_values("timestamp").assign(hour=lambda d: d["timestamp"].dt.hour))

        d1, d2, d3 = st.columns(3)
        d1.markdown(kpi("Bill without optimization", fmt_money(drow["plan_cost_before"]),
                        "Planned on the forecast.", "small"), unsafe_allow_html=True)
        d2.markdown(kpi("Bill with optimization", fmt_money(drow["plan_cost_after"]),
                        f"{fmt_money(drow['saving'])} less.", "small"), unsafe_allow_html=True)
        d3.markdown(kpi("Highest hourly grid draw",
                        f"{day['grid_after'].max():,.0f} kWh", f"down from {day['grid_before'].max():,.0f} kWh.",
                        "small"), unsafe_allow_html=True)

        long = (day.rename(columns={"grid_before": "Original schedule", "grid_after": "Optimized schedule"})
                   .melt(id_vars="hour", value_vars=["Original schedule", "Optimized schedule"],
                         var_name="series", value_name="kWh"))
        hour_axis = alt.Axis(labelAngle=0)
        load = alt.Chart(long).mark_line(point=True).encode(
            x=alt.X("hour:O", title=None, axis=hour_axis),
            y=alt.Y("kWh:Q", title="Drawn from the grid (kWh per hour)"),
            color=alt.Color("series:N", scale=OPT_SCALE, legend=alt.Legend(title=None, orient="top")),
            tooltip=[alt.Tooltip("hour:O", title="Hour"), alt.Tooltip("series:N", title="Schedule"),
                     alt.Tooltip("kWh:Q", format=",.1f")]).properties(height=280)
        pmin = float(day["price"].min())
        price = alt.Chart(day).mark_bar().encode(
            x=alt.X("hour:O", title="Hour of day", axis=hour_axis),
            y=alt.Y("price:Q", title="$/kWh"),
            color=alt.condition(alt.datum.price > pmin, alt.value(C_WASTE), alt.value("#8A94A6")),
            tooltip=[alt.Tooltip("hour:O", title="Hour"), alt.Tooltip("price:Q", title="$/kWh", format=".2f")]
        ).properties(height=70)
        show(alt.vconcat(load, price))
        st.caption("Top: electricity drawn from the grid, as planned on the forecast. Bottom: the price in each "
                   "hour, with expensive hours in red. The optimizer moves load out of the red hours, "
                   "within the flexibility limit.")

        if opt["scenarios"] is not None:
            st.subheader("How much do the assumptions matter?")
            sc = opt["scenarios"]
            sl = sc.melt(id_vars="scenario", value_vars=["planned_saving_%", "realized_saving_%"],
                         var_name="kind", value_name="saving")
            sl["kind"] = sl["kind"].map({"planned_saving_%": "Planned (on forecast)",
                                         "realized_saving_%": "Realized (on actual use)"})
            show(alt.Chart(sl).mark_bar().encode(
                y=alt.Y("scenario:N", sort=list(sc["scenario"]), title=None, axis=alt.Axis(labelLimit=260)),
                yOffset=alt.YOffset("kind:N"),
                x=alt.X("saving:Q", title="Electricity bill saving (%)"),
                color=alt.Color("kind:N", scale=SCEN_SCALE, legend=alt.Legend(title=None, orient="top")),
                tooltip=[alt.Tooltip("scenario:N", title="Scenario"), alt.Tooltip("kind:N", title="Measured"),
                         alt.Tooltip("saving:Q", title="Saving %", format=".1f")]).properties(height=380))
            st.caption(f"The same {int(sc['n_days'].iloc[0]):,} randomly sampled building-days under different "
                       "assumptions. With 0% flexibility and no battery nothing can change, so the saving is 0 "
                       "(a sanity check). The result depends heavily on the assumptions, so quote a range, "
                       "not a single number.")

        with st.expander("Assumptions behind these numbers"):
            tf = o["tariff"]
            solar_txt = ("none" if cfg["solar_share"] == 0 else
                         f"assumed clear-sky curve peaking at {cfg['solar_share']:g}x the building's mean load")
            batt_txt = ("none" if cfg["battery_hours"] == 0 else
                        f"{cfg['battery_hours']:g} hours of mean load, {cfg['battery_eff'] * 100:.0f}% efficient each way")
            st.markdown(
                f"- **Tariff (assumed):** ${tf['offpeak']:.2f}/kWh normally, ${tf['peak']:.2f}/kWh from "
                f"{tf['peak_hours'][0]}:00 to {tf['peak_hours'][1]}:00 on weekdays, plus a demand charge of "
                f"${cfg['demand_charge']:.2f} per kW of each day's highest grid draw.\n"
                f"- **Flexibility:** each hour's load may rise or fall by up to {cfg['flex'] * 100:.0f}% of the "
                f"forecast; the day's total energy stays the same.\n"
                f"- **Solar:** {solar_txt}.\n"
                f"- **Battery:** {batt_txt}.\n"
                "- **Method:** one linear program per building per day. The plan is made on the forecast, "
                "then applied to the real readings to get the 'realized' figure.\n"
                "- **Baseline:** the same building with no optimization.")

# ---------------------------------------------------------------- alerts
with tab_alert:
    dirs = {"Above forecast (possible waste)": "above expected",
            "Below forecast": "below expected", "Both": "both"}
    dlabel = st.radio("Show hours that were", list(dirs), horizontal=True)
    d = dirs[dlabel]
    t = an if d == "both" else an[an["direction"] == d]
    if d != "above expected":
        st.info("Hours below forecast are less reliable as findings. They can mean the building was "
                "closed or a meter had a gap, not real savings.")
    st.write(f"**{len(t):,} flagged hours**")
    if t.empty:
        st.success("Nothing flagged for this selection.")
    else:
        t = t.assign(diff=t["actual"] - t["predicted"],
                     times=np.where(t["predicted"] > 0, t["actual"] / t["predicted"].where(t["predicted"] > 0), np.nan))
        t = t.sort_values("diff", ascending=(d == "below expected"), key=(abs if d == "both" else None))
        nice = pd.DataFrame({
            "Building": t["building_id"], "Meter": t["meter"].map(meter_name), "Time": t["timestamp"],
            "Actual use (kWh)": t["actual"], "Forecast (kWh)": t["predicted"],
            "Difference (kWh)": t["diff"], "Times the forecast": t["times"]})
        grid(nice.head(300), column_config={
            "Building": st.column_config.NumberColumn(format="%d"),
            "Time": st.column_config.DatetimeColumn(format="DD MMM YYYY, HH:mm"),
            "Actual use (kWh)": st.column_config.NumberColumn(format="%.1f"),
            "Forecast (kWh)": st.column_config.NumberColumn(format="%.1f"),
            "Difference (kWh)": st.column_config.NumberColumn(format="%+.1f"),
            "Times the forecast": st.column_config.NumberColumn(format="%.1fx")})
        st.caption("Showing the 300 largest differences. Download for the full list.")
        st.download_button("Download all flagged hours (CSV)", nice.to_csv(index=False).encode(),
                           file_name="flagged_hours.csv", mime="text/csv")

    st.subheader("Buildings ranked by wasted energy")
    rank = pd.DataFrame({
        "Building": summary["building_id"], "Meter": summary["meter"].map(meter_name),
        "Total use (kWh)": summary["total_kwh"], "Flagged hours": summary["anomalies"],
        "Share of hours flagged (%)": summary["anomaly_rate_%"],
        "Extra energy (kWh)": summary["excess_kwh"], "Extra share of use (%)": summary["excess_share_%"]})
    grid(rank, column_config={
        "Building": st.column_config.NumberColumn(format="%d"),
        "Total use (kWh)": st.column_config.NumberColumn(format="%.0f"),
        "Share of hours flagged (%)": st.column_config.NumberColumn(format="%.2f"),
        "Extra energy (kWh)": st.column_config.NumberColumn(format="%.0f"),
        "Extra share of use (%)": st.column_config.NumberColumn(format="%.2f")})
    st.caption("Ranked by extra energy rather than flag count, because a few large events "
               "matter more than many small ones.")

# ---------------------------------------------------------------- model details
with tab_model:
    st.subheader("How the model compares with simple baselines")
    labels = {"model": "Gradient boosting model", "baseline_profile": "Typical weekly pattern (baseline)",
              "baseline_naive_168h": "Same hour last week (baseline)"}
    rows = [{"Method": lab, "MAE (kWh)": metrics[k]["MAE"], "RMSE (kWh)": metrics[k]["RMSE"],
             "RMSLE": metrics[k]["RMSLE"], "R²": metrics[k]["R2"]}
            for k, lab in labels.items() if k in metrics]
    grid(pd.DataFrame(rows), column_config={
        "MAE (kWh)": st.column_config.NumberColumn(format="%.2f"),
        "RMSE (kWh)": st.column_config.NumberColumn(format="%.2f"),
        "RMSLE": st.column_config.NumberColumn(format="%.3f"),
        "R²": st.column_config.NumberColumn(format="%.3f")})
    st.caption(f"Scored on {metrics['n_eval']:,} building-hours from the test period. "
               "For MAE, RMSE and RMSLE lower is better; for R² closer to 1 is better. "
               "Large buildings dominate kWh errors, so the per-building figures below are fairer.")
    if pb:
        st.markdown(
            f"**Per building ({pb['n_buildings']} buildings):** typical error "
            f"{pb['model']['median_NMAE_%']:.1f}% of average use (NMAE), "
            f"CV(RMSE) {pb['model']['median_CVRMSE_%']:.1f}%, and the model beats the best baseline in "
            f"{pb['share_buildings_model_beats_best_baseline_%']:.0f}% of buildings.")

    if data["importance"] is not None:
        st.subheader("What the forecast relies on")
        imp = data["importance"].copy()
        imp["Input"] = imp["feature"].map(FEATURE_LABELS).fillna(imp["feature"])
        imp = imp.groupby("Input", as_index=False)["importance"].sum().nlargest(10, "importance")
        show(alt.Chart(imp).mark_bar(color=C_FORECAST).encode(
            x=alt.X("importance:Q", title="Importance"),
            y=alt.Y("Input:N", sort="-x", title=None, axis=alt.Axis(labelLimit=260)),
            tooltip=[alt.Tooltip("Input:N"), alt.Tooltip("importance:Q", format=".4f")]).properties(height=300))
        st.caption("Importance is how much the forecast gets worse when that input is scrambled.")

    st.subheader("Limitations")
    st.markdown(
        "- The model is given the weather that actually happened, not a weather forecast, so real "
        "day-ahead accuracy would be somewhat lower.\n"
        "- Waste alerts are statistical flags, not confirmed faults. Check a flagged building before acting.\n"
        "- The test period covers only the end of the year, from one random sample of buildings.")
