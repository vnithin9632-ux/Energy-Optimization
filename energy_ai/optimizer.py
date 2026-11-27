"""Module 6 - day-ahead optimization (SIMULATED savings).

For every building and day, take the 24 hourly *forecasts*, a time-of-use tariff and a
few assumptions, and solve one small linear program that decides:
  * how much of each hour's load to move to another hour (load shifting),
  * optionally when to charge / discharge a battery,
  * optionally how an assumed rooftop PV profile offsets the load.
The objective is the day's electricity bill: energy cost + demand charge on the peak.

Baseline = the same building with no optimization (PV, if any, is installed either way;
the battery sits idle). Savings are therefore the value of *controlling* flexible load
and storage.

Plans are made on the forecast and then priced against the ACTUAL load (the planned
shift is applied to the actual reading), so the "realized" saving includes the cost of
forecast error. Planned savings are optimistic; realized savings are the honest number.

Failure behaviour: invalid inputs raise OptimizationError; an infeasible day (e.g. an
impossible peak cap) is reported with status "infeasible" and keeps its original schedule.
"""
import json
import logging
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from scipy.optimize import linprog

import config

log = logging.getLogger(__name__)

HOURS = 24
SHIFT_PENALTY = 1e-3          # $/kWh: tie-breaker so the plan moves as little load as needed


class OptimizationError(ValueError):
    """Invalid input. (An infeasible schedule is a normal result, not an exception.)"""


@dataclass(frozen=True)
class Settings:
    flex: float = config.FLEX_SHARE
    solar_share: float = config.SOLAR_SHARE
    battery_hours: float = config.BATTERY_HOURS
    battery_power_frac: float = config.BATTERY_POWER_FRAC
    battery_eff: float = config.BATTERY_EFFICIENCY
    demand_charge: float = config.DEMAND_CHARGE_PER_KW_DAY
    peak_cap_kw: Optional[float] = None       # optional hard limit on grid draw

    def __post_init__(self):
        if not 0 <= self.flex <= 1:
            raise OptimizationError("flex must be between 0 and 1")
        if self.solar_share < 0 or self.battery_hours < 0 or self.demand_charge < 0:
            raise OptimizationError("solar_share, battery_hours and demand_charge must be >= 0")
        if not 0 < self.battery_eff <= 1 or not 0 < self.battery_power_frac <= 1:
            raise OptimizationError("battery_eff and battery_power_frac must be in (0, 1]")
        if self.peak_cap_kw is not None and self.peak_cap_kw < 0:
            raise OptimizationError("peak_cap_kw must be >= 0")


# ---------------------------------------------------------------- assumptions
def tariff_prices(timestamps, offpeak=config.TARIFF_OFFPEAK, peak=config.TARIFF_PEAK,
                  peak_start=config.TARIFF_PEAK_START, peak_end=config.TARIFF_PEAK_END,
                  weekend_peak=config.TARIFF_WEEKEND_PEAK):
    """Time-of-use price ($/kWh) for each timestamp."""
    ts = pd.DatetimeIndex(timestamps)
    in_peak = (ts.hour >= peak_start) & (ts.hour < peak_end)
    if not weekend_peak:
        in_peak = in_peak & (ts.dayofweek < 5)
    return np.where(in_peak, peak, offpeak).astype(float)


def solar_profile(hours, peak_kw):
    """Clear-sky bell curve: zero before 06:00 and after 18:00, `peak_kw` at noon."""
    h = np.asarray(hours, dtype=float)
    return peak_kw * np.clip(np.sin(np.pi * (h - 6) / 12), 0, None)


def schedule_cost(load, solar, prices, demand_charge, charge=None, discharge=None):
    """Bill for a day: grid draw is load - solar (+ battery charging - discharging), never
    negative (no export credit), priced hourly plus a charge on the day's highest draw."""
    net = np.asarray(load, dtype=float) - np.asarray(solar, dtype=float)
    if charge is not None:
        net = net + np.asarray(charge) - np.asarray(discharge)
    grid = np.clip(net, 0, None)
    return float(np.asarray(prices) @ grid + demand_charge * grid.max()), grid


# ---------------------------------------------------------------- one day
def solve_day(forecast, prices, settings=None):
    """Solve the day-ahead LP. Returns a dict with status "optimal" (plus the schedule),
    "infeasible" or "failed"."""
    s = settings or Settings()
    f = np.asarray(forecast, dtype=float)
    p = np.asarray(prices, dtype=float)
    T = HOURS
    if len(f) != T or len(p) != T:
        raise OptimizationError("solve_day needs 24 hourly forecast values and 24 prices")
    if not (np.isfinite(f).all() and np.isfinite(p).all()) or (f < 0).any():
        raise OptimizationError("forecast and prices must be finite, and forecast non-negative")

    mean_load = float(f.mean())
    solar = solar_profile(np.arange(T), s.solar_share * mean_load)
    cap = s.battery_hours * mean_load
    pmax = cap * s.battery_power_frac
    s0 = 0.5 * cap                                   # battery starts half full, must end >= that

    # variable blocks: x load | g grid | c charge | d discharge | s state of charge | dp, dm shift | P peak
    X, G, C, D, S, DP, DM = (k * T for k in range(7))
    P = 7 * T
    n = P + 1

    cost = np.zeros(n)
    cost[G:G + T] = p
    cost[P] = s.demand_charge
    cost[DP:DP + T] = SHIFT_PENALTY
    cost[DM:DM + T] = SHIFT_PENALTY

    lb, ub = np.zeros(n), np.full(n, np.inf)
    lb[X:X + T], ub[X:X + T] = (1 - s.flex) * f, (1 + s.flex) * f
    ub[C:C + T], ub[D:D + T], ub[S:S + T] = pmax, pmax, cap
    if s.peak_cap_kw is not None:
        ub[P] = s.peak_cap_kw
    bounds = [(l, None if np.isinf(u) else u) for l, u in zip(lb, ub)]

    A_eq, b_eq = np.zeros((1 + 2 * T, n)), np.zeros(1 + 2 * T)
    A_eq[0, X:X + T], b_eq[0] = 1, f.sum()           # energy is shifted, never deleted
    for t in range(T):
        r = 1 + t                                     # x - f = dp - dm
        A_eq[r, X + t], A_eq[r, DP + t], A_eq[r, DM + t], b_eq[r] = 1, -1, 1, f[t]
        r = 1 + T + t                                 # battery state of charge
        A_eq[r, S + t] = 1
        if t > 0:
            A_eq[r, S + t - 1] = -1
        else:
            b_eq[r] = s0
        A_eq[r, C + t], A_eq[r, D + t] = -s.battery_eff, 1 / s.battery_eff

    A_ub, b_ub = np.zeros((2 * T + 1, n)), np.zeros(2 * T + 1)
    for t in range(T):
        A_ub[t, X + t], A_ub[t, G + t], A_ub[t, C + t], A_ub[t, D + t] = 1, -1, 1, -1
        b_ub[t] = solar[t]                            # grid >= load - solar + charge - discharge
        A_ub[T + t, G + t], A_ub[T + t, P] = 1, -1    # grid <= peak
    A_ub[2 * T, S + T - 1], b_ub[2 * T] = -1, -s0     # end the day with at least the starting charge

    res = linprog(cost, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if res.status != 0:
        return {"status": "infeasible" if res.status == 2 else "failed", "message": res.message}
    z = res.x
    return {"status": "optimal", "message": "", "x": z[X:X + T], "charge": z[C:C + T],
            "discharge": z[D:D + T], "soc": z[S:S + T], "solar": solar, "capacity": cap}


def optimize_day(forecast, actual, prices, settings=None):
    """Plan on the forecast, then price the plan against the actual load."""
    s = settings or Settings()
    f, a, p = (np.asarray(v, dtype=float) for v in (forecast, actual, prices))
    sol = solve_day(f, p, s)
    solar = sol.get("solar", solar_profile(np.arange(HOURS), s.solar_share * float(f.mean())))
    if sol["status"] != "optimal":                    # report it, keep the original schedule
        x, c, d = f.copy(), np.zeros(HOURS), np.zeros(HOURS)
    else:
        x, c, d = sol["x"], sol["charge"], sol["discharge"]

    plan_before, grid_before = schedule_cost(f, solar, p, s.demand_charge)
    plan_after, grid_after = schedule_cost(x, solar, p, s.demand_charge, c, d)
    real_load = np.clip(a + (x - f), 0, None)         # apply the planned shift to what really happened
    real_before, real_grid_before = schedule_cost(a, solar, p, s.demand_charge)
    real_after, real_grid_after = schedule_cost(real_load, solar, p, s.demand_charge, c, d)
    return {"status": sol["status"], "message": sol["message"], "x": x, "charge": c, "discharge": d,
            "solar": solar, "grid_before": grid_before, "grid_after": grid_after,
            "plan_cost_before": plan_before, "plan_cost_after": plan_after,
            "real_cost_before": real_before, "real_cost_after": real_after,
            "peak_before_kw": float(real_grid_before.max()), "peak_after_kw": float(real_grid_after.max()),
            "shifted_kwh": float(np.abs(x - f).sum() / 2)}


# ---------------------------------------------------------------- many days
def collect_days(predictions):
    """Complete building-days (24 distinct hours, no gaps) from the forecast table."""
    df = predictions[["building_id", "meter", "timestamp", "actual", "predicted"]].copy()
    df["date"] = df["timestamp"].dt.normalize()
    df["hour"] = df["timestamp"].dt.hour
    days, skipped = [], 0
    for (b, m, date), g in df.groupby(["building_id", "meter", "date"], sort=True):
        if (len(g) != HOURS or g["hour"].nunique() != HOURS
                or g[["actual", "predicted"]].isna().any().any()):
            skipped += 1
            continue
        g = g.sort_values("hour")
        days.append({"building_id": int(b), "meter": int(m), "date": date,
                     "timestamps": g["timestamp"].to_numpy(),
                     "forecast": g["predicted"].clip(lower=0).to_numpy(dtype=float),
                     "actual": g["actual"].clip(lower=0).to_numpy(dtype=float),
                     "prices": tariff_prices(g["timestamp"])})
    return days, skipped


def evaluate_days(days, settings, keep_schedule=False):
    rows, sched = [], {k: [] for k in ("building_id", "meter", "timestamp", "forecast_kwh", "optimized_kwh",
                                       "price", "solar_kwh", "battery_charge", "battery_discharge",
                                       "grid_before", "grid_after")}
    for d in days:
        r = optimize_day(d["forecast"], d["actual"], d["prices"], settings)
        rows.append({"building_id": d["building_id"], "meter": d["meter"], "date": d["date"],
                     "status": r["status"], **{k: r[k] for k in (
                         "plan_cost_before", "plan_cost_after", "real_cost_before", "real_cost_after",
                         "peak_before_kw", "peak_after_kw", "shifted_kwh")},
                     "forecast_kwh": float(d["forecast"].sum())})
        if keep_schedule:
            sched["building_id"].append(np.full(HOURS, d["building_id"]))
            sched["meter"].append(np.full(HOURS, d["meter"]))
            sched["timestamp"].append(d["timestamps"])
            for k, v in (("forecast_kwh", d["forecast"]), ("optimized_kwh", r["x"]), ("price", d["prices"]),
                         ("solar_kwh", r["solar"]), ("battery_charge", r["charge"]),
                         ("battery_discharge", r["discharge"]), ("grid_before", r["grid_before"]),
                         ("grid_after", r["grid_after"])):
                sched[k].append(v)
    daily = pd.DataFrame(rows)
    schedule = pd.DataFrame({k: np.concatenate(v) for k, v in sched.items()}) if keep_schedule and rows else None
    return daily, schedule


def _pct(before, after):
    return float(100 * (before - after) / before) if before > 0 else 0.0


def summarize(daily, settings, skipped=0):
    if daily.empty:
        return {"settings": asdict(settings), "n_days": 0, "n_days_skipped_incomplete": int(skipped)}
    day_real = 100 * (daily["real_cost_before"] - daily["real_cost_after"]) / daily["real_cost_before"].where(
        daily["real_cost_before"] > 0)
    return {
        "settings": asdict(settings),
        "tariff": {"offpeak": config.TARIFF_OFFPEAK, "peak": config.TARIFF_PEAK,
                   "peak_hours": [config.TARIFF_PEAK_START, config.TARIFF_PEAK_END],
                   "weekend_peak": config.TARIFF_WEEKEND_PEAK},
        "n_days": int(len(daily)),
        "n_days_skipped_incomplete": int(skipped),
        "n_days_infeasible": int((daily["status"] != "optimal").sum()),
        "planned": {"cost_before": float(daily["plan_cost_before"].sum()),
                    "cost_after": float(daily["plan_cost_after"].sum()),
                    "saving_%": _pct(daily["plan_cost_before"].sum(), daily["plan_cost_after"].sum())},
        "realized": {"cost_before": float(daily["real_cost_before"].sum()),
                     "cost_after": float(daily["real_cost_after"].sum()),
                     "saving_%": _pct(daily["real_cost_before"].sum(), daily["real_cost_after"].sum()),
                     "median_daily_saving_%": float(day_real.median()),
                     "days_worse_than_baseline_%": float(100 * (daily["real_cost_after"] >
                                                                daily["real_cost_before"] + 1e-9).mean())},
        "peak_reduction_%": _pct(daily["peak_before_kw"].sum(), daily["peak_after_kw"].sum()),
        "shifted_share_%": float(100 * daily["shifted_kwh"].sum() / max(daily["forecast_kwh"].sum(), 1e-9)),
    }


def default_scenarios(base):
    sc = [(f"Load shifting, {int(fl * 100)}% flexible", replace(base, flex=fl, solar_share=0, battery_hours=0))
          for fl in (0.0, 0.1, 0.2, 0.3)]
    sc += [("Battery only (2 h)", replace(base, flex=0, solar_share=0, battery_hours=2)),
           ("Shifting + solar", replace(base, solar_share=1.0, battery_hours=0)),
           ("Shifting + battery (2 h)", replace(base, solar_share=0, battery_hours=2)),
           ("Shifting + solar + battery", replace(base, solar_share=1.0, battery_hours=2))]
    return sc


def run_scenarios(days, base, n_days=config.OPT_SCENARIO_DAYS, seed=config.RANDOM_SEED):
    """Same sampled days under several assumption sets: how sensitive are the savings?"""
    if len(days) > n_days:
        pick = np.random.default_rng(seed).choice(len(days), n_days, replace=False)
        days = [days[i] for i in sorted(pick)]
    rows = []
    for name, s in default_scenarios(base):
        daily, _ = evaluate_days(days, s)
        sm = summarize(daily, s)
        rows.append({"scenario": name, "flex": s.flex, "solar_share": s.solar_share,
                     "battery_hours": s.battery_hours, "n_days": sm["n_days"],
                     "planned_saving_%": sm["planned"]["saving_%"],
                     "realized_saving_%": sm["realized"]["saving_%"],
                     "peak_reduction_%": sm["peak_reduction_%"]})
    return pd.DataFrame(rows)


def run_optimization(predictions, out_dir=config.OUT_DIR, settings=None, scenarios=True):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    settings = settings or Settings()
    if predictions.empty:
        log.warning("No predictions to optimize.")
        return {}, pd.DataFrame(), pd.DataFrame()
    days, skipped = collect_days(predictions)
    if not days:
        raise OptimizationError("No complete 24-hour building-days in the predictions to optimize.")
    daily, schedule = evaluate_days(days, settings, keep_schedule=True)
    summary = summarize(daily, settings, skipped)

    daily.to_csv(out_dir / "optimization_daily.csv", index=False)
    schedule.to_parquet(out_dir / "optimization_schedule.parquet", index=False)
    if scenarios:
        run_scenarios(days, settings).to_csv(out_dir / "optimization_scenarios.csv", index=False)
    (out_dir / "optimization_summary.json").write_text(json.dumps(summary, indent=2))
    log.info("Optimization: %d building-days | planned saving %.1f%% | realized saving %.1f%% | "
             "peak -%.1f%% | %d infeasible", summary["n_days"], summary["planned"]["saving_%"],
             summary["realized"]["saving_%"], summary["peak_reduction_%"], summary["n_days_infeasible"])
    return summary, daily, schedule
