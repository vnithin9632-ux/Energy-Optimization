import argparse
import json
import logging
import time
from pathlib import Path

import analytics
import config
import features
import forecast
import ingest
import preprocess


def _print_result(title, metrics):
    m, base = metrics["model"], metrics["baseline_profile"]
    pb = metrics.get("per_building", {})
    print(f"\n---- {title} " + "-" * max(4, 60 - len(title)))
    print(f"Model    MAE {m['MAE']:.2f}  RMSE {m['RMSE']:.2f}  RMSLE {m['RMSLE']:.3f}  R2 {m['R2']:.3f}")
    print(f"Profile  MAE {base['MAE']:.2f}  RMSE {base['RMSE']:.2f}  RMSLE {base['RMSLE']:.3f}  R2 {base['R2']:.3f}  (hour-of-week profile)")
    if "baseline_naive_168h" in metrics:
        n = metrics["baseline_naive_168h"]
        print(f"Naive    MAE {n['MAE']:.2f}  RMSE {n['RMSE']:.2f}  RMSLE {n['RMSLE']:.3f}  R2 {n['R2']:.3f}  (same hour last week)")
    print(f"MAE improvement vs best baseline: {metrics['mae_improvement_vs_best_baseline_%']:.1f}%")
    if pb:
        print(f"Per building ({pb['n_buildings']} buildings): median CV(RMSE) {pb['model']['median_CVRMSE_%']:.1f}% "
              f"| median NMAE {pb['model']['median_NMAE_%']:.1f}% "
              f"| model beats best baseline in {pb['share_buildings_model_beats_best_baseline_%']:.0f}% of buildings")


def main():
    p = argparse.ArgumentParser(description="Energy analytics pipeline")
    p.add_argument("--data-dir", default=str(config.DATA_DIR))
    p.add_argument("--out-dir", default=str(config.OUT_DIR))
    p.add_argument("--meters", type=int, nargs="+", default=config.METERS,
                   help="0 electricity, 1 chilledwater, 2 steam, 3 hotwater")
    p.add_argument("--sites", type=int, nargs="+", default=config.SITE_IDS)
    p.add_argument("--n-buildings", type=int, default=config.N_BUILDINGS,
                   help="random sample size; 0 = all buildings")
    p.add_argument("--no-lags", action="store_true", help="forecast without lag features")
    p.add_argument("--both", action="store_true",
                   help="run the lag model (<out-dir>) AND the weather/calendar-only model "
                        "(<out-dir>/nolag). Anomalies from the no-lag run are the more "
                        "trustworthy ones (the lag model adapts to persistent anomalies).")
    p.add_argument("--test-fraction", type=float, default=config.TEST_FRACTION)
    a = p.parse_args()
    if a.both and a.no_lags:
        p.error("--both and --no-lags cannot be used together")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s", datefmt="%H:%M:%S")
    log = logging.getLogger("pipeline")
    out_dir = Path(a.out_dir)

    def step(name, fn, *args, **kw):
        t = time.time()
        log.info("== %s", name)
        result = fn(*args, **kw)
        log.info("   done in %.1fs", time.time() - t)
        return result

    # features are built once with lags when both runs are wanted; the no-lag run
    # simply ignores the lag columns
    build_lags = a.both or not a.no_lags
    df = step("1/5 ingest", ingest.load_raw, a.data_dir, a.meters, a.sites,
              a.n_buildings or None)
    df, report = step("2/5 preprocess", preprocess.clean, df)
    preprocess.save_report(report, out_dir)
    df = step("3/5 features", features.build_features, df, build_lags)

    runs = [("lag model" if build_lags else "no-lag model", build_lags, out_dir)]
    if a.both:
        runs.append(("no-lag model", False, out_dir / "nolag"))

    results = {}
    for label, use_lags, run_dir in runs:
        preds, metrics = step(f"4/5 forecast ({label})", forecast.run_forecast, df,
                              use_lags, a.test_fraction, run_dir)
        step(f"5/5 analytics ({label})", analytics.run_analytics, preds, run_dir, use_lags)
        results[label] = (metrics, run_dir)

    print("\n==== RESULTS " + "=" * 52)
    for label, (metrics, run_dir) in results.items():
        _print_result(f"{label} -> {run_dir}", metrics)

    if a.both:
        comparison = {label: {"model": m["model"], "baseline_profile": m["baseline_profile"],
                              "mae_improvement_vs_best_baseline_%": m["mae_improvement_vs_best_baseline_%"],
                              "per_building": m["per_building"]}
                      for label, (m, _) in results.items()}
        (out_dir / "comparison.json").write_text(json.dumps(comparison, indent=2))
        print(f"\nSide-by-side numbers: {out_dir / 'comparison.json'}")

    print(f"Outputs written to: {out_dir}")
    print("Dashboard: streamlit run app.py   (pick the run in the sidebar)")


if __name__ == "__main__":
    main()
