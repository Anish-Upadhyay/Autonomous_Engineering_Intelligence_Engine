

import os
import json
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

warnings.filterwarnings("ignore")


BASE   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA   = os.path.join(BASE, "data", "engineering_metrics.csv")
CHARTS = os.path.join(BASE, "outputs", "charts")
os.makedirs(CHARTS, exist_ok=True)


METRICS = {
    "cycle_time_total":   "Cycle Time (hours)",
    "rework_time_hours":  "Rework Time (hours)",
    "review_time_hours":  "Review Time (hours)",
    "change_failure":     "Change Failure Rate",
}
WINDOW         = 14     
CONFIDENCE_Z   = 1.96
STREAK_THRESH  = 3      


def load_daily(path: str) -> pd.DataFrame:
    """Load CSV and resample to daily aggregates."""
    df = pd.read_csv(path, parse_dates=["merged_at"])
    df = df.dropna(subset=["merged_at"])
    df["date"] = df["merged_at"].dt.normalize()

    agg = (
        df.groupby("date")
          .agg(
              cycle_time_total  = ("cycle_time_total",  "mean"),
              rework_time_hours = ("rework_time_hours", "mean"),
              review_time_hours = ("review_time_hours", "mean"),
              change_failure    = ("change_failure",    "mean"),
              pr_count          = ("pr_id",             "count"),
          )
          .reset_index()
          .sort_values("date")
    )
    return agg


def compute_forecast(series: pd.Series, window: int, z: float):
    """
    Rolling-window forecast with prediction intervals.
    Returns (forecast_mean, lower_95, upper_95).
    """
    roll_mean = series.rolling(window, min_periods=max(3, window // 2)).mean()
    roll_std  = series.rolling(window, min_periods=max(3, window // 2)).std()
    roll_std  = roll_std.fillna(roll_std.median())          
    roll_std  = roll_std.clip(lower=series.std() * 0.1)     

    lower = roll_mean - z * roll_std
    upper = roll_mean + z * roll_std
    return roll_mean, lower, upper


def detect_anomalies(series: pd.Series, lower: pd.Series,
                     upper: pd.Series, streak: int) -> pd.Series:
    """
    Flag dates where actual value is outside [lower, upper] for `streak`
    consecutive points.  Returns a boolean Series.
    """
    breach = (series < lower) | (series > upper)
    
    rolling_breach = breach.rolling(streak, min_periods=streak).sum()
    return rolling_breach >= streak


def surprise_magnitude(series: pd.Series, lower: pd.Series,
                       upper: pd.Series) -> pd.Series:
    """
    Normalised distance outside the prediction band (0 = inside band).
    Used by the policy layer as an anomaly severity score.
    """
    band_half = (upper - lower) / 2
    center    = (upper + lower) / 2
    dist      = (series - center).abs() - band_half
    return (dist / band_half.clip(lower=1e-6)).clip(lower=0)


def plot_metric(dates, actual, forecast, lower, upper, anomaly_mask,
                title, ylabel, filename):
    """Save a forecast chart with highlighted anomalies."""
    fig, ax = plt.subplots(figsize=(14, 4.5))
    ax.fill_between(dates, lower, upper, alpha=0.15, color="#1A56DB",
                    label="95% Prediction Interval")
    ax.plot(dates, forecast, color="#1A56DB", linewidth=1.5,
            linestyle="--", label="Forecast (Rolling Mean)")
    ax.plot(dates, actual, color="#111827", linewidth=1.2,
            alpha=0.85, label="Actual")

    if anomaly_mask.any():
        ax.scatter(dates[anomaly_mask], actual[anomaly_mask],
                   color="#EF4444", zorder=5, s=40, label="Anomaly")

    ax.set_title(title, fontsize=13, fontweight="bold", pad=10)
    ax.set_xlabel("Date", fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    plt.xticks(rotation=30, ha="right")
    ax.legend(fontsize=9)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.close()


def run() -> dict:
    print("=" * 65)
    print("  PHASE 1 — Forecasting Normal Engineering Behavior")
    print("=" * 65)

    daily = load_daily(DATA)
    print(f"\n  Dataset loaded   : {len(daily)} daily buckets")
    print(f"  Date range       : {daily['date'].min().date()} → {daily['date'].max().date()}")
    print(f"  Rolling window   : {WINDOW} days")
    print(f"  Confidence level : 95% (z = {CONFIDENCE_Z})")
    print(f"  Anomaly streak   : {STREAK_THRESH} consecutive breaches\n")

    results = {}

    for metric, label in METRICS.items():
        series = daily[metric]
        dates  = daily["date"]

        forecast, lower, upper = compute_forecast(series, WINDOW, CONFIDENCE_Z)
        anomalies = detect_anomalies(series, lower, upper, STREAK_THRESH)
        surprise  = surprise_magnitude(series, lower, upper)

        anom_dates = dates[anomalies].dt.date.tolist()
        anom_count = int(anomalies.sum())
        max_surp   = float(surprise.max())
        latest_val = float(series.iloc[-1])
        latest_fc  = float(forecast.iloc[-1])
        latest_lo  = float(lower.iloc[-1])
        latest_hi  = float(upper.iloc[-1])
        in_band    = latest_lo <= latest_val <= latest_hi

        
        if not in_band:
            magnitude = surprise.iloc[-1]
            if magnitude > 0.5:
                status = "HIGH"
            elif magnitude > 0.2:
                status = "MEDIUM"
            else:
                status = "LOW"
        else:
            status = "NORMAL"

        chart_path = os.path.join(
            CHARTS, f"phase1_{metric}.png"
        )
        plot_metric(
            dates, series, forecast, lower, upper, anomalies,
            title=f"Phase 1 – {label} Forecast & Anomalies",
            ylabel=label,
            filename=chart_path,
        )

        results[metric] = {
            "label":          label,
            "anomaly_count":  anom_count,
            "anomaly_dates":  [str(d) for d in anom_dates[-5:]],  
            "max_surprise":   round(max_surp, 3),
            "latest_actual":  round(latest_val, 3),
            "latest_forecast": round(latest_fc, 3),
            "latest_lower":   round(latest_lo, 3),
            "latest_upper":   round(latest_hi, 3),
            "in_band":        in_band,
            "status":         status,
            "chart":          chart_path,
        }

        print(f"  [{metric}]")
        print(f"    Latest value    : {latest_val:.3f}  "
              f"(forecast {latest_fc:.3f}, 95% PI [{latest_lo:.3f}, {latest_hi:.3f}])")
        print(f"    In-band         : {in_band}   Status: {status}")
        print(f"    Anomalies found : {anom_count}  "
              f"| Max surprise: {max_surp:.3f}")
        if anom_dates:
            print(f"    Recent anomaly dates: {[str(d) for d in anom_dates[-3:]]}")
        print()

    print(f"  Charts saved to  : {CHARTS}/phase1_*.png")
    print("-" * 65)
    return results


if __name__ == "__main__":
    run()
