

import os
import sys
import json
import time
import datetime

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)

from phase1_forecasting.forecaster    import run as run_phase1
from phase2_causal.causal_impact      import run as run_phase2
from phase25_policy.policy_layer      import run as run_phase25
from phase3_rca.rca_agent             import run as run_phase3

OUTPUTS = os.path.join(BASE, "outputs")
os.makedirs(OUTPUTS, exist_ok=True)


def banner(text: str):
    print("\n" + "╔" + "═" * 63 + "╗")
    print("║  " + text.ljust(61) + "║")
    print("╚" + "═" * 63 + "╝\n")


def main():
    banner("Autonomous Engineering Intelligence Engine  |  Full Pipeline")
    start_all = time.time()

    t0 = time.time()
    phase1_results = run_phase1()
    print(f"  ⏱  Phase 1 completed in {time.time()-t0:.1f}s\n")

    t0 = time.time()
    phase2_results = run_phase2()
    print(f"  ⏱  Phase 2 completed in {time.time()-t0:.1f}s\n")

    ate_results = phase2_results.get("ate", {})

    t0 = time.time()
    phase25_results = run_phase25(
        phase1_results=phase1_results,
        ate_results=ate_results,
    )
    print(f"  ⏱  Phase 2.5 completed in {time.time()-t0:.1f}s\n")

    t0 = time.time()
    phase3_results = run_phase3()
    print(f"  ⏱  Phase 3 completed in {time.time()-t0:.1f}s\n")

    total_elapsed = time.time() - start_all

    report = {
        "run_timestamp": datetime.datetime.utcnow().isoformat() + "Z",
        "elapsed_seconds": round(total_elapsed, 2),
        "phase1_anomalies": {
            m: {
                "status":        v["status"],
                "anomaly_count": v["anomaly_count"],
                "max_surprise":  v["max_surprise"],
            }
            for m, v in phase1_results.items()
        },
        "phase2_causal": {
            m: {
                "theta":       v["theta"],
                "ci":          [v["ci_low"], v["ci_high"]],
                "p_value":     v["p_value"],
                "pct_change":  v["pct_change"],
                "significant": v["significant"],
            }
            for m, v in ate_results.items()
        },
        "phase25_policy": {
            "demo_risk_category":  phase25_results["demo_artifact"]["decision"]["risk_category"],
            "demo_escalation":     phase25_results["demo_artifact"]["decision"]["escalation_flag"],
            "demo_action":         phase25_results["demo_artifact"]["decision"]["recommended_action"],
            "risk_distribution":   phase25_results["distribution"],
            "policy_hash":         phase25_results["policy_hash"],
        },
        "phase3_rca": {
            "total_incidents":  phase3_results["total_incidents"],
            "escalation_count": phase3_results["escalation_count"],
            "rollback_count":   phase3_results["rollback_count"],
            "mean_confidence":  phase3_results["mean_confidence"],
            "top_root_causes":  phase3_results["top_root_causes"],
        },
    }

    report_path = os.path.join(OUTPUTS, "governance_report.json")

    def default_serial(obj):
        if isinstance(obj, bool):
            return bool(obj)
        if hasattr(obj, "item"):
            return obj.item()
        return str(obj)

    with open(report_path, "w") as f:
        json.dump(report, f, indent=2, default=default_serial)

    banner("Pipeline Complete  |  Summary")

    anomaly_statuses = [v["status"] for v in phase1_results.values()]
    n_high = anomaly_statuses.count("HIGH")
    n_med  = anomaly_statuses.count("MEDIUM")

    print(f"  Phase 1  │ Anomaly flags: HIGH={n_high}  MEDIUM={n_med}")

    sig_effects = [m for m, v in ate_results.items() if v.get("significant")]
    print(f"  Phase 2  │ Significant causal effects: {sig_effects or 'none'}")

    demo_risk = phase25_results["demo_artifact"]["decision"]["risk_category"]
    dist      = phase25_results["distribution"]
    print(f"  Phase 2.5│ Demo deployment risk: {demo_risk}  "
          f"| Dataset: Low={dist.get('Low',0):,}  "
          f"Med={dist.get('Medium',0):,}  High={dist.get('High',0):,}")

    print(f"  Phase 3  │ Incidents: {phase3_results['total_incidents']:,}  "
          f"| Escalations: {phase3_results['escalation_count']:,}  "
          f"| Rollbacks: {phase3_results['rollback_count']:,}")

    print(f"\n  Total runtime     : {total_elapsed:.1f}s")
    print(f"  Governance report : {report_path}")
    print(f"  Charts saved to   : {OUTPUTS}/charts/\n")


if __name__ == "__main__":
    main()
