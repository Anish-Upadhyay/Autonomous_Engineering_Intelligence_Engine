

import os
import json
import hashlib
import datetime
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

BASE   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA   = os.path.join(BASE, "data", "engineering_metrics.csv")
CHARTS = os.path.join(BASE, "outputs", "charts")
os.makedirs(CHARTS, exist_ok=True)

POLICY_CONFIG = {
    "version":                   "v1.2.0",
    "anomaly_high_threshold":    0.50,
    "anomaly_medium_threshold":  0.20,
    "risk_high_threshold":       0.65,
    "risk_medium_threshold":     0.35,
    "confidence_escalate_below": 0.60,
    "weights": {
        "anomaly_score":      0.35,
        "causal_uncertainty": 0.30,
        "failure_rate":       0.25,
        "legacy_penalty":     0.10,
    },
}

POLICY_HASH = hashlib.sha256(
    json.dumps(POLICY_CONFIG, sort_keys=True).encode()
).hexdigest()[:12]



def anomaly_score_to_weight(surprise: float) -> float:
    """Map surprise magnitude → [0, 1] weight."""
    cfg = POLICY_CONFIG
    if surprise > cfg["anomaly_high_threshold"]:
        return 1.0
    elif surprise > cfg["anomaly_medium_threshold"]:
        return (surprise - cfg["anomaly_medium_threshold"]) / (
            cfg["anomaly_high_threshold"] - cfg["anomaly_medium_threshold"]
        ) * 0.5 + 0.5
    else:
        return surprise / cfg["anomaly_medium_threshold"] * 0.5


def causal_uncertainty_score(ate_results: dict) -> float:
    """
    Elevated if the CI for any significant outcome spans zero
    (benefit not confirmed) or the effect is harmful.
    Returns a [0,1] uncertainty score.
    """
    penalty = 0.0
    n_outcomes = len(ate_results)
    if n_outcomes == 0:
        return 0.5  

    for m, res in ate_results.items():
        
        if m in ("cycle_time_total", "rework_time_hours", "review_time_hours"):
            if res["ci_low"] > 0:          
                penalty += 1.0
            elif res["ci_high"] > 0:       
                penalty += 0.5
        
        elif m == "change_failure":
            if res["ci_low"] > 0:
                penalty += 1.0
            elif res["ci_high"] > 0:
                penalty += 0.5

    return min(penalty / n_outcomes, 1.0)


def compute_deployment_risk(
    anomaly_surprise: float,
    ate_results: dict,
    failure_rate: float,
    legacy_ratio: float,
    causal_confidence: float,
) -> dict:
    """
    Core policy function.
    Returns a complete governance artifact dict.
    """
    cfg     = POLICY_CONFIG
    weights = cfg["weights"]

    a_weight  = anomaly_score_to_weight(anomaly_surprise)
    c_weight  = causal_uncertainty_score(ate_results)
    f_weight  = min(failure_rate * 5, 1.0)   
    l_weight  = legacy_ratio                  

    weighted_score = (
        a_weight  * weights["anomaly_score"]      +
        c_weight  * weights["causal_uncertainty"] +
        f_weight  * weights["failure_rate"]       +
        l_weight  * weights["legacy_penalty"]
    )

    
    if weighted_score > cfg["risk_high_threshold"]:
        risk_category = "High"
        action        = "CAB approval required before deployment. Additional review of AI-generated logic recommended."
    elif weighted_score > cfg["risk_medium_threshold"]:
        risk_category = "Medium"
        action        = "Tech Lead review required. Monitor post-deployment metrics for 24 hours."
    else:
        risk_category = "Low"
        action        = "Auto-merge eligible. Standard post-deployment monitoring applies."

    
    escalate = causal_confidence < cfg["confidence_escalate_below"]
    if escalate:
        action = "⚠ LOW CONFIDENCE — Escalate to human review. " + action

    
    ai_adoption_risk = int(round(c_weight * 100))
    ai_adoption_label = (
        "Inconclusive" if c_weight > 0.4 else
        "Elevated"     if c_weight > 0.2 else
        "Acceptable"
    )

    artifact = {
        "policy_version":       cfg["version"],
        "policy_hash":          POLICY_HASH,
        "timestamp":            datetime.datetime.utcnow().isoformat() + "Z",
        "inputs": {
            "anomaly_surprise":    round(anomaly_surprise, 4),
            "failure_rate":        round(failure_rate, 4),
            "legacy_ratio":        round(legacy_ratio, 4),
            "causal_confidence":   round(causal_confidence, 4),
        },
        "scores": {
            "anomaly_weight":      round(a_weight, 4),
            "causal_uncertainty":  round(c_weight, 4),
            "failure_weight":      round(f_weight, 4),
            "legacy_weight":       round(l_weight, 4),
            "weighted_score":      round(weighted_score, 4),
        },
        "decision": {
            "risk_category":       risk_category,
            "escalation_flag":     escalate,
            "ai_adoption_risk":    ai_adoption_risk,
            "ai_adoption_label":   ai_adoption_label,
            "recommended_action":  action,
        },
    }
    return artifact


def score_dataset(df: pd.DataFrame, ate_results: dict) -> pd.DataFrame:
    """
    Apply the policy layer to each row of the dataset to generate
    a risk score distribution for visualisation.
    """
    records = []
    for _, row in df.iterrows():
        
        surprise = max(0.0, (row["cycle_time_total"] - 13.87) / 13.25)
        surprise = min(surprise, 1.0)

        artifact = compute_deployment_risk(
            anomaly_surprise   = surprise,
            ate_results        = ate_results,
            failure_rate       = float(row["change_failure"]),
            legacy_ratio       = float(row["is_legacy_codebase"]),
            causal_confidence  = 0.85,  
        )
        records.append({
            "pr_id":          row["pr_id"],
            "risk_category":  artifact["decision"]["risk_category"],
            "weighted_score": artifact["scores"]["weighted_score"],
            "escalation":     artifact["decision"]["escalation_flag"],
            "ai_risk_score":  artifact["decision"]["ai_adoption_risk"],
        })
    return pd.DataFrame(records)


def plot_risk_distribution(scored: pd.DataFrame, filename: str):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))

    
    counts = scored["risk_category"].value_counts()
    colors = {"Low": "#10B981", "Medium": "#F59E0B", "High": "#EF4444"}
    pie_colors = [colors.get(k, "#6B7280") for k in counts.index]
    axes[0].pie(counts.values, labels=counts.index, colors=pie_colors,
                autopct="%1.1f%%", startangle=90,
                wedgeprops={"edgecolor": "white", "linewidth": 1.5})
    axes[0].set_title("Deployment Risk Distribution", fontsize=11, fontweight="bold")

    
    for cat, col in colors.items():
        sub = scored[scored["risk_category"] == cat]["weighted_score"]
        axes[1].hist(sub, bins=30, color=col, alpha=0.7, label=cat)
    axes[1].axvline(POLICY_CONFIG["risk_medium_threshold"],
                    color="#F59E0B", linestyle="--", linewidth=1.2)
    axes[1].axvline(POLICY_CONFIG["risk_high_threshold"],
                    color="#EF4444", linestyle="--", linewidth=1.2)
    axes[1].set_xlabel("Weighted Risk Score", fontsize=10)
    axes[1].set_ylabel("Count", fontsize=10)
    axes[1].set_title("Risk Score Distribution", fontsize=11, fontweight="bold")
    axes[1].legend(fontsize=9)
    axes[1].grid(axis="y", linestyle=":", alpha=0.5)

    
    axes[2].hist(scored["ai_risk_score"], bins=30, color="#1A56DB", alpha=0.75)
    axes[2].axvline(scored["ai_risk_score"].mean(), color="#EF4444",
                    linestyle="--", linewidth=1.4, label=f"Mean={scored['ai_risk_score'].mean():.1f}")
    axes[2].set_xlabel("AI Adoption Risk Score (0–100)", fontsize=10)
    axes[2].set_ylabel("Count", fontsize=10)
    axes[2].set_title("AI Adoption Risk Score Distribution", fontsize=11, fontweight="bold")
    axes[2].legend(fontsize=9)
    axes[2].grid(axis="y", linestyle=":", alpha=0.5)

    plt.suptitle("Phase 2.5 – Policy Layer Risk Outputs", fontsize=13,
                 fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches="tight")
    plt.close()


def run(phase1_results: dict = None, ate_results: dict = None) -> dict:
    print("=" * 65)
    print("  PHASE 2.5 – Decision Translation & Policy Layer")
    print("=" * 65)
    print(f"\n  Policy version   : {POLICY_CONFIG['version']}")
    print(f"  Policy hash      : {POLICY_HASH}")
    print(f"  Thresholds       : High > {POLICY_CONFIG['risk_high_threshold']}  "
          f"| Medium > {POLICY_CONFIG['risk_medium_threshold']}")
    print(f"  Confidence gate  : escalate if < {POLICY_CONFIG['confidence_escalate_below']}\n")

    
    if phase1_results:
        surprises = [v.get("max_surprise", 0) for v in phase1_results.values()]
        anom_surp = max(surprises) if surprises else 0.3
    else:
        anom_surp = 0.30

    if ate_results is None:
        ate_results = {}   

    df = pd.read_csv(DATA)
    failure_rate = float(df["change_failure"].mean())
    legacy_ratio = float(df["is_legacy_codebase"].mean())

    artifact = compute_deployment_risk(
        anomaly_surprise  = anom_surp,
        ate_results       = ate_results,
        failure_rate      = failure_rate,
        legacy_ratio      = legacy_ratio,
        causal_confidence = 0.85,
    )

    print("  ── DEMO DEPLOYMENT ARTIFACT ──────────────────────────────")
    print(f"  Anomaly Surprise Score : {anom_surp:.4f}")
    print(f"  Failure Rate           : {failure_rate:.4f}")
    print(f"  Legacy Codebase Ratio  : {legacy_ratio:.4f}")
    print()
    print(f"  Weighted Risk Score    : {artifact['scores']['weighted_score']:.4f}")
    print(f"  Risk Category          : {artifact['decision']['risk_category']}")
    print(f"  Escalation Flag        : {artifact['decision']['escalation_flag']}")
    print(f"  AI Adoption Risk       : {artifact['decision']['ai_adoption_risk']} "
          f"({artifact['decision']['ai_adoption_label']})")
    print(f"  Recommended Action     : {artifact['decision']['recommended_action']}")
    print()

    print("  Scoring all PRs in dataset …", end=" ", flush=True)
    scored = score_dataset(df, ate_results)
    print("done.")

    dist = scored["risk_category"].value_counts()
    print("\n  Risk Distribution:")
    for cat in ["Low", "Medium", "High"]:
        n   = dist.get(cat, 0)
        pct = n / len(scored) * 100
        bar = "█" * int(pct / 2)
        print(f"    {cat:8s} : {n:5,}  ({pct:5.1f}%)  {bar}")

    esc_count = int(scored["escalation"].sum())
    print(f"\n  Escalation flags : {esc_count:,}  ({esc_count/len(scored)*100:.1f}%)")

    chart_path = os.path.join(CHARTS, "phase25_risk_distribution.png")
    plot_risk_distribution(scored, chart_path)
    print(f"\n  Chart saved to   : {chart_path}")
    print("-" * 65)

    return {
        "demo_artifact": artifact,
        "distribution": dist.to_dict(),
        "escalation_count": esc_count,
        "policy_hash": POLICY_HASH,
    }


if __name__ == "__main__":
    run()
