

import os
import json
import re
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from collections import Counter

warnings.filterwarnings("ignore")

BASE   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA   = os.path.join(BASE, "data", "engineering_metrics.csv")
CHARTS = os.path.join(BASE, "outputs", "charts")
os.makedirs(CHARTS, exist_ok=True)

GROUND_THRESHOLD = 0.70   
DEMO_LIMIT       = 10     




KNOWLEDGE_BASE = {
    "AI_Hallucination_Logic": {
        "description": "AI-generated code contains logically incorrect or type-unsafe constructs.",
        "signals":     ["NoneType", "unexpected type", "generated utility", "hallucination"],
        "remediation": "Manual review of AI-suggested code blocks; add type-guard assertions.",
        "prior_count": 142,
        "teams":       ["Platform", "Core-Services"],
    },
    "Dependency_Conflict": {
        "description": "Incompatible dependency version introduced in PR.",
        "signals":     ["ImportError", "version conflict", "incompatible", "dependency"],
        "remediation": "Lock dependency versions; run compatibility matrix before merge.",
        "prior_count": 89,
        "teams":       ["Platform"],
    },
    "Timeout_Under_Load": {
        "description": "Service times out under production load patterns not present in staging.",
        "signals":     ["timeout", "Timed Out", "connection refused", "deadline exceeded"],
        "remediation": "Load-test with production traffic profile; set circuit breakers.",
        "prior_count": 67,
        "teams":       ["Infra", "SRE"],
    },
    "Test_Coverage_Gap": {
        "description": "Unit test suite failed to catch a regression introduced in this change.",
        "signals":     ["Unit_Test_Execution", "AssertionError", "test failed", "coverage"],
        "remediation": "Increase coverage for changed modules; enforce coverage gate in CI.",
        "prior_count": 210,
        "teams":       ["Core-Services", "QA"],
    },
    "Config_Drift": {
        "description": "Environment-specific configuration differs between Dev and Production.",
        "signals":     ["Production", "environment", "config", "env variable", "KeyError"],
        "remediation": "Use config-as-code; validate config parity in pre-deploy gate.",
        "prior_count": 55,
        "teams":       ["Platform", "SRE"],
    },
    "Legacy_Coupling": {
        "description": "Change in legacy codebase caused unexpected side effects in dependents.",
        "signals":     ["legacy", "is_legacy", "coupling", "circular dependency"],
        "remediation": "Add integration tests for legacy boundary; flag legacy changes for senior review.",
        "prior_count": 44,
        "teams":       ["Core-Services"],
    },
    "Pipeline_Abort": {
        "description": "CI/CD pipeline was manually aborted or hit a resource limit.",
        "signals":     ["Aborted", "pipeline abort", "cancelled", "quota"],
        "remediation": "Investigate pipeline resource quotas; check for flaky tests causing manual aborts.",
        "prior_count": 33,
        "teams":       ["Infra"],
    },
}

PAGING_POLICY = {
    
    "AI_Hallucination_Logic": "Core-Services On-Call",
    "Dependency_Conflict":    "Platform On-Call",
    "Timeout_Under_Load":     "SRE On-Call",
    "Test_Coverage_Gap":      "QA + Dev Lead",
    "Config_Drift":           "SRE On-Call",
    "Legacy_Coupling":        "Senior Dev + Core-Services On-Call",
    "Pipeline_Abort":         "Infra On-Call",
    "Unknown":                "Incident Commander (P1)",
}




def discover_components(row: pd.Series) -> dict:
    """
    Identify components affected in this incident window.
    In production: graph traversal over service dependency map.
    Here: extract from row fields.
    """
    return {
        "service":           row.get("service_name", "Unknown"),
        "pipeline_status":   row.get("harness_pipeline_status", "Unknown"),
        "environment":       row.get("harness_env", "Unknown"),
        "author":            row.get("author_id", "Unknown"),
        "seniority":         row.get("author_seniority", "Unknown"),
        "is_legacy":         bool(row.get("is_legacy_codebase", 0)),
        "ai_assisted":       bool(row.get("used_ai_assistant", False)),
        "ai_acceptance_rate":float(row.get("ai_acceptance_rate", 0)),
        "cycle_time":        float(row.get("cycle_time_total", 0)),
        "failed_step":       str(row.get("failed_pipeline_step", "Unknown")),
        "error_log":         str(row.get("error_log", "")),
        "trace_id":          str(row.get("trace_id", "")),
    }




def generate_hypotheses(components: dict, row: pd.Series) -> list:
    """
    Generate candidate hypotheses ordered by posterior likelihood.
    Likelihood = base_prior × signal_match_strength × context_multipliers
    """
    text_signals = (
        components["error_log"].lower() + " " +
        components["failed_step"].lower() + " " +
        components["pipeline_status"].lower()
    )

    raw_cat = str(row.get("root_cause_category", ""))

    hypotheses = []

    for cat, kb in KNOWLEDGE_BASE.items():
        
        hits  = sum(1 for s in kb["signals"] if s.lower() in text_signals)
        match = hits / len(kb["signals"]) if kb["signals"] else 0.0

        
        multiplier = 1.0
        if cat == "AI_Hallucination_Logic" and components["ai_assisted"]:
            multiplier *= 1.4
        if cat == "AI_Hallucination_Logic" and components["ai_acceptance_rate"] > 0.7:
            multiplier *= 1.2
        if cat == "Legacy_Coupling" and components["is_legacy"]:
            multiplier *= 1.5
        if cat == "Timeout_Under_Load" and components["environment"] == "Production":
            multiplier *= 1.3
        if cat == "Test_Coverage_Gap" and "Unit_Test" in components["failed_step"]:
            multiplier *= 1.6
        if cat == "Config_Drift" and components["environment"] == "Production":
            multiplier *= 1.2
        if cat == "Pipeline_Abort" and components["pipeline_status"] == "Aborted":
            multiplier *= 2.0

        
        max_prior = max(kb["prior_count"] for kb in KNOWLEDGE_BASE.values())
        prior     = kb["prior_count"] / max_prior * 0.5

        likelihood = min((match * 0.5 + prior) * multiplier, 1.0)

        
        if raw_cat == cat:
            likelihood = min(likelihood + 0.2, 1.0)

        hypotheses.append({
            "category":   cat,
            "likelihood": round(likelihood, 4),
            "signal_match": round(match, 3),
            "description": kb["description"],
            "remediation": kb["remediation"],
            "paging_target": PAGING_POLICY.get(cat, "Incident Commander"),
        })

    hypotheses.sort(key=lambda h: h["likelihood"], reverse=True)
    return hypotheses




def ground_hypothesis(hypothesis: dict, components: dict) -> float:
    """
    Compute a grounding score by verifying the hypothesis against
    the knowledge base and the live evidence in components.

    Score components:
      - signal_match (already in hypothesis)
      - kb_prior_strength
      - context_consistency
    """
    cat = hypothesis["category"]
    kb  = KNOWLEDGE_BASE.get(cat, {})

    prior_strength = (kb.get("prior_count", 0) /
                      max(v["prior_count"] for v in KNOWLEDGE_BASE.values()))

    
    consistency = 0.5  
    if cat == "AI_Hallucination_Logic":
        consistency = 0.9 if components["ai_assisted"] else 0.2
    elif cat == "Legacy_Coupling":
        consistency = 0.9 if components["is_legacy"] else 0.2
    elif cat == "Timeout_Under_Load":
        consistency = 0.85 if components["environment"] == "Production" else 0.4
    elif cat == "Test_Coverage_Gap":
        consistency = 0.9 if "Unit_Test" in components["failed_step"] else 0.5
    elif cat == "Config_Drift":
        consistency = 0.8 if components["environment"] == "Production" else 0.3
    elif cat == "Pipeline_Abort":
        consistency = 0.95 if components["pipeline_status"] == "Aborted" else 0.1

    grounding = (
        hypothesis["signal_match"] * 0.40 +
        prior_strength             * 0.25 +
        consistency                * 0.35
    )
    return round(min(grounding, 1.0), 4)




def emit_decision(grounded: list, components: dict) -> dict:
    """
    Produce a structured decision from grounded hypotheses.
    """
    if not grounded:
        return {
            "escalation_required": True,
            "paging_target":       PAGING_POLICY["Unknown"],
            "rollback_recommended": False,
            "watchdog_minutes":    60,
            "confidence":          0.0,
            "reason":              "No hypothesis passed grounding — human review required.",
        }

    top = grounded[0]
    confidence   = top["grounding_score"]
    rollback     = components["cycle_time"] > 30 or confidence < 0.75
    escalate     = confidence < GROUND_THRESHOLD or components["seniority"] == "Junior"
    watchdog     = 120 if rollback else 60

    return {
        "escalation_required":  escalate,
        "paging_target":        top["paging_target"],
        "rollback_recommended": rollback,
        "watchdog_minutes":     watchdog,
        "confidence":           confidence,
        "primary_hypothesis":   top["category"],
        "remediation":          top["remediation"],
        "reason": (
            f"Top hypothesis '{top['category']}' (grounding={confidence:.2f}, "
            f"likelihood={top['likelihood']:.2f}). "
            f"{'Rollback advised due to high cycle time or low confidence. ' if rollback else ''}"
            f"{'Escalation triggered: confidence below threshold or junior author. ' if escalate else ''}"
        ),
    }




def analyse_incident(row: pd.Series) -> dict:
    
    components  = discover_components(row)

    
    hypotheses  = generate_hypotheses(components, row)

    
    grounded = []
    for h in hypotheses[:5]:    
        gs = ground_hypothesis(h, components)
        if gs >= GROUND_THRESHOLD:
            h2 = dict(h)
            h2["grounding_score"] = gs
            grounded.append(h2)

    
    decision = emit_decision(grounded, components)

    return {
        "trace_id":   components["trace_id"],
        "service":    components["service"],
        "components": components,
        "grounded_hypotheses": grounded,
        "decision":   decision,
    }




def plot_rca_summary(incidents: pd.DataFrame, rca_reports: list, filename: str):
    
    primary = []
    for r in rca_reports:
        cat = r["decision"].get("primary_hypothesis", "Unknown")
        primary.append(cat)
    counts = Counter(primary)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    
    cats  = list(counts.keys())
    vals  = [counts[c] for c in cats]
    idx   = np.argsort(vals)[::-1]
    cats  = [cats[i] for i in idx]
    vals  = [vals[i] for i in idx]
    short = [c.replace("_", "\n") for c in cats]
    colors_ = plt.cm.Blues(np.linspace(0.4, 0.9, len(cats)))
    axes[0].barh(short, vals, color=colors_)
    axes[0].set_xlabel("Incident Count", fontsize=10)
    axes[0].set_title("RCA – Primary Root Cause\nDistribution", fontsize=11, fontweight="bold")
    axes[0].grid(axis="x", linestyle=":", alpha=0.5)

    
    esc_count  = sum(1 for r in rca_reports if r["decision"]["escalation_required"])
    roll_count = sum(1 for r in rca_reports if r["decision"]["rollback_recommended"])
    n          = len(rca_reports)
    axes[1].bar(["Escalation\nRequired", "Rollback\nRecommended"],
                [esc_count / n * 100, roll_count / n * 100],
                color=["#EF4444", "#F59E0B"], alpha=0.8)
    axes[1].set_ylabel("% of Incidents", fontsize=10)
    axes[1].set_title("Decision Rates\n(% of Incidents)", fontsize=11, fontweight="bold")
    axes[1].set_ylim(0, 100)
    for bar, v in zip(axes[1].patches, [esc_count, roll_count]):
        axes[1].text(bar.get_x() + bar.get_width()/2,
                     bar.get_height() + 1,
                     f"{v} ({v/n*100:.1f}%)",
                     ha="center", fontsize=9)
    axes[1].grid(axis="y", linestyle=":", alpha=0.5)

    
    confs = [r["decision"]["confidence"] for r in rca_reports]
    axes[2].hist(confs, bins=20, color="#1A56DB", alpha=0.75)
    axes[2].axvline(GROUND_THRESHOLD, color="#EF4444",
                    linestyle="--", linewidth=1.4,
                    label=f"Ground Threshold={GROUND_THRESHOLD}")
    axes[2].set_xlabel("Grounding Confidence Score", fontsize=10)
    axes[2].set_ylabel("Count", fontsize=10)
    axes[2].set_title("Hypothesis Grounding\nConfidence", fontsize=11, fontweight="bold")
    axes[2].legend(fontsize=9)
    axes[2].grid(axis="y", linestyle=":", alpha=0.5)

    plt.suptitle("Phase 3 – Agent-Based RCA Summary", fontsize=13,
                 fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches="tight")
    plt.close()


def run() -> dict:
    print("=" * 65)
    print("  PHASE 3 – Agent-Based Root Cause Analysis")
    print("=" * 65)
    print(f"\n  Grounding threshold : {GROUND_THRESHOLD}")
    print(f"  Knowledge base      : {len(KNOWLEDGE_BASE)} failure modes\n")

    df = pd.read_csv(DATA)
    incidents = df[
        (df["change_failure"] == 1) & df["trace_id"].notna()
    ].copy()

    print(f"  Total incidents     : {len(incidents):,}")
    print(f"  (rows with change_failure=1 and a trace_id)\n")

    rca_reports = []
    for _, row in incidents.iterrows():
        report = analyse_incident(row)
        rca_reports.append(report)

    
    print(f"  ── DETAILED RCA (first {DEMO_LIMIT}) ──────────────────────────")
    for i, r in enumerate(rca_reports[:DEMO_LIMIT]):
        d   = r["decision"]
        hyp = d.get("primary_hypothesis", "Unknown")
        print(f"\n  [{i+1}] Trace {r['trace_id']}  Service: {r['service']}")
        print(f"       AI-assisted  : {r['components']['ai_assisted']}  "
              f"| Legacy: {r['components']['is_legacy']}  "
              f"| Env: {r['components']['environment']}")
        print(f"       Top Hypothesis: {hyp}  (conf={d['confidence']:.2f})")
        print(f"       Grounded hyps : {len(r['grounded_hypotheses'])}")
        print(f"       Escalate      : {d['escalation_required']}  "
              f"| Rollback: {d['rollback_recommended']}  "
              f"| Paging: {d['paging_target']}")
        print(f"       Remediation   : {d.get('remediation', 'N/A')}")

    
    n = len(rca_reports)
    esc   = sum(1 for r in rca_reports if r["decision"]["escalation_required"])
    roll  = sum(1 for r in rca_reports if r["decision"]["rollback_recommended"])
    cats  = Counter(r["decision"].get("primary_hypothesis", "Unknown") for r in rca_reports)
    confs = [r["decision"]["confidence"] for r in rca_reports]

    print(f"\n  ── AGGREGATE SUMMARY ────────────────────────────────────")
    print(f"  Total incidents analysed : {n:,}")
    print(f"  Escalation required      : {esc:,}  ({esc/n*100:.1f}%)")
    print(f"  Rollback recommended     : {roll:,}  ({roll/n*100:.1f}%)")
    print(f"  Mean grounding confidence: {np.mean(confs):.3f}")
    print(f"\n  Top root causes:")
    for cat, cnt in cats.most_common(5):
        bar = "█" * int(cnt / n * 40)
        print(f"    {cat:30s}: {cnt:4d} ({cnt/n*100:.1f}%)  {bar}")

    chart_path = os.path.join(CHARTS, "phase3_rca_summary.png")
    plot_rca_summary(incidents, rca_reports, chart_path)
    print(f"\n  Chart saved to   : {chart_path}")
    print("-" * 65)

    return {
        "total_incidents":   n,
        "escalation_count":  esc,
        "rollback_count":    roll,
        "mean_confidence":   round(float(np.mean(confs)), 4),
        "top_root_causes":   dict(cats.most_common(5)),
        "sample_reports":    rca_reports[:3],
    }


if __name__ == "__main__":
    run()
