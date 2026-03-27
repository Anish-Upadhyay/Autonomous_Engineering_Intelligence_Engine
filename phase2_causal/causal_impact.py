

import os
import json
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from sklearn.ensemble import GradientBoostingRegressor, GradientBoostingClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score
from scipy import stats

warnings.filterwarnings("ignore")

BASE   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA   = os.path.join(BASE, "data", "engineering_metrics.csv")
CHARTS = os.path.join(BASE, "outputs", "charts")
os.makedirs(CHARTS, exist_ok=True)

OUTCOMES = {
    "cycle_time_total":   "Cycle Time (hrs)",
    "rework_time_hours":  "Rework Time (hrs)",
    "review_time_hours":  "Review Time (hrs)",
    "change_failure":     "Change Failure",
}
N_FOLDS = 5
ALPHA   = 0.05   


def load_features(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)

    
    seniority_map = {"Junior": 0, "Mid": 1, "Senior": 2}
    df["seniority_enc"] = df["author_seniority"].map(seniority_map).fillna(1)

    
    df["treatment"] = df["used_ai_assistant"].astype(int)

    
    for col in OUTCOMES:
        cap = df[col].quantile(0.995)
        df[col] = df[col].clip(upper=cap)

    return df


CONFOUNDERS = [
    "seniority_enc", "task_complexity", "is_legacy_codebase",
    "jira_story_points", "num_dependencies", "is_holiday",
    "is_weekend", "pr_size_loc", "bitbucket_reviewers",
    "deployment_pressure",
]


def double_ml(Y: np.ndarray, T: np.ndarray, W: np.ndarray,
              n_folds: int = 5):
    """
    Cross-fitted Double ML.
    Returns (theta, se, t_stat, p_value, ci_low, ci_high).
    """
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=42)

    Y_resid = np.zeros_like(Y, dtype=float)
    T_resid = np.zeros_like(T, dtype=float)

    for train_idx, val_idx in kf.split(W):
        W_tr, W_val = W[train_idx], W[val_idx]
        Y_tr, Y_val = Y[train_idx], Y[val_idx]
        T_tr, T_val = T[train_idx], T[val_idx]

        
        m_Y = GradientBoostingRegressor(
            n_estimators=80, max_depth=4, learning_rate=0.1,
            subsample=0.8, random_state=42
        )
        m_Y.fit(W_tr, Y_tr)
        Y_resid[val_idx] = Y_val - m_Y.predict(W_val)

        
        m_T = GradientBoostingClassifier(
            n_estimators=80, max_depth=3, learning_rate=0.1,
            subsample=0.8, random_state=42
        )
        m_T.fit(W_tr, T_tr)
        T_resid[val_idx] = T_val - m_T.predict_proba(W_val)[:, 1]

    
    ols = LinearRegression(fit_intercept=False)
    ols.fit(T_resid.reshape(-1, 1), Y_resid)
    theta = float(ols.coef_[0])

    
    n      = len(Y)
    e      = Y_resid - theta * T_resid
    bread  = float((T_resid ** 2).mean())
    meat   = float(((T_resid * e) ** 2).mean())
    var    = meat / (bread ** 2 * n)
    se     = float(np.sqrt(var))

    t_stat  = theta / se if se > 0 else 0.0
    p_value = float(2 * (1 - stats.t.cdf(abs(t_stat), df=n - 1)))
    ci_lo   = theta - 1.96 * se
    ci_hi   = theta + 1.96 * se

    return theta, se, t_stat, p_value, ci_lo, ci_hi


def heterogeneous_effects(df: pd.DataFrame, outcome: str):
    """
    Subgroup ATE by seniority — proxy for TDA effect modifiers.
    Returns dict of {seniority_label: (theta, ci_lo, ci_hi)}.
    """
    groups   = {0: "Junior", 1: "Mid", 2: "Senior"}
    W_cols   = CONFOUNDERS
    results  = {}

    for code, label in groups.items():
        sub = df[df["seniority_enc"] == code].copy()
        if len(sub) < 100:
            continue
        Y = sub[outcome].values
        T = sub["treatment"].values
        W = sub[W_cols].fillna(0).values

        scaler = StandardScaler()
        W_sc   = scaler.fit_transform(W)

        theta, se, _, pval, ci_lo, ci_hi = double_ml(Y, T, W_sc, n_folds=3)
        results[label] = (round(theta, 4), round(ci_lo, 4),
                          round(ci_hi, 4), round(pval, 4))
    return results


def plot_ate_forest(ate_results: dict, filename: str):
    """Forest plot of ATE estimates across outcomes."""
    metrics = list(ate_results.keys())
    thetas  = [ate_results[m]["theta"] for m in metrics]
    ci_los  = [ate_results[m]["ci_low"] for m in metrics]
    ci_his  = [ate_results[m]["ci_high"] for m in metrics]
    labels  = [OUTCOMES[m] for m in metrics]
    sig     = [ate_results[m]["p_value"] < ALPHA for m in metrics]

    fig, ax = plt.subplots(figsize=(9, 4.5))
    colors_  = ["#1A56DB" if s else "#9CA3AF" for s in sig]

    for i, (th, lo, hi, col) in enumerate(zip(thetas, ci_los, ci_his, colors_)):
        ax.barh(i, th, color=col, alpha=0.75, height=0.5)
        ax.errorbar(th, i, xerr=[[th - lo], [hi - th]],
                    fmt="none", color="#111827", capsize=5, linewidth=1.5)

    ax.axvline(0, color="#EF4444", linewidth=1.2, linestyle="--", label="No effect")
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=10)
    ax.set_xlabel("ATE of AI Usage (hours / probability)", fontsize=10)
    ax.set_title("Phase 2 – Causal Effect of AI Tool Usage on Outcomes\n"
                 "(Blue = significant p<0.05, Grey = not significant)", fontsize=11)
    sig_patch = mpatches.Patch(color="#1A56DB", alpha=0.75, label="Significant (p<0.05)")
    ns_patch  = mpatches.Patch(color="#9CA3AF", alpha=0.75, label="Not significant")
    ax.legend(handles=[sig_patch, ns_patch], fontsize=9)
    ax.grid(axis="x", linestyle=":", alpha=0.5)
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.close()


def plot_heterogeneous(het_results: dict, outcome: str, label: str, filename: str):
    """Forest plot of subgroup ATEs."""
    groups = list(het_results.keys())
    if not groups:
        return

    thetas = [het_results[g][0] for g in groups]
    ci_los = [het_results[g][1] for g in groups]
    ci_his = [het_results[g][2] for g in groups]

    fig, ax = plt.subplots(figsize=(7, 3.5))
    colors_ = ["#F59E0B", "#3B82F6", "#10B981"]
    for i, (g, th, lo, hi) in enumerate(zip(groups, thetas, ci_los, ci_his)):
        ax.barh(i, th, color=colors_[i % len(colors_)], alpha=0.8, height=0.5)
        ax.errorbar(th, i, xerr=[[th - lo], [hi - th]],
                    fmt="none", color="#111827", capsize=5, linewidth=1.5)
    ax.axvline(0, color="#EF4444", linewidth=1.2, linestyle="--")
    ax.set_yticks(range(len(groups)))
    ax.set_yticklabels(groups, fontsize=10)
    ax.set_xlabel(f"ATE on {label}", fontsize=10)
    ax.set_title(f"Heterogeneous Effects by Seniority – {label}", fontsize=11)
    ax.grid(axis="x", linestyle=":", alpha=0.5)
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.close()


def run() -> dict:
    print("=" * 65)
    print("  PHASE 2 – Causal Impact of AI-Assisted Development (DML)")
    print("=" * 65)

    df = load_features(DATA)
    n_treated   = int(df["treatment"].sum())
    n_control   = int((df["treatment"] == 0).sum())
    print(f"\n  Total PRs        : {len(df):,}")
    print(f"  AI-assisted      : {n_treated:,}  ({n_treated/len(df)*100:.1f}%)")
    print(f"  No AI            : {n_control:,}  ({n_control/len(df)*100:.1f}%)")
    print(f"  Confounders      : {len(CONFOUNDERS)}")
    print(f"  Cross-fit folds  : {N_FOLDS}\n")

    W      = df[CONFOUNDERS].fillna(0).values
    scaler = StandardScaler()
    W_sc   = scaler.fit_transform(W)
    T      = df["treatment"].values

    ate_results = {}
    het_results = {}

    for metric, label in OUTCOMES.items():
        Y = df[metric].values
        theta, se, t_stat, pval, ci_lo, ci_hi = double_ml(Y, T, W_sc, N_FOLDS)

        
        control_mean  = float(Y[T == 0].mean())
        pct_change    = (theta / control_mean * 100) if control_mean != 0 else 0.0

        ate_results[metric] = {
            "label":        label,
            "theta":        round(theta, 4),
            "se":           round(se, 4),
            "t_stat":       round(t_stat, 3),
            "p_value":      round(pval, 4),
            "ci_low":       round(ci_lo, 4),
            "ci_high":      round(ci_hi, 4),
            "control_mean": round(control_mean, 4),
            "pct_change":   round(pct_change, 2),
            "significant":  pval < ALPHA,
        }

        direction = "reduces" if theta < 0 else "increases"
        sig_str   = "✓ significant" if pval < ALPHA else "✗ not significant"
        print(f"  [{metric}]")
        print(f"    ATE  θ̂ = {theta:+.4f}  (SE {se:.4f})   {sig_str}")
        print(f"    95% CI : [{ci_lo:+.4f}, {ci_hi:+.4f}]")
        print(f"    p-value: {pval:.4f}   t = {t_stat:.2f}")
        print(f"    Interpretation: AI usage {direction} {label} by "
              f"{abs(pct_change):.1f}%  (control mean {control_mean:.3f})")

        
        het = heterogeneous_effects(df, metric)
        het_results[metric] = het
        if het:
            print(f"    Subgroup ATEs:")
            for grp, (th, lo, hi, pv) in het.items():
                print(f"      {grp:8s}: θ={th:+.4f}  CI=[{lo:+.4f},{hi:+.4f}]  p={pv:.3f}")
        print()

        plot_heterogeneous(
            het, metric, label,
            os.path.join(CHARTS, f"phase2_het_{metric}.png")
        )

    plot_ate_forest(ate_results,
                    os.path.join(CHARTS, "phase2_ate_forest.png"))

    print(f"  Charts saved to  : {CHARTS}/phase2_*.png")
    print("-" * 65)
    return {"ate": ate_results, "heterogeneous": het_results}


if __name__ == "__main__":
    run()
