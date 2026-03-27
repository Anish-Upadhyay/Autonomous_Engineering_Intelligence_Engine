# Autonomous Engineering Intelligence Engine

A full Python implementation of a policy-bound engineering analytics system covering:

- **Phase 1** – Forecasting normal engineering behavior & anomaly detection  
- **Phase 2** – Causal impact of AI-assisted development (Double ML)  
- **Phase 2.5** – Decision translation & policy layer  
- **Phase 3** – Agent-based root cause analysis  

## Project Structure

```
engineering_engine/
├── data/
│   └── engineering_metrics.csv        # Raw telemetry dataset (20 000 rows)
├── phase1_forecasting/
│   └── forecaster.py                  # Time-series baselines + anomaly detection
├── phase2_causal/
│   └── causal_impact.py               # Double ML causal effect estimation
├── phase25_policy/
│   └── policy_layer.py                # Risk scoring + governance artifact generation
├── phase3_rca/
│   └── rca_agent.py                   # Rule-based RCA agent with grounding
├── notebooks/
│   └── full_pipeline.ipynb            # End-to-end notebook (all phases)
├── outputs/
│   └── charts/                        # Auto-saved PNG charts
└── run_pipeline.py                    # One-shot runner for all phases
```

## Setup

```bash
pip install pandas numpy scikit-learn scipy matplotlib seaborn
```

## Run

```bash
# Run all phases at once
python run_pipeline.py

# Or run individual phases
python phase1_forecasting/forecaster.py
python phase2_causal/causal_impact.py
python phase25_policy/policy_layer.py
python phase3_rca/rca_agent.py
```

## Output

Each phase prints a rich console report and saves charts to `outputs/charts/`.  
`run_pipeline.py` additionally writes `outputs/governance_report.json` — a 
machine-readable artifact ready for CI/CD and incident-tool integration.
