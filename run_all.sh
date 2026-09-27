#!/usr/bin/env bash
set -e

echo "=== 1. Running Tri-Model Class-Weighted Ensemble ==="
python ensemble_weighted.py

echo "=== 2. Running Strict vs. Relaxed Evaluation ==="
python evaluate_relaxed.py --gold out/dev.conll --pred out/dev.ensemble_weighted.pred.conll

echo "=== 3. Generating Regulatory ICSR Triage Feed ==="
python generate_pv_report.py

echo "=== 4. Running Population PRR Safety Signal Detection ==="
python pv_signal_report.py --pred out/dev.ensemble_weighted.pred.conll --min_count 2

echo "=== 5. Generating Publication Visualizations ==="
python generate_plots.py

echo "=== Pipeline Completed Successfully ==="