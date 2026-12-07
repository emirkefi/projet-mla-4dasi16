"""
run_all.py
==========
Headless driver: runs exactly what the notebook runs, without Jupyter.
Useful to regenerate every table in `results/` on a machine with no notebook server.

    python run_all.py                     # full study: 16 datasets x 15 variants
    python run_all.py --profile fast      # smoke test: 4 datasets x 6 variants
    python run_all.py --tuning            # enable the inner GridSearchCV
    python run_all.py --datasets 4 --jobs 2
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import pandas as pd

from experiments import ExperimentRunner, results_commentary
from explainability import ExplainabilityReport, explainability_commentary
from models import EnsembleRegistry, fast_variants
from pipeline import UniversalDatasetPipeline


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", choices=["report", "fast"], default="report")
    ap.add_argument("--datasets", type=int, default=0, help="cap datasets (0 = all)")
    ap.add_argument("--jobs", type=int, default=-1)
    ap.add_argument("--tuning", action="store_true", help="enable GridSearchCV")
    ap.add_argument("--results", default="results")
    args = ap.parse_args()

    out = Path(args.results)
    out.mkdir(parents=True, exist_ok=True)

    print("=" * 78)
    print("1/4  data preparation (model-based imputation, aberrant patients kept)")
    print("=" * 78)
    pipe = UniversalDatasetPipeline(
        data_dir="datasets",
        deduplicate=True,
        aberrant_action="flag",
        contamination=0.05,
        imputation="mice",
        scaler="robust",
        save_cleaned_copies=True,
    )
    datasets = pipe.load_all(test_size=0.2, random_state=42)
    summary = pipe.export_summary_table(
        datasets,
        csv_path=str(out / "dataset_summary.csv"),
        markdown_path=str(out / "dataset_summary.md"),
    )
    print(summary.to_string(index=False))

    print("\n" + "=" * 78)
    print("2/4  ensemble experiments (5-fold stratified CV)")
    print("=" * 78)
    registry = EnsembleRegistry(n_jobs=args.jobs)
    runner = ExperimentRunner(
        datasets,
        tuning=args.tuning,
        n_jobs=args.jobs,
        max_datasets=args.datasets or None,
        results_dir=str(out),
        model_names=fast_variants() if args.profile == "fast" else None,
    )
    t0 = time.time()
    results = runner.run()
    print(f"\nexperiments finished in {(time.time() - t0) / 60:.1f} min")

    print("\n" + "=" * 78)
    print("3/4  tables, RPI and commentary")
    print("=" * 78)
    runner.save(results)
    frames = runner.results_to_frames(results)
    for metric in ("accuracy", "precision", "recall", "f1", "auc", "auprc"):
        print(f"\n### {metric.upper()}")
        print(frames[metric].round(3).to_string())
    print("\n### BEST COUNTS")
    print(runner.best_counts(frames).to_string())
    print("\n### RPI")
    print(runner.rpi(frames).round(2).to_string())

    commentary = results_commentary(runner, results)
    (out / "results_commentary.md").write_text(commentary, encoding="utf-8")
    print("\n" + commentary)

    print("\n" + "=" * 78)
    print("4/4  explainability (permutation, SHAP, PDP)")
    print("=" * 78)
    from sklearn.ensemble import RandomForestClassifier

    fitted, shap_models = {}, {}
    for dkey, per_model in results.items():
        ok = {m: r for m, r in per_model.items() if r.get("status") == "ok"}
        if not ok:
            continue
        best = max(ok, key=lambda m: ok[m]["metrics"]["f1"])
        est = registry.available()[best]
        est.fit(datasets[dkey]["X_train"], datasets[dkey]["y_train"])
        fitted[dkey] = est
        rf = RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                    random_state=42, n_jobs=args.jobs)
        rf.fit(datasets[dkey]["X_train"], datasets[dkey]["y_train"])
        shap_models[dkey] = rf

    expl = ExplainabilityReport(datasets, fitted, out_dir=str(out / "explainability"))
    shap_expl = ExplainabilityReport(datasets, shap_models, out_dir=str(out / "explainability"))
    keys = list(fitted)
    expl.run(keys)
    for k in keys[:4]:
        shap_expl.shap_summary_plot(k)
        shap_expl.shap_local_waterfall(k)
    comment = explainability_commentary(expl, keys, results, registry.display_names())
    Path(out / "explainability" / "explainability_report.md").write_text(comment, encoding="utf-8")
    print(comment)

    print("\nAll artefacts written to:", out.resolve())


if __name__ == "__main__":
    main()
