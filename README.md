# Interactive Benchmark Dashboard — AML Clinical Disease Classification

Interactive browser-based dashboard visualizing all **16 clinical datasets × 11 models** (Mahajan et al., 2024 aligned protocol), Demšar (2006) Friedman/Nemenyi significance tests, and publication-ready figures.

## Features
1. **Leaderboard & Pareto Tab:** Filterable by ensemble family, sortable by Accuracy / Macro-F1 / ROC-AUC / Rank / Training Time / Inference Latency, with an interactive **Accuracy vs. Training Time Pareto Frontier** plot.
2. **Per-Dataset Explorer Tab:** Select any of the 16 clinical datasets to compare all 11 models on Accuracy, Macro-F1, ROC-AUC, or Training Time, overlaid with the **Mahajan et al. (2024) Table 3 reference line**.
3. **Mahajan et al. (2024) Comparison Tab:** Side-by-side grouped bar chart comparing our best 5-fold CV accuracy against the reference paper across all datasets.
4. **Friedman & Nemenyi Stats Tab:** Complete non-parametric test summary ($p < 0.0001$, $\text{CD} = 3.774$) and interactive Average Friedman Rank comparison.
5. **Publication Figures Gallery:** High-DPI zoomable lightbox for all 6 generated figures (Heatmap, Critical Difference diagrams, Execution Time, ROC Curves Grid, Confusion Matrices Grid, and Side-by-Side Confusion Matrices).

## How to Launch
```bash
# Option 1: Open directly in any browser
xdg-open dashboard/index.html   # or double-click dashboard/index.html

# Option 2: Serve locally via Python
python -m http.server 8000 --directory dashboard
# Then open http://localhost:8000

# Rebuild after adding new results CSVs:
python build_dashboard.py
```
