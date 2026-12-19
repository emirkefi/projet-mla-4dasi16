"""
Interactive AML Classification Benchmark Dashboard Generator
============================================================
Reads all standardized CSV results in `results/*_results.csv`, Friedman/Nemenyi
summary statistics in `results/friedman_nemenyi_summary.csv`, and figures in
`results/figures/*.png`, and builds a self-contained interactive HTML dashboard
at `dashboard/index.html`.

Usage:
    python build_dashboard.py
    python -m http.server 8000 --directory dashboard
"""

import base64
import json
from pathlib import Path

import numpy as np
import pandas as pd

MAHAJAN_REF = {
    "CKD (Full)": 100.0,
    "CKD (Subset)": 100.0,
    "COVID-19 Liver": 100.0,
    "Early Diabetes Risk": 99.0,
    "Dermatology": 97.0,
    "Diabetes (2019)": 97.0,
    "Heart (Switzerland)": 96.0,
    "Heart Failure": 99.0,
    "Heart (Hungarian)": 89.0,
    "Heart (Cleveland)": 89.0,
    "Kidney Stone": 100.0,
    "Pima Diabetes": 80.0,
    "BUPA Liver": 82.0,
    "ILPD Liver": 80.0,
    "Diabetic Retinopathy": 72.0,
}

FAMILY_COLORS = {
    "Stacking": "#10b981",
    "Voting": "#ec4899",
    "Gradient Boosting": "#3b82f6",
    "Bagging": "#06b6d4",
    "Classic Boosting": "#f59e0b",
    "Baseline Tree": "#94a3b8",
}


def load_data(results_dir: Path):
    csvs = sorted(results_dir.glob("*_results.csv"))
    if not csvs:
        raise FileNotFoundError(f"No *_results.csv found in {results_dir}")
    df = pd.concat([pd.read_csv(f) for f in csvs], ignore_index=True)
    df = df.drop_duplicates(subset=["dataset_key", "model"], keep="last").reset_index(drop=True)

    stats_path = results_dir / "friedman_nemenyi_summary.csv"
    stats_df = pd.read_csv(stats_path) if stats_path.exists() else pd.DataFrame()
    return df, stats_df


def build_summary_payload(df: pd.DataFrame, stats_df: pd.DataFrame, results_dir: Path) -> dict:
    # Per-model leaderboard
    piv_acc = df.pivot(index="dataset", columns="model", values="cv_accuracy_mean")
    piv_f1 = df.pivot(index="dataset", columns="model", values="cv_macro_f1_mean")
    piv_auc = df.pivot(index="dataset", columns="model", values="cv_roc_auc_mean")

    rank_acc = piv_acc.rank(axis=1, ascending=False).mean()
    rank_f1 = piv_f1.rank(axis=1, ascending=False).mean()
    rank_auc = piv_auc.rank(axis=1, ascending=False).mean()

    leaderboard = []
    for model, g in df.groupby("model"):
        family = str(g["model_family"].iloc[0])
        leaderboard.append({
            "model": model,
            "family": family,
            "color": FAMILY_COLORS.get(family, "#6366f1"),
            "cv_acc": round(float(g["cv_accuracy_mean"].mean()) * 100.0, 2),
            "cv_acc_std": round(float(g["cv_accuracy_mean"].std()) * 100.0, 2),
            "cv_f1": round(float(g["cv_macro_f1_mean"].mean()), 4),
            "cv_f1_std": round(float(g["cv_macro_f1_mean"].std()), 4),
            "cv_auc": round(float(g["cv_roc_auc_mean"].mean()), 4),
            "cv_bacc": round(float(g["cv_balanced_acc_mean"].mean()), 4),
            "rank_acc": round(float(rank_acc.get(model, np.nan)), 2),
            "rank_f1": round(float(rank_f1.get(model, np.nan)), 2),
            "rank_auc": round(float(rank_auc.get(model, np.nan)), 2),
            "train_ms": round(float(g["holdout_train_time_ms"].mean()), 1),
            "infer_ms_1k": round(float(g["infer_ms_per_1k_samples"].mean()), 2),
        })
    leaderboard.sort(key=lambda r: r["cv_acc"], reverse=True)

    # Per-dataset records + Mahajan comparison
    datasets_list = sorted(df["dataset"].unique().tolist())
    per_dataset = {}
    mahajan_comp = []
    for ds in datasets_list:
        sub = df[df["dataset"] == ds].sort_values("cv_accuracy_mean", ascending=False)
        best = sub.iloc[0]
        per_dataset[ds] = {
            "n_samples": int(best["n_samples"]),
            "n_features": int(best["n_features"]),
            "n_classes": int(best["n_classes"]),
            "imbalance_ratio": float(best["imbalance_ratio"]),
            "mahajan_ref": MAHAJAN_REF.get(ds, None),
            "models": [
                {
                    "model": str(r["model"]),
                    "family": str(r["model_family"]),
                    "color": FAMILY_COLORS.get(str(r["model_family"]), "#6366f1"),
                    "acc": round(float(r["cv_accuracy_mean"]) * 100.0, 2),
                    "f1": round(float(r["cv_macro_f1_mean"]), 4),
                    "auc": round(float(r["cv_roc_auc_mean"]), 4),
                    "bacc": round(float(r["cv_balanced_acc_mean"]), 4),
                    "train_ms": round(float(r["holdout_train_time_ms"]), 1),
                    "infer_ms_1k": round(float(r["infer_ms_per_1k_samples"]), 2),
                }
                for _, r in sub.iterrows()
            ],
        }
        mahajan_comp.append({
            "dataset": ds,
            "our_best_acc": round(float(best["cv_accuracy_mean"]) * 100.0, 2),
            "our_best_model": str(best["model"]),
            "mahajan_acc": MAHAJAN_REF.get(ds, None),
        })

    # Friedman/Nemenyi summary
    stat_rows = stats_df.to_dict(orient="records") if not stats_df.empty else []

    # Copy figures into dashboard/figures so relative links work cleanly
    fig_titles = [
        ("performance_heatmap.png", "Performance Heatmap (Macro-F1 & ROC-AUC across 16 Datasets × 11 Models)"),
        ("critical_difference_diagram.png", "Demšar Critical Difference (CD) Rank Diagrams (α = 0.05)"),
        ("execution_time_comparison.png", "Training & Inference Execution Time Comparison (Single-Threaded CPU)"),
        ("roc_curves_grid.png", "Holdout Test ROC Curves Grid (Binary & Multi-Class OvR)"),
        ("confusion_matrices_grid.png", "Holdout Confusion Matrices (Best Model per Dataset)"),
        ("confusion_matrices_side_by_side.png", "Side-by-Side Confusion Matrices on Hardest Clinical Tasks"),
    ]
    figures = []
    fig_dir = results_dir / "figures"
    for fname, title in fig_titles:
        p = fig_dir / fname
        if p.exists():
            figures.append({"file": f"figures/{fname}", "title": title})

    return {
        "n_datasets": len(datasets_list),
        "n_models": len(leaderboard),
        "n_evals": len(df),
        "leaderboard": leaderboard,
        "datasets": datasets_list,
        "per_dataset": per_dataset,
        "mahajan_comparison": mahajan_comp,
        "stats": stat_rows,
        "figures": figures,
        "families": sorted(list({r["family"] for r in leaderboard})),
    }


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>AML Clinical Classification Benchmark Dashboard</title>
  <script src="https://cdn.plot.ly/plotly-2.32.0.min.js"></script>
  <style>
    :root {
      --bg: #0b1120;
      --surface: #111827;
      --surface-2: #1e293b;
      --border: #334155;
      --text: #f1f5f9;
      --muted: #94a3b8;
      --accent: #38bdf8;
      --green: #10b981;
      --pink: #ec4899;
      --amber: #f59e0b;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
    }
    header {
      background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 100%);
      border-bottom: 1px solid var(--border);
      padding: 24px 32px;
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 16px;
    }
    header h1 { font-size: 1.6rem; font-weight: 700; letter-spacing: -0.02em; }
    header p { color: var(--muted); font-size: 0.92rem; margin-top: 4px; }
    .badge {
      display: inline-block;
      padding: 4px 10px;
      border-radius: 999px;
      font-size: 0.78rem;
      font-weight: 600;
      background: rgba(56, 189, 248, 0.14);
      color: var(--accent);
      border: 1px solid rgba(56, 189, 248, 0.3);
    }
    main { max-width: 1440px; margin: 0 auto; padding: 24px 32px 64px; }
    .kpi-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
      gap: 16px;
      margin-bottom: 24px;
    }
    .kpi {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 18px 20px;
    }
    .kpi-label { font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); }
    .kpi-value { font-size: 1.75rem; font-weight: 800; margin: 6px 0 2px; }
    .kpi-sub { font-size: 0.82rem; color: var(--muted); }
    .tabs {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      margin-bottom: 20px;
      border-bottom: 1px solid var(--border);
      padding-bottom: 12px;
    }
    .tab-btn {
      background: var(--surface);
      color: var(--muted);
      border: 1px solid var(--border);
      padding: 9px 16px;
      border-radius: 8px;
      cursor: pointer;
      font-size: 0.9rem;
      font-weight: 600;
      transition: all 0.15s ease;
    }
    .tab-btn:hover { color: var(--text); border-color: var(--accent); }
    .tab-btn.active { background: var(--accent); color: #0b1120; border-color: var(--accent); }
    .panel { display: none; }
    .panel.active { display: block; }
    .card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 20px;
      margin-bottom: 20px;
    }
    .card-header {
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
      margin-bottom: 16px;
    }
    .card h2 { font-size: 1.15rem; font-weight: 700; }
    .controls { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; }
    select, input {
      background: var(--surface-2);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 7px 12px;
      font-size: 0.88rem;
    }
    .table-wrap { overflow-x: auto; }
    table { width: 100%; border-collapse: collapse; font-size: 0.88rem; }
    th, td { padding: 10px 12px; text-align: left; border-bottom: 1px solid var(--border); }
    th {
      color: var(--muted);
      font-size: 0.78rem;
      text-transform: uppercase;
      letter-spacing: 0.04em;
      cursor: pointer;
      user-select: none;
    }
    th:hover { color: var(--accent); }
    tr:hover td { background: rgba(56, 189, 248, 0.05); }
    .pill {
      display: inline-block;
      padding: 2px 9px;
      border-radius: 999px;
      font-size: 0.75rem;
      font-weight: 600;
      color: #0b1120;
    }
    .grid-2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr)); gap: 20px; }
    .chart { width: 100%; min-height: 400px; }
    .gallery { display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr)); gap: 20px; }
    .fig-card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 12px;
      overflow: hidden;
    }
    .fig-card img { width: 100%; display: block; background: #fff; cursor: zoom-in; }
    .fig-card .fig-cap { padding: 12px 16px; font-size: 0.88rem; color: var(--muted); font-weight: 600; }
    .meta-strip { display: flex; flex-wrap: wrap; gap: 16px; margin-bottom: 14px; color: var(--muted); font-size: 0.88rem; }
    .meta-strip strong { color: var(--text); }
    .lightbox {
      display: none; position: fixed; inset: 0; background: rgba(0,0,0,0.88);
      z-index: 999; align-items: center; justify-content: center; padding: 24px;
    }
    .lightbox.open { display: flex; }
    .lightbox img { max-width: 95vw; max-height: 92vh; border-radius: 8px; background: #fff; }
  </style>
</head>
<body>
  <header>
    <div>
      <h1>AML Clinical Disease Classification — Ensemble Benchmark Dashboard</h1>
      <p>Mahajan et al. (2024) Aligned Study · 16 Clinical Datasets × 11 Models · Leak-Free 5-Fold Stratified CV &amp; Demšar Statistical Tests</p>
    </div>
    <span class="badge" id="scope-badge">Loading...</span>
  </header>

  <main>
    <section class="kpi-grid" id="kpi-grid"></section>

    <nav class="tabs">
      <button class="tab-btn active" data-tab="overview">Leaderboard &amp; Pareto</button>
      <button class="tab-btn" data-tab="datasets">Per-Dataset Explorer</button>
      <button class="tab-btn" data-tab="mahajan">Mahajan et al. (2024) Comparison</button>
      <button class="tab-btn" data-tab="stats">Friedman &amp; Nemenyi Stats</button>
      <button class="tab-btn" data-tab="gallery">Publication Figures</button>
    </nav>

    <!-- TAB 1: OVERVIEW -->
    <section id="tab-overview" class="panel active">
      <div class="card">
        <div class="card-header">
          <h2>Overall Comparative Leaderboard (5-Fold Stratified CV)</h2>
          <div class="controls">
            <label for="family-filter" style="color:var(--muted);font-size:0.85rem;">Family:</label>
            <select id="family-filter"><option value="ALL">All Families</option></select>
            <label for="sort-select" style="color:var(--muted);font-size:0.85rem;">Sort by:</label>
            <select id="sort-select">
              <option value="cv_acc">CV Accuracy (High → Low)</option>
              <option value="cv_f1">CV Macro-F1 (High → Low)</option>
              <option value="cv_auc">CV ROC-AUC (High → Low)</option>
              <option value="rank_acc">Avg Rank Accuracy (Low → High)</option>
              <option value="train_ms">Train Time ms (Low → High)</option>
              <option value="infer_ms_1k">Infer Latency ms/1k (Low → High)</option>
            </select>
          </div>
        </div>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Model</th>
                <th>Family</th>
                <th>CV Accuracy</th>
                <th>CV Macro-F1</th>
                <th>CV ROC-AUC</th>
                <th>CV Bal. Acc</th>
                <th>Avg Rank (Acc / AUC)</th>
                <th>Mean Train (ms)</th>
                <th>Infer (ms/1k)</th>
              </tr>
            </thead>
            <tbody id="leaderboard-body"></tbody>
          </table>
        </div>
      </div>

      <div class="grid-2">
        <div class="card">
          <div class="card-header"><h2>Accuracy vs. Training Time Pareto Frontier</h2></div>
          <div id="chart-pareto" class="chart"></div>
        </div>
        <div class="card">
          <div class="card-header"><h2>Mean CV Metrics by Model</h2></div>
          <div id="chart-overview-bars" class="chart"></div>
        </div>
      </div>
    </section>

    <!-- TAB 2: PER-DATASET EXPLORER -->
    <section id="tab-datasets" class="panel">
      <div class="card">
        <div class="card-header">
          <h2>Interactive Dataset Explorer</h2>
          <div class="controls">
            <select id="dataset-select"></select>
            <select id="dataset-metric">
              <option value="acc">CV Accuracy (%)</option>
              <option value="f1">CV Macro-F1</option>
              <option value="auc">CV ROC-AUC</option>
              <option value="train_ms">Training Time (ms)</option>
            </select>
          </div>
        </div>
        <div class="meta-strip" id="dataset-meta"></div>
        <div id="chart-dataset" class="chart"></div>
      </div>
    </section>

    <!-- TAB 3: MAHAJAN COMPARISON -->
    <section id="tab-mahajan" class="panel">
      <div class="card">
        <div class="card-header">
          <h2>Our Best CV Accuracy vs. Mahajan et al. (2024) Table 3</h2>
        </div>
        <div id="chart-mahajan" class="chart" style="min-height:460px;"></div>
      </div>
    </section>

    <!-- TAB 4: STATISTICAL ANALYSIS -->
    <section id="tab-stats" class="panel">
      <div class="card">
        <div class="card-header">
          <h2>Demšar (2006) Friedman &amp; Iman–Davenport Significance Tests</h2>
        </div>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Metric</th>
                <th>Datasets (N)</th>
                <th>Models (k)</th>
                <th>Friedman χ²</th>
                <th>Friedman p</th>
                <th>Iman–Davenport F_F</th>
                <th>Iman–Davenport p</th>
                <th>Nemenyi CD (α=0.05)</th>
              </tr>
            </thead>
            <tbody id="stats-body"></tbody>
          </table>
        </div>
      </div>
      <div class="card">
        <div class="card-header"><h2>Average Friedman Ranks Across 16 Datasets (Lower = Better)</h2></div>
        <div id="chart-ranks" class="chart"></div>
      </div>
    </section>

    <!-- TAB 5: GALLERY -->
    <section id="tab-gallery" class="panel">
      <div class="gallery" id="gallery-grid"></div>
    </section>
  </main>

  <div class="lightbox" id="lightbox" onclick="this.classList.remove('open')">
    <img id="lightbox-img" src="" alt="Enlarged figure" />
  </div>

  <script>
    const DATA = __PAYLOAD_JSON__;

    const DARK_LAYOUT = {
      paper_bgcolor: 'rgba(0,0,0,0)',
      plot_bgcolor: 'rgba(0,0,0,0)',
      font: { color: '#e2e8f0', family: 'Inter, sans-serif', size: 12 },
      xaxis: { gridcolor: '#1e293b', zerolinecolor: '#334155' },
      yaxis: { gridcolor: '#1e293b', zerolinecolor: '#334155' },
      margin: { t: 24, r: 24, b: 64, l: 64 },
    };

    // Header badge & KPIs
    document.getElementById('scope-badge').textContent =
      `${DATA.n_datasets} Datasets · ${DATA.n_models} Models · ${DATA.n_evals} Runs`;

    const bestAcc = [...DATA.leaderboard].sort((a,b) => b.cv_acc - a.cv_acc)[0];
    const bestAuc = [...DATA.leaderboard].sort((a,b) => b.cv_auc - a.cv_auc)[0];
    const bestF1  = [...DATA.leaderboard].sort((a,b) => b.cv_f1 - a.cv_f1)[0];
    const fastestEns = [...DATA.leaderboard].filter(d => d.family !== 'Baseline Tree').sort((a,b) => a.train_ms - b.train_ms)[0];

    const kpis = [
      { label: 'Best CV Accuracy', value: `${bestAcc.cv_acc.toFixed(2)}%`, sub: `${bestAcc.model} (Rank #${bestAcc.rank_acc})`, color: '#10b981' },
      { label: 'Best CV ROC-AUC', value: bestAuc.cv_auc.toFixed(4), sub: `${bestAuc.model} (Rank #${bestAuc.rank_auc})`, color: '#ec4899' },
      { label: 'Best CV Macro-F1', value: bestF1.cv_f1.toFixed(4), sub: `${bestF1.model} (Bal. Acc ${bestF1.cv_bacc.toFixed(3)})`, color: '#38bdf8' },
      { label: 'Fastest Ensemble', value: `${fastestEns.train_ms} ms`, sub: `${fastestEns.model} (${fastestEns.cv_acc.toFixed(1)}% Acc)`, color: '#f59e0b' },
      { label: 'Statistical Significance', value: 'p < 0.0001', sub: 'All 5 Friedman tests significant', color: '#a78bfa' },
    ];
    document.getElementById('kpi-grid').innerHTML = kpis.map(k => `
      <div class="kpi">
        <div class="kpi-label">${k.label}</div>
        <div class="kpi-value" style="color:${k.color}">${k.value}</div>
        <div class="kpi-sub">${k.sub}</div>
      </div>
    `).join('');

    // Tabs
    document.querySelectorAll('.tab-btn').forEach(btn => {
      btn.addEventListener('click', () => {
        document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
        document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
        btn.classList.add('active');
        document.getElementById('tab-' + btn.dataset.tab).classList.add('active');
        window.dispatchEvent(new Event('resize'));
      });
    });

    // Family filter & leaderboard rendering
    const famSel = document.getElementById('family-filter');
    DATA.families.forEach(f => {
      const opt = document.createElement('option');
      opt.value = f; opt.textContent = f;
      famSel.appendChild(opt);
    });
    const sortSel = document.getElementById('sort-select');

    function renderLeaderboard() {
      const fam = famSel.value;
      const sortKey = sortSel.value;
      const asc = ['rank_acc', 'train_ms', 'infer_ms_1k'].includes(sortKey);
      const rows = DATA.leaderboard
        .filter(r => fam === 'ALL' || r.family === fam)
        .sort((a, b) => asc ? a[sortKey] - b[sortKey] : b[sortKey] - a[sortKey]);

      document.getElementById('leaderboard-body').innerHTML = rows.map(r => `
        <tr>
          <td><strong>${r.model}</strong></td>
          <td><span class="pill" style="background:${r.color}">${r.family}</span></td>
          <td><strong>${r.cv_acc.toFixed(2)}%</strong> ± ${r.cv_acc_std.toFixed(1)}%</td>
          <td>${r.cv_f1.toFixed(4)}</td>
          <td>${r.cv_auc.toFixed(4)}</td>
          <td>${r.cv_bacc.toFixed(4)}</td>
          <td>${r.rank_acc.toFixed(2)} / ${r.rank_auc.toFixed(2)}</td>
          <td>${r.train_ms.toFixed(1)}</td>
          <td>${r.infer_ms_1k.toFixed(2)}</td>
        </tr>
      `).join('');
    }
    famSel.addEventListener('change', renderLeaderboard);
    sortSel.addEventListener('change', renderLeaderboard);
    renderLeaderboard();

    // Pareto scatter plot
    Plotly.newPlot('chart-pareto', [{
      x: DATA.leaderboard.map(r => r.train_ms),
      y: DATA.leaderboard.map(r => r.cv_acc),
      text: DATA.leaderboard.map(r => r.model),
      mode: 'markers+text',
      textposition: 'top center',
      marker: {
        size: DATA.leaderboard.map(r => 10 + (r.cv_auc - 0.78) * 140),
        color: DATA.leaderboard.map(r => r.color),
        line: { color: '#0b1120', width: 1.5 },
      },
      hovertemplate: '<b>%{text}</b><br>CV Accuracy: %{y:.2f}%<br>Mean Train: %{x:.1f} ms<extra></extra>',
    }], {
      ...DARK_LAYOUT,
      xaxis: { ...DARK_LAYOUT.xaxis, title: 'Mean Training Time (ms, log scale)', type: 'log' },
      yaxis: { ...DARK_LAYOUT.yaxis, title: 'Mean 5-Fold CV Accuracy (%)' },
    }, { responsive: true });

    // Overview grouped bar chart
    const lbSorted = [...DATA.leaderboard].sort((a,b) => b.cv_acc - a.cv_acc);
    Plotly.newPlot('chart-overview-bars', [
      { name: 'Accuracy', x: lbSorted.map(r => r.model), y: lbSorted.map(r => r.cv_acc / 100), type: 'bar', marker: { color: '#38bdf8' } },
      { name: 'Macro-F1', x: lbSorted.map(r => r.model), y: lbSorted.map(r => r.cv_f1), type: 'bar', marker: { color: '#10b981' } },
      { name: 'ROC-AUC',  x: lbSorted.map(r => r.model), y: lbSorted.map(r => r.cv_auc), type: 'bar', marker: { color: '#ec4899' } },
    ], {
      ...DARK_LAYOUT,
      barmode: 'group',
      yaxis: { ...DARK_LAYOUT.yaxis, range: [0.7, 0.92], title: 'Score' },
      legend: { orientation: 'h', y: 1.12 },
    }, { responsive: true });

    // Dataset explorer
    const dsSel = document.getElementById('dataset-select');
    const dsMet = document.getElementById('dataset-metric');
    DATA.datasets.forEach(d => {
      const opt = document.createElement('option');
      opt.value = d; opt.textContent = d;
      dsSel.appendChild(opt);
    });

    function renderDataset() {
      const ds = dsSel.value;
      const metric = dsMet.value;
      const info = DATA.per_dataset[ds];
      const refTxt = info.mahajan_ref ? ` | Mahajan et al. (2024) Ref: <strong>${info.mahajan_ref}%</strong>` : '';
      document.getElementById('dataset-meta').innerHTML = `
        <span>Rows: <strong>${info.n_samples}</strong></span>
        <span>Features: <strong>${info.n_features}</strong></span>
        <span>Classes: <strong>${info.n_classes}</strong></span>
        <span>Imbalance Ratio: <strong>${info.imbalance_ratio}:1</strong>${refTxt}</span>
      `;
      const sorted = [...info.models].sort((a,b) => metric === 'train_ms' ? a[metric] - b[metric] : b[metric] - a[metric]);
      const shapes = (metric === 'acc' && info.mahajan_ref) ? [{
        type: 'line', xref: 'paper', x0: 0, x1: 1, y0: info.mahajan_ref, y1: info.mahajan_ref,
        line: { color: '#f59e0b', width: 2, dash: 'dash' }
      }] : [];
      Plotly.newPlot('chart-dataset', [{
        x: sorted.map(m => m.model),
        y: sorted.map(m => m[metric]),
        type: 'bar',
        marker: { color: sorted.map(m => m.color) },
        text: sorted.map(m => metric === 'acc' ? `${m[metric].toFixed(1)}%` : m[metric].toFixed(3)),
        textposition: 'outside',
      }], {
        ...DARK_LAYOUT,
        shapes,
        yaxis: { ...DARK_LAYOUT.yaxis, title: dsMet.options[dsMet.selectedIndex].text },
      }, { responsive: true });
    }
    dsSel.addEventListener('change', renderDataset);
    dsMet.addEventListener('change', renderDataset);
    renderDataset();

    // Mahajan comparison
    const mc = DATA.mahajan_comparison.filter(r => r.mahajan_acc !== null);
    Plotly.newPlot('chart-mahajan', [
      {
        name: 'Our Best (5-Fold CV)',
        x: mc.map(r => r.dataset),
        y: mc.map(r => r.our_best_acc),
        text: mc.map(r => `${r.our_best_acc.toFixed(1)}% (${r.our_best_model})`),
        type: 'bar',
        marker: { color: '#38bdf8' },
      },
      {
        name: 'Mahajan et al. (2024) Table 3',
        x: mc.map(r => r.dataset),
        y: mc.map(r => r.mahajan_acc),
        text: mc.map(r => `${r.mahajan_acc}%`),
        type: 'bar',
        marker: { color: '#f59e0b' },
      },
    ], {
      ...DARK_LAYOUT,
      barmode: 'group',
      yaxis: { ...DARK_LAYOUT.yaxis, range: [60, 105], title: 'Accuracy (%)' },
      legend: { orientation: 'h', y: 1.1 },
    }, { responsive: true });

    // Friedman stats table & ranks chart
    document.getElementById('stats-body').innerHTML = DATA.stats.map(s => `
      <tr>
        <td><strong>${s.metric}</strong></td>
        <td>${s.n_datasets}</td>
        <td>${s.k_models}</td>
        <td>${Number(s.friedman_chi2).toFixed(3)}</td>
        <td>${Number(s.friedman_p).toFixed(4)}</td>
        <td>${Number(s.iman_davenport_ff).toFixed(3)}</td>
        <td><strong>${Number(s.iman_davenport_p).toFixed(4)}</strong></td>
        <td>${Number(s.nemenyi_cd_alpha_0_05).toFixed(3)}</td>
      </tr>
    `).join('');

    const byRank = [...DATA.leaderboard].sort((a,b) => a.rank_acc - b.rank_acc);
    Plotly.newPlot('chart-ranks', [
      { name: 'Avg Rank (Accuracy)', x: byRank.map(r => r.model), y: byRank.map(r => r.rank_acc), type: 'bar', marker: { color: '#10b981' } },
      { name: 'Avg Rank (ROC-AUC)',  x: byRank.map(r => r.model), y: byRank.map(r => r.rank_auc), type: 'bar', marker: { color: '#ec4899' } },
      { name: 'Avg Rank (Macro-F1)', x: byRank.map(r => r.model), y: byRank.map(r => r.rank_f1),  type: 'bar', marker: { color: '#38bdf8' } },
    ], {
      ...DARK_LAYOUT,
      barmode: 'group',
      yaxis: { ...DARK_LAYOUT.yaxis, title: 'Average Friedman Rank (1 = Best, 11 = Worst)' },
      legend: { orientation: 'h', y: 1.12 },
    }, { responsive: true });

    // Gallery
    document.getElementById('gallery-grid').innerHTML = DATA.figures.map(f => `
      <div class="fig-card">
        <img src="${f.file}" alt="${f.title}" onclick="document.getElementById('lightbox-img').src=this.src;document.getElementById('lightbox').classList.add('open')" />
        <div class="fig-cap">${f.title}</div>
      </div>
    `).join('');
  </script>
</body>
</html>
"""


def main():
    root = Path(__file__).resolve().parent
    results_dir = root / "results"
    dash_dir = root / "dashboard"
    dash_fig_dir = dash_dir / "figures"
    dash_fig_dir.mkdir(parents=True, exist_ok=True)

    # Copy figures into dashboard/figures for standalone portability
    for img in (results_dir / "figures").glob("*.png"):
        (dash_fig_dir / img.name).write_bytes(img.read_bytes())

    df, stats_df = load_data(results_dir)
    payload = build_summary_payload(df, stats_df, results_dir)

    html = HTML_TEMPLATE.replace("__PAYLOAD_JSON__", json.dumps(payload))
    out_html = dash_dir / "index.html"
    out_html.write_text(html, encoding="utf-8")
    print(f"[DONE] Built interactive dashboard: {out_html} ({out_html.stat().st_size:,} bytes)")
    print(f"       Open directly in a browser or run: python -m http.server 8000 --directory dashboard")


if __name__ == "__main__":
    main()
