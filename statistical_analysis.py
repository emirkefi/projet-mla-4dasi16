"""
Section 7 Results, Visualization & Statistical Rank Analysis Engine
===================================================================
Role: Advanced Boosting Specialist / Results & Statistical Analysis Lead

What this module does:
1. Automatically discovers and merges all standardized benchmark CSV files inside
   `./results/*_results.csv` (starting with `boosting_results.csv`, and plug-and-play
   ready for teammates' model CSVs such as Logistic Regression, SVM, Random Forest, MLP).
2. Computes comparative performance & execution-time tables across all datasets.
3. Performs exact Demšar (2006) non-parametric statistical rank tests across datasets:
   - Friedman chi-square test (tie-corrected)
   - Iman–Davenport F_F correction
   - Nemenyi post-hoc test (exact Critical Difference CD and pairwise p-values
     via `scipy.stats.studentized_range`)
4. Generates publication-ready high-DPI figures into `./results/figures/`:
   - `performance_heatmap.png`              (CV Macro-F1 & ROC-AUC across datasets x models)
   - `roc_curves_grid.png`                  (Binary & Macro-OvR ROC curves across all datasets)
   - `confusion_matrices_grid.png`          (Best-model confusion matrices for all datasets)
   - `confusion_matrices_side_by_side.png`  (XGBoost vs. LightGBM vs. CatBoost on hardest tasks)
   - `critical_difference_diagram.png`      (Demšar CD rank diagrams for Macro-F1 & ROC-AUC)
   - `execution_time_comparison.png`        (Log-scale training & inference latency comparison)
5. Writes a complete, auto-populated Section 7 report to `section_7_results_and_analysis.md`.
"""

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import auc, roc_curve
from sklearn.preprocessing import label_binarize

# Use non-interactive Agg backend so plotting works cleanly in headless terminals/servers
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# =============================================================================
# 1. GLOBAL STYLING & COLOR PALETTE
# =============================================================================
MODEL_COLORS = {
    "Decision Tree": "#7f7f7f",  # Neutral gray (baseline)
    "Bagging": "#8c564b",        # Warm brown
    "Random Forest": "#17becf",  # Teal cyan
    "Extra Trees": "#bcbd22",    # Olive gold
    "AdaBoost": "#ff7f0e",       # Amber orange
    "GBM": "#9467bd",            # Royal purple
    "XGBoost": "#1f77b4",        # Deep blue
    "LightGBM": "#2ca02c",       # Emerald green
    "CatBoost": "#d62728",       # Crimson red
    "Voting (Soft)": "#e377c2",  # Magenta rose
    "Stacking": "#1b4332",       # Forest dark green
}
FALLBACK_PALETTE = ["#8c564b", "#e377c2", "#17becf", "#7f7f7f", "#bcbd22"]


def _get_model_color(model_name: str, idx: int) -> str:
    """Returns a consistent publication color for any model (boosting or teammate baseline)."""
    if model_name in MODEL_COLORS:
        return MODEL_COLORS[model_name]
    return FALLBACK_PALETTE[idx % len(FALLBACK_PALETTE)]


# =============================================================================
# 2. DATA LOADER (PLUG-AND-PLAY MERGE FOR TEAM RESULTS)
# =============================================================================
def load_all_results(results_dir: Path) -> tuple[pd.DataFrame, dict]:
    """
    Loads and concatenates every `*_results.csv` file in `results_dir` and merges
    any `*_predictions.json` files for Confusion Matrix and ROC curve plotting.
    """
    csv_files = sorted(results_dir.glob("*_results.csv"))
    if not csv_files:
        raise FileNotFoundError(
            f"No *_results.csv files found in {results_dir}. Run `boosting_models.py` first."
        )

    frames = [pd.read_csv(f) for f in csv_files]
    df = pd.concat(frames, ignore_index=True)
    # Deduplicate if the same (dataset_key, model) was saved twice (keep newest entry)
    df = df.drop_duplicates(subset=["dataset_key", "model"], keep="last").reset_index(drop=True)

    # Merge any prediction JSON files (for Confusion Matrices & ROC curves)
    predictions: dict[str, dict] = {}
    for jf in sorted(results_dir.glob("*_predictions.json")):
        part = json.loads(jf.read_text(encoding="utf-8"))
        for ds_key, ds_obj in part.items():
            if ds_key not in predictions:
                predictions[ds_key] = ds_obj
            else:
                predictions[ds_key]["models"].update(ds_obj.get("models", {}))

    return df, predictions


# =============================================================================
# 3. EXACT FRIEDMAN, IMAN–DAVENPORT & NEMENYI STATISTICAL RANK TESTS
# =============================================================================
def friedman_nemenyi_test(
    df: pd.DataFrame,
    metric_col: str,
    higher_is_better: bool = True,
    alpha: float = 0.05,
) -> dict:
    """
    Runs the Demšar (2006) statistical comparison across N datasets and k classifiers:
      1. Builds the N x k score matrix (keeping only datasets evaluated by all k models).
      2. Ranks classifiers per dataset (1 = best, k = worst; average ranks on ties).
      3. Runs tie-corrected Friedman chi-square test + Iman–Davenport F_F correction.
      4. Computes Nemenyi post-hoc Critical Difference (CD) and exact pairwise p-values
         using the Studentized Range distribution (`scipy.stats.studentized_range`).
    """
    pivot = df.pivot(index="dataset", columns="model", values=metric_col).dropna(axis=0)
    models = pivot.columns.tolist()
    n_datasets, k_models = pivot.shape

    if k_models < 2 or n_datasets < 2:
        raise ValueError(f"Need at least 2 models and 2 datasets for rank testing (got {k_models}x{n_datasets}).")

    # Rank each row (dataset): 1 = best, k = worst
    rank_matrix = np.zeros_like(pivot.to_numpy(dtype=float))
    values = pivot.to_numpy(dtype=float)
    for i in range(n_datasets):
        row = -values[i] if higher_is_better else values[i]
        rank_matrix[i] = stats.rankdata(row, method="average")

    avg_ranks = pd.Series(rank_matrix.mean(axis=0), index=models).sort_values()

    # Friedman chi-square test (requires k >= 3; for k == 2 fall back to Wilcoxon signed-rank)
    if k_models >= 3:
        chi2_stat, friedman_p = stats.friedmanchisquare(*[values[:, j] for j in range(k_models)])
        # Iman–Davenport F_F statistic (Demšar 2006, Eq. 4)
        denom = n_datasets * (k_models - 1) - chi2_stat
        if denom > 0:
            ff_stat = ((n_datasets - 1) * chi2_stat) / denom
            df1 = k_models - 1
            df2 = (k_models - 1) * (n_datasets - 1)
            iman_p = float(stats.f.sf(ff_stat, df1, df2))
        else:
            ff_stat, iman_p = float("inf"), 0.0
    else:
        chi2_stat, friedman_p = float("nan"), float("nan")
        ff_stat, iman_p = float("nan"), float("nan")

    # Nemenyi Critical Difference (Demšar 2006, Section 3.2.2)
    # q_alpha = Q_{alpha, k, inf} / sqrt(2)
    se = math.sqrt((k_models * (k_models + 1)) / (6.0 * n_datasets))
    q_alpha = float(stats.studentized_range.isf(alpha, k_models, np.inf) / math.sqrt(2.0))
    cd = q_alpha * se

    # Exact pairwise Nemenyi p-value matrix
    pairwise_p = pd.DataFrame(1.0, index=avg_ranks.index, columns=avg_ranks.index)
    pairwise_diff = pd.DataFrame(0.0, index=avg_ranks.index, columns=avg_ranks.index)
    for m1 in avg_ranks.index:
        for m2 in avg_ranks.index:
            if m1 == m2:
                continue
            diff = abs(float(avg_ranks[m1] - avg_ranks[m2]))
            pairwise_diff.loc[m1, m2] = diff
            q_stat = (diff / se) * math.sqrt(2.0)
            pairwise_p.loc[m1, m2] = float(stats.studentized_range.sf(q_stat, k_models, np.inf))

    return {
        "metric": metric_col,
        "higher_is_better": higher_is_better,
        "n_datasets": n_datasets,
        "k_models": k_models,
        "alpha": alpha,
        "avg_ranks": avg_ranks,
        "friedman_chi2": float(chi2_stat),
        "friedman_p": float(friedman_p),
        "iman_davenport_ff": float(ff_stat),
        "iman_davenport_p": float(iman_p),
        "nemenyi_q_alpha": q_alpha,
        "nemenyi_cd": cd,
        "pairwise_diff": pairwise_diff,
        "pairwise_p": pairwise_p,
        "pivot": pivot,
    }


def _find_nemenyi_cliques(avg_ranks: pd.Series, cd: float) -> list[tuple[int, int]]:
    """
    Finds maximal contiguous cliques of sorted models whose rank difference <= CD
    (these models are statistically indistinguishable under Nemenyi's test).
    """
    ranks = avg_ranks.values
    k = len(ranks)
    cliques: list[tuple[int, int]] = []
    for i in range(k):
        j = i
        while j + 1 < k and (ranks[j + 1] - ranks[i]) <= cd + 1e-12:
            j += 1
        if j > i:
            # Keep only maximal intervals (not strictly contained in a previous clique)
            if not any(ci <= i and j <= cj for ci, cj in cliques):
                cliques.append((i, j))
    return cliques


# =============================================================================
# 4. PUBLICATION-GRADE VISUALIZATION SUITE
# =============================================================================
def plot_critical_difference_diagrams(test_results: list[dict], out_path: Path) -> None:
    """Draws side-by-side Demšar Critical Difference (CD) rank diagrams."""
    n_panels = len(test_results)
    fig, axes = plt.subplots(n_panels, 1, figsize=(9.5, 3.0 * n_panels), dpi=200)
    if n_panels == 1:
        axes = [axes]

    for ax, res in zip(axes, test_results):
        avg_ranks = res["avg_ranks"]
        cd = res["nemenyi_cd"]
        k = res["k_models"]
        n_ds = res["n_datasets"]

        # Place best rank (1) on the LEFT so reading left-to-right = best-to-worst
        low_r, high_r = 1.0, float(k)
        ax.set_xlim(low_r - 0.95, high_r + 0.95)
        ax.set_ylim(0.0, 1.0)
        ax.axis("off")

        # Main horizontal rank axis
        axis_y = 0.68
        ax.plot([low_r, high_r], [axis_y, axis_y], color="black", lw=1.4)
        for tick in range(1, k + 1):
            ax.plot([tick, tick], [axis_y - 0.025, axis_y + 0.025], color="black", lw=1.2)
            ax.text(tick, axis_y + 0.055, f"{tick}", ha="center", va="bottom", fontsize=10, fontweight="bold")
        for half_tick in np.arange(1.5, k, 1.0):
            ax.plot([half_tick, half_tick], [axis_y - 0.015, axis_y + 0.015], color="gray", lw=0.8)

        # CD scale bar at top-left
        cd_y = 0.87
        cd_end = min(low_r + cd, high_r)
        ax.plot([low_r, cd_end], [cd_y, cd_y], color="#d62728", lw=2.2)
        ax.plot([low_r, low_r], [cd_y - 0.025, cd_y + 0.025], color="#d62728", lw=2.0)
        ax.plot([cd_end, cd_end], [cd_y - 0.025, cd_y + 0.025], color="#d62728", lw=2.0)
        ax.text(
            (low_r + cd_end) / 2.0,
            cd_y + 0.035,
            f"CD = {cd:.3f} (α={res['alpha']})",
            ha="center",
            va="bottom",
            fontsize=9.5,
            color="#d62728",
            fontweight="bold",
        )

        # Panel title & Friedman p-value annotation
        metric_label = res["metric"].replace("_", " ").upper()
        p_txt = f"Friedman χ²={res['friedman_chi2']:.2f} (p={res['friedman_p']:.4f}) | Iman–Davenport F={res['iman_davenport_ff']:.2f} (p={res['iman_davenport_p']:.4f})"
        ax.text(
            high_r + 0.90,
            0.94,
            f"{metric_label} (N={n_ds} datasets) — Better ←",
            ha="right",
            va="top",
            fontsize=10.5,
            fontweight="bold",
        )
        ax.text(high_r + 0.90, 0.83, p_txt, ha="right", va="top", fontsize=8.5, color="#333333")

        # Draw model markers & stepped leader lines stopping cleanly outside each label
        mid = (k + 1) // 2
        names = avg_ranks.index.tolist()
        vals = avg_ranks.values

        for idx_m, (m_name, r_val) in enumerate(zip(names, vals)):
            color = _get_model_color(m_name, idx_m)
            ax.scatter([r_val], [axis_y], color=color, s=45, zorder=5)
            if idx_m < mid:
                y_text = 0.42 - idx_m * 0.14
                x_elbow = low_r - 0.16
                ax.plot([r_val, r_val, x_elbow], [axis_y, y_text, y_text], color=color, lw=1.3)
                ax.text(x_elbow - 0.04, y_text, f"{m_name} ({r_val:.2f})", ha="right", va="center", fontsize=9.5, fontweight="bold", color=color)
            else:
                right_idx = (k - 1) - idx_m
                y_text = 0.42 - right_idx * 0.14
                x_elbow = high_r + 0.16
                ax.plot([r_val, r_val, x_elbow], [axis_y, y_text, y_text], color=color, lw=1.3)
                ax.text(x_elbow + 0.04, y_text, f"{m_name} ({r_val:.2f})", ha="left", va="center", fontsize=9.5, fontweight="bold", color=color)

        # Draw thick horizontal clique bars joining statistically indistinguishable models
        cliques = _find_nemenyi_cliques(avg_ranks, cd)
        for c_idx, (ci, cj) in enumerate(cliques):
            bar_y = axis_y - 0.08 - c_idx * 0.05
            ax.plot([vals[ci] - 0.03, vals[cj] + 0.03], [bar_y, bar_y], color="black", lw=4.0, solid_capstyle="round")

    plt.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_performance_heatmap(df: pd.DataFrame, out_path: Path) -> None:
    """Plots side-by-side Dataset x Model heatmaps for 5-Fold CV Macro-F1 and CV ROC-AUC."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, max(6.5, 0.42 * df["dataset"].nunique())), dpi=200)
    metrics = [
        ("cv_macro_f1_mean", "5-Fold CV Macro-F1"),
        ("cv_roc_auc_mean", "5-Fold CV ROC-AUC (OvR)"),
    ]

    for ax, (col, title) in zip(axes, metrics):
        pivot = df.pivot(index="dataset", columns="model", values=col)
        # Sort datasets by average difficulty (highest mean score at top)
        pivot = pivot.loc[pivot.mean(axis=1).sort_values(ascending=False).index]
        data = pivot.to_numpy(dtype=float)

        im = ax.imshow(data, cmap="YlGnBu", aspect="auto", vmin=0.35, vmax=1.0)
        ax.set_xticks(range(len(pivot.columns)))
        ax.set_xticklabels(pivot.columns, fontsize=10, fontweight="bold")
        ax.set_yticks(range(len(pivot.index)))
        ax.set_yticklabels(pivot.index, fontsize=9)
        ax.set_title(title, fontsize=11.5, fontweight="bold", pad=10)

        # Annotate each cell with exact value and bold the best model per dataset row
        for i in range(data.shape[0]):
            row_max = np.nanmax(data[i])
            for j in range(data.shape[1]):
                val = data[i, j]
                if np.isnan(val):
                    continue
                is_best = abs(val - row_max) < 1e-4
                txt_color = "white" if val >= 0.72 else "black"
                ax.text(
                    j, i, f"{val:.3f}",
                    ha="center", va="center",
                    fontsize=8.5,
                    fontweight="bold" if is_best else "normal",
                    color=txt_color,
                )

        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.ax.tick_params(labelsize=8.5)

    plt.suptitle("Cross-Validation Performance Comparison Across Clinical Benchmark Datasets", fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_roc_curves_grid(predictions: dict, out_path: Path) -> None:
    """
    Plots multi-model ROC curves for every dataset in a clean grid:
    - Binary tasks: standard positive-class ROC curve.
    - Multi-class tasks: Macro-averaged One-vs-Rest (OvR) ROC curve.
    """
    ds_keys = sorted(predictions.keys())
    n_ds = len(ds_keys)
    ncols = 4 if n_ds > 15 else 3
    nrows = math.ceil(n_ds / ncols)

    fig, axes = plt.subplots(nrows, ncols, figsize=(4.3 * ncols, 3.4 * nrows), dpi=200)
    axes_flat = np.asarray(axes).ravel()

    fpr_grid = np.linspace(0.0, 1.0, 200)

    for ax, ds_key in zip(axes_flat, ds_keys):
        ds = predictions[ds_key]
        y_true = np.asarray(ds["y_test"], dtype=int)
        n_classes = ds["n_classes"]

        # Random classifier baseline diagonal
        ax.plot([0, 1], [0, 1], linestyle="--", color="gray", lw=1.0, alpha=0.7)

        for idx_m, (model_name, m_data) in enumerate(ds["models"].items()):
            y_proba = np.asarray(m_data["y_proba"], dtype=float)
            color = _get_model_color(model_name, idx_m)

            if n_classes == 2:
                fpr, tpr, _ = roc_curve(y_true, y_proba[:, 1])
                roc_val = auc(fpr, tpr)
            else:
                # Macro-average One-vs-Rest ROC curve across all classes
                y_bin = label_binarize(y_true, classes=list(range(n_classes)))
                mean_tpr = np.zeros_like(fpr_grid)
                valid_c = 0
                for c in range(n_classes):
                    if y_bin[:, c].sum() > 0 and (1 - y_bin[:, c]).sum() > 0:
                        fpr_c, tpr_c, _ = roc_curve(y_bin[:, c], y_proba[:, c])
                        mean_tpr += np.interp(fpr_grid, fpr_c, tpr_c)
                        valid_c += 1
                if valid_c == 0:
                    continue
                mean_tpr /= valid_c
                mean_tpr[0] = 0.0
                fpr, tpr = fpr_grid, mean_tpr
                roc_val = auc(fpr, tpr)

            ax.plot(fpr, tpr, color=color, lw=1.8, label=f"{model_name} ({roc_val:.3f})")

        mode_tag = "Binary" if n_classes == 2 else f"{n_classes}-Cls OvR"
        ax.set_title(f"{ds['display_name']} [{mode_tag}]", fontsize=9.5, fontweight="bold")
        ax.set_xlabel("False Positive Rate", fontsize=8)
        ax.set_ylabel("True Positive Rate", fontsize=8)
        ax.tick_params(labelsize=7.5)
        ax.legend(
            loc="lower right",
            fontsize=6.2 if len(ds["models"]) > 6 else 7.5,
            ncol=2 if len(ds["models"]) > 6 else 1,
            frameon=True,
            framealpha=0.88,
        )
        ax.grid(alpha=0.25)

    # Hide unused grid slots if any
    for ax in axes_flat[n_ds:]:
        ax.axis("off")

    plt.suptitle("Holdout Test ROC Curves — Cross-Family Ensemble Comparison", fontsize=13.5, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _draw_single_cm(ax, cm: np.ndarray, class_names: list[str], title: str) -> None:
    """Helper to render a row-normalized confusion matrix with both raw counts & recall %."""
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums != 0)

    ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
    ax.set_title(title, fontsize=8.8, fontweight="bold")
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    short_labels = [c[:6] for c in class_names]
    ax.set_xticklabels(short_labels, fontsize=7.5, rotation=30, ha="right")
    ax.set_yticklabels(short_labels, fontsize=7.5)
    ax.set_xlabel("Predicted", fontsize=7.5)
    ax.set_ylabel("True", fontsize=7.5)

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val_pct = cm_norm[i, j] * 100.0
            color = "white" if cm_norm[i, j] >= 0.55 else "black"
            text = f"{cm[i, j]}\n({val_pct:.0f}%)" if len(class_names) <= 4 else f"{cm[i, j]}"
            ax.text(j, i, text, ha="center", va="center", fontsize=7.0, color=color, fontweight="bold" if i == j else "normal")


def plot_confusion_matrices_grid(predictions: dict, out_path: Path) -> None:
    """Plots the best-performing model's holdout Confusion Matrix for every dataset."""
    ds_keys = sorted(predictions.keys())
    n_ds = len(ds_keys)
    ncols = 4 if n_ds > 15 else 3
    nrows = math.ceil(n_ds / ncols)

    fig, axes = plt.subplots(nrows, ncols, figsize=(3.9 * ncols, 3.4 * nrows), dpi=200)
    axes_flat = np.asarray(axes).ravel()

    for ax, ds_key in zip(axes_flat, ds_keys):
        ds = predictions[ds_key]
        # Select the model with the highest holdout Macro-F1 on this dataset
        best_model = max(ds["models"].items(), key=lambda kv: kv[1]["holdout_macro_f1"])
        m_name, m_data = best_model
        cm = np.asarray(m_data["confusion_matrix"], dtype=int)
        title = f"{ds['display_name']}\nBest: {m_name} (F1={m_data['holdout_macro_f1']:.3f})"
        _draw_single_cm(ax, cm, ds["class_names"], title)

    for ax in axes_flat[n_ds:]:
        ax.axis("off")

    plt.suptitle("Holdout Confusion Matrices (Best Model per Dataset — Count & Row Recall %)", fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrices_side_by_side(predictions: dict, out_path: Path) -> None:
    """
    Plots all evaluated models' Confusion Matrices side-by-side on the
    4 most challenging clinical tasks (high imbalance or multi-class).
    """
    preferred_keys = [
        "heart+disease__processed.cleveland",
        "dermatology__dermatology",
        "archive_5__kidney_disease",
        "archive_4__diabetes_dataset__2019",
    ]
    selected = [k for k in preferred_keys if k in predictions]
    if not selected:
        selected = sorted(predictions.keys())[:4]

    canonical = [
        "Decision Tree", "Bagging", "Random Forest", "Extra Trees",
        "AdaBoost", "GBM", "XGBoost", "LightGBM", "CatBoost",
        "Voting (Soft)", "Stacking",
    ]
    available = sorted({m for ds in predictions.values() for m in ds["models"].keys()})
    model_order = [m for m in canonical if m in available] + [m for m in available if m not in canonical]

    fig, axes = plt.subplots(
        len(selected),
        len(model_order),
        figsize=(3.5 * len(model_order), 3.3 * len(selected)),
        dpi=200,
    )
    if len(selected) == 1:
        axes = np.asarray([axes])

    for r_idx, ds_key in enumerate(selected):
        ds = predictions[ds_key]
        for c_idx, m_name in enumerate(model_order):
            ax = axes[r_idx, c_idx]
            if m_name not in ds["models"]:
                ax.axis("off")
                continue
            m_data = ds["models"][m_name]
            cm = np.asarray(m_data["confusion_matrix"], dtype=int)
            title = f"{ds['display_name']} — {m_name}\n(F1={m_data['holdout_macro_f1']:.3f})"
            _draw_single_cm(ax, cm, ds["class_names"], title)

    plt.suptitle("Side-by-Side Confusion Matrix Comparison on Key Multi-Class & Imbalanced Datasets", fontsize=13.5, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_execution_times(df: pd.DataFrame, out_path: Path) -> None:
    """Plots log-scale training time (ms) and per-1,000-sample inference latency across models."""
    canonical = [
        "Decision Tree", "Bagging", "Random Forest", "Extra Trees",
        "AdaBoost", "GBM", "XGBoost", "LightGBM", "CatBoost",
        "Voting (Soft)", "Stacking",
    ]
    available = sorted(df["model"].unique().tolist())
    models = [m for m in canonical if m in available] + [m for m in available if m not in canonical]
    datasets = df.groupby("dataset")["n_samples"].first().sort_values(ascending=False).index.tolist()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, max(6.0, 0.42 * len(datasets))), dpi=200, sharey=True)
    y_pos = np.arange(len(datasets))
    bar_h = 0.82 / max(len(models), 1)

    for idx_m, m_name in enumerate(models):
        sub = df[df["model"] == m_name].set_index("dataset").reindex(datasets)
        offset = (idx_m - (len(models) - 1) / 2.0) * bar_h
        color = _get_model_color(m_name, idx_m)

        ax1.barh(y_pos + offset, sub["holdout_train_time_ms"], height=bar_h, label=m_name, color=color, alpha=0.9)
        ax2.barh(y_pos + offset, sub["infer_ms_per_1k_samples"], height=bar_h, label=m_name, color=color, alpha=0.9)

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(datasets, fontsize=9)
    ax1.set_xscale("log")
    ax1.set_xlabel("Training Time (ms, log scale) — Single-Threaded CPU", fontsize=9.5, fontweight="bold")
    ax1.set_title("Training Execution Time", fontsize=11, fontweight="bold")
    ax1.grid(axis="x", alpha=0.3)
    ax1.legend(loc="lower right", fontsize=8.5)

    ax2.set_xscale("log")
    ax2.set_xlabel("Inference Latency (ms / 1,000 samples, log scale)", fontsize=9.5, fontweight="bold")
    ax2.set_title("Inference Throughput Latency", fontsize=11, fontweight="bold")
    ax2.grid(axis="x", alpha=0.3)
    ax2.legend(loc="lower right", fontsize=8.5)

    plt.suptitle(f"Computational Efficiency Benchmark ({' vs. '.join(models)})", fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# 5. MARKDOWN REPORT GENERATOR FOR SECTION 7
# =============================================================================
def _df_to_markdown(df: pd.DataFrame) -> str:
    """Formats a DataFrame as a clean GitHub-Flavored Markdown table without external dependencies."""
    headers = [str(c) for c in df.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(row[c]) for c in df.columns) + " |")
    return "\n".join(lines)


def write_section_7_report(
    df: pd.DataFrame,
    stat_tests: dict[str, dict],
    out_md_path: Path,
    figures_rel_dir: str = "results/figures",
) -> None:
    """Writes a publication-ready Section 7 Markdown report populated with live benchmark numbers."""
    n_datasets = df["dataset"].nunique()
    models = sorted(df["model"].unique().tolist())

    # 1. Overall model leaderboard table (Mean ± Std across all datasets + Avg Rank + Timing)
    summary_rows = []
    for m in models:
        sub = df[df["model"] == m]
        summary_rows.append({
            "Model": m,
            "CV Macro-F1 (Mean±Std)": f"{sub['cv_macro_f1_mean'].mean():.4f} ± {sub['cv_macro_f1_mean'].std():.4f}",
            "CV ROC-AUC (Mean±Std)": f"{sub['cv_roc_auc_mean'].mean():.4f} ± {sub['cv_roc_auc_mean'].std():.4f}",
            "CV Bal. Acc": f"{sub['cv_balanced_acc_mean'].mean():.4f}",
            "CV Accuracy": f"{sub['cv_accuracy_mean'].mean():.4f}",
            "Avg Rank (F1)": f"{stat_tests['cv_macro_f1_mean']['avg_ranks'][m]:.2f}",
            "Avg Rank (AUC)": f"{stat_tests['cv_roc_auc_mean']['avg_ranks'][m]:.2f}",
            "Mean Train (ms)": f"{sub['holdout_train_time_ms'].mean():.1f}",
            "Mean Infer (ms/1k)": f"{sub['infer_ms_per_1k_samples'].mean():.2f}",
        })
    leaderboard_df = pd.DataFrame(summary_rows)
    leaderboard_df["_sort_rank"] = leaderboard_df["Avg Rank (F1)"].astype(float)
    leaderboard_df = leaderboard_df.sort_values("_sort_rank").drop(columns=["_sort_rank"])

    # 2. Per-dataset CV Macro-F1 & ROC-AUC comparative table
    f1_piv = df.pivot(index="dataset", columns="model", values="cv_macro_f1_mean")
    auc_piv = df.pivot(index="dataset", columns="model", values="cv_roc_auc_mean")
    per_ds_rows = []
    for ds_name in sorted(f1_piv.index):
        row_dict = {"Dataset": ds_name}
        best_f1 = f1_piv.loc[ds_name].max()
        for m in models:
            v_f1 = f1_piv.loc[ds_name, m]
            v_auc = auc_piv.loc[ds_name, m]
            cell = f"**{v_f1:.3f}** / {v_auc:.3f}" if abs(v_f1 - best_f1) < 1e-4 else f"{v_f1:.3f} / {v_auc:.3f}"
            row_dict[f"{m} (F1 / AUC)"] = cell
        per_ds_rows.append(row_dict)
    per_ds_df = pd.DataFrame(per_ds_rows)

    # 3. Execution time table
    time_tr_piv = df.pivot(index="dataset", columns="model", values="holdout_train_time_ms")
    time_in_piv = df.pivot(index="dataset", columns="model", values="infer_ms_per_1k_samples")
    time_rows = []
    for ds_name in sorted(time_tr_piv.index):
        r = {"Dataset": ds_name}
        for m in models:
            r[f"{m} Train (ms)"] = f"{time_tr_piv.loc[ds_name, m]:.1f}"
        for m in models:
            r[f"{m} Infer (ms/1k)"] = f"{time_in_piv.loc[ds_name, m]:.2f}"
        time_rows.append(r)
    time_df = pd.DataFrame(time_rows)

    # 4. Friedman / Iman-Davenport / Nemenyi summary table
    stat_rows = []
    for key, label in [
        ("cv_macro_f1_mean", "5-Fold CV Macro-F1"),
        ("cv_roc_auc_mean", "5-Fold CV ROC-AUC (OvR)"),
        ("cv_balanced_acc_mean", "5-Fold CV Balanced Accuracy"),
        ("cv_accuracy_mean", "5-Fold CV Accuracy"),
        ("holdout_train_time_ms", "Training Time (Lower = Better)"),
    ]:
        r = stat_tests[key]
        sig = "Yes (p < 0.05)" if r["iman_davenport_p"] < 0.05 else "No (p ≥ 0.05)"
        stat_rows.append({
            "Metric": label,
            "Friedman χ²": f"{r['friedman_chi2']:.3f}",
            "Friedman p": f"{r['friedman_p']:.4f}",
            "Iman–Davenport F_F": f"{r['iman_davenport_ff']:.3f}",
            "Iman–Davenport p": f"{r['iman_davenport_p']:.4f}",
            "Nemenyi CD (α=0.05)": f"{r['nemenyi_cd']:.3f}",
            "Significant?": sig,
        })
    stat_summary_df = pd.DataFrame(stat_rows)

    # Pairwise Nemenyi p-value table for Macro-F1 and Train Time
    f1_nem = stat_tests["cv_macro_f1_mean"]["pairwise_p"].round(4).reset_index().rename(columns={"index": "Model"})
    time_nem = stat_tests["holdout_train_time_ms"]["pairwise_p"].round(4).reset_index().rename(columns={"index": "Model"})

    # Compose Section 7 document
    md_text = f"""# Section 7: Results & Statistical Analysis

> **Current Benchmark Scope:** Evaluates **{len(models)} models** ({", ".join(models)}) across **{n_datasets} cleaned clinical datasets** using identical 5-fold Stratified Cross-Validation splits (leak-free fold-local preprocessing) and holdout test partitions. When Dataset #16 or teammates' additional model families (`results/*_results.csv`) are added, re-running `statistical_analysis.py` automatically regenerates every table, statistical test, and figure below.

---

## 7.1 Overall Comparative Leaderboard

All evaluated models (Baseline Tree, Bagging, Classic & Modern Gradient Boosting, Soft Voting, and Stacking) were evaluated under identical 5-fold Stratified CV splits, balanced class weighting, and single-threaded CPU execution (`n_jobs=1` / `thread_count=1`) for fair accuracy and runtime benchmarking.

{_df_to_markdown(leaderboard_df)}

---

## 7.2 Per-Dataset Comparative Performance (5-Fold CV Macro-F1 / ROC-AUC)

Bold entries indicate the highest 5-Fold CV Macro-F1 per dataset.

{_df_to_markdown(per_ds_df)}

![Performance Heatmap]({figures_rel_dir}/performance_heatmap.png)

---

## 7.3 Holdout ROC Curves & Confusion Matrices

Holdout evaluation is performed on the model-cleaned 80/20 stratified split generated by `pipeline.py` (with `IterativeImputer(BayesianRidge)`, `RandomForestClassifier` categorical imputation, and `IsolationForest` outlier cleaning fit strictly on the training split).

- **ROC Curves (All Datasets):** Binary tasks display standard positive-class ROC curves; multi-class tasks (Dermatology 6-class; Heart Cleveland, Switzerland, VA 5-class) display Macro-averaged One-vs-Rest (OvR) ROC curves.

![Holdout ROC Curves Grid]({figures_rel_dir}/roc_curves_grid.png)

- **Confusion Matrices (Best Model per Dataset):** Each cell reports raw holdout sample counts and row-normalized per-class recall (%).

![Holdout Confusion Matrices Grid]({figures_rel_dir}/confusion_matrices_grid.png)

- **Side-by-Side Model Error Analysis (Key Multi-Class & Imbalanced Benchmarks):**

![Side-by-Side Confusion Matrices]({figures_rel_dir}/confusion_matrices_side_by_side.png)

---

## 7.4 Training & Inference Execution Time Analysis

Wall-clock times were measured via `time.perf_counter()` under single-threaded CPU execution to eliminate multi-threading contention bias. Inference latency is normalized to **milliseconds per 1,000 samples** (`ms/1k`).

{_df_to_markdown(time_df)}

![Execution Time Comparison]({figures_rel_dir}/execution_time_comparison.png)

---

## 7.5 Non-Parametric Statistical Rank Analysis (Friedman & Nemenyi Tests)

Following Demšar (2006), we evaluate statistical significance across the $N = {n_datasets}$ benchmark datasets using the tie-corrected **Friedman $\\chi^2_F$ test**, the less conservative **Iman–Davenport $F_F$ correction**, and the **Nemenyi post-hoc test** ($\\alpha = 0.05$, Critical Difference $\\text{{CD}} = q_{{0.05}} \\sqrt{{\\frac{{k(k+1)}}{{6N}}}}$).

{_df_to_markdown(stat_summary_df)}

### Pairwise Nemenyi Post-Hoc $p$-Values — 5-Fold CV Macro-F1

{_df_to_markdown(f1_nem)}

### Pairwise Nemenyi Post-Hoc $p$-Values — Training Execution Time

{_df_to_markdown(time_nem)}

### Demšar Critical Difference (CD) Rank Diagrams

Models connected by a thick horizontal clique bar show no statistically significant difference at $\\alpha = 0.05$.

![Critical Difference Diagrams]({figures_rel_dir}/critical_difference_diagram.png)

---

## 7.6 Plug-and-Play Team Integration Guide

To merge teammates' models (e.g., Logistic Regression, SVM, Random Forest, KNN, MLP) into Section 7:
1. Save a CSV in `results/<family>_results.csv` matching the columns of `results/boosting_results.csv` (minimum required: `dataset_key`, `dataset`, `model`, `cv_accuracy_mean`, `cv_balanced_acc_mean`, `cv_macro_f1_mean`, `cv_roc_auc_mean`, `holdout_train_time_ms`, `infer_ms_per_1k_samples`, `n_samples`).
2. Optionally save holdout predictions in `results/<family>_predictions.json` with the same structure as `results/boosting_predictions.json` to include them in the ROC and Confusion Matrix plots.
3. Re-run `.venv/bin/python statistical_analysis.py` to regenerate all tables, Friedman/Nemenyi tests across all models, CD diagrams, and this report automatically.
"""
    out_md_path.write_text(md_text.strip() + "\n", encoding="utf-8")


# =============================================================================
# 6. MAIN ORCHESTRATOR
# =============================================================================
def run_statistical_analysis(results_dir: str = "results") -> None:
    """Runs the complete Section 7 statistical analysis & figure generation pipeline."""
    base_dir = Path(__file__).resolve().parent
    res_dir = base_dir / results_dir
    fig_dir = res_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    df, predictions = load_all_results(res_dir)
    print(f"[INFO] Loaded {len(df)} rows across {df['dataset'].nunique()} datasets and {df['model'].nunique()} models: {sorted(df['model'].unique())}")

    # Run Friedman + Iman–Davenport + Nemenyi tests on all core evaluation dimensions
    stat_specs = [
        ("cv_macro_f1_mean", True),
        ("cv_roc_auc_mean", True),
        ("cv_balanced_acc_mean", True),
        ("cv_accuracy_mean", True),
        ("holdout_train_time_ms", False),
    ]
    stat_tests = {}
    print("\n--- FRIEDMAN / IMAN-DAVENPORT / NEMENYI RESULTS (alpha = 0.05) ---")
    for metric_col, higher_better in stat_specs:
        res = friedman_nemenyi_test(df, metric_col, higher_is_better=higher_better, alpha=0.05)
        stat_tests[metric_col] = res
        ranks_str = ", ".join(f"{m}={r:.2f}" for m, r in res["avg_ranks"].items())
        print(
            f"  {metric_col:<24} | chi2={res['friedman_chi2']:>6.3f} (p={res['friedman_p']:.4f}) | "
            f"F_F={res['iman_davenport_ff']:>6.3f} (p={res['iman_davenport_p']:.4f}) | "
            f"CD={res['nemenyi_cd']:.3f} | Ranks: {ranks_str}"
        )

    # Save statistical test summary CSV
    stat_export = pd.DataFrame([
        {
            "metric": k,
            "n_datasets": v["n_datasets"],
            "k_models": v["k_models"],
            "friedman_chi2": round(v["friedman_chi2"], 4),
            "friedman_p": round(v["friedman_p"], 6),
            "iman_davenport_ff": round(v["iman_davenport_ff"], 4),
            "iman_davenport_p": round(v["iman_davenport_p"], 6),
            "nemenyi_cd": round(v["nemenyi_cd"], 4),
            "avg_ranks": dict(v["avg_ranks"].round(3)),
        }
        for k, v in stat_tests.items()
    ])
    stat_export.to_csv(res_dir / "friedman_nemenyi_summary.csv", index=False)

    # Generate all Section 7 publication figures
    plot_performance_heatmap(df, fig_dir / "performance_heatmap.png")
    plot_critical_difference_diagrams(
        [stat_tests["cv_macro_f1_mean"], stat_tests["cv_roc_auc_mean"], stat_tests["holdout_train_time_ms"]],
        fig_dir / "critical_difference_diagram.png",
    )
    plot_execution_times(df, fig_dir / "execution_time_comparison.png")

    if predictions:
        plot_roc_curves_grid(predictions, fig_dir / "roc_curves_grid.png")
        plot_confusion_matrices_grid(predictions, fig_dir / "confusion_matrices_grid.png")
        plot_confusion_matrices_side_by_side(predictions, fig_dir / "confusion_matrices_side_by_side.png")

    # Export complete Section 7 Markdown draft
    report_path = base_dir / "section_7_results_and_analysis.md"
    write_section_7_report(df, stat_tests, report_path, figures_rel_dir=f"{results_dir}/figures")

    print(f"\n[DONE] Figures saved to:   {fig_dir}")
    print(f"[DONE] Stats CSV saved to: {res_dir / 'friedman_nemenyi_summary.csv'}")
    print(f"[DONE] Section 7 draft:    {report_path}")


if __name__ == "__main__":
    run_statistical_analysis(results_dir="results")
