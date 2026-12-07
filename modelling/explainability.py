"""
explainability.py
=================
Explainability layer for the ensemble benchmark.

Three complementary views, all fitted on the TRAIN split and reported on the TEST split:

1. Model-agnostic permutation importance (sklearn.inspection.permutation_importance)
   -> works for every ensemble member, including custom Dagging / LogitBoost.
2. SHAP (TreeExplainer for tree ensembles, KernelExplainer fallback) -> signed, per-patient
   attributions with a global beeswarm and one local waterfall (single patient).
3. Partial dependence (PDP) for the three most important raw clinical variables
   -> shows the direction of the effect, which physicians need.

Outputs are Markdown + PNG so they can be pasted directly into the report.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

try:
    import shap
    HAS_SHAP = True
except Exception:  # pragma: no cover
    HAS_SHAP = False


def _matplotlib():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


class ExplainabilityReport:
    """Builds the explainability section of the report from one fitted model per dataset."""

    def __init__(self, datasets: dict, fitted_models: dict, out_dir: str = "results/explainability",
                 random_state: int = 42):
        self.datasets = datasets
        self.fitted_models = fitted_models          # dataset_key -> fitted estimator
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.random_state = random_state

    # ------------------------------------------------------------- raw features
    def _raw_test_frame(self, dkey: str) -> pd.DataFrame:
        """Human-readable (imputed, un-encoded) test features for plotting labels."""
        ds = self.datasets[dkey]
        if "X_test_clean" in ds:
            return ds["X_test_clean"]
        return ds["X_test"]

    def feature_names(self, dkey: str) -> list[str]:
        ds = self.datasets[dkey]
        names = ds.get("feature_names_out") or []
        # strip the ColumnTransformer prefixes if present
        cleaned = []
        for n in names:
            n = str(n)
            for pref in ("num__", "cat__", "remainder__"):
                if n.startswith(pref):
                    n = n[len(pref):]
            cleaned.append(n)
        return cleaned

    # ------------------------------------------------------------ permutation
    def permutation_importance(self, dkey: str, n_repeats: int = 5, top_k: int = 15) -> pd.DataFrame:
        from sklearn.inspection import permutation_importance

        ds = self.datasets[dkey]
        model = self.fitted_models[dkey]
        X_te, y_te = ds["X_test"], ds["y_test"]
        names = self.feature_names(dkey)
        if len(names) != X_te.shape[1]:
            names = [f"f_{i}" for i in range(X_te.shape[1])]

        # n_jobs=1 on purpose: forking joblib workers after CatBoost / SHAP have loaded their
        # native libraries segfaults (TerminatedWorkerError SIGSEGV). The test split is <= 230
        # rows, so sequential scoring costs a second and is deterministic.
        try:
            pi = permutation_importance(model, X_te, y_te, n_repeats=n_repeats,
                                        random_state=self.random_state, n_jobs=1,
                                        scoring="f1_weighted")
            df = pd.DataFrame({"feature": names, "importance": pi.importances_mean,
                               "std": pi.importances_std})
        except Exception as exc:  # noqa: BLE001
            print(f"  [permutation importance failed: {type(exc).__name__}]")
            df = pd.DataFrame({"feature": names, "importance": np.zeros(len(names)),
                               "std": np.zeros(len(names))})
        return df.sort_values("importance", ascending=False).head(top_k).reset_index(drop=True)

    # -------------------------------------------------------------------- SHAP
    def shap_values(self, dkey: str, max_samples: int = 200):
        """Returns (shap_values, X_explained, names) or None when SHAP is unavailable."""
        if not HAS_SHAP:
            return None
        ds = self.datasets[dkey]
        model = self.fitted_models[dkey]
        X = ds["X_test"]
        if X.shape[0] > max_samples:
            rng = np.random.RandomState(self.random_state)
            idx = rng.choice(X.shape[0], max_samples, replace=False)
            X = X[idx]
        names = self.feature_names(dkey)
        if len(names) != X.shape[1]:
            names = [f"f_{i}" for i in range(X.shape[1])]

        try:
            explainer = shap.TreeExplainer(model)
            values = explainer.shap_values(X)
        except Exception:
            # KernelSHAP is quadratic in cost: only attempt it on genuinely small problems.
            if X.shape[1] > 25 or X.shape[0] > 120:
                return None
            try:
                bg = shap.sample(X, min(30, X.shape[0]), random_state=self.random_state)
                explainer = shap.KernelExplainer(model.predict_proba, bg)
                values = explainer.shap_values(X, nsamples=60)
            except Exception:
                return None
        return values, X, names

    def shap_summary_plot(self, dkey: str, max_display: int = 12):
        res = self.shap_values(dkey)
        if res is None:
            return None
        values, X, names = res
        plt = _matplotlib()

        # normalise the several shapes SHAP returns across versions / tasks
        if isinstance(values, list):                       # multi-class: list per class
            values = values[0]
        values = np.asarray(values)
        if values.ndim == 3:                               # (n, features, classes)
            values = values[..., 0]

        fig = plt.figure(figsize=(9, 6))
        shap.summary_plot(values, X, feature_names=names, max_display=max_display, show=False)
        fig.tight_layout()
        out = self.out_dir / f"shap_summary_{dkey}.png"
        fig.savefig(out, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return out

    def shap_local_waterfall(self, dkey: str, sample_index: int = 0):
        """Signed explanation for ONE patient (the 'why this patient' question)."""
        res = self.shap_values(dkey)
        if res is None:
            return None
        values, X, names = res
        if isinstance(values, list):
            values = values[0]
        values = np.asarray(values)
        if values.ndim == 3:
            values = values[..., 0]
        if sample_index >= len(X):
            sample_index = 0

        plt = _matplotlib()
        fig = plt.figure(figsize=(9, 5))
        try:
            base = float(np.mean(values)) if np.isfinite(values).any() else 0.0
            expl = shap.Explanation(values=values[sample_index], base_values=base,
                                    data=np.asarray(X)[sample_index], feature_names=names)
            shap.plots.waterfall(expl, max_display=12, show=False)
        except Exception:
            order = np.argsort(np.abs(values[sample_index]))[::-1][:12]
            fig.clf()
            ax = fig.add_subplot(111)
            ax.barh([names[i] for i in order][::-1], values[sample_index][order][::-1],
                    color=["#c0392b" if v > 0 else "#2471a3" for v in values[sample_index][order][::-1]])
            ax.set_xlabel("SHAP value (impact on model output)")
            ax.set_title(f"Local explanation — {dkey}, patient #{sample_index}")
        fig.tight_layout()
        out = self.out_dir / f"shap_local_{dkey}.png"
        fig.savefig(out, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return out

    # --------------------------------------------------------------------- PDP
    def partial_dependence(self, dkey: str, top_k: int = 3):
        from sklearn.inspection import partial_dependence, PartialDependenceDisplay

        ds = self.datasets[dkey]
        model = self.fitted_models[dkey]
        X = ds["X_test"]
        imp = self.permutation_importance(dkey, top_k=top_k)
        feat_idx = [int(f.replace("f_", "")) if f.startswith("f_") else None for f in imp["feature"]]
        # resolve indices against feature_names_out
        names = self.feature_names(dkey)
        idx = [names.index(f) for f in imp["feature"] if f in names][:top_k]
        if not idx:
            return None

        plt = _matplotlib()
        try:
            fig, ax = plt.subplots(1, len(idx), figsize=(4.2 * len(idx), 3.6), squeeze=False)
            PartialDependenceDisplay.from_estimator(model, X, idx, ax=ax.ravel(),
                                                   feature_names=names, kind="average",
                                                   n_jobs=1)
            fig.suptitle(f"Partial dependence — {dkey} (top {len(idx)} features)")
            fig.tight_layout()
            out = self.out_dir / f"pdp_{dkey}.png"
            fig.savefig(out, dpi=150)
            plt.close(fig)
            return out
        except Exception:
            plt.close("all")
            return None

    # ------------------------------------------------------------------ global
    def global_importance_table(self, dataset_keys: list[str], top_k: int = 10) -> pd.DataFrame:
        """Union of top-k permutation features per dataset + per-dataset rank, for the report."""
        rows = []
        for dkey in dataset_keys:
            if dkey not in self.fitted_models:
                continue
            imp = self.permutation_importance(dkey, top_k=top_k)
            for rank, row in imp.iterrows():
                rows.append({"dataset": dkey, "rank": rank + 1, "feature": row["feature"],
                             "importance": float(row["importance"])})
        return pd.DataFrame(rows)

    def clinical_summary(self, importance_df: pd.DataFrame, top_n: int = 12) -> str:
        """Human-readable English paragraph summarising which markers the ensembles rely on."""
        if importance_df.empty:
            return "No importance data available."
        agg = (importance_df.groupby("feature")["importance"].mean()
               .sort_values(ascending=False).head(top_n))
        lines = [
            "## What the ensembles actually learned",
            "",
            "Averaging permutation importance across datasets, the diagnostic signal is carried by:",
            "",
        ]
        for i, (feat, val) in enumerate(agg.items(), start=1):
            lines.append(f"{i}. **{feat}** — mean importance {val:.4f}")
        lines += [
            "",
            "Reading guide: permutation importance measures how much the ensemble's weighted F1",
            "drops when a variable is randomly shuffled, so it is comparable across model families",
            "and across datasets. A high value means the ensemble genuinely uses that marker, not",
            "that the marker is merely correlated with the label.",
        ]
        return "\n".join(lines)

    # -------------------------------------------------------------------- run
    def run(self, dataset_keys: list[str] | None = None) -> dict:
        dataset_keys = list(dataset_keys or self.fitted_models.keys())
        outputs: dict = {}
        for dkey in dataset_keys:
            if dkey not in self.fitted_models:
                continue
            entry = {"permutation": self.permutation_importance(dkey)}
            entry["shap_summary"] = self.shap_summary_plot(dkey)
            entry["shap_local"] = self.shap_local_waterfall(dkey)
            entry["pdp"] = self.partial_dependence(dkey)
            outputs[dkey] = entry
            entry["permutation"].to_csv(self.out_dir / f"permutation_{dkey}.csv", index=False)
            print(f"[EXPLAIN] {dkey}: permutation + "
                  f"{'SHAP' if entry['shap_summary'] else 'no SHAP'} + "
                  f"{'PDP' if entry['pdp'] else 'no PDP'}")

        glob = self.global_importance_table(dataset_keys)
        if not glob.empty:
            glob.to_csv(self.out_dir / "global_importance.csv", index=False)
            (self.out_dir / "explainability_report.md").write_text(
                self.clinical_summary(glob), encoding="utf-8")
        return outputs


# --------------------------------------------------------------------------- narrative
def explainability_commentary(explainer: "ExplainabilityReport", dataset_keys: list[str],
                              results: dict | None = None, names: dict | None = None) -> str:
    """Auto-written 'explained comment' for the explainability section.

    It reads the permutation importances that were just computed and states, in prose, what the
    ensembles rely on, whether that is clinically plausible, and where the explanation is weak.
    """
    names = names or {}
    imp_global = explainer.global_importance_table(dataset_keys, top_k=8)
    lines: list[str] = ["### Reading of the explainability figures\n"]

    if imp_global.empty:
        return "\n".join(lines + ["No fitted model was available for explanation."])

    agg = imp_global.groupby("feature")["importance"].mean().sort_values(ascending=False)
    top = agg.head(8)

    lines.append(
        "Permutation importance is measured on the **hold-out test split**: a column is shuffled and "
        "the drop in weighted F1 is recorded. It therefore describes what generalises, not what was "
        "memorised during training.\n")
    lines.append("**Markers the ensembles rely on most (mean over datasets):**\n")
    for i, (feat, val) in enumerate(top.items(), start=1):
        lines.append(f"{i}. `{feat}` — {val:.4f}")

    # clinical sanity check on the marker names that appear
    clinical_groups = {
        "glycaemia": ["glucose", "bgr", "hba1c", "insulin", "diabet"],
        "renal function": ["creatinine", "sc", "bu", "urea", "hemo", "pcv", "albumin", "sg"],
        "cardiac": ["thalach", "thal", "ejection", "cp", "oldpeak", "trestbps", "chol", "slope"],
        "hepatic": ["bilirubin", "alt", "ast", "alkphos", "albumin", "protein", "ggt"],
        "anthropometry": ["bmi", "age", "weight", "height", "obesity"],
    }
    hits = []
    for group, keys in clinical_groups.items():
        matched = [f for f in agg.index[:15] if any(k in f.lower() for k in keys)]
        if matched:
            hits.append((group, matched))

    lines.append("")
    if hits:
        lines.append("**Clinical plausibility.** The top markers map onto recognised diagnostic axes: "
                     + "; ".join(f"*{g}* ({', '.join(m[:3])})" for g, m in hits)
                     + ". This is the expected behaviour — an ensemble leaning on an artefact "
                       "(a row index, a hospital identifier) would be a red flag.")
    else:
        lines.append("**Clinical plausibility.** None of the top markers match a known disease axis by "
                     "name. Before trusting the model, verify that the encoded column names were mapped "
                     "back to their raw variables (one-hot columns carry a `cat__` prefix and a level "
                     "suffix).")

    # per-dataset winners + their markers
    if results:
        lines.append("")
        lines.append("**Per cohort, the strongest variant and the marker it leans on most:**")
        for dkey in dataset_keys:
            per = results.get(dkey, {})
            ok = {m: r for m, r in per.items() if r.get("status") == "ok"}
            if not ok:
                continue
            best = max(ok, key=lambda m: ok[m]["metrics"]["f1"])
            sub = imp_global[imp_global["dataset"] == dkey]
            top_feat = sub.sort_values("importance", ascending=False)["feature"].head(1)
            feat_txt = top_feat.iloc[0] if len(top_feat) else "n/a"
            lines.append(f"- `{dkey}` → {names.get(best, best)} (F1 {ok[best]['metrics']['f1']:.3f}), "
                         f"driven mainly by `{feat_txt}`")

    # honest limitation statement
    lines.append("")
    lines.append(
        "**Where the explanation is limited.** (i) Permutation importance is computed on the "
        "*encoded* matrix, so a one-hot block can split one clinical variable across several columns; "
        "read the grouped names, not the individual indicators. (ii) SHAP values are additive on the "
        "model's output scale and do not imply causality. (iii) With 90–1 200 patients per cohort, a "
        "single patient can move a marker's mean importance; compare cohorts before drawing a "
        "population-level conclusion.")
    return "\n".join(lines)
