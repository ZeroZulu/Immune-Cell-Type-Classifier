"""
==============================================================================
Immune Cell Type Classifier — Full ML Pipeline
Dataset: Human Immune Multiomics Atlas (Kaggle)
Author: Portfolio Project
==============================================================================

Pipeline Overview:
  1. Data Loading & AnnData construction
  2. QC Filtering & Normalization (Scanpy)
  3. Highly Variable Gene (HVG) Selection
  4. Dimensionality Reduction (PCA → UMAP for visualization only)
  5. Leakage-Free PCA for ML features (fit on train split only)
  6. Multi-Model Benchmark (LR, RF, XGBoost, MLP) — 5-fold CV
  7. Hyperparameter Tuning (Optuna, 100 trials, TPE sampler)
  8. Final Model Training with Early Stopping
  9. Evaluation (F1, ROC-AUC, Confusion Matrix)
  10. SHAP Explainability (unified callable API + legacy fallback)
  11. Export artifacts for dashboard and inference
"""

import os
import warnings

# Suppress known-noisy warnings from scanpy/anndata internals only.
# Broad filterwarnings("ignore") is avoided so meaningful deprecation
# warnings (e.g. SHAP API changes, sklearn future warnings) remain visible.
warnings.filterwarnings("ignore", category=FutureWarning,      module="scanpy")
warnings.filterwarnings("ignore", category=FutureWarning,      module="anndata")
warnings.filterwarnings("ignore", category=UserWarning,        module="anndata")
warnings.filterwarnings("ignore", category=DeprecationWarning, module="sklearn.utils.validation")

import numpy as np
import pandas as pd
import scanpy as sc
import anndata as ad
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import joblib
from pathlib import Path

from sklearn.decomposition import PCA as SklearnPCA
from sklearn.model_selection import (
    StratifiedKFold, cross_val_score, train_test_split
)
from sklearn.preprocessing import LabelEncoder, label_binarize
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    f1_score,
)

import xgboost as xgb
import shap
import optuna
from optuna.samplers import TPESampler

optuna.logging.set_verbosity(optuna.logging.WARNING)

# ── Paths ──────────────────────────────────────────────────────────────────
ROOT    = Path(__file__).parent.parent
DATA_DIR = ROOT / "data"
OUT_DIR  = ROOT / "outputs"
FIG_DIR  = ROOT / "figures"
OUT_DIR.mkdir(exist_ok=True)
FIG_DIR.mkdir(exist_ok=True)

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)


# ══════════════════════════════════════════════════════════════════════════════
# 1. DATA LOADING
# ══════════════════════════════════════════════════════════════════════════════

def load_data(path: str) -> ad.AnnData:
    """
    Load scRNA-seq data. Supports .h5ad (preferred), .csv, or .tsv.
    Expected CSV format: rows = cells, columns = genes + 'cell_type' column.
    """
    path = Path(path)
    ext  = path.suffix.lower()

    if ext == ".h5ad":
        adata = sc.read_h5ad(path)
        print(f"[load] Loaded H5AD: {adata.shape[0]:,} cells × {adata.shape[1]:,} genes")
        return adata

    elif ext in (".csv", ".tsv"):
        sep = "," if ext == ".csv" else "\t"
        df  = pd.read_csv(path, sep=sep, index_col=0)
        assert "cell_type" in df.columns, "CSV must contain a 'cell_type' column"
        labels = df["cell_type"].values
        counts = df.drop(columns=["cell_type"])
        adata  = ad.AnnData(X=counts.values.astype(np.float32))
        adata.obs_names = counts.index.astype(str)
        adata.var_names = counts.columns.astype(str)
        adata.obs["cell_type"] = pd.Categorical(labels)
        print(f"[load] Loaded CSV: {adata.shape[0]:,} cells × {adata.shape[1]:,} genes")
        return adata

    else:
        raise ValueError(f"Unsupported file format: {ext}. Use .h5ad, .csv, or .tsv")


def simulate_demo_data(n_cells: int = 3000, n_genes: int = 2000) -> ad.AnnData:
    """
    Generates realistic synthetic scRNA-seq data when no real data is provided.
    Mimics count distributions and class structure of immune atlas datasets.
    Replace with load_data() for real runs.
    """
    rng        = np.random.default_rng(RANDOM_STATE)
    cell_types = ["CD4+ T", "CD8+ T", "NK", "B cell", "Monocyte", "DC", "Treg", "Plasma"]
    n_types    = len(cell_types)

    X      = np.zeros((n_cells, n_genes), dtype=np.float32)
    labels = []

    per_class = n_cells // n_types
    for i, ct in enumerate(cell_types):
        start, end = i * per_class, i * per_class + per_class
        sig_genes = slice(i * 80, i * 80 + 200)
        X[start:end] = rng.negative_binomial(1, 0.3, (per_class, n_genes))
        X[start:end, sig_genes] += rng.negative_binomial(5, 0.2, (per_class, 200))
        labels += [ct] * per_class

    remainder = n_cells - len(labels)
    if remainder > 0:
        X[len(labels):] = rng.negative_binomial(1, 0.3, (remainder, n_genes))
        labels += [cell_types[0]] * remainder

    adata = ad.AnnData(X=X)
    adata.obs["cell_type"] = pd.Categorical(labels)
    gene_names = [f"GENE_{i:04d}" for i in range(n_genes)]
    markers = [
        "CD3D", "CD3E", "CD4", "CD8A", "CD8B", "NCAM1", "CD19", "MS4A1",
        "CD14", "LYZ",  "FCGR3A", "CLEC9A", "FOXP3", "IL2RA", "MKI67", "PTPRC",
    ]
    for j, m in enumerate(markers):
        gene_names[j] = m
    adata.var_names = gene_names
    print(f"[sim] Generated demo data: {adata.n_obs:,} cells × {n_genes:,} genes, {n_types} classes")
    return adata


# ══════════════════════════════════════════════════════════════════════════════
# 2. PREPROCESSING
# ══════════════════════════════════════════════════════════════════════════════

def preprocess(adata: ad.AnnData, n_hvgs: int = 2000, n_pcs: int = 50) -> ad.AnnData:
    """
    Standard scRNA-seq preprocessing:
      - QC metrics computation
      - Cell / gene filtering
      - Normalization (library size → log1p)
      - Highly Variable Gene selection (Seurat flavor)
      - PCA → UMAP (for visualization ONLY — not used as ML features;
        see build_feature_matrix for leakage-free sklearn PCA)
    """
    print("\n[preprocess] Running QC...")
    adata.var["mt"] = adata.var_names.str.upper().str.startswith("MT-")
    sc.pp.calculate_qc_metrics(
        adata, qc_vars=["mt"], percent_top=None, log1p=False, inplace=True
    )

    before = adata.n_obs
    sc.pp.filter_cells(adata, min_genes=200)
    sc.pp.filter_genes(adata, min_cells=3)
    # MT filter applied unconditionally (no max() guard — that could silently skip it)
    adata = adata[adata.obs["pct_counts_mt"] < 20].copy()
    print(f"[preprocess] Filtered: {before:,} → {adata.n_obs:,} cells")

    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    adata.raw = adata  # preserve raw for DE analysis

    sc.pp.highly_variable_genes(adata, n_top_genes=n_hvgs, flavor="seurat")
    print(f"[preprocess] Selected {adata.var['highly_variable'].sum()} HVGs")
    adata = adata[:, adata.var["highly_variable"]].copy()

    sc.pp.scale(adata, max_value=10)

    # PCA here is only for UMAP visualization.
    # ML features are built in build_feature_matrix() via leakage-free sklearn PCA.
    n_comps_vis = min(n_pcs, adata.n_obs - 1, adata.n_vars - 1)
    try:
        sc.tl.pca(adata, svd_solver="arpack", n_comps=n_comps_vis)
    except Exception as e:
        print(f"[preprocess] arpack failed ({e}); retrying with randomized solver")
        sc.tl.pca(adata, svd_solver="randomized", n_comps=n_comps_vis)

    sc.pp.neighbors(adata, n_neighbors=15, n_pcs=min(30, adata.obsm["X_pca"].shape[1]))
    sc.tl.umap(adata, min_dist=0.3, spread=1.0)

    print("[preprocess] Complete ✓")
    return adata


# ══════════════════════════════════════════════════════════════════════════════
# 3. FEATURE MATRIX (leakage-free PCA)
# ══════════════════════════════════════════════════════════════════════════════

def build_feature_matrix(adata: ad.AnnData, n_pcs: int = 50, use: str = "pca"):
    """
    Extract a leakage-free feature matrix X and encoded labels y.

    For 'pca' mode: performs train/test split FIRST, then fits sklearn PCA
    on the training rows only and transforms both splits. This prevents test-set
    signal from influencing the PCA basis (a common leakage bug in scRNA-seq ML).

    For 'hvg' mode: returns the raw scaled HVG expression matrix.

    Returns
    -------
    X_train, X_test, y_train, y_test : split feature arrays
    le                               : fitted LabelEncoder
    pca_model                        : fitted PCA transformer (None for 'hvg')
    """
    le = LabelEncoder()
    y  = le.fit_transform(adata.obs["cell_type"])

    # OOM guard: densifying large sparse matrices can exhaust RAM.
    # The real Human Immune Atlas (~500k cells × 2000 HVGs) requires ~8 GB.
    if hasattr(adata.X, "toarray") and adata.n_obs > 50_000:
        print(
            f"⚠  Large dataset ({adata.n_obs:,} cells) — toarray() will allocate "
            f"~{adata.n_obs * adata.n_vars * 8 / 1e9:.1f} GB. "
            "Consider TruncatedSVD for sparse-compatible PCA if memory is limited."
        )
    X_scaled = adata.X.toarray() if hasattr(adata.X, "toarray") else adata.X.copy()

    # Split FIRST — test rows must never appear in PCA fit.
    X_tr_raw, X_te_raw, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )

    if use == "pca":
        n_comps   = min(n_pcs, X_tr_raw.shape[0] - 1, X_tr_raw.shape[1] - 1)
        pca_model = SklearnPCA(n_components=n_comps, random_state=RANDOM_STATE)
        X_train   = pca_model.fit_transform(X_tr_raw)   # fit on train only
        X_test    = pca_model.transform(X_te_raw)        # apply to test
        print(f"[features] PCA: {n_comps} components | train {X_train.shape}, test {X_test.shape}")
        print(f"[features] Classes: {list(le.classes_)}")
        return X_train, X_test, y_train, y_test, le, pca_model
    else:
        print(f"[features] HVG mode | train {X_tr_raw.shape}, test {X_te_raw.shape}")
        print(f"[features] Classes: {list(le.classes_)}")
        return X_tr_raw, X_te_raw, y_train, y_test, le, None


# ══════════════════════════════════════════════════════════════════════════════
# 4. MODEL DEFINITIONS
# ══════════════════════════════════════════════════════════════════════════════

def get_models():
    """
    Returns a dict of classifier instances for benchmarking.

    Notes:
    - XGBoost n_jobs=1: cross_val_score(n_jobs=-1) spawns N worker processes;
      XGBoost n_jobs=-1 inside each would create N×N threads (oversubscription).
    - eval_metric omitted from XGBoost: cross_val_score never passes eval_set,
      so it would be silently ignored.
    - StandardScaler omitted: PCA output has zero-mean but not unit-variance;
      accepted tradeoff for pipeline simplicity.
    """
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, C=1.0, random_state=RANDOM_STATE
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=2,
            n_jobs=-1, random_state=RANDOM_STATE
        ),
        "XGBoost": xgb.XGBClassifier(
            n_estimators=300, learning_rate=0.1, max_depth=6,
            subsample=0.8, colsample_bytree=0.8,
            verbosity=0, n_jobs=1, random_state=RANDOM_STATE
        ),
        "MLP": MLPClassifier(
            hidden_layer_sizes=(256, 128, 64), activation="relu",
            max_iter=200, early_stopping=True, validation_fraction=0.1,
            random_state=RANDOM_STATE
        ),
    }


# ══════════════════════════════════════════════════════════════════════════════
# 5. CROSS-VALIDATED BENCHMARK
# ══════════════════════════════════════════════════════════════════════════════

def benchmark_models(X_train, y_train, cv_folds: int = 5) -> pd.DataFrame:
    """
    Stratified k-fold CV on training data only — test rows are never seen.
    Returns a DataFrame with macro-F1 mean/std and accuracy per model.
    """
    print(f"\n[benchmark] Running {cv_folds}-fold CV across models...")
    skf     = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_STATE)
    results = []

    for name, model in get_models().items():
        f1_scores  = cross_val_score(model, X_train, y_train, cv=skf,
                                     scoring="f1_macro",  n_jobs=-1)
        acc_scores = cross_val_score(model, X_train, y_train, cv=skf,
                                     scoring="accuracy", n_jobs=-1)
        results.append({
            "Model":              name,
            "F1 Macro (mean)":    f1_scores.mean(),
            "F1 Macro (std)":     f1_scores.std(),
            "Accuracy (mean)":    acc_scores.mean(),
            "Accuracy (std)":     acc_scores.std(),
        })
        print(f"  {name:25s} | F1: {f1_scores.mean():.4f} ± {f1_scores.std():.4f}")

    df = pd.DataFrame(results).sort_values("F1 Macro (mean)", ascending=False)
    df.to_csv(OUT_DIR / "benchmark_results.csv", index=False)
    return df


# ══════════════════════════════════════════════════════════════════════════════
# 6. HYPERPARAMETER TUNING (Optuna / XGBoost)
# ══════════════════════════════════════════════════════════════════════════════

def tune_xgboost(X_train, y_train, n_trials: int = 100) -> dict:
    """
    Bayesian hyperparameter search for XGBoost using Optuna TPE sampler.
    n_estimators excluded — early stopping determines actual tree count.
    Returns best params dict.
    """
    print(f"\n[tune] Optuna search — {n_trials} trials...")
    inner_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)

    def objective(trial):
        params = {
            "max_depth":        trial.suggest_int("max_depth", 3, 12),
            "learning_rate":    trial.suggest_float("learning_rate", 0.005, 0.3, log=True),
            "subsample":        trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
            "gamma":            trial.suggest_float("gamma", 0, 5),
            "reg_alpha":        trial.suggest_float("reg_alpha", 0.0, 2.0),
            "reg_lambda":       trial.suggest_float("reg_lambda", 0.5, 3.0),
        }
        # Fresh model per trial — avoids warm-start state bleed across folds
        fold_scores = []
        for tr_idx, val_idx in inner_cv.split(X_train, y_train):
            model = xgb.XGBClassifier(
                **params, n_estimators=300,
                eval_metric="mlogloss", verbosity=0,
                n_jobs=1, random_state=RANDOM_STATE
            )
            model.fit(X_train[tr_idx], y_train[tr_idx], verbose=False)
            preds = model.predict(X_train[val_idx])
            fold_scores.append(f1_score(y_train[val_idx], preds, average="macro"))

        val = float(np.mean(fold_scores))
        if np.isnan(val):
            raise optuna.TrialPruned()
        return val

    study = optuna.create_study(
        direction="maximize", sampler=TPESampler(seed=RANDOM_STATE)
    )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    print(f"[tune] Best F1 macro: {study.best_value:.4f}")
    print(f"[tune] Best params:   {study.best_params}")

    study.trials_dataframe().to_csv(OUT_DIR / "optuna_trials.csv", index=False)
    return study.best_params


# ══════════════════════════════════════════════════════════════════════════════
# 7. FINAL MODEL TRAINING & EVALUATION
# ══════════════════════════════════════════════════════════════════════════════

def train_and_evaluate(X_train, X_test, y_train, y_test, le,
                       best_params: dict = None):
    """
    Train the final XGBoost model with Optuna-tuned params.
    Uses a 10% stratified validation split from training data for early stopping.
    Evaluates on the held-out test set with full metrics.
    """
    params = best_params or {
        "max_depth": 6, "learning_rate": 0.1,
        "subsample": 0.8, "colsample_bytree": 0.8,
    }
    params_no_n = {k: v for k, v in params.items() if k != "n_estimators"}

    # Early-stopping probe: find best_n using a 10% val split
    X_tr2, X_val, y_tr2, y_val = train_test_split(
        X_train, y_train, test_size=0.10, stratify=y_train, random_state=RANDOM_STATE
    )
    probe = xgb.XGBClassifier(
        **params_no_n, n_estimators=1000,
        early_stopping_rounds=30,
        eval_metric="mlogloss", verbosity=0,
        n_jobs=-1, random_state=RANDOM_STATE
    )
    probe.fit(
        X_tr2, y_tr2,
        eval_set=[(X_val, y_val)],
        verbose=False,
    )
    best_n = probe.best_iteration + 1
    print(f"[train] Early stopping: best_n = {best_n} trees")

    # Final model: train on full training set with best_n, no early stopping
    final_model = xgb.XGBClassifier(
        **params_no_n, n_estimators=best_n,
        eval_metric="mlogloss", verbosity=0,
        n_jobs=-1, random_state=RANDOM_STATE
    )
    print("[train] Fitting final XGBoost model on full training set...")
    final_model.fit(X_train, y_train, verbose=False)

    y_pred = final_model.predict(X_test)
    y_prob = final_model.predict_proba(X_test)

    f1      = f1_score(y_test, y_pred, average="macro")
    classes_bin = label_binarize(y_test, classes=np.unique(y_train))
    roc_auc = roc_auc_score(classes_bin, y_prob, multi_class="ovr", average="macro")

    print(f"\n[eval] Test F1 Macro:  {f1:.4f}")
    print(f"[eval] ROC-AUC (OvR): {roc_auc:.4f}")
    print("\n[eval] Classification Report:")
    print(classification_report(y_test, y_pred, target_names=le.classes_))

    pd.DataFrame(
        classification_report(y_test, y_pred, target_names=le.classes_, output_dict=True)
    ).T.to_csv(OUT_DIR / "classification_report.csv")

    return final_model, y_pred, y_prob, f1, roc_auc


# ══════════════════════════════════════════════════════════════════════════════
# 8. SHAP EXPLAINABILITY
# ══════════════════════════════════════════════════════════════════════════════

def compute_shap(model, X_test, feature_names=None):
    """
    Compute SHAP values using TreeExplainer.
    Uses the unified callable API (SHAP >= 0.44) with legacy .shap_values() fallback.
    Subsamples up to 500 test cells with a seeded RNG for reproducibility.

    Returns feat_importance (1D array, shape: n_features) and top_k feature indices.
    """
    print("\n[shap] Computing SHAP values (subsampled for speed)...")
    explainer = shap.TreeExplainer(model)

    # Seeded RNG — reproducible regardless of cell execution order
    _rng     = np.random.default_rng(RANDOM_STATE)
    idx      = _rng.choice(len(X_test), size=min(500, len(X_test)), replace=False)
    X_sample = X_test[idx]

    # Prefer unified callable API (SHAP >= 0.44); fall back to legacy for older installs
    try:
        sv = explainer(X_sample).values   # shape: (samples, features[, classes])
    except (TypeError, AttributeError):
        try:
            sv = np.array(explainer.shap_values(X_sample))
        except Exception as e:
            raise RuntimeError(
                f"Both SHAP APIs failed — check SHAP version ({shap.__version__}). "
                f"Original error: {e}"
            ) from e

    # Normalize to 3D: (samples, features, classes)
    if sv.ndim == 2:
        sv = sv[:, :, np.newaxis]

    feat_importance = np.abs(sv).mean(axis=(0, 2))   # → (features,)
    top_k           = min(20, len(feat_importance))
    top_idx         = np.argsort(feat_importance)[-top_k:][::-1]

    print("[shap] Done ✓")
    return feat_importance, top_idx, sv


# ══════════════════════════════════════════════════════════════════════════════
# 9. VISUALIZATION SUITE
# ══════════════════════════════════════════════════════════════════════════════

def plot_all(adata, benchmark_df, y_test, y_pred, feat_importance, top_idx,
             le, feature_names=None):
    """
    4-panel publication-quality figure:
      A. UMAP colored by cell type
      B. Model benchmark (F1 ± std)
      C. Confusion matrix (normalized)
      D. SHAP feature importance (top 20)
    """
    palette   = sns.color_palette("tab10", n_colors=len(le.classes_))
    color_map = {
        ct: f"#{int(r*255):02x}{int(g*255):02x}{int(b*255):02x}"
        for ct, (r, g, b) in zip(le.classes_, palette)
    }

    fig = plt.figure(figsize=(22, 18))
    fig.patch.set_facecolor("#0f1117")
    gs  = gridspec.GridSpec(2, 2, figure=fig, hspace=0.42, wspace=0.35)

    # ── A: UMAP ──────────────────────────────────────────────────────────────
    ax_umap = fig.add_subplot(gs[0, 0])
    ax_umap.set_facecolor("#1a1d27")
    coords = adata.obsm["X_umap"]
    types  = adata.obs["cell_type"].values
    for ct in le.classes_:
        mask = types == ct
        ax_umap.scatter(
            coords[mask, 0], coords[mask, 1],
            s=4, alpha=0.75, label=ct,
            color=color_map.get(ct, "gray"), rasterized=True
        )
    ax_umap.set_title("A  UMAP — Immune Cell Types", color="white", fontsize=13, pad=10)
    ax_umap.set_xlabel("UMAP 1", color="white")
    ax_umap.set_ylabel("UMAP 2", color="white")
    ax_umap.tick_params(colors="white")
    for sp in ax_umap.spines.values():
        sp.set_edgecolor("#444")
    leg = ax_umap.legend(fontsize=7, loc="upper right", framealpha=0.2, labelcolor="white", markerscale=3)
    leg.get_frame().set_facecolor("#1a1d27")

    # ── B: Benchmark ─────────────────────────────────────────────────────────
    ax_bench = fig.add_subplot(gs[0, 1])
    ax_bench.set_facecolor("#1a1d27")
    bench_palette = sns.color_palette("cool", n_colors=len(benchmark_df))
    bars = ax_bench.barh(
        benchmark_df["Model"], benchmark_df["F1 Macro (mean)"],
        xerr=benchmark_df["F1 Macro (std)"],
        color=bench_palette[::-1], height=0.5, capsize=4,
        error_kw=dict(ecolor="white", alpha=0.7)
    )
    for bar, val in zip(bars, benchmark_df["F1 Macro (mean)"]):
        ax_bench.text(val + 0.005, bar.get_y() + bar.get_height() / 2,
                      f"{val:.3f}", va="center", color="white", fontsize=9)
    ax_bench.set_xlim(0, 1.05)
    ax_bench.set_title("B  Model Benchmark — Macro F1 (5-fold CV)",
                        color="white", fontsize=13, pad=10)
    ax_bench.set_xlabel("Macro F1 Score", color="white")
    ax_bench.tick_params(colors="white")
    for sp in ax_bench.spines.values():
        sp.set_edgecolor("#444")
    ax_bench.axvline(0.9, color="#ff6b6b", linestyle="--", alpha=0.5, label="0.9 threshold")
    leg2 = ax_bench.legend(fontsize=8, labelcolor="white", framealpha=0.2)
    leg2.get_frame().set_facecolor("#1a1d27")

    # ── C: Confusion Matrix ───────────────────────────────────────────────────
    ax_cm = fig.add_subplot(gs[1, 0])
    ax_cm.set_facecolor("#1a1d27")
    cm_norm = confusion_matrix(y_test, y_pred, normalize="true")
    sns.heatmap(
        cm_norm, annot=True, fmt=".2f", cmap="Blues",
        xticklabels=le.classes_, yticklabels=le.classes_,
        ax=ax_cm, linewidths=0.5, linecolor="#333",
        cbar_kws={"shrink": 0.8},
    )
    ax_cm.set_title("C  Confusion Matrix (Normalized)", color="white", fontsize=13, pad=10)
    ax_cm.set_xlabel("Predicted", color="white")
    ax_cm.set_ylabel("True", color="white")
    ax_cm.tick_params(colors="white", labelsize=8)
    for sp in ax_cm.spines.values():
        sp.set_edgecolor("#444")

    # ── D: SHAP Feature Importance ────────────────────────────────────────────
    ax_shap = fig.add_subplot(gs[1, 1])
    ax_shap.set_facecolor("#1a1d27")
    top_vals  = feat_importance[top_idx]
    top_names = (
        [feature_names[i] for i in top_idx]
        if feature_names else [f"PC{i+1}" for i in top_idx]
    )
    bar_colors = plt.cm.plasma(np.linspace(0.2, 0.9, len(top_idx)))
    ax_shap.barh(range(len(top_idx)), top_vals[::-1], color=bar_colors)
    ax_shap.set_yticks(range(len(top_idx)))
    ax_shap.set_yticklabels(top_names[::-1], fontsize=8)
    ax_shap.set_xlabel("Mean |SHAP| Value", color="white")
    ax_shap.set_title("D  SHAP Feature Importance (Top 20)", color="white", fontsize=13, pad=10)
    ax_shap.tick_params(colors="white")
    for sp in ax_shap.spines.values():
        sp.set_edgecolor("#444")

    plt.suptitle(
        "Immune Cell Type Classifier — Human Multiomics Atlas",
        fontsize=16, color="white", y=0.98, weight="bold"
    )
    out = FIG_DIR / "classifier_dashboard.png"
    plt.savefig(out, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"[plot] Saved → {out}")
    return out


# ══════════════════════════════════════════════════════════════════════════════
# MAIN ORCHESTRATION
# ══════════════════════════════════════════════════════════════════════════════

def run(data_path: str = None, use_features: str = "pca",
        tune: bool = True, n_optuna_trials: int = 100):
    """
    Full pipeline entry point.

    Args:
        data_path:        Path to .h5ad or .csv. If None, uses synthetic demo.
        use_features:     'pca' (leakage-free sklearn PCA) or 'hvg' (raw HVG matrix).
        tune:             Whether to run Optuna hyperparameter search.
        n_optuna_trials:  Number of Optuna trials.
    """
    print("=" * 70)
    print(" IMMUNE CELL TYPE CLASSIFIER — PIPELINE START")
    print("=" * 70)

    # 1. Load / simulate data
    if data_path and Path(data_path).exists():
        adata = load_data(data_path)
    else:
        print("[info] No data path provided — using synthetic demo data")
        adata = simulate_demo_data()

    # 2. Preprocess (UMAP is for visualization only here)
    adata = preprocess(adata)

    # 3. Leakage-free feature matrix + train/test split
    X_train, X_test, y_train, y_test, le, pca_model = build_feature_matrix(
        adata, use=use_features
    )
    feature_names = (
        [f"PC{i+1}" for i in range(X_train.shape[1])]
        if use_features == "pca"
        else list(adata.var_names)
    )

    # 4. Benchmark all models (on training data only)
    benchmark_df = benchmark_models(X_train, y_train)
    best_model_name = benchmark_df.iloc[0]["Model"]
    print(f"\n[benchmark] Best model: {best_model_name}")
    if best_model_name != "XGBoost":
        print(f"  ⚠  Benchmark winner is {best_model_name}, not XGBoost.")
        print("     Continuing with XGBoost for Optuna tuning as designed.")

    # 5. Tune XGBoost (optional)
    best_params = tune_xgboost(X_train, y_train, n_trials=n_optuna_trials) if tune else None

    # 6. Train final model + evaluate on held-out test set
    final_model, y_pred, y_prob, f1, roc_auc = train_and_evaluate(
        X_train, X_test, y_train, y_test, le, best_params
    )

    # 7. SHAP
    feat_importance, top_idx, sv = compute_shap(final_model, X_test, feature_names)

    # 8. Visualize
    plot_all(adata, benchmark_df, y_test, y_pred, feat_importance, top_idx,
             le, feature_names)

    # 9. Save artifacts for dashboard / inference
    joblib.dump(final_model, OUT_DIR / "xgb_final_model.pkl")
    joblib.dump(pca_model,   OUT_DIR / "pca_ml.pkl")
    joblib.dump(le,          OUT_DIR / "label_encoder.pkl")
    print(f"\n[artifacts] Saved model, PCA transformer, and label encoder to {OUT_DIR}")

    print("\n" + "=" * 70)
    print(" PIPELINE COMPLETE")
    print(f" Outputs → {OUT_DIR}")
    print(f" Figures → {FIG_DIR}")
    print("=" * 70)

    return final_model, adata, benchmark_df


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Immune Cell Type Classifier Pipeline")
    parser.add_argument("--data",     type=str,  default=None,
                        help="Path to .h5ad or .csv data file")
    parser.add_argument("--features", type=str,  default="pca", choices=["pca", "hvg"])
    parser.add_argument("--no-tune",  action="store_true", help="Skip Optuna tuning")
    parser.add_argument("--trials",   type=int,  default=100, help="Optuna trial count")
    args = parser.parse_args()

    run(
        data_path=args.data,
        use_features=args.features,
        tune=not args.no_tune,
        n_optuna_trials=args.trials,
    )
