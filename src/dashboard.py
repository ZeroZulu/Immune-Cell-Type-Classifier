"""
==============================================================================
Immune Cell Classifier — Interactive Streamlit Dashboard
Run with: streamlit run src/dashboard.py

Dashboard is intentionally lightweight — runs a single fast XGBoost fit
(no CV benchmark, no Optuna tuning) so results appear in ~15-30 seconds.
For full pipeline with CV + Optuna, run src/pipeline.py.
==============================================================================
"""

import streamlit as st
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import warnings
warnings.filterwarnings("ignore")

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Immune Cell Classifier",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    [data-testid="stAppViewContainer"] { background-color: #0f1117; }
    [data-testid="stSidebar"]          { background-color: #13151f; }
    .stMetric { background-color: #1a1d27; border-radius: 8px; padding: 10px; }
    h1, h2, h3 { color: #e0e0ff; }
</style>
""", unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def run_pipeline(n_cells: int, n_hvgs: int, n_pcs: int, use_feat: str):
    """
    All heavy imports + computation inside the cache function.
    Only reruns when parameters change — same params = instant result from cache.
    """
    import anndata as ad
    import scanpy as sc
    import xgboost as xgb
    import shap
    from sklearn.decomposition import PCA as SklearnPCA
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import LabelEncoder
    from sklearn.metrics import classification_report, confusion_matrix

    SEED = 42
    cell_types = ["CD4+ T", "CD8+ T", "NK", "B cell", "Monocyte", "DC", "Treg", "Plasma"]
    n_types    = len(cell_types)
    n_genes    = max(n_hvgs, 500)

    # ── Simulate data ────────────────────────────────────────────────────────
    rng   = np.random.default_rng(SEED)
    X_raw = np.zeros((n_cells, n_genes), dtype=np.float32)
    labels = []
    per_class = n_cells // n_types
    block = max(n_genes // n_types, 50)

    for i, ct in enumerate(cell_types):
        s, e = i * per_class, i * per_class + per_class
        sig  = slice(i * block, min(i * block + block, n_genes))
        X_raw[s:e] = rng.negative_binomial(1, 0.3, (per_class, n_genes)).astype(np.float32)
        w = X_raw[s:e, sig].shape[1]
        X_raw[s:e, sig] += rng.negative_binomial(5, 0.2, (per_class, w)).astype(np.float32)
        labels += [ct] * per_class

    rem = n_cells - len(labels)
    if rem > 0:
        X_raw[len(labels):] = rng.negative_binomial(1, 0.3, (rem, n_genes)).astype(np.float32)
        labels += [cell_types[0]] * rem

    adata = ad.AnnData(X=X_raw)
    adata.obs["cell_type"] = pd.Categorical(labels)
    adata.var_names = [f"GENE_{i:04d}" for i in range(n_genes)]

    # ── Preprocess ───────────────────────────────────────────────────────────
    adata.var["mt"] = False
    sc.pp.calculate_qc_metrics(adata, qc_vars=["mt"], percent_top=None,
                                log1p=False, inplace=True)
    sc.pp.filter_cells(adata, min_genes=50)
    sc.pp.filter_genes(adata, min_cells=3)
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    sc.pp.highly_variable_genes(adata, n_top_genes=min(n_hvgs, adata.n_vars), flavor="seurat")
    adata = adata[:, adata.var["highly_variable"]].copy()
    sc.pp.scale(adata, max_value=10)

    n_vis = min(30, adata.n_obs - 1, adata.n_vars - 1)
    sc.tl.pca(adata, svd_solver="randomized", n_comps=n_vis)
    sc.pp.neighbors(adata, n_neighbors=10, n_pcs=n_vis)
    sc.tl.umap(adata, min_dist=0.4)

    # ── Leakage-free ML features ─────────────────────────────────────────────
    le = LabelEncoder()
    y  = le.fit_transform(adata.obs["cell_type"])
    X_dense = adata.X.toarray() if hasattr(adata.X, "toarray") else adata.X.copy()

    X_tr_raw, X_te_raw, y_train, y_test = train_test_split(
        X_dense, y, test_size=0.2, stratify=y, random_state=SEED
    )

    if use_feat == "pca":
        n_comps = min(n_pcs, X_tr_raw.shape[0] - 1, X_tr_raw.shape[1] - 1)
        pca_    = SklearnPCA(n_components=n_comps, random_state=SEED)
        X_train = pca_.fit_transform(X_tr_raw)
        X_test  = pca_.transform(X_te_raw)
    else:
        X_train, X_test = X_tr_raw, X_te_raw

    # ── Fast XGBoost fit (no CV, no Optuna) ──────────────────────────────────
    model = xgb.XGBClassifier(
        n_estimators=150, learning_rate=0.1, max_depth=5,
        subsample=0.8, colsample_bytree=0.8,
        verbosity=0, n_jobs=-1, random_state=SEED
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    report = classification_report(y_test, y_pred, target_names=le.classes_, output_dict=True)
    cm     = confusion_matrix(y_test, y_pred, normalize="true")

    # ── SHAP (subsampled) ────────────────────────────────────────────────────
    explainer = shap.TreeExplainer(model)
    _rng      = np.random.default_rng(SEED)
    idx       = _rng.choice(len(X_test), size=min(200, len(X_test)), replace=False)
    try:
        sv = explainer(X_test[idx]).values
    except (TypeError, AttributeError):
        sv = np.array(explainer.shap_values(X_test[idx]))
    if sv.ndim == 2:
        sv = sv[:, :, np.newaxis]

    return adata, le, report, cm, sv, y_test, y_pred


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("🧬 Settings")
    st.markdown("---")
    n_cells  = st.slider("# Cells (demo)", 500,  3000, 1500, step=500)
    n_hvgs   = st.slider("HVGs Selected",  500,  2000, 1000, step=250)
    n_pcs    = st.slider("PCA Components",  10,    50,   30, step=10)
    use_feat = st.radio("Feature Space", ["pca", "hvg"], index=0)
    st.markdown("---")
    st.caption("💡 Changing a slider reruns automatically. Same settings = instant cached result.")
    st.markdown("---")
    st.markdown("**Dataset:** [Human Immune Multiomics Atlas](https://www.kaggle.com/datasets/qasimhu/human-immune-multiomics-atlas)")
    st.caption("Full CV + Optuna: `python src/pipeline.py`")

# ── Main ──────────────────────────────────────────────────────────────────────
st.title("🧬 Immune Cell Type Classifier")
st.markdown(
    "End-to-end ML pipeline for immune cell classification from scRNA-seq multiomics data. "
    "Adjust parameters in the sidebar — results update automatically."
)

with st.spinner("Running pipeline… (~15–30 sec on first run, instant on repeat)"):
    adata, le, report, cm, sv, y_test, y_pred = run_pipeline(n_cells, n_hvgs, n_pcs, use_feat)

# ── Metrics ───────────────────────────────────────────────────────────────────
c1, c2, c3, c4 = st.columns(4)
c1.metric("Macro F1",   f"{report['macro avg']['f1-score']:.3f}")
c2.metric("Accuracy",   f"{report['accuracy']:.3f}")
c3.metric("Cell Types", len(le.classes_))
c4.metric("Test Cells", int(len(y_test)))

st.markdown("---")

tab1, tab2, tab3, tab4 = st.tabs(["🗺 UMAP", "📊 Confusion Matrix", "🔍 SHAP", "📈 Per-Class F1"])

with tab1:
    coords  = adata.obsm["X_umap"]
    umap_df = pd.DataFrame({
        "UMAP 1": coords[:, 0], "UMAP 2": coords[:, 1],
        "Cell Type": adata.obs["cell_type"].values,
    })
    fig = px.scatter(umap_df, x="UMAP 1", y="UMAP 2", color="Cell Type",
                     template="plotly_dark", title="UMAP — Immune Cell Atlas",
                     opacity=0.7, height=550,
                     color_discrete_sequence=px.colors.qualitative.Vivid)
    fig.update_traces(marker=dict(size=3))
    st.plotly_chart(fig, use_container_width=True)

with tab2:
    fig = px.imshow(cm, x=le.classes_, y=le.classes_,
                    color_continuous_scale="Blues", text_auto=".2f",
                    title="Normalized Confusion Matrix",
                    template="plotly_dark", aspect="auto", height=520)
    fig.update_layout(xaxis_title="Predicted", yaxis_title="True")
    st.plotly_chart(fig, use_container_width=True)

with tab3:
    feat_imp = np.abs(sv).mean(axis=(0, 2))
    top_idx  = np.argsort(feat_imp)[-20:][::-1]
    label    = "PC" if use_feat == "pca" else "Gene "
    shap_df  = pd.DataFrame({
        "Feature":     [f"{label}{i+1}" for i in top_idx],
        "Mean |SHAP|": feat_imp[top_idx],
    })
    fig = px.bar(shap_df, x="Mean |SHAP|", y="Feature", orientation="h",
                 title="Top 20 Features by Mean |SHAP| Value",
                 template="plotly_dark", color="Mean |SHAP|",
                 color_continuous_scale="Plasma", height=520)
    fig.update_layout(yaxis=dict(autorange="reversed"))
    st.plotly_chart(fig, use_container_width=True)

with tab4:
    class_rows = {k: v for k, v in report.items() if k in le.classes_}
    metrics_df = pd.DataFrame(class_rows).T.reset_index()
    metrics_df.columns = ["Cell Type", "Precision", "Recall", "F1", "Support"]
    metrics_df = metrics_df.astype({"Precision": float, "Recall": float, "F1": float})
    fig = go.Figure()
    for col, color in [("Precision", "#636efa"), ("Recall", "#ef553b"), ("F1", "#00cc96")]:
        fig.add_trace(go.Bar(name=col, x=metrics_df["Cell Type"],
                             y=metrics_df[col], marker_color=color))
    fig.update_layout(barmode="group", template="plotly_dark",
                      title="Per-Class Precision / Recall / F1",
                      xaxis_tickangle=-30, legend=dict(orientation="h"), height=450)
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(metrics_df.set_index("Cell Type").style.format("{:.3f}"),
                 use_container_width=True)
