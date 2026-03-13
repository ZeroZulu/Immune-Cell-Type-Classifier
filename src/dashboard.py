"""
==============================================================================
Immune Cell Classifier — Interactive Streamlit Dashboard
Run with: streamlit run src/dashboard.py
==============================================================================
"""

import streamlit as st
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import scanpy as sc
import anndata as ad
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent))
from pipeline import (
    simulate_demo_data, preprocess, build_feature_matrix, get_models
)
import xgboost as xgb
from sklearn.metrics import classification_report, confusion_matrix
import shap

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Immune Cell Classifier",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .main { background-color: #0f1117; }
    .stMetric { background-color: #1a1d27; border-radius: 8px; padding: 10px; }
    h1, h2, h3 { color: #e0e0ff; }
</style>
""", unsafe_allow_html=True)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("🧬 Settings")
    st.markdown("---")
    n_cells      = st.slider("# Cells (demo)", 1000, 5000, 2000, step=500)
    n_hvgs       = st.slider("HVGs Selected",  500,  3000, 2000, step=500)
    n_pcs        = st.slider("PCA Components",  10,   100,   50, step=10)
    use_feat     = st.radio("Feature Space", ["pca", "hvg"], index=0)
    run_pipeline = st.button("▶ Run Pipeline", type="primary", use_container_width=True)
    st.markdown("---")
    st.markdown(
        "**Dataset:** [Human Immune Multiomics Atlas]"
        "(https://www.kaggle.com/datasets/qasimhu/human-immune-multiomics-atlas)"
    )
    st.markdown("**Model:** XGBoost + Optuna-tuned")

# ── Main ──────────────────────────────────────────────────────────────────────
st.title("🧬 Immune Cell Type Classifier")
st.markdown(
    "End-to-end ML pipeline for immune cell classification from scRNA-seq multiomics data. "
    "Adjust parameters in the sidebar and click **Run Pipeline**."
)

if "results" not in st.session_state and not run_pipeline:
    st.info("👈 Configure parameters and click **Run Pipeline** to start.")
    st.stop()

if run_pipeline:
    with st.spinner("Running pipeline..."):
        adata = simulate_demo_data(n_cells=n_cells)
        adata = preprocess(adata, n_hvgs=n_hvgs, n_pcs=n_pcs)

        # build_feature_matrix now returns a leakage-free train/test split
        X_train, X_test, y_train, y_test, le, pca_model = build_feature_matrix(
            adata, n_pcs=n_pcs, use=use_feat
        )

        # eval_metric omitted from constructor — dashboard never passes eval_set
        model = xgb.XGBClassifier(
            n_estimators=200, learning_rate=0.1, max_depth=6,
            verbosity=0, n_jobs=-1, random_state=42
        )
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)

        report = classification_report(
            y_test, y_pred, target_names=le.classes_, output_dict=True
        )
        cm = confusion_matrix(y_test, y_pred, normalize="true")

        # SHAP — unified callable API (>= 0.44) with legacy fallback
        explainer = shap.TreeExplainer(model)
        _rng      = np.random.default_rng(42)
        shap_idx  = _rng.choice(len(X_test), size=min(300, len(X_test)), replace=False)
        try:
            sv = explainer(X_test[shap_idx]).values
        except (TypeError, AttributeError):
            sv = np.array(explainer.shap_values(X_test[shap_idx]))
        if sv.ndim == 2:
            sv = sv[:, :, np.newaxis]

        st.session_state["results"] = dict(
            adata=adata, le=le, report=report, cm=cm,
            sv=sv, y_test=y_test, y_pred=y_pred, y_prob=y_prob
        )

# ── Display results ───────────────────────────────────────────────────────────
if "results" in st.session_state:
    r                             = st.session_state["results"]
    adata, le, report, cm        = r["adata"], r["le"], r["report"], r["cm"]
    sv, y_test, y_pred           = r["sv"], r["y_test"], r["y_pred"]

    # Top-level metrics
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Macro F1",   f"{report['macro avg']['f1-score']:.3f}")
    col2.metric("Accuracy",   f"{report['accuracy']:.3f}")
    col3.metric("Cell Types", len(le.classes_))
    col4.metric("Test Cells", len(y_test))

    st.markdown("---")

    tab1, tab2, tab3, tab4 = st.tabs(["🗺 UMAP", "📊 Confusion Matrix", "🔍 SHAP", "📈 Per-Class F1"])

    # ── UMAP ─────────────────────────────────────────────────────────────────
    with tab1:
        coords  = adata.obsm["X_umap"]
        umap_df = pd.DataFrame({
            "UMAP 1":    coords[:, 0],
            "UMAP 2":    coords[:, 1],
            "Cell Type": adata.obs["cell_type"].values,
        })
        fig = px.scatter(
            umap_df, x="UMAP 1", y="UMAP 2", color="Cell Type",
            template="plotly_dark", title="UMAP — Immune Cell Atlas",
            opacity=0.7, width=900, height=600,
            color_discrete_sequence=px.colors.qualitative.Vivid,
        )
        fig.update_traces(marker=dict(size=3))
        st.plotly_chart(fig, use_container_width=True)

    # ── Confusion Matrix ──────────────────────────────────────────────────────
    with tab2:
        fig = px.imshow(
            cm, x=le.classes_, y=le.classes_,
            color_continuous_scale="Blues", text_auto=".2f",
            title="Normalized Confusion Matrix",
            template="plotly_dark", aspect="auto"
        )
        fig.update_layout(xaxis_title="Predicted", yaxis_title="True")
        st.plotly_chart(fig, use_container_width=True)

    # ── SHAP ──────────────────────────────────────────────────────────────────
    with tab3:
        feat_imp = np.abs(sv).mean(axis=(0, 2))   # (features,)
        top_idx  = np.argsort(feat_imp)[-20:][::-1]
        shap_df  = pd.DataFrame({
            "Feature":     [f"PC{i+1}" for i in top_idx],
            "Mean |SHAP|": feat_imp[top_idx],
        })
        fig = px.bar(
            shap_df, x="Mean |SHAP|", y="Feature", orientation="h",
            title="Top 20 Features by SHAP Importance",
            template="plotly_dark", color="Mean |SHAP|",
            color_continuous_scale="Plasma"
        )
        fig.update_layout(yaxis=dict(autorange="reversed"))
        st.plotly_chart(fig, use_container_width=True)

    # ── Per-class F1 ──────────────────────────────────────────────────────────
    with tab4:
        class_metrics = {k: v for k, v in report.items() if k in le.classes_}
        metrics_df    = pd.DataFrame(class_metrics).T.reset_index()
        metrics_df.columns = ["Cell Type", "Precision", "Recall", "F1", "Support"]
        metrics_df    = metrics_df.astype({"Precision": float, "Recall": float, "F1": float})

        fig = go.Figure()
        for col, color in [("Precision", "#636efa"), ("Recall", "#ef553b"), ("F1", "#00cc96")]:
            fig.add_trace(go.Bar(
                name=col, x=metrics_df["Cell Type"], y=metrics_df[col],
                marker_color=color
            ))
        fig.update_layout(
            barmode="group", template="plotly_dark",
            title="Per-Class Precision / Recall / F1",
            xaxis_tickangle=-30, legend=dict(orientation="h")
        )
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(
            metrics_df.set_index("Cell Type").style.format("{:.3f}"),
            use_container_width=True
        )
