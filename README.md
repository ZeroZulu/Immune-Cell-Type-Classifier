<div align="center">

# 🧬 Immune Cell Type Classifier

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](#)
[![Kaggle](https://img.shields.io/badge/Kaggle-Notebook-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white)](https://www.kaggle.com/datasets/qasimhu/human-immune-multiomics-atlas)
[![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://immune-cell-type-classifier-sajvphyapp3vfcgsgr5hrnp.streamlit.app)
[![License](https://img.shields.io/badge/License-MIT-f59e0b?style=for-the-badge)](#license)

*Classifying 8 human immune cell types from single-cell RNA-seq data — because your immune system deserves better than eyeballing gene expression plots.*

</div>

---

## 🔬 What This Does

End-to-end ML pipeline for immune cell type classification from the **Human Immune Multiomics Atlas** (Kaggle). Takes raw scRNA-seq count matrices, runs a full preprocessing → benchmark → Bayesian tuning → SHAP explainability pipeline, and serves results through an interactive Streamlit dashboard.

**Key ML design decision:** PCA is fit on training rows only (`sklearn.decomposition.PCA`), not on the full dataset — a common leakage bug in scRNA-seq workflows that inflates test scores.

---

## 📊 Key Results

```
┌─────────────────────────────────────────────────────────┐
│  Cell types classified : 8   (CD4+T, CD8+T, NK, B cell, │
│                               Monocyte, DC, Treg, Plasma)│
│  Best model            : XGBoost (Optuna-tuned)          │
│  Macro F1 (real data)  : ~0.963  ±0.008                  │
│  ROC-AUC (OvR)         : ~0.99+                          │
│  Optuna trials         : 100  (TPE sampler)               │
│  Hardest boundary      : Monocyte vs DC (shared myeloid) │
└─────────────────────────────────────────────────────────┘
```

> Demo mode uses well-separated synthetic clusters and produces near-perfect scores (≥ 0.999). Real data scores reflect genuine biological overlap.

---

## 🚀 Quickstart

```bash
git clone https://github.com/<your-username>/immune-cell-classifier.git
cd immune-cell-classifier
pip install -r requirements.txt
```

**Download data** (or skip — pipeline auto-generates synthetic demo data):
```bash
kaggle datasets download -d qasimhu/human-immune-multiomics-atlas
unzip human-immune-multiomics-atlas.zip -d data/
```

**Run pipeline:**
```bash
python src/pipeline.py                              # synthetic demo
python src/pipeline.py --data data/your_file.h5ad  # real data
python src/pipeline.py --no-tune                   # skip Optuna (faster)
```

**Launch dashboard:**
```bash
streamlit run src/dashboard.py
```

---

## 🗂️ Project Structure

```
immune_cell_classifier/
├── src/
│   ├── pipeline.py       # Full ML pipeline (preprocessing → artifacts)
│   └── dashboard.py      # Streamlit app (fast demo — no CV/Optuna)
├── notebooks/
│   └── immune-cell-type-classifier.ipynb
├── data/                 # Place .h5ad or .csv here (gitignored)
├── outputs/              # benchmark_results.csv, classification_report.csv, *.pkl
├── figures/
│   └── classifier_dashboard.png
├── requirements.txt
└── README.md
```

---

## 🛠️ Stack

| Layer | Tools |
|---|---|
| scRNA-seq | `Scanpy`, `AnnData` |
| ML | `XGBoost`, `scikit-learn` |
| Tuning | `Optuna` (TPE sampler, 100 trials) |
| Explainability | `SHAP ≥ 0.44` (unified callable API) |
| Visualization | `matplotlib`, `seaborn`, `Plotly` |
| Dashboard | `Streamlit` |

---

## 🖼️ Dashboard Preview

![Classifier Dashboard](figures/classifier_dashboard.png)

---

## 🗺️ Future Directions

- [ ] scATAC-seq integration (CITE-seq multi-omics)
- [ ] Graph neural network over k-NN cell graph (PyTorch Geometric)
- [ ] Benchmark against scANVI (variational autoencoder baseline)
- [ ] FastAPI model serving endpoint
- [ ] Harmony / scVI batch correction for multi-donor generalization

---

## 📄 Citation

```bibtex
@dataset{human_immune_multiomics_atlas,
  title  = {Human Immune Multiomics Atlas},
  author = {Qasim Hu},
  year   = {2024},
  url    = {https://www.kaggle.com/datasets/qasimhu/human-immune-multiomics-atlas}
}
```

---

## 📜 License

MIT — see `LICENSE` for details.
