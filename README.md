<<<<<<< HEAD
=======
[README.md](https://github.com/user-attachments/files/36772118/README.md)
>>>>>>> 5af782fd1417860f65c84e5eadd5b2f2d198a5e9
# GO-Concrete CS Lab

**Graphene Oxide-Modified Concrete Compressive Strength Prediction & Explainable AI Platform**

An interactive, publication-grade Streamlit web application for predicting and interpreting the compressive strength (`CS`, MPa) of graphene oxide (GO)-modified cementitious composites using a curated 200-sample dataset (172 literature + 28 experimental records).

---

## Features

- **Direct-to-Workspace Scientific UI** — Clean Obsidian Slate Dark and Academic Light themes with `Inter` and `JetBrains Mono` (`tabular-nums`) typography, synchronized Plotly/Matplotlib plots, and a **Methodology & Guide** dialog.
- **Single-Purpose Mix Design Sidebar** — Presets (*Dataset Median*, *High-Strength Example*, *Low-GO Example*, *Random Unseen Test Specimen*), seven synced slider + numeric controls within exact experimental bounds (`SC`, `GD`, `GT`, `GC`, `w/b`, `US`, `CA`), and **Reset to Median**.
- **Predict Tab**
  - Real-time predicted `CS` (MPa), delta vs. dataset median (`47.20 MPa`), and strength classification.
  - Interactive **Model Accuracy** switcher across all 6 trained models (`PSO-XGBoost`, `XGBoost`, `RF`, `DT`, `KNN`, `SVR`) with live Test R², RMSE, MAE, and 5-fold CV R².
  - **Training Envelope Check** using standardized nearest-neighbor distance and per-feature training bounds.
  - **6-Model Live Comparison** bar chart and **Local Feature Contribution (SHAP)** waterfall plot (300 DPI PNG export).
  - Expandable **1D What-If Sensitivity Curve** and **Batch CSV Prediction** engine (template download, multi-model scoring, CSV export).
- **Benchmarks Tab**
  - Formatted generalization & overfitting diagnostics table (CSV export).
  - Sub-tabs: **Parity Plots** (Training vs. Unseen Testing, toggleable ±20% error band), **REC Curves** (0–22 MPa tolerance), and **2-Panel Taylor Diagrams** (300 DPI PNG export).
- **Explainability Tab**
  - Sub-tabs: **Global SHAP** (Mean |SHAP| bar + beeswarm), **Feature Dependence** (Top-4 main-effect & interaction plots), **PDP & ICE** (3×3 grid with toggleable ICE overlays), and **Local Specimen Audit** (searchable 40 held-out test specimens with side-by-side TreeSHAP and lazy-computed LIME surrogate plots).
- **Dataset Tab**
  - Sub-tabs: **Data Table** (expression filter such as `CS > 70` or `w/b <= 0.35` + CSV export), **Descriptive Stats** (Table 1 + CSV export), **Correlations** (`RdBu_r` Pearson heatmap), and **Distributions** (brushable parallel coordinates + 3×3 bivariate KDE density contours).

---

## Verified Model Benchmarks

Strict leakage-free split: **80% Training (`n = 160`) / 20% Unseen Testing (`n = 40`)**, `random_state = 42`. 5-fold cross-validation (`KFold(n_splits=5, shuffle=True, random_state=42)`) is performed strictly on the training set.

| Model | Train R² | 5-Fold CV R² (Mean ± SD) | CV RMSE (MPa) | Test R² | Test RMSE (MPa) | Test MAE (MPa) | R² Gap (Tr − Te) | Fit Diagnosis |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **PSO-XGBoost** | **0.9985** | **0.9289 ± 0.0286** | **4.6778** | **0.9715** | **3.0080** | **2.1014** | 0.0270 | Well-Generalized |
| XGBoost | 0.9781 | 0.9049 ± 0.0405 | 5.3600 | 0.9463 | 4.1306 | 3.0274 | 0.0318 | Well-Generalized |
| RF | 0.9549 | 0.8546 ± 0.0867 | 6.4919 | 0.9246 | 4.8913 | 3.6912 | 0.0303 | Well-Generalized |
| DT | 0.9038 | 0.8016 ± 0.0693 | 7.8030 | 0.8922 | 5.8505 | 4.3610 | 0.0116 | Well-Generalized |
| KNN | 1.0000 | 0.8592 ± 0.0081 | 6.7267 | 0.8442 | 7.0321 | 5.0307 | 0.1558 | Overfitting |
| SVR | 0.8602 | 0.7669 ± 0.0370 | 8.6051 | 0.5646 | 11.7569 | 8.5501 | 0.2955 | Underfitting / Poor Fit |

---

## Input & Target Parameters (`n = 200`)

| Symbol | Parameter | Unit | Range | Default (Median) |
|---|---|---|---|---:|
| `SC` | Sand-to-Cement Ratio | ratio | 0.000 – 3.000 | 1.69 |
| `GD` | GO Lateral Diameter | µm | 0.072 – 50.000 | 2.00 |
| `GT` | GO Nanosheet Thickness | nm | 0.700 – 27.600 | 2.00 |
| `GC` | GO Dosage Content | wt.% | 0.000 – 6.400 | 0.05 |
| `w/b` | Water-to-Binder Ratio | ratio | 0.200 – 0.720 | 0.40 |
| `US` | Ultrasonication Duration | h | 0.000 – 3.000 | 0.50 |
| `CA` | Curing Age | days | 1.000 – 90.000 | 28 |
| **`CS`** | **Compressive Strength (Target)** | **MPa** | **14.60 – 94.30** | **47.20** |

---

## Repository Structure

```text
.
├── .gitignore
├── .streamlit/
│   └── config.toml                # Default Obsidian Slate dark theme
├── data/
│   └── dataset for machine learning.csv
├── models/                        # Zero-pickle portable artifacts (committed)
│   ├── pso_xgboost.json           # Native XGBoost JSON model
│   ├── xgboost.json               # Native XGBoost JSON model
│   ├── precomputed_xai.npz        # Compressed NumPy archive (allow_pickle=False)
│   ├── xai_meta.json              # Feature names, interactions & metadata
│   └── metrics_summary.json       # Precomputed Train/CV/Test metrics & Table 1
├── src/
│   ├── __init__.py
│   ├── config.py                  # Feature metadata, bounds & colorblind-safe palette
│   ├── pipeline.py                # Shared leakage-free training & portable I/O
│   ├── plots.py                   # Dark/Light Plotly & 300 DPI Matplotlib figures
│   └── theme.py                   # Design system CSS & safe render_html helper
├── train_models.py                # Offline training & artifact export script
├── app.py                         # Main Streamlit application
└── requirements.txt
```

---

## Architecture Highlights (Zero-Pickle & Low-CPU)

- **Cross-version portable**: No `.joblib` / `.pkl` files are loaded at runtime. XGBoost and PSO-XGBoost load from native JSON; global SHAP, splits, predictions, and 1D-PDP/ICE grids load from `precomputed_xai.npz` (`allow_pickle=False`); the four lightweight scikit-learn baselines (`SVR`, `KNN`, `DT`, `RF`) fit in memory on 160 rows in milliseconds.
- **Single-threaded safety**: Every model and CV call uses `n_jobs=1` to avoid thread contention on free Streamlit Community Cloud containers.
- **Lazy explainability**: `shap` and `lime` are imported lazily only when local explanations are rendered, keeping cold startup fast (~0.3 s locally).

---

## Local Setup & Usage

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. (Optional) Regenerate portable model & XAI artifacts
python train_models.py

# 4. Run the Streamlit app
streamlit run app.py
```

---

## Streamlit Community Cloud Deployment

1. Push the repository (including `data/` and `models/`) to GitHub.
2. In Streamlit Community Cloud, click **New app**, select the repository/branch, and set **Main file path** to `app.py`.
3. Click **Deploy**. No extra environment variables or secrets are required.
