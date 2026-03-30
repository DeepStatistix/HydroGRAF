# HydroGRAF Pipeline: Preprocessing, Imputation, and Forecasting

## 📌 Overview

This repository provides a **modular demonstration pipeline** for spatio-temporal streamflow modeling using the **HydroGRAF framework**.

The pipeline consists of three main components:

1. **Preprocessing** – data cleaning and feature construction
2. **Imputation** – gap-filling using machine learning + uncertainty estimation
3. **Forecasting** – HydroGRAF model for basin-aware prediction

---

## ⚠️ Important Disclaimer

> This repository is intended **only to demonstrate the workflow and architecture** of the HydroGRAF pipeline.

* ❌ This is **NOT the exact code used for final results in the paper**
* ❌ Full reproducibility of reported results is **NOT guaranteed**
* ❌ Some steps are simplified or modularized for clarity

✔ The purpose is to:

* Illustrate the **pipeline design**
* Provide a **reference implementation**
* Enable **further research and adaptation**

---

# 🔹 1. Preprocessing

### 📄 File: `preprocessing.py`

This module performs **basic data preparation and feature engineering**.

## ✔ Key Steps

### 1. Data Loading

* Reads raw Excel data
* Standardizes column names
* Renames key fields:

  * `week_end → date`
  * `station → reading_station`
  * `discharge → discharge_mean_cumecs`

---

### 2. Data Cleaning

* Converts date to datetime
* Standardizes station and tributary names
* Removes negative discharge values
* Sorts data by station and time

---

### 3. Feature Engineering

#### Temporal Features

* Week of year
* Month
* Year

#### Seasonal (Fourier) Features

* sin(2πt/52)
* cos(2πt/52)

#### Lag Features

* lag1 to lag4 discharge values

---

### 4. Basic Imputation (Fallback Only)

* Uses **seasonal median (week-based)**
* Ensures no missing values before modeling

---

### 📤 Output

* `processed_data.csv`

---

# 🔹 2. Imputation

### 📄 File: `imputation.py`

This module performs **advanced gap filling with uncertainty estimation**.

---

## ✔ Key Components

### 1. Feature Construction

* Fourier seasonal terms
* Lag-based features
* Station-wise modeling

---

### 2. Automatic Lag Selection

* Uses **PACF (Partial Autocorrelation Function)**
* Selects statistically relevant lags

---

### 3. Model Selection

* Evaluates configurations using:

  * Random Forest
  * MAE-based validation

---

### 4. Ensemble Imputation

* Uses **XGBoost ensemble**
* Produces:

  * Mean prediction
  * Lower bound (5%)
  * Upper bound (95%)

---

### 5. Fallback Strategy

* If insufficient data:

  * Uses seasonal median

---

### 6. Bias Correction

* Applies **quantile mapping**
* Corrects distribution mismatch between:

  * Observed vs imputed values

---

### 📤 Output

* `final_imputed_data.csv`
* Includes:

  * `was_imputed`
  * `uncertainty_low`
  * `uncertainty_high`
  * `discharge_bc` (bias-corrected)

---

# 🔹 3. Forecasting (HydroGRAF)

### 📄 File: `forecasting/forecasting_model.py`

This module implements the **HydroGRAF model** .

---

## 🧠 Model Architecture

```text
Input Features
   ↓
Graph Construction (A_func, A_shape, A_dir)
   ↓
Graph Fusion (learnable α)
   ↓
Graph Convolution (GCN)
   ↓
Temporal Encoding (LSTM)
   ↓
Masked Cross-Node Attention (2-hop constraint)
   ↓
Forecast Output
```

---

## 📊 Input Features

Each node (station) includes:

### Hydrological Variables

* Discharge (Q)
* Precipitation (P)
* Temperature (T)
* Snowfall (SF)
* Snowmelt (SM)

### Climate Signals

* ENSO
* NAO
* DMI

### Seasonal Encoding

* sin / cos weekly cycle

### Node Metadata

* Role indicator (main stem vs tributary)

---

## 🌐 Graph Construction

Three adjacency matrices:

* **A_func** → functional similarity
* **A_shape** → seasonal similarity
* **A_dir** → hydrological direction

Fused as:

```
A = row-norm((σ(α) A_func + (1 - σ(α)) A_shape) ⊙ 1(A_dir > 0))
```

---

## 🔍 Attention Mechanism

* Masked attention restricted to:

  * Self
  * 1-hop neighbors
  * 2-hop hydrological connections

---

## 📈 Output

* Predicts **next-step discharge**
* Returns:

  * `y_hat` → prediction
  * `attn` → attention weights
  * `alpha` → graph fusion weight

---

# 📁 Repository Structure

```text
preprocessing.py
imputation.py
forecasting/
    └── forecasting_model.py
```

---

# 🚀 Example Usage

```python
from forecasting.forecasting_model import HydroGRAF

model = HydroGRAF(nfeat=11, n_nodes=N)

y_hat, attn, alpha = model(X_seq, Af, As, Adir, attn_mask)
```

---

# 📊 Evaluation (Full Study)

The complete research (not fully included here) evaluates:

* MAE, RMSE
* NSE, KGE
* Directional Accuracy
* Probabilistic metrics (CRPS, Pinball Loss)

---

# 🔬 Notes for Researchers

* This repository is a **reference implementation**
* For full reproduction:

  * Rebuild preprocessing pipeline
  * Tune hyperparameters
  * Reconstruct graph construction steps

---

# 🚧 Not Included

* Full training pipeline used in experiments
* Exact hyperparameter tuning
* Complete reproducibility setup

---

# 🚀 Future Extensions

* Multi-horizon forecasting
* Probabilistic outputs
* Real-time deployment
* Physics-informed constraints

---

# 🤝 Acknowledgment

This work contributes to:

* Hydrological forecasting
* Graph neural networks
* Climate-informed modeling

---

## 📖 Citation

If you use this work, please cite both the software and the dataset:

**Software (HydroGRAF):**
Gul, A. (2026). *DeepStatistix/HydroGRAF: HydroGRAF v1.2 – Zenodo trigger release (V1.2)*. Zenodo.
https://doi.org/10.5281/zenodo.19332541

**Dataset (ERA5-Land Jhelum Basin):**
Gul, A. (2026). *ERA5-Land Meteorological Dataset for Jhelum Basin (HydroGRAF Study) (1.2)* [Data set]. Zenodo.
https://doi.org/10.5281/zenodo.19332576

### BibTeX

```bibtex
@software{gul2026hydrograf,
  author       = {Gul, Aqib},
  title        = {HydroGRAF v1.2 – Hybrid discharge reconstruction and basin-aware streamflow forecasting},
  year         = {2026},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.19332541}
}

@dataset{gul2026era5,
  author       = {Gul, Aqib},
  title        = {ERA5-Land Meteorological Dataset for Jhelum Basin (HydroGRAF Study)},
  year         = {2026},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.19332576}
}
```
---

# ⭐ Final Note

If you find this useful:

* ⭐ Star the repository
* 📄 Cite the associated work (when available)

---
