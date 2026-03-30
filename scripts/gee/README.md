# ERA5 Data Extraction using Google Earth Engine

## 📌 Overview

This folder contains Google Earth Engine (GEE) scripts used to extract **ERA5-Land meteorological variables** for multiple hydrological stations in the Jhelum Basin.

The extracted data is used as input for the HydroGRAF preprocessing and forecasting pipeline.

---

## 🌍 Dataset

Source: ECMWF ERA5-Land Hourly
Platform: Google Earth Engine

Variables extracted:

* Total precipitation
* Snowfall
* Snowmelt
* 2m temperature
* Runoff

---

## 📍 Stations

The script extracts data for multiple gauging stations across the basin, including:

* Asham
* Khanbal
* Munshibagh
* Sangam
* Baramulla
* Sopore

(Additional stations can be added or modified in the script)

---

## ⚙️ Processing Steps

1. Load ERA5 hourly dataset
2. Convert hourly data to **daily aggregates**:

   * Mean → temperature, runoff
   * Sum → precipitation, snowfall, snowmelt
3. Extract values at station locations
4. Export results as CSV files

---

## 📅 Temporal Coverage

* Start Year: 2006
* End Year: 2025

Each year is exported as a separate CSV file.

---

## 🚀 How to Use

1. Open the Google Earth Engine Code Editor
2. Copy and paste `era5_extraction.js`
3. Run the script
4. Check the **Tasks tab**
5. Click *Run* to export data

---

## 📤 Output

* CSV files per year
* Stored in Google Drive folder:

```
ERA5_Stations/
```

Each file contains:

* Date
* Station name
* ERA5 variables

---

## 🔗 Integration with Pipeline

The exported CSV files should be:

1. Combined into a single dataset
2. Used as input to:

   * `preprocessing.py`
   * `imputation_pipeline.py`
   * `forecasting_model.py`

---

## ⚠️ Notes

* Export scale is set to 1000 m
* Modify station coordinates as needed
* Ensure Google Drive storage availability

---

## 🔬 Reproducibility

This script provides a **transparent and reproducible workflow** for extracting climate variables used in the HydroGRAF framework.

---
