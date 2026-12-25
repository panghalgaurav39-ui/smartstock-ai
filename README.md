# SmartStock AI — Universal AI-Powered Inventory Intelligence Platform

SmartStock AI is a modular, reusable inventory intelligence and demand forecasting platform designed to work across retail, grocery, apparel, electronics, and other product-based businesses **without requiring companies to restructure their existing spreadsheets**.

Its core differentiator is the **Universal Data Integration Engine**, which automatically detects column types and dataset roles, maps arbitrary company column names to canonical roles, flags uncertain matches for human confirmation, validates data quality, and safely integrates compatible sales and inventory datasets.

## Key Features

- **Universal Data Integration Engine** (`modules/schema_detection.py`, `modules/data_ingestion.py`, `modules/data_validation.py`)
  - Supports CSV and Excel (`.xlsx`, `.xls`) uploads with sheet selection.
  - Intelligent exact, synonym, token-overlap, and fuzzy column matching with type checks.
  - Never silently maps uncertain columns — flags matches below 85% confidence for manual review.
  - Comprehensive Data Quality Report (completeness, duplicates, outliers, sentinel SCD Type 2 dates).
  - Automatic join-key discovery with overlap percentages and clear incompatibility errors.
- **Preprocessing & Leak-Free Feature Engineering** (`modules/data_preprocessing.py`, `modules/feature_engineering.py`)
  - Handles SCD Type 2 inventory snapshots (`Start Date` / `End Date`, including far-future markers like `9999-12-31`) without double-counting historical stock.
  - Explicit return handling (Gross demand vs Net demand).
  - Strictly shifted lag (`1, 7, 14, 28`) and rolling features (`7, 14, 28`) to prevent data leakage.
- **Machine Learning Demand Forecasting** (`modules/demand_forecasting.py`)
  - Baseline **Linear Regression** (`StandardScaler` pipeline) and primary **Random Forest Regressor**.
  - Strict chronological train/test splitting (no random shuffling).
  - Real holdout metrics: **MAE, RMSE, R², WAPE**.
  - Recursive multi-step forecasts for **7, 15, and 30 days**, clearly distinguished from actuals.
  - Refuses to train fake models when a product has insufficient history (`< 30` days or `< 5` active sales days).
- **Inventory Intelligence & Rule-Based Stockout Risk** (`modules/inventory_analysis.py`, `modules/stockout_risk.py`, `modules/recommendations.py`)
  - Identifies increasing, declining, unusually high, and low historical sales products.
  - Transparent rule-based risk classification (`High Risk`, `Medium Risk`, `Low Risk`, `Unavailable`) with human-readable reasons (never claims to be a supervised stockout ML model when ground-truth labels are absent).
  - Never fabricates missing fields such as supplier lead time or reorder point.
- **Interactive SaaS Dashboard** (`app.py`, `components/`)
  - 6 full pages: **Overview**, **Demand Forecasting**, **Inventory Analytics**, **Risk Analysis**, **Data Integration**, **Export Reports**.
  - One-click CSV, JSON, and Markdown exports.

## Project Structure

```text
smartstock/
├── app.py
├── requirements.txt
├── README.md
├── data/
│   ├── uploads/
│   └── processed/
├── modules/
│   ├── data_ingestion.py
│   ├── data_validation.py
│   ├── schema_detection.py
│   ├── data_preprocessing.py
│   ├── feature_engineering.py
│   ├── demand_forecasting.py
│   ├── inventory_analysis.py
│   ├── stockout_risk.py
│   └── recommendations.py
├── components/
│   ├── dashboard.py
│   ├── charts.py
│   └── sidebar.py
├── utils/
│   ├── metrics.py
│   └── helpers.py
├── models/
│   └── saved_models/
└── tests/
    ├── test_ingestion.py
    ├── test_preprocessing.py
    └── test_forecasting.py
```

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Running Tests

```bash
pytest -v
```
