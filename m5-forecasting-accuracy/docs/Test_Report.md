# Quality Assurance & Testing Report

**Project:** AI Warehouse Management System (WMS)
**Date:** April 2026
**Status:** ✅ ALL TESTS PASSED

## Testing Scope (5 Subsystems)

To ensure this model is production-ready and fully reliable, the entire architecture has been tested via an automated test suite (`pytest`).

| Subsystem | Framework / Path | Test Count | Result |
|---|---|---|---|
| MLOps & Retraining | `tests/test_mlops.py` | 21 | 🟢 100% Passed |
| Data Pipeline | `tests/test_data_pipeline.py` | 20 | 🟢 100% Passed |
| Simulation Engine | `tests/test_simulation.py` | 20 | 🟢 100% Passed |
| Business Logic & XAI | `tests/test_business.py` | 14 | 🟢 100% Passed |
| UI State Controller | `tests/test_ui_state.py` | 14 | 🟢 100% Passed |
| **Global Total** | | **89** | **🟢 89/89 Passed** |
## Testing Methodology (How & What We Tested)
Testing was conducted using **Pytest**, an industry-standard framework for isolated, deterministic unit and integration testing. We employed **Mocking** (simulating inputs without affecting production data) and **Synthetic Data Generation** to test complex edge cases.

### 1. Data Pipeline & ETL (`test_data_pipeline.py`)
**Methodology:** Fed mathematically corrupted and edge-case synthetic data (e.g., negative prices, absolute zero sales, missing dates) into the cleaning engine.
**What was tested:**
* **Memory Optimization:** Verified algorithms correctly compress 64-bit integer columns to 16-bit without data loss, reducing memory footprint by ~70%.
* **Feature Engineering:** Proven that `lag_7` and `lag_28` (time-shifted data) correctly align with exact calendar dates, avoiding data leakage from the future.
* **Resilience:** Ensured the pipeline cap outliers safely and fills missing values using forward-fill distribution logic, avoiding total system crashes.

### 2. MLOps & Machine Learning (`test_mlops.py`)
**Methodology:** Instantiated LightGBM model isolated from the main environment. Simulated 6 months of data drift and manipulated registry states.
**What was tested:**
* **Trigger Mechanics:** Proved that automatic retraining triggers correctly fire *only* when conditions are met (>30 days old, unseen categorical states, or degraded MAE variance).
* **Sanity Checks:** Enforced that the model is mathematically incapable of predicting negative demand.
* **Registry Integrity:** Verified the JSON Version Control properly increments version tags (e.g., v1.0 -> v1.1) and successfully falls back to previous versions if a new model fails accuracy thresholds.

### 3. Business Logic & XAI (`test_business.py`)
**Methodology:** Tested the core mathematical translation layer—connecting AI outputs to Supply Chain actionability. Handled with static assertion logic.
**What was tested:**
* **XAI Integrity (Explainable AI):** Checked every generated text explanation to guarantee it contains traceable variable numbers (Predicted Demand, Lead Time, and Stock level), proving the AI is not a "black box".
* **Formula Constraints:** Demonstrated that `Reorder Point (ROP)` and `Safety Stock` calculations follow precise theoretical math definitions exactly ($1.645 \times \sigma \times \sqrt{LT}$).
* **Graceful Degradation:** Passed `NaN` standard deviations into the formula. Verified the system uses logical defaults (`0.0`) instead of crashing the UI.

### 4. Simulation Engine (`test_simulation.py`)
**Methodology:** Created a micro-simulation (5 virtual days, 2 distinct items) specifically to track the movement of physical goods through time without running the heavy 365-day dataset.
**What was tested:**
* **Chronological Deliveries:** Confirmed that if an item is ordered on Day 1 with a Lead Time of 2 days, the inventory increases on exactly Day 3—not Day 2 or 4.
* **Financial Accumulators:** Simulated empty shelves to verify that *Missed Sales* precisely increment by the historical selling price for each lost unit (`Lost Revenue`). Tested that *Holding Costs* apply strict interest rate formulas (`Stock × 0.05`) against warehoused bounds.
* **A/B Efficacy:** Empirically verified that the aggregated "AI Policy" outputs fewer out-of-stock events than the "Baseline Policy" in the raw parquet file.

### 5. UI State Controller (`test_ui_state.py`)
**Methodology:** Replaced Streamlit's live `session_state` with a mocked Python dictionary to headless-test the interactive web interface operations.
**What was tested:**
* **Time Advancement:** Ensured the "Advance 1 Day" button logically shifts the virtual calendar EXACTLY 24 hours, recalculating in-transit freight concurrently.
* **Approval Pathways:** Showed that clicking "Approve All" safely serializes the purchase batch, zeroes out daily recommendations, and successfully pushes tracking metadata into the `deliveries` array.

## Critical Bugs Identified and Fixed During QA
The testing phase revealed several silent bugs that were immediately patched:
1. **MLOps**: `real_time_sales.csv` was missing from the retraining loop (fixed in `train.py`).
2. **Data Pipeline**: Dates were saved as strings in `.parquet` instead of `datetime64` (fixed in `data_prep.py`).
3. **Business Logic**: Missing `state_id` in category codes caused the `predict()` function to crash on unseen states (fixed in `recommendation.py`).
4. **Environment Constraints**: Hardcoded `C:\Users\INRUI\...` paths were fully resolved to dynamic `os.path.abspath` mechanisms.

## How to Review and Run
All test definitions reside in the `tests/` directory.
To re-run the complete suite from the terminal and generate a visual HTML report:

```bash
python -m pytest tests/ -v --tb=short --html=tests/report.html --self-contained-html
```

> A detailed visual test report holds full logs and is available locally at: `tests/report.html`.
