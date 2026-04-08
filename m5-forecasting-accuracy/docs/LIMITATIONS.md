# Known Limitations & Future Improvements

> This document is part of the project's technical documentation.
> It serves two purposes: honest academic reporting and a roadmap for future development.
> Limitations are not failures — they are conscious trade-offs made within the scope of this prototype.

---

## Security & Access Control

### L-01: Simplified Authentication
**Current state:** The login screen uses passwords stored in plaintext in `config/users.json`.
**Why:** Streamlit does not natively support server-side session management or OAuth. Implementing a proper auth layer (e.g., Auth0, JWT tokens) requires a backend server (FastAPI/Flask), which is outside the scope of this prototype.
**Production fix:** Integrate with an identity provider (e.g., Azure Active Directory, Auth0) via OAuth 2.0. Replace `config/users.json` with a proper user database (PostgreSQL + bcrypt hashing).

### L-02: Role Permissions Are UI-Only
**Current state:** RBAC (Role-Based Access Control) is enforced only in the Streamlit UI — a technically savvy user could bypass it by directly calling Python functions.
**Production fix:** Move authorization checks into the business logic layer, not the presentation layer. Every API endpoint / function should verify the caller's role independently.

---

## Model & Machine Learning

### L-03: Model Trained on Historical Sales, Not True Demand
**Current state:** The M5 dataset records *actual sales*, not *customer demand*. If an item was out of stock, the sales record shows zero — masking the true demand. The model therefore slightly underestimates demand for popular items.
**Production fix:** Incorporate demand sensing from external signals (web traffic, search trends, competitor pricing) to estimate true latent demand.

### L-04: No Perishability / Expiry Logic
**Current state:** The simulation assumes all inventory is non-perishable. In reality, FOODS items expire, creating a shrinkage cost not captured in the model.
**Impact:** Holding costs for FOODS are understated. The AI benefit may be even larger in practice because it reduces overstock and therefore reduces food waste.
**Production fix:** Add an item-level `shelf_life_days` parameter. Items held beyond shelf life are written off at full cost.

### L-05: Flat Unit Price Assumption
**Current state:** A uniform price of $3.50/unit is used for financial calculations. In reality, prices vary from $0.50 (candy) to $50+ (electronics).
**Production fix:** Use actual `sell_price` from the M5 dataset per item per day for all financial calculations.

### L-06: Cold Start Uses Category Averages Only
**Current state:** New items (not seen during training) fall back to LightGBM's category-level learned splits. This is a reasonable approximation but may be inaccurate for items with unusual demand patterns.
**Production fix:** Implement a dedicated Cold Start Module that collects 7–28 days of sales history for new items before switching to the full model.

### L-07: Single Store Simulation
**Current state:** The 365-day A/B simulation runs only on store `CA_1`. Results may not generalize to all 10 stores across 3 states.
**Production fix:** Run the simulation across all stores and report per-store and aggregate results.

---

## Data Pipeline

### L-08: Lag Features Require Warmup Period
**Current state:** `lag_7` and `lag_28` features are NaN for the first 7 and 28 days of each item's history. These rows are dropped during training but could cause issues if real-time data is very sparse.
**Production fix:** Impute early lags with category-level averages during the warmup period.

### L-09: Real-Time Data Schema Is Not Validated
**Current state:** `real_time_sales.csv` is appended to without schema validation. A malformed row (wrong column name, wrong data type) would silently corrupt the dataset.
**Production fix:** Add a schema validation step (using `pydantic` or `pandera`) that rejects malformed rows and logs an alert before appending.

---

## User Interface

### L-10: No Data Export for Directors
**Current state:** The ROI Simulation page displays charts but does not allow exporting results as PDF or Excel for boardroom presentations.
**Production fix:** Add `st.download_button` for CSV export and integrate `reportlab` or `weasyprint` for PDF report generation.

### L-11: Dashboard Not Optimized for Mobile
**Current state:** The Streamlit layout is designed for desktop/laptop screens. On mobile, some tables and charts overflow.
**Production fix:** Use Streamlit's responsive column layout and test on mobile viewports.

### L-12: No Audit Log
**Current state:** When a manager approves a purchase order in the Live Procurement Hub, the action is not logged anywhere permanently.
**Production fix:** Write every approval action to an `audit_log.jsonl` file with: timestamp, user, item_id, quantity, approved_price.

---

## Infrastructure

### L-13: No Scheduled Retraining
**Current state:** Retraining is triggered manually by running `python src/mlops/retrain_manager.py` or clicking a button. Triggers are evaluated lazily.
**Production fix:** Deploy a scheduled job (e.g., GitHub Actions cron, Apache Airflow DAG) that runs trigger evaluation daily at 02:00.

### L-14: Model Artifacts Stored Locally
**Current state:** `wms_lgbm_model.pkl` is stored on the local filesystem. This means the model is not shared across multiple users or deployments.
**Production fix:** Store model artifacts in a cloud object store (AWS S3, Azure Blob) and use MLflow or DVC for experiment tracking.

### L-15: High RAM Requirement for Dashboard
**Current state:** The processed dataset (`processed_data_ca.parquet`, ~142 MB on disk) expands to approximately 1.2–1.5 GB in memory when loaded by pandas. On machines with less than 4 GB of free RAM, this causes `pyarrow.lib.ArrowMemoryError: realloc failed`.
**Workaround (implemented):** The dashboard was changed to load the smaller California-only parquet file (`processed_data_ca.parquet`) instead of the full all-states file (`processed_data_all.parquet`, which would require ~4 GB RAM). This makes the dashboard usable on machines with as little as 4 GB total RAM.
**Production fix:** Implement lazy/chunked loading or serve data from a database (PostgreSQL, DuckDB) with per-query filtering rather than loading the entire dataset into memory at startup.

### L-16: Streamlit Version Sensitivity
**Current state:** The dashboard has been tested on Streamlit ≥ 1.30. Older versions (< 1.28) do not support `st.cache_resource` (used for model caching) and will crash with `AttributeError: module 'streamlit' has no attribute 'cache_resource'`.
**Workaround:** Ensure `requirements.txt` is used to install dependencies: `pip install -r requirements.txt`. If the crash persists, pin the version explicitly: `pip install streamlit==1.32.0`.
**Production fix:** Pin the Streamlit version in `requirements.txt` to prevent unexpected breakage on version updates.

---

*Last updated: April 2026*
*Author: WMS Development Team*
