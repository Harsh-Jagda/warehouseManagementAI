# AI Warehouse Management System (WMS) - System Architecture

This document describes the high-level architecture of the WMS project. The system follows a **Modular Clean Architecture**, broken down into 5 independent subsystems that handle data flow from raw files to the final dashboard UI.

---

## 1. Data Pipeline Subsystem (Bronze → Silver)
**Goal:** Ingest heavy, raw CSV files, clean them, and prepare lightweight feature-rich arrays for the ML model.
* **Component:** `src/data_pipeline/data_prep.py`
* **Inputs:** `sales_train_evaluation.csv`, `calendar.csv`, `sell_prices.csv` (Raw / Bronze)
* **Processes:**
  1. **Memory Downcasting:** Specifically reduces memory footprint by compressing integers (e.g., `int64` to `int8`).
  2. **Melting:** Transforms data from wide format (days as columns) to long format (days as rows).
  3. **Data Cleaning:** Removes pre-launch zeroes, caps massive outliers (99th percentile fallback).
  4. **Feature Engineering:** Generates `lag_7`, `lag_28`, and 7-day/28-day rolling means and standard deviations.
* **Outputs:** `processed_data_all.parquet` (Silver)

## 2. ML & MLOps Subsystem (Silver → Gold)
**Goal:** Train the predictive model and ensure it stays accurate over time via automated retraining triggers.
* **Component 1 (Training):** `src/mlops/train.py`
  * Uses LightGBM to train on the processed parquet data.
* **Component 2 (Registry):** `src/mlops/model_registry.py`
  * Version Control for models: saves parameters, tracks MAE/RMSE, tags the single "Production" model in a JSON registry.
* **Component 3 (Retrain Manager):** `src/mlops/retrain_manager.py`
  * **Triggers for Retraining:** 
    1. *Time* (Is the model older than 30 days?)
    2. *Volume* (Are there >1000 lines of new unseen data?)
    3. *Drift* (Has the MAE error degraded past acceptable thresholds?)
    4. *State* (Did a brand-new region/state appear in sales?)
* **Outputs:** `wms_lgbm_model.pkl`, `test_sample.parquet`

## 3. Business Logic & XAI Subsystem
**Goal:** Translate "Math" into "Action". Uses raw ML predictions to output real-world purchase decisions.
* **Component:** `src/business/recommendation.py`
* **Formulas:**
  * Uses *Lead Time* config (e.g., takes 2 days to arrive).
  * Calculates **Safety Stock**: `1.645 × Rolling_Std_7 × sqrt(Lead Time)`
  * Sets **Reorder Point (ROP)**: `Predicted Demand × Lead Time + Safety Stock`
* **Explainable AI (XAI):**
  * Auto-generates plain-text sentences explaining *why* the AI chose this specific quantity (e.g., "Predicted demand is 5/day. With 2d lead time, we need...").

## 4. Simulation Engine (A/B Testing)
**Goal:** Prove the financial ROI. A "Time Machine" that runs 365 days of history.
* **Component:** `src/simulation/prepare_simulation.py`
* **Mechanics:**
  * Compares two imaginary warehouses: one using human "Baseline" logic (moving averages), one using the AI Model.
  * Tracks Stockouts (lost revenue) and Overstock (holding costs).
* **Outputs:** `sim_results.parquet`

## 5. UI & State Controller (Presentation Layer)
**Goal:** Provide the user and management with an interactive, role-based dashboard.
* **Component 1 (App routing):** `src/ui/app.py`
  * Enforces **Role-Based Access Control (RBAC)**.
  * *Managers* get Operations view, *Directors* get Strategic view.
* **Component 2 (State Game):** `src/ui/state_controller.py`
  * Maintains the "Live Simulation Game" state (`si_date`, `si_inventory`, `si_deliveries`).
  * If a user approves an order, it tracks its journey to the shelf via Lead Time.
* **Component 3 (Pages):** `page_procurement.py` (Live Hub) & `page_scorecard.py` (ROI charts).

---
*(End of Architecture Blueprint)*
