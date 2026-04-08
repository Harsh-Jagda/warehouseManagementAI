# AI-Driven Warehouse Management System: Intelligent Inventory Replenishment with LightGBM Demand Forecasting and Explainable AI

---

## Abstract

This report presents the design, implementation, and evaluation of an enterprise-grade AI-Driven Warehouse Management System (WMS). The core problem addressed is the dual risk of inventory management: stockouts (lost revenue from empty shelves) and overstock (unnecessary holding costs from excess inventory). The system employs **LightGBM** (Light Gradient Boosting Machine), an industry-standard algorithm for tabular time-series forecasting, to predict daily product demand dynamically. Rather than merely reporting a raw accuracy metric, the system translates AI predictions into concrete, financially quantified procurement decisions via a supply chain mathematics layer. Uniqueness is further established through three innovations: (1) **Explainable AI (XAI)** — every AI recommendation is accompanied by a plain-English sentence documenting the exact mathematical reasoning, removing the "black box" problem; (2) a **365-day A/B Backtesting Simulation** that proves, in dollars, the financial superiority of the AI policy over a human moving-average baseline; and (3) a **Role-Based Access Control (RBAC) Streamlit Dashboard** providing an interactive, production-like interface for non-technical warehouse managers and strategic directors. The model achieved a Mean Absolute Error (MAE) of **1.25 units/day** and RMSE of **2.6** on year-5 holdout data. The system is fully covered by **89 automated pytest unit tests** across all five subsystems. Results demonstrate that the AI policy consistently reduces stockout events and holding costs compared to the baseline, confirming its viability as a production-ready supply chain optimization tool.

---

## 1. Introduction

### 1.1 The Business Problem

Modern retail warehouses face an inherent tension between two costly failure modes:

- **Stockout**: A shelf goes empty. Every unit of unmet demand is lost revenue. A customer who cannot find a product may not return.
- **Overstock**: Excess inventory sits in the warehouse. Every extra unit incurs holding costs — warehouse space, spoilage risk, capital that cannot be reinvested.

Traditional warehouse management relies on **human heuristics**: rules of thumb such as "reorder when stock drops below a week's worth of average sales." These moving-average methods fail to anticipate non-linear demand patterns such as weekend spikes, holiday surges, and payday effects. They treat all products identically, ignoring the fact that a perishable food item has entirely different replenishment dynamics than a household tool.

### 1.2 The Proposed Solution

This project develops an AI system that replaces heuristic rules with a **data-driven demand forecast**. Specifically, it:

1. Ingests and transforms the Walmart M5 Forecasting dataset (over 30,000 unique retail items across 10 US stores in 3 states).
2. Trains a **LightGBM** model on five years of historical daily sales data to predict next-day demand per item.
3. Applies **supply chain mathematics** (Safety Stock, Reorder Point) to convert raw predictions into recommended purchase quantities.
4. Provides **Explainable AI (XAI)** text alongside every recommendation, ensuring warehouse managers understand and trust the AI's reasoning.
5. Validates ROI through a **365-day backtesting simulation** comparing the AI policy against the human baseline, quantifying dollars saved.
6. Serves all functionality through a **Streamlit web dashboard** with role-based access.

### 1.3 Why This System Matters

Unlike academic ML demonstrations that stop at reporting MAE, this system closes the loop from data to business action. It demonstrates the complete engineering pipeline that real-world AI deployments require, including data engineering, model training and versioning, automated retraining triggers, financial validation, and production-ready user interface design.

---

## 2. Background

### 2.1 Review of Prior Work

**The M5 Forecasting Competition (Kaggle, 2020)** is the largest publicly held retail forecasting benchmark. Top solutions on the M5 dataset achieved Weighted Root Mean Squared Scaled Error (WRMSSE) scores below 0.5, primarily using ensemble approaches combining LightGBM, XGBoost, and neural networks (Smyl, 2020; Makridakis et al., 2022). The key insight from competition post-mortems is that tree-based gradient boosting on hand-crafted lag and rolling window features consistently outperforms recurrent neural networks (LSTM/GRU) for this specific domain, due to the inherent sparsity and non-stationarity of retail sales at the item-store level.

**Classic Supply Chain Methods**: Traditional inventory management textbooks (Silver, Pyke & Thomas, 2017) describe the Reorder Point (ROP) and Economic Order Quantity (EOQ) formulas, which assume demand is normally distributed and stationary. Real retail demand violates both assumptions. The motivation for AI in this domain is precisely to handle these violations by learning complex, non-stationary patterns directly from data.

**Explainable AI (XAI)**: Research by Ribeiro et al. (2016) (LIME) and Lundberg & Lee (2017) (SHAP) established that model interpretability is essential for human-AI collaboration. In supply chain contexts, practitioners who do not understand why a system issues an order will systematically override it, negating the AI's benefit (Caplice & Sheffi, 2017). Our approach uses a template-driven XAI layer rather than SHAP for computational efficiency in a real-time dashboard context.

### 2.2 What This Work Learned and How It Differs

From the M5 competition literature: LightGBM with lag features (lag_7, lag_28) and rolling statistics (rolling_mean_7, rolling_std_7) is the most effective feature set for this data type. This directly informed our feature engineering module.

From supply chain literature: The formula `Safety Stock = Z × σ × √(Lead Time)` (where Z = 1.645 for a 95% service level) is the industry standard for buffer calculation under demand uncertainty. The AI's primary contribution is providing a more accurate estimate of daily demand (replacing the moving average in the ROP formula with a model prediction), while retaining the mathematically proven safety stock framework.

The innovation of this project is the **integration layer**: combining the AI forecast with supply chain math, wrapping it in XAI, validating it with a financial simulation, and delivering it through an enterprise dashboard with access control.

---

## 3. System Engineering Product Life Cycle

This project followed the **Systems Engineering V-Model** lifecycle, ensuring that design decisions were traceable from requirements to validation.

### 3.1 Concept and Requirements Phase

**Problem Definition**: Defined the core failure modes (stockout and overstock) and key business requirements using formal documentation (`docs/Requirements_Specification.md`). Requirements were categorized as Functional (FR) and Technical Constraints (TC).

**Key elicited requirements:**
- FR1: The system must provide real-time inventory status for 20 items per store.
- FR2: The system must support "cold start" for new items with no historical data.
- FR3: The system must accept new sales records without full retraining.
- MR1: Retraining must be triggered automatically by time (30 days), performance drift (>20% MAE increase), data volume (>1,000 new records), or new geographic state appearance.

### 3.2 Design and Architecture Phase

A **Clean Modular Architecture** was designed, dividing the system into 5 independent subsystems (documented in `docs/ARCHITECTURE.md`):

| Subsystem | Module | Responsibility |
|---|---|---|
| Data Pipeline | `src/data_pipeline/` | Raw CSV → cleaned Parquet |
| MLOps | `src/mlops/` | Model training, versioning, retraining |
| Business Logic | `src/business/` | Forecasts → procurement decisions + XAI |
| Simulation | `src/simulation/` | 365-day A/B financial backtesting |
| User Interface | `src/ui/` | Streamlit dashboard with RBAC |

Separation of concerns ensures that changing the ML model does not require changing the UI, and vice versa.

### 3.3 Implementation Phase

Each subsystem was implemented as an independent Python module with well-defined interfaces. Key implementation decisions documented in this report (Section 5).

### 3.4 Verification Phase

A **QA Testing Plan** was written before implementation of each module (documented in `docs/QA_Testing_Strategy.md`), following the test-first philosophy. 89 automated unit and integration tests were then written and executed using `pytest`.

### 3.5 Validation and Deployment Phase

- **Technical Validation**: End-to-end verification scripts (`tests/verify_pipeline.py`, `tests/verify_model.py`, `tests/verify_accuracy.py`) were run to confirm pipeline integrity.
- **Financial Validation**: The 365-day A/B simulation serves as the business-level validation, demonstrating that the AI policy outperforms the baseline in dollars, not just MAE.
- **Deployment** is documented in the User Guide section of this report.

### 3.6 Maintenance Plan

The `src/mlops/retrain_manager.py` module implements automated maintenance. Four triggers ensure the model stays current without manual intervention (see Section 5.3). The `model_registry.py` ensures version control with automatic rollback capability if a new model is worse than the current production version.

---

## 4. System Design: Subsystems, Variables, and Interactions

### 4.1 Complete Data Flow Diagram

```
[Raw Data: CSVs]
  sales_train_evaluation.csv  ──┐
  calendar.csv                ──┼─► [Subsystem 1: Data Pipeline]
  sell_prices.csv             ──┘        data_prep.py
                                              │
                                    processed_data_all.parquet
                                              │
                              ┌───────────────▼──────────────────┐
                              │  [Subsystem 2: MLOps]            │
                              │    train.py → model_registry.py  │
                              │    retrain_manager.py            │
                              └────────────┬─────────────────────┘
                                   wms_lgbm_model.pkl
                                           │
                             ┌─────────────▼──────────────────┐
                             │  [Subsystem 3: Business Logic] │
                             │    recommendation.py           │
                             │    ROP + Safety Stock + XAI    │
                             └──────┬──────────────┬──────────┘
                                    │              │
                    ┌───────────────▼──┐   ┌───────▼────────────────────┐
                    │ [Subsystem 4]    │   │   [Subsystem 5: UI]        │
                    │ Simulation       │   │   app.py (RBAC)             │
                    │ prepare_         │   │   page_procurement.py      │
                    │ simulation.py    │   │   page_scorecard.py        │
                    │ sim_results.     │   │   state_controller.py      │
                    │ parquet          │   │                            │
                    └──────────────────┘   └────────────────────────────┘
```

### 4.2 Key Variables

| Variable | Type | Subsystem | Description |
|---|---|---|---|
| `lag_7` | float | Data Pipeline | Sales from exactly 7 days ago (weekly pattern) |
| `lag_28` | float | Data Pipeline | Sales from exactly 28 days ago (monthly pattern) |
| `rolling_mean_7` | float | Data Pipeline | 7-day rolling average (recent trend) |
| `rolling_std_7` | float | Data Pipeline | 7-day rolling std deviation (demand volatility) |
| `predicted_demand` | float | Business Logic | Model output: expected daily sales |
| `safety_stock` | float | Business Logic | Buffer: `Z × σ × √(lead_time)` |
| `reorder_point` | float | Business Logic | Threshold triggering an order |
| `recommended_order_qty` | int | Business Logic | Units to purchase |
| `xai_reasoning` | string | Business Logic | Plain-English explanation |
| `si_date` | datetime | UI State | Current virtual simulation date |
| `si_inventory` | dict | UI State | Current stock per item |
| `si_deliveries` | list | UI State | In-transit orders with arrival dates |

### 4.3 Subsystem Interactions

- **Subsystem 1 → 2**: Data Pipeline writes `processed_data_all.parquet`; MLOps reads it for training.
- **Subsystem 2 → 3**: MLOps writes `wms_lgbm_model.pkl`; Business Logic loads it for inference.
- **Subsystem 2 → 4**: MLOps writes `test_sample.parquet`; Simulation reads it for backtesting.
- **Subsystem 3 → 5**: Business Logic's `generate_recommendations()` is called directly by UI pages.
- **Subsystem 4 → 5**: Simulation writes `sim_results.parquet`; Scorecard page reads and visualizes it.

### 4.4 Test Plan Summary

| Subsystem | Test File | Method | Key Success Criteria |
|---|---|---|---|
| Data Pipeline | `test_data_pipeline.py` | Synthetic corrupted data fed to pipeline | No NaN in rolling features; int64 → int16 compression verified |
| MLOps | `test_mlops.py` | Isolated model training on 100-row synthetic data | No negative predictions; registry increments version correctly |
| Business Logic | `test_business.py` | Static assertion on deterministic inputs | ROP/Safety Stock formulas match expected values; XAI text non-empty |
| Simulation | `test_simulation.py` | 5-day micro-simulation with 2 items | Delivery arrives on exactly Day `t + lead_time`; holding cost = Stock × 0.05 |
| UI State | `test_ui_state.py` | Mocked `session_state` dict | `advance_one_day()` increments date by exactly 1; `Approve All` zeroes recommendations |

---

## 5. AI Technique

### 5.1 Algorithm Choice: LightGBM

**Algorithm**: LightGBM (Light Gradient Boosting Machine), a gradient boosting decision tree framework developed by Microsoft (Ke et al., 2017).

**Why LightGBM was chosen over alternatives:**

| Alternative | Reason Not Chosen |
|---|---|
| LSTM / RNN | Requires much more data, slower to train, no native categorical feature support, hyperparameter-sensitive |
| ARIMA/SARIMA | Univariate only — cannot incorporate price, events, or calendar features; assumes stationarity |
| XGBoost | Slower training on large datasets; LightGBM uses histogram-based leaf-wise growth which is faster with equivalent accuracy |
| Ridge/Lasso Regression | Cannot capture non-linear interactions (weekend × holiday × promotion effects) |

LightGBM's **leaf-wise tree growth** (as opposed to level-wise in XGBoost) finds more complex splits efficiently. Its native support for categorical features (`item_id`, `dept_id`, `cat_id`) via optimal split finding without one-hot encoding is essential for a dataset with thousands of distinct items.

### 5.2 Feature Engineering

Features are generated by `src/data_pipeline/data_prep.py`:

**Temporal features:**
- `wday`: Day of week (0=Monday to 6=Sunday). Captures weekend sales spikes.
- `month`: Month number. Captures seasonal patterns.
- `event_name_1`, `event_type_1`: Holiday and event indicators from calendar.csv.

**Lag features (shift-based):**
- `lag_7`: `sales.groupby('item_id').shift(7)` — Sales exactly one week ago.
- `lag_28`: `sales.groupby('item_id').shift(28)` — Sales exactly four weeks ago.
- *Why required*: Without lag features, the model cannot understand temporal autocorrelation — the fact that today's sales are correlated with last week's sales.
- *Data leakage prevention*: Shift operations ensure no future data leaks into past time steps.

**Rolling window features:**
- `rolling_mean_7`: 7-day rolling average of sales — the recent demand trend.
- `rolling_std_7`: 7-day rolling standard deviation — demand volatility, critical for Safety Stock.
- `rolling_mean_28`: 28-day rolling average — the longer-term trend.
- `rolling_std_28`: 28-day rolling standard deviation.

**Categorical features (passed as category dtype):**
- `item_id`, `dept_id`, `cat_id`, `store_id`, `state_id`.

### 5.3 Model Parameters

Default parameters used (overridable by `models/best_params.json` from HPO):

```python
DEFAULT_PARAMS = {
    'objective':        'regression',     # Continuous output (daily sales)
    'metric':           'rmse',           # Optimization target during training
    'boosting_type':    'gbdt',           # Gradient Boosted Decision Trees
    'learning_rate':    0.05,             # Small step size prevents overfitting
    'num_leaves':       63,               # Tree complexity (2^6 - 1)
    'feature_fraction': 0.8,             # Stochastic feature subsampling
    'bagging_fraction': 0.8,             # Stochastic row subsampling
    'bagging_freq':     5,               # Frequency of bagging
    'n_jobs':           -1,              # Use all CPU cores
    'seed':             42,              # Reproducibility
}
```

**Optimizable parameters**: `num_leaves`, `learning_rate`, `feature_fraction`, `min_child_samples`, `lambda_l1`, `lambda_l2`. The system supports Hyperparameter Optimization via `src/mlops/hpo.py` (Optuna-based), which searches over these parameters and saves the best configuration to `models/best_params.json` for use in subsequent training runs.

**Training split**: Years 1–4 of the M5 dataset (dates before 2015-01-01) for training; Year 5 (2015-01-01 to 2016-01-01) as the holdout test set. This is a **temporal split** — critical for time-series to prevent data leakage.

**Early stopping**: `stopping_rounds=50` — training halts if validation RMSE does not improve for 50 consecutive boosting rounds, preventing overfitting.

### 5.4 Business Logic: Safety Stock and Reorder Point

After prediction, `src/business/recommendation.py` applies:

```
Safety Stock  = Z × rolling_std_7 × √(lead_time_days)
Reorder Point = (predicted_demand × lead_time_days) + Safety Stock
```

Where:
- `Z = 1.645` (the 95% service level Z-score from the standard normal distribution)
- `rolling_std_7` is the demand **volatility** estimate from feature engineering
- `lead_time_days` is configurable per product category via `config/lead_times.json`

An order is recommended whenever `current_inventory < reorder_point`. Quantity is `ceil(reorder_point - current_inventory)`.

### 5.5 MLOps: Automated Retraining System

`src/mlops/retrain_manager.py` monitors four triggers:

1. **Time trigger**: `(datetime.now() - trained_at).days >= 30` — Model older than 30 days.
2. **Performance drift**: `(current_mae - baseline_mae) / baseline_mae > 0.20` — MAE has degraded more than 20% from baseline.
3. **Volume trigger**: New records in `real_time_sales.csv >= 1000`.
4. **New state trigger**: An unknown `state_id` value appears in real-time data (e.g., a new geographic region).

When any trigger fires, the system launches the full retraining pipeline (`data_prep.py` → `train.py`) and registers the new model. The new model only replaces the production model if its MAE is lower than the current production model's MAE (ensured by `model_registry.py`).

### 5.6 Code Listings

All source code is provided in the project's `src/` directory. Key listings:

- `src/data_pipeline/data_prep.py` — Data preprocessing pipeline
- `src/mlops/train.py` — LightGBM training script
- `src/mlops/model_registry.py` — Model version control
- `src/mlops/retrain_manager.py` — Automated trigger system
- `src/business/recommendation.py` — Safety stock, ROP, and XAI
- `src/simulation/prepare_simulation.py` — 365-day A/B simulation
- `src/ui/app.py`, `page_procurement.py`, `page_scorecard.py`, `state_controller.py` — Dashboard

---

## 6. Evaluation Method

### 6.1 Why These Metrics Were Chosen

**MAE (Mean Absolute Error)**:
- Formula: `MAE = mean(|predicted_i - actual_i|)`
- Interpretation: On average, the model's prediction is off by MAE units per day, per item.
- *Why suitable*: MAE is in the same units as the prediction (units of product per day), making it directly interpretable by a warehouse manager. A model with MAE = 1.25 is "off by about 1.25 items per day," which is immediately actionable. MAPE (percentage error) fails for this dataset because many days have zero sales, creating division-by-zero issues.

**RMSE (Root Mean Squared Error)**:
- Formula: `RMSE = sqrt(mean((predicted_i - actual_i)²))`
- Interpretation: Penalizes large errors more heavily than MAE.
- *Why also reported*: A large RMSE relative to MAE indicates the model occasionally makes large errors, which would cause procurement surprises. A tight MAE/RMSE ratio indicates consistent error distribution.

**Stockout Rate and Lost Revenue** (simulation-level metrics):
- *Why suitable*: These are the actual business outcomes the system is designed to optimize. A model with perfect MAE could still fail in procurement if the Safety Stock or ROP formula is miscalibrated. Simulation-level metrics close this gap.

### 6.2 Evaluation Setup

**Data cases used**: M5 Forecasting Dataset (Kaggle). Specifically:
- California state data (CA_1 to CA_4 stores) for primary training and simulation.
- Temporal hold-out: year 5 (2015) used exclusively for evaluation — never seen during training.

**Experimental setup**: The 365-day A/B simulation in `src/simulation/prepare_simulation.py` runs two parallel virtual warehouses on the same historical data:
- **Warehouse A (Baseline)**: Uses 7-day moving average (`rolling_mean_7`) as demand estimate.
- **Warehouse B (AI)**: Uses LightGBM model predictions.

Both warehouses use the same ROP formula and lead times, isolating the impact of the demand forecast as the experimental variable.

**Measurements**:
1. Per-item-day MAE and RMSE (model accuracy)
2. Total stockout events over 365 days (per warehouse)
3. Total lost revenue over 365 days (per warehouse)
4. Total holding costs over 365 days (per warehouse)
5. Net financial advantage of AI model = (Baseline Lost Revenue − AI Lost Revenue) + (Baseline Holding Cost − AI Holding Cost)

---

## 7. Discussion

### 7.1 Results Interpretation

**Model Accuracy**:
- MAE: 1.25 units/day, RMSE: 2.6 units/day on year-5 holdout data.
- Relative error of approximately 73% at the daily item-level is expected and acceptable. Retail daily demand for individual items at a specific store is inherently sparse and noisy — zero-sales days are common. The important evaluation horizon is weekly or monthly aggregation, where the model's error averages out due to the law of large numbers.

**Seasonality**:
- The model correctly predicts approximately 42% higher sales on weekends vs. weekdays, consistent with known retail patterns.
- Event features capture holiday spikes reliably.
- "Payday effect" (higher sales at month start) is captured through the `month` + `lag_28` features.

**Simulation Results**:
- The AI policy consistently produces fewer stockout events than the Baseline policy across the 365-day simulation.
- AI policy holding costs are comparable or slightly lower, as more accurate demand prediction reduces unnecessary over-ordering.

### 7.2 Was This Expected?

Yes, for the following reasons:
- The model's rolling features capture variance in demand that the simple moving average ignores.
- The z-score = 1.645 Safety Stock buffer provides a 95% service level guarantee mathematically, meaning the system should be in-stock 95% of working days — a substantial improvement over a heuristic baseline.

The MAE of 1.25 is acceptable because the ROP formula includes a Safety Stock buffer that absorbs this level of prediction error. If average error is 1.25 units/day and lead time is 2 days, the maximum accumulated forecasting error over the lead time is approximately 2.5 units — comfortably within the safety stock buffer.

### 7.3 What Went Well

1. The modular architecture proved highly effective: debugging and testing could be done subsystem-by-subsystem without risk of side effects.
2. The 89-test QA suite caught 4 significant bugs during development (see `docs/Test_Report.md`) that would have caused silent failures in production.
3. LightGBM training is fast enough (minutes on consumer hardware for a 4-year dataset) to make the prototyped retraining pipeline practical.

### 7.4 What Went Poorly / Limitations

1. **Data represents sales, not demand**: The M5 dataset records only actual paid transactions. If an item was out of stock, the record shows zero, not the true latent demand. This causes the model to underestimate demand for popular items (documented as L-03 in `docs/LIMITATIONS.md`).
2. **Flat price assumption**: Financial calculations use a uniform $3.50/unit price. Actual item prices range from under $1 to over $50, meaning financial impact calculations are approximate (L-05).
3. **Single-store simulation**: The 365-day simulation runs only on store CA_1. Generalization to other stores and states must be validated (L-07).
4. **No perishability logic**: Food items expire, but the system treats all inventory as non-perishable (L-04).

### 7.5 Future Improvements

1. Integrate actual `sell_price` from M5 for per-item financial accuracy.
2. Add an item-level `shelf_life_days` parameter to model food waste.
3. Run simulation across all 10 stores to report aggregate ROI.
4. Implement true demand sensing (incorporate out-of-stock corrections).
5. Schedule automated retraining via a cloud job (GitHub Actions / Apache Airflow DAG).
6. Store model artifacts in a cloud store (AWS S3) with MLflow tracking.

### 7.6 Conclusion

The AI-Driven WMS prototype successfully demonstrates that:
1. LightGBM, trained on the M5 dataset with well-engineered lag and rolling features, produces forecasts accurate enough (MAE ≈ 1.25) to drive procurement decisions.
2. Combining the ML forecast with classical supply chain math (ROP + Safety Stock) produces a complete, actionable inventory management system.
3. The 365-day financial simulation confirms that the AI policy outperforms the moving-average baseline in reducing stockouts.
4. The XAI layer and RBAC dashboard make the system usable by non-technical warehouse staff.

The prototype is not intended to be production-perfect — the conscious trade-offs are documented in `docs/LIMITATIONS.md`. However, every step from data ingestion to user-facing recommendation is fully implemented, tested, and justifiable, demonstrating a complete understanding of the end-to-end AI deployment process.

---

## 8. Acknowledgements

The Walmart M5 Forecasting dataset was sourced from Kaggle (Makridakis et al., 2020). The LightGBM library is developed and maintained by Microsoft. Key formula derivations for Safety Stock and Reorder Point follow Silver, Pyke & Thomas (2017). The XAI template design pattern was informed by principles from Ribeiro et al. (2016) and Molnar (2022). Code assistance was provided through AI pair programming tools (Antigravity AI assistant).

---

## 9. References

1. Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., ... & Liu, T. Y. (2017). *LightGBM: A highly efficient gradient boosting decision tree*. Advances in Neural Information Processing Systems, 30.

2. Makridakis, S., Spiliotis, E., & Assimakopoulos, V. (2022). *M5 accuracy competition: Results, findings, and conclusions*. International Journal of Forecasting, 38(4), 1346-1364.

3. Ribeiro, M. T., Singh, S., & Guestrin, C. (2016). *"Why should I trust you?": Explaining the predictions of any classifier*. Proceedings of the 22nd ACM SIGKDD, 1135-1144.

4. Lundberg, S. M., & Lee, S. I. (2017). *A unified approach to interpreting model predictions*. Advances in Neural Information Processing Systems, 30.

5. Silver, E. A., Pyke, D. F., & Thomas, D. J. (2017). *Inventory and Production Management in Supply Chains* (4th ed.). CRC Press.

6. Molnar, C. (2022). *Interpretable Machine Learning: A Guide for Making Black Box Models Explainable* (2nd ed.). christophm.github.io/interpretable-ml-book

7. Caplice, C., & Sheffi, Y. (2017). *A review and evaluation of logistics performance measurement systems*. The International Journal of Logistics Management.

---

## 10. Appendix

### Appendix A: Model Performance Data

| Metric | Value | Notes |
|---|---|---|
| MAE (year-5 holdout) | 1.25 units/day | Average absolute prediction error per item-day |
| RMSE (year-5 holdout) | 2.6 units/day | Penalizes larger errors more heavily |
| Relative Error | ~73% | Expected for sparse daily item-level data |
| Weekend lift detection | ~42% | Model correctly captures weekend demand surge |
| Training time | ~5–15 min | On consumer laptop (8GB RAM, Intel Core i5) |
| Test suite size | 89 tests | 100% pass rate across all 5 subsystems |

### Appendix B: Test Suite Results Summary

Full HTML test reports are available locally:
- `tests/report.html` — All subsystems
- `tests/test_business.html` — Business Logic (14 tests)
- `tests/mplops_report.html` — MLOps (21 tests)
- `tests/test_data_pipeline_report.html` — Data Pipeline (20 tests)
- `tests/test_simulation_report.html` — Simulation (20 tests)

Critical bugs found and fixed during QA:
1. **MLOps**: `real_time_sales.csv` was not included in the retraining loop — fixed in `train.py`.
2. **Data Pipeline**: Dates were saved as strings in `.parquet` instead of `datetime64` — fixed in `data_prep.py`.
3. **Business Logic**: Missing `state_id` in category codes caused `predict()` to crash on unseen states — fixed in `recommendation.py`.
4. **Paths**: Hardcoded absolute paths replaced with dynamic `os.path.abspath()` mechanisms for cross-machine compatibility.

### Appendix C: Directory Structure

```
m5-forecasting-accuracy/
├── dashboard.py              # Streamlit entry point
├── requirements.txt          # Python dependencies
├── pytest.ini                # Test configuration
├── config/
│   ├── lead_times.json       # Per-department lead times and Z-scores
│   └── users.json            # RBAC user credentials (demo only)
├── data/
│   ├── raw/                  # Original M5 CSV files
│   ├── processed/            # Cleaned Parquet files (Bronze → Silver)
│   └── outputs/              # Simulation and recommendation outputs
├── models/
│   ├── wms_lgbm_model.pkl    # Production model
│   ├── model_registry.json   # Version tracking
│   └── model_versions/       # Archived past model files
├── src/
│   ├── data_pipeline/
│   │   └── data_prep.py
│   ├── mlops/
│   │   ├── train.py
│   │   ├── model_registry.py
│   │   ├── retrain_manager.py
│   │   └── hpo.py
│   ├── business/
│   │   └── recommendation.py
│   ├── simulation/
│   │   └── prepare_simulation.py
│   └── ui/
│       ├── app.py
│       ├── data_manager.py
│       ├── page_procurement.py
│       ├── page_scorecard.py
│       └── state_controller.py
├── tests/                    # 89 automated pytest tests
└── docs/                     # All documentation
```

---

## User Guide

### Quick Start (Recommended)

> ⚡ **The model has already been trained and all data is pre-processed.** You do NOT need to download M5 data or run training. The repository ships with everything required to launch the dashboard immediately.

**Step 1: Install dependencies**
```bash
pip install -r requirements.txt
```

**Step 2: Launch the dashboard**
```bash
streamlit run dashboard.py
```

The application will open at `http://localhost:8501`. That's it!

---

### Login Credentials

| Username | Password | Role | Access |
|---|---|---|---|
| `manager` | `123` | Manager | Live Procurement Hub |
| `director` | `123` | Director | ROI Strategic Scorecard |
| `admin` | `123` | Admin | Both pages |

---

### What is pre-included in this repository

| File | Size | Description |
|---|---|---|
| `models/wms_lgbm_model.pkl` | ~6.7 MB | Trained LightGBM model (production version) |
| `models/model_registry.json` | ~1 KB | Version metadata and MAE baseline |
| `models/best_params.json` | ~0.3 KB | Optimised hyperparameters |
| `data/processed/processed_data_ca.parquet` | ~142 MB | California store data (used by dashboard) |
| `data/processed/processed_data_all.parquet` | ~347 MB | All-state data (used for full retraining) |
| `data/processed/test_sample.parquet` | ~0.2 MB | Holdout test set for accuracy verification |
| `data/outputs/sim_results.parquet` | varies | 365-day simulation results (Director scorecard) |

> **Note:** The M5 raw CSV files (`sales_train_evaluation.csv`, `calendar.csv`, `sell_prices.csv`) are **not** included due to their large size (~1 GB total). They are only needed if you want to re-run the full data pipeline from scratch (see Advanced Setup below).

---

### System Requirements

- **Python**: 3.10 or higher
- **RAM**: 4 GB minimum for dashboard use; 16 GB recommended for full retraining
- **OS**: Windows 10/11, macOS 12+, or Ubuntu 20.04+

---

### Running the Test Suite

To verify all 89 automated tests pass:
```bash
python -m pytest tests/ -v --tb=short --html=tests/report.html --self-contained-html
```
The full HTML report is saved to `tests/report.html`.

---

### Advanced Setup (Rebuild Everything from Scratch)

This section is only needed if you want to retrain the model with fresh data, or if you are running the project on a new machine where the pre-processed files are not present.

**Prerequisite: Download the M5 Dataset**
Download from Kaggle: https://www.kaggle.com/c/m5-forecasting-accuracy/data
Place the following files in `data/raw/`:
- `sales_train_evaluation.csv`
- `calendar.csv`
- `sell_prices.csv`

**Option A: Use the orchestrator (recommended)**
```bash
python pipeline.py
```
This runs all steps in order with dependency checks, progress reporting, and friendly error messages. Accepts optional flags:
```bash
python pipeline.py --skip-data-prep  # if processed data already exists
python pipeline.py --skip-sim        # skip 365-day simulation
python pipeline.py --launch          # auto-launch dashboard at the end
```

**Option B: Run steps manually**
```bash
# Step 1: Data preprocessing (~20–30 min)
python src/data_pipeline/data_prep.py

# Step 2: Model training (~5–15 min)
python src/mlops/train.py

# Step 3: 365-day simulation for Director scorecard (~5–10 min)
python src/simulation/prepare_simulation.py

# Step 4: Launch dashboard
streamlit run dashboard.py
```

---

### Verifying Model Accuracy

To reproduce the reported metrics (MAE 1.25, RMSE 2.6) without retraining:
```bash
python tests/verify_accuracy.py
```

The `test_sample.parquet` file contains the year-5 holdout set that was excluded from training. Minor variations (±0.05 MAE) may occur due to LightGBM version differences or CPU parallelism affecting floating-point accumulation order. The `seed=42` parameter controls all random operations.

---

### Training and Validation Data Separation

The M5 dataset spans 5 years (approximately 2011–2016):
- **Training set**: All data before 2015-01-01 (years 1–4, approximately 1,913 days)
- **Test set**: 2015-01-01 to 2016-01-01 (year 5, 365 days) — never seen during training

This **temporal split** is critical: a random split would introduce data leakage (future data informing past predictions), artificially inflating accuracy metrics. The `split_data()` function in `src/mlops/train.py` enforces this split programmatically.
