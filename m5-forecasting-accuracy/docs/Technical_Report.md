# WMS AI Technical Report: Architecture & Verification

## 1. Executive Summary
The WMS AI is a predictive inventory management system designed to optimize supply chain operations. It transitions from traditional reactive replenishment to proactive, AI-driven decision-making.

## 2. System Architecture & Data Flow

### A. System Component Diagram
```mermaid
graph TD
    A[Raw Data: CSVs] --> B[Data Preparation Subsystem]
    B -->|processed_data_ca.parquet| C[Predictive Engine]
    C -->|wms_lgbm_model.pkl| D[Recommendation Engine]
    D --> E[Prototype/UI Dashboard]
    
    subgraph "Files & Logic"
    B["data_prep.py<br/>(Cleaning & Features)"]
    C["train.py<br/>(LightGBM Training)"]
    D["recommendation.py<br/>(ROP & Safety Stock)"]
    E["prototype_main.py<br/>(Final Report)"]
    end
```

### B. Detailed Data Flow
```mermaid
graph LR
    subgraph "Input"
    CSV1[Sales]
    CSV2[Calendar]
    CSV3[Prices]
    end

    subgraph "Processing (data_prep.py)"
    Clean[Cleaning & Cap]
    Feat[Lags & Rolling Windows]
    CSV1 --> Clean
    CSV2 --> Clean
    CSV3 --> Clean
    Clean --> Feat
    end

    subgraph "Inference (recommendation.py)"
    Model[LGBM Model]
    ROP[ROP Calculation]
    Feat --> ROP
    Model --> ROP
    end

    subgraph "Output"
    Final[Stock Report]
    ROP --> Final
    end
```

## 3. Technical Architecture
The system consists of three distinct subsystems:

### A. Data Engineering Subsystem (`data_prep.py`)
- **Memory Optimization**: Custom downcasting of numerical types to handle millions of rows on consumer hardware.
- **Feature Engineering**: 
  - **Temporal**: Weekday, month, and event flags (holidays).
  - **Lags**: 7-day and 28-day historical sales to capture immediate and monthly trends.
  - **Volatility**: Rolling standard deviation over 7 and 28 days (critical for Safety Stock).

### B. Predictive Engine (`train.py`)
- **Algorithm**: **LightGBM (Gradient Boosting Decision Tree)**.
  - *Rationale*: Chosen for its superior performance on tabular data, native support for categorical features (`item_id`, `dept_id`), and extremely fast training compared to Deep Learning (RNN/LSTM).
- **Strategy**: Trained on years 1–4 of the M5 dataset; year 5 reserved for blind testing (Backtesting).

### C. Recommendation & XAI Subsystem (`recommendation.py`)
This is the "Decision Layer" that converts numbers into business actions.
- **Mathematical Framework**:
  - `ROP (Reorder Point) = (Forecasted_Demand * Lead_Time) + Safety_Stock`
  - `Safety_Stock = Z_Score * Rolling_Std_Dev * sqrt(Lead_Time)`
- **Explainability (XAI)**: Generates templates that decompose the ROP into its components (forecast vs. buffer) to build user trust.

## 3. Verification Strategy
Verification was conducted in four distinct phases:

| Phase | Script | Objective | Result |
| :--- | :--- | :--- | :--- |
| **Integrity** | `verify_pipeline.py` | Check file existence and model loading. | Passed |
| **Logic** | `test_logic.py` | Unit test for ROP and Ceiling rounding formulas. | Passed |
| **Real Data** | `verify_model.py` | Verify LightGBM prediction on actual parquet samples. | Passed |
| **Accuracy** | `verify_accuracy.py`| Backtesting on 5th year; analysis of Seasonality/Events. | MAE 1.25 / RMSE 2.6 |

## 4. Performance Analysis
- **Daily Accuracy**: 73% Relative Error (expected for sparse daily data).
- **Seasonality Awareness**:
  - **Weekends**: Model successfully predicts ~42% increase in sales vs. weekdays.
  - **Events**: Model correctly adjusts predictions during identified holidays.
  - **Payday Effect**: Model tracks higher sales at the beginning of the month.

## 5. Conclusion
The prototype demonstrates a production-ready logic flow capable of handling large-scale retail data while maintaining transparency through explainable AI.
