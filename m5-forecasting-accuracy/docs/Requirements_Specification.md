# Requirements Specification: AI Warehouse Management System Prototype(V2)

## 1. Functional Requirements

### FR1: Guided Interactive Console
- The system must provide a menu-driven CLI experience.
- **Auto-Selection**: Upon startup, the system selects **20 diverse items** (representing different Categories for one store - 10 FOODS, 5 HOBBIES, 5 HOUSEHOLD). User sees each item's ID, category, amount of items left, the predicted demand, the predicted restock date. The program uses a date according to the data. The user sees simulated current date.
- Item's category is the first part of the ItemID (FOODS_1 or HOBBIES_1001), item's ID is the second part of the ItemID (001 or 100). It's extracted by splitting the ItemID by '_'. Only the first 100 ID's are taken (from FOODS_1_001 to FOODS_1_100). 
- **Indexed Selection**: Items must be displayed in a numbered list (1-20). Users select items by index, not by manual ID entry.
- **Dynamic Interaction**: User has to choose an action (1 - simulate, 2 - adjust, 3 - exit)
  - Simulate: a day, a week or a month of sales. The program shows the amount of error for predictions (predicted sales vs. actual sales). 
  - Adjust: change the amount of stock, lead time, buffer amount for existing items. User will be asked to enter the index and then will be asked to enter the new value for a selected parameter (1, 2 or 3). After adjusting the program shows recalculated recommendations. 
  - *(Planned for v2)* Add new item using Cold Start (category-level averages for demand estimation).

### FR2: Cold Start Support (New Items)
- The system must allow "registering" new items not present in the historical training data.
- The system must allow user updates for stock and amount of sales. 
- **Logic**: For new items in existing categories, the system will use category-level averages (Dept/Category mean) to estimate initial demand until enough history (~7-28 days) is collected. For items in new categories, the system will calculate averages based on the amount of data by formula: amount of sales/amount of days (open for improvement). 

### FR3: Real-Time Data Injection
- The system must be able to "accept" new sales records without a full retrain.
- Fresh data should be appended to a local storage (e.g., `real_time_sales.csv`).
- Feature engineering (lags/rolling windows) must update dynamically as new data comes in.

## 2. Technical Constraints

### TC1: Model Persistence
- Use the existing `wms_lgbm_model.pkl`.
- For new items, if a prediction is not possible via model (missing categorical ID), use a heuristic fallback.

### TC2: Data Consistency
- Real-time updates must maintain the same schema as the historical dataset.

## 3. User Experience (UX)
- CLI should be intuitive with clear prompts.
- All calculations must be explained via XAI templates (already implemented).

## 4. Model Management & Retraining Strategy (MLOps)

### MR1: Trigger-Based Retraining
The system should not retrain on every new data point. Instead, retraining is triggered by:
- **Time-based**: Once per month (to capture fresh seasonality).
- **Volume-based**: After a significant amount of new data is collected (e.g., +10% of the amount of new products in a category).
- **Performance-based (Drift)**: If the error metrics (MAE/RMSE) on real-time data exceed a pre-defined threshold for some amount of time (loss tests needed to calculate the thresholds).
- **New Category Entry**: When a threshold of new, previously unknown categorical items/departments is reached.

### MR2: Training Pipeline
- The retraining process must be automated.
- It should merge historical `processed_data_ca.parquet` with the new `real_time_sales.csv`.
- The new model must be versioned (e.g., `wms_lgbm_model_v2.pkl`) and only replace the production model if its validation metrics are better.

---

## 5. Web Dashboard (UI)

### FR4: Interactive Streamlit Dashboard
Target audience: warehouse managers with minimal technical background. No code interaction required.

#### FR4.1: Store & Setup (Sidebar)
- Dropdown to select active store (CA_1 ... WI_3).
- Display current model version, MAE score, and training date.
- Show alert badge if any retraining trigger has fired.

#### FR4.2: Inventory Overview (Page 1 — "Inventory")
- Display all 20 selected items in a color-coded table:
  - Red row = stock below Reorder Point (CRITICAL)
  - Green row = stock sufficient (OK)
- Each item row shows: Category, Sub-ID, Current Stock, Demand/day, ROP, Est. Restock Date.
- **Interactive controls** (per item, using sliders/number inputs):
  - Adjust Current Stock
  - Adjust Lead Time (days)
  - Adjust Safety Buffer multiplier
- On any change: ROP and Restock Date recalculate **immediately**.
- Summary bar at top: total items, # critical, total units at risk.

#### FR4.3: Demand Simulation (Page 2 — "Simulation")
- User selects simulation horizon: Day / Week / Month (radio buttons).
- System computes predicted vs. actual sales for all 20 items.
- Displays:
  - Bar chart: Predicted vs Actual (grouped by item).
  - Summary table with error % per item.
  - Aggregate accuracy metric.

#### FR4.4: Model Health (Page 3 — "Model Health")
- Table of all registered model versions (from `model_registry.json`).
- Highlight current production model.
- Show MAE trend chart if multiple versions exist.
- Retraining trigger status panel (Time / Drift / Volume / New State).
- Button to log current MAE to `drift_log.json`.

#### FR4.5: Sales Log (Page 4 — "Log Sale")
- Form to record a new sale: select item from dropdown, enter quantity, date.
- Appends to `real_time_sales.csv`.
- Shows the last 20 logged entries in a table.
