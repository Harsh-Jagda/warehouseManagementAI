# Comprehensive System Overview: AI-Driven Warehouse Management System

## 1. Executive Summary
This project is an **Enterprise-Grade AI Supply Chain and Warehouse Management System (WMS)**. It is designed to solve a fundamental business problem: optimizing inventory replenishment. Specifically, the system determines **exactly how much of each product to order, and exactly when to order it**, balancing the dual risks of stockouts (lost revenue) and overstocking (unnecessary holding costs). 

Unlike basic systems that rely on naive moving averages, this system employs **Machine Learning (LightGBM)** to forecast daily demand dynamically and integrates **Explainable AI (XAI)** so human operators can trust its decisions. The logic is validated financially through a custom 365-day backtesting simulation.

---

## 2. System Architecture & Components
The application is structured using **Clean Modular Architecture**. Instead of one massive script, the code is divided into specialized, isolated modules. This is how software is written in large tech companies (like Google or Amazon).

### 2.1. Subsystem 1: Data Engineering Pipeline (`src/data_pipeline/`)
**Purpose:** Machine learning models cannot digest raw, messy Excel/CSV files. This module cleans and mathematically transforms the data into a high-performance format.
* **Component (`data_prep.py`):** 
  * Shrinks memory footprint by downcasting integer types.
  * Formats the wide Kaggle dataset into a long time-series format.
  * Filters out items that haven't launched yet (to prevent skewed averages).
  * Generates **Feature Engineering** variables: `lag_7`, `lag_28` (historical sales from 1 week and 4 weeks ago) and rolling averages/standard deviations. These engineered features are what the AI uses to identify purchasing patterns.
  * Outputs data as `.parquet` files, which are highly compressed and lightning-fast to read compared to CSVs.

### 2.2. Subsystem 2: Machine Learning Operations (MLOps) (`src/mlops/`)
**Purpose:** This is the AI brain of the system. It trains the model, tracks its quality, and automatically retrains it if performance drops.
* **Component (`train.py`):** Uses **LightGBM (Light Gradient Boosting Machine)**. We chose LightGBM because it is an industry-standard algorithm for tabular and time-series data. It works by building hundreds of interconnected decision trees. It learns complex patterns (e.g., "Item A sells twice as fast on weekends in the summer, but only if it's on discount").
* **Component (`model_registry.py`):** A version control system for AI. It ensures that only the best-performing model is loaded into production. It tracks the **MAE (Mean Absolute Error)**—the average number of items our prediction is off by.
* **Component (`retrain_manager.py`):** A protective layer. If the model is older than 30 days, or if its error rate spikes, it triggers a background process to recalibrate the neural connections using fresh data (`real_time_sales.csv`).

### 2.3. Subsystem 3: Business Logic & Engine (`src/business/`)
**Purpose:** The clearest AI forecast means nothing if you don't know how to act on it. This module translates the mathematical ML predictions into actionable Business Purchase Orders.
* **Component (`recommendation.py`):** Applies rigorous Supply Chain Mathematics to the AI forecast.
  * Calculates **Safety Stock:** A statistical buffer to handle sudden spikes. The formula used is standard in supply chain: `1.645 * RollingStandardDeviation * sqrt(LeadTime)`. The 1.645 multiplier ensures a 95% service level.
  * Calculates **ROP (Reorder Point):** The exact threshold at which an order must be placed. Formula: `(Predicted Demand * Lead Time) + Safety Stock`. 
  * Generates **XAI (Explainable AI) Text:** Translates the math into a human-readable sentence. (e.g., "Order 54 units because demand is X and lead time is Y").

### 2.4. Subsystem 4: Simulation & Backtesting Engine (`src/simulation/`)
**Purpose:** A financial proving ground. In the real world, you cannot deploy an AI without proving it saves money. 
* **Component (`prepare_simulation.py`):** A custom "Time Machine" script. It simulates 365 days of warehouse operations side-by-side (A/B testing). 
  * **Warehouse A (Baseline):** Uses "human" rules (Simple Moving Averages).
  * **Warehouse B (AI):** Uses our LightGBM model.
* The engine tracks precisely how many sales were missed (Stockouts) and how much excess inventory sat on the shelves (Holding Costs). It proves, in dollars, that the AI captures more revenue while holding less inventory.

### 2.5. Subsystem 5: User Interface & State Management (`src/ui/`)
**Purpose:** The frontend application built with **Streamlit**, serving as the human-machine interface.
* **Role-Based Access Control (RBAC):** Not all users should see everything. 
  * The `manager` role sees the **Live Procurement Hub** to oversee daily tactical inventory and approve AI orders. 
  * The `director` role sees the **ROI Scorecard** which displays the big-picture financial impact metrics.
* **State Controller (`state_controller.py`):** Acts as the game engine for the Procurement Hub. It tracks the passage of time (Virtual Days), deducts daily sales from inventory, and ensures that when a manager clicks "Approve Order", the goods mathematically arrive exactly `N` days later (based on Lead Time).

---

## 3. Quality Assurance & Robustness
A prototype becomes Enterprise Software only when covered by tests. 
The system is protected by **89 automated unit tests** that ensure reliability.
* **Prediction Sanity:** Verifies the model never returns negative numbers, NaNs, or infinite bounds.
* **Cold Start Resilience:** Proves that if the warehouse receives a brand-new, unseen product, the model will not crash, but rather intelligently fall back on general category-level averages.
* **Financial Integrity:** Verifies that missed sales costs and holding costs are bounded by strict mathematical properties.

---

## 4. Key Takeaways for Presentations
If a judge or stakeholder asks what makes this project special:
1. **It bridges Data Science and Business Value:** It doesn't just show an accuracy metric (MAE). It explicitly translates that accuracy into simulated financial dollars saved ($).
2. **Explainability (XAI):** It builds trust. Operators are not asked to blindly follow an AI; they are given the exact mathematical logic for every suggestion.
3. **Enterprise Architecture:** The presence of Modular design, Automated CI/CD Testing (pytest), Model Registries, and Role-Based Logins demonstrate a deep understanding of how production software is deployed in the real tech industry.
