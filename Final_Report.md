# Credit Risk Probability Model for Alternative Data
## End-to-End Implementation Report

**Date:** June 3, 2026
**Role:** Analytics Engineer, Bati Bank

---

## 1. Executive Summary & Business Problem
Bati Bank has partnered with Xente, a leading eCommerce platform, to offer a "buy-now-pay-later" service. To make this service viable, Bati Bank requires a robust Credit Scoring Model to quantify the risk of a potential borrower defaulting or failing to meet their obligations. 

Because traditional credit histories are rarely available for emerging eCommerce users, our task revolves around leveraging *Alternative Data*—specifically, platform transaction logs. The core challenge is that this transactional dataset does not contain an explicit "loan default" label. Thus, achieving the objective requires constructing a mathematically sound proxy variable for default based on Recency, Frequency, and Monetary (RFM) behavioral analysis. 

---

## 2. Proxies and Basel II Compliance
In the heavily regulated banking environment, Basel II standards mandate that credit risk measurement frameworks must be transparent, justifiable, and well-documented.

### The Proxy Variable Justification
We adopted a proxy target `is_high_risk` derived using RFM values and K-Means segmentation.
*   **Recency:** Time since the user's last transaction. High recency indicates a less engaged customer.
*   **Frequency:** Total transaction count. Low frequency indicates low reliance on the platform.
*   **Monetary:** Cumulative value spent. Low monetary value indicates lower purchasing power or commitment.

Customers grouped into the lowest-engagement cluster are flagged as high risk (`1`), under the assumption that disengaged customers reflect lower financial reliability to repay standard BNPL installments.
*   **Business Risks:** There is a possibility that a highly wealthy but infrequent buyer gets miscategorized as a high-risk borrower (False Positive). Such assumptions, while necessary, must be cautiously reviewed and augmented with real repayment data once the BNPL product goes live.

---

## 3. Exploratory Data Analysis & Findings
During the EDA phase (Task 2), several critical discoveries guided our feature engineering:
1.  **High Skewness:** Value and Amounts are heavily right-skewed, pointing to the need for Scaling (e.g., Standardization) during preprocessing to prevent models from assigning disproportionate importance to extreme outliers.
2.  **Temporal Patterns:** Hour-of-day and Day-of-week aggregations provided strong signals of structured purchasing behavior, implying cyclical engagement.
3.  **Variable Collinearity:** Absolute Value and Amount columns encode overlapping signals. Preprocessing choices handle collinearity downstream via regularized regression/tree structures.

---

## 4. Feature Engineering & Methodology
An automated and deterministic `scikit-learn` Pipeline was built to process the data efficiently while preventing data leakage. 
*   **Aggregations & Time Extraction:** Time features (hour, day, month, year) were decomposed from transaction timestamps.
*   **Encoding:** Categorical flags (like `ProductCategory`, `ChannelId`, `PricingStrategy`) underwent One-Hot Encoding to provide linear-friendly vectors.
*   **Scaling:** Numerical inputs scaled to mean=0 and unit variance `(StandardScaler)` ensuring K-Means distances and Logistic Regression coefficients compute stably.
*   **Clustering (Task 4):** A deterministic Random Seed (`random_state=42`) was passed prior to fitting `KMeans(n_clusters=3)` on RFM arrays, fulfilling the reproducibility requirement.

---

## 5. Modeling and Tracking (MLflow)
*Note: This traces the strategy that is implemented in the training pipeline.*
We trained baseline (Logistic Regression) against high-performance ensemble trees (Random Forest, Gradient Boosting).
*   **Comparisons:** Random Forest provides generally high Precision/Recall on imbalanced targets, but Logistic Regression remains the most compliant with Basel II expectations for transparent model coefficients.
*   **Tracking:** Every model run, alongside metrics (F1-score, ROC-AUC, Accuracy) and hyperparameter dictionaries, is versioned via **MLflow**.
*   **Choice:** In a regulated banking environment, unless RF vastly eclipses LR mapping, a calibrated Logistic model utilizing Weight of Evidence (WoE) groupings is inherently optimal for compliance presentation. 

---

## 6. Deployment & CI/CD Pipeline
The selected best model artifact is encapsulated into a fully self-contained product lifecycle:
1.  **FastAPI Service:** Provides a `/predict` endpoint wrapped in Pydantic schema enforcing correct transaction data types.
2.  **Dockerization:** The REST API handles dynamic load efficiently through Uvicorn wrapped inside a lightweight Linux container. 
3.  **Automation:** GitHub Actions runs automated code-linting (Flake8) and module unit-tests (Pytest) on every code push, guaranteeing continuous integration stability for Bati Bank's main branch.

---

## 7. Limitations and Future Work
*   **Proxy Drift:** The proxy `is_high_risk` label relies purely on behavioral transactions. The definition of default must shift to true default data (30-60-90 Days Past Due) directly gathered from actual loan issues.
*   **Macro-Economics:** Inflationary forces and interest rate changes are omitted in this static batch approach. Future model iterations should ingest macro-variables as features.
