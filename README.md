## Credit Scoring Business Understanding

**1. Basel II Accord & Interpretability:**
The Basel II Accord sets strict regulatory frameworks for banks to properly measure and manage risk, tying capital reserves directly to these risk assessments. Consequently, predictive models must be fully transparent, well-documented, and interpretable so regulators can trace how a risk decision (and capital requirement) was derived. Black-box models are discouraged without extensive explainability layers.

**2. The Necessity of a Proxy Variable & Its Risks:**
Because the Xente eCommerce dataset has no explicit target label indicating loan defaults, a proxy variable (derived from user engagement metrics like Recency, Frequency, and Monetary behavior - RFM) is necessary to approximate creditworthiness. The business risk is that "low engagement" does not perfectly correlate with "credit default". We might mistakenly deny credit to a new, low-activity but high-income customer (false positive) reducing potential revenue, or conversely, approve credit for high-activity fraudsters (false negative).

**3. Model Trade-offs in Regulated Contexts:**
*   **Simple Models (Logistic Regression with Weight of Evidence - WoE):** Highly transparent, interpretable, and mathematically traceable. These align perfectly with regulatory audits but might sacrifice predictive performance by missing complex non-linear relationships.
*   **High-Performance Models (Gradient Boosting):** Extremely accurate at identifying subtle, complex interactions in data context. However, they lack direct interpretability, making it much harder to justify a credit rejection to a customer or a regulator without applying post-hoc explainability tools (like SHAP).