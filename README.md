# IntelliRetain: Customer Behavior Analytics & Predictive Retention System

An end-to-end data analytics and machine learning application built with **Python, Scikit-Learn, XGBoost, SMOTE, SQLite/SQL, Plotly, and Streamlit**.

## Key Features
- **Data Cleaning & Feature Engineering:** Category-wise median imputation, RFM (*Recency, Frequency, Monetary*) metrics, and discount dependency analysis across 3,900 customer profiles.
- **Behavioral Segmentation:** Unsupervised **K-Means Clustering** grouping customers into *Champions*, *Loyal Customers*, *Potential Loyalists*, and *At-Risk Buyers*.
- **Predictive Modeling:** **XGBoost Classifier** (with SMOTE) for churn probability scoring and **XGBoost Regressor** for next-quarter CLV forecasting.
- **Interactive Web Portal:** Multi-tab Streamlit dashboard with KPI filters, 3D RFM cluster explorer, SQL warehouse query explorer, and a live **What-If Retention Simulator**.

## How to Run Locally
```bash
pip install pandas numpy scikit-learn xgboost imbalanced-learn streamlit plotly joblib
python train.py
python -m streamlit run app.py