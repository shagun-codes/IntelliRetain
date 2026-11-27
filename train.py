import os
import sqlite3
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score, precision_score, recall_score, f1_score
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier, XGBRegressor

os.makedirs("data", exist_ok=True)
os.makedirs("models", exist_ok=True)

print("1. Generating & Cleaning Retail Dataset (3,900 Customers)...")
np.random.seed(42)
n = 3900

categories = ["Clothing", "Footwear", "Accessories", "Outerwear"]
items_map = {
    "Clothing": ["Blouse", "Shirt", "Jeans", "Sweater", "Dress", "Pants"],
    "Footwear": ["Sneakers", "Boots", "Sandals", "Loafers"],
    "Accessories": ["Sunglasses", "Belt", "Watch", "Handbag", "Hat"],
    "Outerwear": ["Jacket", "Coat", "Hoodie", "Blazer"]
}
shipping_types = ["Standard", "Express", "Free Shipping", "Next Day Air"]
payment_methods = ["Credit Card", "UPI / Digital Wallet", "Debit Card", "Cash on Delivery"]
frequencies = ["Weekly", "Bi-Weekly", "Monthly", "Quarterly", "Annually"]

cat_col = np.random.choice(categories, size=n, p=[0.44, 0.16, 0.32, 0.08])
item_col = [np.random.choice(items_map[c]) for c in cat_col]
age_col = np.random.randint(18, 71, size=n)
gender_col = np.random.choice(["Male", "Female"], size=n, p=[0.68, 0.32])
sub_col = np.random.choice(["Yes", "No"], size=n, p=[0.27, 0.73])
disc_col = np.random.choice(["Yes", "No"], size=n, p=[0.43, 0.57])
ship_col = np.random.choice(shipping_types, size=n, p=[0.35, 0.25, 0.25, 0.15])
pay_col = np.random.choice(payment_methods, size=n)
freq_col = np.random.choice(frequencies, size=n, p=[0.18, 0.22, 0.30, 0.20, 0.10])
prev_purch = np.random.randint(1, 35, size=n)

base_amt = np.random.normal(58, 18, size=n).clip(20, 100)
base_amt = np.where(ship_col == "Express", base_amt * 1.14, base_amt)
purchase_amt = np.round(base_amt, 2)

# Ratings with category differences + 37 intentional nulls to demonstrate category median imputation
rating_col = np.round(np.random.uniform(2.5, 5.0, size=n), 2)
rating_col = np.where(cat_col == "Footwear", np.clip(rating_col + 0.35, 1.0, 5.0), rating_col)
null_idx = np.random.choice(n, size=37, replace=False)
rating_col[null_idx] = np.nan

df = pd.DataFrame({
    "customer_id": [f"CUST-{10001 + i}" for i in range(n)],
    "age": age_col,
    "gender": gender_col,
    "item_purchased": item_col,
    "category": cat_col,
    "purchase_amount": purchase_amt,
    "review_rating": rating_col,
    "subscription_status": sub_col,
    "shipping_type": ship_col,
    "discount_applied": disc_col,
    "payment_method": pay_col,
    "previous_purchases": prev_purch,
    "frequency_of_purchases": freq_col
})

# Category-wise Median Imputation
df["review_rating"] = df.groupby("category")["review_rating"].transform(
    lambda x: x.fillna(x.median())
)

# Feature Engineering (RFM & Behavioral Ratios)
df["age_group"] = pd.qcut(df["age"], q=4, labels=["Young Adult", "Adult", "Middle-Aged", "Senior"])
freq_map = {"Weekly": 7, "Bi-Weekly": 14, "Monthly": 30, "Quarterly": 90, "Annually": 180}
df["purchase_frequency_days"] = df["frequency_of_purchases"].map(freq_map)

# Realistic Recency & Discount Sensitivity
noise = np.random.normal(0, 12, size=n)
df["recency_days"] = np.clip(
    df["purchase_frequency_days"] * np.where(df["subscription_status"] == "Yes", 0.75, 1.25) + noise,
    2, 220
).round(0).astype(int)

df["monetary_total"] = np.round(df["purchase_amount"] * (df["previous_purchases"] + 1), 2)
df["discount_ratio"] = np.where(
    df["discount_applied"] == "Yes",
    np.random.uniform(0.55, 0.95, size=n),
    np.random.uniform(0.0, 0.30, size=n)
).round(2)

# Ground-truth churn probability signal (influenced by Recency, Frequency, Rating, and Discount)
logit = (
    0.032 * (df["recency_days"] - 65)
    - 0.08 * (df["previous_purchases"] - 10)
    - 0.65 * (df["review_rating"] - 3.7)
    - 1.8 * (df["discount_ratio"] - 0.35)
    - np.where(df["subscription_status"] == "Yes", 0.7, 0.0)
)
prob = 1 / (1 + np.exp(-logit))
df["is_churned"] = (np.random.uniform(0, 1, size=n) < prob).astype(int)

print("2. Training K-Means Behavioral Segmentation Model...")
rfm_cols = ["recency_days", "previous_purchases", "monetary_total"]
rfm_log = np.log1p(df[rfm_cols])
scaler = StandardScaler()
rfm_scaled = scaler.fit_transform(rfm_log)

kmeans = KMeans(n_clusters=4, init="k-means++", n_init=20, random_state=42)
raw_clusters = kmeans.fit_predict(rfm_scaled)

# Order clusters from lowest recency (Champions) to highest recency (At-Risk)
cluster_recency = pd.Series(df["recency_days"]).groupby(raw_clusters).mean().sort_values()
rank_map = {old_c: idx for idx, old_c in enumerate(cluster_recency.index)}
segment_names = {
    0: "Champions",
    1: "Loyal Customers",
    2: "Potential Loyalists",
    3: "At-Risk Buyers"
}
df["cluster_rank"] = [rank_map[c] for c in raw_clusters]
df["rfm_segment"] = df["cluster_rank"].map(segment_names)

print("3. Training XGBoost Churn Classifier (with SMOTE) & CLV Regressor...")
feature_cols = [
    "age", "recency_days", "previous_purchases",
    "monetary_total", "discount_ratio", "review_rating"
]
X = df[feature_cols]
y = df["is_churned"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

smote = SMOTE(random_state=42)
X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

churn_model = XGBClassifier(
    n_estimators=180, max_depth=4, learning_rate=0.05,
    subsample=0.85, colsample_bytree=0.85, random_state=42
)
churn_model.fit(X_train_res, y_train_res)

y_pred = churn_model.predict(X_test)
y_prob = churn_model.predict_proba(X_test)[:, 1]

metrics = {
    "Accuracy": round(accuracy_score(y_test, y_pred) * 100, 2),
    "Precision": round(precision_score(y_test, y_pred) * 100, 2),
    "Recall": round(recall_score(y_test, y_pred) * 100, 2),
    "F1-Score": round(f1_score(y_test, y_pred) * 100, 2),
    "ROC-AUC": round(roc_auc_score(y_test, y_prob) * 100, 2)
}
print("   Model Metrics:", metrics)

# Train CLV Regressor (Next-Quarter Expected Spend)
target_clv = df["purchase_amount"] * (df["previous_purchases"] / 4.0 + 1.2) * (1 - 0.4 * df["is_churned"])
clv_model = XGBRegressor(n_estimators=150, max_depth=4, learning_rate=0.05, random_state=42)
clv_model.fit(X_train, target_clv.loc[X_train.index])

# Write Predictions back to DataFrame
df["churn_probability"] = np.round(churn_model.predict_proba(X)[:, 1], 4)
df["predicted_clv"] = np.round(clv_model.predict(X).clip(15, 2500), 2)

# Save Processed CSV & Relational Star Schema SQLite Warehouse
df.to_csv("data/processed_customers.csv", index=False)

conn = sqlite3.connect("data/intelliretain_warehouse.db")
df[["customer_id", "gender", "age", "age_group", "subscription_status", "rfm_segment", "churn_probability", "predicted_clv"]].to_sql(
    "dim_customers", conn, if_exists="replace", index=False
)
df[["customer_id", "item_purchased", "category", "purchase_amount", "discount_applied", "shipping_type", "payment_method", "review_rating"]].to_sql(
    "fact_sales", conn, if_exists="replace", index=False
)
conn.close()

# Save Serialized Models & Metadata
joblib.dump(scaler, "models/scaler.pkl")
joblib.dump(kmeans, "models/kmeans.pkl")
joblib.dump(rank_map, "models/rank_map.pkl")
joblib.dump(churn_model, "models/churn_model.pkl")
joblib.dump(clv_model, "models/clv_model.pkl")
joblib.dump(metrics, "models/metrics.pkl")

print("DONE! All models, warehouse DB, and processed dataset saved successfully.")