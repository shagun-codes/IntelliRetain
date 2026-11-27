import sqlite3
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="IntelliRetain | AI Customer Retention Platform",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- CUSTOM ENTERPRISE UI STYLING ---
st.markdown("""
<style>
    /* Main background & font polish */
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }
    /* Hero Banner */
    .hero-banner {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 60%, #2563eb 100%);
        padding: 1.6rem 2rem;
        border-radius: 14px;
        color: white;
        margin-bottom: 1.4rem;
        box-shadow: 0 8px 24px rgba(30, 58, 138, 0.18);
    }
    .hero-title {
        font-size: 1.85rem;
        font-weight: 800;
        margin: 0;
        letter-spacing: -0.3px;
    }
    .hero-sub {
        font-size: 0.95rem;
        color: #cbd5e1;
        margin-top: 0.35rem;
        margin-bottom: 0;
    }
    .badge {
        display: inline-block;
        background: rgba(255, 255, 255, 0.16);
        padding: 3px 10px;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 600;
        margin-bottom: 0.5rem;
        letter-spacing: 0.5px;
    }
    /* Metric Cards */
    div[data-testid="stMetric"] {
        background-color: #ffffff;
        border: 1px solid #e2e8f0;
        padding: 14px 18px;
        border-radius: 12px;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
    }
    div[data-testid="stMetricLabel"] {
        font-weight: 600;
        color: #475569;
    }
    div[data-testid="stMetricValue"] {
        font-weight: 800;
        color: #0f172a;
    }
    /* Tabs styling */
    button[data-baseweb="tab"] {
        font-size: 0.95rem;
        font-weight: 600;
        padding: 10px 18px;
    }
</style>
""", unsafe_allow_html=True)

# --- LOAD ARTIFACTS & DATA ---
@st.cache_resource
def load_artifacts():
    scaler = joblib.load("models/scaler.pkl")
    kmeans = joblib.load("models/kmeans.pkl")
    rank_map = joblib.load("models/rank_map.pkl")
    churn_model = joblib.load("models/churn_model.pkl")
    clv_model = joblib.load("models/clv_model.pkl")
    metrics = joblib.load("models/metrics.pkl")
    return scaler, kmeans, rank_map, churn_model, clv_model, metrics

@st.cache_data
def load_data():
    return pd.read_csv("data/processed_customers.csv")

scaler, kmeans, rank_map, churn_model, clv_model, metrics = load_artifacts()
df = load_data()

# --- SIDEBAR ---
with st.sidebar:
    st.markdown("## 🚀 IntelliRetain")
    st.caption("AI-Powered Customer Behavior & Retention Suite")
    st.divider()

    st.markdown("### 🎛️ Global Data Filters")
    selected_cat = st.multiselect(
        "Product Category",
        options=sorted(df["category"].unique()),
        default=list(df["category"].unique())
    )
    selected_sub = st.multiselect(
        "Subscription Status",
        options=sorted(df["subscription_status"].unique()),
        default=list(df["subscription_status"].unique())
    )
    selected_seg = st.multiselect(
        "Behavioral Persona",
        options=["Champions", "Loyal Customers", "Potential Loyalists", "At-Risk Buyers"],
        default=["Champions", "Loyal Customers", "Potential Loyalists", "At-Risk Buyers"]
    )

    st.divider()
    st.markdown("### 🧠 Active ML Pipeline")
    st.success("• Star Schema Warehouse: Connected\n• K-Means Segmenter (K=4): Ready\n• XGBoost + SMOTE Classifier: Ready\n• XGBoost CLV Forecaster: Ready")

filtered_df = df[
    (df["category"].isin(selected_cat)) &
    (df["subscription_status"].isin(selected_sub)) &
    (df["rfm_segment"].isin(selected_seg))
]

if filtered_df.empty:
    st.warning("⚠️ Selected filters returned 0 customers. Please select at least one option in the sidebar.")
    st.stop()

# --- HERO HEADER BANNER ---
st.markdown("""
<div class="hero-banner">
    <h1 class="hero-title">IntelliRetain: Customer Behavior Analytics & Predictive Retention</h1>
    <p class="hero-sub">Unified Relational Star Schema Warehousing • RFM K-Means Segmentation • XGBoost Churn & CLV Intelligence</p>
</div>
""", unsafe_allow_html=True)

# --- TOP KPI METRIC ROW ---
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("👥 Active Customers", f"{len(filtered_df):,}", f"{len(filtered_df)/len(df)*100:.0f}% of base")
k2.metric("💰 Cumulative Revenue", f"${filtered_df['monetary_total'].sum():,.0f}")
k3.metric("🛒 Avg Order Value", f"${filtered_df['purchase_amount'].mean():.2f}")
high_risk_pct = (filtered_df['churn_probability'] > 0.5).mean() * 100
k4.metric("⚠️ High Churn Risk", f"{high_risk_pct:.1f}%", delta="Needs Action", delta_color="inverse")
k5.metric("⭐ Avg Satisfaction", f"{filtered_df['review_rating'].mean():.2f} / 5.0")

st.markdown("<br>", unsafe_allow_html=True)

# --- MAIN NAVIGATION TABS ---
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Executive BI Dashboard",
    "🧩 RFM Customer Personas",
    "🎛️ Live 'What-If' Retention Simulator",
    "🗄️ Star Schema SQL & Model Evaluation"
])

COLOR_PALETTE = ["#1e3a8a", "#2563eb", "#0ea5e9", "#10b981", "#f59e0b"]

# ==============================================================================
# TAB 1: EXECUTIVE BI DASHBOARD
# ==============================================================================
with tab1:
    c1, c2 = st.columns(2)
    with c1:
        rev_cat = filtered_df.groupby("category", as_index=False)["monetary_total"].sum().sort_values("monetary_total", ascending=False)
        fig1 = px.bar(
            rev_cat, x="category", y="monetary_total", color="category",
            title="<b>Cumulative Revenue by Product Category</b>",
            labels={"monetary_total": "Revenue ($)", "category": "Category"},
            text_auto=".2s", color_discrete_sequence=COLOR_PALETTE
        )
        fig1.update_layout(showlegend=False, plot_bgcolor="rgba(0,0,0,0)", margin=dict(t=45, b=20))
        st.plotly_chart(fig1, use_container_width=True)

    with c2:
        seg_counts = filtered_df["rfm_segment"].value_counts().reset_index()
        seg_counts.columns = ["Segment", "Count"]
        fig2 = px.pie(
            seg_counts, names="Segment", values="Count", hole=0.52,
            title="<b>Customer Base Split by RFM Persona</b>",
            color="Segment",
            color_discrete_map={
                "Champions": "#10b981",
                "Loyal Customers": "#2563eb",
                "Potential Loyalists": "#f59e0b",
                "At-Risk Buyers": "#ef4444"
            }
        )
        fig2.update_traces(textposition="inside", textinfo="percent+label")
        fig2.update_layout(showlegend=False, margin=dict(t=45, b=20))
        st.plotly_chart(fig2, use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        ship_df = filtered_df.groupby("shipping_type", as_index=False)["purchase_amount"].mean().sort_values("purchase_amount", ascending=False)
        fig3 = px.bar(
            ship_df, x="shipping_type", y="purchase_amount", color="shipping_type",
            title="<b>Average Order Value (AOV) by Shipping Tier</b>",
            labels={"purchase_amount": "Avg Basket Spend ($)", "shipping_type": "Shipping Method"},
            text_auto=".2f", color_discrete_sequence=COLOR_PALETTE
        )
        fig3.update_layout(showlegend=False, plot_bgcolor="rgba(0,0,0,0)", margin=dict(t=45, b=20))
        st.plotly_chart(fig3, use_container_width=True)

    with c4:
        age_df = filtered_df.groupby("age_group", as_index=False)["monetary_total"].sum()
        fig4 = px.bar(
            age_df, x="age_group", y="monetary_total", color="age_group",
            title="<b>Revenue Contribution by Age Demographic</b>",
            labels={"monetary_total": "Revenue ($)", "age_group": "Age Group"},
            text_auto=".2s", color_discrete_sequence=COLOR_PALETTE
        )
        fig4.update_layout(showlegend=False, plot_bgcolor="rgba(0,0,0,0)", margin=dict(t=45, b=20))
        st.plotly_chart(fig4, use_container_width=True)

# ==============================================================================
# TAB 2: RFM CUSTOMER SEGMENTATION
# ==============================================================================
with tab2:
    st.subheader("🧩 Unsupervised K-Means Customer Personas & Action Playbook")
    summary_tbl = filtered_df.groupby("rfm_segment", as_index=False).agg(
        Customers=("customer_id", "count"),
        Avg_Recency_Days=("recency_days", "mean"),
        Avg_Frequency=("previous_purchases", "mean"),
        Avg_Monetary=("monetary_total", "mean"),
        Avg_Churn_Risk_Pct=("churn_probability", lambda x: x.mean() * 100),
        Avg_Predicted_CLV=("predicted_clv", "mean")
    ).round(2)

    strategy_map = {
        "Champions": "🌟 VIP early access & referral rewards (0% discount needed)",
        "Loyal Customers": "💎 Loyalty points & annual subscription upsell",
        "Potential Loyalists": "📦 Product bundles & free-shipping threshold nudges",
        "At-Risk Buyers": "🎯 Automated 15%–20% win-back promotional coupon"
    }
    summary_tbl["Recommended Retention Action"] = summary_tbl["rfm_segment"].map(strategy_map)
    st.dataframe(summary_tbl, use_container_width=True, hide_index=True)

    st.markdown("<br>", unsafe_allow_html=True)
    fig_3d = px.scatter_3d(
        filtered_df.sample(min(650, len(filtered_df)), random_state=42),
        x="recency_days", y="previous_purchases", z="monetary_total",
        color="rfm_segment",
        color_discrete_map={
            "Champions": "#10b981",
            "Loyal Customers": "#2563eb",
            "Potential Loyalists": "#f59e0b",
            "At-Risk Buyers": "#ef4444"
        },
        title="<b>Interactive 3D RFM Cluster Space (Recency × Frequency × Monetary)</b>",
        labels={"recency_days": "Recency (Days)", "previous_purchases": "Frequency", "monetary_total": "Monetary ($)"},
        height=540
    )
    st.plotly_chart(fig_3d, use_container_width=True)

# ==============================================================================
# TAB 3: LIVE WHAT-IF RETENTION SIMULATOR
# ==============================================================================
with tab3:
    st.subheader("🎛️ Counterfactual 'What-If' Promotional Retention Simulator")
    st.markdown("Configure a customer's behavioral profile on the left and slide the **Promotional Discount Offered (%)** to simulate real-time churn risk reduction.")

    col_left, col_right = st.columns([1.0, 1.4], gap="large")
    with col_left:
        with st.container(border=True):
            st.markdown("#### 👤 Customer Behavioral Inputs")
            sim_age = st.slider("Customer Age", 18, 70, 32)
            sim_recency = st.slider("Days Since Last Purchase (Recency)", 2, 200, 95)
            sim_freq = st.slider("Historical Orders (Frequency)", 1, 35, 5)
            sim_monetary = st.slider("Total Historical Spend ($)", 50, 2500, 380)
            sim_rating = st.slider("Average Review Rating", 1.0, 5.0, 3.6, step=0.1)
            st.divider()
            sim_discount = st.slider("🎁 Promotional Discount Offered (%)", 0, 35, 0, step=5)

    with col_right:
        disc_ratio_base = 0.05
        disc_ratio_sim = min(0.95, 0.05 + (sim_discount / 35.0) * 0.85)

        cols_feat = ["age", "recency_days", "previous_purchases", "monetary_total", "discount_ratio", "review_rating"]
        X_base = pd.DataFrame([[sim_age, sim_recency, sim_freq, sim_monetary, disc_ratio_base, sim_rating]], columns=cols_feat)
        X_sim = pd.DataFrame([[sim_age, sim_recency, sim_freq, sim_monetary, disc_ratio_sim, sim_rating]], columns=cols_feat)

        base_risk = float(churn_model.predict_proba(X_base)[0, 1]) * 100
        sim_risk = float(churn_model.predict_proba(X_sim)[0, 1]) * 100
        pred_clv = float(clv_model.predict(X_sim)[0])

        rfm_vec = scaler.transform(np.log1p([[sim_recency, sim_freq, sim_monetary]]))
        raw_c = int(kmeans.predict(rfm_vec)[0])
        seg_names = {0: "Champions", 1: "Loyal Customers", 2: "Potential Loyalists", 3: "At-Risk Buyers"}
        persona = seg_names[rank_map[raw_c]]

        m1, m2, m3 = st.columns(3)
        m1.metric("Assigned Persona", persona)
        m2.metric("Predicted Churn Risk", f"{sim_risk:.1f}%", delta=f"{sim_risk - base_risk:.1f}% vs 0% offer", delta_color="inverse")
        m3.metric("Next-Quarter CLV", f"${pred_clv:.2f}")

        # Smart AI Action Callout
        if sim_risk > 60:
            st.error(f"🚨 **High Churn Alert ({sim_risk:.1f}%):** Customer is highly likely to churn. Increase promotional discount to **15%–20%** to bring risk below the 40% safe threshold.")
        elif sim_risk > 40:
            st.warning(f"⚠️ **Moderate Churn Risk ({sim_risk:.1f}%):** Customer is borderline. A small loyalty nudge or free express shipping will stabilize retention.")
        else:
            st.success(f"✅ **Retained / Safe Zone ({sim_risk:.1f}%):** Customer retention probability is strong! Avoid over-discounting beyond {sim_discount}% to protect profit margin.")

        # Gauge + Sensitivity Curve side-by-side
        g_col, c_col = st.columns([1, 1.35])
        with g_col:
            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=sim_risk,
                number={"suffix": "%", "font": {"size": 28}},
                title={"text": "<b>Live Churn Risk Meter</b>", "font": {"size": 14}},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": "#1e3a8a"},
                    "steps": [
                        {"range": [0, 40], "color": "#bbf7d0"},
                        {"range": [40, 65], "color": "#fef08a"},
                        {"range": [65, 100], "color": "#fecaca"}
                    ],
                    "threshold": {"line": {"color": "red", "width": 3}, "thickness": 0.75, "value": 40}
                }
            ))
            fig_gauge.update_layout(height=280, margin=dict(t=45, b=10, l=20, r=20))
            st.plotly_chart(fig_gauge, use_container_width=True)

        with c_col:
            disc_grid = list(range(0, 40, 5))
            risks_curve = []
            for d in disc_grid:
                dr = min(0.95, 0.05 + (d / 35.0) * 0.85)
                row_d = pd.DataFrame([[sim_age, sim_recency, sim_freq, sim_monetary, dr, sim_rating]], columns=cols_feat)
                risks_curve.append(float(churn_model.predict_proba(row_d)[0, 1]) * 100)

            fig_sim = go.Figure()
            fig_sim.add_trace(go.Scatter(
                x=disc_grid, y=risks_curve, mode="lines+markers",
                line=dict(color="#2563eb", width=3), marker=dict(size=8), name="Churn Risk (%)"
            ))
            fig_sim.add_hline(y=40, line_dash="dash", line_color="#16a34a", annotation_text="Safe Threshold (40%)")
            fig_sim.update_layout(
                title="<b>Discount Elasticity Curve</b>",
                xaxis_title="Discount Offered (%)",
                yaxis_title="Churn Risk (%)",
                yaxis_range=[0, 100],
                height=280,
                plot_bgcolor="rgba(0,0,0,0)",
                margin=dict(t=45, b=20, l=20, r=20)
            )
            st.plotly_chart(fig_sim, use_container_width=True)

# ==============================================================================
# TAB 4: SQL WAREHOUSE & MODEL METRICS
# ==============================================================================
with tab4:
    st.subheader("🎯 XGBoost + SMOTE Model Validation Metrics")
    m_cols = st.columns(5)
    for idx, (k, v) in enumerate(metrics.items()):
        m_cols[idx].metric(k, f"{v}%")

    st.divider()
    st.subheader("🗄️ Live Relational Star Schema SQL Explorer")
    query_choice = st.selectbox(
        "Select Analytical SQL Query to Execute on Star Schema Warehouse:",
        [
            "Top 10 High-Risk At-Risk Customers (Churn > 75%)",
            "Category-Wise Revenue, Order Count & Average Rating",
            "Subscription vs. Non-Subscription Spend Comparison"
        ]
    )

    conn = sqlite3.connect("data/intelliretain_warehouse.db")
    if query_choice == "Top 10 High-Risk At-Risk Customers (Churn > 75%)":
        sql = """
        SELECT c.customer_id, c.gender, c.age_group, c.rfm_segment,
               ROUND(c.churn_probability * 100, 1) AS churn_risk_pct,
               c.predicted_clv, f.category, f.purchase_amount
        FROM dim_customers c
        JOIN fact_sales f ON c.customer_id = f.customer_id
        WHERE c.churn_probability > 0.75
        ORDER BY c.churn_probability DESC
        LIMIT 10;
        """
    elif query_choice == "Category-Wise Revenue, Order Count & Average Rating":
        sql = """
        SELECT f.category,
               COUNT(f.customer_id) AS total_orders,
               ROUND(SUM(f.purchase_amount), 2) AS total_sales,
               ROUND(AVG(f.review_rating), 2) AS avg_rating
        FROM fact_sales f
        GROUP BY f.category
        ORDER BY total_sales DESC;
        """
    else:
        sql = """
        SELECT c.subscription_status,
               COUNT(c.customer_id) AS total_customers,
               ROUND(AVG(f.purchase_amount), 2) AS avg_order_value,
               ROUND(AVG(c.churn_probability) * 100, 1) AS avg_churn_risk_pct
        FROM dim_customers c
        JOIN fact_sales f ON c.customer_id = f.customer_id
        GROUP BY c.subscription_status;
        """

    c_sql, c_res = st.columns([1, 1.35])
    with c_sql:
        st.markdown("**Executed SQL Query:**")
        st.code(sql, language="sql")
    with c_res:
        st.markdown("**Live Query Output:**")
        res_df = pd.read_sql_query(sql, conn)
        st.dataframe(res_df, use_container_width=True, hide_index=True)
    conn.close()