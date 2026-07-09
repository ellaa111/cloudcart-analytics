"""
CloudCart Analytics — Live Cloud Dashboard
Phase 2 Practical Component: Cloud Computing in Retail & E-Commerce

This app runs entirely on Streamlit Community Cloud's servers, not on the
visitor's device. Every time someone moves a slider, the simulation,
aggregation, recommendation model, and forecast are recomputed on the
cloud server and streamed back to their browser. That live recompute-on-
demand is the practical proof of "cloud computing adds value" that a
static notebook can't show on its own.
"""

import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.linear_model import LinearRegression

# ---------------------------------------------------------------------------
# PAGE CONFIG + STYLE
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="CloudCart Analytics — Live Cloud Dashboard",
    page_icon="☁️",
    layout="wide",
)

PRIMARY = "#0F6E6E"
SECONDARY = "#1C7293"
ACCENT = "#E4572E"

plt.rcParams["figure.dpi"] = 130
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False

st.markdown(
    f"""
    <style>
    .cc-badge {{
        display:inline-block; padding:4px 12px; border-radius:20px;
        background:{PRIMARY}22; color:{PRIMARY}; font-weight:600; font-size:0.8rem;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# HEADER
# ---------------------------------------------------------------------------
st.markdown('<span class="cc-badge">☁️ RUNNING LIVE ON STREAMLIT CLOUD</span>', unsafe_allow_html=True)
st.title("CloudCart Analytics")
st.caption(
    "Phase 2 Practical Component · Retail & E-Commerce · "
    "Every control below triggers a fresh computation on this app's cloud server."
)

with st.expander("ℹ️ What am I looking at? (read this first)", expanded=False):
    st.markdown(
        """
This dashboard is the **deployed, always-on version** of the CloudCart Analytics
Colab notebook. It is hosted on **Streamlit Community Cloud** — a free cloud
platform that keeps this app running 24/7 at a public URL, with no server for
you to manage.

**Why this counts as "cloud computing adding value" (not just a claim):**
- Nobody needs Python, pandas, or scikit-learn installed — the app runs entirely
  on Streamlit's servers, and only the rendered result is sent to your browser.
- Multiple people can open the same link at the same time; each gets their own
  computation run on demand.
- The **"Simulate at Scale"** slider below lets you push the workload up
  (more customers, more days, more transactions) and watch the recompute time —
  this is a small, visible stand-in for the elasticity real retailers rely on
  during traffic spikes like Black Friday.
        """
    )

st.divider()

# ---------------------------------------------------------------------------
# SIDEBAR CONTROLS
# ---------------------------------------------------------------------------
st.sidebar.header("⚙️ Controls")

st.sidebar.subheader("Simulate at Scale")
n_customers = st.sidebar.slider("Number of customers", 100, 20000, 300, step=100)
n_days = st.sidebar.slider("Days of order history", 30, 365, 60, step=15)
avg_daily_orders = st.sidebar.slider("Avg. orders per day", 10, 500, 25, step=5)

st.sidebar.subheader("Personalization")
sample_customer_choice = st.sidebar.number_input(
    "Customer ID to generate recommendations for", min_value=1, max_value=n_customers, value=1
)

st.sidebar.subheader("Inventory Forecast")
# product list defined after data generation; placeholder set below

st.sidebar.markdown("---")
st.sidebar.caption(
    "Every change above re-runs the simulation, the recommender, and the "
    "forecast **on the server**, live."
)

# ---------------------------------------------------------------------------
# DATA SIMULATION (cached by its input parameters — cloud-style statelessness)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def simulate_data(n_customers, n_days, avg_daily_orders, seed=42):
    rng = np.random.default_rng(seed)

    products = pd.DataFrame(
        {
            "product_id": range(1, 13),
            "product_name": [
                "Running Shoes", "Wireless Earbuds", "Yoga Mat", "Coffee Maker",
                "Backpack", "Desk Lamp", "Bluetooth Speaker", "Water Bottle",
                "Office Chair", "Phone Case", "Sunglasses", "Fitness Tracker",
            ],
            "category": [
                "Footwear", "Electronics", "Fitness", "Home", "Bags", "Home",
                "Electronics", "Fitness", "Home", "Accessories", "Accessories", "Electronics",
            ],
            "price": [79.99, 59.99, 24.99, 89.99, 49.99, 34.99, 44.99, 14.99, 149.99, 19.99, 29.99, 69.99],
        }
    )
    popularity = np.array([9, 12, 5, 6, 7, 4, 10, 6, 3, 8, 5, 9])
    popularity = popularity / popularity.sum()

    rows = []
    for day in range(n_days):
        daily_orders = rng.poisson(lam=avg_daily_orders)
        cust_ids = rng.integers(1, n_customers + 1, size=daily_orders)
        prod_ids = rng.choice(products["product_id"], size=daily_orders, p=popularity)
        qtys = rng.choice([1, 1, 1, 2, 3], size=daily_orders)
        rows.append(pd.DataFrame({"day": day, "customer_id": cust_ids, "product_id": prod_ids, "quantity": qtys}))

    transactions = pd.concat(rows, ignore_index=True)
    transactions = transactions.merge(products, on="product_id")
    transactions["revenue"] = transactions["quantity"] * transactions["price"]
    return transactions, products


t0 = time.perf_counter()
transactions, products = simulate_data(n_customers, n_days, avg_daily_orders)
sim_seconds = time.perf_counter() - t0

# ---------------------------------------------------------------------------
# KPI ROW
# ---------------------------------------------------------------------------
total_revenue = transactions["revenue"].sum()
total_orders = len(transactions)
unique_customers = transactions["customer_id"].nunique()
aov = transactions.groupby(["day", "customer_id"])["revenue"].sum().mean()

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Total Revenue", f"${total_revenue:,.0f}")
k2.metric("Transactions Processed", f"{total_orders:,}")
k3.metric("Unique Customers", f"{unique_customers:,}")
k4.metric("Avg. Order Value", f"${aov:,.2f}")
k5.metric("Server Compute Time", f"{sim_seconds*1000:,.0f} ms")

st.caption(
    f"👆 That last number is real: generating and processing **{total_orders:,} transactions** "
    f"just took {sim_seconds*1000:,.0f} ms on this cloud server. Push the sliders in the sidebar "
    f"to 20,000 customers / 365 days and watch it still resolve in a couple of seconds — "
    f"that headroom is what \"elastic cloud compute\" means in practice."
)

st.divider()

# ---------------------------------------------------------------------------
# REVENUE + TOP PRODUCTS
# ---------------------------------------------------------------------------
col1, col2 = st.columns(2)

with col1:
    st.subheader("📈 Daily Revenue Trend")
    daily_revenue = transactions.groupby("day")["revenue"].sum().reindex(range(n_days), fill_value=0)
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.plot(daily_revenue.index, daily_revenue.values, color=PRIMARY, linewidth=2)
    ax.fill_between(daily_revenue.index, daily_revenue.values, color=PRIMARY, alpha=0.12)
    ax.set_xlabel("Day")
    ax.set_ylabel("Revenue ($)")
    st.pyplot(fig, use_container_width=True)

with col2:
    st.subheader("🏆 Top Products by Revenue")
    top_products = transactions.groupby("product_name")["revenue"].sum().sort_values(ascending=False).head(6)
    fig2, ax2 = plt.subplots(figsize=(6, 3.6))
    ax2.barh(top_products.index[::-1], top_products.values[::-1], color=PRIMARY)
    ax2.set_xlabel("Revenue ($)")
    st.pyplot(fig2, use_container_width=True)

st.divider()

# ---------------------------------------------------------------------------
# AI PERSONALIZATION
# ---------------------------------------------------------------------------
st.subheader("🧠 AI-Powered Personalization")
st.caption("Live cosine-similarity recommendation, recomputed for whichever customer ID you pick in the sidebar.")

matrix = transactions.pivot_table(index="customer_id", columns="product_name", values="quantity", aggfunc="sum", fill_value=0)

rec_col1, rec_col2 = st.columns(2)

if sample_customer_choice in matrix.index:
    item_similarity = pd.DataFrame(cosine_similarity(matrix.T), index=matrix.columns, columns=matrix.columns)
    bought = matrix.loc[sample_customer_choice]
    already_bought = bought[bought > 0].index.tolist()

    if already_bought:
        scores = item_similarity[already_bought].sum(axis=1).drop(labels=already_bought, errors="ignore")
        recommended = scores.sort_values(ascending=False).head(3).index.tolist()
    else:
        top_products_all = transactions.groupby("product_name")["revenue"].sum().sort_values(ascending=False)
        recommended = top_products_all.index[:3].tolist()

    with rec_col1:
        st.markdown(f"**Customer #{sample_customer_choice} previously bought:**")
        if already_bought:
            for b in already_bought:
                st.markdown(f"- {b}")
        else:
            st.markdown("*(no purchase history yet — showing best sellers instead)*")

    with rec_col2:
        st.markdown("**Cloud-generated recommendations:**")
        for r in recommended:
            st.markdown(
                f"<div style='background:{ACCENT};color:white;padding:8px 14px;"
                f"border-radius:8px;margin-bottom:6px;font-weight:600;'>{r}</div>",
                unsafe_allow_html=True,
            )
else:
    st.info("That customer ID has no orders in the current simulated dataset — try a smaller ID.")

st.divider()

# ---------------------------------------------------------------------------
# DEMAND FORECASTING
# ---------------------------------------------------------------------------
st.subheader("📦 Demand Forecasting for Inventory")

forecast_product = st.selectbox("Choose a product to forecast", products["product_name"].tolist(), index=1)

daily_qty = (
    transactions[transactions["product_name"] == forecast_product]
    .groupby("day")["quantity"].sum()
    .reindex(range(n_days), fill_value=0)
)

X = daily_qty.index.values.reshape(-1, 1)
y = daily_qty.values
model = LinearRegression().fit(X, y)
future_days = np.arange(n_days, n_days + 7).reshape(-1, 1)
forecast = np.clip(model.predict(future_days), 0, None)
restock_units = int(np.ceil(forecast.sum()))

fcol1, fcol2 = st.columns([3, 1])

with fcol1:
    fig3, ax3 = plt.subplots(figsize=(8, 3.6))
    ax3.plot(daily_qty.index, daily_qty.values, label="Actual daily units sold", color=SECONDARY)
    ax3.plot(future_days.flatten(), forecast, "--", label="7-day forecast", color=ACCENT, linewidth=2)
    ax3.axvline(n_days - 0.5, color="gray", linestyle=":", linewidth=1)
    ax3.set_xlabel("Day")
    ax3.set_ylabel("Units Sold")
    ax3.legend()
    st.pyplot(fig3, use_container_width=True)

with fcol2:
    st.metric(f"7-Day Forecast — {forecast_product}", f"{restock_units} units")
    st.caption("In production, a cloud system would auto-trigger a restock alert the moment warehouse stock dips below this level.")

st.divider()
st.caption(
    "CloudCart Analytics · Phase 2 Practical Component · Deployed on Streamlit Community Cloud (free tier) · "
    "Source notebook: CloudCart_Analytics_Phase2_Colab.ipynb"
)
