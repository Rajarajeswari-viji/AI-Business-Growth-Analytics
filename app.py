import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

st.set_page_config(page_title="AI Clothing Business Analytics", page_icon="👕", layout="wide")
st.title("👕 AI-Driven Business Growth & Market Potential Analytics")
st.caption("A basic AI/ML analytics prototype for clothing retailers")

REQUIRED = ["date", "product", "category", "region", "units_sold",
            "unit_price", "unit_cost", "revenue", "profit", "marketing_spend"]

@st.cache_data
def load_default():
    return pd.read_csv("dataset/clothing_sales.csv")

uploaded = st.sidebar.file_uploader("Upload your clothing sales CSV (optional)", type=["csv"])
try:
    data = pd.read_csv(uploaded) if uploaded else load_default()
except Exception as e:
    st.error(f"Could not read the dataset: {e}")
    st.stop()

missing = [c for c in REQUIRED if c not in data.columns]
if missing:
    st.error("Dataset is missing these required columns: " + ", ".join(missing))
    st.info("Use the sample dataset or upload a CSV with the same column names.")
    st.stop()

data["date"] = pd.to_datetime(data["date"], errors="coerce")
numeric_cols = ["units_sold", "unit_price", "unit_cost", "revenue", "profit", "marketing_spend"]
for col in numeric_cols:
    data[col] = pd.to_numeric(data[col], errors="coerce")
data = data.dropna(subset=["date"] + numeric_cols + ["product", "category", "region"])
data = data[data["units_sold"] >= 0]
if data.empty:
    st.error("No valid rows found in the uploaded dataset.")
    st.stop()

data["month"] = data["date"].dt.to_period("M").dt.to_timestamp()
monthly = data.groupby("month", as_index=False).agg(
    revenue=("revenue", "sum"),
    profit=("profit", "sum"),
    units_sold=("units_sold", "sum")
).sort_values("month")

total_revenue = data["revenue"].sum()
total_profit = data["profit"].sum()
total_units = data["units_sold"].sum()
margin = (total_profit / total_revenue * 100) if total_revenue else 0

c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Revenue", f"₹{total_revenue:,.0f}")
c2.metric("Total Profit", f"₹{total_profit:,.0f}")
c3.metric("Units Sold", f"{total_units:,.0f}")
c4.metric("Profit Margin", f"{margin:.1f}%")

st.subheader("Business performance")
left, right = st.columns(2)
with left:
    st.plotly_chart(px.line(monthly, x="month", y="revenue", markers=True,
                            title="Monthly Revenue Trend", labels={"month":"Month","revenue":"Revenue (₹)"}),
                     use_container_width=True)
with right:
    category_sales = data.groupby("category", as_index=False)["revenue"].sum().sort_values("revenue", ascending=False)
    st.plotly_chart(px.bar(category_sales, x="category", y="revenue", color="category",
                           title="Revenue by Clothing Category",
                           labels={"category":"Category","revenue":"Revenue (₹)"}),
                     use_container_width=True)

st.subheader("Top-selling products")
product_sales = data.groupby("product", as_index=False).agg(
    units_sold=("units_sold","sum"), revenue=("revenue","sum"), profit=("profit","sum")
).sort_values("revenue", ascending=False)
st.dataframe(product_sales.head(10), use_container_width=True)

st.subheader("Market potential")
region_sales = data.groupby("region", as_index=False).agg(
    revenue=("revenue","sum"), units_sold=("units_sold","sum"), profit=("profit","sum")
).sort_values("revenue", ascending=False)
st.plotly_chart(px.bar(region_sales, x="region", y="revenue", color="region",
                       title="Revenue by Region", labels={"revenue":"Revenue (₹)","region":"Region"}),
                 use_container_width=True)
best_category = category_sales.iloc[0]["category"]
best_region = region_sales.iloc[0]["region"]
best_product = product_sales.iloc[0]["product"]

st.info(
    f"Sample-data insight: **{best_category}** is the highest-revenue category, "
    f"**{best_region}** is the strongest region, and **{best_product}** is the top product. "
    "These are historical indicators, not proof of future demand."
)

st.subheader("AI monthly sales prediction")
if len(monthly) >= 6:
    forecast_data = monthly.copy().sort_values("month")
    forecast_data["t"] = np.arange(len(forecast_data))
    forecast_data["month_num"] = forecast_data["month"].dt.month
    X = forecast_data[["t", "month_num"]]
    y = forecast_data["revenue"]

    if len(forecast_data) >= 8:
        split = max(1, len(forecast_data) - 3)
        model = RandomForestRegressor(n_estimators=150, random_state=42)
        model.fit(X.iloc[:split], y.iloc[:split])
        test_pred = model.predict(X.iloc[split:])
        mae = mean_absolute_error(y.iloc[split:], test_pred)
        st.caption(f"Simple chronological test MAE: ₹{mae:,.0f} (lower is better; performance depends on the dataset).")
        model.fit(X, y)
    else:
        model = RandomForestRegressor(n_estimators=150, random_state=42)
        model.fit(X, y)

    horizon = st.slider("Months to forecast", min_value=1, max_value=6, value=3)
    future_dates = pd.date_range(forecast_data["month"].max() + pd.offsets.MonthBegin(1),
                                 periods=horizon, freq="MS")
    future_X = pd.DataFrame({
        "t": np.arange(len(forecast_data), len(forecast_data) + horizon),
        "month_num": future_dates.month
    })
    predictions = model.predict(future_X)
    forecast = pd.DataFrame({"month": future_dates, "predicted_revenue": predictions})
    st.plotly_chart(px.line(forecast, x="month", y="predicted_revenue", markers=True,
                            title="Estimated Future Monthly Revenue",
                            labels={"month":"Month","predicted_revenue":"Predicted revenue (₹)"}),
                     use_container_width=True)
    st.dataframe(forecast.assign(predicted_revenue=forecast["predicted_revenue"].round(2)),
                 use_container_width=True)
else:
    st.warning("At least 6 different months of data are needed for the demo prediction.")

st.subheader("Business growth suggestions")
suggestions = []
if margin < 20:
    suggestions.append("Review product costs, discounts and supplier prices because the overall profit margin is below 20%.")
else:
    suggestions.append("Maintain profit tracking and test small, measured promotions on high-margin products.")
suggestions.append(f"Review stock availability for {best_product}, the highest-revenue product in this dataset.")
suggestions.append(f"Study customer demand and delivery costs in {best_region} before expanding there.")
suggestions.append(f"Compare {best_category} with other categories over several months before increasing its inventory.")
for item in suggestions:
    st.write("• " + item)

st.caption("Educational prototype. Forecasts use a small Random Forest model and synthetic sample data; validate with real sales records before making business decisions.")
