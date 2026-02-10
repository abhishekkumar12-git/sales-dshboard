import streamlit as st
import pandas as pd
import plotly.express as px
import numpy as np
from sklearn.linear_model import LinearRegression

st.set_page_config(layout="wide")

# Load data
data = pd.read_csv("sales.csv")

# Fix date format
data["Order Date"] = pd.to_datetime(data["Order Date"], dayfirst=True, errors="coerce")

st.title("📊 Sales Intelligence Dashboard")

# ----------- Filters -----------
region_filter = st.selectbox("Select Region", ["All"] + list(data["Region"].dropna().unique()))

if region_filter != "All":
    filtered_data = data[data["Region"] == region_filter]
else:
    filtered_data = data

# ----------- KPI Calculations -----------

total_sales = filtered_data["Sales"].sum()

# Monthly aggregation
monthly_sales = filtered_data.groupby(
    filtered_data["Order Date"].dt.to_period("M")
)["Sales"].sum().reset_index()

monthly_sales["Order Date"] = monthly_sales["Order Date"].astype(str)

# Growth calculation
if len(monthly_sales) > 1:
    last_month = monthly_sales["Sales"].iloc[-1]
    prev_month = monthly_sales["Sales"].iloc[-2]
    growth = ((last_month - prev_month) / prev_month) * 100 if prev_month != 0 else 0
else:
    growth = 0

# ----------- KPI Cards Layout -----------

col1, col2, col3 = st.columns(3)

col1.metric("Total Sales", f"{total_sales:,.0f}")
col2.metric("Last Month Sales", f"{last_month:,.0f}")
col3.metric("Monthly Growth %", f"{growth:.2f}%")

# ----------- Charts Layout -----------

col4, col5 = st.columns(2)

# Monthly Trend
fig_trend = px.line(
    monthly_sales,
    x="Order Date",
    y="Sales",
    title="Monthly Sales Trend"
)

col4.plotly_chart(fig_trend, use_container_width=True, key="trend_chart")

# Category Sales
category_sales = filtered_data.groupby("Category")["Sales"].sum().reset_index()

fig_category = px.pie(
    category_sales,
    values="Sales",
    names="Category",
    title="Sales by Category"
)

col5.plotly_chart(fig_category, use_container_width=True, key="category_chart")

# ----------- Top Products -----------

top_products = (
    filtered_data.groupby("Product Name")["Sales"]
    .sum()
    .sort_values(ascending=False)
    .head(10)
)

fig_products = px.bar(
    top_products,
    title="Top 10 Products"
)

st.plotly_chart(fig_products, use_container_width=True, key="products_chart")

# ----------- Forecast Section -----------

st.subheader("📈 Sales Forecast")

forecast_data = data.groupby(
    data["Order Date"].dt.to_period("M")
)["Sales"].sum().reset_index()

forecast_data["MonthIndex"] = np.arange(len(forecast_data))

X = forecast_data[["MonthIndex"]]
y = forecast_data["Sales"]

model = LinearRegression()
model.fit(X, y)

next_month_index = np.array([[len(forecast_data)]])
forecast_value = model.predict(next_month_index)[0]

st.success(f"Predicted Next Month Sales: {forecast_value:,.0f}")

# Forecast Visualization

forecast_data_plot = forecast_data.copy()
forecast_data_plot["Type"] = "Actual"

next_row = pd.DataFrame({
    "Order Date": ["Next Month"],
    "Sales": [forecast_value],
    "MonthIndex": [len(forecast_data)],
    "Type": ["Forecast"]
})

forecast_plot_data = pd.concat([forecast_data_plot, next_row])

fig_forecast = px.line(
    forecast_plot_data,
    x="MonthIndex",
    y="Sales",
    color="Type",
    title="Sales Forecast Trend"
)

st.plotly_chart(fig_forecast, use_container_width=True, key="forecast_chart")
