
import streamlit as st
import pandas as pd
import joblib
import os

# -----------------------------------------
# PAGE CONFIGURATION
# -----------------------------------------

st.set_page_config(
    page_title="Sales Forecasting Dashboard",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Sales Forecasting Dashboard")
st.write("Sales Analysis and Future Sales Prediction")

# -----------------------------------------
# LOAD DATA AND MODEL
# -----------------------------------------

st.sidebar.title("Sales Dashboard")

required_files = [
    "output/cleaned_sales.csv",
    "output/daily_sales.csv",
    "output/monthly_sales.csv",
    "models/sales_model.pkl"
]

missing_files = [f for f in required_files if not os.path.exists(f)]

if missing_files:
    st.error("Required files are missing:")
    for file in missing_files:
        st.write(file)
    st.stop()

try:
    data = pd.read_csv("output/cleaned_sales.csv")
    daily = pd.read_csv("output/daily_sales.csv")
    monthly = pd.read_csv("output/monthly_sales.csv")

    saved = joblib.load("models/sales_model.pkl")

    model = saved["model"]
    features = saved["features"]

except Exception as e:
    st.error(f"Error loading files: {e}")
    st.stop()

# Clean column names
data.columns = data.columns.str.strip()
daily.columns = daily.columns.str.strip()
monthly.columns = monthly.columns.str.strip()

# -----------------------------------------
# DATA PREPARATION
# -----------------------------------------

# Convert daily date column
if "Date" not in daily.columns or "Sales" not in daily.columns:
    st.error("daily_sales.csv must contain Date and Sales columns.")
    st.stop()

daily["Date"] = pd.to_datetime(daily["Date"], errors="coerce")
daily["Sales"] = pd.to_numeric(daily["Sales"], errors="coerce")

daily = daily.dropna(subset=["Date", "Sales"])
daily = daily.sort_values("Date").reset_index(drop=True)

# Convert monthly data
if "Month" not in monthly.columns or "Sales" not in monthly.columns:
    st.error("monthly_sales.csv must contain Month and Sales columns.")
    st.stop()

monthly["Sales"] = pd.to_numeric(monthly["Sales"], errors="coerce")
monthly = monthly.dropna(subset=["Sales"])

# -----------------------------------------
# BUSINESS OVERVIEW
# -----------------------------------------

st.subheader("📈 Business Overview")

if "Sales" not in data.columns:
    st.error("Sales column is missing from cleaned_sales.csv.")
    st.stop()

data["Sales"] = pd.to_numeric(data["Sales"], errors="coerce")
data = data.dropna(subset=["Sales"])

total_revenue = data["Sales"].sum()

total_orders = len(data)

total_quantity = (
    data["Quantity"].sum()
    if "Quantity" in data.columns
    else None
)

total_profit = (
    data["Profit"].sum()
    if "Profit" in data.columns
    else None
)

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("Total Revenue", f"${total_revenue:,.2f}")

with col2:
    st.metric("Total Orders", f"{total_orders:,}")

with col3:
    st.metric(
        "Total Quantity",
        f"{total_quantity:,.0f}" if total_quantity is not None else "N/A"
    )

with col4:
    st.metric(
        "Total Profit",
        f"${total_profit:,.2f}" if total_profit is not None else "N/A"
    )

st.divider()

# -----------------------------------------
# SALES DATASET
# -----------------------------------------

st.subheader("📋 Sales Dataset")

st.dataframe(
    data.head(20),
    use_container_width=True
)

# -----------------------------------------
# MONTHLY SALES
# -----------------------------------------

st.subheader("📅 Monthly Sales Analysis")

st.line_chart(
    monthly.set_index("Month")["Sales"]
)

# -----------------------------------------
# CATEGORY-WISE SALES
# -----------------------------------------

if "Category" in data.columns:

    st.subheader("🛍️ Category-wise Sales")

    category_sales = data.groupby("Category")["Sales"].sum()

    st.bar_chart(category_sales)

else:
    st.info("Category column is not available.")

# -----------------------------------------
# REGION-WISE SALES
# -----------------------------------------

if "Region" in data.columns:

    st.subheader("🌍 Region-wise Sales")

    region_sales = data.groupby("Region")["Sales"].sum()

    st.bar_chart(region_sales)

else:
    st.info("Region column is not available.")

# -----------------------------------------
# GENERATED GRAPHS
# -----------------------------------------

st.divider()

st.subheader("📊 Sales Visualizations")

graph_files = [
    ("Daily Sales", "graphs/daily_sales.png"),
    ("Monthly Sales", "graphs/monthly_sales.png"),
    ("Category Sales", "graphs/category_sales.png"),
    ("Region Sales", "graphs/region_sales.png"),
    ("Sales Trend", "graphs/sales_trend.png")
]

for title, path in graph_files:

    if os.path.exists(path):

        st.write(title)

        st.image(
            path,
            use_container_width=True
        )

# -----------------------------------------
# FUTURE SALES FORECAST
# -----------------------------------------

st.divider()

st.subheader("🔮 Next 30 Days Sales Forecast")

forecast_path = "output/next_30_days_forecast.csv"

if os.path.exists(forecast_path):

    forecast = pd.read_csv(forecast_path)

    if not forecast.empty:

        forecast["Date"] = pd.to_datetime(
            forecast["Date"],
            errors="coerce"
        )

        forecast["Predicted_Sales"] = pd.to_numeric(
            forecast["Predicted_Sales"],
            errors="coerce"
        )

        forecast = forecast.dropna()

        st.line_chart(
            forecast.set_index("Date")["Predicted_Sales"]
        )

        st.metric(
            "Total Predicted Sales (30 Days)",
            f"${forecast['Predicted_Sales'].sum():,.2f}"
        )

        st.dataframe(
            forecast,
            use_container_width=True
        )

        st.download_button(
            "⬇️ Download Forecast CSV",
            forecast.to_csv(index=False),
            file_name="next_30_days_forecast.csv",
            mime="text/csv"
        )

    else:
        st.info("Forecast file is empty.")

else:
    st.info("No forecast available yet. Generate a new forecast below.")

# -----------------------------------------
# GENERATE NEW FORECAST
# -----------------------------------------

st.divider()

st.subheader("🔮 Generate New Sales Forecast")

if st.button("Generate Forecast", type="primary"):

    history = daily["Sales"].astype(float).tolist()

    last_date = daily["Date"].max()

    if len(history) < 28:

        st.error("At least 28 days of sales history are required.")

    else:

        results = []

        for i in range(1, 31):

            future_date = last_date + pd.Timedelta(days=i)

            row = {
                "day": future_date.day,
                "month": future_date.month,
                "dayofweek": future_date.dayofweek,
                "dayofyear": future_date.dayofyear,
                "year": future_date.year,

                "lag_1": history[-1],
                "lag_7": history[-7],
                "lag_14": history[-14],
                "lag_28": history[-28],

                "rolling_mean_7": sum(history[-7:]) / 7,
                "rolling_mean_28": sum(history[-28:]) / 28
            }

            input_data = pd.DataFrame([row])[features]

            prediction = model.predict(input_data)[0]

            prediction = max(0, prediction)

            results.append({
                "Date": future_date,
                "Predicted_Sales": round(prediction, 2)
            })

            history.append(prediction)

        result_df = pd.DataFrame(results)

        st.success("Forecast generated successfully!")

        st.subheader("New 30 Days Forecast")

        st.dataframe(
            result_df,
            use_container_width=True
        )

        st.subheader("Predicted Sales Chart")

        st.line_chart(
            result_df.set_index("Date")["Predicted_Sales"]
        )

        st.metric(
            "Total Predicted Sales",
            f"${result_df['Predicted_Sales'].sum():,.2f}"
        )

        st.download_button(
            "⬇️ Download New Forecast CSV",
            result_df.to_csv(index=False),
            file_name="sales_forecast.csv",
            mime="text/csv"
        )

        # Save new forecast
        result_df.to_csv(
            "output/next_30_days_forecast.csv",
            index=False
        )

# -----------------------------------------
# FOOTER
# -----------------------------------------

st.divider()

st.caption(
    "Sales Forecasting Project | Python | Pandas | "
    "Scikit-learn | Streamlit"
)

st.caption(
    "Forecasts are estimates based on historical data, "
    "not guaranteed future sales."
)
