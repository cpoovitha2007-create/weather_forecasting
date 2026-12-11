
import pandas as pd
import joblib
import os

print("FUTURE SALES PREDICTION")

# 1. Load trained model
saved = joblib.load("models/sales_model.pkl")

model = saved["model"]
features = saved["features"]

# 2. Load daily sales history
data = pd.read_csv("output/daily_sales.csv")

# 3. Clean column names
data.columns = data.columns.str.strip()

# 4. Check required columns
if "Date" not in data.columns or "Sales" not in data.columns:
    raise ValueError("Dataset must contain Date and Sales columns.")

# 5. Convert columns
data["Date"] = pd.to_datetime(data["Date"], errors="coerce")
data["Sales"] = pd.to_numeric(data["Sales"], errors="coerce")

data = data.dropna(subset=["Date", "Sales"])

# 6. Sort sales history
data = data.sort_values("Date").reset_index(drop=True)

sales_history = data["Sales"].astype(float).tolist()

last_date = data["Date"].max()

# Check historical records
if len(sales_history) < 28:
    raise ValueError("At least 28 days of sales history are required.")

forecast_results = []

# 7. Predict next 30 days
for i in range(1, 31):

    future_date = last_date + pd.Timedelta(days=i)

    row = {
        "day": future_date.day,
        "month": future_date.month,
        "dayofweek": future_date.dayofweek,
        "dayofyear": future_date.dayofyear,
        "year": future_date.year,

        "lag_1": sales_history[-1],
        "lag_7": sales_history[-7],
        "lag_14": sales_history[-14],
        "lag_28": sales_history[-28],

        "rolling_mean_7": sum(sales_history[-7:]) / 7,
        "rolling_mean_28": sum(sales_history[-28:]) / 28
    }

    # Arrange input features
    input_data = pd.DataFrame([row])[features]

    # Predict sales
    prediction = model.predict(input_data)[0]

    prediction = max(0, prediction)

    # Store prediction
    forecast_results.append({
        "Date": future_date,
        "Predicted_Sales": round(prediction, 2)
    })

    # Add prediction to history
    sales_history.append(prediction)

# 8. Create forecast dataframe
forecast = pd.DataFrame(forecast_results)

# 9. Save forecast
os.makedirs("output", exist_ok=True)

forecast.to_csv(
    "output/next_30_days_forecast.csv",
    index=False
)

# 10. Display results
print("\nNEXT 30 DAYS SALES FORECAST")

print(forecast.to_string(index=False))

print("\nTotal Predicted Sales:")

print(round(forecast["Predicted_Sales"].sum(), 2))

print("\nFORECAST COMPLETED!")

print("Saved: output/next_30_days_forecast.csv")
