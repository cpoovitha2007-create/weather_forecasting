
import pandas as pd
import numpy as np
import joblib
import os

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

print("SALES MODEL TRAINING")

# 1. Load daily sales dataset
data = pd.read_csv("output/daily_sales.csv")

# 2. Clean column names
data.columns = data.columns.str.strip()

print("Available Columns:", data.columns.tolist())

# 3. Check required columns
if "Date" not in data.columns or "Sales" not in data.columns:
    raise ValueError("Dataset must contain 'Date' and 'Sales' columns.")

# 4. Convert columns
data["Date"] = pd.to_datetime(data["Date"], errors="coerce")
data["Sales"] = pd.to_numeric(data["Sales"], errors="coerce")

data = data.dropna(subset=["Date", "Sales"])

# 5. Sort data by date
data = data.sort_values("Date").reset_index(drop=True)

# 6. Create date features
data["day"] = data["Date"].dt.day
data["month"] = data["Date"].dt.month
data["dayofweek"] = data["Date"].dt.dayofweek
data["dayofyear"] = data["Date"].dt.dayofyear
data["year"] = data["Date"].dt.year

# 7. Create previous sales features
data["lag_1"] = data["Sales"].shift(1)
data["lag_7"] = data["Sales"].shift(7)
data["lag_14"] = data["Sales"].shift(14)
data["lag_28"] = data["Sales"].shift(28)

# 8. Create rolling averages
data["rolling_mean_7"] = data["Sales"].shift(1).rolling(7).mean()
data["rolling_mean_28"] = data["Sales"].shift(1).rolling(28).mean()

# 9. Select features
features = [
    "day",
    "month",
    "dayofweek",
    "dayofyear",
    "year",
    "lag_1",
    "lag_7",
    "lag_14",
    "lag_28",
    "rolling_mean_7",
    "rolling_mean_28"
]

# 10. Remove missing values
data = data.dropna().reset_index(drop=True)

if len(data) < 2:
    raise ValueError(
        "Not enough daily sales records. "
        "At least 30 daily records are needed."
    )

X = data[features]
y = data["Sales"]

# 11. Split data chronologically (80% training, 20% testing)
split_index = int(len(data) * 0.80)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

print("Training Records:", len(X_train))
print("Testing Records:", len(X_test))

# 12. Create Random Forest model
model = RandomForestRegressor(
    n_estimators=200,
    random_state=42,
    n_jobs=-1
)

# 13. Train model
print("\nTraining Model...")

model.fit(X_train, y_train)

# 14. Make predictions
predictions = model.predict(X_test)

# 15. Evaluate model
mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
r2 = r2_score(y_test, predictions)

print("\nMODEL EVALUATION")
print("MAE:", round(mae, 2))
print("RMSE:", round(rmse, 2))
print("R2 Score:", round(r2, 3))

# 16. Save trained model
os.makedirs("models", exist_ok=True)

joblib.dump(
    {
        "model": model,
        "features": features
    },
    "models/sales_model.pkl"
)

print("\nMODEL SAVED SUCCESSFULLY!")
print("Location: models/sales_model.pkl")

print("\nSALES MODEL TRAINING COMPLETED!")
