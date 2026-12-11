
import pandas as pd
import numpy as np
import joblib
import os

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

print("===================================")
print("       SALES MODEL TRAINING")
print("===================================")

# Step 1: Load daily sales data
data = pd.read_csv("output/daily_sales.csv")

# Step 2: Convert Order Date into datetime format
data["Order Date"] = pd.to_datetime(data["Order Date"])

# Sort data according to date
data = data.sort_values("Order Date").reset_index(drop=True)

# Step 3: Create date features
data["day"] = data["Order Date"].dt.day
data["month"] = data["Order Date"].dt.month
data["dayofweek"] = data["Order Date"].dt.dayofweek
data["dayofyear"] = data["Order Date"].dt.dayofyear
data["year"] = data["Order Date"].dt.year

# Step 4: Create previous sales features
data["lag_1"] = data["Sales"].shift(1)
data["lag_7"] = data["Sales"].shift(7)
data["lag_14"] = data["Sales"].shift(14)
data["lag_28"] = data["Sales"].shift(28)

# Step 5: Calculate rolling average sales
data["rolling_mean_7"] = (
    data["Sales"].shift(1).rolling(window=7).mean()
)

data["rolling_mean_28"] = (
    data["Sales"].shift(1).rolling(window=28).mean()
)

# Step 6: Select input features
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

# Step 7: Remove missing values
data = data.dropna().reset_index(drop=True)

if len(data) < 2:
    raise ValueError(
        "Not enough daily sales records. "
        "At least 30 days of sales data is recommended."
    )

# Step 8: Separate input and output
X = data[features]
y = data["Sales"]

# Step 9: Split data chronologically (80% training, 20% testing)
split_index = int(len(data) * 0.80)

if split_index == 0 or split_index == len(data):
    raise ValueError("Not enough records for training and testing.")

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

print("\nTraining Records:", len(X_train))
print("Testing Records:", len(X_test))

# Step 10: Create Random Forest Regressor model
model = RandomForestRegressor(
    n_estimators=200,
    random_state=42,
    n_jobs=-1
)

# Step 11: Train the model
print("\nTraining Model...")

model.fit(X_train, y_train)

print("Model Training Completed!")

# Step 12: Predict sales
predictions = model.predict(X_test)

# Step 13: Evaluate the model
mae = mean_absolute_error(y_test, predictions)

rmse = np.sqrt(mean_squared_error(y_test, predictions))

r2 = r2_score(y_test, predictions)

print("\n===================================")
print("         MODEL EVALUATION")
print("===================================")

print("MAE:", round(mae, 2))
print("RMSE:", round(rmse, 2))
print("R2 Score:", round(r2, 3))

# Step 14: Create models folder
os.makedirs("models", exist_ok=True)

# Step 15: Save trained model and feature names
joblib.dump(
    {
        "model": model,
        "features": features
    },
    "models/sales_model.pkl"
)

print("\n===================================")
print("MODEL SAVED SUCCESSFULLY!")
print("Location: models/sales_model.pkl")
print("===================================")
 