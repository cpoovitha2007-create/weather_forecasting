import pandas as pd
import os

print("SALES DATA CLEANING")

# Read sales dataset
data = pd.read_csv("dataset/sales_data.csv")

# Create output folder
os.makedirs("output", exist_ok=True)

print("\nBEFORE CLEANING")
print("Records:", len(data))

print("\nMissing Values:")
print(data.isnull().sum())

# Remove duplicate rows
data = data.drop_duplicates()

# Convert Date into date format
data["Date"] = pd.to_datetime(
    data["Date"],
    errors="coerce"
)

# Convert Quantity into numeric format
data["Quantity"] = pd.to_numeric(
    data["Quantity"],
    errors="coerce"
)

# Convert Unit_Price into numeric format
data["Unit_Price"] = pd.to_numeric(
    data["Unit_Price"],
    errors="coerce"
)

# Calculate Sales
data["Sales"] = data["Quantity"] * data["Unit_Price"]

# Remove invalid dates and missing sales
data = data.dropna(
    subset=["Date", "Sales"]
)

# Save cleaned dataset
data.to_csv(
    "output/cleaned_sales.csv",
    index=False
)

print("\nAFTER CLEANING")
print("Records:", len(data))

print("\nMissing Values:")
print(data.isnull().sum())

print("\nCleaned dataset saved successfully!")
print("Location: output/cleaned_sales.csv")
