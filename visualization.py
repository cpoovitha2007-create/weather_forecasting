
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

print("SALES DATA VISUALIZATION")

# Create graphs folder
os.makedirs("graphs", exist_ok=True)

# Set colorful chart theme
sns.set_theme(style="whitegrid", palette="bright")

plt.rcParams["figure.facecolor"] = "#F8F9FC"
plt.rcParams["axes.facecolor"] = "#FFFFFF"
plt.rcParams["axes.titleweight"] = "bold"
plt.rcParams["axes.titlesize"] = 16
plt.rcParams["font.size"] = 11

# Load datasets
daily = pd.read_csv("output/daily_sales.csv")
monthly = pd.read_csv("output/monthly_sales.csv")
category = pd.read_csv("output/category_sales.csv")
region = pd.read_csv("output/region_sales.csv")

# Convert Date column
daily["Date"] = pd.to_datetime(daily["Date"])

# Sort daily sales by date
daily = daily.sort_values("Date")
print("\nCreating 5 colorful sales graphs...")

# --------------------------------
# 1. DAILY SALES GRAPH
# --------------------------------

plt.figure(figsize=(13, 6))

plt.plot(
    daily["Date"],
    daily["Sales"],
    color="#7B2FF7",
    linewidth=2.5,
    marker="o",
    markersize=4
)

plt.fill_between(
    daily["Date"],
    daily["Sales"],
    color="#B388FF",
    alpha=0.20
)

plt.title("Daily Sales Performance", pad=15)
plt.xlabel("Date")
plt.ylabel("Sales Revenue")
plt.xticks(rotation=45)
plt.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("graphs/daily_sales.png", dpi=300)
plt.close()


# --------------------------------
# 2. MONTHLY SALES GRAPH
# --------------------------------

plt.figure(figsize=(12, 6))

plt.bar(
    monthly["Month"],
    monthly["Sales"],
    color=sns.color_palette("mako", len(monthly)),
    edgecolor="white",
    linewidth=1
)

plt.title("Monthly Sales Analysis", pad=15)
plt.xlabel("Month")
plt.ylabel("Total Sales")
plt.xticks(rotation=45)

plt.tight_layout()
plt.savefig("graphs/monthly_sales.png", dpi=300)
plt.close()


# --------------------------------
# 3. CATEGORY-WISE SALES GRAPH
# --------------------------------

plt.figure(figsize=(10, 6))

sns.barplot(
    data=category,
    x="Category",
    y="Sales",
    hue="Category",
    palette="Set2",
    legend=False
)

plt.title("Category-wise Sales Performance", pad=15)
plt.xlabel("Product Category")
plt.ylabel("Total Sales")

plt.tight_layout()
plt.savefig("graphs/category_sales.png", dpi=300)
plt.close()


# --------------------------------
# 4. REGION-WISE SALES GRAPH
# --------------------------------

plt.figure(figsize=(10, 6))

sns.barplot(
    data=region,
    x="Region",
    y="Sales",
    hue="Region",
    palette="husl",
    legend=False
)

plt.title("Region-wise Sales Performance", pad=15)
plt.xlabel("Region")
plt.ylabel("Total Sales")

plt.tight_layout()
plt.savefig("graphs/region_sales.png", dpi=300)
plt.close()


# --------------------------------
# 5. SALES TREND GRAPH
# --------------------------------

daily["Sales Trend"] = daily["Sales"].rolling(
    window=30,
    min_periods=1
).mean()

plt.figure(figsize=(13, 6))

plt.plot(
    daily["Date"],
    daily["Sales"],
    color="#BDBDBD",
    alpha=0.6,
    label="Daily Sales"
)

plt.plot(
    daily["Date"],
    daily["Sales Trend"],
    color="#FF4081",
    linewidth=3,
    label="30-Day Moving Average"
)

plt.title("30-Day Sales Trend Analysis", pad=15)
plt.xlabel("Date")
plt.ylabel("Sales Revenue")
plt.legend()
plt.xticks(rotation=45)
plt.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("graphs/sales_trend.png", dpi=300)
plt.close()


# --------------------------------
# FINAL MESSAGE
# --------------------------------

print("\nALL GRAPHS CREATED SUCCESSFULLY!")

print("\nGenerated Graphs:")
print("1. Daily Sales Graph")
print("2. Monthly Sales Graph")
print("3. Category-wise Sales Graph")
print("4. Region-wise Sales Graph")
print("5. Sales Trend Graph")

print("\nCheck the graphs folder!")
