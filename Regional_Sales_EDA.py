# -*- coding: utf-8 -*-
"""
Created on Wed Sep 24 00:44:23 2025

@author: totim
"""

# -*- coding: utf-8 -*-
"""
Regional Sales Analysis - Lean Version with 6-Step EDA Framework
Includes official U.S. regions and channel-level profitability
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# -------------------------
# Step 1: Understanding the Problem
# -------------------------
# 1a: Dataset context: sales orders, customers, regions, products, budgets
# 1b: Key questions: regional performance, seasonal trends, top SKUs, channel profitability, historical growth levers

# -------------------------
# Step 2: Loading and Inspecting the Data
# -------------------------
all_sheets = pd.read_excel("Regional Sales Dataset.xlsx", sheet_name=None)
sales_orders = all_sheets["Sales Orders"]
customers = all_sheets["Customers"]
regions = all_sheets["Regions"]
state_regions = all_sheets["State Regions"].iloc[1:].reset_index(drop=True)
products = all_sheets["Products"]
budget_2017 = all_sheets["2017 Budgets"]

# -------------------------
# Step 3: Cleaning and Transforming the Data
# -------------------------
# Merge DataFrames
sales_full = (
    sales_orders
    .merge(customers, left_on="Customer Name Index", right_on="Customer Index", how="left")
    .merge(products, left_on="Product Description Index", right_on="Index", how="left")
    .merge(regions, left_on="Delivery Region Index", right_on="id", how="left")
    .merge(state_regions[['Column1','Column3']], left_on='state_code', right_on='Column1', how='left')  # Column3 = official region
    .merge(budget_2017, on="Product Name", how="left")
)

# Handle missing values
sales_full = sales_full.dropna(subset=["Line Total"])
sales_full["Order Quantity"].fillna(0, inplace=True)
sales_full["Customer Names"].fillna("Unknown", inplace=True)
sales_full["Product Name"].fillna("Unknown", inplace=True)
sales_full["Column3"].fillna("Unknown", inplace=True)  # official region

# Remove invalid rows and duplicates
sales_full = sales_full[(sales_full["Line Total"] >= 0) & (sales_full["Order Quantity"] >= 0)]
sales_full.drop_duplicates(inplace=True)

# Add derived columns
sales_full["Year"] = sales_full["OrderDate"].dt.year
sales_full["Month"] = sales_full["OrderDate"].dt.month
sales_full["Quarter"] = sales_full["OrderDate"].dt.to_period("Q")
sales_full["Profit"] = sales_full["Line Total"] - sales_full["Total Unit Cost"]

# -------------------------
# Step 4: Descriptive Statistics
# -------------------------
# 4a: Overall statistics
total_orders = sales_full.shape[0]
total_revenue = sales_full["Line Total"].sum()
total_profit = sales_full["Profit"].sum()
avg_order_value = sales_full["Line Total"].mean()
order_stats = sales_full["Line Total"].agg(["min", "max", "median"])

# 4b: Customer-level statistics
customer_sales = sales_full.groupby("Customer Names")["Line Total"].sum()
customer_profit = sales_full.groupby("Customer Names")["Profit"].sum()
top_customers = customer_sales.sort_values(ascending=False).head(5)
top_profit_customers = customer_profit.sort_values(ascending=False).head(5)

# 4c: Product-level statistics
product_sales = sales_full.groupby("Product Name")["Line Total"].sum()
product_profit = sales_full.groupby("Product Name")["Profit"].sum()
top_products = product_sales.sort_values(ascending=False).head(5)
top_profit_products = product_profit.sort_values(ascending=False).head(5)

# 4d: Regional statistics (official U.S. regions)
region_sales = sales_full.groupby("Column3")["Line Total"].sum()
region_profit = sales_full.groupby("Column3")["Profit"].sum()
best_region = region_sales.idxmax()
best_profit_region = region_profit.idxmax()
worst_region = region_sales.idxmin()
worst_profit_region = region_profit.idxmin()

# 4e: Time-based statistics
yearly_sales = sales_full.groupby("Year")["Line Total"].sum()
yearly_profit = sales_full.groupby("Year")["Profit"].sum()
monthly_sales = sales_full.groupby("Month")["Line Total"].sum()
monthly_profit = sales_full.groupby("Month")["Profit"].sum()
quarterly_sales = sales_full.groupby("Quarter")["Line Total"].sum()
quarterly_profit = sales_full.groupby("Quarter")["Profit"].sum()

# 4f: Channel-level revenue and profit
channel_sales = sales_full.groupby("Channel")["Line Total"].sum()
channel_profit = sales_full.groupby("Channel")["Profit"].sum()
top_channel_revenue = channel_sales.idxmax()
top_channel_profit = channel_profit.idxmax()

# 4g: Descriptive statistics of numeric distributions (mean, median, std, outliers).
print(sales_full[["Line Total","Profit","Order Quantity"]].describe())


# -------------------------
# Step 5: Visualizing Relationships Using Charts
# -------------------------
sns.set(style="whitegrid")

# 5a: Regional revenue and profit
plt.figure(figsize=(8,5))
sns.barplot(x=region_sales.index, y=region_sales.values, palette="Set2")
plt.title("Revenue by Region")
plt.ylabel("Revenue")
plt.xlabel("Region")
plt.show()

plt.figure(figsize=(8,5))
sns.barplot(x=region_profit.index, y=region_profit.values, palette="Set2")
plt.title("Profit by Region")
plt.ylabel("Profit")
plt.xlabel("Region")
plt.show()

# 5b: Top 5 customers by revenue
plt.figure(figsize=(8,5))
sns.barplot(x=top_customers.index, y=top_customers.values, palette="Set1")
plt.title("Top 5 Customers by Revenue")
plt.ylabel("Revenue")
plt.xticks(rotation=45)
plt.show()

# 5c: Top 5 products by revenue
plt.figure(figsize=(8,5))
sns.barplot(x=top_products.index, y=top_products.values, palette="Set3")
plt.title("Top 5 Products by Revenue")
plt.ylabel("Revenue")
plt.xticks(rotation=45)
plt.show()

# 5d: Dual-panel layout: Year vs Quarter
fig, axes = plt.subplots(1, 2, figsize=(14,6))

# Yearly bar
sns.barplot(x=yearly_sales.index, y=yearly_sales.values, palette="Blues_d", ax=axes[0])
axes[0].set_title("Yearly Revenue")
axes[0].set_ylabel("Revenue")
axes[0].set_xlabel("Year")

# Quarterly line
sns.lineplot(x=quarterly_sales.index.astype(str), y=quarterly_sales.values, marker="o", color="orange", ax=axes[1])
axes[1].set_title("Quarterly Revenue Trend")
axes[1].set_ylabel("Revenue")
axes[1].set_xlabel("Quarter")
axes[1].tick_params(axis="x", rotation=45)

plt.tight_layout()
plt.show()

# 5e: Quarterly profit trend
plt.figure(figsize=(10,5))
sns.lineplot(x=quarterly_profit.index.astype(str), y=quarterly_profit.values, marker="o", label="Quarterly Profit", color="green")
plt.title("Quarterly Profit Trend")
plt.ylabel("Profit")
plt.xlabel("Quarter")
plt.xticks(rotation=45)
plt.legend()
plt.show()

# 5f: Channel-level revenue and profit
plt.figure(figsize=(8,5))
sns.barplot(x=channel_sales.index, y=channel_sales.values, palette="Paired")
plt.title("Revenue by Sales Channel")
plt.ylabel("Revenue")
plt.xlabel("Channel")
plt.show()

plt.figure(figsize=(8,5))
sns.barplot(x=channel_profit.index, y=channel_profit.values, palette="Paired")
plt.title("Profit by Sales Channel")
plt.ylabel("Profit")
plt.xlabel("Channel")
plt.show()

# -------------------------
# Step 6: Communicating Insights
# -------------------------
print(f"Step 4a - Overall Stats:")
print(f"Total Orders: {total_orders}")
print(f"Total Revenue: ${total_revenue:,.2f}")
print(f"Total Profit: ${total_profit:,.2f}")
print(f"Average Order Value: ${avg_order_value:,.2f}")
print("Order Stats (min, max, median):", order_stats.to_dict())

print(f"\nStep 4b - Customer-Level Stats:")
print("Top 5 Customers by Revenue:\n", top_customers)
print("Top 5 Customers by Profit:\n", top_profit_customers)

print(f"\nStep 4c - Product-Level Stats:")
print("Top 5 Products by Revenue:\n", top_products)
print("Top 5 Products by Profit:\n", top_profit_products)

print(f"\nStep 4d - Regional Stats:")
print("Best Region by Revenue:", best_region)
print("Best Region by Profit:", best_profit_region)
print("Worst Region by Revenue:", worst_region)
print("Worst Region by Profit:", worst_profit_region)

print(f"\nStep 4e - Time-Based Stats:")
print("Yearly Sales:\n", yearly_sales)
print("Yearly Profit:\n", yearly_profit)
print("Monthly Sales:\n", monthly_sales)
print("Monthly Profit:\n", monthly_profit)
print("Quarterly Sales:\n", quarterly_sales)
print("Quarterly Profit:\n", quarterly_profit)

print(f"\nStep 4f - Channel-Level Stats:")
print("Revenue by Channel:\n", channel_sales)
print("Profit by Channel:\n", channel_profit)
