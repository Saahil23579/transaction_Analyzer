
"""
Project: Personal Bank Transaction Analyzer
Goal: Load, clean, analyze, and summarize a bank statement
dataset to uncover spending patterns, detect anomalies, and generate a monthly financial report.

"""
from pandas import DataFrame
from datetime import datetime
"""
╔══════════════════════════════════════════════════════════════╗
║       🏦Personal Bank Transaction Analyzer                   ║ 
║                  End-to-End Pandas Project                   ║
╚══════════════════════════════════════════════════════════════╝

Phases:
  1. Load Dataset
  2. Data Cleaning
  3. Feature Engineering
  4. GroupBy Analysis
  5. Merging (Budget vs Actual)
  6. Anomaly Detection
  7. Time Series Resampling
  8. Export Report to Excel
"""


import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)

# ── 1. LOAD DATA ─────────────────────────────────────────
print("\n[1/7] Loading & inspecting data ...")
df: DataFrame = pd.read_csv("transactions.csv")

print(f"  Shape       : {df.shape}")
print(f"  Missing vals: {df.isnull().sum().sum()}")
print(df.head(10).to_string())

# ─────────────────────────────────────────────
# PHASE 2: DATA CLEANING
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("🧹 PHASE 2: Data Cleaning")
print("=" * 60)

print(f"\n🔍 Missing values before cleaning:\n{df.isnull().sum()}")
print(f"\n🔍 Shape before: {df.shape}")


# Fix mixed date formats
def parse_date(d):
        for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%d-%m-%Y"):
            try:
                return datetime.strptime(str(d), fmt)
            except ValueError:
                continue
        return pd.NaT

df["date"] = pd.to_datetime(df["date"], errors="coerce", dayfirst=True)

# Fill missing values
df["description"].fillna("Unknown")
df["category"].fillna("Uncategorized")
df.dropna(subset=["amount"], inplace=True)

# Remove duplicates
df.drop_duplicates(subset=["description", "amount", "date"], inplace=True)

# Standardize strings
df["category"] = df["category"].str.strip().str.title()
df["type"] = df["type"].str.strip().str.lower()

# Reset index
df.reset_index(drop=True, inplace=True)

print(f"\n✅ Missing values after cleaning:\n{df.isnull().sum()}")
print(f"✅ Shape after: {df.shape}")

# ─────────────────────────────────────────────
# PHASE 3: FEATURE ENGINEERING
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("⚙️  PHASE 3: Feature Engineering")
print("=" * 60)

df["month"] = df["date"].dt.month
df["month_name"] = df["date"].dt.strftime("%B")
df["day_of_week"] = df["date"].dt.day_name()
df["week_number"] = df["date"].dt.isocalendar().week.astype("Int64")
df["quarter"] = df["date"].dt.quarter
df["is_weekend"] = df["day_of_week"].isin(["Saturday", "Sunday"])
df["is_large_txn"] = df["amount"] > 10000

print("✅ New columns added: month, month_name, day_of_week, week_number, quarter, is_weekend, is_large_txn")
print(df[["date", "amount", "month_name", "day_of_week", "is_large_txn"]].head(5).to_string())

# ─────────────────────────────────────────────
# PHASE 4: GROUPBY ANALYSIS
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("📊 PHASE 4: GroupBy Analysis")
print("=" * 60)

df["type"] = df["type"].str.strip().str.lower()
debits = df[df["type"] == "debit"]
credits = df[df["type"] == "credit"]

# 4a. Monthly income vs spend
monthly = df.groupby(["month_name", "month", "type"])["amount"].sum().unstack(fill_value=0).reset_index()
monthly.columns.name = None

monthly = monthly.rename(columns={"credit": "income", "debit": "spend"})
# 👇 ADD THIS — safety guard
if "income" not in monthly.columns:
    monthly["income"] = 0
if "spend" not in monthly.columns:
    monthly["spend"] = 0
monthly = monthly.sort_values("month")
monthly["net_savings"] = monthly.get("income", 0) - monthly.get("spend", 0)
print("\n📅 Monthly Income vs Spend:")
print(monthly[["month_name", "income", "spend", "net_savings"]].to_string(index=False))

# 4b. Top spending categories
top_categories = debits.groupby("category")["amount"].sum().sort_values(ascending=False).head(5)
print("\n🏆 Top 5 Spending Categories:")
print(top_categories.to_string())

# 4c. Spending by day of week
dow_spend = debits.groupby("day_of_week")["amount"].sum().reindex(
    ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"])
print("\n📆 Spend by Day of Week:")
print(dow_spend.to_string())

# 4d. Weekend vs Weekday
print("\n🏖️  Weekend vs Weekday Spend:")
print(debits.groupby("is_weekend")["amount"].agg(["sum", "mean", "count"]).rename(
    index={False: "Weekday", True: "Weekend"}).to_string())

# PHASE 5: MERGING (BUDGET VS ACTUAL)
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("🔗 PHASE 5: Merging — Budget vs Actual")
print("=" * 60)

budget_data = {
    "category": ["Food & Dining", "Shopping", "Transport", "Utilities",
                 "Entertainment", "Healthcare", "Education", "Rent"],
    "monthly_budget": [8000, 5000, 3000, 4000, 2000, 3000, 5000, 15000]
}
budget_df = pd.DataFrame(budget_data)

actual_monthly = debits.groupby("category")["amount"].sum().div(12).round(2).reset_index()
actual_monthly.columns = ["category", "avg_monthly_spend"]

merged = pd.merge(budget_df, actual_monthly, on="category", how="left")
merged["variance"] = merged["monthly_budget"] - merged["avg_monthly_spend"]
merged["status"] = merged["variance"].apply(lambda x: "✅ Under Budget" if x >= 0 else "🚨 Over Budget")
merged = merged.sort_values("variance")

print("\n💰 Budget vs Actual (avg monthly):")
print(merged.to_string(index=False))

# PHASE 6: ANOMALY DETECTION
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("🚨 PHASE 6: Anomaly Detection")
print("=" * 60)

# Statistical outliers (amount > mean + 2*std)
mean_amt = debits["amount"].mean()
std_amt = debits["amount"].std()
threshold = mean_amt + 2 * std_amt

outliers = debits[debits["amount"] > threshold][["date", "description", "category", "amount"]]
print(f"\n📌 Mean: ₹{mean_amt:,.2f} | Std: ₹{std_amt:,.2f} | Threshold: ₹{threshold:,.2f}")
print(f"⚠️  {len(outliers)} outlier transactions found:")
print(outliers.sort_values("amount", ascending=False).head(10).to_string(index=False))

# ─────────────────────────────────────────────
# PHASE 7: TIME SERIES
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("📈 PHASE 7: Time Series Analysis")
print("=" * 60)

ts = debits.set_index("date").sort_index()

# Weekly spend
weekly = ts["amount"].resample("W").sum()
print("\n📅 Weekly Spend (last 8 weeks):")
print(weekly.tail(8).to_string())

# Monthly spend
monthly_ts = ts["amount"].resample("ME").sum()
print("\n📅 Monthly Spend:")
print(monthly_ts.to_string())

# 4-week rolling average
rolling_avg = weekly.rolling(window=4).mean()
print("\n📉 4-Week Rolling Avg Spend (last 8 weeks):")
print(rolling_avg.tail(8).round(2).to_string())

# ─────────────────────────────────────────────
# PHASE 8: EXPORT REPORT TO EXCEL
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("📤 PHASE 8: Exporting Report to Excel")
print("=" * 60)

output_path = "C:/Users/saahi/PycharmProjects/PythonProject/bank_report.xlsx"

with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
    df.to_excel(writer, sheet_name="Clean Transactions", index=False)
    monthly.to_excel(writer, sheet_name="Monthly Summary", index=False)
    top_categories.reset_index().to_excel(writer, sheet_name="Top Categories", index=False)
    merged.to_excel(writer, sheet_name="Budget vs Actual", index=False)
    outliers.to_excel(writer, sheet_name="Anomalies", index=False)
    monthly_ts.reset_index().rename(columns={"amount": "total_spend"}).to_excel(
    writer, sheet_name="Monthly Time Series", index=False)

print(f"✅ Excel report saved to: {output_path}")

print("\n" + "=" * 60)
print("🎉 PROJECT COMPLETE! All 8 Phases Done Successfully.")
print("=" * 60)
print("""


  Summary of abvoe programme:
  ┌─────────────────────────────────────────────┐
  │ Phase 1 → pd.DataFrame, to_csv             │
  │ Phase 2 → dropna, fillna, drop_duplicates  │
  │ Phase 3 → dt accessor, feature creation    │
  │ Phase 4 → groupby, agg, unstack, sort      │
  │ Phase 5 → pd.merge (left join)             │
  │ Phase 6 → Boolean filtering, std/mean      │
  │ Phase 7 → resample, rolling, set_index     │
  │ Phase 8 → ExcelWriter, multiple sheets     │
  └─────────────────────────────────────────────┘
""")