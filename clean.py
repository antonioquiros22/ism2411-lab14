"""
ISM 2411 - Lab 14: Cleaning messy sales data with pandas
Name: Antonio Quiros

SELF-ASSESSMENT

1. Which cleaning decision (drop, fill, or flag) feels most ambiguous?
   Filling feels the most ambiguous. Replacing a missing number with the
   column mean keeps the row, but it invents a value that nobody actually
   recorded, and it can quietly distort averages and totals. Before filling
   real data I would want to know WHY the value is missing (a system error,
   a customer who declined to answer, or a real zero?), how many values are
   missing, and whether the missing rows differ from the rest. If a lot is
   missing, or the column is important, I would flag the rows or ask the
   data owner instead of filling.

2. Do my comments explain why, not just what?
   Yes. I wrote each comment to give the reason for the decision (for
   example, why identifiers are dropped but prices are filled, and why
   returns are kept while the 9,999 placeholders are removed) so someone
   who has never seen the dataset can follow the logic.

3. What was the most important thing I noticed after describe()?
   I did not expect a few extreme or invalid values to matter so much.
   The 9,999 quantity placeholders pulled the mean and the max far away
   from typical orders, and the negative revenue values showed that the
   data includes returns, not only sales. Without describe() I would have
   treated every row as a normal order.
"""

import os
import pandas as pd

# Make sure relative paths like 'data/messy_sales.csv' work no matter
# where the script is launched from.
os.chdir(os.path.dirname(os.path.abspath(__file__)))

# ---------------------------------------------------------------
# EXERCISE 1: Inspect
# ---------------------------------------------------------------
print("=" * 60)
print("EXERCISE 1: Inspect")
print("=" * 60)

df = pd.read_csv('data/messy_sales.csv')

df.info()
print()
print("Missing values per column:")
print(df.isnull().sum())
print()
print("Missing values per column (%):")
print((df.isnull().mean() * 100).round(1))

"""
DATA QUALITY ISSUES OBSERVED (Exercise 1):
1. unit_price is dtype object (text) instead of float, because values are
   stored with "$" signs and thousands commas (e.g. "$1,299.00"), and some
   returns are written like "-$45.00".
2. order_date is dtype object instead of datetime, and it mixes formats
   (e.g. 03/14/2025) and junk values such as "TBD", so it cannot be used
   for date math until it is converted.
3. Several columns have non-null counts below the total row count, meaning
   missing values (see the isnull().sum() output above for the exact
   counts and percentages per column), including identifier columns like
   order_id and order_date.
4. The column names have inconsistent capitalization and spaces, which
   makes them awkward to reference in code.
"""

# ---------------------------------------------------------------
# EXERCISE 2: Standardize column names
# ---------------------------------------------------------------
print("\n" + "=" * 60)
print("EXERCISE 2: Standardize column names")
print("=" * 60)

df.columns = df.columns.str.strip().str.lower().str.replace(' ', '_')
print(df.columns.tolist())

# ---------------------------------------------------------------
# EXERCISE 3: Handle missing values
# ---------------------------------------------------------------
print("\n" + "=" * 60)
print("EXERCISE 3: Handle missing values")
print("=" * 60)

print("Shape before:", df.shape)

# DROP: a row with no order_id or no order_date cannot be tied to a real
# order or a point in time, and there is no sensible way to guess an
# identifier or a date, so these rows are removed.
df = df.dropna(subset=['order_id', 'order_date'])

print("Shape after:", df.shape)

# FILL: for numeric measurement columns with only a few gaps, the column
# mean keeps the row without shifting the column average. Identifier
# columns are excluded because an "average customer_id" is meaningless.
id_cols = ['order_id', 'customer_id']
numeric_cols = [c for c in df.select_dtypes(include='number').columns
                if c not in id_cols]
for col in numeric_cols:
    df[col] = df[col].fillna(df[col].mean())

print("\nMissing values after cleaning:")
print(df.isnull().sum())

# ---------------------------------------------------------------
# EXERCISE 4: Fix types
# ---------------------------------------------------------------
print("\n" + "=" * 60)
print("EXERCISE 4: Fix types")
print("=" * 60)

# errors="coerce" turns anything that cannot be parsed ("TBD", or dates in
# a format pandas did not guess) into NaT instead of crashing.
df['order_date'] = pd.to_datetime(df['order_date'], errors='coerce')
print("Dates that became NaT:", df['order_date'].isna().sum())

# Strip "$" and "," so text like "$1,299.00" or "-$45.00" becomes a number.
df['unit_price'] = (
    df['unit_price']
    .astype(str)
    .str.replace('$', '', regex=False)
    .str.replace(',', '', regex=False)
    .astype(float)
)

# Any prices that were missing in the text column still need a value, so
# apply the same mean-fill rule as Exercise 3 now that they are numbers.
df['unit_price'] = df['unit_price'].fillna(df['unit_price'].mean())

# astype(int) fails on missing values, so make sure quantity is numeric and
# has no gaps first (rounded mean, since quantities are whole numbers).
df['quantity_sold'] = pd.to_numeric(df['quantity_sold'], errors='coerce')
df['quantity_sold'] = df['quantity_sold'].fillna(round(df['quantity_sold'].mean()))
df['quantity_sold'] = df['quantity_sold'].astype(int)

# Lab 15 charts: revenue column
df['revenue'] = (df['unit_price'] * df['quantity_sold']).round(2)

print(df.dtypes)

# ---------------------------------------------------------------
# EXERCISE 5: Check duplicates
# ---------------------------------------------------------------
print("\n" + "=" * 60)
print("EXERCISE 5: Check duplicates")
print("=" * 60)

print("Duplicate rows:", df.duplicated().sum())
print("Shape before:", df.shape)
df = df.drop_duplicates()
print("Shape after:", df.shape)

# ---------------------------------------------------------------
# EXERCISE 6: Describe
# ---------------------------------------------------------------
print("\n" + "=" * 60)
print("EXERCISE 6: Describe")
print("=" * 60)

print(df.describe())

"""
SUSPICIOUS STATISTICS (Exercise 6):
1. quantity_sold has an absurdly high max of 9,999. Business explanation:
   someone typed 9,999 as a placeholder when the real quantity was unknown.
   No store sells that many units in one order, so this is a data entry
   error. ACTION: these rows are dropped below.
2. revenue has negative values (min is below zero). Business explanation:
   these are product returns, where money went back to customers. They are
   real transactions, so they are KEPT.
3. The mean of revenue (and of quantity_sold) is far from the median.
   Business explanation: a small number of very large orders (or the
   9,999 placeholders) pull the mean up while most orders are small, so
   the median describes a typical order better than the mean.
"""

# DROP: 9,999 is a typed placeholder, not a real order, and keeping it
# would badly inflate revenue totals and averages. Negative revenues stay
# because returns are real money.
df = df[df['quantity_sold'] != 9999]
print("Shape after removing 9,999 placeholders:", df.shape)

# ---------------------------------------------------------------
# EXERCISE 7: Save
# ---------------------------------------------------------------
print("\n" + "=" * 60)
print("EXERCISE 7: Save")
print("=" * 60)

df.to_csv('data/clean_sales.csv', index=False)

# Plain reload: numbers come back as numbers, but order_date is text,
# because a CSV file has no date type.
check = pd.read_csv('data/clean_sales.csv')
check.info()

# Reload with parse_dates so order_date is datetime64 (use this line in
# Lab 15).
check = pd.read_csv('data/clean_sales.csv', parse_dates=['order_date'])
check.info()

print("Final shape:", check.shape)