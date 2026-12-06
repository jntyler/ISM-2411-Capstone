# ISM2411 Capstone Project
# Jordan Tyler
# Small-Business Loan Portfolio

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# =====================================
# SECTION 1: LOAD AND INSPECT DATA
# =====================================

df = pd.read_csv("data/capstone_finance (1).csv")

print("Dataset dimensions:")
print(df.shape)

print("\nFirst five rows:")
print(df.head())

print("\nDataset information:")
df.info()

print("\nMissing values:")
print(df.isnull().sum())

print("\nDuplicate rows:")
print(df.duplicated().sum())

print("\nDescriptive statistics:")
print(df.describe())





# =====================================
# SECTION 2: CLEAN DATA
# =====================================

df.columns = df.columns.str.strip()
df.columns = df.columns.str.lower()
df.columns = df.columns.str.replace(" ", "_")

print(df.columns)




# Remove identical records

df = df.drop_duplicates()

print("Remaining rows:", len(df))





# Standardize industry capitalization and spacing

df["industry"] = df["industry"].str.strip()
df["industry"] = df["industry"].str.title()

# Correct spelling mistakes

df["industry"] = df["industry"].replace({
    "Resturants": "Restaurants",
    "Constrction": "Construction"
})

print(df["industry"].value_counts())






# Convert currency strings into numeric values

df["loan_amount"] = pd.to_numeric(
    df["loan_amount"].str.replace(r"[$,]", "", regex=True),
    errors="coerce"
)

df["profit"] = pd.to_numeric(
    df["profit"].str.replace(r"[$,]", "", regex=True),
    errors="coerce"
)






# Convert different date formats into a standard format

df["application_date"] = pd.to_datetime(
    df["application_date"],
    format="mixed",
    errors="coerce"
)




# Label missing regions

df["region"] = df["region"].fillna("Unknown")

# Identify remaining missing values

print(df.isnull().sum())




# Inspect unusual employee counts

print(df["employees"].describe())

print(df.sort_values("employees", ascending=False).head(10))

# Inspect credit scores and interest rates

print(df["credit_score"].describe())
print(df["interest_rate"].describe())



# =====================================
# SECTION 3: DERIVED COLUMNS
# =====================================

# Calculate profit as a percentage of loan amount

df["profit_percentage"] = (
    df["profit"] / df["loan_amount"]
) * 100

# Convert loan term from months to years

df["term_years"] = df["term_months"] / 12

# Identify whether a loan defaulted

df["default_flag"] = (
    df["loan_status"] == "Default"
).astype(int)



# =====================================
# SECTION 4: DESCRIPTIVE SUMMARY
# =====================================

print("Total number of loans:", len(df))

print("Total loan amount:", df["loan_amount"].sum())

print("Average loan amount:", df["loan_amount"].mean())

print("Average interest rate:", df["interest_rate"].mean())

print("Average credit score:", df["credit_score"].mean())

print("Total profit:", df["profit"].sum())

print("Average profit:", df["profit"].mean())

print("Loan status counts:")
print(df["loan_status"].value_counts())

print("Industry counts:")
print(df["industry"].value_counts())

print("Numerical summary:")
print(df.describe())


# =====================================
# SECTION 5: BUSINESS QUESTION 1
# =====================================

import os

# Make sure the charts folder exists
os.makedirs("charts", exist_ok=True)

# Separate credit scores into five categories
df["credit_score_group"] = pd.cut(
    df["credit_score"],
    bins=[299, 579, 669, 739, 799, 850],
    labels=["Poor", "Fair", "Good", "Very Good", "Excellent"]
)

# Calculate default rate by credit score category
results1 = df.groupby(
    "credit_score_group", observed=True
)["default_flag"].mean() * 100

# Print results
print("\nQUESTION 1: Default Rate by Credit Score")
print(results1.round(2))

# Create graph
fig1, ax1 = plt.subplots(figsize=(10, 6))

results1.plot(
    kind="bar",
    color="steelblue",
    ax=ax1
)

# Display percentages above bars
ax1.bar_label(
    ax1.containers[0],
    fmt="%.2f%%",
    padding=3
)

# Add title and labels
ax1.set_title("Loan Default Rate by Credit Score")
ax1.set_xlabel("Credit Score Category")
ax1.set_ylabel("Default Rate (%)")

ax1.tick_params(axis="x", rotation=0)
ax1.margins(y=0.15)

fig1.tight_layout()

# Save graph
fig1.savefig("charts/question1.png", dpi=300)


# =====================================
# SECTION 6: BUSINESS QUESTION 2
# =====================================

# Calculate average profit percentage by industry
results2 = df.groupby("industry")["profit_percentage"].mean()

# Sort from highest to lowest
results2 = results2.sort_values(ascending=False)

# Print results
print("\nQUESTION 2: Average Profit Percentage by Industry")
print(results2.round(2))

# Calculate total dollar profit by industry
print("\nTotal Dollar Profit by Industry:")
print(df.groupby("industry")["profit"].sum().round(2))

# Create graph
fig2, ax2 = plt.subplots(figsize=(12, 6))

results2.plot(
    kind="bar",
    color=["green" if x >= 0 else "red" for x in results2],
    ax=ax2
)

# Display percentages on bars
ax2.bar_label(
    ax2.containers[0],
    fmt="%.2f%%",
    padding=3
)

# Add title and labels
ax2.set_title("Average Loan Profit Percentage by Industry")
ax2.set_xlabel("Industry")
ax2.set_ylabel("Average Profit (%)")

# Add horizontal line at zero
ax2.axhline(0, color="black")

# Adjust graph appearance
plt.setp(
    ax2.get_xticklabels(),
    rotation=30,
    ha="right"
)

ax2.margins(y=0.20)

fig2.tight_layout()

# Save graph
fig2.savefig("charts/question2.png", dpi=300)


# =====================================
# SECTION 7: BUSINESS QUESTION 3
# =====================================

# Calculate average interest rate and profit percentage
results3 = df.groupby(
    "credit_score_group", observed=True
)[["interest_rate", "profit_percentage"]].mean()

# Convert interest rates if stored as decimals
# Only remove the # if the original rates are decimals
# results3["interest_rate"] *= 100

# Rename columns for graph legend
results3 = results3.rename(columns={
    "interest_rate": "Average Interest Rate",
    "profit_percentage": "Average Profit Percentage"
})

# Print results
print("\nQUESTION 3: Interest Rates and Profitability")
print(results3.round(2))

# Calculate total dollar profit by credit score
print("\nTotal Profit by Credit Score:")
print(df.groupby(
    "credit_score_group", observed=True
)["profit"].sum().round(2))

# Create graph
fig3, ax3 = plt.subplots(figsize=(12, 6))

results3.plot(
    kind="bar",
    color=["steelblue", "orange"],
    ax=ax3
)

# Display percentages on each bar
for container in ax3.containers:
    ax3.bar_label(
        container,
        fmt="%.2f%%",
        padding=3
    )

# Add title and labels
ax3.set_title("Interest Rates and Profitability by Credit Score")
ax3.set_xlabel("Credit Score Category")
ax3.set_ylabel("Percentage (%)")

# Add horizontal line at zero
ax3.axhline(0, color="black")

# Adjust graph appearance
ax3.legend(loc="best")
ax3.tick_params(axis="x", rotation=0)
ax3.margins(y=0.20)

fig3.tight_layout()

# Save graph
fig3.savefig("charts/question3.png", dpi=300)


# =====================================
# SECTION 8: SAVE CLEAN DATA
# =====================================

# Export cleaned dataset
df.to_csv("data/clean_data.csv", index=False)

print("\nCleaned dataset successfully saved!")

print("Question 1 graph successfully saved!")
print("Question 2 graph successfully saved!")
print("Question 3 graph successfully saved!")

print("\nCapstone analysis complete!")

# Display all three graphs
plt.show()