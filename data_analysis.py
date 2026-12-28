import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Project folder path
BASE_DIR = Path(__file__).resolve().parent

# Load housing dataset
file_path = BASE_DIR / "data" / "housing.csv"
df = pd.read_csv(file_path)

# Display dataset information
print("\n===== HOUSE PRICE DATA ANALYSIS =====")

print("\nFirst 5 Rows:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nDataset Information:")
df.info()

print("\nMissing Values:")
print(df.isnull().sum())

print("\nStatistical Summary:")
print(df.describe())

# Remove duplicate rows
df = df.drop_duplicates()

# Fill missing numerical values with median
numeric_columns = df.select_dtypes(include=np.number).columns

df[numeric_columns] = df[numeric_columns].fillna(
    df[numeric_columns].median()
)

# Fill missing categorical values
categorical_columns = df.select_dtypes(
    include=["object", "category"]
).columns

for column in categorical_columns:
    if not df[column].mode().empty:
        df[column] = df[column].fillna(
            df[column].mode()[0]
        )

# Save cleaned dataset
cleaned_path = BASE_DIR / "data" / "cleaned_housing.csv"
df.to_csv(cleaned_path, index=False)

print("\nCleaned Dataset Saved Successfully!")

# Correlation analysis
correlation = df.select_dtypes(
    include=np.number
).corr()

print("\nFeatures Correlated with House Price:")
print(
    correlation["median_house_value"]
    .sort_values(ascending=False)
)

# House price distribution
plt.figure(figsize=(8, 5))

plt.hist(
    df["median_house_value"],
    bins=40,
    color="skyblue",
    edgecolor="black"
)

plt.title("House Price Distribution")
plt.xlabel("House Price")
plt.ylabel("Number of Houses")

plt.tight_layout()
plt.savefig(BASE_DIR / "house_price_distribution.png")
plt.show()

# Median income vs house price
plt.figure(figsize=(8, 5))

plt.scatter(
    df["median_income"],
    df["median_house_value"],
    alpha=0.3,
    color="green"
)

plt.title("Median Income vs House Price")
plt.xlabel("Median Income")
plt.ylabel("House Price")

plt.tight_layout()
plt.savefig(BASE_DIR / "income_vs_price.png")
plt.show()

print("\nData Analysis Completed Successfully!")