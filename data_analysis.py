
import pandas as pd

# Load dataset
df = pd.read_csv("train.csv")

print("===== DATASET ANALYSIS =====")

# Dataset shape
print("\nDataset Shape:")
print(df.shape)

# First 5 records
print("\nFirst 5 Records:")
print(df.head())

# Column names
print("\nColumn Names:")
print(df.columns.tolist())

# Data types
print("\nData Types:")
print(df.dtypes)

# Missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Duplicate records
print("\nDuplicate Records:")
print(df.duplicated().sum())

# Dataset information
print("\nDataset Information:")
df.info()

# Statistical summary
print("\nStatistical Summary:")
print(df.describe(include="all"))


# Triage Acuity Target Distribution

print("\n===== TRIAGE ACUITY DISTRIBUTION =====")

print(df["triage_acuity"].value_counts().sort_index())

print("\nPercentage Distribution:")

print(
    df["triage_acuity"]
    .value_counts(normalize=True)
    .sort_index() * 100
)
