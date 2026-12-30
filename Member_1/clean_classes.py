import pandas as pd
import os

# Load classes dataset
df = pd.read_csv("elliptic_txs_classes.csv")

print("Original shape:", df.shape)

# Remove extra spaces from column names
df.columns = df.columns.str.strip()

# Remove extra spaces from text values
for col in df.select_dtypes(include="object").columns:
    df[col] = df[col].str.strip()

# Check missing values
print("\nMissing values:")
print(df.isnull().sum())

# Check duplicate rows
print("\nDuplicate rows:", df.duplicated().sum())

# Remove exact duplicate rows
df = df.drop_duplicates()

# Check transaction class distribution
print("\nClass distribution:")
print(df["class"].value_counts(dropna=False))

# Save cleaned dataset
os.makedirs("data", exist_ok=True)
df.to_csv("data/elliptic_classes_cleaned.csv", index=False)

print("\nClasses cleaning completed!")
print("Final shape:", df.shape)