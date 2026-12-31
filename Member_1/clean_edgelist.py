import pandas as pd
import os

# Load edgelist dataset
df = pd.read_csv("elliptic_txs_edgelist.csv")

print("Original shape:", df.shape)

# Check missing values
print("\nMissing values:")
print(df.isnull().sum())

# Check duplicate connections
print("\nDuplicate rows:", df.duplicated().sum())

# Remove duplicate connections
df = df.drop_duplicates()

# Save cleaned dataset
os.makedirs("data", exist_ok=True)

df.to_csv(
    "data/elliptic_edgelist_cleaned.csv",
    index=False
)

print("\nEdgelist cleaning completed!")
print("Final shape:", df.shape)