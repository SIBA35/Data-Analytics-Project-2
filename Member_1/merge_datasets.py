import pandas as pd
import glob
import os

# Read all cleaned feature parts
files = sorted(glob.glob("data/cleaned_features_part*.csv"))

features = pd.concat(
    [pd.read_csv(file) for file in files],
    ignore_index=True
)

# Read cleaned classes
classes = pd.read_csv("data/elliptic_classes_cleaned.csv")

# Merge using transaction ID
master = features.merge(
    classes,
    on="txId",
    how="left"
)

# Save master dataset
master.to_csv("data/elliptic_master_dataset.csv", index=False)

print("Master dataset created!")
print("Shape:", master.shape)
print("\nClass distribution:")
print(master["class"].value_counts(dropna=False))