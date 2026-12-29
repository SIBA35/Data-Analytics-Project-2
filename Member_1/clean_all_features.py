import pandas as pd
import glob
import os
import re

input_folder = "features_github_parts"
output_folder = "data"

os.makedirs(output_folder, exist_ok=True)

files = glob.glob(
    os.path.join(input_folder, "features_part*.csv")
)

files.sort(
    key=lambda x: int(
        re.search(r"part(\d+)", x).group(1)
    )
)

print("Total parts found:", len(files))

for i, file in enumerate(files, start=1):

    print(f"Processing part {i} of {len(files)}")

    # All parts have no header
    df = pd.read_csv(file, header=None)

    # Assign consistent column names
    if i == 1:
        columns = ["txId", "time_step"] + [
            f"feature_{j}" for j in range(1, df.shape[1] - 1)
        ]

    if df.shape[1] != len(columns):
        raise ValueError(f"Column mismatch in {file}")

    df.columns = columns

    output_file = os.path.join(
        output_folder,
        f"cleaned_features_part{i}.csv"
    )

    df.to_csv(output_file, index=False)

print("All 31 feature parts corrected!")