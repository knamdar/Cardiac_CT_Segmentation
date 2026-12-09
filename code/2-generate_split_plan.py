import pandas as pd
import numpy as np

EDA_CSV_PATH = "../results/EDA_results.csv"
OUTPUT_CSV_PATH = "../results/split_plan.csv"

# Load patient IDs
df = pd.read_csv(EDA_CSV_PATH)
patient_ids = sorted(df["patient_id"].astype(str).tolist())

# Set seed for reproducibility
np.random.seed(42)
shuffled_ids = np.random.permutation(patient_ids)

# Distribute patients so each is in test exactly once
test_counts = [7, 5, 5, 5, 5]
start = 0
splits = []

for exp_num, n_test in enumerate(test_counts, start=1):
    end = start + n_test
    test_ids = set(shuffled_ids[start:end])
    start = end

    for pid in patient_ids:
        splits.append({
            "experiment": exp_num,
            "patient_id": pid,
            "set": "test" if pid in test_ids else "train"
        })

# Save to CSV
df_splits = pd.DataFrame(splits)
df_splits.to_csv(OUTPUT_CSV_PATH, index=False)

print(f"Saved corrected split plan to: {OUTPUT_CSV_PATH}")

