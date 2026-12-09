#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed May 28 17:42:23 2025

@author: ernest
"""

import pandas as pd
import json
import os
import matplotlib.pyplot as plt

# Paths to your 5 summary.json files
summary_paths = [
    "/home/ernest/nnUNet_raw/Dataset501_CardioCT/predictions/summary.json",
    "/home/ernest/nnUNet_raw/Dataset502_CardioCT/predictions/summary.json",
    "/home/ernest/nnUNet_raw/Dataset503_CardioCT/predictions/summary.json",
    "/home/ernest/nnUNet_raw/Dataset504_CardioCT/predictions/summary.json",
    "/home/ernest/nnUNet_raw/Dataset505_CardioCT/predictions/summary.json",
]

# Label index-to-name mapping using integers
label_names = {
    1: "AV",
    2: "MV",
    3: "AO",
    4: "LA",
    5: "LV",
    6: "myocardium",
    7: "excised_myocardium"
}

# Parse results
records = []
for path in summary_paths:
    with open(path, "r") as f:
        data = json.load(f)
    for case in data["metric_per_case"]:
        # Get patient ID from prediction file name
        patient_id = os.path.splitext(os.path.basename(case["prediction_file"]))[0].strip(".nii")
        row = {"patient_id": patient_id}
        for label_index_str, metrics in case["metrics"].items():
            label_index = int(label_index_str)
            label_name = label_names.get(label_index, f"label_{label_index}")
            row[label_name] = metrics.get("Dice", None)
        records.append(row)

# Create DataFrame
df = pd.DataFrame(records).set_index("patient_id")

# Reorder columns explicitly based on label_names order
ordered_columns = [label_names[i] for i in label_names]
df = df[ordered_columns]

# Save per-patient Dice scores
output_csv_path = "../results/CardioCT_results_per_patient.csv"
df.to_csv(output_csv_path)

# === Statistics ===
mean_dice = df.mean().reindex(ordered_columns).round(4)
overall_mean_dice = df.stack().mean().round(4)

# Print summary
print("\n Mean Dice Score per Class (ordered):")
print(mean_dice)
print(f"\n Overall Mean Dice (all classes, all patients): {overall_mean_dice}")
print(f"\n Per-patient CSV saved to:\n{output_csv_path}")

# === Plot ===
plt.figure(figsize=(10, 4))
bars = plt.bar(mean_dice.index, mean_dice.values)

# Add values on top
for bar, label in zip(bars, mean_dice.values):
    plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
             f"{label:.3f}", ha='center', va='bottom', fontsize=9)

# Minimalist Tufte-style
plt.title("Mean Dice Score per Class", fontsize=12)
plt.ylabel("Dice Score")
plt.ylim(0, 1.0)
plt.xticks(rotation=45, ha='right')
plt.grid(False)
plt.gca().spines[['top', 'right']].set_visible(False)
plt.tight_layout()
plt.show()
