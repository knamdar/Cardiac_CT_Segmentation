#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun May 25 00:43:38 2025

@author: ernest
"""

import os
import pandas as pd

# === Config ===
SPLIT_CSV_PATH = "../results/split_plan.csv"
OUTPUT_BASE_DIR = "../nnunet_experiments"

# === Load split plan ===
df = pd.read_csv(SPLIT_CSV_PATH)

# === Folder structure for each experiment ===
for exp_num in sorted(df["experiment"].unique()):
    exp_df = df[df["experiment"] == exp_num]
    exp_dir = os.path.join(OUTPUT_BASE_DIR, f"experiment_{exp_num}")

    # Define target folders
    folders = [
        os.path.join(exp_dir, "imagesTr"),
        os.path.join(exp_dir, "labelsTr"),
        os.path.join(exp_dir, "imagesTs"),
        os.path.join(exp_dir, "labelsTs"),
    ]

    # Create folders
    for folder in folders:
        os.makedirs(folder, exist_ok=True)

    print(f"Created folder structure for experiment {exp_num} at: {exp_dir}")

print("All experiment folders created.")
