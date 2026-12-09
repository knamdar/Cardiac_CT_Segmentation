#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun May 25 00:53:40 2025

@author: ernest
"""

import os
import json
import pandas as pd

# === Config ===
SPLIT_CSV_PATH = "../results/split_plan.csv"
OUTPUT_BASE_DIR = "../nnunet_experiments"
DATASET_NAME = "CardioCT"
DATASET_ID_START = 501  # e.g., Dataset501_CardioCT, Dataset502_CardioCT, etc.

# === Correct label mapping for nnU-Net v2 (name → index)
label_map = {
    "background": 0,
    "AV": 1,
    "MV": 2,
    "AO": 3,
    "LA": 4,
    "LV": 5,
    "myocardium": 6,
    "excised_myocardium": 7
}

# === Load experiment split plan
df = pd.read_csv(SPLIT_CSV_PATH)

# === Loop through experiments
for exp_index, exp_num in enumerate(sorted(df["experiment"].unique())):
    dataset_id = DATASET_ID_START + exp_index
    exp_df = df[df["experiment"] == exp_num]
    dataset_dir = os.path.join(OUTPUT_BASE_DIR, f"experiment_{exp_num}")
    os.makedirs(dataset_dir, exist_ok=True)

    imagesTr = []
    test_pids = []

    for _, row in exp_df.iterrows():
        pid = str(row["patient_id"])
        if row["set"] == "train":
            imagesTr.append({
                "image": f"./imagesTr/{pid}_0000.nii.gz",
                "label": f"./labelsTr/{pid}.nii.gz"
            })
        else:
            test_pids.append(f"./imagesTs/{pid}_0000.nii.gz")

    # === Build minimal and compatible dataset.json for nnU-Net v2.6+
    dataset_json = {
        "channel_names": { "0": "CT" },
        "labels": label_map,
        "numTraining": len(imagesTr),
        "file_ending": ".nii.gz",
        "training": imagesTr,
        "test": test_pids
    }

    # === Save to disk
    json_path = os.path.join(dataset_dir, "dataset.json")
    with open(json_path, "w") as f:
        json.dump(dataset_json, f, indent=4)

    print(f"✅ Created dataset.json for experiment {exp_num} (Dataset{dataset_id}_CardioCT) at: {json_path}")
