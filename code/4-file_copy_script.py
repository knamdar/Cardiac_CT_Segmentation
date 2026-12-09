#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun May 25 00:46:18 2025

@author: ernest
"""

import os
import shutil
import pandas as pd
import nibabel as nib

# === Config ===
SPLIT_CSV_PATH = "../results/split_plan.csv"
ORIG_DATA_PATH = "../data"
OUTPUT_BASE_DIR = "../nnunet_experiments"

# === Load split plan ===
df = pd.read_csv(SPLIT_CSV_PATH)

# === Copy files per experiment ===
for exp_num in sorted(df["experiment"].unique()):
    exp_df = df[df["experiment"] == exp_num]
    exp_dir = os.path.join(OUTPUT_BASE_DIR, f"experiment_{exp_num}")

    for _, row in exp_df.iterrows():
        pid = str(row["patient_id"])
        subset = row["set"]

        # Define source filenames
        img_src = os.path.join(ORIG_DATA_PATH, f"{pid}_image.nii")
        lbl_src = os.path.join(ORIG_DATA_PATH, f"{pid}_label.nii")

        # Define destination filenames
        image_subfolder = "imagesTr" if subset == "train" else "imagesTs"
        label_subfolder = "labelsTr" if subset == "train" else "labelsTs"
        
        img_dst = os.path.join(exp_dir, image_subfolder, f"{pid}_0000.nii.gz")
        lbl_dst = os.path.join(exp_dir, label_subfolder, f"{pid}.nii.gz")

        # Convert and copy with gzip compression
        nib.save(nib.load(img_src), img_dst)
        nib.save(nib.load(lbl_src), lbl_dst)

    print(f"Files copied for experiment {exp_num}")

print("All experiment data copied and renamed for nnU-Net.")
