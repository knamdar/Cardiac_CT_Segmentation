#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat May 24 23:20:42 2025

@author: ernest
"""

import os
import nibabel as nib
import numpy as np
import pandas as pd

# Set dataset path
DATA_DIR = "../data"

# Collect all .nii filenames
all_files = os.listdir(DATA_DIR)
image_files = sorted([f for f in all_files if f.endswith("_image.nii")])
label_files = sorted([f for f in all_files if f.endswith("_label.nii")])

assert len(image_files) == len(label_files), "Mismatch between image and label counts."

# Extract metadata
records = []
for image_file in image_files:
    print("Working on image file:", image_file)
    pid = image_file.replace("_image.nii", "")
    image_path = os.path.join(DATA_DIR, image_file)
    label_path = os.path.join(DATA_DIR, f"{pid}_label.nii")

    # Load image and label
    img = nib.load(image_path)
    lbl = nib.load(label_path)

    # Get image/label data
    img_data = img.get_fdata()
    lbl_data = lbl.get_fdata()

    # Image and label shapes
    img_shape = img_data.shape
    lbl_shape = lbl_data.shape

    # Voxel spacing
    spacing = img.header.get_zooms()

    # Unique labels
    labels = np.unique(lbl_data).astype(int)

    # Intensity stats
    intensity_min = float(np.min(img_data))
    intensity_max = float(np.max(img_data))
    intensity_mean = float(np.mean(img_data))
    intensity_median = float(np.median(img_data))

    # Record everything
    records.append({
        "patient_id": pid,
        "img_shape": img_shape,
        "lbl_shape": lbl_shape,
        "spacing_mm": spacing,
        "label_classes": labels.tolist(),
        "num_labels": len(labels),
        "intensity_min": intensity_min,
        "intensity_max": intensity_max,
        "intensity_mean": intensity_mean,
        "intensity_median": intensity_median
    })

# Create DataFrame for inspection
df_meta = pd.DataFrame(records)

# Show summary
print(df_meta)
print("\nSummary statistics (shape and spacing):")
print(df_meta[["img_shape", "spacing_mm"]].describe(include="all"))

# Ensure the results directory exists
os.makedirs("../results", exist_ok=True)

# Save the dataframe as CSV
df_meta.to_csv("../results/EDA_results.csv", index=False)
print("Saved EDA summary to ../results/EDA_results.csv")