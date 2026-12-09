#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed May 28 23:53:05 2025

@author: ernest
"""

import os
import subprocess
import numpy as np
import nibabel as nib
from glob import glob
from collections import Counter
from tqdm import tqdm
from sklearn.metrics import confusion_matrix
import pandas as pd

# Dataset IDs for the five models
dataset_ids = [501, 502, 503, 504, 505]
input_dir = "/home/ernest/nnUNet_inference/input"
output_dir = "/home/ernest/nnUNet_inference/output"
temp_dir_base = "/home/ernest/nnUNet_inference/temp_predictions"
gt_dir = "/home/ernest/nnUNet_inference/gt"

os.makedirs(output_dir, exist_ok=True)
os.makedirs(temp_dir_base, exist_ok=True)

# Step 1: Run prediction for each model
# for d in dataset_ids:
#     temp_dir = os.path.join(temp_dir_base, f"{d}")
#     os.makedirs(temp_dir, exist_ok=True)
    
#     print(f"Running prediction using model Dataset{d}...")
#     subprocess.run([
#         "nnUNetv2_predict",
#         "-d", str(d),
#         "-c", "3d_fullres",
#         "-f", "all",
#         "-i", input_dir,
#         "-o", temp_dir
#     ])

# === Step 2: Aggregate via majority vote ===
print("\nPerforming majority voting across models...")
input_files = sorted(glob(os.path.join(input_dir, "*.nii.gz")))

for infile in tqdm(input_files, desc="Aggregating predictions"):
    basename = os.path.basename(infile)
    
    # Extract numeric patient ID from basename like "10_0000.nii.gz" -> "10"
    base_id = basename.split("_")[0]
    predictions = []

    for d in dataset_ids:
        model_dir = os.path.join(temp_dir_base, str(d))
        possible_files = [
            os.path.join(model_dir, f"{base_id}.nii.gz"),
            os.path.join(model_dir, f"{base_id}_0000.nii.gz")
        ]

        pred_path = next((f for f in possible_files if os.path.isfile(f)), None)

        if pred_path is None:
            raise FileNotFoundError(
                f"Prediction not found for patient ID {base_id} in model {d}. Checked: {possible_files}"
            )

        pred_img = nib.load(pred_path)
        predictions.append(pred_img.get_fdata().astype(np.uint8))

    # Stack and vote
    from scipy.stats import mode
    stacked_preds = np.stack(predictions, axis=0)
    majority, _ = mode(stacked_preds, axis=0, keepdims=False)
    majority = majority.astype(np.uint8)

    out_img = nib.Nifti1Image(majority, affine=pred_img.affine, header=pred_img.header)
    nib.save(out_img, os.path.join(output_dir, basename))

print("\nAll predictions completed and saved to:", output_dir)



# === Optional Dice evaluation ===
if os.path.isdir(gt_dir):
    print("\nGround truth found. Calculating Dice scores...")

    dice_scores = []
    patient_ids = []
    label_set = set()

    # Determine all labels across GT files (excluding background)
    for gt_file in glob(os.path.join(gt_dir, "*.nii.gz")):
        gt_data = nib.load(gt_file).get_fdata().astype(np.uint8)
        label_set.update(np.unique(gt_data))
    label_set.discard(0)
    label_list = sorted(label_set)

    for infile in tqdm(input_files, desc="Evaluating Dice"):
        basename = os.path.basename(infile)
        pred_path = os.path.join(output_dir, basename)
        gt_path = os.path.join(gt_dir, basename)

        if not os.path.isfile(gt_path):
            print(f"Skipping {basename}: No GT found.")
            continue

        pred = nib.load(pred_path).get_fdata().astype(np.uint8)
        gt = nib.load(gt_path).get_fdata().astype(np.uint8)

        patient_dice = {}
        for label in label_list:
            pred_mask = (pred == label)
            gt_mask = (gt == label)
            intersection = np.logical_and(pred_mask, gt_mask).sum()
            denom = pred_mask.sum() + gt_mask.sum()
            dice = (2 * intersection) / denom if denom > 0 else np.nan
            patient_dice[label] = dice

        dice_scores.append(patient_dice)
        patient_ids.append(basename.replace(".nii.gz", ""))

    # Report Dice results
    df_dice = pd.DataFrame(dice_scores, index=patient_ids).sort_index()
    print("\nPer-patient Dice Scores:")
    print(df_dice.round(4))
    print("\nOverall Mean Dice per Label:")
    print(df_dice.mean().round(4))

else:
    print("\nGround truth directory not found. Skipping Dice evaluation.")
