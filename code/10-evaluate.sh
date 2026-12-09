#!/bin/bash

# Evaluate predictions for datasets 501 to 505
for i in {501..505}; do
  echo "Evaluating predictions for Dataset ${i}..."

  nnUNetv2_evaluate_folder \
    -djfile /home/ernest/nnUNet_raw/Dataset${i}_CardioCT/dataset.json \
    -pfile /home/ernest/nnUNet_preprocessed/Dataset${i}_CardioCT/nnUNetPlans.json \
    /home/ernest/nnUNet_raw/Dataset${i}_CardioCT/labelsTs \
    /home/ernest/nnUNet_raw/Dataset${i}_CardioCT/predictions

  echo "Finished evaluation for Dataset ${i}"
  echo "----------------------------------------"
done
