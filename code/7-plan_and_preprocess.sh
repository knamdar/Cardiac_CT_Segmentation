#!/bin/bash

# Define the dataset IDs
for i in {501..505}; do
  echo "Processing Dataset${i}..."
  nnUNetv2_plan_and_preprocess -d ${i} --verify_dataset_integrity
  echo "Done with Dataset${i}"
  echo "-----------------------------------"
done
