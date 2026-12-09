#!/bin/bash

# Predict using nnUNetv2 for datasets 501 to 505 with 3d_fullres on test images
for i in {501..505}; do
  echo "Running prediction for Dataset ${i}..."
  nnUNetv2_predict \
    -d ${i} \
    -c 3d_fullres \
    -f all \
    -i /home/ernest/nnUNet_raw/Dataset${i}_CardioCT/imagesTs \
    -o /home/ernest/nnUNet_raw/Dataset${i}_CardioCT/predictions
  echo "Finished prediction for Dataset ${i}"
  echo "----------------------------------------"
done
