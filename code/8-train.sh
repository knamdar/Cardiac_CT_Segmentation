#!/bin/bash

# Train nnUNetv2 on datasets 501 to 505 with 3d_fullres and all folds
for i in {501..505}; do
  echo "Training Dataset ${i} with 3d_fullres (all folds)..."
  nnUNetv2_train ${i} 3d_fullres all
  echo "Finished training Dataset ${i}"
  echo "-----------------------------------"
done
