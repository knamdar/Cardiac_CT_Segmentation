#!/bin/bash

# Base path to your real experiments
EXPERIMENTS_DIR="/home/ernest/Desktop/Projects/Boston_CardioCT/nnunet_experiments"

# Target path for nnU-Net's expected raw data location
NNUNET_RAW="/home/ernest/nnUNet_raw"

# Create the raw folder if it doesn't exist
mkdir -p "$NNUNET_RAW"

# Loop through 5 experiments
for i in {1..5}; do
    src="${EXPERIMENTS_DIR}/experiment_${i}"
    dest="${NNUNET_RAW}/Dataset50${i}_CardioCT"
    
    if [ ! -L "$dest" ]; then
        ln -s "$src" "$dest"
        echo "Linked $dest → $src"
    else
        echo "Symlink already exists: $dest"
    fi
done
