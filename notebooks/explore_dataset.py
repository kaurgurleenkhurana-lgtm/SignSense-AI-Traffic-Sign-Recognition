
import os
import pandas as pd

# Dataset folder path
dataset_path = "dataset"

print("TRAFFIC SIGN DATASET EXPLORATION")
print("--------------------------------")

# Check whether dataset folder exists
if os.path.exists(dataset_path):

    print("\nDataset folder found!")

    # Display folders and files
    for item in os.listdir(dataset_path):
        path = os.path.join(dataset_path, item)

        if os.path.isdir(path):
            print("Folder:", item)
        else:
            print("File:", item)

else:
    print("Dataset folder not found yet.")
