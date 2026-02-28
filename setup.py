import kagglehub
import pandas as pd
import numpy as np
import os

def download_dataset():
    """Download the Olympics athletes dataset from Kaggle"""
    try:
        # Download latest version
        path = kagglehub.dataset_download("ashyou09/olympics-athletes-dataset-18962024")
        print("Path to dataset files:", path)
        return path
    except Exception as e:
        print(f"Error downloading dataset: {e}")
        return None

def explore_dataset(path):
    """Explore the dataset structure"""
    if path is None:
        return None
    
    # List all files in the dataset directory
    files = os.listdir(path)
    print("Dataset files:", files)
    
    # Load the main dataset file (assuming it's a CSV)
    for file in files:
        if file.endswith('.csv'):
            df = pd.read_csv(os.path.join(path, file))
            print(f"\nDataset shape: {df.shape}")
            print(f"Columns: {list(df.columns)}")
            print("\nFirst few rows:")
            print(df.head())
            return df, os.path.join(path, file)
    
    return None, None

if __name__ == "__main__":
    # Download and explore dataset
    dataset_path = download_dataset()
    if dataset_path:
        df, file_path = explore_dataset(dataset_path)
        if df is not None:
            print(f"\nDataset loaded successfully from: {file_path}")
        else:
            print("No CSV file found in dataset")
    else:
        print("Failed to download dataset")
