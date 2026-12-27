import pandas as pd
import numpy as np
import os

# Dataset path
DATA_PATH = r"C:\Users\Chethan\Downloads\netsentry11\NetSentry\cleaned_CICIDS2017.csv"

# Load dataset
data = pd.read_csv(DATA_PATH)

print("Dataset loaded successfully!")
print("Dataset shape:", data.shape)

# Check labels
print("\nTraffic Label Distribution:")
print(data["Label"].value_counts())

# Check feature columns
X = data.drop("Label", axis=1)

print("\nNumber of features:", X.shape[1])
print("\nFeature data types:")
print(X.dtypes.value_counts())

# Check missing and infinite values
print("\nMissing values:", data.isnull().sum().sum())

numeric_data = X.select_dtypes(include=np.number)

print(
    "Infinite values:",
    np.isinf(numeric_data.to_numpy()).sum()
)