import pandas as pd
import numpy as np
from sklearn.datasets import load_iris
import pandas as pd

iris = load_iris()
df = pd.DataFrame(
    iris.data,
    columns=[
        'sepal_length',
        'sepal_width',
        'petal_length',
        'petal_width'])

df['species'] = [
    iris.target_names[i]
    for i in iris.target]

print(df.head())
print("Original Dataset Shape:", df.shape)
df_cleaned = df.drop_duplicates()
print("After Removing Duplicates:", df_cleaned.shape)

numeric_cols = df_cleaned.select_dtypes(include=[np.number]).columns
print("\n========== Z-SCORE METHOD ==========")
z_df = df_cleaned.copy()
for col in numeric_cols:
    z_df[col] = pd.to_numeric(z_df[col], errors='coerce')
z_df.dropna(inplace=True)

X = z_df[numeric_cols].to_numpy()
mean = np.mean(X, axis=0)
std = np.std(X, axis=0)
z_scores = (X - mean) / std
threshold = 3
outlier_mask = np.any(np.abs(z_scores) > threshold, axis=1)
zscore_cleaned = z_df[~outlier_mask]

print("Rows with Outliers:", np.sum(outlier_mask))
print("After Removing Z-Score Outliers:", zscore_cleaned.shape)
print("\n========== IQR METHOD ==========")

iqr_mask = pd.Series(True, index=df_cleaned.index)
for col in numeric_cols:
    Q1 = df_cleaned[col].quantile(0.25)
    Q3 = df_cleaned[col].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    iqr_mask = iqr_mask & (
        (df_cleaned[col] >= lower_bound) &
        (df_cleaned[col] <= upper_bound)
    )
iqr_cleaned = df_cleaned[iqr_mask]

print("After Removing IQR Outliers:", iqr_cleaned.shape)
print("\n========== STANDARD SCALING (Z-SCORE) ==========")
z_scaled_df = df_cleaned.copy()
for col in numeric_cols:
    mean = z_scaled_df[col].mean()
    std = z_scaled_df[col].std()

    z_scaled_df[col] = (z_scaled_df[col] - mean) / std
print(z_scaled_df.head())
print("\n========== MIN-MAX SCALING ==========")
minmax_scaled_df = df_cleaned.copy()
for col in numeric_cols:
    min_val = minmax_scaled_df[col].min()
    max_val = minmax_scaled_df[col].max()

    minmax_scaled_df[col] = (
        (minmax_scaled_df[col] - min_val)
        / (max_val - min_val)
    )
print(minmax_scaled_df.head())
zscore_cleaned.to_csv("iris_zscore_cleaned.csv", index=False)
iqr_cleaned.to_csv("iris_iqr_cleaned.csv", index=False)
z_scaled_df.to_csv("iris_zscore_scaled.csv", index=False)
minmax_scaled_df.to_csv("iris_minmax_scaled.csv", index=False)
print("\nFiles Saved Successfully!")
