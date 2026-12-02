import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import sklearn


# Load dataset
data = sklearn.datasets.load_iris()
data = pd.DataFrame(data.data, columns=data.feature_names)
# Convert columns to numeric
for col in data.columns:
    data[col] = pd.to_numeric(data[col], errors='coerce')

# Drop missing values
data = data.dropna()

# Step 1: Calculate covariance matrix
X = data - data.mean()
n = len(X)
cov_matrix = (X.T @ X) / n
print("Covariance matrix:\n", cov_matrix)

# Step 2: Calculate correlation matrix
std_devs = np.std(X, axis=0)
non_constant = std_devs != 0
X = X.loc[:, non_constant]
cov_matrix = cov_matrix[np.ix_(non_constant, non_constant)]
std_devs = std_devs[non_constant]

corr_matrix = cov_matrix / np.outer(std_devs, std_devs)
print("Correlation matrix:\n", corr_matrix)

# Step 3: Visualize heatmap and pairplot
plt.figure(figsize=(6, 6))
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0, fmt='.2f', square=True)
plt.title("Correlation Matrix Heatmap")
plt.show()

plt.figure(figsize=(6, 6))
sns.heatmap(cov_matrix, annot=True, cmap='coolwarm', center=0, fmt='.2f', square=True)
plt.title("Covariance Matrix Heatmap")
plt.show()

# Pairplot of Iris features
sns.pairplot(data)
plt.suptitle("Pairplot of Iris Features", y=1.02)
plt.show()
