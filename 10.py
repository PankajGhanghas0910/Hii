import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

iris =pd.read_csv(r"C:\Users\ghang\Downloads\Iris.csv") 

labels = iris.iloc[:, -1]

iris = iris.iloc[:, :-1]
scaler = StandardScaler()
iris = scaler.fit_transform(iris)

transpose_iris = np.transpose(iris)
covariance_matrix = (np.dot(transpose_iris, iris)) / (len(iris) - 1)
eigen_values, eigen_vectors = np.linalg.eig(covariance_matrix)
print("Eigen Values Are: ", eigen_values)

sorted_indices = np.argsort(eigen_values)[::-1]
eigen_values = eigen_values[sorted_indices]
eigen_vectors = eigen_vectors[:, sorted_indices]

w = eigen_vectors[:, :2]
iris_pca = np.dot(iris, w)
print("Iris Dataset After PCA Is: ", iris_pca)

species_list = labels.unique()
colors = ['red', 'green', 'blue']
plt.figure(figsize=(14, 6))

plt.subplot(1, 2, 1)
for species, c in zip(species_list, colors):
    mask = (labels == species).values
    plt.scatter(
        iris[mask, 0],
        iris[mask, 1],
        label=species,
        color=c
    )
plt.title("Original Iris Data (Sepal Length Vs Sepal Width)")
plt.xlabel("Sepal Length")
plt.ylabel("Sepal Width")
plt.legend()

plt.subplot(1, 2, 2)
for species, c in zip(species_list, colors):
    mask = (labels == species).values
    plt.scatter(
        iris_pca[mask, 0],
        iris_pca[mask, 1],
        label=species,
        color=c
    )
plt.title("Iris Data After PCA")
plt.xlabel("Principal Component-1")
plt.ylabel("Principal Component-2")
plt.legend()

plt.tight_layout()
plt.show()
