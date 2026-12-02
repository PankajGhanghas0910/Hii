import pandas as pd
import numpy as np
from sklearn.datasets import load_iris

iris = load_iris()
df_iris = pd.DataFrame(data=iris.data, columns=iris.feature_names)
df_iris['target'] = iris.target

print("Shape of dataset:", df_iris.shape)
print("\nData Types:\n", df_iris.dtypes)
print("\nFirst 5 rows:\n", df_iris.head())
print("\nLast 5 rows:\n", df_iris.tail())
print("\nInfo about dataset:")
print(df_iris.info())
