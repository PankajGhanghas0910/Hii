import pandas as pd
import seaborn as sns
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import skew, kurtosis, norm, uniform, expon

df = sns.load_dataset("iris")
x = df["sepal_length"]


print("Mean:", x.mean())
print("Median:", x.median())
print("Mode:", x.mode()[0])
print("Variance:", x.var())
print("Standard Deviation:", x.std())
print("Skewness:", skew(x))
print("Kurtosis:", kurtosis(x))

plt.figure(figsize=(12, 8))

# Normal Distribution
x1 = np.linspace(x.min(), x.max(), 1000)
plt.subplot(2,2,1)
plt.plot(x1, norm.pdf(x1, x.mean(), x.std()))
plt.title("Normal Distribution")
plt.grid(False)


# Uniform Distribution
plt.subplot(2, 2, 2)
plt.plot(x1, uniform.pdf(x1, x.min(), x.max() - x.min()))
plt.title("Uniform Distribution")
plt.grid()


# Exponential Distribution
plt.subplot(2, 2, 3)
x2 = np.linspace(0, x.max(), 1000)
plt.plot(x2, expon.pdf(x2, scale=x.mean()))
plt.title("Exponential Distribution")
plt.grid()
plt.figure(figsize=(12, 8))

# Normal Distribution
x1 = np.linspace(x.min(), x.max(), 1000)
plt.subplot(2,2,1)
plt.plot(x1, norm.pdf(x1, x.mean(), x.std()))
plt.title("Normal Distribution")
plt.grid()


# Uniform Distribution
plt.subplot(2, 2, 2)
plt.plot(x1, uniform.pdf(x1, x.min(), x.max() - x.min()))
plt.title("Uniform Distribution")
plt.grid()


# Exponential Distribution
plt.subplot(2, 2, 3)
x2 = np.linspace(0, x.max(), 1000)
plt.plot(x2, expon.pdf(x2, scale=x.mean()))
plt.title("Exponential Distribution")
plt.grid()

plt.tight_layout()
plt.show()