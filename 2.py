import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

df=sns.load_dataset('iris')

print("Mean:")
print(df.mean(numeric_only=True))

print("\nMedian:")
print(df.median(numeric_only=True))

print("\nMode:")
print(df.mode())

print("\nStandard Deviation:")
print(df.std(numeric_only=True))

print("\nVariance:")
print(df.var(numeric_only=True))

print("\nCovariance:")
print(df.cov(numeric_only=True))

print("\nCorrelation:")
print(df.corr(numeric_only=True))
print(df.skew(numeric_only=True))
plt.figure(figsize=(10,5))
sns.boxplot(data=df)
plt.show()

features = [
    'sepal_length',
    'sepal_width',
    'petal_length',
    'petal_width'
]


for i, feature in enumerate(features):
    plt.subplot(2, 2, i + 1)
    sns.histplot(df[feature], kde=True)
    plt.title("Distribution of {feature}")

plt.tight_layout()
plt.show()
plt.figure(figsize=(8, 5))

sns.barplot(
    data=df,
    x='species',
    y='sepal_width',
    color='pink'
)

plt.title('Average Sepal Width by Species')
plt.xlabel('Species')
plt.ylabel('Sepal Width')
plt.show()
sns.histplot(df['sepal_width'])
plt.show()
sns.histplot(df['sepal_length'])
plt.show()
sns.histplot(df['petal_length'])
plt.show()
sns.histplot(df['petal_width'])
plt.show()
sns.pairplot(df, hue='species')
plt.show()  
sns.violinplot(data=df, x='species', y='sepal_length')
plt.show()
sns.violinplot(data=df, x='species', y='sepal_width')
plt.show()


x = df['sepal_length']
y = np.exp(x)

plt.figure(figsize=(8, 5))
plt.scatter(x, y, color='green')

plt.title('Exponential Transformation of Sepal Length')
plt.xlabel('Sepal Length')
plt.ylabel('exp(Sepal Length)')
plt.grid(True)

plt.show()



plt.figure(figsize=(8, 6))

correlation = df.corr(numeric_only=True)

sns.heatmap(
    correlation,
    annot=True,
    cmap='coolwarm',
    linewidths=0.5
)

plt.title('Correlation Heatmap of Iris Dataset')
plt.show()