import numpy as np
import pandas as pd
# ===== FIX: Import load_iris explicitly =====
from sklearn.datasets import load_iris 
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

# ===== 1. Load the dataset directly via Scikit-Learn =====
iris = load_iris()

# Build the DataFrame from the built-in data
data_frame = pd.DataFrame(
    iris.data,
    columns=[
        'sepal_length',
        'sepal_width',
        'petal_length',
        'petal_width'
    ]
)
data_frame['species'] = [iris.target_names[i] for i in iris.target]

# Preview dataset information
print("--- Dataset Preview ---")
print(data_frame.head())
print("\nOriginal Dataset Shape:", data_frame.shape)

# Convert first 4 columns to numeric, coercing any errors to NaN (safety check)
data_frame.iloc[:, 0:4] = data_frame.iloc[:, 0:4].apply(pd.to_numeric, errors='coerce')
data_frame.dropna(inplace=True)

# ===== 2. Prepare data =====
data_matrix = data_frame.iloc[:, 0:4].values
labels = data_frame['species'].values

# Encode class labels
label_encoder = LabelEncoder()
new_labels = label_encoder.fit_transform(labels)

# ===== 3. Split data into training and testing sets =====
X_train, X_test, y_train, y_test = train_test_split(
    data_matrix, new_labels, test_size=0.3, random_state=42
)

# ===== 4. Train Decision Tree Classifier =====
Decision_Tree = DecisionTreeClassifier(criterion='entropy', random_state=42)
Decision_Tree.fit(X_train, y_train)

# ===== 5. Predict and Evaluate =====
y_predicted = Decision_Tree.predict(X_test)
accuracy = accuracy_score(y_test, y_predicted)

# ===== 6. Print metrics =====
print("\n========== MODEL PERFORMANCE ==========")
print(f"Accuracy: {accuracy:.3f}\n")

conf_matrix = confusion_matrix(y_test, y_predicted)
print("Confusion Matrix:\n", conf_matrix)

print("\nClassification Report:\n")
print(classification_report(y_test, y_predicted, target_names=label_encoder.classes_))

# ===== 7. Plot Decision Tree =====
plt.figure(figsize=(20, 12))
plot_tree(
    Decision_Tree,
    filled=True,
    rounded=True,
    fontsize=10,
    feature_names=data_frame.columns[0:4],
    class_names=label_encoder.classes_,
    proportion=True,
    precision=2
)
plt.title("Decision Tree for Iris Dataset", fontsize=16)
plt.show()

# ===== 8. Visual Confusion Matrix =====
disp = ConfusionMatrixDisplay(
    confusion_matrix=conf_matrix,
    display_labels=label_encoder.classes_
)
disp.plot(cmap='Blues')
plt.title("Confusion Matrix (Visual)")
plt.show()
