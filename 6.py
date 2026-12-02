import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Set styling for plots
sns.set(style="whitegrid")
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

iris = load_iris()
X = pd.DataFrame(iris.data, columns=iris.feature_names)
y = pd.Series(iris.target, name="target")
target_names = iris.target_names
feature_x = "sepal length (cm)"
feature_y = "sepal width (cm)"
X2 = X[[feature_x, feature_y]].values

# Train-test split for main evaluation
X_train2, X_test2, y_train2, y_test2 = train_test_split(
    X2, y, test_size=0.25, random_state=42, stratify=y
)
scaler2 = StandardScaler()
X_train2_s = scaler2.fit_transform(X_train2)
X_test2_s = scaler2.transform(X_test2)

def plot_decision_boundary(clf, X_s, y_true, title):
    # Create mesh grid
    x_min, x_max = X_s[:, 0].min() - 1, X_s[:, 0].max() + 1
    y_min, y_max = X_s[:, 1].min() - 1, X_s[:, 1].max() + 1
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 300),
                         np.linspace(y_min, y_max, 300))
    grid = np.c_[xx.ravel(), yy.ravel()]
    Z = clf.predict(grid)
    Z = Z.reshape(xx.shape)
    
    plt.figure(figsize=(8, 6))
    plt.contourf(xx, yy, Z, alpha=0.3)
    scatter = plt.scatter(X_s[:, 0], X_s[:, 1], c=y_true, edgecolor='k', s=60)
    plt.xlabel(feature_x + " (standardized)")
    plt.ylabel(feature_y + " (standardized)")
    plt.title(title)
    
    handles, _ = scatter.legend_elements()
    plt.legend(list(handles), target_names, title="Classes")
    plt.show()
k_values_to_plot = [1, 3, 9]
for k in k_values_to_plot:
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train2_s, y_train2)
    y_pred = knn.predict(X_test2_s)
    acc = accuracy_score(y_test2, y_pred)
    print(f"k = {k} | Test Accuracy = {acc:.3f}")
    plot_decision_boundary(
        knn, 
        np.vstack([X_train2_s, X_test2_s]),
        np.hstack([y_train2, y_test2]),
        title=f"KNN decision boundary (k={k}) - Test acc={acc:.3f}"
    )
    
    print("Confusion Matrix:")
    print(confusion_matrix(y_test2, y_pred))
    print(classification_report(y_test2, y_pred, target_names=target_names))
    print("-" * 60)
X_s_all = StandardScaler().fit_transform(X2)  # scale all for consistent CV
k_list = list(range(1, 31))
cv_scores = []

for k in k_list:
    knn_cv = KNeighborsClassifier(n_neighbors=k)
    # 5-fold CV accuracy
    scores = cross_val_score(knn_cv, X_s_all, y, cv=5, scoring='accuracy')
    cv_scores.append(scores.mean())

# Plot accuracy vs k
plt.figure(figsize=(8, 5))
plt.plot(k_list, cv_scores, marker='o')
plt.xlabel("k (number of neighbors)")
plt.ylabel("Cross-validated Accuracy")
plt.title("KNN: Accuracy vs k (5-fold CV)")
plt.xticks(k_list)
plt.grid(True)
plt.show()

best_k = k_list[int(np.argmax(cv_scores))]
print(f"Best k (by 5-fold CV) = {best_k}, CV Accuracy = {max(cv_scores):.3f}")

X_full = X.values
X_train_full, X_test_full, y_train_full, y_test_full = train_test_split(
    X_full, y, test_size=0.25, random_state=42, stratify=y
)

scaler_full = StandardScaler()
X_train_full_s = scaler_full.fit_transform(X_train_full)
X_test_full_s = scaler_full.transform(X_test_full)

knn_best = KNeighborsClassifier(n_neighbors=best_k)
knn_best.fit(X_train_full_s, y_train_full)
y_pred_full = knn_best.predict(X_test_full_s)
final_acc = accuracy_score(y_test_full, y_pred_full)

print(f"Final test accuracy on all features with k={best_k}: {final_acc:.3f}")
print("Final Confusion Matrix (all features):")
print(confusion_matrix(y_test_full, y_pred_full))
print(classification_report(y_test_full, y_pred_full, target_names=target_names))
