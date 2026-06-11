# Iris Flower Decision Tree Classifier 
## This is a notebook for training a Decision Tree Classifier for prediciting the species of Iris flowers depending on their petal and sepal dimensions. There are 3 different species of Iris we require the model to determine, (Setosa, Versicolor, and Virginica). The workflow comprises of loading the dataset, creating a train / test split, training the decision tree model, and evaluating its performance.                                                                                

from sklearn.datasets import load_iris
iris = load_iris()
X = iris.data
y = iris.target
print(iris.feature_names, iris.target_names)

from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2, random_state=42)

from sklearn.tree import DecisionTreeClassifier
model = DecisionTreeClassifier(random_state = 42)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("Predictions:", y_pred[:5])
print("Predictions:", y_test[:5])

print()

from sklearn.metrics import accuracy_score
accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)

print()

from sklearn.metrics import confusion_matrix
matrix = confusion_matrix(y_test, y_pred)
print("Confusion Matrix:")
for row in matrix: 
    print(row)

import matplotlib.pyplot as plt
import joblib
import os

os.makedirs("outputs", exist_ok=True)

plt.imshow(matrix, cmap="Spectral")
plt.title("Confusion Matrix")
plt.colorbar()

for i in range(len(matrix)):
    for j in range(len(matrix[i])):
        plt.text(j, i, matrix[i][j], ha="center", va="center", color="black", fontsize=12, fontweight="bold")

plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.tight_layout()
plt.savefig("outputs/confusion_matrix.png")
plt.close()

joblib.dump(model, "outputs/iris_model.joblib")

print()

from sklearn.metrics import classification_report
class_rep = classification_report(y_test, y_pred)
print(f"Classification Report:\n{class_rep}")

print()

print(f"Feature Importances:\n{model.feature_importances_}")

print()

from sklearn.tree import export_text
print(f"Tree Visualisation:\n{export_text(model, feature_names=iris.feature_names)}")

# Markdown 
## The Decision Tree Classifier performed exceptionally well on this dataset, achieving 100% accuracy on the test set. As can be seen from the feature importance results, petal length is the more dominant of the features for classification, petal width and sepal width play a small part in determining the species and sepal length is completely ignored. This aligns with known patterns in the Iris dataset, where petal measurements are known to provide the clearest separation between species.
