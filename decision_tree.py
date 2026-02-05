import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Load dataset
data = pd.read_csv("bank.csv")

print("Dataset Loaded Successfully!")
print("Shape of dataset:", data.shape)
print("\nFirst 5 Rows:\n")
print(data.head())

# Convert target to binary
data["deposit"] = data["deposit"].map({"yes": 1, "no": 0})

# Separate features and target
X = data.drop("deposit", axis=1)
y = data["deposit"]

# One-Hot Encoding for ALL categorical columns
X = pd.get_dummies(X, drop_first=True)

print("\nData Encoding Completed!")
print("Total Features after encoding:", X.shape[1])

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\nTraining and Testing Data Prepared!")

# Decision Tree model
model = DecisionTreeClassifier(max_depth=5, random_state=42)
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Evaluation
print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# Plot Decision Tree
plt.figure(figsize=(25, 12))
plot_tree(
    model,
    feature_names=X.columns,
    class_names=["No", "Yes"],
    filled=True
)
plt.show()
