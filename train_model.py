import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# Load processed dataset
data = pd.read_csv("model/hand_landmarks.csv")

# Separate features and labels
X = data.drop("label", axis=1)
y = data["label"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Create AI model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# Train model
model.fit(X_train, y_train)

# Test model
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("Model training completed!")
print("Accuracy:", accuracy * 100, "%")
with open("model/accuracy.txt", "w") as file:
    file.write(f"{accuracy * 100:.2f}")
print(classification_report(y_test, predictions))

# Save trained model
os.makedirs("model", exist_ok=True)
joblib.dump(model, "model/sign_model.pkl")

print("Model saved successfully!")