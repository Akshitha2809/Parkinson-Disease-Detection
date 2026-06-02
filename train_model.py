import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib
import os

# Create model directory if it doesn't exist
os.makedirs("model", exist_ok=True)

# Load dataset
try:
    data = pd.read_csv("dataset/parkinsons.csv")
except FileNotFoundError:
    print("Error: dataset/parkinsons.csv not found!")
    exit()

# Separate features and target
X = data.drop(['status'], axis=1)
y = data['status']

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

# Create model
model = RandomForestClassifier(random_state=42)

# Train model
model.fit(X_train, y_train)

# Test model
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("Model Accuracy:", accuracy)

# Save trained model
joblib.dump(model, "model/trained_model.pkl")

print("Model saved successfully!")