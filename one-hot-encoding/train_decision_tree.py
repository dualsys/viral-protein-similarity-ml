import os
import time
import joblib
import numpy as np

from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report
)

# -----------------------------
# Configuration
# -----------------------------
FEATURES_DIR = "features"
OUTPUT_DIR = "output_dt"

X_PATH = f"{FEATURES_DIR}/X.npy"
Y_PATH = f"{FEATURES_DIR}/y.npy"
LABEL_ENCODER_PATH = f"{FEATURES_DIR}/label_encoder.pkl"

MODEL_PATH = f"{OUTPUT_DIR}/dt_onehot_model.pkl"
LOG_FILE = f"{OUTPUT_DIR}/metrics.txt"

# -----------------------------
# Create output directory
# -----------------------------
os.makedirs(OUTPUT_DIR, exist_ok=True)

# -----------------------------
# Load data
# -----------------------------
X = np.load(X_PATH)
y = np.load(Y_PATH)
le = joblib.load(LABEL_ENCODER_PATH)

X = np.nan_to_num(X, nan=0.0)

print(f"Loaded X shape: {X.shape}")
print(f"Number of families: {len(np.unique(y))}")

# -----------------------------
# Define Decision Tree
# -----------------------------
dt = DecisionTreeClassifier(
    criterion="gini",
    max_depth=20,          # IMPORTANT: control complexity
    min_samples_leaf=10,   # prevent overfitting
    class_weight="balanced",
    random_state=42
)

# -----------------------------
# Cross-validation
# -----------------------------
print("\nRunning Stratified 3-Fold Cross-Validation...")

cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

cv_scores = cross_val_score(
    dt,
    X,
    y,
    cv=cv,
    scoring="balanced_accuracy",
    n_jobs=-1
)

print("Balanced Accuracy per fold:", cv_scores)
print("Mean Balanced Accuracy:", cv_scores.mean())

# -----------------------------
# Train / Test split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# -----------------------------
# Train model
# -----------------------------
start_train = time.time()
dt.fit(X_train, y_train)
train_time = time.time() - start_train

print(f"\nTraining time (s): {train_time:.2f}")

# -----------------------------
# Predict
# -----------------------------
start_pred = time.time()
y_pred = dt.predict(X_test)
pred_time = time.time() - start_pred

print(f"Prediction time (s): {pred_time:.2f}")

# -----------------------------
# Evaluation
# -----------------------------
acc = accuracy_score(y_test, y_pred)
bal_acc = balanced_accuracy_score(y_test, y_pred)

print("\nTest Accuracy:", acc)
print("Test Balanced Accuracy:", bal_acc)

# -----------------------------
# Classification report
# -----------------------------
report = classification_report(
    y_test,
    y_pred,
    target_names=le.inverse_transform(sorted(np.unique(y_test))),
    zero_division=0
)

print("\nClassification Report:\n")
print(report)

# -----------------------------
# Save metrics
# -----------------------------
with open(LOG_FILE, "w") as f:
    f.write("=== Decision Tree OneHot Results ===\n\n")

    f.write("Cross-validation (Balanced Accuracy):\n")
    f.write(f"{cv_scores}\n")
    f.write(f"Mean: {cv_scores.mean()}\n\n")

    f.write(f"Train time (s): {train_time:.2f}\n")
    f.write(f"Prediction time (s): {pred_time:.2f}\n\n")

    f.write(f"Test Accuracy: {acc}\n")
    f.write(f"Test Balanced Accuracy: {bal_acc}\n\n")

    f.write("Classification Report:\n")
    f.write(report)

# -----------------------------
# Save model
# -----------------------------
joblib.dump(dt, MODEL_PATH)

print(f"\nModel saved to {MODEL_PATH}")
print(f"Metrics saved to {LOG_FILE}")