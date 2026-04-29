import os
import time
import joblib
import numpy as np

from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report
)

# -----------------------------
# Configuration
# -----------------------------
FEATURES_DIR = "features"
OUTPUT_DIR = "output_knn"

X_PATH = f"{FEATURES_DIR}/X.npy"
Y_PATH = f"{FEATURES_DIR}/y.npy"
LABEL_ENCODER_PATH = f"{FEATURES_DIR}/label_encoder.pkl"

K = 5   # number of neighbors (start small)

# -----------------------------
# Setup
# -----------------------------
os.makedirs(OUTPUT_DIR, exist_ok=True)

X = np.load(X_PATH)
y = np.load(Y_PATH)
X = np.nan_to_num(X, nan=0.0)
le = joblib.load(LABEL_ENCODER_PATH)

print(f"Loaded X shape: {X.shape}")
print(f"Number of families: {len(np.unique(y))}")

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
# Define k-NN
# -----------------------------
knn = KNeighborsClassifier(
    n_neighbors=K,
    metric="cosine",
    algorithm="brute",
    weights="distance"
)

# -----------------------------
# Train (timed)
# -----------------------------
start = time.time()
knn.fit(X_train, y_train)
train_time = time.time() - start

print(f"Training time (s): {train_time:.2f}")

# -----------------------------
# Predict
# -----------------------------
start = time.time()
y_pred = knn.predict(X_test)
pred_time = time.time() - start

print(f"Prediction time (s): {pred_time:.2f}")

# -----------------------------
# Evaluation
# -----------------------------
acc = accuracy_score(y_test, y_pred)
bal_acc = balanced_accuracy_score(y_test, y_pred)

print("\nTest Accuracy:", acc)
print("Test Balanced Accuracy:", bal_acc)

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=le.inverse_transform(sorted(set(y_test))),
    zero_division=0
))

# -----------------------------
# Save model
# -----------------------------
joblib.dump(knn, f"{OUTPUT_DIR}/knn_kmer3_model.pkl")
print(f"\nModel saved to {OUTPUT_DIR}/knn_kmer3_model.pkl")
