import os
import json
import time
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix
)

# -----------------------------
# Configuration
# -----------------------------
FEATURES_DIR = "features"
OUTPUT_DIR = "output_dt"

X_PATH = f"{FEATURES_DIR}/X.npy"
Y_PATH = f"{FEATURES_DIR}/y.npy"
LABEL_ENCODER_PATH = f"{FEATURES_DIR}/label_encoder.pkl"

MODEL_OUTPUT = f"{OUTPUT_DIR}/dt_kmer3_model.pkl"

# -----------------------------
# Create output directory
# -----------------------------
os.makedirs(OUTPUT_DIR, exist_ok=True)

# -----------------------------
# Load features
# -----------------------------
X = np.load(X_PATH)
y = np.load(Y_PATH)
le = joblib.load(LABEL_ENCODER_PATH)

print(f"Loaded X shape: {X.shape}")
print(f"Number of families: {len(set(y))}")

# -----------------------------
# Define Decision Tree
# -----------------------------
dt = DecisionTreeClassifier(
    criterion="gini",
    max_depth=20,        # IMPORTANT: limit depth
    min_samples_leaf=10, # reduce overfitting
    class_weight="balanced",
    random_state=42
)

# -----------------------------
# Cross-validation
# -----------------------------
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

cv_scores = cross_val_score(
    dt,
    X,
    y,
    cv=cv,
    scoring="balanced_accuracy"
)

print("\nDecision Tree CV Balanced Accuracy:")
print(cv_scores)
print("Mean:", cv_scores.mean())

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
# Train model (time it)
# -----------------------------
start = time.time()
dt.fit(X_train, y_train)
train_time = time.time() - start

# -----------------------------
# Evaluate
# -----------------------------
y_pred = dt.predict(X_test)

acc = accuracy_score(y_test, y_pred)
bal_acc = balanced_accuracy_score(y_test, y_pred)

print("\nTest Accuracy:", acc)
print("Test Balanced Accuracy:", bal_acc)
print("Training Time (s):", train_time)

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=le.inverse_transform(sorted(set(y_test))),
    zero_division=0
))

# -----------------------------
# Confusion Matrix
# -----------------------------
cm = confusion_matrix(y_test, y_pred, normalize="true")
families = le.inverse_transform(sorted(set(y_test)))
cm_df = pd.DataFrame(cm, index=families, columns=families)

# Save confusion matrix plot
plt.figure(figsize=(12, 10))
plt.imshow(cm_df.values)
plt.colorbar()
plt.xticks(range(len(families)), families, rotation=90)
plt.yticks(range(len(families)), families)
plt.title("Decision Tree – Normalized Confusion Matrix")
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/confusion_matrix.png", dpi=300)
plt.close()

# -----------------------------
# Save model
# -----------------------------
joblib.dump(dt, MODEL_OUTPUT)

print(f"\nDecision Tree model saved to {MODEL_OUTPUT}")
