import os
import time
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, train_test_split, cross_val_score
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
OUTPUT_DIR = "output"

X_PATH = f"{FEATURES_DIR}/X.npy"
Y_PATH = f"{FEATURES_DIR}/y.npy"
LABEL_ENCODER_PATH = f"{FEATURES_DIR}/label_encoder.pkl"

MODEL_PATH = f"{OUTPUT_DIR}/rf_onehot_model.pkl"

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

# Safety: replace NaNs (should not exist, but safe)
X = np.nan_to_num(X, nan=0.0)

print(f"Loaded X shape: {X.shape}")
print(f"Number of families: {len(np.unique(y))}")

# -----------------------------
# Random Forest model
# -----------------------------
rf = RandomForestClassifier(
    n_estimators=100, #300
    max_depth=20, #None
    n_jobs=-1,
    max_features="sqrt",
    class_weight="balanced",
    random_state=42
)

# -----------------------------
# Cross-validation
# -----------------------------
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

print("\nStratified 5-Fold Cross-Validation (Balanced Accuracy)")
cv_scores = cross_val_score(
    rf,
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
# Train model (timed)
# -----------------------------
start = time.time()
rf.fit(X_train, y_train)
train_time = time.time() - start

print(f"\nTraining Time (s): {train_time:.2f}")

# -----------------------------
# Evaluate on test set
# -----------------------------
y_pred = rf.predict(X_test)

acc = accuracy_score(y_test, y_pred)
bal_acc = balanced_accuracy_score(y_test, y_pred)

print("\nTest Set Evaluation")
print("Accuracy:", acc)
print("Balanced Accuracy:", bal_acc)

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

with open(f"{OUTPUT_DIR}/classification_report.txt", "w") as f:
    f.write(report)

# -----------------------------
# Confusion matrix (normalized)
# -----------------------------
cm = confusion_matrix(y_test, y_pred, normalize="true")
families = le.inverse_transform(sorted(np.unique(y_test)))

cm_df = pd.DataFrame(cm, index=families, columns=families)

plt.figure(figsize=(14, 12))
plt.imshow(cm_df.values)
plt.colorbar()
plt.xticks(range(len(families)), families, rotation=90)
plt.yticks(range(len(families)), families)
plt.title("One-Hot Random Forest – Normalized Confusion Matrix")
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/confusion_matrix.png", dpi=300)
plt.close()

# -----------------------------
# Save model
# -----------------------------
joblib.dump(rf, MODEL_PATH)
print(f"\nModel saved as {MODEL_PATH}")
