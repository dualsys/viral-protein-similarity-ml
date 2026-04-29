import os
import json
import time
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    top_k_accuracy_score
)

# -----------------------------
# Configuration
# -----------------------------
FEATURES_DIR = "features"
OUTPUT_DIR = "output"

X_PATH = f"{FEATURES_DIR}/X.npy"
Y_PATH = f"{FEATURES_DIR}/y.npy"
KMER_INDEX_PATH = f"{FEATURES_DIR}/kmer_index.json"
LABEL_ENCODER_PATH = f"{FEATURES_DIR}/label_encoder.pkl"

MODEL_OUTPUT = f"{OUTPUT_DIR}/rf_kmer3_model.pkl"

CV_RESULTS_TXT = f"{OUTPUT_DIR}/cross_validation.txt"
TEST_RESULTS_TXT = f"{OUTPUT_DIR}/test_results.txt"
PER_FAMILY_TXT = f"{OUTPUT_DIR}/per_family_accuracy.txt"
CONF_MATRIX_PNG = f"{OUTPUT_DIR}/confusion_matrix.png"

# -----------------------------
# Create output directory
# -----------------------------
os.makedirs(OUTPUT_DIR, exist_ok=True)

# -----------------------------
# Load features
# -----------------------------
X = np.load(X_PATH)
y = np.load(Y_PATH)

with open(KMER_INDEX_PATH) as f:
    kmer_index = json.load(f)

le = joblib.load(LABEL_ENCODER_PATH)

print(f"Loaded X shape: {X.shape}")
print(f"Number of families: {len(set(y))}")

# -----------------------------
# Define model
# -----------------------------
rf = RandomForestClassifier(
    n_estimators=300,
    n_jobs=-1,
    random_state=42,
    class_weight="balanced"
)

# -----------------------------
# Stratified Cross-Validation
# -----------------------------
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

cv_scores = cross_val_score(
    rf,
    X,
    y,
    cv=cv,
    scoring="balanced_accuracy"
)

with open(CV_RESULTS_TXT, "w") as f:
    f.write("Stratified 5-Fold Cross-Validation\n")
    f.write("Metric: Balanced Accuracy\n")
    f.write("---------------------------------\n")
    for i, score in enumerate(cv_scores, 1):
        f.write(f"Fold {i}: {score:.4f}\n")
    f.write(f"\nMean Balanced Accuracy: {cv_scores.mean():.4f}\n")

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
# Train model (TIME LOGGING)
# -----------------------------
start_time = time.time()
rf.fit(X_train, y_train)
training_time = time.time() - start_time

# -----------------------------
# Evaluate on test set
# -----------------------------
y_pred = rf.predict(X_test)
y_prob = rf.predict_proba(X_test)

acc = accuracy_score(y_test, y_pred)
bal_acc = balanced_accuracy_score(y_test, y_pred)

# Top-k accuracy (important for "similar family" objective)
top3_acc = top_k_accuracy_score(y_test, y_prob, k=3)

report = classification_report(
    y_test,
    y_pred,
    target_names=le.inverse_transform(sorted(set(y_test)))
)

with open(TEST_RESULTS_TXT, "w") as f:
    f.write("Final Test Set Evaluation\n")
    f.write("-------------------------\n")
    f.write(f"Accuracy: {acc:.4f}\n")
    f.write(f"Balanced Accuracy: {bal_acc:.4f}\n")
    f.write(f"Top-3 Accuracy: {top3_acc:.4f}\n")
    f.write(f"Training Time (seconds): {training_time:.2f}\n\n")
    f.write("Classification Report:\n")
    f.write(report)

# -----------------------------
# Confusion Matrix
# -----------------------------
cm = confusion_matrix(y_test, y_pred, normalize="true")
family_names = le.inverse_transform(sorted(set(y_test)))
cm_df = pd.DataFrame(cm, index=family_names, columns=family_names)

# Per-family accuracy
with open(PER_FAMILY_TXT, "w") as f:
    f.write("Per-Family Accuracy\n")
    f.write("-------------------\n")
    for family, acc in zip(cm_df.index, np.diag(cm_df.values)):
        f.write(f"{family}: {acc:.4f}\n")

# -----------------------------
# Plot Confusion Matrix
# -----------------------------
plt.figure(figsize=(12, 10))
plt.imshow(cm_df.values)
plt.colorbar()
plt.xticks(range(len(family_names)), family_names, rotation=90)
plt.yticks(range(len(family_names)), family_names)
plt.title("Normalized Confusion Matrix")
plt.xlabel("Predicted Family")
plt.ylabel("True Family")
plt.tight_layout()
plt.savefig(CONF_MATRIX_PNG, dpi=300)
plt.close()

# -----------------------------
# Save trained model
# -----------------------------
joblib.dump(rf, MODEL_OUTPUT)

print("\nTraining completed successfully.")
print(f"Training time: {training_time:.2f} seconds")
print(f"All outputs saved in '{OUTPUT_DIR}/'")
