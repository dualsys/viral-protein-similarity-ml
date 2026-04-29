import json
import os
import numpy as np
import joblib
from sklearn.preprocessing import LabelEncoder
from collections import Counter

# -----------------------------
# Configuration
# -----------------------------
INPUT_JSON = "../genomes/JSON/proteins.json"
OUTPUT_DIR = "features"

MAX_LEN = 500          # fixed length for one-hot encoding
MIN_SAMPLES = 100      # same threshold as KMer

AA_ALPHABET = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_INDEX = {aa: i for i, aa in enumerate(AA_ALPHABET)}

# -----------------------------
# Load protein data
# -----------------------------
with open(INPUT_JSON) as f:
    data = json.load(f)

print(f"Loaded {len(data)} protein sequences")

sequences = []
labels = []

for item in data:
    seq = item["sequence"].upper()
    fam = item["family"]

    sequences.append(seq)
    labels.append(fam)

# -----------------------------
# Initial label encoding
# -----------------------------
le = LabelEncoder()
y = le.fit_transform(labels)

print(f"Initial number of families: {len(le.classes_)}")

# -----------------------------
# One-hot encoding function
# -----------------------------
def one_hot_encode(sequence, max_len):
    """
    One-hot encode a protein sequence with padding/truncation.
    Output shape: (max_len * 20,)
    """
    x = np.zeros((max_len, len(AA_ALPHABET)), dtype=np.float32)

    for i, aa in enumerate(sequence[:max_len]):
        if aa in AA_TO_INDEX:
            x[i, AA_TO_INDEX[aa]] = 1.0

    return x.flatten()

# -----------------------------
# Build feature matrix
# -----------------------------
num_samples = len(sequences)
num_features = MAX_LEN * len(AA_ALPHABET)

X = np.zeros((num_samples, num_features), dtype=np.float32)

for i, seq in enumerate(sequences):
    X[i] = one_hot_encode(seq, MAX_LEN)

print(f"Feature matrix built: {X.shape}")

# -----------------------------
# Remove small classes (≤ MIN_SAMPLES)
# -----------------------------
class_counts = Counter(y)
valid_indices = [i for i, label in enumerate(y) if class_counts[label] > MIN_SAMPLES]

X = X[valid_indices]
y = y[valid_indices]

print(f"Removed classes with ≤ {MIN_SAMPLES} samples")
print(f"Remaining samples: {len(y)}")

# -----------------------------
# Re-encode labels (IMPORTANT)
# -----------------------------
labels_filtered = le.inverse_transform(y)
le = LabelEncoder()
y = le.fit_transform(labels_filtered)

print(f"Remaining families after filtering: {len(le.classes_)}")

# -----------------------------
# Create output directory
# -----------------------------
os.makedirs(OUTPUT_DIR, exist_ok=True)

# -----------------------------
# Save features and metadata
# -----------------------------
np.save(f"{OUTPUT_DIR}/X.npy", X)
np.save(f"{OUTPUT_DIR}/y.npy", y)
joblib.dump(le, f"{OUTPUT_DIR}/label_encoder.pkl")

# -----------------------------
# Final summary
# -----------------------------
print("\nOne-hot feature extraction complete")
print(f"Final X shape: {X.shape}")
print(f"Final y shape: {y.shape}")
print(f"Max sequence length: {MAX_LEN}")
print("Features saved to:", OUTPUT_DIR)
