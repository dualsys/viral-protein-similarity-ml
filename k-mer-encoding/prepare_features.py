import json
import numpy as np
from collections import Counter
from sklearn.preprocessing import LabelEncoder
import joblib

# -----------------------------
# Configuration
# -----------------------------
INPUT_JSON = "proteins_kmer3.json"
K = 3

OUTPUT_X = "features/X.npy"
OUTPUT_Y = "features/y.npy"
OUTPUT_KMER_INDEX = "features/kmer_index.json"
OUTPUT_LABEL_ENCODER = "features/label_encoder.pkl"

# -----------------------------
# Load data
# -----------------------------
with open(INPUT_JSON) as f:
    data = json.load(f)

print(f"Loaded {len(data)} sequences")

# -----------------------------
# Build global k-mer vocabulary
# -----------------------------
kmer_set = set()
for record in data:
    kmer_set.update(record["kmer_3_freq"].keys())

kmer_list = sorted(kmer_set)
kmer_index = {kmer: i for i, kmer in enumerate(kmer_list)}

print(f"Total unique {K}-mers: {len(kmer_list)}")

# -----------------------------
# Build feature matrix X and labels y
# -----------------------------
X = np.zeros((len(data), len(kmer_list)), dtype=np.float32)
labels = []

for i, record in enumerate(data):
    for kmer, count in record["kmer_3_freq"].items():
        X[i, kmer_index[kmer]] = count
    labels.append(record["family"])

# -----------------------------
# Encode labels
# -----------------------------
le = LabelEncoder()
y = le.fit_transform(labels)

# -----------------------------
# Remove singleton classes
# -----------------------------
class_counts = Counter(y)
valid_indices = [i for i, label in enumerate(y) if class_counts[label] > 100]

X = X[valid_indices]
y = y[valid_indices]

print(f"Remaining samples after removing singletons: {len(y)}")
print(f"Remaining families: {len(set(y))}")

# -----------------------------
# Optional: Normalize k-mer counts
# -----------------------------
X = X / X.sum(axis=1, keepdims=True)

# -----------------------------
# Save outputs
# -----------------------------
np.save(OUTPUT_X, X)
np.save(OUTPUT_Y, y)

with open(OUTPUT_KMER_INDEX, "w") as f:
    json.dump(kmer_index, f, indent=2)

joblib.dump(le, OUTPUT_LABEL_ENCODER)

print("\nFeature preparation completed successfully.")
print(f"Saved: {OUTPUT_X}, {OUTPUT_Y}, {OUTPUT_KMER_INDEX}, {OUTPUT_LABEL_ENCODER}")
