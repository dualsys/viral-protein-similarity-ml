import json
import joblib
import numpy as np
from collections import Counter

# -----------------------------
# Configuration
# -----------------------------
FEATURES_DIR = "features"

KMER_INDEX_PATH = f"{FEATURES_DIR}/kmer_index.json"
LABEL_ENCODER_PATH = f"{FEATURES_DIR}/label_encoder.pkl"
X_PATH = f"{FEATURES_DIR}/X.npy"
Y_PATH = f"{FEATURES_DIR}/y.npy"

K = 3
TOP_K = 5
EPS = 1e-12   # numerical safety

# -----------------------------
# Load metadata
# -----------------------------
with open(KMER_INDEX_PATH) as f:
    kmer_index = json.load(f)

le = joblib.load(LABEL_ENCODER_PATH)
X = np.load(X_PATH)
y = np.load(Y_PATH)

num_features = len(kmer_index)

print("Metadata loaded successfully.")
print(f"Number of families: {len(le.classes_)}")

# -----------------------------
# Build family centroids
# -----------------------------
family_centroids = {}
family_norms = {}

for label in np.unique(y):
    centroid = X[y == label].mean(axis=0)
    norm = np.linalg.norm(centroid)

    # Skip empty / degenerate centroids
    if norm > EPS:
        family_centroids[label] = centroid
        family_norms[label] = norm

print(f"Usable family centroids: {len(family_centroids)}")

# -----------------------------
# Helper functions
# -----------------------------
def sequence_to_kmer_vector(sequence, k=3):
    """
    Convert protein sequence to normalized k-mer frequency vector
    """
    sequence = sequence.upper().replace("\n", "").replace(" ", "")
    x = np.zeros(num_features, dtype=np.float64)

    for i in range(len(sequence) - k + 1):
        kmer = sequence[i:i+k]
        if kmer in kmer_index:
            x[kmer_index[kmer]] += 1

    norm = np.linalg.norm(x)
    if norm > EPS:
        x /= norm

    return x


def cosine_sim_safe(a, b, norm_b):
    """
    Safe cosine similarity: avoids NaN
    """
    norm_a = np.linalg.norm(a)
    if norm_a < EPS:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


def predict_similar_families(sequence, top_k=5):
    """
    Predict similar (not identical) virus families
    using cosine similarity in k-mer space
    """
    x = sequence_to_kmer_vector(sequence)

    similarities = []

    for label, centroid in family_centroids.items():
        sim = cosine_sim_safe(x, centroid, family_norms[label])
        family = le.inverse_transform([label])[0]
        similarities.append((family, sim))

    # Sort by similarity
    similarities.sort(key=lambda x: x[1], reverse=True)

    # Drop top family (self-match)
    similarities = similarities[1: top_k + 1]

    return similarities
def inspect_within_genus(sequence, genus_keyword):
    """
    Inspect similarity within a specific genus/family group
    (for exploratory analysis only)
    """
    x = sequence_to_kmer_vector(sequence)

    results = []

    for label, centroid in family_centroids.items():
        family = le.inverse_transform([label])[0]

        if genus_keyword.lower() not in family.lower():
            continue

        sim = cosine_sim_safe(x, centroid, family_norms[label])
        results.append((family, sim))

    results.sort(key=lambda x: x[1], reverse=True)
    return results

# -----------------------------
# Example usage
# -----------------------------
if __name__ == "__main__":

    sequence = """
    MSLQGIHLSDLSYKHAILKESQYTIKRDVGTTTAVTPSSLQQEITLLCGEILYAKHADYK
    YAAEIGIQYISTALGSERVQQILRNSGSEVQVVLTRTYSLGKIKNNKGEDLQMLDIHGVE
    KSWVEEIDKEARKTMATLLKESSGNIPQNQRPSAPDTPIILLCVGALIFTKLASTIEVGL
    ETTVRRANRVLSDALKRYPRMDIPKIARSFYDLFEQKVYHRSLFIEYGKALGSSSTGSKA
    ESLFVNIFMQAYGAGQTMLRWGVIARSSNNIMLGHVSVQAELKQVTEVYDLVREMGPESG
    LLHLRQSPKAGLLSLANCPNFASVVLGNASGLGIIGMYRGRVPNTELFSAAESYAKSLKE
    SNKINFSSLGLTDEEKEAAEHFLNVSDDSQNDYE
    """

    predictions = predict_similar_families(sequence, TOP_K)

    print("\nMost similar virus families (excluding same family):")
    print("----------------------------------------------------")
    for family, score in predictions:
        print(f"{family:45s}  similarity={score:.4f}")

    print("\nSimilarity within Mastadenoviruses (for inspection):")
    print("----------------------------------------------------")

    mastadeno_results = inspect_within_genus(sequence, "mastadenovirus")

    for family, score in mastadeno_results:
        print(f"{family:45s}  similarity={score:.4f}")

