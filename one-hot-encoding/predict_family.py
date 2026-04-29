import joblib
import numpy as np

# -----------------------------
# Configuration
# -----------------------------
FEATURES_DIR = "features"

X_PATH = f"{FEATURES_DIR}/X.npy"
Y_PATH = f"{FEATURES_DIR}/y.npy"
LABEL_ENCODER_PATH = f"{FEATURES_DIR}/label_encoder.pkl"

TOP_K = 5
MAX_LEN = 500
EPS = 1e-12

AA_ALPHABET = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_INDEX = {aa: i for i, aa in enumerate(AA_ALPHABET)}

# -----------------------------
# Load metadata
# -----------------------------
X = np.load(X_PATH)
y = np.load(Y_PATH)
le = joblib.load(LABEL_ENCODER_PATH)

num_features = X.shape[1]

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

    if norm > EPS:
        family_centroids[label] = centroid
        family_norms[label] = norm

print(f"Usable family centroids: {len(family_centroids)}")

# -----------------------------
# One-hot encoding
# -----------------------------
def sequence_to_onehot(sequence, max_len=500):
    sequence = sequence.upper().replace("\n", "").replace(" ", "")

    x = np.zeros((max_len, len(AA_ALPHABET)), dtype=np.float64)

    for i, aa in enumerate(sequence[:max_len]):
        if aa in AA_TO_INDEX:
            x[i, AA_TO_INDEX[aa]] = 1.0

    return x.flatten()

# -----------------------------
# Cosine similarity (safe)
# -----------------------------
def cosine_sim_safe(a, b, norm_b):
    norm_a = np.linalg.norm(a)
    if norm_a < EPS:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))

# -----------------------------
# Prediction
# -----------------------------
def predict_similar_families(sequence, top_k=5):
    x = sequence_to_onehot(sequence, MAX_LEN)

    similarities = []

    for label, centroid in family_centroids.items():
        sim = cosine_sim_safe(x, centroid, family_norms[label])
        family = le.inverse_transform([label])[0]
        similarities.append((family, sim))

    similarities.sort(key=lambda x: x[1], reverse=True)

    # remove top (self)
    similarities = similarities[1: top_k + 1]

    return similarities

# -----------------------------
# Inspect within group
# -----------------------------
def inspect_within_genus(sequence, keyword):
    x = sequence_to_onehot(sequence, MAX_LEN)

    results = []

    for label, centroid in family_centroids.items():
        family = le.inverse_transform([label])[0]

        if keyword.lower() not in family.lower():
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

    print("\nSimilarity within Mastadenoviruses:")
    print("----------------------------------------------------")

    results = inspect_within_genus(sequence, "mastadenovirus")

    for family, score in results:
        print(f"{family:45s}  similarity={score:.4f}")