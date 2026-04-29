import joblib
import numpy as np
import datetime

# -----------------------------
# Configuration
# -----------------------------
FEATURES_DIR = "features"

RF_MODEL_PATH = "output/rf_onehot_model.pkl"
KNN_MODEL_PATH = "output_knn/knn_onehot_model.pkl"
DT_MODEL_PATH = "output_dt/dt_onehot_model.pkl"

X_PATH = f"{FEATURES_DIR}/X.npy"
Y_PATH = f"{FEATURES_DIR}/y.npy"
LABEL_ENCODER_PATH = f"{FEATURES_DIR}/label_encoder.pkl"

TOP_K = 5
MAX_LEN = 500
EPS = 1e-12

OUTPUT_FILE = f"predictions_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"

AA_ALPHABET = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_INDEX = {aa: i for i, aa in enumerate(AA_ALPHABET)}

# -----------------------------
# Load models
# -----------------------------
rf = joblib.load(RF_MODEL_PATH)
knn = joblib.load(KNN_MODEL_PATH)
dt = joblib.load(DT_MODEL_PATH)

# -----------------------------
# Load metadata
# -----------------------------
X = np.load(X_PATH)
y = np.load(Y_PATH)
le = joblib.load(LABEL_ENCODER_PATH)

print("All models loaded successfully.")
print(f"Number of families: {len(le.classes_)}")

# -----------------------------
# Build centroids (for similarity)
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
def sequence_to_onehot(sequence):
    sequence = sequence.upper().replace("\n", "").replace(" ", "")

    x = np.zeros((MAX_LEN, len(AA_ALPHABET)), dtype=np.float64)

    for i, aa in enumerate(sequence[:MAX_LEN]):
        if aa in AA_TO_INDEX:
            x[i, AA_TO_INDEX[aa]] = 1.0

    return x.flatten()

# -----------------------------
# Cosine similarity
# -----------------------------
def cosine_sim_safe(a, b, norm_b):
    norm_a = np.linalg.norm(a)
    if norm_a < EPS:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))

# -----------------------------
# RF prediction
# -----------------------------
def predict_rf(x):
    probs = rf.predict_proba([x])[0]
    top_idx = np.argsort(probs)[::-1][:TOP_K]
    return [(le.inverse_transform([i])[0], probs[i]) for i in top_idx]

# -----------------------------
# k-NN prediction
# -----------------------------
def predict_knn(x):
    probs = knn.predict_proba([x])[0]
    top_idx = np.argsort(probs)[::-1][:TOP_K]
    return [(le.inverse_transform([i])[0], probs[i]) for i in top_idx]

# -----------------------------
# Decision Tree prediction (WITH PROBABILITY)
# -----------------------------
def predict_dt(x):
    probs = dt.predict_proba([x])[0]
    top_idx = np.argsort(probs)[::-1][:TOP_K]
    return [(le.inverse_transform([i])[0], probs[i]) for i in top_idx]

# -----------------------------
# Similarity prediction
# -----------------------------
def predict_similarity(x):
    results = []

    for label, centroid in family_centroids.items():
        sim = cosine_sim_safe(x, centroid, family_norms[label])
        family = le.inverse_transform([label])[0]
        results.append((family, sim))

    results.sort(key=lambda x: x[1], reverse=True)

    return results[1: TOP_K + 1]

# -----------------------------
# MAIN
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

    x = sequence_to_onehot(sequence)

    lines = []
    lines.append("=== Prediction Results ===\n")
    lines.append(f"Timestamp: {datetime.datetime.now()}\n\n")

    # -----------------------------
    # Random Forest
    # -----------------------------
    print("\n=== Random Forest ===")
    lines.append("=== Random Forest ===\n")

    for fam, prob in predict_rf(x):
        line = f"{fam:45s}  {prob:.4f}"
        print(line)
        lines.append(line + "\n")

    # -----------------------------
    # k-NN
    # -----------------------------
    print("\n=== k-NN ===")
    lines.append("\n=== k-NN ===\n")

    for fam, prob in predict_knn(x):
        line = f"{fam:45s}  {prob:.4f}"
        print(line)
        lines.append(line + "\n")

    # -----------------------------
    # Decision Tree (NOW WITH %)
    # -----------------------------
    print("\n=== Decision Tree ===")
    lines.append("\n=== Decision Tree ===\n")

    for fam, prob in predict_dt(x):
        line = f"{fam:45s}  {prob:.4f}"
        print(line)
        lines.append(line + "\n")

    # -----------------------------
    # Similarity
    # -----------------------------
    print("\n=== Similarity (Centroid) ===")
    lines.append("\n=== Similarity (Centroid) ===\n")

    for fam, sim in predict_similarity(x):
        line = f"{fam:45s}  similarity={sim:.4f}"
        print(line)
        lines.append(line + "\n")

    # -----------------------------
    # Save file
    # -----------------------------
    with open(OUTPUT_FILE, "w") as f:
        f.writelines(lines)

    print(f"\nPredictions saved to {OUTPUT_FILE}")