import json
from collections import Counter

def generate_kmers(sequence, k=3):
    return [sequence[i:i+k] for i in range(len(sequence) - k + 1)]

def kmer_frequency(sequence, k=3):
    return dict(Counter(generate_kmers(sequence, k)))

# load data
with open("../genomes/JSON/proteins.json") as f:
    data = json.load(f)

processed_data = []

for record in data:
    processed_data.append({
        "family": record["family"],
        "id": record["id"],
        "kmer_3_freq": kmer_frequency(record["sequence"], k=3)
    })

# save processed data
with open("proteins_kmer3.json", "w") as f:
    json.dump(processed_data, f, indent=2)

print("3-mer preprocessing completed.")
