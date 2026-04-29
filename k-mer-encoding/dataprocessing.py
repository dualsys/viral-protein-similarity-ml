import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_extraction.text import TfidfVectorizer

def preprocess_data_kmer(csv_dir, k=3, test_size=0.2):
    # Step 1: Load CSV files
    dataframes = []

    for file in os.listdir(csv_dir):
        if file.endswith(".csv"):
            file_path = os.path.join(csv_dir, file)
            df = pd.read_csv(file_path)
            df['family'] = file.split(".")[0]
            dataframes.append(df)

    df = pd.concat(dataframes, ignore_index=True)

    # Step 2: Clean sequences
    df['sequence'] = (
        df['sequence']
        .astype(str)
        .str.strip()
        .str.upper()
        .apply(lambda x: ''.join(char for char in x if char.isalpha()))
    )

    # ✅ Step 3: REMOVE rare families (CRITICAL)
    family_counts = df['family'].value_counts()
    valid_families = family_counts[family_counts >= 2].index

    removed = set(family_counts.index) - set(valid_families)
    if removed:
        print(f"Removed {len(removed)} families with <2 sequences")

    df = df[df['family'].isin(valid_families)]

    # Step 4: Encode labels (AFTER filtering)
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(df['family'])
    X = df['sequence']

    # Step 5: Stratified train-test split (now safe)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=42,
        stratify=y
    )

    # Step 6: k-mer TF-IDF encoding
    vectorizer = TfidfVectorizer(
        analyzer='char',
        ngram_range=(k, k)
    )

    X_train_encoded = vectorizer.fit_transform(X_train)
    X_test_encoded = vectorizer.transform(X_test)

    return X_train_encoded, X_test_encoded, y_train, y_test, label_encoder, vectorizer
