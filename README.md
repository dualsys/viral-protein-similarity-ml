# 🧬 Alignment-Free Viral Protein Sequence Similarity Using Machine Learning

This repository provides a machine learning-based, alignment-free framework for viral protein sequence similarity analysis using **k-mer** and **one-hot encoding** techniques.

---

## 📌 Overview

The rapid growth of viral sequence data requires efficient methods for similarity analysis. Traditional alignment-based methods such as BLAST are computationally expensive. This project proposes an **alignment-free approach** that transforms protein sequences into numerical representations and applies machine learning models for classification and similarity detection.

---

## 🚀 Features

* k-mer (k=3) based feature extraction
* One-hot encoding of protein sequences
* Machine learning models:

  * Random Forest (RF)
  * k-Nearest Neighbors (k-NN)
  * Decision Tree (DT)
* Centroid-based similarity analysis
* Comparative analysis between k-mer and one-hot representations

---

## 📂 Project Structure

```text id="struct01"
.
├── k-mer-encoding/
│   ├── prepare_features.py
│   ├── train_random_forest.py
│   ├── train_knn.py
│   ├── train_decision_tree.py
│   ├── predict_family.py
│
├── one-hot-encoding/
│   ├── prepare_features_onehot.py
│   ├── train_model.py
│   ├── train_knn.py
│   ├── train_decision_tree.py
│   ├── predict_all_models.py
│
├── requirements.txt
├── .gitignore
└── README.md
```

---

## ⚙️ Requirements

Make sure you have Python 3.8+ installed.

Install dependencies using:

```bash id="install01"
pip install -r requirements.txt
```

---

## 📦 Python Dependencies

Equivalent pip installation:

```bash id="install02"
pip install numpy scikit-learn joblib
```

---

## 🔄 Workflow

1. **Data Preparation**

   * Convert FASTA files to JSON format

2. **Feature Extraction**

   * k-mer frequency encoding
   * One-hot encoding

3. **Model Training**

   * Train RF, k-NN, and DT models

4. **Prediction**

   * Predict viral family

5. **Similarity Analysis**

   * Compute centroid-based cosine similarity

---

## ▶️ Usage

### Step 1: Prepare Features

```bash id="run01"
python k-mer-encoding/prepare_features.py
```

or

```bash id="run02"
python one-hot-encoding/prepare_features_onehot.py
```

---

### Step 2: Train Models

```bash id="run03"
python k-mer-encoding/train_random_forest.py
python k-mer-encoding/train_knn.py
python k-mer-encoding/train_decision_tree.py
```

---

### Step 3: Prediction

```bash id="run04"
python k-mer-encoding/predict_family.py
```

---

## 📊 Results Summary

* k-mer representation achieved ~96.9% accuracy
* One-hot encoding achieved ~90–94% accuracy
* k-NN and Random Forest performed best
* Decision Tree showed limited performance

---

## ⚠️ Notes

* Large files such as `.npy` and `.pkl` are excluded from the repository
* Users must regenerate features using the provided scripts
* Ensure correct dataset paths before execution

---

## 🔬 Research Context

This work is part of ongoing research in **machine learning for viral protein sequence analysis** and may support downstream applications such as:

* Viral classification
* Sequence similarity analysis
* Preliminary insights for drug repurposing

---

## 👨‍🔬 Authors and Affiliations

**Ahmed AlShahab**
📧 [dualsysco@gmail.com](mailto:dualsysco@gmail.com)

**Dr. Vaishali A. Chavan**
📧 [vaishalichavan0605@gmail.com](mailto:vaishalichavan0605@gmail.com)

**Affiliation:**
Dr. G. Y. Pathrikar College of Computer Science and IT
MGM University, Chhatrapati Sambhajinagar

---

## 📜 License

MIT License

---

## 📎 Citation

If you use this work, please cite the associated research paper.

---
