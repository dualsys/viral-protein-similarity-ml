# DNA Sequence Classification using K-mer and One-Hot Encoding

This repository contains implementations of machine learning pipelines for DNA sequence classification using two different encoding strategies:

* **K-mer encoding**
* **One-hot encoding**

We compare multiple models including Decision Trees, KNN, and Random Forest across both feature representations.

---

## 📁 Project Structure

```
.
├── k-mer-encoding
│   ├── dataprocessing.py
│   ├── preprocessing.py
│   ├── prepare_features.py
│   ├── train_model.py
│   ├── train_decision_tree.py
│   ├── train_knn.py
│   ├── predict_family.py
│   ├── features/
│   ├── output_dt/
│   ├── output_knn/
│   └── output_rf/
│
└── one-hot-encoding
    ├── prepare_features_onehot.py
    ├── train_model.py
    ├── train_decision_tree.py
    ├── train_knn.py
    ├── predict_family.py
    ├── predict_all_models.py
    ├── features/
    ├── output_dt/
    ├── output_knn/
    └── rm_output/
```

---

## ⚙️ Features

* DNA sequence preprocessing pipelines
* Feature extraction using:

  * K-mer frequency encoding
  * One-hot encoding
* Model training:

  * Decision Tree
  * K-Nearest Neighbors (KNN)
  * Random Forest
* Evaluation outputs:

  * Confusion matrices
  * Accuracy reports
  * Cross-validation results

---

## 🚀 How to Run

### 1. Clone the repository

```bash
git clone https://github.com/your-username/your-repo-name.git
cd your-repo-name
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

*(If `requirements.txt` is not provided, install: `numpy`, `pandas`, `scikit-learn`, `matplotlib`.)*

---

### 3. Run K-mer pipeline

```bash
cd k-mer-encoding
python prepare_features.py
python train_model.py
```

---

### 4. Run One-hot pipeline

```bash
cd one-hot-encoding
python prepare_features_onehot.py
python train_model.py
```

---

## 📊 Outputs

Each model generates results in its respective folder:

* `output_dt/` → Decision Tree results
* `output_knn/` → KNN results
* `output_rf/` → Random Forest results
* `rm_output/` → One-hot Random Model outputs

Outputs include:

* Confusion matrices
* Accuracy logs
* Classification reports

---

## ❗ What is NOT included

To keep the repository lightweight and reproducible, the following are **not included**:

* ❌ Raw DNA sequence datasets
* ❌ Large intermediate datasets
* ❌ Pre-trained model files
* ❌ Full experimental logs

---

## 🔁 Reproducibility

You can reproduce the results by:

1. Providing your own labeled DNA sequence dataset
2. Running preprocessing scripts
3. Generating features (K-mer or One-hot)
4. Training models using the provided scripts

The pipeline is modular and can be adapted to other biological sequence classification tasks.

---

## 👥 Authors

**Ahmed AlShahab**
📧 [dualsysco@gmail.com](mailto:dualsysco@gmail.com)

**Dr. Vaishali A. Chavan**
📧 [vaishalichavan0605@gmail.com](mailto:vaishalichavan0605@gmail.com)

**Dr. G. Y. Pathrikar College of Computer Science and IT**
MGM University, Chhatrapati Sambhajinagar

---

## 📜 License

This project is open-source and available under the MIT License.

---

## 🤝 Contributions

Contributions, issues, and feature requests are welcome!
