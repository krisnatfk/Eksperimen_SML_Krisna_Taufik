# Eksperimen SML - Krisna Taufik

Repository ini berisi eksperimen awal dan otomatisasi preprocessing untuk submission Dicoding **Membangun Sistem Machine Learning**.

## Dataset

Dataset yang digunakan adalah Breast Cancer Wisconsin Diagnostic Dataset dalam format CSV. Target klasifikasi adalah `diagnosis`:
- `0`: malignant
- `1`: benign

## Struktur

```text
Eksperimen_SML_Krisna_Taufik
├── breast_cancer_raw/
│   └── breast_cancer_raw.csv
├── preprocessing/
│   ├── Eksperimen_Krisna_Taufik.ipynb
│   ├── automate_Krisna_Taufik.py
│   └── breast_cancer_preprocessing/
│       ├── train_preprocessed.csv
│       ├── test_preprocessed.csv
│       └── full_preprocessed.csv
├── .github/workflows/preprocessing.yml
└── requirements.txt
```

## Cara menjalankan

```bash
pip install -r requirements.txt
cd preprocessing
python automate_Krisna_Taufik.py
```
