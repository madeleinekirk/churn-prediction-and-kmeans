# Customer Churn Prediction & K-Means Image Compression

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/madeleinekirk/churn-prediction-and-kmeans/blob/main/churn_prediction_and_kmeans.ipynb)
![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-pipelines-orange)
![License: MIT](https://img.shields.io/badge/License-MIT-green)

Two end-to-end machine-learning workflows in one notebook:

1. **Supervised learning:** predicting telecom customer churn with **Logistic Regression** and **Gaussian Naive Bayes**, comparing two missing-data strategies under **stratified 5-fold cross-validation**.
2. **Unsupervised learning:** a **from-scratch NumPy implementation of k-means** used for color-quantization **image compression**, with a sweep over *k* scored by WCSS, between-cluster variance, Calinski–Harabasz, PSNR and runtime.

<p align="center">
  <img src="assets/model_comparison.png" width="48%" alt="Logistic Regression vs Naive Bayes, 5-fold CV metrics">
  <img src="assets/original_vs_k8.png" width="48%" alt="Original image vs k-means compressed image with 8 colors">
</p>

---

## Highlights

- **Leak-free preprocessing:** imputation, scaling and one-hot encoding live inside a scikit-learn `Pipeline` / `ColumnTransformer`, so they are re-fit on each training fold.
- **Controlled comparison of imputation strategies** (median/mode vs. constant defaults + dropping a redundant feature) across two model families.
- **Class imbalance handled** (26.5% churners) with `class_weight="balanced"`; results reported as mean ± std across folds.
- **k-means written from scratch:** vectorized nearest-centroid assignment, mean update, empty-cluster handling and a centroid-shift convergence test, with no `sklearn.cluster.KMeans`.
- **Model selection for *k*** from five complementary views: elbow/WCSS, between-cluster variance, Calinski–Harabasz, PSNR and runtime, plus side-by-side visual checks.

## Part 1: Customer churn prediction

**Dataset:** [IBM Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn), with 7,043 customers, 19 predictive features (demographics, services, contract and billing) and a binary `Churn` target (26.5% positive).

```mermaid
flowchart LR
    A[Raw CSV] --> B[Clean: TotalCharges text to numeric<br/>drop customerID, map Churn to 0/1]
    B --> C{Missing-data strategy}
    C -->|A| D[Median numeric / mode categorical<br/>45 features]
    C -->|B| E[Drop TotalCharges, constant fill<br/>44 features]
    D --> F[StandardScaler + OneHotEncoder]
    E --> F
    F --> G[Logistic Regression<br/>class_weight=balanced]
    F --> H[Gaussian Naive Bayes]
    G --> I[Stratified 5-fold CV<br/>Acc / Prec / Recall / F1 / ROC-AUC]
    H --> I
```

### Results (stratified 5-fold CV, mean ± std)

| Model | Strategy | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| Logistic Regression | A (median/mode) | 0.7457 ± 0.0054 | 0.5134 ± 0.0068 | **0.8015** ± 0.0155 | 0.6258 ± 0.0089 | **0.8449** ± 0.0135 |
| **Logistic Regression** | **B (defaults + drop)** | **0.7501** ± 0.0085 | **0.5190** ± 0.0107 | 0.7956 ± 0.0212 | **0.6282** ± 0.0137 | 0.8431 ± 0.0137 |
| Gaussian Naive Bayes | A (median/mode) | 0.6942 ± 0.0069 | 0.4585 ± 0.0074 | 0.8432 ± 0.0218 | 0.5940 ± 0.0107 | 0.8182 ± 0.0135 |
| Gaussian Naive Bayes | B (defaults + drop) | 0.6922 ± 0.0072 | 0.4570 ± 0.0075 | **0.8502** ± 0.0214 | 0.5944 ± 0.0103 | 0.8175 ± 0.0131 |

On a stratified 80/20 hold-out split, Logistic Regression (Strategy B) caught **290 of 374 churners (77.5% recall)** at 50.7% precision and 74.0% accuracy.

<p align="center">
  <img src="assets/confusion_matrix_logreg.png" width="40%" alt="Confusion matrix, Logistic Regression hold-out">
  <img src="assets/roc_logreg.png" width="40%" alt="ROC curve, Logistic Regression">
</p>

**Takeaways**
- Logistic Regression beats Naive Bayes on accuracy, precision, F1 and ROC-AUC (≈0.84 vs ≈0.82). Naive Bayes reaches slightly higher recall but with many more false positives, which fits its independence assumption clashing with correlated features such as `tenure`, `MonthlyCharges` and `TotalCharges`.
- The two preprocessing strategies land within one standard deviation of each other. Dropping `TotalCharges` costs essentially nothing, which confirms it is largely redundant with `tenure × MonthlyCharges`.
- With balanced class weights the model is tuned toward **recall**: it flags most at-risk customers, which suits a retention campaign where a missed churner costs more than an unneeded offer.

## Part 2: Image compression with k-means (from scratch)

Each pixel of a 128×128 RGB image (16,384 pixels) is treated as a point in 3-D color space. k-means finds *k* representative colors, and every pixel is replaced by its centroid. With *k* = 8 each pixel needs a 3-bit palette index instead of 24 bits of RGB.

```text
init:   pick k random pixels as centroids (seeded)
repeat: assign each pixel to nearest centroid   (vectorized squared Euclidean distance)
        move each centroid to the mean of its pixels (re-seed empty clusters)
until:  centroid shift < tol  or  max_iter reached
```

### Choosing *k*

| k | WCSS | Between-cluster var. | Calinski–Harabasz |
|---|---|---|---|
| 2 | 74.2 M | 188.4 M | 41,623 |
| 4 | 29.3 M | 233.3 M | **43,528** |
| 6 | 19.4 M | 243.2 M | 41,068 |
| **8** | **15.6 M** | **247.0 M** | **36,918** |
| 10 | 12.5 M | 250.1 M | 36,395 |
| 16 | 8.0 M | 254.6 M | 34,705 |
| 32 | 4.6 M | 258.0 M | 29,322 |

Going from *k* = 2 to *k* = 8 cuts within-cluster error by **79%**, and gains flatten after that. PSNR climbs from about 16 dB at *k* = 2 to about 23 dB at *k* = 8 and about 28 dB at *k* = 32 (read from the saved plot), while runtime keeps growing with *k*. *k* = 8 was chosen as the best trade-off between fidelity, palette size and compute. Side-by-side, *k* = 8 and *k* = 9 are visually indistinguishable.

<p align="center">
  <img src="assets/kmeans_wcss_elbow.png" width="32%" alt="WCSS elbow plot">
  <img src="assets/kmeans_psnr.png" width="32%" alt="PSNR vs k">
  <img src="assets/kmeans_calinski_harabasz.png" width="32%" alt="Calinski-Harabasz vs k">
</p>

![Compressed images for each k](assets/compressed_k_grid.png)

## Repository structure

```
.
├── churn_prediction_and_kmeans.ipynb   # full analysis with saved outputs
├── assets/                             # figures exported from the notebook
├── requirements.txt
├── LICENSE
└── README.md
```

## Getting started

**Colab (easiest):** click the badge above, then upload `WA_Fn-UseC_-Telco-Customer-Churn.csv` and an image named `test_image.png` to `/content` and choose *Runtime → Run all*.

**Locally:**

```bash
git clone https://github.com/madeleinekirk/churn-prediction-and-kmeans.git
cd churn-prediction-and-kmeans
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
mkdir data
# Put WA_Fn-UseC_-Telco-Customer-Churn.csv (from Kaggle) and any RGB image named test_image.png in ./data
jupyter notebook churn_prediction_and_kmeans.ipynb
```

The notebook uses `/content` when it exists (Colab) and falls back to `./data` otherwise. Data files are not included in this repository (see *Data*).

## Data

- **Telco Customer Churn:** IBM sample dataset, available on [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn). It is not redistributed here, so download it from the source and follow its terms.
- **Test image:** a 128×128 RGB image. It is not included, so any small photo named `test_image.png` will work.

## Limitations & next steps

- **ROC curves** in the notebook are plotted from models fit and scored on the full dataset (in-sample), so they are optimistic. The cross-validated ROC-AUC in the table is the reliable number.
- **Strategy B's constant-fill step is effectively a no-op.** After cleaning, the only missing values are 11 blanks in `TotalCharges`, which Strategy B drops. In practice the comparison is "median-impute `TotalCharges`" vs. "drop `TotalCharges`".
- Decision thresholds were left at 0.5. Tuning the threshold on precision-recall, or adding tree-based models (Random Forest, Gradient Boosting) and SHAP explanations, would be natural next steps.
- k-means uses a single random initialization. k-means++ seeding, multiple restarts and error bars across seeds would make the choice of *k* more robust, and evaluating in a perceptual color space (CIELAB) would better match visual quality.
- The empty-cluster fallback uses an unseeded `np.random` call, so runs that hit an empty cluster are not fully reproducible.

## License

Code is released under the [MIT License](LICENSE). Datasets belong to their respective owners.
