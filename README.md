# Machine Learning Laboratory Practical 
# Submitted by Siddharth Dey - 26201325

Three from-scratch implementations (NumPy/Python), with sklearn used for supporting utilities and benchmarking.

## Contents

| Notebook | Task | Dataset |
|---|---|---|
| `easy.ipynb` | Classification — predict whether an ad is clicked, using logistic regression trained by gradient descent | `advertising_1.csv` |
| `moderate.ipynb` | Clustering — K-Means on four flower measurements plus a petal-area proxy feature, k = 2 to 5 | `Iris.csv` |
| `hard.ipynb` | Clustering — K-Means on scaled features vs. PCA (90% variance retained), plus a spending/income ratio feature, k = 2 to 6 over three seeds | `Mall_Customers.csv` |

- Each notebook contains its own EDA (dimensions, types, missingness,
  target analysis, univariate/bivariate plots, correlation heatmap),
  preprocessing justification, and a short written interpretation of
  findings and limitations, per the assignment's mandatory EDA and
  evaluation requirements.

## Setup
Required packages:
```
numpy pandas matplotlib seaborn scikit-learn
```

## Notebook summaries

### 1. `easy.ipynb` — Logistic Regression (Classification)

- Logistic regression implemented from scratch with gradient descent
  (sigmoid activation, binary cross-entropy loss).
- Positive class: **1 = clicked**.
- Candidate feature sets (base vs. with engineered time-of-day/week/month
  features) compared by 5-fold stratified CV before choosing a final model.
- Test metrics: accuracy, precision, recall, F1, ROC-AUC, confusion matrix,
  compared against a majority-class baseline.
- sklearn's unregularized `LogisticRegression` used only as the required
  benchmark for the gradient-descent implementation.

### 2. `moderate.ipynb` — K-Means Clustering (Iris)

- K-Means implemented from scratch (random initialization, 20 restarts,
  lowest-inertia run kept).
- Features: the four standard measurements + an engineered petal-area
  proxy (length × width), all standardized.
- k = 2 to 5 compared by inertia and silhouette score; cluster profiles
  reported in original (cm) units.
- `Species` is used only for a post-hoc check, never for fitting or
  choosing k.

### 3. `hard.ipynb` — K-Means Clustering (Mall Customers)

- Same from-scratch K-Means class as above.
- Engineered feature: spending score / income ratio (zero-income rows
  handled safely).
- Compares K-Means on (a) scaled numeric features and (b) PCA components
  retaining ≥ 90% variance, for k = 2 to 6.
- Stability checked across three seeds via inertia/silhouette variation and
  the Adjusted Rand Index between seeds.
