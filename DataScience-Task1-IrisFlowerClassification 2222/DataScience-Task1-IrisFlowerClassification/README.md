# Iris Flower Classification

**Oasis Infobyte Summer Internship Program (OIBSIP) — Data Science Track, Task 1**

## Objective
Train and compare machine learning models to classify iris flowers into *Setosa*, *Versicolor*, or *Virginica* from four physical measurements (sepal length, sepal width, petal length, petal width).

## Tech Stack
Python · pandas · scikit-learn · matplotlib · seaborn · Jupyter Notebook

## Dataset
The built-in scikit-learn Iris dataset — 150 samples, 3 balanced classes (50 each), 4 numeric features, no missing values, no external download required.

## Approach
1. **EDA** — shape, dtypes, missing-value check, duplicate-row check, descriptive statistics, class balance.
2. **Visualization** — pairplot, per-feature boxplots by species, and a feature correlation heatmap.
3. **Feature selection** — a one-way ANOVA F-test (`f_classif`) confirms petal length and petal width are far more discriminative than the sepal measurements.
4. **Train/test split** — stratified 80/20 split (120 train / 30 test).
5. **Models** — Logistic Regression, K-Nearest Neighbors (k chosen via 5-fold CV on the training set only), and Random Forest, each wrapped in a `Pipeline` with `StandardScaler`.
6. **Evaluation** — accuracy, confusion matrix, and classification report per model, plus 5-fold cross-validation for a more robust estimate than a single test split.

## Results

| Model | Test Accuracy | CV Mean Accuracy | CV Std |
|---|---|---|---|
| K-Nearest Neighbors | 93.3% | **96.7%** | ±1.7% |
| Logistic Regression | 93.3% | 95.8% | ±2.6% |
| Random Forest | 90.0% | 95.0% | ±3.1% |

**Best model: K-Nearest Neighbors (k = 3).** It ties Logistic Regression on the single test split, but wins on cross-validation — both the highest mean accuracy and the lowest fold-to-fold variance, making it the most consistently reliable of the three. Every model's mistakes fall on the versicolor/virginica boundary; setosa is never confused with the other two. Random Forest's feature importances and the ANOVA F-test independently agree that petal length and petal width account for most of the predictive power.

## Sample Visualizations

![Pairwise feature relationships by species](outputs/01_pairplot.png)

![Confusion matrices for all three models](outputs/05_confusion_matrices.png)

![Test vs. cross-validation accuracy comparison](outputs/06_model_comparison.png)

Full set of charts (boxplots, correlation heatmap, KNN k-selection curve, feature importance) is in [`outputs/`](outputs/).

## Repository Structure
```
DataScience-Task1-IrisFlowerClassification/
├── Iris_Flower_Classification.ipynb   # full analysis, runs top-to-bottom with zero errors
├── outputs/                           # charts exported from the notebook
│   ├── 01_pairplot.png
│   ├── 02_boxplots.png
│   ├── 03_correlation_heatmap.png
│   ├── 04_knn_k_selection.png
│   ├── 05_confusion_matrices.png
│   ├── 06_model_comparison.png
│   └── 07_feature_importance.png
└── README.md
```

## How to Run
```bash
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
jupyter notebook Iris_Flower_Classification.ipynb
```
Run all cells top-to-bottom — no external data download is required.

## Author
**Agbabiaka Omotayo Lucas**
Data Science Track — OIBSIP
