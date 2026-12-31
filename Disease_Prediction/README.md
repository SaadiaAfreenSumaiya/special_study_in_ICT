# Disease Prediction using Machine Learning

This project predicts whether a breast tumor is malignant or benign from measurements of cell nuclei. It compares three classification models and reports accuracy, precision, recall, F1-score and ROC-AUC.

## Dataset

Breast Cancer Wisconsin (Diagnostic), loaded directly from scikit-learn with `load_breast_cancer`.

- 569 samples, 30 numeric features (mean, standard error and "worst" value of 10 measurements such as radius, texture and concavity)
- Target: malignant (212 samples) or benign (357 samples)
- No missing values and no duplicate rows

## Repository structure

```
.
├── disease_prediction.ipynb   # full notebook, commented, with outputs
├── requirements.txt
├── README.md
└── results/                   # saved figures and the metrics table
    ├── 01_class_distribution.png
    ├── 02_correlation_heatmap.png
    ├── 03_target_correlation.png
    ├── 04_model_comparison.png
    ├── 05_confusion_matrices.png
    ├── 06_roc_curves.png
    ├── 07_feature_importance.png
    └── model_comparison.csv
```

## How to run

```bash
pip install -r requirements.txt
jupyter notebook disease_prediction.ipynb
```

Then run all cells. The figures are written to `results/`. No download is needed since the data comes with scikit-learn.

## Phase A: Preprocessing

1. Loaded the data as a pandas DataFrame and checked for missing values and duplicates (none found).
2. Looked at class balance. The data is about 63% benign and 37% malignant, so it is a bit imbalanced but not badly.
3. Plotted the feature correlation heatmap. Many features are strongly correlated with each other (for example radius, perimeter and area), which is expected since they describe the same thing in different ways.
4. Split the data 80/20 into train and test sets with `stratify=y` so both sets keep the same class ratio (`random_state=42`).
5. Scaled the features with `StandardScaler`, fitted on the training set only so no information from the test set leaks in.

## Phase B: Models

| Model | Settings |
|---|---|
| Logistic Regression | `max_iter=1000` |
| Random Forest | `n_estimators=200` |
| SVM | RBF kernel, default C and gamma |

All models use `random_state=42` where applicable. I also ran 5-fold stratified cross-validation on the training set as a sanity check (F1 for the malignant class: Logistic Regression 0.970, SVM 0.956, Random Forest 0.950).

## Phase C: Evaluation

Malignant is treated as the positive class, because missing a cancer case is the worse mistake. Scores below are on the held-out test set (114 samples).

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.9825 | 0.9762 | 0.9762 | 0.9762 | 0.9954 |
| Random Forest | 0.9561 | 0.9512 | 0.9286 | 0.9398 | 0.9932 |
| SVM (RBF) | 0.9825 | 0.9762 | 0.9762 | 0.9762 | 0.9950 |

![Model comparison](results/04_model_comparison.png)
![Confusion matrices](results/05_confusion_matrices.png)
![ROC curves](results/06_roc_curves.png)

## Findings

- Logistic Regression and SVM did equally well on the test set. Each missed one malignant tumor and raised one false alarm out of 114 samples.
- Random Forest scored a little lower, with 3 missed malignant cases. With a test set this small, that gap is only two or three predictions, so I would not claim it is a real difference.
- The simple linear model matching the more complex ones suggests the two classes are close to linearly separable in this feature space.
- The most important Random Forest features were worst perimeter, worst area, worst concave points, mean concave points and worst radius. These are all size and shape measurements, which fits the idea that malignant nuclei tend to be larger and more irregular.

## Limitations

- Small dataset (569 rows). Results would be more reliable with repeated cross-validation or a larger dataset.
- I did not tune hyperparameters, so the models may be able to do slightly better.
- This is a learning project. It is not a medical tool and should not be used for diagnosis.

