# 3MTT-Airline-Satisfaction-Random-Forest

## Project Overview

This project builds a **Random Forest Classifier** to predict airline passenger satisfaction using the `Invistico_Airline.csv` dataset (129,880 records, 22 features). The model uses a rigorous **three-way train/validation/test split** with `PredefinedSplit` to prevent hyperparameter leakage during `GridSearchCV` tuning, and is benchmarked against a single Decision Tree baseline to demonstrate the variance-reduction benefits of ensemble averaging.

The analysis identifies **Inflight Entertainment** as the top satisfaction driver (importance = 0.199), followed by **Seat Comfort** (0.142) and **Ease of Online Booking** (0.079), providing a prioritized investment roadmap for airline management.

---

## Dataset Description

| Attribute | Detail |
|---|---|
| **Source** | `Invistico_Airline.csv` |
| **Records** | 129,880 |
| **Features** | 22 (18 ordinal service ratings, 2 delay metrics, 1 age, 1 flight distance) |
| **Target** | `satisfaction` (binary: satisfied / dissatisfied) |
| **Missing Values** | 393 in `Arrival Delay in Minutes` (imputed with median) |
| **Categorical Features** | `Customer Type`, `Type of Travel`, `Class` (LabelEncoder) |

### Feature Encoding Mappings

| Feature | Encoding |
|---|---|
| `Customer Type` | Loyal Customer = 1, Disloyal Customer = 0 |
| `Type of Travel` | Business travel = 0, Personal Travel = 1 |
| `Class` | Business = 2, Eco = 0, Eco Plus = 1 |
| `satisfaction` | satisfied = 1, dissatisfied = 0 |

---

## Environment Setup

```bash
pip install pandas numpy scikit-learn seaborn matplotlib
```

**Python Version:** 3.12+  
**Key Dependencies:** scikit-learn (RandomForestClassifier, GridSearchCV, PredefinedSplit), seaborn, matplotlib

---

## Three-Way Split Architecture

| Partition | Samples | Proportion | Purpose |
|---|---|---|---|
| **Training** | 77,928 | 60% | Model parameter fitting |
| **Validation** | 25,976 | 20% | Hyperparameter selection (via PredefinedSplit) |
| **Test** | 25,976 | 20% | Final unbiased evaluation (touched once) |

The `PredefinedSplit` maps training and validation blocks into a single fold, ensuring `GridSearchCV` scores each configuration exclusively on the validation set — zero leakage onto the test data.

---

## Best Hyperparameters (GridSearchCV + PredefinedSplit)

| Hyperparameter | Optimal Value | Purpose |
|---|---|---|
| `n_estimators` | 300 | More trees reduce variance through ensemble averaging; 300 provides robust convergence |
| `max_depth` | None | Individual trees grow to full depth; variance is controlled by ensemble averaging, not depth restriction |
| `min_samples_leaf` | 1 | Allows fine-grained splits; overfitting risk is mitigated by the averaging mechanism |

**Best Validation F1-score:** 0.9606  
**Grid Size:** 27 configurations (3 × 3 × 3)

---

## Top Feature Importance Rankings

| Rank | Feature | Importance |
|---|---|---|
| 1 | Inflight entertainment | 0.1994 |
| 2 | Seat comfort | 0.1422 |
| 3 | Ease of Online booking | 0.0787 |
| 4 | Online support | 0.0629 |
| 5 | Leg room service | 0.0452 |
| 6 | Food and drink | 0.0433 |
| 7 | On-board service | 0.0424 |
| 8 | Customer Type | 0.0411 |
| 9 | Flight Distance | 0.0397 |
| 10 | Online boarding | 0.0362 |

> The Random Forest distributes importance more evenly than a single Decision Tree, capturing multiple satisfaction pathways simultaneously rather than concentrating on one dominant feature.

---

## Final Performance Metrics

| Metric | Score |
|---|---|
| **Accuracy** | 0.9563 |
| **Precision (Satisfied)** | 0.9692 |
| **Recall (Satisfied)** | 0.9504 |
| **F1-score (Satisfied)** | 0.9597 |
| **F1-score (Macro)** | 0.9560 |

### Confusion Matrix (Test Set: 25,976 samples)

|  | Predicted Dissatisfied | Predicted Satisfied |
|---|---|---|
| **Actual Dissatisfied** | 11,330 (TN) | 429 (FP) |
| **Actual Satisfied** | 705 (FN) | 13,512 (TP) |

---

## Decision Tree vs. Random Forest: Side-by-Side Comparison

| Metric | Decision Tree | Random Forest | Difference |
|---|---|---|---|
| **Train Accuracy** | 0.9657 | 1.0000 | — |
| **Test Accuracy** | 0.9402 | **0.9563** | **+1.61pp** |
| **Overfit Gap (Train−Test)** | 0.0254 | 0.0437 | — |
| **Test F1 (Satisfied)** | 0.9448 | **0.9597** | **+0.0149** |
| **Test Precision (Satisfied)** | 0.9554 | **0.9692** | **+0.0138** |
| **Test Recall (Satisfied)** | 0.9345 | **0.9504** | **+0.0159** |
| **Test F1 (Macro)** | 0.9398 | **0.9560** | **+0.0162** |
| **False Positives** | 622 | **429** | **−193** |
| **False Negatives** | 931 | **705** | **−226** |

### Key Takeaways

- **Overfitting Reduction:** The Random Forest's individual trees are fully grown (train accuracy = 100%), yet the ensemble achieves **higher test accuracy** (95.63% vs 94.02%) because averaging cancels out individual trees' overfitted components. The Decision Tree's lower overfit gap (2.54% vs 4.37%) is misleading — it reflects underfitting (train accuracy 96.57%), not better generalization.

- **Baseline Accuracy Improvement:** The Random Forest improves test accuracy by **1.61 percentage points** over the Decision Tree, correctly classifying 418 additional passengers in the test set.

- **F1-score Enhancement:** The F1-score for the satisfied class improves from 0.9448 to 0.9597 (+0.0149), driven by simultaneous gains in both precision and recall. This means fewer satisfied passengers are missed and fewer dissatisfied passengers are falsely flagged as satisfied.

- **Practical Impact:** On a fleet carrying 25,976 passengers, the Random Forest identifies **193 more truly dissatisfied passengers** (429 FP vs 622 FP) — passengers who would otherwise be excluded from service recovery programs and could defect to competitors.

---

## Project Files

```
3MTT-Airline-Satisfaction-Random-Forest/
├── random_forest_airline.ipynb    # Complete analysis notebook
├── README.md                      # This file
├── rf_confusion_matrix.png        # Confusion matrix heatmap
├── rf_feature_importances.png     # Feature importance bar chart
└── Invistico_Airline.csv          # Source dataset
```

---

## Methodology

1. **Data Ingestion & Cleaning:** Loaded 129,880 records; imputed 393 missing `Arrival Delay in Minutes` with median; label-encoded 3 categorical features.
2. **Three-Way Split:** 60/20/20 train/validation/test partition with stratified sampling and `PredefinedSplit` for leakage-free tuning.
3. **Hyperparameter Tuning:** `GridSearchCV` over 27 configurations with `PredefinedSplit`, scoring on F1 (satisfied class).
4. **Final Model:** Fitted `RandomForestClassifier(n_estimators=300, max_depth=None, min_samples_leaf=1)` on full development set.
5. **Evaluation:** Confusion matrix, F1-score, precision, recall on untouched test set.
6. **Baseline Comparison:** Decision Tree (max_depth=20, min_samples_leaf=2, min_samples_split=20) on same splits for controlled comparison.

---

*3MTT Data Science & AI Program – Random Forest Classification Project*
