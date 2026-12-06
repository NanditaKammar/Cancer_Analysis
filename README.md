# Breast Cancer Wisconsin — Diagnosis & Prognosis

Machine-learning analysis of the two classic University of Wisconsin breast-cancer datasets:

| Notebook | Question | Data |
|---|---|---|
| `Cancer Diagnostic.ipynb` | Is a tumour **benign or malignant**? | [WDBC](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic), 569 tumours |
| `Cancer Prognostic.ipynb` | Will the cancer **come back** after surgery, and **when**? | [WPBC](https://archive.ics.uci.edu/dataset/16/breast+cancer+wisconsin+prognostic), 198 patients |

Both use 30 features computed from digitised images of cell nuclei (radius, texture, concavity, …), each as a mean, standard error (`_se`) and "worst" value.

## Approach

- **Leak-free preprocessing:** imputation and scaling live inside scikit-learn `Pipeline`s, so they are re-fitted inside every training fold.
- **Robust evaluation:** repeated stratified 5-fold cross-validation (50 fits) with mean ± std, instead of one small test split.
- **Honest metrics:** a majority-class baseline, plus recall and PR-AUC, because accuracy hides missed cancers.
- **Decision thresholds** are chosen from out-of-fold predictions to favour catching positives.
- **Survival analysis** (Kaplan-Meier, log-rank test, Cox proportional-hazards) for the prognostic data, using follow-up time correctly as a censored outcome instead of leaking it into a classifier.

## Key results

**Diagnosis** (cross-validated on the training set):

| Model | Accuracy | Recall | ROC-AUC | PR-AUC |
|---|---|---|---|---|
| Baseline (always benign) | 0.626 | 0.000 | 0.500 | 0.374 |
| Logistic Regression | 0.972 ± 0.016 | 0.947 ± 0.037 | 0.994 ± 0.007 | 0.992 ± 0.007 |
| SVM (RBF) | 0.970 ± 0.019 | 0.948 ± 0.037 | 0.994 ± 0.006 | 0.993 ± 0.006 |
| Random Forest | 0.956 ± 0.024 | 0.927 ± 0.050 | 0.988 ± 0.010 | 0.986 ± 0.011 |
| Decision Tree | 0.920 ± 0.029 | 0.898 ± 0.060 | 0.916 ± 0.033 | 0.839 ± 0.053 |

On the held-out test set, lowering the decision threshold to ~0.21 reduced missed cancers from 3 to 1 (of 42), at the cost of 2 extra false positives.

**Prognosis:** recurrence is much harder to predict (ROC-AUC well below the diagnostic task). The notebook compares weighted and regularised models and uses survival analysis to study how tumour size and lymph-node involvement relate to recurrence risk over time.

## How to run

```bash
pip install -r requirements.txt
jupyter lab
```

Open a notebook and run **Kernel → Restart & Run All**. The first run downloads the data from UCI and caches it in `data/`. Later runs work offline. The diagnostic notebook also falls back to scikit-learn's bundled copy of the dataset if UCI can't be reached.

## Project layout

```
Cancer Diagnostic.ipynb      benign vs malignant classification
Cancer Prognostic.ipynb      recurrence classification + survival analysis
cancer_utils.py              shared helpers: data loading, CV table, Kaplan-Meier, log-rank, Cox model
data/                        cached datasets (created on first run)
models/                      saved pipelines (created on run)
original_undergrad_version/  the first version of this project, kept for reference
```

Saved models are single files containing the full pipeline, feature list and decision threshold:

```python
import joblib
bundle = joblib.load("models/diagnostic_model.joblib")
prob = bundle["pipeline"].predict_proba(new_data[bundle["features"]])[:, 1]
is_malignant = prob >= bundle["threshold"]
```

## Limitations

Small, single-centre datasets from the 1990s with no external validation. This is an educational project and is not suitable for clinical use.
