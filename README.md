# Predicting Matric Learners' Average Marks

A collaborative statistical analysis project completed for **STTN 327**. The project investigated factors associated with South African matric learners' average marks and explored whether the data could be used to predict average marks and pass/fail outcomes.

> **Academic group project:** This repository documents collaborative work. My individual contribution included preparing the reproducible 80:20 data split, conducting statistical hypothesis tests, and evaluating the models on the held-out test set. The consolidated analysis script includes sections completed by other group members; those sections are identified as the wider team workflow below.

## Project questions

- How are study hours, attendance, household income, commute time, class size, sleep, school type, area and parental education associated with average matric marks?
- Can multiple linear regression estimate a learner's average mark?
- Can logistic regression classify whether a learner passes (average mark of at least 50%)?

## Dataset and privacy

The project dataset contained **801 learners**. It was split into 80% training data and 20% testing data. **The dataset is not included in this repository.** Do not publish learner-level records or identifying information. Only use a dataset if you have permission to share it and it has been appropriately anonymised.

To reproduce the split, place an authorised copy of the cleaned workbook at `data/cleaned_matric_data.xlsx`. The splitting script creates `data/train_set.xlsx` and `data/test_set.xlsx`. These generated data files are excluded from Git.

## My contribution

1. **Data splitting:** split the cleaned dataset into 80% training data and 20% testing data using `train_test_split`, `test_size=0.20`, `random_state=42` and `shuffle=True`, so the group could work from the same split.
2. **Hypothesis testing:** conducted group comparisons using Wilcoxon rank-sum tests, a Kruskal–Wallis test with Dunn post-hoc comparisons, and a two-sample t-test.
3. **Test-set evaluation:** evaluated the fitted regression and classification models on the held-out test set using appropriate performance metrics.

## Wider team workflow

The team also performed exploratory data analysis, data cleaning, visualisation, multiple linear regression, logistic regression, model refinement and assumption checks. The consolidated reference script includes these broader team sections; they should not all be represented as my individual work.

## Selected test-set results

### Multiple linear regression

| Metric | Result |
|---|---:|
| R² | 0.8151 |
| Mean absolute error (MAE) | 3.3509 |
| Root mean squared error (RMSE) | 4.1951 |

The model explained approximately 81.5% of the variation in average marks in the test set. Its average absolute prediction error was approximately 3.35 marks.

### Logistic regression

| Metric | Result |
|---|---:|
| Accuracy | 0.8392 |
| Precision | 0.9320 |
| Recall | 0.8616 |
| F1-score | **0.8954** |
| ROC-AUC | **0.9181** |

These are the corrected test-set values confirmed for the project.

## Repository contents

- `src/split_data.py` — portable version of my 80:20 splitting workflow, preserving the original split settings.
- `src/group5_analysis_reference.py` — consolidated group analysis script, with machine-specific file paths replaced by repository-relative paths. It is a reference copy, not yet a fully tested end-to-end package.
- `data/` — location for an authorised input dataset and generated train/test workbooks; data files are intentionally not included.
- `reports/` — location for approved, non-confidential charts or a project summary.

## How to reproduce the data split

1. Install the dependencies: `pip install -r requirements.txt`
2. Place the authorised cleaned workbook at `data/cleaned_matric_data.xlsx`.
3. Run: `python src/split_data.py`

The script writes `data/train_set.xlsx` and `data/test_set.xlsx`.

## Limitations

The consolidated group analysis script has not been fully refactored or tested as a reproducible package. Review and test it before running the full analysis; the original consolidated script contains workflow issues, including a missing `train_test_split` import and a residual variable referenced before it is assigned. The reported results are documented project results and are not a guarantee that the reference script will reproduce them without further fixes.

The findings describe associations in the supplied dataset; they do not establish that any predictor causes higher or lower marks.
