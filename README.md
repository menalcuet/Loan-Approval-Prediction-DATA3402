
# Loan Approval Prediction - DATA 3402

This project uses logistic regression to predict loan status using data from the [Kaggle Loan Approval Prediction competition](https://www.kaggle.com/competitions/playground-series-s4e10).

## Overview

The model achieved a ROC-AUC of 0.9051 on the holdout data, compared to a baseline of 0.5000. The goal is to predict the probability that an applicant belongs to class 1. Logistic regression is a simple model for binary classification, and its coefficients are easy to examine.

## Data

The data comes from Kaggle and is provided in CSV files. The training data contains the target column, `loan_status`, but the Kaggle test data does not.

| Description | Value |
|---|---:|
| Labeled rows | 58,645 |
| Kaggle test rows | 39,098 |
| Numerical features | 7 |
| Categorical features | 4 |
| Class 0 | 50,295 (85.76%) |
| Class 1 | 8,350 (14.24%) |
| Training rows (60%) | 35,187 |
| Validation rows (20%) | 11,729 |
| Holdout rows (20%) | 11,729 |

The data is imbalanced because class 0 is much more common than class 1. Stratified splitting is used to keep similar class proportions in each set. The random seed is 3145.

## Data cleaning and preprocessing

There were no missing values, duplicate rows or duplicate IDs in the training data. The ID column is removed from the model because it is only an identifier. The IQR method is used to find possible outliers. These values are kept because an outlier is not necessarily an error.

Numerical features use median imputation and standardization. Categorical features use the most common value for missing data and one-hot encoding. Even though the training data has no missing values, imputation is included to handle missing values if they occur. During evaluation, the preprocessing steps are fitted only on the training set to avoid data leakage.

## Data exploration and visualization

The histograms use the same bins for both classes and are normalized so that the area under each histogram is 1. This makes it easier to compare the classes even though their sizes are different.

The histogram findings are summarized below. The full plots are available in the notebook.

| Feature | Observation from class histograms | Separation |
|---|---|---|
| Loan-to-income ratio (`loan_percent_income`) | Class 1 generally has higher values than class 0 | More informative |
| Applicant age (`person_age`) | The two classes have very similar distributions | Less informative |

<img width="690" height="340" alt="person_age" src="https://github.com/user-attachments/assets/48b77aeb-b597-4867-88de-2144382c9317" />
<img width="690" height="340" alt="loan_percent_income" src="https://github.com/user-attachments/assets/b81c267a-ecb3-485a-9100-0ff6ec779e51" />



The numerical feature summary below reports the observed ranges and the number of potential outliers identified by the IQR rule. These observations were retained.

| Numerical feature | Minimum | Maximum | IQR-flagged observations |
|---|---:|---:|---:|
| Applicant age | 20 | 123 | 2,446 |
| Annual income | 4,200 | 1,900,000 | 2,411 |
| Employment length | 0 | 123 | 1,274 |
| Loan amount | 500 | 35,000 | 2,045 |
| Interest rate | 5.42 | 23.22 | 34 |
| Loan-to-income ratio | 0 | 0.83 | 1,210 |
| Credit history length | 2 | 30 | 1,993 |

The table below shows loan grades as percentages within each class.

| Loan grade | Class 0 (%) | Class 1 (%) |
|---|---:|---:|
| A | 39.67 | 12.36 |
| B | 36.41 | 24.99 |
| C | 18.97 | 17.89 |
| D | 4.07 | 35.78 |
| E | 0.75 | 7.56 |
| F | 0.12 | 1.09 |
| G | 0.01 | 0.32 |

Grade A is more common in class 0, while grade D is more common in class 1.

The other categorical features also show differences. Percentages are calculated within each target class, not across the whole dataset.

| Feature | Category | Class 0 (%) | Class 1 (%) |
|---|---|---:|---:|
| Home ownership | Mortgage | 46.41 | 17.76 |
| Home ownership | Other | 0.15 | 0.18 |
| Home ownership | Own | 6.15 | 0.51 |
| Home ownership | Rent | 47.29 | 81.54 |
| Loan purpose | Debt consolidation | 14.72 | 20.71 |
| Loan purpose | Education | 21.77 | 15.83 |
| Loan purpose | Home improvement | 10.32 | 13.07 |
| Loan purpose | Medical | 17.86 | 23.34 |
| Loan purpose | Personal | 17.27 | 15.93 |
| Loan purpose | Venture | 18.06 | 11.13 |
| Previous default on file | N | 87.87 | 68.85 |
| Previous default on file | Y | 12.13 | 31.15 |

Renting and having a previous default on file are more common among class 1 observations. These are descriptive associations, not causal conclusions.

## Model and training

The model takes 11 original features and predicts the probability of class 1. A preprocessing pipeline is combined with logistic regression using scikit-learn. The maximum number of iterations is 2000, with the default solver and regularization settings.

The model is trained on the 60% training set and evaluated on the validation and holdout sets. After evaluation, a new model is trained on all the labeled data to make predictions for Kaggle's test data.

## Results

ROC-AUC measures how well the model separates the two classes across different thresholds. A score of 0.5 means chance-level ranking. Accuracy, precision and recall are calculated using a threshold of 0.5.

| Metric | Result |
|---|---:|
| Baseline ROC-AUC | 0.5000 |
| Validation ROC-AUC | 0.9045 |
| Holdout ROC-AUC | 0.9051 |
| Holdout accuracy | 91.37% |
| Class 0 precision | 0.93 |
| Class 0 recall | 0.97 |
| Class 1 precision | 0.78 |
| Class 1 recall | 0.55 |

The holdout ROC-AUC is substantially higher than the constant-probability baseline. The full ROC curve is available in the notebook.

### Holdout confusion matrix (threshold = 0.5)

| Actual class | Predicted 0 | Predicted 1 | Total |
|---|---:|---:|---:|
| 0 | 9,805 | 254 | 10,059 |
| 1 | 758 | 912 | 1,670 |
| Total | 10,563 | 1,166 | 11,729 |


The model correctly identifies about 55% of the class 1 observations at the chosen threshold. This shows why accuracy alone is not enough for this dataset.

The numbers above are from the saved notebook run. They are not Kaggle leaderboard scores. The notebook generates a submission file with 39,098 predicted probabilities.

## Conclusion and future work

Logistic regression performs better than the baseline, and the validation and holdout AUC scores are close. However, the model still misses many class 1 observations at the 0.5 threshold. In the future, it would be useful to test different thresholds on the validation data and compare logistic regression with a random forest.

## How to run the project

1. Download `train.csv`, `test.csv` and `sample_submission.csv` from the [Kaggle data page](https://www.kaggle.com/competitions/playground-series-s4e10/data).
2. Put the three CSV files together in the notebook folder, the `data/` folder, or `/content` if using Google Colab.
3. Install the required packages using `pip install -r requirements.txt`, or use Google Colab.
4. Open `Loan_Approval_DATA3402_Project.ipynb` and run all cells in order.
5. The notebook displays the plots, saves summary files and generates `submission.csv`.

The raw Kaggle data is not included in this repository.

## Files

| File | Description |
|---|---|
| `Loan_Approval_DATA3402_Project.ipynb` | Complete project code |
| `requirements.txt` | Required Python packages |
| `.gitignore` | Keeps local data and generated files out of Git |

## References

- [Kaggle Loan Approval Prediction](https://www.kaggle.com/competitions/playground-series-s4e10)
- [Scikit-learn documentation](https://scikit-learn.org/stable/)
