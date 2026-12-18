# Loan Approval Prediction

An end-to-end machine learning project that predicts whether a loan application should be approved or rejected.

## Project Files

- `Loan_Approval_Prediction_End_to_End.ipynb` - Complete notebook covering data loading, exploratory analysis, preprocessing, model training, evaluation, and interpretation.
- `loan_approval_logistic_pipeline.joblib` - Saved scikit-learn pipeline containing preprocessing and a logistic regression model.

## Workflow

1. Load and inspect the loan approval dataset.
2. Explore applicant and loan features.
3. Perform train/test splitting and preprocessing.
4. Train a logistic regression model.
5. Compare baseline and test performance.
6. Evaluate the model using accuracy, precision, recall, F1 score, a confusion matrix, and an ROC curve.
7. Save the complete preprocessing and model pipeline.

## Technologies

- Python
- pandas
- NumPy
- scikit-learn
- Matplotlib
- Seaborn
- joblib
- Jupyter Notebook

## Run the Notebook

Install the required packages:

```bash
pip install pandas numpy scikit-learn matplotlib seaborn joblib jupyter
```

Start Jupyter and open the notebook:

```bash
jupyter notebook Loan_Approval_Prediction_End_to_End.ipynb
```

The notebook downloads the dataset directly. Internet access is required if the dataset is not already available locally.

## Load the Saved Model

```python
import joblib

model = joblib.load("loan_approval_logistic_pipeline.joblib")
```

The saved object includes the preprocessing steps and trained logistic regression model. Use a dataframe containing the original applicant features to make predictions.

## Responsible Use

Loan approval decisions can materially affect applicants. This project is for learning and analysis only. Any real-world use would require legal, ethical, fairness, monitoring, and regulatory review, and must not rely on model accuracy alone.
