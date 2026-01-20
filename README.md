# Loan Approval Prediction

This project predicts loan approval outcomes using machine learning techniques. It uses various applicant features to determine whether a loan application will be approved or rejected.

## Overview

The loan approval prediction model analyzes applicant data including personal information, financial details, and credit history to predict loan approval status. The model uses logistic regression with preprocessing pipelines for numerical and categorical features.

## Features Used

- Gender
- Married status
- Dependents
- Education
- Self-employed status
- Applicant Income
- Co-applicant Income
- Loan Amount
- Loan Amount Term
- Credit History
- Property Area
- Total Income (calculated)
- Loan to Income Ratio (calculated)

## Model Architecture

The model uses a scikit-learn Pipeline that includes:
1. Preprocessing with StandardScaler for numerical features
2. One-hot encoding for categorical features
3. Logistic Regression classifier

## Dataset

The model uses `loan_data.csv` which contains historical loan application data with approval outcomes.

## Dependencies

Install the required packages using:
```bash
pip install -r requirements.txt
```

## Usage

Run the model directly:
```bash
python model.py
```

This will train the model and show the accuracy score along with a sample prediction.

## Sample Prediction

The script includes a test applicant with the following details:
- Gender: Male
- Married: Yes
- Dependents: 0
- Education: Graduate
- Self Employed: No
- Applicant Income: 3000
- Coapplicant Income: 1500
- Loan Amount: 69
- Loan Amount Term: 10
- Credit History: 1
- Property Area: Urban

## Files

- `model.py`: Main model implementation
- `loan_data.csv`: Training dataset
- `requirements.txt`: Python dependencies
- `.gitignore`: Git ignore configuration

## Results

The model outputs accuracy score, classification report, predicted loan status, and approval probability for test applicants.