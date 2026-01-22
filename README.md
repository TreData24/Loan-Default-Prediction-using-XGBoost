# Loan-Default-Prediction-using-XGBoost
This project analyzes Lending Club data (2007–2018) to predict personal loan defaults. Features include credit score, income, interest rate, DTI, and loan purpose. Implements feature engineering, class imbalance handling, and hyperparameter tuning for a robust classification model.

## Original Google Colab Link:
https://colab.research.google.com/drive/1el1RhD_k1zUBsr71EOBiwEUUfBPXHHBc?usp=sharing

## Overview
This project analyzes **Lending Club loan data (2007–2018)** to predict whether a borrower will **default on a personal loan**. It uses **machine learning classification techniques** with a focus on **XGBoost**, feature engineering, and handling class imbalance.

## Research Question
**Can an individual's credit score, income, and loan purpose predict their likelihood of defaulting on a personal loan?**

## Key Features
- **Data Source:** Lending Club Loan Data (Kaggle)
- **Features Used:**  
  - Credit Score (FICO)
  - Annual Income
  - Debt-to-Income Ratio
  - Loan Amount & Term
  - Interest Rate
  - Loan Purpose
- **Target Variable:** `loan_status` → Binary (Default vs Non-Default)

## Tech Stack
- **Python**
- **Libraries:** Pandas, NumPy, Scikit-learn, XGBoost, SHAP, Matplotlib, Seaborn
- **Environment:** Google Colab

## Methodology
1. **Data Cleaning & Preprocessing**
   - Handle missing values
   - Remove irrelevant columns
   - Feature engineering (e.g., FICO average, payment burden ratio)
2. **Modeling**
   - XGBoost classifier
   - Hyperparameter tuning (GridSearchCV)
   - Class imbalance handling (scale_pos_weight, SMOTE)
3. **Evaluation**
   - Confusion Matrix
   - ROC-AUC & PR-AUC
   - SHAP feature importance

## Insights
- **Interest Rate** emerged as the strongest predictor of default.
- Loan purpose had minimal impact compared to credit score and interest rate.
- Class imbalance significantly affects model performance.

## Performance
- **Best Model:** XGBoost with tuned hyperparameters
- **ROC-AUC:** ~0.75
- **PR-AUC:** Significantly above baseline default rate

## How to Run
```bash
# Clone the repository
git clone https://github.com/yourusername/loan-default-prediction.git

# Install dependencies
pip install -r requirements.txt

# Run the notebook
jupyter notebook LDP.ipynb
```
