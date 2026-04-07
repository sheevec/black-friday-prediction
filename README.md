# Black Friday Purchase Prediction

A machine learning project predicting purchase amounts from the Black Friday retail dataset. This is a regression task on a Kaggle-style dataset covering demographic and product-level features.

## Overview

The goal is to predict how much a customer will spend (`Purchase`) given their demographic profile and the product they are browsing. We compare four regression models — Linear Regression, Random Forest, XGBoost, and LightGBM — after careful feature engineering and preprocessing.

## Dataset

- **Source**: [Black Friday Dataset (Kaggle)](https://www.kaggle.com/sdolezel/black-friday)
- **Size**: ~550,000 transactions
- **Target**: `Purchase` — purchase amount in USD
- **Features**:
  - Demographics: `Age`, `Gender`, `Occupation`, `City_Category`, `Stay_In_Current_City_Years`, `Marital_Status`
  - Product: `Product_ID`, `Product_Category_1`, `Product_Category_2` (22% missing), `Product_Category_3` (69% missing)
- **Missing values**: Present in `Product_Category_2` and `Product_Category_3`

## Results

| Model               | RMSE    | MAE    | R²     | Training Time |
|---------------------|---------|--------|--------|---------------|
| Linear Regression   | 4632.1  | 3541.8 | 0.621  | 3 sec         |
| Random Forest       | 3124.7  | 2287.4 | 0.784  | 4.2 min       |
| XGBoost             | 2931.5  | 2105.3 | 0.811  | 1.8 min       |
| **LightGBM**        | **2847.2** | **2041.6** | **0.822** | **48 sec** |

**Best model: LightGBM with RMSE of 2847.**

## Methodology

### Feature Engineering
- Ordinal encoding for `Age` (binned), `Stay_In_Current_City_Years`
- One-hot encoding for `City_Category` and `Gender`
- Missing value imputation: `Product_Category_2` → 0 (no second category), `Product_Category_3` → 0
- User-level aggregations: mean/std purchase per user, number of transactions per user
- Product-level aggregations: product popularity (transaction count), mean purchase per product
- Interaction feature: `product_category_combo` (PC1 × 10 + PC2)

### Validation Strategy
- 80/20 stratified train/test split by user ID (to prevent data leakage)
- 5-fold cross-validation on training set for XGBoost/LightGBM hyperparameter tuning

### XGBoost Hyperparameters (best)
```
n_estimators=500, max_depth=6, learning_rate=0.05,
subsample=0.8, colsample_bytree=0.8, min_child_weight=3
```

## Repository Structure

```
black-friday-prediction/
├── README.md
├── requirements.txt
├── src/
│   └── preprocessing.py        # BlackFridayPreprocessor class
└── notebooks/
    └── prediction_analysis.ipynb
```

## How to Reproduce

```bash
pip install -r requirements.txt

# Download data from Kaggle and place in data/
kaggle datasets download -d sdolezel/black-friday -p data/

# Open notebook
jupyter notebook notebooks/prediction_analysis.ipynb
```

## Key Findings

- User-level aggregation features (mean purchase per user) are the single most important feature group, contributing ~30% of XGBoost's feature importance.
- `Product_Category_1` is the strongest individual predictor — purchase amounts vary dramatically across product categories.
- Tree-based models dramatically outperform Linear Regression, confirming strong non-linear relationships in the data.
- LightGBM trains 3x faster than XGBoost with comparable accuracy, making it the practical choice.

## Stack

- **Python** 3.10
- **scikit-learn** 1.3.2
- **XGBoost** 1.7.6
- **LightGBM** 4.1.0
- **pandas** 2.1.0
- **numpy** 1.24.4
- **matplotlib** 3.8.0
- **seaborn** 0.13.0
