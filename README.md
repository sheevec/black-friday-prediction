# Black Friday Purchase Prediction

A machine learning project predicting purchase amounts from the Black Friday retail dataset. This is a regression task covering demographic and product-level features, plus the sales analysis behind it.

## Overview

The goal is to predict how much a customer will spend (`Purchase`) given their demographic profile and the product they are buying. We compare four regression models — Linear Regression, Random Forest, XGBoost, and LightGBM — against a predict-the-average baseline, after feature engineering and preprocessing.

## Dataset

- **Source**: Black Friday Sales Prediction hackathon training set (`train.csv`, Analytics Vidhya; also mirrored on Kaggle)
- **Size**: 550,068 transactions from 5,891 customers across 3,631 products
- **Target**: `Purchase` — purchase amount (the source does not state a currency)
- **Features**:
  - Demographics: `Age`, `Gender`, `Occupation`, `City_Category`, `Stay_In_Current_City_Years`, `Marital_Status`
  - Product: `Product_ID`, `Product_Category_1`, `Product_Category_2` (31.6% missing), `Product_Category_3` (69.7% missing)

## What the sales data shows

| Finding | Value |
|---|---|
| Purchase value from the top 10% of customers | **36.1%** (top 20%: 55.3%) |
| Product categories 1, 5 and 8 | **72.7%** of all purchase value |
| City C: share of customers vs share of value | **53.3%** vs 32.7% |
| Value per customer, City A vs City C | **1.26M** vs 0.53M |
| Customers aged 26–35 | **39.9%** of value, highest spend per customer |
| Men: share of customers vs share of value | 71.7% vs **76.7%** |

## Results

Test set: 106,312 transactions from customers the models never saw during training.

| Model               | RMSE    | MAE    | R²     | Training Time |
|---------------------|---------|--------|--------|---------------|
| Baseline (predict average) | 5046.2 | 4091.0 | 0.000 | — |
| Linear Regression   | **2713.0** | 2007.5 | **0.711** | 0.4 sec |
| Random Forest       | 2721.6  | **2002.0** | 0.709  | 191 sec       |
| XGBoost             | 2728.0  | 2016.8 | 0.708  | 8.2 sec       |
| LightGBM            | 2723.6  | 2011.3 | 0.709  | 7.6 sec       |

Best value in each column in bold. Re-run with the notebook's own settings on current library versions; training times measured on a 2-core machine.

**All four models cut prediction error by about 46% against the baseline, and they finish within 1% of each other.** Linear Regression is as accurate as the boosted trees and trains in under a second.

## Methodology

### Feature Engineering
- Ordinal encoding for `Age` (binned) and `Stay_In_Current_City_Years`
- One-hot encoding for `City_Category`; binary encoding for `Gender`
- Missing value imputation: `Product_Category_2` and `Product_Category_3` → 0 (no second/third category), plus `has_category_2` / `has_category_3` flags
- User-level aggregations from training data: mean/std purchase, transaction count and total spend per user
- Product-level aggregations from training data: mean purchase per product, product popularity (transaction count)
- Interaction features: `product_category_combo` (PC1 × 100 + PC2), age × city, occupation × marital status, age × years in city

### Validation Strategy
- 80/20 train/test split by user ID, so test customers are unseen (prevents data leakage)
- 5-fold cross-validation on the training set for XGBoost (fixed hyperparameters below)

### XGBoost Hyperparameters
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

# Place the hackathon's train.csv in data/
jupyter notebook notebooks/prediction_analysis.ipynb
```

## Key Findings

- **The product's average purchase amount dominates.** It carries 81% of LightGBM's split gain; product category features add another 13%.
- **User-level features add little on unseen customers** (about 5% of gain). Because the split is by user, test customers have no purchase history, so their user aggregates fall back to training medians.
- **With a strong product-level feature, the relationship is close to linear**, which is why Linear Regression matches the tree-based models.
- `Product_Category_1` is the strongest raw predictor — average purchase ranges from under 100 (category 19) to nearly 20,000 (category 10).

## Stack

- **Python** 3.10
- **scikit-learn** 1.3.2
- **XGBoost** 1.7.6
- **LightGBM** 4.1.0
- **pandas** 2.1.0
- **numpy** 1.24.4
- **matplotlib** 3.8.0
- **seaborn** 0.13.0
