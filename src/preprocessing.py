"""
Preprocessing pipeline for the Black Friday purchase prediction dataset.

Usage:
    from src.preprocessing import BlackFridayPreprocessor

    preprocessor = BlackFridayPreprocessor()
    X_train = preprocessor.fit_transform(train_df)
    X_test  = preprocessor.transform(test_df)
"""

from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


# Ordinal mappings --------------------------------------------------------

AGE_ORDER = {
    "0-17": 0,
    "18-25": 1,
    "26-35": 2,
    "36-45": 3,
    "46-50": 4,
    "51-55": 5,
    "55+": 6,
}

STAY_ORDER = {
    "0": 0,
    "1": 1,
    "2": 2,
    "3": 3,
    "4+": 4,
}


class BlackFridayPreprocessor(BaseEstimator, TransformerMixin):
    """
    Full preprocessing and feature engineering pipeline for the Black Friday dataset.

    Steps applied in order:
    1. Missing value handling for Product_Category_2 and Product_Category_3.
    2. Ordinal encoding for Age, Stay_In_Current_City_Years.
    3. One-hot encoding for City_Category.
    4. Binary encoding for Gender and Marital_Status.
    5. Feature engineering: interaction terms, user-level aggregations,
       product-level aggregations.
    6. Drop high-cardinality ID columns not needed after aggregation.

    The transformer follows the sklearn API: fit() computes statistics from
    training data, transform() applies them to any split without leakage.

    Args:
        agg_target_col: Column used to compute user/product aggregations.
                        Should be 'Purchase' on training data; set to None
                        on test data (aggregations use training statistics).
        include_user_aggs: Whether to include user-level aggregate features.
        include_product_aggs: Whether to include product-level aggregate features.
    """

    def __init__(
        self,
        agg_target_col: str = "Purchase",
        include_user_aggs: bool = True,
        include_product_aggs: bool = True,
    ):
        self.agg_target_col = agg_target_col
        self.include_user_aggs = include_user_aggs
        self.include_product_aggs = include_product_aggs

        # Populated during fit()
        self._user_stats: Optional[pd.DataFrame] = None
        self._product_stats: Optional[pd.DataFrame] = None
        self._city_categories: Optional[List[str]] = None
        self._fitted = False

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit(self, df: pd.DataFrame, y=None) -> "BlackFridayPreprocessor":
        """
        Compute aggregation statistics from the training DataFrame.

        Args:
            df: Raw training DataFrame with columns matching the Black Friday schema.
            y: Ignored (kept for sklearn compatibility).

        Returns:
            self
        """
        self._validate_columns(df)

        # Compute user-level statistics from training data
        if self.include_user_aggs and self.agg_target_col in df.columns:
            self._user_stats = (
                df.groupby("User_ID")[self.agg_target_col]
                .agg(
                    user_mean_purchase="mean",
                    user_std_purchase="std",
                    user_transaction_count="count",
                    user_total_spend="sum",
                )
                .reset_index()
            )
            self._user_stats["user_std_purchase"].fillna(0, inplace=True)

        # Compute product-level statistics from training data
        if self.include_product_aggs and self.agg_target_col in df.columns:
            self._product_stats = (
                df.groupby("Product_ID")[self.agg_target_col]
                .agg(
                    product_mean_purchase="mean",
                    product_transaction_count="count",
                )
                .reset_index()
            )

        # Record unique city categories seen in training
        self._city_categories = sorted(df["City_Category"].dropna().unique().tolist())

        self._fitted = True
        return self

    def transform(self, df: pd.DataFrame, y=None) -> pd.DataFrame:
        """
        Apply all preprocessing and feature engineering steps.

        Args:
            df: Raw DataFrame (train or test split).

        Returns:
            Feature DataFrame ready for model training/inference.
            Does not include the target column.
        """
        if not self._fitted:
            raise RuntimeError("Call fit() before transform().")

        df = df.copy()

        # Step 1: Missing values
        df = self._handle_missing(df)

        # Step 2: Ordinal encodings
        df = self._encode_ordinals(df)

        # Step 3: One-hot encode City_Category
        df = self._encode_city(df)

        # Step 4: Binary encodings
        df["Gender_bin"] = (df["Gender"] == "M").astype(int)
        # Marital_Status is already 0/1

        # Step 5: Feature engineering
        df = self._add_interaction_features(df)

        if self.include_user_aggs and self._user_stats is not None:
            df = self._add_user_aggregations(df)

        if self.include_product_aggs and self._product_stats is not None:
            df = self._add_product_aggregations(df)

        # Step 6: Drop raw/ID columns
        drop_cols = [
            "User_ID", "Product_ID", "Gender", "Age",
            "City_Category", "Stay_In_Current_City_Years",
        ]
        # Drop target if present (during fit_transform call)
        if self.agg_target_col in df.columns:
            drop_cols.append(self.agg_target_col)

        df.drop(columns=[c for c in drop_cols if c in df.columns], inplace=True)

        return df

    def fit_transform(self, df: pd.DataFrame, y=None) -> pd.DataFrame:
        """Fit on df, then transform and return features."""
        return self.fit(df, y).transform(df)

    def get_feature_names(self) -> List[str]:
        """Return feature column names after transformation (requires a prior transform call)."""
        if not self._fitted:
            raise RuntimeError("Call fit_transform() first.")
        # Build a small dummy to introspect columns
        dummy = pd.DataFrame({
            "User_ID": [1], "Product_ID": ["P001"],
            "Gender": ["M"], "Age": ["26-35"], "Occupation": [4],
            "City_Category": ["A"], "Stay_In_Current_City_Years": ["2"],
            "Marital_Status": [0],
            "Product_Category_1": [1], "Product_Category_2": [np.nan],
            "Product_Category_3": [np.nan], "Purchase": [5000],
        })
        return list(self.transform(dummy).columns)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _validate_columns(self, df: pd.DataFrame) -> None:
        required = [
            "User_ID", "Product_ID", "Gender", "Age", "Occupation",
            "City_Category", "Stay_In_Current_City_Years", "Marital_Status",
            "Product_Category_1",
        ]
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(f"Missing required columns: {missing}")

    def _handle_missing(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Fill missing values in product category columns.

        Product_Category_2 is missing ~22% of the time.
        Product_Category_3 is missing ~69% of the time.
        Interpretation: 0 means 'no secondary/tertiary category'.
        """
        df["Product_Category_2"] = df["Product_Category_2"].fillna(0).astype(int)
        df["Product_Category_3"] = df["Product_Category_3"].fillna(0).astype(int)

        # Flag indicating whether secondary/tertiary categories exist
        df["has_category_2"] = (df["Product_Category_2"] > 0).astype(int)
        df["has_category_3"] = (df["Product_Category_3"] > 0).astype(int)

        return df

    def _encode_ordinals(self, df: pd.DataFrame) -> pd.DataFrame:
        """Encode Age and Stay_In_Current_City_Years as ordinal integers."""
        df["Age_ord"] = df["Age"].map(AGE_ORDER).fillna(-1).astype(int)
        df["Stay_ord"] = (
            df["Stay_In_Current_City_Years"].astype(str).map(STAY_ORDER).fillna(-1).astype(int)
        )
        return df

    def _encode_city(self, df: pd.DataFrame) -> pd.DataFrame:
        """One-hot encode City_Category using categories from training data."""
        for cat in self._city_categories:
            df[f"city_{cat}"] = (df["City_Category"] == cat).astype(int)
        return df

    def _add_interaction_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create interaction and polynomial features.

        - product_category_combo: Combines PC1 and PC2 into a single code.
        - age_city_interaction: Ordinal age × city (A=1, B=2, C=3).
        - occupation_marital: Occupation * (1 + Marital_Status).
        """
        city_num = {"A": 1, "B": 2, "C": 3}
        df["age_city_interaction"] = (
            df["Age_ord"] * df["City_Category"].map(city_num).fillna(0)
        )
        df["product_category_combo"] = (
            df["Product_Category_1"] * 100 + df["Product_Category_2"]
        )
        df["occupation_marital"] = df["Occupation"] * (1 + df["Marital_Status"])
        df["age_stay_interaction"] = df["Age_ord"] * df["Stay_ord"]
        return df

    def _add_user_aggregations(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Join pre-computed user-level purchase statistics.

        Features added:
          - user_mean_purchase
          - user_std_purchase
          - user_transaction_count
          - user_total_spend
        """
        df = df.merge(self._user_stats, on="User_ID", how="left")
        # Fill users not seen in training with global medians
        for col in ["user_mean_purchase", "user_std_purchase",
                    "user_transaction_count", "user_total_spend"]:
            median_val = self._user_stats[col].median()
            df[col] = df[col].fillna(median_val)
        return df

    def _add_product_aggregations(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Join pre-computed product-level statistics.

        Features added:
          - product_mean_purchase
          - product_transaction_count (product popularity)
        """
        df = df.merge(self._product_stats, on="Product_ID", how="left")
        for col in ["product_mean_purchase", "product_transaction_count"]:
            median_val = self._product_stats[col].median()
            df[col] = df[col].fillna(median_val)
        return df
