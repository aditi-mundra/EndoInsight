"""
src/preprocessing/expression_preprocessor.py
=============================================
Expression data preprocessor for train/test splitting, feature selection,
and normalization.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler


class ExpressionPreprocessor:
    """Preprocessor for expression matrices and clinical metadata."""

    def __init__(self, test_size: float = 0.2, random_state: int = 42):
        """
        Initialize the preprocessor.
        
        Parameters
        ----------
        test_size : float, optional
            Fraction of data to use for testing (default: 0.2)
        random_state : int, optional
            Random seed for reproducibility (default: 42)
        """
        self.test_size = test_size
        self.random_state = random_state
        self.selected_features_ = None
        self.scaler_ = None

    def run_full_pipeline(
        self,
        expression_df: pd.DataFrame,
        metadata_df: pd.DataFrame,
    ) -> dict:
        """
        Run the full preprocessing pipeline.
        
        Parameters
        ----------
        expression_df : pd.DataFrame
            Expression matrix (probes × samples)
        metadata_df : pd.DataFrame
            Metadata with 'label' column
            
        Returns
        -------
        dict
            Dictionary with 'X_train', 'X_test', 'y_train', 'y_test'
        """
        # Handle missing values
        expression_df = self._handle_missing_values(expression_df)
        
        # Get labels
        labels = metadata_df.loc[expression_df.columns, "label"].values
        
        # Train/test split (stratified)
        sss = StratifiedShuffleSplit(
            n_splits=1,
            test_size=self.test_size,
            random_state=self.random_state,
        )
        
        train_idx, test_idx = next(sss.split(expression_df.T, labels))
        
        X_train = expression_df.iloc[:, train_idx].T
        X_test = expression_df.iloc[:, test_idx].T
        y_train = pd.Series(labels[train_idx], index=X_train.index)
        y_test = pd.Series(labels[test_idx], index=X_test.index)
        
        # Feature selection (select features with sufficient variance)
        self.selected_features_ = self._select_features(X_train)
        X_train = X_train[self.selected_features_]
        X_test = X_test[self.selected_features_]
        
        # Standardization
        self.scaler_ = StandardScaler()
        X_train_scaled = self.scaler_.fit_transform(X_train)
        X_train = pd.DataFrame(X_train_scaled, index=X_train.index, columns=X_train.columns)
        
        X_test_scaled = self.scaler_.transform(X_test)
        X_test = pd.DataFrame(X_test_scaled, index=X_test.index, columns=X_test.columns)
        
        return {
            "X_train": X_train,
            "X_test": X_test,
            "y_train": y_train,
            "y_test": y_test,
        }

    def _handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fill NaN values with row-wise median."""
        df = df.copy()
        for idx in df.index:
            if df.loc[idx].isna().any():
                median = df.loc[idx].median()
                df.loc[idx] = df.loc[idx].fillna(median)
        return df

    def _select_features(self, X: pd.DataFrame, n_features: int = None) -> list:
        """Select features by variance (X is samples × features)."""
        if n_features is None:
            n_features = max(10, int(0.1 * X.shape[1]))
        
        variances = X.var(axis=0)
        top_features = variances.nlargest(n_features).index.tolist()
        return top_features

    def get_selected_features(self) -> list:
        """Get the selected feature names."""
        if self.selected_features_ is None:
            raise ValueError("Pipeline has not been run yet.")
        return self.selected_features_
