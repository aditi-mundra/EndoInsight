import os
import logging
import pandas as pd
import numpy as np
from sklearn.decomposition import PCA
import umap

logger = logging.getLogger(__name__)

class DimensionalityReducer:
    def __init__(self, config: dict):
        self.config = config
        self.pca_params = config.get("dimensionality_reduction", {}).get("pca", {})
        self.umap_params = config.get("dimensionality_reduction", {}).get("umap", {})
        
        self.pca = None
        self.umap_model = None

    def fit_transform(self, X_train: pd.DataFrame, y_train: pd.Series) -> dict:
        """Fits PCA and UMAP models on training data and returns embeddings."""
        logger.info("Initializing Dimensionality Reduction (PCA & UMAP)...")
        outputs = {}

        # 1. Run PCA
        n_pca = self.pca_params.get("n_components", 50)
        # Handle small sample size constraints dynamically if needed
        n_pca = min(n_pca, X_train.shape[0], X_train.shape[1])
        
        logger.info(激活f"Fitting PCA with {n_pca} components...")
        self.pca = PCA(n_components=n_pca, whiten=self.pca_params.get("whiten", False))
        pca_train = self.pca.fit_transform(X_train)
        
        # Calculate explained variance metrics
        explained_var = self.pca.explained_variance_ratio_
        cum_var = np.cumsum(explained_var)
        logger.info(f"PCA Total Explained Variance (Top {n_pca} PCs): {cum_var[-1]:.4f}")

        outputs["pca_train"] = pd.DataFrame(
            pca_train, 
            index=X_train.index, 
            columns=[f"PC_{i+1}" for i in range(n_pca)]
        )
        outputs["pca_variance"] = pd.DataFrame({
            "component": [i+1 for i in range(n_pca)],
            "explained_variance": explained_var,
            "cumulative_variance": cum_var
        })

        # 2. Run UMAP
        logger.info("Fitting UMAP embedding...")
        self.umap_model = umap.UMAP(
            n_components=self.umap_params.get("n_components", 2),
            n_neighbors=self.umap_params.get("n_neighbors", 15),
            min_dist=self.umap_params.get("min_dist", 0.1),
            metric=self.umap_params.get("metric", "euclidean"),
            random_state=self.umap_params.get("random_state", 42)
        )
        umap_train = self.umap_model.fit_transform(X_train)
        
        outputs["umap_train"] = pd.DataFrame(
            umap_train, 
            index=X_train.index, 
            columns=[f"UMAP_{i+1}" for i in range(self.umap_params.get("n_components", 2))]
        )

        return outputs

    def transform_test(self, X_test: pd.DataFrame) -> dict:
        """Transforms out-of-sample test matrix using pre-fitted encoders."""
        if self.pca is None or self.umap_model is None:
            raise ValueError("Reducer models have not been fitted yet. Call fit_transform first.")
        
        logger.info("Transforming test set through fitted embeddings...")
        outputs = {}
        
        pca_test = self.pca.transform(X_test)
        outputs["pca_test"] = pd.DataFrame(
            pca_test, 
            index=X_test.index, 
            columns=[f"PC_{i+1}" for i in range(pca_test.shape[1])]
        )
        
        umap_test = self.umap_model.transform(X_test)
        outputs["umap_test"] = pd.DataFrame(
            umap_test, 
            index=X_test.index, 
            columns=[f"UMAP_{i+1}" for i in range(umap_test.shape[1])]
        )
        
        return outputs