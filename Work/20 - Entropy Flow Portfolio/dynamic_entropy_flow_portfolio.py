# =============================================================================
# DYNAMIC ENTROPY-REGULARIZED FLOW FRAMEWORK FOR S&P 500 CAPITAL ALLOCATION
# =============================================================================
#
# This implements a time-evolving capital allocation that:
#   1. Treats portfolio weights as a probability distribution
#   2. Evolves weights via entropy-regularized transport (master equation)
#   3. Uses Hierarchical Risk Parity (HRP) to define market geometry
#   4. Interprets the classical flow as the decohered limit of Lindblad dynamics
#
# Reference framework:
#   - Otto (2001): Wasserstein gradient flows
#   - Cuturi (2013): Sinkhorn distances (entropy-regularized OT)
#   - López de Prado (2016): Hierarchical Risk Parity
#   - Lindblad (1976): Open quantum systems
#
# Author: Quantitative Research Implementation
# =============================================================================

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import linkage, leaves_list, to_tree, dendrogram
from scipy.spatial.distance import squareform, pdist
from scipy.optimize import minimize
from typing import Tuple, List, Dict, Optional
import time
import warnings
warnings.filterwarnings('ignore')

# =============================================================================
# GPU ACCELERATION SETUP
# =============================================================================

try:
    import torch
    if torch.cuda.is_available():
        DEVICE = torch.device("cuda")
        GPU_AVAILABLE = True
        print(f"[GPU] CUDA available: {torch.cuda.get_device_name(0)}")
        print(f"[GPU] Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    else:
        DEVICE = torch.device("cpu")
        GPU_AVAILABLE = False
        print("[CPU] CUDA not available, using CPU for PyTorch operations")
except ImportError:
    DEVICE = None
    GPU_AVAILABLE = False
    print("[CPU] PyTorch not available, using NumPy only")


# =============================================================================
# STEP 1: DATA PREPROCESSING
# =============================================================================

class DataPreprocessor:
    """
    Handles data loading, cleaning, and log-return computation.
    
    Log-returns are preferred because:
    - They are additive over time: log(P_t/P_0) = Σ log(P_{i}/P_{i-1})
    - They are approximately normally distributed for small returns
    - Portfolio variance is well-defined in log-return space
    """
    
    def __init__(self, prices: np.ndarray, asset_names: List[str] = None):
        """
        Args:
            prices: (T x N) array of adjusted close prices
            asset_names: Optional list of asset tickers
        """
        self.raw_prices = prices
        self.n_periods, self.n_assets = prices.shape
        self.asset_names = asset_names or [f"Asset_{i}" for i in range(self.n_assets)]
        
        # Computed attributes
        self.log_returns = None
        self.clean_mask = None
        
    def compute_log_returns(self) -> np.ndarray:
        """
        Compute daily log-returns: r_t = log(P_t / P_{t-1})
        
        Returns:
            (T-1 x N) array of log-returns
        """
        # Handle zeros and negatives
        prices_safe = np.maximum(self.raw_prices, 1e-10)
        
        # Log returns
        self.log_returns = np.diff(np.log(prices_safe), axis=0)
        
        return self.log_returns
    
    def handle_missing_data(self, method: str = 'ffill') -> np.ndarray:
        """
        Handle missing values in returns.
        
        Methods:
            'ffill': Forward fill (last observation carried forward)
            'zero': Replace with zero (assume no change)
            'mean': Replace with asset mean
        """
        if self.log_returns is None:
            self.compute_log_returns()
            
        returns = self.log_returns.copy()
        
        # Identify problematic values
        problematic = ~np.isfinite(returns)
        
        if method == 'ffill':
            for j in range(self.n_assets):
                col = returns[:, j]
                mask = ~np.isfinite(col)
                if mask.any():
                    # Forward fill
                    idx = np.where(~mask, np.arange(len(col)), 0)
                    np.maximum.accumulate(idx, out=idx)
                    col[mask] = col[idx[mask]]
                    
        elif method == 'zero':
            returns[problematic] = 0.0
            
        elif method == 'mean':
            for j in range(self.n_assets):
                col = returns[:, j]
                valid = col[np.isfinite(col)]
                if len(valid) > 0:
                    col[~np.isfinite(col)] = np.mean(valid)
                else:
                    col[~np.isfinite(col)] = 0.0
        
        # Final cleanup
        returns = np.nan_to_num(returns, nan=0.0, posinf=0.0, neginf=0.0)
        
        self.log_returns = returns
        self.clean_mask = ~problematic
        
        return returns
    
    def standardize(self, returns: np.ndarray = None) -> np.ndarray:
        """
        Standardize returns to zero mean, unit variance.
        
        Useful for correlation computation but NOT for covariance.
        """
        if returns is None:
            returns = self.log_returns
            
        means = np.mean(returns, axis=0)
        stds = np.std(returns, axis=0)
        stds[stds < 1e-10] = 1.0  # Avoid division by zero
        
        return (returns - means) / stds
    
    def get_rolling_window(self, t: int, window: int) -> np.ndarray:
        """
        Extract returns for rolling window ending at time t.
        
        Args:
            t: End time index
            window: Window size
            
        Returns:
            (window x N) array of returns
        """
        start = max(0, t - window)
        return self.log_returns[start:t]


# =============================================================================
# STEP 2: RISK AND COVARIANCE ESTIMATION
# =============================================================================

class RiskEstimator:
    """
    Rolling covariance and risk estimation.
    
    The covariance matrix Σ(t) captures:
    - Diagonal: individual asset volatilities σ_i²
    - Off-diagonal: co-movements between assets
    
    We use exponentially-weighted or rolling windows to capture
    time-varying risk regimes.
    """
    
    def __init__(self, returns: np.ndarray, window: int = 60):
        """
        Args:
            returns: (T x N) log-returns
            window: Rolling window size (e.g., 60 days ≈ 3 months)
        """
        self.returns = returns
        self.T, self.N = returns.shape
        self.window = window
        
        # Cached estimates
        self.cov_matrices = {}  # t -> Σ(t)
        self.volatilities = {}  # t -> σ(t)
        self.correlations = {}  # t -> ρ(t)
        
    def estimate_covariance(self, t: int, method: str = 'sample') -> np.ndarray:
        """
        Estimate covariance matrix Σ(t) using data up to time t.
        
        Methods:
            'sample': Standard sample covariance (MLE under Gaussian)
            'shrinkage': Ledoit-Wolf shrinkage (bias-variance tradeoff)
            'ewm': Exponentially weighted (more weight on recent data)
        """
        if t in self.cov_matrices:
            return self.cov_matrices[t]
            
        start = max(0, t - self.window)
        data = self.returns[start:t]
        
        if len(data) < 5:
            # Not enough data - return identity scaled by average variance
            avg_var = np.var(self.returns[:t]) if t > 0 else 1e-4
            return np.eye(self.N) * avg_var
            
        if method == 'sample':
            cov = np.cov(data.T)
            
        elif method == 'shrinkage':
            # Ledoit-Wolf shrinkage toward scaled identity
            sample_cov = np.cov(data.T)
            n_samples = len(data)
            
            # Make sure sample_cov is 2D
            if sample_cov.ndim == 0:
                sample_cov = np.array([[sample_cov]])
            
            # Shrinkage target: scaled identity
            trace = np.trace(sample_cov)
            mu = trace / self.N
            
            # Compute optimal shrinkage intensity using simplified Ledoit-Wolf
            # Formula: shrinkage = sum((X_i - mu)^2) / (n * sum((S - mu*I)^2))
            X_centered = data - data.mean(axis=0)
            
            # Sample covariance of squared terms
            sum_sq = 0
            for i in range(n_samples):
                x = X_centered[i:i+1].T  # Column vector
                sum_sq += np.sum((x @ x.T - sample_cov) ** 2)
            
            pi_hat = sum_sq / n_samples
            
            # Target error
            gamma_hat = np.sum((sample_cov - mu * np.eye(self.N)) ** 2)
            
            # Optimal shrinkage (capped between 0 and 1)
            shrinkage = max(0, min(1, pi_hat / (n_samples * gamma_hat + 1e-10)))
            
            cov = (1 - shrinkage) * sample_cov + shrinkage * mu * np.eye(self.N)
            
        elif method == 'ewm':
            # Exponentially weighted with halflife = window/2
            halflife = self.window / 2
            alpha = 1 - np.exp(-np.log(2) / halflife)
            
            # Compute EWM covariance
            weights = (1 - alpha) ** np.arange(len(data) - 1, -1, -1)
            weights = weights / weights.sum()
            
            centered = data - np.average(data, weights=weights, axis=0)
            cov = np.zeros((self.N, self.N))
            for i in range(len(data)):
                cov += weights[i] * np.outer(centered[i], centered[i])
                
        else:
            raise ValueError(f"Unknown method: {method}")
            
        # Ensure positive definiteness
        cov = self._ensure_positive_definite(cov)
        
        self.cov_matrices[t] = cov
        return cov
    
    def _ensure_positive_definite(self, cov: np.ndarray, min_eigenvalue: float = 1e-8) -> np.ndarray:
        """
        Ensure covariance matrix is positive definite via eigenvalue clipping.
        """
        eigenvalues, eigenvectors = np.linalg.eigh(cov)
        eigenvalues = np.maximum(eigenvalues, min_eigenvalue)
        return eigenvectors @ np.diag(eigenvalues) @ eigenvectors.T
    
    def get_volatilities(self, t: int) -> np.ndarray:
        """
        Extract asset volatilities σ_i(t) = sqrt(Σ_ii(t))
        """
        if t in self.volatilities:
            return self.volatilities[t]
            
        cov = self.estimate_covariance(t)
        vol = np.sqrt(np.diag(cov))
        
        self.volatilities[t] = vol
        return vol
    
    def get_correlation(self, t: int) -> np.ndarray:
        """
        Compute correlation matrix from covariance.
        
        ρ_ij = Σ_ij / (σ_i σ_j)
        """
        if t in self.correlations:
            return self.correlations[t]
            
        cov = self.estimate_covariance(t)
        vol = self.get_volatilities(t)
        
        # Avoid division by zero
        vol_safe = np.maximum(vol, 1e-10)
        
        corr = cov / np.outer(vol_safe, vol_safe)
        corr = np.clip(corr, -1, 1)
        np.fill_diagonal(corr, 1.0)
        
        self.correlations[t] = corr
        return corr


# =============================================================================
# STEP 3: HRP GEOMETRY - HIERARCHICAL RISK PARITY
# =============================================================================

class HRPGeometry:
    """
    Hierarchical Risk Parity (HRP) defines the "market geometry".
    
    Key concepts:
    1. Correlation distance: d_ij = sqrt(2(1 - ρ_ij)) 
       - Closer assets have higher correlation
       
    2. Hierarchical clustering: Groups assets by similarity
       - Forms a dendrogram (tree structure)
       
    3. Tree adjacency: Defines which assets can "exchange" capital
       - Assets in same cluster are neighbors
       
    4. Cluster risks: Effective risk at each hierarchy level
    
    The tree structure determines the GEOMETRY of probability transport.
    """
    
    def __init__(self, n_assets: int):
        self.n_assets = n_assets
        self.linkage_matrix = None
        self.tree_root = None
        self.sorted_indices = None
        self.adjacency_matrix = None
        self.cluster_risks = None
        
    def compute_correlation_distance(self, corr: np.ndarray) -> np.ndarray:
        """
        Correlation-based distance metric.
        
        d_ij = sqrt(2(1 - ρ_ij))
        
        Properties:
        - d_ij = 0 when ρ_ij = 1 (perfect correlation)
        - d_ij = 2 when ρ_ij = -1 (perfect anti-correlation)
        - d_ij = sqrt(2) when ρ_ij = 0 (uncorrelated)
        """
        # Clip correlations to valid range
        corr = np.clip(corr, -1, 1)
        
        distance = np.sqrt(2 * (1 - corr))
        np.fill_diagonal(distance, 0)
        
        return distance
    
    def build_hierarchy(self, corr: np.ndarray, method: str = 'ward') -> np.ndarray:
        """
        Build hierarchical clustering on correlation distance.
        
        Args:
            corr: Correlation matrix
            method: Linkage method ('ward', 'single', 'complete', 'average')
                - 'ward': Minimizes within-cluster variance (recommended)
                - 'single': Nearest neighbor
                - 'complete': Furthest neighbor
                - 'average': UPGMA
                
        Returns:
            Linkage matrix Z (scipy format)
        """
        distance = self.compute_correlation_distance(corr)
        
        # Convert to condensed form for scipy
        condensed = squareform(distance, checks=False)
        
        # Hierarchical clustering
        self.linkage_matrix = linkage(condensed, method=method)
        
        # Build tree structure
        self.tree_root = to_tree(self.linkage_matrix)
        
        # Get quasi-diagonal ordering
        self.sorted_indices = leaves_list(self.linkage_matrix)
        
        return self.linkage_matrix
    
    def build_tree_adjacency(self) -> np.ndarray:
        """
        Build adjacency matrix from dendrogram structure.
        
        Two assets are "adjacent" (can exchange capital) if:
        - They share a parent cluster at some level
        - Weight = 1 / tree_distance
        
        Tree distance = number of edges in path between leaves.
        """
        if self.linkage_matrix is None:
            raise ValueError("Must call build_hierarchy first")
            
        n = self.n_assets
        
        # Compute tree distances using LCA (Lowest Common Ancestor)
        tree_distances = self._compute_tree_distances()
        
        # Convert to adjacency weights (inverse distance)
        # Closer assets (same cluster) have higher weights
        adjacency = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                if i != j:
                    adjacency[i, j] = 1.0 / (tree_distances[i, j] + 1)
        
        # Normalize rows
        row_sums = adjacency.sum(axis=1, keepdims=True)
        row_sums = np.maximum(row_sums, 1e-10)
        adjacency = adjacency / row_sums
        
        self.adjacency_matrix = adjacency
        return adjacency
    
    def _compute_tree_distances(self) -> np.ndarray:
        """
        Compute pairwise tree distances between leaves.
        
        Tree distance = depth_i + depth_j - 2 * depth_LCA(i,j)
        """
        n = self.n_assets
        distances = np.zeros((n, n))
        
        # Get depths of each leaf to root
        depths = self._get_depths()
        
        # For each pair, find LCA depth
        for i in range(n):
            for j in range(i + 1, n):
                lca_depth = self._find_lca_depth(i, j)
                dist = depths[i] + depths[j] - 2 * lca_depth
                distances[i, j] = dist
                distances[j, i] = dist
                
        return distances
    
    def _get_depths(self) -> Dict[int, int]:
        """Get depth of each leaf from root."""
        depths = {}
        
        def traverse(node, depth):
            if node.is_leaf():
                depths[node.id] = depth
            else:
                traverse(node.left, depth + 1)
                traverse(node.right, depth + 1)
                
        traverse(self.tree_root, 0)
        return depths
    
    def _find_lca_depth(self, i: int, j: int) -> int:
        """Find depth of lowest common ancestor of leaves i and j."""
        # Build path to root for leaf i
        path_i = self._path_to_root(i)
        path_j = self._path_to_root(j)
        
        # Find first common node
        set_i = set(path_i)
        for node_id, depth in path_j:
            if node_id in set_i:
                return depth
                
        return 0
    
    def _path_to_root(self, leaf_id: int) -> List[Tuple[int, int]]:
        """Return path from leaf to root as (node_id, depth) pairs."""
        path = []
        
        def find_path(node, target, depth):
            if node is None:
                return False
            if node.is_leaf() and node.id == target:
                path.append((node.id, depth))
                return True
            if not node.is_leaf():
                if find_path(node.left, target, depth + 1):
                    path.append((node.id, depth))
                    return True
                if find_path(node.right, target, depth + 1):
                    path.append((node.id, depth))
                    return True
            return False
            
        find_path(self.tree_root, leaf_id, 0)
        return [(nid, d) for nid, d in path]
    
    def compute_cluster_risks(self, volatilities: np.ndarray, 
                               cov: np.ndarray) -> Dict[int, float]:
        """
        Compute effective risk at each cluster node.
        
        For a cluster containing assets {i_1, ..., i_k}:
        - Cluster volatility = sqrt(w' Σ w) where w is inverse-vol weighted
        
        This propagates risk information up the tree.
        """
        if self.tree_root is None:
            raise ValueError("Must call build_hierarchy first")
            
        cluster_risks = {}
        
        def compute_risk(node):
            if node.is_leaf():
                # Leaf risk = individual volatility
                cluster_risks[node.id] = volatilities[node.id]
                return [node.id], volatilities[node.id]
            else:
                # Get children info
                left_assets, left_risk = compute_risk(node.left)
                right_assets, right_risk = compute_risk(node.right)
                
                # Combine assets
                all_assets = left_assets + right_assets
                
                # Compute cluster risk using inverse-vol weighting
                inv_vol = 1.0 / np.maximum(volatilities[all_assets], 1e-10)
                weights = inv_vol / inv_vol.sum()
                
                # Extract sub-covariance
                sub_cov = cov[np.ix_(all_assets, all_assets)]
                
                # Cluster volatility
                cluster_vol = np.sqrt(weights @ sub_cov @ weights)
                
                cluster_risks[node.id] = cluster_vol
                return all_assets, cluster_vol
                
        compute_risk(self.tree_root)
        
        self.cluster_risks = cluster_risks
        return cluster_risks
    
    def compute_hrp_weights(self, volatilities: np.ndarray, 
                            cov: np.ndarray) -> np.ndarray:
        """
        Standard HRP allocation (López de Prado).
        
        1. Reorder assets by dendrogram
        2. Recursively bisect and allocate by inverse variance
        
        This is the "target" allocation that our flow approaches
        in the T → 0 limit.
        """
        if self.linkage_matrix is None:
            raise ValueError("Must call build_hierarchy first")
            
        n = self.n_assets
        weights = np.ones(n)
        
        # Get sorted indices
        sorted_idx = self.sorted_indices.copy()
        
        # Recursive bisection
        cluster_items = [sorted_idx.tolist()]
        
        while len(cluster_items) > 0:
            cluster_items = [item for sublist in 
                           [self._bisect_cluster(item, volatilities, cov) 
                            for item in cluster_items] 
                           for item in sublist if len(item) > 0]
            
        # The weights are accumulated during bisection
        # We need to redo this properly
        weights = self._recursive_bisection(sorted_idx.tolist(), cov)
        
        return weights
    
    def _recursive_bisection(self, items: List[int], cov: np.ndarray) -> np.ndarray:
        """Recursive bisection for HRP weights."""
        n = self.n_assets
        weights = np.ones(n)
        
        def bisect(items):
            if len(items) <= 1:
                return
                
            # Split in half
            mid = len(items) // 2
            left_items = items[:mid]
            right_items = items[mid:]
            
            # Compute cluster variances
            left_var = self._get_cluster_variance(left_items, cov)
            right_var = self._get_cluster_variance(right_items, cov)
            
            # Allocate inversely proportional to variance
            total_inv_var = 1/left_var + 1/right_var
            left_weight = (1/left_var) / total_inv_var
            right_weight = (1/right_var) / total_inv_var
            
            # Apply weights
            weights[left_items] *= left_weight
            weights[right_items] *= right_weight
            
            # Recurse
            bisect(left_items)
            bisect(right_items)
            
        bisect(items)
        
        return weights / weights.sum()
    
    def _get_cluster_variance(self, items: List[int], cov: np.ndarray) -> float:
        """Compute variance of equally-weighted cluster."""
        if len(items) == 1:
            return cov[items[0], items[0]]
            
        sub_cov = cov[np.ix_(items, items)]
        weights = np.ones(len(items)) / len(items)
        return weights @ sub_cov @ weights
    
    def _bisect_cluster(self, items: List[int], volatilities: np.ndarray, 
                        cov: np.ndarray) -> List[List[int]]:
        """Split cluster into two halves."""
        if len(items) <= 1:
            return [[]]
        mid = len(items) // 2
        return [items[:mid], items[mid:]]
    
    def compute_hierarchical_risks(self, volatilities: np.ndarray, 
                                    cov: np.ndarray,
                                    alpha: float = 0.5) -> np.ndarray:
        """
        HIERARCHICAL RISK PROPAGATION
        ==============================
        
        Compute effective risk for each asset that incorporates BOTH:
        1. Local risk (individual volatility)
        2. Hierarchical risk (cluster risk propagated down from the tree)
        
        The effective risk is:
            rho_i = alpha * sigma_i + (1 - alpha) * rho_cluster(i)
        
        Where rho_cluster(i) is computed by averaging the cluster risks
        along the path from leaf i to the root, weighted by depth.
        
        Args:
            volatilities: Individual asset volatilities sigma_i
            cov: Covariance matrix
            alpha: Blending parameter in [0, 1]
                   alpha = 1: Pure local risk (just volatilities)
                   alpha = 0: Pure hierarchical risk (cluster-only)
                   alpha = 0.5: Equal blend
                   
        Returns:
            Effective hierarchical risks for each asset
            
        INTERPRETATION:
        --------------
        - At alpha = 1: Standard volatility-based risk (no hierarchy)
        - At alpha = 0: Risk is entirely determined by cluster membership
        - Intermediate: Asset risk reflects both its own behavior AND
          the behavior of its cluster neighborhood at multiple scales
          
        This makes the FREE ENERGY truly hierarchical, not just the transport.
        """
        if self.tree_root is None:
            raise ValueError("Must call build_hierarchy first")
            
        # Ensure cluster risks are computed
        if self.cluster_risks is None:
            self.compute_cluster_risks(volatilities, cov)
            
        n = self.n_assets
        hierarchical_risks = np.zeros(n)
        
        # For each asset, traverse up to root and accumulate cluster risks
        for i in range(n):
            path = self._get_path_with_risks(i)
            
            if len(path) == 0:
                # Fallback to individual volatility
                hierarchical_risks[i] = volatilities[i]
                continue
                
            # Weighted average of cluster risks along path
            # Deeper clusters (closer to leaf) get more weight
            total_weight = 0.0
            weighted_risk = 0.0
            
            max_depth = max(d for _, d, _ in path) if path else 1
            
            for node_id, depth, risk in path:
                # Weight decays as we go up the tree (toward root)
                # Closer clusters (higher depth) matter more
                weight = (depth + 1) / (max_depth + 1)
                weighted_risk += weight * risk
                total_weight += weight
                
            if total_weight > 0:
                projected_cluster_risk = weighted_risk / total_weight
            else:
                projected_cluster_risk = volatilities[i]
                
            # Blend local and hierarchical
            hierarchical_risks[i] = (alpha * volatilities[i] + 
                                     (1 - alpha) * projected_cluster_risk)
        
        return hierarchical_risks
    
    def _get_path_with_risks(self, leaf_id: int) -> List[Tuple[int, int, float]]:
        """
        Get path from leaf to root with cluster risks.
        
        Returns list of (node_id, depth, cluster_risk) tuples.
        """
        path = []
        
        def find_path(node, target, depth):
            if node is None:
                return False
            if node.is_leaf():
                if node.id == target:
                    risk = self.cluster_risks.get(node.id, 0.0)
                    path.append((node.id, depth, risk))
                    return True
                return False
            else:
                # Check left subtree
                if find_path(node.left, target, depth + 1):
                    risk = self.cluster_risks.get(node.id, 0.0)
                    path.append((node.id, depth, risk))
                    return True
                # Check right subtree
                if find_path(node.right, target, depth + 1):
                    risk = self.cluster_risks.get(node.id, 0.0)
                    path.append((node.id, depth, risk))
                    return True
            return False
            
        find_path(self.tree_root, leaf_id, 0)
        return path
    
    def compute_multiscale_risks(self, volatilities: np.ndarray,
                                  cov: np.ndarray,
                                  scale_weights: np.ndarray = None) -> np.ndarray:
        """
        MULTI-SCALE RISK DECOMPOSITION
        ===============================
        
        More sophisticated version that decomposes risk at each hierarchy level.
        
        For a tree of depth D, computes:
            rho_i = sum_{d=0}^{D} w_d * rho_i^{(d)}
            
        Where:
            rho_i^{(d)} = risk of the cluster containing i at depth d
            w_d = weight for scale d (sums to 1)
            
        Default weights: exponentially decaying from leaves to root
        """
        if self.tree_root is None:
            raise ValueError("Must call build_hierarchy first")
            
        if self.cluster_risks is None:
            self.compute_cluster_risks(volatilities, cov)
            
        n = self.n_assets
        
        # Get max depth
        max_depth = self._get_max_depth()
        
        if scale_weights is None:
            # Default: exponential decay toward root
            # More weight on local (deep) scales
            scale_weights = np.exp(-0.5 * np.arange(max_depth + 1))
            scale_weights = scale_weights / scale_weights.sum()
        
        multiscale_risks = np.zeros(n)
        
        for i in range(n):
            # Get risk at each scale
            scale_risks = self._get_risks_at_scales(i, max_depth)
            
            # Weighted sum
            multiscale_risks[i] = np.sum(scale_weights[:len(scale_risks)] * 
                                         np.array(scale_risks))
            
        return multiscale_risks
    
    def _get_max_depth(self) -> int:
        """Get maximum depth of the tree."""
        def depth(node):
            if node is None or node.is_leaf():
                return 0
            return 1 + max(depth(node.left), depth(node.right))
        return depth(self.tree_root)
    
    def _get_risks_at_scales(self, leaf_id: int, max_depth: int) -> List[float]:
        """Get cluster risks at each scale (depth) for a given leaf."""
        path = self._get_path_with_risks(leaf_id)
        
        # Sort by depth (descending - leaf first)
        path_sorted = sorted(path, key=lambda x: -x[1])
        
        # Extract risks
        risks = [r for _, _, r in path_sorted]
        
        # Pad if needed
        while len(risks) < max_depth + 1:
            risks.append(risks[-1] if risks else 0.0)
            
        return risks[:max_depth + 1]


# =============================================================================
# STEP 4: FREE ENERGY FUNCTIONAL
# =============================================================================

class FreeEnergyFunctional:
    """
    The free energy functional F_t(p) that drives portfolio evolution.
    
    F_t(p) = Σ_i p_i ρ_i(t) + T Σ_i p_i log(p_i)
    
    Where:
    - p_i = capital weight of asset i (probability distribution)
    - ρ_i(t) = effective risk from HRP structure (time-varying)
    - T = temperature parameter (entropy regularization)
    
    PHYSICAL INTERPRETATION:
    -----------------------
    - First term: "Energy" - penalizes allocation to risky assets
    - Second term: "Entropy" - penalizes concentrated portfolios
    
    TEMPERATURE T CONTROLS:
    ----------------------
    - T → 0: Minimize risk only → concentrate in lowest-risk assets
    - T → ∞: Maximize entropy only → equal-weight portfolio (1/N)
    - Intermediate T: Balance risk and diversification
    
    The equilibrium distribution is Gibbs-Boltzmann:
        p_i* ∝ exp(-ρ_i / T)
    """
    
    def __init__(self, n_assets: int):
        self.n_assets = n_assets
        self.risks = None  # ρ_i(t)
        self.T = 1.0       # Temperature
        
    def set_risks(self, risks: np.ndarray):
        """Set the risk potential ρ_i(t)."""
        self.risks = risks
        
    def set_temperature(self, T: float):
        """
        Set temperature parameter.
        
        Guidelines:
        - T ~ median(risks): Balanced regime
        - T < median(risks): Risk-dominated
        - T > median(risks): Entropy-dominated
        """
        self.T = max(T, 1e-10)  # Prevent T=0
        
    def evaluate(self, p: np.ndarray) -> float:
        """
        Compute F(p) = Σ_i p_i ρ_i + T Σ_i p_i log(p_i)
        """
        if self.risks is None:
            raise ValueError("Must set risks first")
            
        # Avoid log(0)
        p_safe = np.maximum(p, 1e-15)
        
        # Risk term (internal energy)
        energy = np.sum(p * self.risks)
        
        # Entropy term (negative because we maximize entropy)
        entropy = self.T * np.sum(p_safe * np.log(p_safe))
        
        return energy + entropy
    
    def gradient(self, p: np.ndarray) -> np.ndarray:
        """
        Compute ∂F/∂p_i = ρ_i + T(1 + log(p_i))
        
        This is the "chemical potential" μ_i.
        Capital flows from high to low chemical potential.
        """
        p_safe = np.maximum(p, 1e-15)
        return self.risks + self.T * (1 + np.log(p_safe))
    
    def gibbs_equilibrium(self) -> np.ndarray:
        """
        Analytical equilibrium (stationary) distribution.
        
        p_i* = exp(-ρ_i/T) / Z
        
        where Z = Σ_j exp(-ρ_j/T) is the partition function.
        """
        log_p = -self.risks / self.T
        log_p -= np.max(log_p)  # Numerical stability
        p = np.exp(log_p)
        return p / np.sum(p)
    
    def compute_entropy(self, p: np.ndarray) -> float:
        """
        Shannon entropy: S(p) = -Σ_i p_i log(p_i)
        
        S ∈ [0, log(N)]
        - S = 0: Concentrated in one asset
        - S = log(N): Uniform distribution
        """
        p_safe = np.maximum(p, 1e-15)
        return -np.sum(p_safe * np.log(p_safe))
    
    def compute_herfindahl(self, p: np.ndarray) -> float:
        """
        Herfindahl-Hirschman Index: HHI = Σ_i p_i²
        
        HHI ∈ [1/N, 1]
        - HHI = 1: Full concentration
        - HHI = 1/N: Equal weights
        
        Effective number of assets: N_eff = 1/HHI
        """
        return np.sum(p ** 2)


# =============================================================================
# STEP 5: CAPITAL FLOW DYNAMICS - MASTER EQUATION
# =============================================================================

class MasterEquationFlow:
    """
    DISCRETE MASTER EQUATION FOR CAPITAL DYNAMICS
    ==============================================
    
    The master equation describes probability flow on a discrete state space:
    
        ∂p_i/∂t = Σ_j [ W_{ji}(t) p_j - W_{ij}(t) p_i ]
        
    Where:
    - W_{ij}(t) = transition rate from state i to state j
    - First term: probability flowing INTO state i from all states j
    - Second term: probability flowing OUT OF state i to all states j
    
    TRANSITION RATES:
    ----------------
    We use entropy-regularized (Boltzmann-like) transition rates:
    
        W_{ij}(t) ∝ A_{ij} · exp( -(ρ_i(t) - ρ_j(t)) / (2T) )
        
    Where:
    - A_{ij} = HRP tree adjacency (geometry)
    - ρ_i(t) = effective risk at time t
    - T = temperature (regularization strength)
    
    INTERPRETATION:
    --------------
    - Capital flows from high-risk to low-risk assets
    - Transition rates satisfy detailed balance at equilibrium
    - Adjacency matrix A_{ij} restricts flow to "nearby" assets in tree
    
    CONNECTION TO OPTIMAL TRANSPORT:
    --------------------------------
    This is the DISCRETE ANALOG of entropy-regularized optimal transport.
    
    The continuous limit gives the Fokker-Planck equation:
        ∂p/∂t = ∇·(p ∇V) + T ∇²p
        
    which is the Wasserstein gradient flow of the free energy:
        ∂p/∂t = -∇_W F[p]
    """
    
    def __init__(self, n_assets: int, adjacency: np.ndarray, free_energy: FreeEnergyFunctional):
        """
        Args:
            n_assets: Number of assets
            adjacency: HRP tree adjacency matrix A_{ij}
            free_energy: Free energy functional F(p)
        """
        self.n_assets = n_assets
        self.adjacency = adjacency
        self.free_energy = free_energy
        
        # State
        self.p = np.ones(n_assets) / n_assets  # Initial: uniform
        self.t = 0.0
        
        # History
        self.p_history = [self.p.copy()]
        self.F_history = [free_energy.evaluate(self.p)]
        self.time_history = [0.0]
        
    def compute_transition_rates(self) -> np.ndarray:
        """
        Compute transition rate matrix W_{ij}(t).
        
        W_{ij} ∝ A_{ij} · exp( -(ρ_i - ρ_j) / (2T) )
        
        This satisfies DETAILED BALANCE at Gibbs equilibrium:
            W_{ij} p_j* = W_{ji} p_i*
            
        Which ensures the flow converges to p*.
        """
        risks = self.free_energy.risks
        T = self.free_energy.T
        
        # Risk differences
        delta_rho = risks[:, np.newaxis] - risks[np.newaxis, :]  # (N x N)
        
        # Boltzmann factor: exp(-(ρ_i - ρ_j) / 2T)
        # Flow i → j is enhanced when ρ_i > ρ_j (high risk flows to low risk)
        boltzmann = np.exp(-delta_rho / (2 * T))
        
        # Apply adjacency (only connected nodes can exchange)
        W = self.adjacency * boltzmann
        
        # Zero diagonal (no self-transitions)
        np.fill_diagonal(W, 0)
        
        # Normalize rows so outflow rates are bounded
        row_sums = W.sum(axis=1, keepdims=True)
        row_sums = np.maximum(row_sums, 1e-10)
        W = W / row_sums
        
        return W
    
    def compute_rhs(self, p: np.ndarray, W: np.ndarray) -> np.ndarray:
        """
        Compute right-hand side of master equation.
        
        ∂p_i/∂t = Σ_j [ W_{ji} p_j - W_{ij} p_i ]
                = (W^T @ p)_i - p_i Σ_j W_{ij}
                = (W^T @ p)_i - p_i · (outflow rate)_i
        """
        # Inflow: probability flowing into state i
        inflow = W.T @ p  # Σ_j W_{ji} p_j
        
        # Outflow: probability flowing out of state i
        outflow_rate = W.sum(axis=1)  # Σ_j W_{ij}
        outflow = p * outflow_rate
        
        return inflow - outflow
    
    def step(self, dt: float) -> np.ndarray:
        """
        Single Euler step of the master equation.
        
        p(t + dt) = p(t) + dt · ∂p/∂t
        """
        W = self.compute_transition_rates()
        rhs = self.compute_rhs(self.p, W)
        
        # Euler step
        p_new = self.p + dt * rhs
        
        # Project onto probability simplex
        p_new = self.project_simplex(p_new)
        
        # Update state
        self.p = p_new
        self.t += dt
        
        return p_new
    
    def project_simplex(self, p: np.ndarray) -> np.ndarray:
        """
        Project onto probability simplex using Duchi et al. algorithm.
        
        Solves: argmin_q ||q - p||² s.t. q ≥ 0, Σq = 1
        """
        n = len(p)
        
        # Sort descending
        u = np.sort(p)[::-1]
        
        # Find threshold
        cssv = np.cumsum(u)
        rho_indices = np.nonzero(u * np.arange(1, n + 1) > (cssv - 1))[0]
        
        if len(rho_indices) == 0:
            # Fallback: uniform
            return np.ones(n) / n
            
        rho = rho_indices[-1]
        theta = (cssv[rho] - 1) / (rho + 1)
        
        return np.maximum(p - theta, 0)
    
    def run(self, dt: float = 0.01, n_steps: int = 1000, 
            tol: float = 1e-8, record_interval: int = 10) -> Tuple[np.ndarray, List[float]]:
        """
        Run the master equation flow to equilibrium.
        
        Args:
            dt: Time step
            n_steps: Maximum number of steps
            tol: Convergence tolerance on |dp|
            record_interval: Record history every N steps
            
        Returns:
            Final weights, free energy history
        """
        for i in range(n_steps):
            p_old = self.p.copy()
            
            self.step(dt)
            
            # Check convergence
            dp = np.max(np.abs(self.p - p_old))
            
            # Record history
            if i % record_interval == 0:
                self.p_history.append(self.p.copy())
                self.F_history.append(self.free_energy.evaluate(self.p))
                self.time_history.append(self.t)
            
            if dp < tol:
                print(f"    Master equation converged at step {i}, |dp| = {dp:.2e}")
                break
                
        # Final record
        self.p_history.append(self.p.copy())
        self.F_history.append(self.free_energy.evaluate(self.p))
        self.time_history.append(self.t)
        
        return self.p, self.F_history


# =============================================================================
# STEP 6: TIME STEPPING - DYNAMIC EVOLUTION
# =============================================================================

class DynamicEntropyFlow:
    """
    FULL DYNAMIC EVOLUTION WITH TIME-VARYING PARAMETERS
    ====================================================
    
    At each rebalancing time t_k:
    1. Update covariance Σ(t_k) from recent data
    2. Update HRP structure (optionally)
    3. Update effective risks ρ(t_k)
    4. Evolve p(t) via master equation to new equilibrium
    
    This creates a trajectory of capital allocations p(t_0), p(t_1), ...
    that adapts to changing market conditions.
    """
    
    def __init__(self, preprocessor: DataPreprocessor, 
                 window: int = 60, temperature: float = None,
                 update_hrp_frequency: int = 20,
                 alpha: float = 0.5):
        """
        Args:
            preprocessor: Data handler
            window: Rolling window for covariance
            temperature: Entropy regularization (None = auto)
            update_hrp_frequency: Rebuild HRP tree every N rebalance periods
            alpha: Hierarchical risk blending parameter in [0, 1]
                   alpha = 1: Pure local risk (volatilities only)
                   alpha = 0: Pure hierarchical risk (cluster-based)
                   alpha = 0.5: Equal blend (DEFAULT - recommended)
        """
        self.preprocessor = preprocessor
        self.n_assets = preprocessor.n_assets
        
        # Components
        self.risk_estimator = RiskEstimator(preprocessor.log_returns, window)
        self.hrp = HRPGeometry(self.n_assets)
        self.free_energy = FreeEnergyFunctional(self.n_assets)
        
        # Parameters
        self.window = window
        self.temperature = temperature
        self.update_hrp_freq = update_hrp_frequency
        self.alpha = alpha  # Hierarchical risk blending
        
        # State
        self.current_weights = np.ones(self.n_assets) / self.n_assets
        self.current_time = window  # Start after first window
        
        # History
        self.weight_history = []
        self.time_indices = []
        self.entropy_history = []
        self.herfindahl_history = []
        self.hrp_weights_history = []
        self.hierarchical_risks_history = []  # Track hierarchical risks
        
    def initialize(self, t: int = None):
        """
        Initialize at time t with first HRP structure.
        
        HIERARCHICAL RISK BELIEF SYSTEM:
        --------------------------------
        The effective risk for each asset is NOT just its volatility.
        It incorporates the cluster risk structure:
        
            rho_i = alpha * sigma_i + (1 - alpha) * rho_cluster(i)
            
        This makes the FREE ENERGY truly hierarchical.
        """
        if t is None:
            t = self.window
            
        # Estimate covariance
        cov = self.risk_estimator.estimate_covariance(t)
        corr = self.risk_estimator.get_correlation(t)
        vols = self.risk_estimator.get_volatilities(t)
        
        # Build HRP tree
        self.hrp.build_hierarchy(corr, method='ward')
        self.hrp.build_tree_adjacency()
        self.hrp.compute_cluster_risks(vols, cov)
        
        # Set temperature (auto if not specified)
        if self.temperature is None:
            # Use median volatility as temperature scale
            self.temperature = np.median(vols)
        self.free_energy.set_temperature(self.temperature)
        
        # CRITICAL FIX: Use HIERARCHICAL risks, not just volatilities
        # This is the core of the hierarchical risk belief system
        hierarchical_risks = self.hrp.compute_hierarchical_risks(vols, cov, self.alpha)
        self.free_energy.set_risks(hierarchical_risks)
        
        # Initialize weights uniformly
        self.current_weights = np.ones(self.n_assets) / self.n_assets
        self.current_time = t
        
        print(f"  Initialized at t={t}, T={self.temperature:.6f}, alpha={self.alpha:.2f}")
        print(f"  Risk range: local [{vols.min():.4f}, {vols.max():.4f}] -> "
              f"hierarchical [{hierarchical_risks.min():.4f}, {hierarchical_risks.max():.4f}]")
        
    def rebalance_step(self, t: int, update_hrp: bool = False, 
                       flow_steps: int = 500, flow_dt: float = 0.02) -> np.ndarray:
        """
        Single rebalancing step at time t.
        
        1. Update risk estimates (covariance, volatilities)
        2. Optionally update HRP structure (tree geometry)
        3. Compute HIERARCHICAL risks (not just volatilities!)
        4. Run master equation to new equilibrium
        
        The hierarchical risk rho_i incorporates both local and cluster information:
            rho_i = alpha * sigma_i + (1 - alpha) * rho_cluster(i)
        """
        # Update covariance and risks
        cov = self.risk_estimator.estimate_covariance(t)
        corr = self.risk_estimator.get_correlation(t)
        vols = self.risk_estimator.get_volatilities(t)
        
        # Update HRP if requested
        if update_hrp:
            self.hrp.build_hierarchy(corr, method='ward')
            self.hrp.build_tree_adjacency()
            
        self.hrp.compute_cluster_risks(vols, cov)
        
        # CRITICAL: Compute HIERARCHICAL risks
        # This is what makes risk beliefs truly hierarchical
        hierarchical_risks = self.hrp.compute_hierarchical_risks(vols, cov, self.alpha)
        self.free_energy.set_risks(hierarchical_risks)
        
        # Create master equation with current state
        flow = MasterEquationFlow(
            self.n_assets,
            self.hrp.adjacency_matrix,
            self.free_energy
        )
        flow.p = self.current_weights.copy()  # Start from current allocation
        
        # Run flow to new equilibrium
        new_weights, _ = flow.run(dt=flow_dt, n_steps=flow_steps, tol=1e-7)
        
        # Update state
        self.current_weights = new_weights
        self.current_time = t
        
        # Record history
        self.weight_history.append(new_weights.copy())
        self.time_indices.append(t)
        self.entropy_history.append(self.free_energy.compute_entropy(new_weights))
        self.herfindahl_history.append(self.free_energy.compute_herfindahl(new_weights))
        self.hierarchical_risks_history.append(hierarchical_risks.copy())
        
        # Also compute HRP weights for comparison
        hrp_weights = self.hrp.compute_hrp_weights(vols, cov)
        self.hrp_weights_history.append(hrp_weights)
        
        return new_weights
    
    def run_backtest(self, start_t: int = None, end_t: int = None,
                     rebalance_frequency: int = 5) -> Dict:
        """
        Run full backtest with periodic rebalancing.
        
        Args:
            start_t: Start time index
            end_t: End time index
            rebalance_frequency: Rebalance every N periods
            
        Returns:
            Dictionary with results
        """
        if start_t is None:
            start_t = self.window
        if end_t is None:
            end_t = self.preprocessor.n_periods - 1
            
        # Initialize
        self.initialize(start_t)
        
        # Initial record
        self.weight_history.append(self.current_weights.copy())
        self.time_indices.append(start_t)
        self.entropy_history.append(self.free_energy.compute_entropy(self.current_weights))
        self.herfindahl_history.append(self.free_energy.compute_herfindahl(self.current_weights))
        
        cov = self.risk_estimator.estimate_covariance(start_t)
        vols = self.risk_estimator.get_volatilities(start_t)
        self.hrp_weights_history.append(self.hrp.compute_hrp_weights(vols, cov))
        
        # Rebalancing loop
        rebalance_count = 0
        for t in range(start_t + rebalance_frequency, end_t + 1, rebalance_frequency):
            rebalance_count += 1
            
            # Decide whether to update HRP
            update_hrp = (rebalance_count % self.update_hrp_freq == 0)
            
            self.rebalance_step(t, update_hrp=update_hrp)
            
            if rebalance_count % 10 == 0:
                eff_n = 1 / self.herfindahl_history[-1]
                print(f"    t={t}: Eff.N = {eff_n:.1f}, Entropy = {self.entropy_history[-1]:.3f}")
        
        # Compile results
        results = {
            'weights': np.array(self.weight_history),
            'times': np.array(self.time_indices),
            'entropy': np.array(self.entropy_history),
            'herfindahl': np.array(self.herfindahl_history),
            'hrp_weights': np.array(self.hrp_weights_history),
            'hierarchical_risks': np.array(self.hierarchical_risks_history) if self.hierarchical_risks_history else None,
            'final_weights': self.current_weights,
            'n_rebalances': rebalance_count,
            'alpha': self.alpha  # Record the blending parameter
        }
        
        return results


# =============================================================================
# MARKOWITZ MINIMUM VARIANCE PORTFOLIO
# =============================================================================

class MarkowitzOptimizer:
    """
    Classical Markowitz minimum variance optimization.
    
    min_w  w' Σ w
    s.t.   Σ w_i = 1
           w_i ≥ 0  (optional)
    
    This is the "efficient frontier" at zero target return.
    """
    
    def __init__(self, cov: np.ndarray, expected_returns: np.ndarray = None):
        self.cov = cov
        self.n = cov.shape[0]
        self.expected_returns = expected_returns
        
    def minimum_variance(self, long_only: bool = True) -> np.ndarray:
        """
        Compute minimum variance portfolio.
        """
        n = self.n
        
        if long_only:
            # Constrained optimization
            def objective(w):
                return w @ self.cov @ w
                
            def gradient(w):
                return 2 * self.cov @ w
                
            # Constraints
            constraints = [
                {'type': 'eq', 'fun': lambda w: np.sum(w) - 1}  # Sum to 1
            ]
            bounds = [(0, 1) for _ in range(n)]  # Long only
            
            # Initial guess
            w0 = np.ones(n) / n
            
            result = minimize(objective, w0, method='SLSQP', 
                            jac=gradient, bounds=bounds, constraints=constraints)
            
            return result.x
        else:
            # Analytical solution (unconstrained except sum=1)
            cov_inv = np.linalg.pinv(self.cov)
            ones = np.ones(n)
            w = cov_inv @ ones / (ones @ cov_inv @ ones)
            return w
    
    def efficient_frontier(self, n_points: int = 50, 
                          long_only: bool = True) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Compute efficient frontier.
        
        Returns:
            returns: Array of portfolio returns
            volatilities: Array of portfolio volatilities
            weights: Array of portfolio weights
        """
        if self.expected_returns is None:
            raise ValueError("Need expected returns for efficient frontier")
            
        # Get return range
        min_ret = np.min(self.expected_returns)
        max_ret = np.max(self.expected_returns)
        
        target_returns = np.linspace(min_ret * 0.9, max_ret * 1.1, n_points)
        
        returns = []
        volatilities = []
        weights_list = []
        
        for target in target_returns:
            try:
                w = self._optimize_for_return(target, long_only)
                port_ret = w @ self.expected_returns
                port_vol = np.sqrt(w @ self.cov @ w)
                
                returns.append(port_ret)
                volatilities.append(port_vol)
                weights_list.append(w)
            except:
                continue
                
        return np.array(returns), np.array(volatilities), np.array(weights_list)
    
    def _optimize_for_return(self, target_return: float, 
                             long_only: bool = True) -> np.ndarray:
        """Optimize for minimum variance at target return."""
        n = self.n
        
        def objective(w):
            return w @ self.cov @ w
            
        constraints = [
            {'type': 'eq', 'fun': lambda w: np.sum(w) - 1},
            {'type': 'eq', 'fun': lambda w: w @ self.expected_returns - target_return}
        ]
        
        if long_only:
            bounds = [(0, 1) for _ in range(n)]
        else:
            bounds = None
            
        w0 = np.ones(n) / n
        
        result = minimize(objective, w0, method='SLSQP', 
                        bounds=bounds, constraints=constraints)
        
        return result.x


# =============================================================================
# GPU-ACCELERATED EFFICIENT FRONTIER
# =============================================================================

class GPUEfficientFrontier:
    """
    GPU-accelerated efficient frontier computation using PyTorch.
    
    Uses gradient descent on the GPU for large-scale optimization.
    """
    
    def __init__(self, cov: np.ndarray, expected_returns: np.ndarray):
        self.n = cov.shape[0]
        
        if GPU_AVAILABLE:
            self.cov_tensor = torch.tensor(cov, dtype=torch.float32, device=DEVICE)
            self.ret_tensor = torch.tensor(expected_returns, dtype=torch.float32, device=DEVICE)
            self.device = DEVICE
        else:
            # CPU fallback
            self.cov_tensor = torch.tensor(cov, dtype=torch.float32)
            self.ret_tensor = torch.tensor(expected_returns, dtype=torch.float32)
            self.device = torch.device('cpu')
            
    def optimize_portfolio(self, target_return: float = None, 
                          risk_aversion: float = None,
                          n_iter: int = 1000, lr: float = 0.01) -> np.ndarray:
        """
        Optimize portfolio using GPU-accelerated gradient descent.
        
        If target_return specified: min variance s.t. return >= target
        If risk_aversion specified: max return - λ * variance
        """
        n = self.n
        
        # Initialize weights (use log-space for automatic positivity)
        log_w = torch.zeros(n, requires_grad=True, device=self.device)
        
        optimizer = torch.optim.Adam([log_w], lr=lr)
        
        for i in range(n_iter):
            optimizer.zero_grad()
            
            # Softmax to get valid weights
            w = torch.softmax(log_w, dim=0)
            
            # Portfolio statistics
            port_ret = torch.sum(w * self.ret_tensor)
            port_var = w @ self.cov_tensor @ w
            
            # Loss function
            if risk_aversion is not None:
                loss = -port_ret + risk_aversion * port_var
            elif target_return is not None:
                # Penalty for not meeting target return
                return_penalty = 1000 * torch.relu(target_return - port_ret) ** 2
                loss = port_var + return_penalty
            else:
                # Minimum variance
                loss = port_var
            
            loss.backward()
            optimizer.step()
            
        # Final weights
        with torch.no_grad():
            w = torch.softmax(log_w, dim=0)
            
        return w.cpu().numpy()
    
    def compute_frontier(self, n_points: int = 100) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Compute efficient frontier using GPU.
        """
        # Get return range
        min_ret = self.ret_tensor.min().item()
        max_ret = self.ret_tensor.max().item()
        
        # Use risk aversion sweep (more stable than return targeting)
        risk_aversions = np.logspace(-2, 3, n_points)
        
        returns = []
        volatilities = []
        weights_list = []
        
        print(f"  Computing efficient frontier on {self.device}...")
        t0 = time.time()
        
        for ra in risk_aversions:
            w = self.optimize_portfolio(risk_aversion=ra, n_iter=500, lr=0.05)
            
            port_ret = w @ self.ret_tensor.cpu().numpy()
            port_vol = np.sqrt(w @ self.cov_tensor.cpu().numpy() @ w)
            
            returns.append(port_ret)
            volatilities.append(port_vol)
            weights_list.append(w)
            
        print(f"  Frontier computed in {time.time() - t0:.2f}s")
        
        return np.array(returns), np.array(volatilities), np.array(weights_list)


# =============================================================================
# QUANTUM CONSISTENCY CHECK - CONCEPTUAL ANALYSIS
# =============================================================================

class QuantumConsistencyAnalysis:
    """
    QUANTUM INTERPRETATION OF THE CLASSICAL FLOW
    =============================================
    
    This class provides conceptual analysis of how the classical master equation
    relates to quantum (Lindblad) dynamics.
    
    NO quantum simulation is performed - this is theoretical exposition only.
    """
    
    @staticmethod
    def explain_density_matrix_correspondence():
        """
        How p(t) corresponds to the diagonal of a density matrix ρ(t).
        """
        explanation = """
    ===========================================================================
    DENSITY MATRIX CORRESPONDENCE
    ===========================================================================
    
    In quantum mechanics, a mixed state is described by a density matrix rho:
    
        rho = Sum_a p_a |psi_a><psi_a|
        
    The density matrix rho is an NxN Hermitian, positive semi-definite matrix
    with Tr(rho) = 1.
    
    KEY CORRESPONDENCE:
    ------------------
    In the "asset basis" {|i>}, where each |i> represents being fully invested
    in asset i, our classical probability p_i corresponds to:
    
        p_i = <i|rho|i> = rho_ii  (diagonal elements)
        
    This is the POPULATION of state |i>.
    
    The off-diagonal elements rho_ij (i != j) represent QUANTUM COHERENCES:
    
        rho_ij = <i|rho|j>  (superposition between assets i and j)
        
    In finance, these would represent "quantum superposition" between assets,
    which has no classical analog.
    
    OUR CLASSICAL MODEL assumes rho is DIAGONAL:
    
        rho = diag(p_1, p_2, ..., p_N)
        
    This is the FULLY DECOHERED state - no quantum superpositions.
        """
        return explanation
    
    @staticmethod
    def explain_lindblad_decoherence():
        """
        How the classical master equation arises from Lindblad dynamics.
        """
        explanation = """
    ===========================================================================
    LINDBLAD DYNAMICS AND DECOHERENCE
    ===========================================================================
    
    The Lindblad master equation describes open quantum systems:
    
        d(rho)/dt = -i[H, rho] + Sum_k gamma_k (L_k rho L_k^dag - 0.5{L_k^dag L_k, rho})
        
    Where:
    - H = Hamiltonian (unitary evolution)
    - L_k = Lindblad (jump) operators (dissipation)
    - gamma_k = dissipation rates
    
    DERIVING THE CLASSICAL LIMIT:
    ----------------------------
    
    1. HAMILTONIAN: Set H = diag(rho_1, ..., rho_N) where rho_i is our risk.
       This gives -i[H, rho] which only affects off-diagonal elements.
       
    2. JUMP OPERATORS: Use L_ij = |i><j| (transition from j to i).
       This causes population transfer between states.
       
    3. STRONG DECOHERENCE: Add pure dephasing L_i = |i><i| with large rate.
       This rapidly kills off-diagonal coherences: rho_ij -> 0 for i != j.
       
    RESULT: In the strong decoherence limit, the diagonal elements satisfy:
    
        dp_i/dt = Sum_j [ W_ji p_j - W_ij p_i ]
        
    This is EXACTLY our classical master equation!
    
    The transition rates W_ij emerge from the Lindblad rates gamma_ij and satisfy
    detailed balance when derived from thermal equilibrium.
    
    PHYSICAL INTERPRETATION:
    -----------------------
    - The "bath" (market environment) continuously measures the portfolio
    - This measurement destroys quantum superpositions (coherences)
    - Only the "classical" populations p_i remain observable
        """
        return explanation
    
    @staticmethod
    def explain_coherence_effects():
        """
        What would change if off-diagonal terms were retained.
        """
        explanation = """
    ===========================================================================
    EFFECTS OF QUANTUM COHERENCES
    ===========================================================================
    
    If we retained off-diagonal coherences rho_ij (i != j), the dynamics would be:
    
    1. OSCILLATIONS: The Hamiltonian term -i[H, rho] causes coherences to 
       oscillate at frequencies omega_ij = (rho_i - rho_j)/hbar.
       
       In finance terms: capital would "oscillate" between correlated assets
       at frequencies determined by risk differences.
       
    2. QUANTUM INTERFERENCE: Transition probabilities would depend on coherences:
       
       P(i->j) ~ |<j|U|i>|^2 (coherent)  vs  P(i->j) ~ W_ij (incoherent)
       
       This could lead to CONSTRUCTIVE or DESTRUCTIVE interference in capital
       flow between certain asset pairs.
       
    3. ENTANGLEMENT: Multiple assets could become entangled, meaning their
       correlations exceed what's classically possible.
       
    WHY THIS IS UNPHYSICAL FOR FINANCE:
    ----------------------------------
    - Capital is a classical quantity (countable money)
    - Markets decohere extremely rapidly (many interacting agents)
    - No mechanism exists for maintaining financial "superpositions"
    
    The classical limit (diagonal rho) is therefore the CORRECT description.
        """
        return explanation
    
    @staticmethod
    def explain_classical_observables():
        """
        Why classical weights are the correct observable output.
        """
        explanation = """
    ===========================================================================
    CLASSICAL WEIGHTS AS OBSERVABLES
    ===========================================================================
    
    In quantum mechanics, observables are Hermitian operators. The expectation
    value of observable A in state rho is:
    
        <A> = Tr(rho A)
        
    For the "portfolio occupation number" N_i = |i><i| (are we in asset i?):
    
        <N_i> = Tr(rho |i><i|) = <i|rho|i> = rho_ii = p_i
        
    This shows that the DIAGONAL ELEMENTS p_i are the physically observable
    quantities - the capital allocated to each asset.
    
    WHY ONLY DIAGONALS MATTER:
    -------------------------
    1. MEASUREMENT: When you "measure" your portfolio (look at your holdings),
       you collapse any superposition to definite positions.
       
    2. MARKET REALITY: Trades are executed at definite prices for definite
       quantities. The market "measures" your position.
       
    3. RISK CALCULATION: Portfolio risk w'Sigma*w uses only the weights w = p,
       not any "coherence" terms.
       
    CONCLUSION:
    ----------
    The classical probability distribution p(t) is both:
    - Theoretically justified (decohered limit of quantum dynamics)
    - Operationally correct (the actual observable capital allocation)
    
    The quantum formalism provides a CONSISTENT EXTENSION that reduces to
    the classical model under realistic market conditions.
        """
        return explanation
    
    @staticmethod
    def print_full_analysis():
        """Print complete quantum consistency analysis."""
        qa = QuantumConsistencyAnalysis
        print(qa.explain_density_matrix_correspondence())
        print(qa.explain_lindblad_decoherence())
        print(qa.explain_coherence_effects())
        print(qa.explain_classical_observables())


# =============================================================================
# VISUALIZATION
# =============================================================================

def plot_comprehensive_results(flow_results: Dict, markowitz_weights: np.ndarray,
                               hrp_weights: np.ndarray, frontier_data: Tuple,
                               cov: np.ndarray, expected_returns: np.ndarray,
                               save_path: str = None):
    """
    Generate comprehensive visualization of results.
    """
    fig = plt.figure(figsize=(20, 16))
    
    # 1. Efficient Frontier with portfolio positions
    ax1 = fig.add_subplot(2, 3, 1)
    
    ef_rets, ef_vols, _ = frontier_data
    ax1.plot(ef_vols * np.sqrt(252) * 100, ef_rets * 252 * 100, 'b-', 
             linewidth=2, label='Efficient Frontier')
    
    # Plot individual portfolios
    def plot_portfolio(w, name, color, marker):
        vol = np.sqrt(w @ cov @ w) * np.sqrt(252) * 100
        ret = (w @ expected_returns) * 252 * 100
        ax1.scatter([vol], [ret], c=color, s=150, marker=marker, 
                   label=f'{name}', zorder=5, edgecolors='black')
        
    plot_portfolio(flow_results['final_weights'], 'Entropy Flow', 'red', 'o')
    plot_portfolio(markowitz_weights, 'Min Variance', 'green', 's')
    plot_portfolio(hrp_weights, 'HRP', 'purple', '^')
    
    ax1.set_xlabel('Volatility (% annualized)')
    ax1.set_ylabel('Return (% annualized)')
    ax1.set_title('Efficient Frontier Comparison')
    ax1.legend(loc='upper left')
    ax1.grid(True, alpha=0.3)
    
    # 2. Weight distribution comparison
    ax2 = fig.add_subplot(2, 3, 2)
    
    n_assets = len(flow_results['final_weights'])
    x = np.arange(min(50, n_assets))  # Show first 50 assets
    width = 0.25
    
    ax2.bar(x - width, flow_results['final_weights'][:len(x)], width, 
            label='Entropy Flow', alpha=0.7, color='red')
    ax2.bar(x, markowitz_weights[:len(x)], width, 
            label='Min Variance', alpha=0.7, color='green')
    ax2.bar(x + width, hrp_weights[:len(x)], width, 
            label='HRP', alpha=0.7, color='purple')
    
    ax2.set_xlabel('Asset Index')
    ax2.set_ylabel('Weight')
    ax2.set_title('Weight Distribution (First 50 Assets)')
    ax2.legend()
    
    # 3. Weight evolution over time
    ax3 = fig.add_subplot(2, 3, 3)
    
    weights_arr = flow_results['weights']
    times = flow_results['times']
    
    # Plot top 10 assets by final weight
    top_10 = np.argsort(flow_results['final_weights'])[-10:]
    for i in top_10:
        ax3.plot(times, weights_arr[:, i], alpha=0.7, linewidth=1.5)
        
    ax3.set_xlabel('Time Index')
    ax3.set_ylabel('Weight')
    ax3.set_title('Weight Evolution (Top 10 Assets)')
    ax3.grid(True, alpha=0.3)
    
    # 4. Entropy evolution
    ax4 = fig.add_subplot(2, 3, 4)
    
    ax4.plot(times, flow_results['entropy'], 'b-', linewidth=2)
    ax4.axhline(np.log(n_assets), color='r', linestyle='--', 
                label=f'Max entropy (log N = {np.log(n_assets):.2f})')
    
    ax4.set_xlabel('Time Index')
    ax4.set_ylabel('Shannon Entropy')
    ax4.set_title('Portfolio Entropy Over Time')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    # 5. Effective N (diversification)
    ax5 = fig.add_subplot(2, 3, 5)
    
    eff_n = 1 / np.array(flow_results['herfindahl'])
    ax5.plot(times, eff_n, 'g-', linewidth=2, label='Entropy Flow')
    
    # Compare with others
    eff_n_mv = 1 / np.sum(markowitz_weights ** 2)
    eff_n_hrp = 1 / np.sum(hrp_weights ** 2)
    
    ax5.axhline(eff_n_mv, color='green', linestyle='--', alpha=0.7, 
                label=f'Min Var: {eff_n_mv:.1f}')
    ax5.axhline(eff_n_hrp, color='purple', linestyle='--', alpha=0.7,
                label=f'HRP: {eff_n_hrp:.1f}')
    ax5.axhline(n_assets, color='red', linestyle=':', alpha=0.7,
                label=f'Max (N={n_assets})')
    
    ax5.set_xlabel('Time Index')
    ax5.set_ylabel('Effective N (1/HHI)')
    ax5.set_title('Portfolio Diversification')
    ax5.legend()
    ax5.grid(True, alpha=0.3)
    
    # 6. Comparison with HRP over time
    ax6 = fig.add_subplot(2, 3, 6)
    
    # Compute correlation between flow and HRP weights over time
    correlations = []
    for i in range(len(times)):
        corr = np.corrcoef(weights_arr[i], flow_results['hrp_weights'][i])[0, 1]
        correlations.append(corr)
        
    ax6.plot(times, correlations, 'purple', linewidth=2)
    ax6.set_xlabel('Time Index')
    ax6.set_ylabel('Correlation')
    ax6.set_title('Correlation: Entropy Flow vs HRP Weights')
    ax6.set_ylim([0, 1])
    ax6.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  Saved: {save_path}")
        
    return fig


def plot_temperature_analysis(hrp: HRPGeometry, vols: np.ndarray, cov: np.ndarray,
                               expected_returns: np.ndarray, alpha: float = 0.5,
                               n_temps: int = 20, save_path: str = None):
    """
    TEMPERATURE SENSITIVITY ANALYSIS
    =================================
    
    Shows how portfolio characteristics change with temperature T.
    
    Key insights:
    - T -> 0: Pure risk minimization (concentrate in lowest-risk assets)
    - T -> inf: Maximum entropy (equal weights)
    - Intermediate T: Balance between risk and diversification
    
    The temperature T is the entropy regularization parameter in the free energy:
        F(p) = Sum_i p_i rho_i + T Sum_i p_i log(p_i)
    
    The equilibrium distribution is Gibbs-Boltzmann:
        p_i* ~ exp(-rho_i / T)
    """
    print("  Running temperature sensitivity analysis...")
    
    n_assets = len(vols)
    
    # Compute hierarchical risks
    hierarchical_risks = hrp.compute_hierarchical_risks(vols, cov, alpha)
    
    # Temperature range: from very small to very large
    # Use log scale centered around median volatility
    median_risk = np.median(hierarchical_risks)
    T_values = np.logspace(np.log10(median_risk * 0.01), 
                           np.log10(median_risk * 100), 
                           n_temps)
    
    # Storage for results
    effective_n = []
    entropies = []
    portfolio_vols = []
    portfolio_rets = []
    sharpe_ratios = []
    weights_at_temps = []
    
    # Compute equilibrium for each temperature
    for T in T_values:
        # Gibbs equilibrium: p_i* ~ exp(-rho_i / T)
        log_p = -hierarchical_risks / T
        log_p -= np.max(log_p)  # Numerical stability
        p = np.exp(log_p)
        p = p / np.sum(p)
        
        # Compute metrics
        eff_n = 1.0 / np.sum(p ** 2)
        entropy = -np.sum(p * np.log(p + 1e-15))
        port_vol = np.sqrt(p @ cov @ p) * np.sqrt(252)  # Annualized
        port_ret = (p @ expected_returns) * 252  # Annualized
        sharpe = port_ret / port_vol if port_vol > 0 else 0
        
        effective_n.append(eff_n)
        entropies.append(entropy)
        portfolio_vols.append(port_vol * 100)  # Percentage
        portfolio_rets.append(port_ret * 100)  # Percentage
        sharpe_ratios.append(sharpe)
        weights_at_temps.append(p)
    
    # Reference portfolios
    # Markowitz minimum variance
    try:
        from scipy.optimize import minimize
        def min_var_obj(w):
            return w @ cov @ w
        constraints = [{'type': 'eq', 'fun': lambda w: np.sum(w) - 1}]
        bounds = [(0, 1) for _ in range(n_assets)]
        result = minimize(min_var_obj, np.ones(n_assets)/n_assets, 
                         method='SLSQP', bounds=bounds, constraints=constraints)
        mv_weights = result.x
        mv_vol = np.sqrt(mv_weights @ cov @ mv_weights) * np.sqrt(252) * 100
        mv_ret = (mv_weights @ expected_returns) * 252 * 100
        mv_sharpe = mv_ret / mv_vol if mv_vol > 0 else 0
        mv_eff_n = 1.0 / np.sum(mv_weights ** 2)
    except:
        mv_vol, mv_ret, mv_sharpe, mv_eff_n = None, None, None, None
    
    # HRP weights
    hrp_weights = hrp.compute_hrp_weights(vols, cov)
    hrp_vol = np.sqrt(hrp_weights @ cov @ hrp_weights) * np.sqrt(252) * 100
    hrp_ret = (hrp_weights @ expected_returns) * 252 * 100
    hrp_sharpe = hrp_ret / hrp_vol if hrp_vol > 0 else 0
    hrp_eff_n = 1.0 / np.sum(hrp_weights ** 2)
    
    # Equal weights
    eq_weights = np.ones(n_assets) / n_assets
    eq_vol = np.sqrt(eq_weights @ cov @ eq_weights) * np.sqrt(252) * 100
    eq_ret = (eq_weights @ expected_returns) * 252 * 100
    eq_sharpe = eq_ret / eq_vol if eq_vol > 0 else 0
    
    # Create figure
    fig = plt.figure(figsize=(18, 12))
    
    # Normalize T for plotting
    T_normalized = T_values / median_risk
    
    # 1. Effective N vs Temperature
    ax1 = fig.add_subplot(2, 3, 1)
    ax1.semilogx(T_normalized, effective_n, 'b-', linewidth=2, label='Entropy Flow')
    ax1.axhline(n_assets, color='gray', linestyle='--', alpha=0.7, label=f'Max (N={n_assets})')
    ax1.axhline(hrp_eff_n, color='purple', linestyle=':', alpha=0.7, label=f'HRP ({hrp_eff_n:.0f})')
    if mv_eff_n is not None:
        ax1.axhline(mv_eff_n, color='green', linestyle=':', alpha=0.7, label=f'Min Var ({mv_eff_n:.0f})')
    ax1.axvline(1.0, color='red', linestyle='--', alpha=0.5, label='T = median(rho)')
    ax1.set_xlabel('T / median(rho)  [log scale]')
    ax1.set_ylabel('Effective N (1/HHI)')
    ax1.set_title('Diversification vs Temperature')
    ax1.legend(loc='lower right', fontsize=8)
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim([0, n_assets * 1.1])
    
    # 2. Entropy vs Temperature
    ax2 = fig.add_subplot(2, 3, 2)
    ax2.semilogx(T_normalized, entropies, 'g-', linewidth=2)
    ax2.axhline(np.log(n_assets), color='gray', linestyle='--', alpha=0.7, 
                label=f'Max entropy = ln({n_assets}) = {np.log(n_assets):.2f}')
    ax2.axvline(1.0, color='red', linestyle='--', alpha=0.5)
    ax2.set_xlabel('T / median(rho)  [log scale]')
    ax2.set_ylabel('Shannon Entropy')
    ax2.set_title('Entropy vs Temperature')
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.3)
    
    # 3. Portfolio Volatility vs Temperature
    ax3 = fig.add_subplot(2, 3, 3)
    ax3.semilogx(T_normalized, portfolio_vols, 'r-', linewidth=2, label='Entropy Flow')
    ax3.axhline(eq_vol, color='gray', linestyle='--', alpha=0.7, label=f'Equal Weight ({eq_vol:.1f}%)')
    ax3.axhline(hrp_vol, color='purple', linestyle=':', alpha=0.7, label=f'HRP ({hrp_vol:.1f}%)')
    if mv_vol is not None:
        ax3.axhline(mv_vol, color='green', linestyle=':', alpha=0.7, label=f'Min Var ({mv_vol:.1f}%)')
    ax3.axvline(1.0, color='red', linestyle='--', alpha=0.5)
    ax3.set_xlabel('T / median(rho)  [log scale]')
    ax3.set_ylabel('Volatility (% annualized)')
    ax3.set_title('Portfolio Risk vs Temperature')
    ax3.legend(loc='upper left', fontsize=8)
    ax3.grid(True, alpha=0.3)
    
    # 4. Sharpe Ratio vs Temperature
    ax4 = fig.add_subplot(2, 3, 4)
    ax4.semilogx(T_normalized, sharpe_ratios, 'm-', linewidth=2, label='Entropy Flow')
    ax4.axhline(eq_sharpe, color='gray', linestyle='--', alpha=0.7, label=f'Equal Weight ({eq_sharpe:.2f})')
    ax4.axhline(hrp_sharpe, color='purple', linestyle=':', alpha=0.7, label=f'HRP ({hrp_sharpe:.2f})')
    if mv_sharpe is not None:
        ax4.axhline(mv_sharpe, color='green', linestyle=':', alpha=0.7, label=f'Min Var ({mv_sharpe:.2f})')
    ax4.axvline(1.0, color='red', linestyle='--', alpha=0.5)
    ax4.set_xlabel('T / median(rho)  [log scale]')
    ax4.set_ylabel('Sharpe Ratio')
    ax4.set_title('Risk-Adjusted Return vs Temperature')
    ax4.legend(loc='lower right', fontsize=8)
    ax4.grid(True, alpha=0.3)
    
    # 5. Weight Distribution at Different Temperatures
    ax5 = fig.add_subplot(2, 3, 5)
    
    # Select a few representative temperatures
    temp_indices = [0, n_temps//4, n_temps//2, 3*n_temps//4, n_temps-1]
    colors = plt.cm.coolwarm(np.linspace(0, 1, len(temp_indices)))
    
    # Sort assets by hierarchical risk for cleaner visualization
    sorted_idx = np.argsort(hierarchical_risks)
    
    for i, idx in enumerate(temp_indices):
        T_val = T_values[idx]
        T_ratio = T_val / median_risk
        weights = weights_at_temps[idx][sorted_idx]
        # Show cumulative weights for clarity
        ax5.plot(np.arange(n_assets), np.cumsum(np.sort(weights)[::-1]), 
                 color=colors[i], linewidth=1.5, alpha=0.8,
                 label=f'T/T0 = {T_ratio:.2f}')
    
    ax5.set_xlabel('Number of Assets (sorted by weight)')
    ax5.set_ylabel('Cumulative Weight')
    ax5.set_title('Concentration Curve at Different T')
    ax5.legend(fontsize=8)
    ax5.grid(True, alpha=0.3)
    ax5.set_xlim([0, min(100, n_assets)])  # Focus on top assets
    
    # 6. Risk-Return Tradeoff with Temperature
    ax6 = fig.add_subplot(2, 3, 6)
    
    # Color by temperature
    scatter = ax6.scatter(portfolio_vols, portfolio_rets, c=np.log10(T_normalized), 
                          cmap='coolwarm', s=50, alpha=0.7, label='Entropy Flow (varying T)')
    
    # Add reference portfolios
    ax6.scatter([eq_vol], [eq_ret], c='gray', s=150, marker='s', 
                edgecolors='black', label='Equal Weight', zorder=5)
    ax6.scatter([hrp_vol], [hrp_ret], c='purple', s=150, marker='^',
                edgecolors='black', label='HRP', zorder=5)
    if mv_vol is not None:
        ax6.scatter([mv_vol], [mv_ret], c='green', s=150, marker='o',
                    edgecolors='black', label='Min Variance', zorder=5)
    
    # Add colorbar
    cbar = plt.colorbar(scatter, ax=ax6)
    cbar.set_label('log10(T / median(rho))')
    
    # Mark T = median(rho) point
    mid_idx = n_temps // 2
    ax6.scatter([portfolio_vols[mid_idx]], [portfolio_rets[mid_idx]], 
                c='red', s=200, marker='*', edgecolors='black', 
                label='T = median(rho)', zorder=6)
    
    ax6.set_xlabel('Volatility (% annualized)')
    ax6.set_ylabel('Return (% annualized)')
    ax6.set_title('Risk-Return: Temperature Sweep')
    ax6.legend(loc='upper left', fontsize=8)
    ax6.grid(True, alpha=0.3)
    
    # Add overall title
    fig.suptitle(f'Temperature Sensitivity Analysis (alpha = {alpha:.2f})', 
                 fontsize=14, fontweight='bold', y=1.02)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  Saved: {save_path}")
    
    # Print summary table
    print("\n  Temperature Sensitivity Summary:")
    print("  " + "-" * 70)
    print(f"  {'T/T0':<12} {'Eff.N':>10} {'Entropy':>10} {'Vol(%)':>10} {'Ret(%)':>10} {'Sharpe':>10}")
    print("  " + "-" * 70)
    
    for i in [0, n_temps//4, n_temps//2, 3*n_temps//4, n_temps-1]:
        T_ratio = T_values[i] / median_risk
        print(f"  {T_ratio:<12.4f} {effective_n[i]:>10.1f} {entropies[i]:>10.3f} "
              f"{portfolio_vols[i]:>10.2f} {portfolio_rets[i]:>10.2f} {sharpe_ratios[i]:>10.3f}")
    
    print("  " + "-" * 70)
    print(f"  {'HRP':<12} {hrp_eff_n:>10.1f} {'-':>10} {hrp_vol:>10.2f} {hrp_ret:>10.2f} {hrp_sharpe:>10.3f}")
    if mv_vol is not None:
        print(f"  {'Min Var':<12} {mv_eff_n:>10.1f} {'-':>10} {mv_vol:>10.2f} {mv_ret:>10.2f} {mv_sharpe:>10.3f}")
    print(f"  {'Equal Wt':<12} {n_assets:>10.1f} {np.log(n_assets):>10.3f} {eq_vol:>10.2f} {eq_ret:>10.2f} {eq_sharpe:>10.3f}")
    
    return fig, T_values, {
        'effective_n': effective_n,
        'entropies': entropies,
        'portfolio_vols': portfolio_vols,
        'portfolio_rets': portfolio_rets,
        'sharpe_ratios': sharpe_ratios,
        'weights': weights_at_temps,
        'mv_vol': mv_vol,
        'mv_ret': mv_ret,
        'hrp_vol': hrp_vol,
        'hrp_ret': hrp_ret,
        'eq_vol': eq_vol,
        'eq_ret': eq_ret,
        'median_risk': median_risk
    }


def plot_temperature_vs_efficient_frontier(hrp: HRPGeometry, vols: np.ndarray, 
                                            cov: np.ndarray, expected_returns: np.ndarray,
                                            alpha: float = 0.5, n_temps: int = 30,
                                            n_frontier_points: int = 50,
                                            save_path: str = None):
    """
    TEMPERATURE SWEEP VS EFFICIENT FRONTIER
    ========================================
    
    This plot shows:
    1. The classical Markowitz efficient frontier
    2. The entropy flow "temperature frontier" - how portfolio moves as T varies
    3. Reference portfolios: Min Variance, HRP, Equal Weight
    
    Key insight: The entropy flow traces a DIFFERENT curve than the efficient frontier!
    - Efficient frontier: Optimizes return for given risk (or vice versa)
    - Temperature frontier: Interpolates between risk-minimization and maximum entropy
    
    These are fundamentally different objectives, so the curves differ.
    """
    print("  Computing temperature vs efficient frontier...")
    
    n_assets = len(vols)
    
    # Compute hierarchical risks
    hierarchical_risks = hrp.compute_hierarchical_risks(vols, cov, alpha)
    median_risk = np.median(hierarchical_risks)
    
    # ==========================================================================
    # 1. COMPUTE EFFICIENT FRONTIER (Markowitz)
    # ==========================================================================
    print("    Computing efficient frontier...")
    
    from scipy.optimize import minimize
    
    def portfolio_volatility(w):
        return np.sqrt(w @ cov @ w)
    
    def portfolio_return(w):
        return w @ expected_returns
    
    # Find min and max feasible returns
    # Min variance portfolio
    def min_var_obj(w):
        return w @ cov @ w
    
    constraints = [{'type': 'eq', 'fun': lambda w: np.sum(w) - 1}]
    bounds = [(0, 1) for _ in range(n_assets)]
    
    result = minimize(min_var_obj, np.ones(n_assets)/n_assets, 
                     method='SLSQP', bounds=bounds, constraints=constraints)
    min_var_weights = result.x
    min_var_ret = portfolio_return(min_var_weights)
    min_var_vol = portfolio_volatility(min_var_weights) * np.sqrt(252) * 100
    
    # Max return portfolio (concentrate in highest return asset)
    max_ret_idx = np.argmax(expected_returns)
    max_ret = expected_returns[max_ret_idx]
    
    # Compute efficient frontier
    target_returns = np.linspace(min_var_ret * 0.95, max_ret * 0.8, n_frontier_points)
    
    frontier_vols = []
    frontier_rets = []
    
    for target in target_returns:
        def obj(w):
            return w @ cov @ w
        
        cons = [
            {'type': 'eq', 'fun': lambda w: np.sum(w) - 1},
            {'type': 'eq', 'fun': lambda w, t=target: w @ expected_returns - t}
        ]
        
        try:
            result = minimize(obj, np.ones(n_assets)/n_assets, 
                            method='SLSQP', bounds=bounds, constraints=cons,
                            options={'maxiter': 500})
            if result.success:
                vol = np.sqrt(result.x @ cov @ result.x) * np.sqrt(252) * 100
                ret = (result.x @ expected_returns) * 252 * 100
                frontier_vols.append(vol)
                frontier_rets.append(ret)
        except:
            pass
    
    frontier_vols = np.array(frontier_vols)
    frontier_rets = np.array(frontier_rets)
    
    # ==========================================================================
    # 2. COMPUTE TEMPERATURE FRONTIER (Entropy Flow)
    # ==========================================================================
    print("    Computing temperature frontier...")
    
    T_values = np.logspace(np.log10(median_risk * 0.01), 
                           np.log10(median_risk * 100), 
                           n_temps)
    
    temp_vols = []
    temp_rets = []
    temp_eff_n = []
    
    for T in T_values:
        # Gibbs equilibrium
        log_p = -hierarchical_risks / T
        log_p -= np.max(log_p)
        p = np.exp(log_p)
        p = p / np.sum(p)
        
        vol = np.sqrt(p @ cov @ p) * np.sqrt(252) * 100
        ret = (p @ expected_returns) * 252 * 100
        eff_n = 1.0 / np.sum(p ** 2)
        
        temp_vols.append(vol)
        temp_rets.append(ret)
        temp_eff_n.append(eff_n)
    
    temp_vols = np.array(temp_vols)
    temp_rets = np.array(temp_rets)
    temp_eff_n = np.array(temp_eff_n)
    
    # ==========================================================================
    # 3. REFERENCE PORTFOLIOS
    # ==========================================================================
    
    # HRP
    hrp_weights = hrp.compute_hrp_weights(vols, cov)
    hrp_vol = np.sqrt(hrp_weights @ cov @ hrp_weights) * np.sqrt(252) * 100
    hrp_ret = (hrp_weights @ expected_returns) * 252 * 100
    hrp_eff_n = 1.0 / np.sum(hrp_weights ** 2)
    
    # Equal weight
    eq_weights = np.ones(n_assets) / n_assets
    eq_vol = np.sqrt(eq_weights @ cov @ eq_weights) * np.sqrt(252) * 100
    eq_ret = (eq_weights @ expected_returns) * 252 * 100
    
    # Min variance (already computed)
    min_var_vol_ann = min_var_vol
    min_var_ret_ann = min_var_ret * 252 * 100
    min_var_eff_n = 1.0 / np.sum(min_var_weights ** 2)
    
    # ==========================================================================
    # 4. CREATE FIGURE
    # ==========================================================================
    
    fig = plt.figure(figsize=(16, 12))
    
    # --------------------------------------------------------------------------
    # Panel 1: Main comparison - Efficient Frontier vs Temperature Frontier
    # --------------------------------------------------------------------------
    ax1 = fig.add_subplot(2, 2, 1)
    
    # Efficient frontier
    ax1.plot(frontier_vols, frontier_rets, 'b-', linewidth=2.5, 
             label='Efficient Frontier (Markowitz)', zorder=2)
    
    # Temperature frontier with color gradient
    T_normalized = T_values / median_risk
    scatter = ax1.scatter(temp_vols, temp_rets, c=np.log10(T_normalized), 
                          cmap='coolwarm', s=80, alpha=0.8, 
                          edgecolors='black', linewidth=0.5,
                          label='Temperature Frontier', zorder=3)
    
    # Connect temperature points with line
    ax1.plot(temp_vols, temp_rets, 'k--', linewidth=1, alpha=0.5, zorder=1)
    
    # Reference portfolios
    ax1.scatter([min_var_vol_ann], [min_var_ret_ann], c='green', s=200, marker='o',
                edgecolors='black', linewidth=2, label=f'Min Variance (N={min_var_eff_n:.0f})', zorder=5)
    ax1.scatter([hrp_vol], [hrp_ret], c='purple', s=200, marker='^',
                edgecolors='black', linewidth=2, label=f'HRP (N={hrp_eff_n:.0f})', zorder=5)
    ax1.scatter([eq_vol], [eq_ret], c='gray', s=200, marker='s',
                edgecolors='black', linewidth=2, label=f'Equal Weight (N={n_assets})', zorder=5)
    
    # Mark specific temperatures
    for T_target, marker, name in [(0.1, 'v', 'T=0.1T0'), (1.0, '*', 'T=T0'), (10.0, 'D', 'T=10T0')]:
        idx = np.argmin(np.abs(T_normalized - T_target))
        ax1.scatter([temp_vols[idx]], [temp_rets[idx]], c='red', s=150, marker=marker,
                    edgecolors='black', linewidth=2, zorder=6)
        ax1.annotate(name, (temp_vols[idx], temp_rets[idx]), 
                    xytext=(5, 5), textcoords='offset points', fontsize=9)
    
    cbar = plt.colorbar(scatter, ax=ax1)
    cbar.set_label('log10(T / T0)', fontsize=10)
    
    ax1.set_xlabel('Volatility (% annualized)', fontsize=11)
    ax1.set_ylabel('Return (% annualized)', fontsize=11)
    ax1.set_title('Efficient Frontier vs Temperature Frontier', fontsize=12, fontweight='bold')
    ax1.legend(loc='upper left', fontsize=9)
    ax1.grid(True, alpha=0.3)
    
    # --------------------------------------------------------------------------
    # Panel 2: Zoomed view around the portfolios
    # --------------------------------------------------------------------------
    ax2 = fig.add_subplot(2, 2, 2)
    
    # Determine zoom region
    all_vols = np.concatenate([frontier_vols, temp_vols, [hrp_vol, eq_vol, min_var_vol_ann]])
    all_rets = np.concatenate([frontier_rets, temp_rets, [hrp_ret, eq_ret, min_var_ret_ann]])
    
    vol_margin = (all_vols.max() - all_vols.min()) * 0.1
    ret_margin = (all_rets.max() - all_rets.min()) * 0.1
    
    # Efficient frontier
    ax2.plot(frontier_vols, frontier_rets, 'b-', linewidth=3, 
             label='Efficient Frontier', zorder=2)
    
    # Temperature frontier
    ax2.plot(temp_vols, temp_rets, 'r-', linewidth=3, 
             label='Temperature Frontier', zorder=3)
    
    # Add arrows showing direction of increasing T
    for i in range(0, len(temp_vols)-1, max(1, len(temp_vols)//8)):
        dx = temp_vols[i+1] - temp_vols[i]
        dy = temp_rets[i+1] - temp_rets[i]
        if abs(dx) > 0.01 or abs(dy) > 0.01:
            ax2.annotate('', xy=(temp_vols[i+1], temp_rets[i+1]), 
                        xytext=(temp_vols[i], temp_rets[i]),
                        arrowprops=dict(arrowstyle='->', color='red', lw=1.5))
    
    # Reference portfolios
    ax2.scatter([min_var_vol_ann], [min_var_ret_ann], c='green', s=250, marker='o',
                edgecolors='black', linewidth=2, label='Min Variance', zorder=5)
    ax2.scatter([hrp_vol], [hrp_ret], c='purple', s=250, marker='^',
                edgecolors='black', linewidth=2, label='HRP', zorder=5)
    ax2.scatter([eq_vol], [eq_ret], c='gray', s=250, marker='s',
                edgecolors='black', linewidth=2, label='Equal Weight', zorder=5)
    
    # Annotate
    ax2.annotate('T->0\n(concentrate)', (temp_vols[0], temp_rets[0]), 
                xytext=(-60, -30), textcoords='offset points', fontsize=9,
                arrowprops=dict(arrowstyle='->', color='darkred'))
    ax2.annotate('T->inf\n(equal wt)', (temp_vols[-1], temp_rets[-1]), 
                xytext=(10, 20), textcoords='offset points', fontsize=9,
                arrowprops=dict(arrowstyle='->', color='darkred'))
    
    ax2.set_xlabel('Volatility (% annualized)', fontsize=11)
    ax2.set_ylabel('Return (% annualized)', fontsize=11)
    ax2.set_title('Comparison (arrows show increasing T)', fontsize=12, fontweight='bold')
    ax2.legend(loc='upper left', fontsize=9)
    ax2.grid(True, alpha=0.3)
    
    # --------------------------------------------------------------------------
    # Panel 3: Effective N vs Volatility
    # --------------------------------------------------------------------------
    ax3 = fig.add_subplot(2, 2, 3)
    
    # Temperature frontier colored by T
    scatter3 = ax3.scatter(temp_vols, temp_eff_n, c=np.log10(T_normalized), 
                           cmap='coolwarm', s=80, alpha=0.8,
                           edgecolors='black', linewidth=0.5)
    ax3.plot(temp_vols, temp_eff_n, 'k--', linewidth=1, alpha=0.5)
    
    # Reference portfolios
    ax3.scatter([min_var_vol_ann], [min_var_eff_n], c='green', s=200, marker='o',
                edgecolors='black', linewidth=2, label='Min Variance')
    ax3.scatter([hrp_vol], [hrp_eff_n], c='purple', s=200, marker='^',
                edgecolors='black', linewidth=2, label='HRP')
    ax3.scatter([eq_vol], [n_assets], c='gray', s=200, marker='s',
                edgecolors='black', linewidth=2, label='Equal Weight')
    
    ax3.axhline(n_assets, color='gray', linestyle=':', alpha=0.5, label=f'Max N = {n_assets}')
    
    cbar3 = plt.colorbar(scatter3, ax=ax3)
    cbar3.set_label('log10(T / T0)', fontsize=10)
    
    ax3.set_xlabel('Volatility (% annualized)', fontsize=11)
    ax3.set_ylabel('Effective N (diversification)', fontsize=11)
    ax3.set_title('Diversification vs Risk', fontsize=12, fontweight='bold')
    ax3.legend(loc='lower right', fontsize=9)
    ax3.grid(True, alpha=0.3)
    
    # --------------------------------------------------------------------------
    # Panel 4: Sharpe Ratio comparison
    # --------------------------------------------------------------------------
    ax4 = fig.add_subplot(2, 2, 4)
    
    # Compute Sharpe ratios
    temp_sharpe = np.array(temp_rets) / np.array(temp_vols)
    frontier_sharpe = frontier_rets / frontier_vols
    hrp_sharpe = hrp_ret / hrp_vol
    eq_sharpe = eq_ret / eq_vol
    min_var_sharpe = min_var_ret_ann / min_var_vol_ann
    
    # Plot Sharpe vs volatility
    ax4.plot(frontier_vols, frontier_sharpe, 'b-', linewidth=2.5, 
             label='Efficient Frontier', zorder=2)
    
    scatter4 = ax4.scatter(temp_vols, temp_sharpe, c=np.log10(T_normalized), 
                           cmap='coolwarm', s=80, alpha=0.8,
                           edgecolors='black', linewidth=0.5,
                           label='Temperature Frontier', zorder=3)
    ax4.plot(temp_vols, temp_sharpe, 'k--', linewidth=1, alpha=0.5)
    
    # Reference portfolios
    ax4.scatter([min_var_vol_ann], [min_var_sharpe], c='green', s=200, marker='o',
                edgecolors='black', linewidth=2, label=f'Min Var (SR={min_var_sharpe:.2f})')
    ax4.scatter([hrp_vol], [hrp_sharpe], c='purple', s=200, marker='^',
                edgecolors='black', linewidth=2, label=f'HRP (SR={hrp_sharpe:.2f})')
    ax4.scatter([eq_vol], [eq_sharpe], c='gray', s=200, marker='s',
                edgecolors='black', linewidth=2, label=f'Equal Wt (SR={eq_sharpe:.2f})')
    
    cbar4 = plt.colorbar(scatter4, ax=ax4)
    cbar4.set_label('log10(T / T0)', fontsize=10)
    
    ax4.set_xlabel('Volatility (% annualized)', fontsize=11)
    ax4.set_ylabel('Sharpe Ratio', fontsize=11)
    ax4.set_title('Sharpe Ratio vs Risk', fontsize=12, fontweight='bold')
    ax4.legend(loc='upper right', fontsize=9)
    ax4.grid(True, alpha=0.3)
    
    # Overall title
    fig.suptitle(f'Entropy Flow Temperature Sweep vs Efficient Frontier (alpha={alpha:.2f})', 
                 fontsize=14, fontweight='bold', y=1.02)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  Saved: {save_path}")
    
    # Print comparison summary
    print("\n  Frontier Comparison:")
    print("  " + "=" * 75)
    print("  The Efficient Frontier and Temperature Frontier are DIFFERENT curves!")
    print("  " + "-" * 75)
    print("  Efficient Frontier: Minimizes variance for each target return")
    print("                      -> Optimal risk-return tradeoff")
    print("  Temperature Frontier: Gibbs equilibrium p ~ exp(-rho/T)")
    print("                        -> Interpolates risk-minimization <-> max entropy")
    print("  " + "-" * 75)
    print("  At low T: Entropy Flow approaches Min Variance region")
    print("  At high T: Entropy Flow approaches Equal Weight")
    print("  At intermediate T: Entropy Flow is INSIDE the frontier (suboptimal)")
    print("  " + "=" * 75)
    
    return fig


# =============================================================================
# SUMMARY AND INTERPRETATION
# =============================================================================

def print_summary(flow_results: Dict, markowitz_weights: np.ndarray,
                  hrp_weights: np.ndarray, cov: np.ndarray, 
                  expected_returns: np.ndarray, temperature: float,
                  alpha: float = 0.5):
    """
    Print comprehensive summary and interpretation.
    """
    summary = """
================================================================================
                    DYNAMIC ENTROPY-REGULARIZED FLOW: SUMMARY
================================================================================

HIERARCHICAL RISK BELIEF SYSTEM:
--------------------------------
The effective risk rho_i is NOT just volatility sigma_i.
It incorporates cluster information from the HRP tree:

    rho_i = alpha * sigma_i + (1 - alpha) * rho_cluster(i)

Where:
- sigma_i = individual asset volatility (local scale)
- rho_cluster(i) = weighted average of cluster risks along path to root
- alpha in [0,1] controls the scale dominance

This makes the FREE ENERGY truly hierarchical, not just the transport geometry.

WHAT DRIVES CAPITAL MOVEMENT IN THIS MODEL:
-------------------------------------------
1. HIERARCHICAL RISK GRADIENT: Capital flows based on multi-scale risk
   - Transition rate W_ij ~ exp(-(rho_i - rho_j)/2T)
   - rho_i incorporates BOTH local and cluster-level risk
   - Higher hierarchical risk -> faster capital outflow
   
2. ENTROPY REGULARIZATION: The temperature T prevents over-concentration
   - T -> 0: Concentrate in lowest hierarchical-risk assets
   - T -> inf: Equal weights (maximum entropy)
   - Intermediate T: Balance risk minimization and diversification

3. MARKET GEOMETRY: The HRP tree structure constrains flow paths
   - Capital can only flow between "adjacent" assets in the hierarchy
   - Similar assets (same cluster) exchange capital easily
   - Distant assets have slow capital transfer

4. TIME EVOLUTION: Rolling estimation captures regime changes
   - Covariance Sigma(t) adapts to recent data
   - Hierarchical structure can be rebuilt periodically
   - Portfolio responds smoothly to changing risks at ALL scales

WHY THIS IS MORE STABLE THAN MARKOWITZ:
---------------------------------------
1. NO MATRIX INVERSION: Markowitz requires Sigma^(-1), which is unstable
   - Small errors in Sigma -> large errors in weights
   - Entropy flow uses hierarchical risk structure, not inverse

2. MULTI-SCALE REGULARIZATION: Hierarchy provides natural smoothing
   - Individual asset noise is averaged out by cluster risks
   - alpha parameter controls this smoothing explicitly

3. HIERARCHICAL STRUCTURE: HRP tree provides robustness
   - Errors in one cluster don't propagate globally
   - Natural grouping reduces effective dimensionality

4. CONTINUOUS EVOLUTION: Smooth weight changes over time
   - No sudden rebalancing shocks
   - Gradual adaptation to new information

WHEN THIS REDUCES EXACTLY TO HRP:
---------------------------------
1. T -> 0 AND alpha -> 0 (zero temperature, pure hierarchical):
   - Entropy term vanishes
   - Risk is fully determined by cluster membership
   - Equilibrium approaches HRP's inverse-variance weighting

2. alpha = 1 (pure local risk):
   - Model uses only individual volatilities
   - Reduces to entropy-regularized volatility flow on HRP graph
   - Still NOT pure HRP due to entropy term

3. COMPLETE GRAPH:
   - If all assets are equally adjacent (no tree structure)
   - Flow becomes simple gradient descent on hierarchical risk

WHAT REGIME WOULD JUSTIFY TRUE QUANTUM EXTENSION:
-------------------------------------------------
1. QUANTUM COMPUTING: If portfolio optimization is done on quantum hardware
   - Superpositions could represent exploring multiple allocations simultaneously
   - Quantum annealing for combinatorial optimization

2. QUANTUM CORRELATIONS: If asset returns exhibited quantum-like interference
   - Currently no empirical evidence for this
   - Would require sub-Planck-scale financial phenomena

3. THEORETICAL COMPLETENESS: The quantum formalism provides:
   - A well-defined mathematical extension
   - Tools from quantum information theory
   - Connections to thermodynamics and statistical mechanics

PRACTICAL RECOMMENDATION:
-------------------------
The CLASSICAL master equation with HIERARCHICAL RISKS is the correct model.
Key parameters:
- alpha: Controls local vs hierarchical risk emphasis (0.5 recommended)
- T: Controls risk vs entropy tradeoff (median volatility scale)

================================================================================
"""
    print(summary)
    
    # Numerical comparison
    flow_w = flow_results['final_weights']
    
    print("\nPORTFOLIO STATISTICS COMPARISON:")
    print("-" * 70)
    print(f"{'Method':<25} {'Return':>12} {'Volatility':>12} {'Sharpe':>10} {'Eff.N':>10}")
    print("-" * 70)
    
    for name, w in [('Entropy Flow', flow_w), 
                    ('Markowitz Min Var', markowitz_weights),
                    ('HRP', hrp_weights),
                    ('Equal Weight', np.ones(len(flow_w))/len(flow_w))]:
        ret = w @ expected_returns * 252 * 100  # Annualized %
        vol = np.sqrt(w @ cov @ w) * np.sqrt(252) * 100  # Annualized %
        sharpe = (ret / vol) if vol > 0 else 0
        eff_n = 1 / np.sum(w ** 2)
        
        print(f"{name:<25} {ret:>11.2f}% {vol:>11.2f}% {sharpe:>10.3f} {eff_n:>10.1f}")
    
    print("-" * 70)
    print(f"\nTemperature T = {temperature:.6f}")
    print(f"Hierarchical blending alpha = {alpha:.2f}")
    print("  (alpha=1: local only, alpha=0: hierarchical only, alpha=0.5: balanced)")
    print("")
    print("Effective temperature regime: ", end="")
    median_vol = np.median(np.sqrt(np.diag(cov)))
    if temperature < median_vol * 0.5:
        print("RISK-DOMINATED (T << median sigma)")
    elif temperature > median_vol * 2:
        print("ENTROPY-DOMINATED (T >> median sigma)")
    else:
        print("BALANCED (T ~ median sigma)")
    

# =============================================================================
# MAIN EXECUTION
# =============================================================================

def main():
    print("=" * 80)
    print("  DYNAMIC ENTROPY-REGULARIZED FLOW FRAMEWORK FOR S&P 500 ALLOCATION")
    print("=" * 80)
    
    # =========================================================================
    # STEP 1: DATA PREPROCESSING
    # =========================================================================
    print("\n[STEP 1] DATA PREPROCESSING")
    print("-" * 40)
    
    filepath = r"c:\Users\Admin\Downloads\wk_price_SP500.txt"
    
    try:
        prices = np.loadtxt(filepath)
        print(f"  Loaded: {prices.shape[0]} periods × {prices.shape[1]} assets")
    except FileNotFoundError:
        print(f"  File not found: {filepath}")
        print("  Generating synthetic data for demonstration...")
        np.random.seed(42)
        n_periods, n_assets = 500, 100
        
        # Generate correlated returns
        true_cov = np.eye(n_assets) * 0.04
        for i in range(n_assets):
            for j in range(i+1, n_assets):
                corr = 0.3 * np.exp(-abs(i-j) / 20)
                true_cov[i, j] = true_cov[j, i] = corr * 0.04
        
        returns = np.random.multivariate_normal(np.zeros(n_assets), true_cov / 252, n_periods)
        prices = 100 * np.exp(np.cumsum(returns, axis=0))
        print(f"  Generated: {prices.shape[0]} periods × {prices.shape[1]} assets")
    
    # Create preprocessor
    preprocessor = DataPreprocessor(prices)
    preprocessor.compute_log_returns()
    preprocessor.handle_missing_data(method='zero')
    
    n_assets = preprocessor.n_assets
    print(f"  Log-returns computed: {preprocessor.log_returns.shape}")
    
    # =========================================================================
    # STEP 2: RISK AND COVARIANCE ESTIMATION
    # =========================================================================
    print("\n[STEP 2] RISK AND COVARIANCE ESTIMATION")
    print("-" * 40)
    
    window = 60
    risk_estimator = RiskEstimator(preprocessor.log_returns, window=window)
    
    # Final time estimate
    T_final = preprocessor.n_periods - 2
    cov = risk_estimator.estimate_covariance(T_final, method='sample')
    vols = risk_estimator.get_volatilities(T_final)
    corr = risk_estimator.get_correlation(T_final)
    
    print(f"  Rolling window: {window} periods")
    print(f"  Final covariance matrix: {cov.shape}")
    print(f"  Volatility range: [{vols.min():.4f}, {vols.max():.4f}]")
    print(f"  Correlation range: [{corr[~np.eye(n_assets, dtype=bool)].min():.3f}, "
          f"{corr[~np.eye(n_assets, dtype=bool)].max():.3f}]")
    
    # =========================================================================
    # STEP 3: HRP GEOMETRY
    # =========================================================================
    print("\n[STEP 3] HRP GEOMETRY - HIERARCHICAL CLUSTERING")
    print("-" * 40)
    
    hrp = HRPGeometry(n_assets)
    hrp.build_hierarchy(corr, method='ward')
    hrp.build_tree_adjacency()
    hrp.compute_cluster_risks(vols, cov)
    
    print(f"  Dendrogram built with Ward linkage")
    print(f"  Tree adjacency matrix: {hrp.adjacency_matrix.shape}")
    print(f"  Number of cluster nodes: {len(hrp.cluster_risks)}")
    
    # Standard HRP weights
    hrp_weights = hrp.compute_hrp_weights(vols, cov)
    print(f"  Standard HRP effective N: {1/np.sum(hrp_weights**2):.1f}")
    
    # =========================================================================
    # STEP 4: FREE ENERGY DEFINITION
    # =========================================================================
    print("\n[STEP 4] FREE ENERGY FUNCTIONAL")
    print("-" * 40)
    
    # Auto-calibrate temperature
    temperature = np.median(vols)  # Balanced regime
    
    print(f"  F(p) = Sum_i p_i rho_i + T Sum_i p_i log(p_i)")
    print(f"  Temperature T = {temperature:.6f} (median volatility)")
    print(f"  T controls entropy-risk tradeoff:")
    print(f"    T -> 0: Pure risk minimization (concentrate)")
    print(f"    T -> inf: Pure entropy maximization (equal weight)")
    
    # =========================================================================
    # STEP 5: MASTER EQUATION DYNAMICS
    # =========================================================================
    print("\n[STEP 5] MASTER EQUATION CAPITAL FLOW")
    print("-" * 40)
    
    print("  dp_i/dt = Sum_j [ W_ji p_j - W_ij p_i ]")
    print("  W_ij ~ A_ij * exp(-(rho_i - rho_j) / 2T)")
    print("  A_ij = HRP tree adjacency (market geometry)")
    print("  rho_i = alpha * sigma_i + (1-alpha) * rho_cluster(i)  [HIERARCHICAL]")
    print("")
    
    # Hierarchical risk blending parameter
    alpha = 0.5  # 0.5 = equal blend of local and hierarchical
    
    print(f"  alpha = {alpha} (hierarchical risk blending)")
    print("    alpha=1: Pure local (volatility only)")
    print("    alpha=0: Pure hierarchical (cluster risks)")
    print("    alpha=0.5: Balanced blend (recommended)")
    print("")
    print("  Running single equilibration with HIERARCHICAL risks...")
    
    # Compute hierarchical risks
    hierarchical_risks = hrp.compute_hierarchical_risks(vols, cov, alpha)
    
    print(f"  Risk transformation:")
    print(f"    Local vol range:        [{vols.min():.4f}, {vols.max():.4f}]")
    print(f"    Hierarchical risk range: [{hierarchical_risks.min():.4f}, {hierarchical_risks.max():.4f}]")
    
    # Single equilibration test with hierarchical risks
    free_energy = FreeEnergyFunctional(n_assets)
    free_energy.set_risks(hierarchical_risks)  # USE HIERARCHICAL RISKS
    free_energy.set_temperature(temperature)
    
    flow = MasterEquationFlow(n_assets, hrp.adjacency_matrix, free_energy)
    final_p, F_history = flow.run(dt=0.02, n_steps=1000, tol=1e-7)
    
    print(f"  Final effective N: {1/np.sum(final_p**2):.1f}")
    print(f"  Free energy decreased: {F_history[0]:.6f} -> {F_history[-1]:.6f}")
    
    # =========================================================================
    # STEP 6: FULL DYNAMIC BACKTEST
    # =========================================================================
    print("\n[STEP 6] DYNAMIC TIME EVOLUTION")
    print("-" * 40)
    
    dynamic_flow = DynamicEntropyFlow(
        preprocessor, 
        window=window, 
        temperature=temperature,
        update_hrp_frequency=10,
        alpha=alpha  # Use same hierarchical blending parameter
    )
    
    # Run backtest with weekly rebalancing
    print("  Running dynamic backtest...")
    flow_results = dynamic_flow.run_backtest(
        start_t=window,
        end_t=preprocessor.n_periods - 2,
        rebalance_frequency=5
    )
    
    print(f"  Total rebalances: {flow_results['n_rebalances']}")
    print(f"  Final effective N: {1/flow_results['herfindahl'][-1]:.1f}")
    
    # =========================================================================
    # MARKOWITZ COMPARISON
    # =========================================================================
    print("\n[COMPARISON] MARKOWITZ MINIMUM VARIANCE")
    print("-" * 40)
    
    expected_returns = np.mean(preprocessor.log_returns, axis=0)
    
    markowitz = MarkowitzOptimizer(cov, expected_returns)
    markowitz_weights = markowitz.minimum_variance(long_only=True)
    
    print(f"  Markowitz effective N: {1/np.sum(markowitz_weights**2):.1f}")
    
    # =========================================================================
    # GPU EFFICIENT FRONTIER
    # =========================================================================
    print("\n[GPU] EFFICIENT FRONTIER COMPUTATION")
    print("-" * 40)
    
    if GPU_AVAILABLE:
        print(f"  Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("  Using CPU (PyTorch)")
        
    gpu_frontier = GPUEfficientFrontier(cov, expected_returns)
    ef_returns, ef_vols, ef_weights = gpu_frontier.compute_frontier(n_points=50)
    
    print(f"  Frontier points: {len(ef_returns)}")
    print(f"  Return range: [{ef_returns.min()*252*100:.2f}%, {ef_returns.max()*252*100:.2f}%]")
    print(f"  Volatility range: [{ef_vols.min()*np.sqrt(252)*100:.2f}%, "
          f"{ef_vols.max()*np.sqrt(252)*100:.2f}%]")
    
    # =========================================================================
    # STEP 7: OUTPUT AND VISUALIZATION
    # =========================================================================
    print("\n[STEP 7] OUTPUT AND DIAGNOSTICS")
    print("-" * 40)
    
    # Plot results
    print("  Generating plots...")
    try:
        fig = plot_comprehensive_results(
            flow_results, 
            markowitz_weights, 
            hrp_weights,
            (ef_returns, ef_vols, ef_weights),
            cov, 
            expected_returns,
            save_path=r"c:\Users\Admin\Downloads\entropy_flow_results.png"
        )
        plt.close(fig)
    except Exception as e:
        print(f"  Warning: Plot generation failed: {e}")
    
    # Temperature sensitivity analysis
    print("\n  Temperature sensitivity analysis...")
    try:
        fig_temp, T_vals, temp_results = plot_temperature_analysis(
            hrp, vols, cov, expected_returns, 
            alpha=alpha,
            n_temps=25,
            save_path=r"c:\Users\Admin\Downloads\entropy_flow_temperature.png"
        )
        plt.close(fig_temp)
    except Exception as e:
        print(f"  Warning: Temperature analysis failed: {e}")
        import traceback
        traceback.print_exc()
    
    # Temperature vs Efficient Frontier comparison
    print("\n  Temperature vs Efficient Frontier comparison...")
    try:
        fig_frontier = plot_temperature_vs_efficient_frontier(
            hrp, vols, cov, expected_returns,
            alpha=alpha,
            n_temps=40,
            n_frontier_points=60,
            save_path=r"c:\Users\Admin\Downloads\entropy_flow_vs_frontier.png"
        )
        plt.close(fig_frontier)
    except Exception as e:
        print(f"  Warning: Frontier comparison failed: {e}")
        import traceback
        traceback.print_exc()
    
    # =========================================================================
    # QUANTUM CONSISTENCY CHECK
    # =========================================================================
    print("\n[CONCEPTUAL] QUANTUM CONSISTENCY CHECK")
    print("-" * 40)
    
    QuantumConsistencyAnalysis.print_full_analysis()
    
    # =========================================================================
    # FINAL SUMMARY
    # =========================================================================
    print_summary(flow_results, markowitz_weights, hrp_weights, 
                  cov, expected_returns, temperature, alpha)
    
    # Save final weights
    np.savetxt(r"c:\Users\Admin\Downloads\entropy_flow_weights.csv", 
               flow_results['final_weights'], delimiter=',')
    print("\n  Saved final weights to entropy_flow_weights.csv")
    
    print("\n" + "=" * 80)
    print("  COMPLETE")
    print("=" * 80)
    
    return flow_results, markowitz_weights, hrp_weights


if __name__ == "__main__":
    results = main()
