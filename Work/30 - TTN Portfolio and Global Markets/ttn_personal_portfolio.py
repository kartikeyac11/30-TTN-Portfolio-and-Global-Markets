"""
Tree Tensor Network Portfolio Optimization for Personal Portfolios
===================================================================

EXTENSION OF: hyperbolic_portfolio_ttn.py (the "global markets" TTN engine)

This module adapts the renormalization group (RG) framework from the global
markets TTN to a smaller personal portfolio universe. It preserves the
fundamental physics while handling the smaller Hilbert space.

KEY PRINCIPLES (NON-NEGOTIABLE):
1. Correlation ↔ Entanglement: Asset correlations ARE entanglement in the
   risk tensor network. High correlation = high entanglement.

2. TTN Hierarchy: The tree topology emerges from Ward clustering on the
   correlation distance matrix. This is IDENTICAL to ttn_global_markets.py.

3. Truncation = Risk Compression: Discarding small singular values removes
   weakly-entangled risk modes (idiosyncratic noise), retaining systematic
   factors.

4. Variational Principle: Portfolio weights emerge from tensor contractions
   and importance flow, NOT from quadratic programming.

WHAT THIS MODULE CHANGES (vs. global markets):
- Smaller asset universe (personal holdings)
- Finer control over asset-class caps
- Additional interpretive diagnostics for retail investors
- Same RG physics, smaller "Hilbert space"

Author: Extended from hyperbolic_portfolio_ttn.py
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from scipy.cluster.hierarchy import linkage, dendrogram, to_tree, fcluster
from scipy.spatial.distance import squareform
from scipy.linalg import svd as scipy_svd
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch
from matplotlib.collections import LineCollection
import matplotlib.patches as mpatches
from typing import Dict, List, Tuple, Optional, Any
import warnings
import json
from datetime import datetime

warnings.filterwarnings('ignore')

# Device selection
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# =============================================================================
# SECTION 1: DATA HANDLING FOR PERSONAL PORTFOLIO
# =============================================================================

class PersonalPortfolioData:
    """
    Data handler for personal portfolio assets.
    
    Asset Universe:
    - Individual equities (user-specified tickers)
    - Diversified equity mutual fund (index-like core)
    - Gold ETF
    - Silver ETF
    
    This class mirrors the data loading in ttn_global_markets.py but is
    tailored for a personal portfolio context.
    """
    
    def __init__(self, 
                 equities: List[str],
                 core_fund: str = 'VTI',  # Total market index
                 gold_etf: str = 'GLD',
                 silver_etf: str = 'SLV',
                 start_date: str = '2020-01-01',
                 end_date: str = '2026-01-01'):
        """
        Initialize personal portfolio data handler.
        
        Parameters:
        -----------
        equities : List[str]
            Individual stock tickers
        core_fund : str
            Diversified equity fund ticker
        gold_etf : str
            Gold ETF ticker
        silver_etf : str
            Silver ETF ticker
        """
        self.equities = equities
        self.core_fund = core_fund
        self.gold_etf = gold_etf
        self.silver_etf = silver_etf
        self.start_date = start_date
        self.end_date = end_date
        
        # Build complete ticker list with asset class labels
        self.tickers = equities + [core_fund, gold_etf, silver_etf]
        self.n_assets = len(self.tickers)
        
        # Asset class mapping (for caps and analysis)
        self.asset_classes = {}
        for t in equities:
            self.asset_classes[t] = 'equity_individual'
        self.asset_classes[core_fund] = 'equity_core'
        self.asset_classes[gold_etf] = 'commodity_gold'
        self.asset_classes[silver_etf] = 'commodity_silver'
        
        # Data storage
        self.prices = None
        self.returns = None
        self.corr_matrix = None
        self.cov_matrix = None
        self.mean_returns = None
        self.std_returns = None
        
    def download_data(self) -> pd.DataFrame:
        """
        Download price data for all assets.
        Falls back to synthetic data if download fails.
        """
        try:
            import yfinance as yf
            print(f"Downloading data for {len(self.tickers)} assets...")
            data = yf.download(self.tickers, start=self.start_date, 
                             end=self.end_date, progress=False)
            
            # Handle multi-level columns
            if isinstance(data.columns, pd.MultiIndex):
                for price_col in ['Adj Close', 'Close']:
                    if price_col in data.columns.get_level_values(0):
                        data = data[price_col]
                        break
            elif 'Adj Close' in data.columns:
                data = data['Adj Close']
            elif 'Close' in data.columns:
                data = data['Close']
            
            data = data.dropna()
            
            if len(data) > 100:
                print(f"Downloaded {len(data)} days of data")
                self.prices = data
                return data
            else:
                print("Insufficient data. Using synthetic data.")
                return self._generate_synthetic_data()
                
        except Exception as e:
            print(f"Download error: {e}. Using synthetic data.")
            return self._generate_synthetic_data()
    
    def _generate_synthetic_data(self, n_days: int = 1000) -> pd.DataFrame:
        """
        Generate realistic synthetic data with appropriate correlation structure.
        
        The correlation structure reflects:
        - High correlation among individual equities
        - Moderate correlation between equities and core fund
        - Low/negative correlation of commodities with equities
        - High correlation between gold and silver
        """
        np.random.seed(42)
        n = self.n_assets
        
        # Build correlation matrix by asset class
        corr = np.eye(n)
        
        n_equities = len(self.equities)
        
        # Intra-equity correlations (high)
        for i in range(n_equities):
            for j in range(i+1, n_equities):
                corr[i, j] = corr[j, i] = 0.6 + 0.2 * np.random.rand()
        
        # Equity-core correlations (moderate-high)
        core_idx = n_equities
        for i in range(n_equities):
            corr[i, core_idx] = corr[core_idx, i] = 0.7 + 0.15 * np.random.rand()
        
        # Commodity indices
        gold_idx = n_equities + 1
        silver_idx = n_equities + 2
        
        # Equity-gold correlations (low)
        for i in range(n_equities + 1):
            corr[i, gold_idx] = corr[gold_idx, i] = 0.05 + 0.1 * np.random.rand()
        
        # Equity-silver correlations (low-moderate)
        for i in range(n_equities + 1):
            corr[i, silver_idx] = corr[silver_idx, i] = 0.1 + 0.1 * np.random.rand()
        
        # Gold-silver correlation (high)
        corr[gold_idx, silver_idx] = corr[silver_idx, gold_idx] = 0.75
        
        # Make positive definite
        eigvals, eigvecs = np.linalg.eigh(corr)
        eigvals = np.maximum(eigvals, 0.01)
        corr = eigvecs @ np.diag(eigvals) @ eigvecs.T
        corr = (corr + corr.T) / 2
        np.fill_diagonal(corr, 1.0)
        
        # Cholesky decomposition
        L = np.linalg.cholesky(corr)
        
        # Asset-specific parameters
        annual_returns = np.zeros(n)
        annual_vols = np.zeros(n)
        
        # Individual equities: higher returns, higher vol
        for i in range(n_equities):
            annual_returns[i] = 0.08 + 0.08 * np.random.rand()
            annual_vols[i] = 0.25 + 0.15 * np.random.rand()
        
        # Core fund: moderate return, moderate vol
        annual_returns[core_idx] = 0.10
        annual_vols[core_idx] = 0.18
        
        # Gold: low return, moderate vol
        annual_returns[gold_idx] = 0.04
        annual_vols[gold_idx] = 0.15
        
        # Silver: low return, high vol
        annual_returns[silver_idx] = 0.03
        annual_vols[silver_idx] = 0.25
        
        # Generate returns
        daily_returns = annual_returns / 252
        daily_vols = annual_vols / np.sqrt(252)
        
        z = np.random.randn(n_days, n)
        correlated_z = z @ L.T
        returns = daily_returns + correlated_z * daily_vols
        
        # Convert to prices
        prices = 100 * np.exp(np.cumsum(returns, axis=0))
        
        dates = pd.date_range(start=self.start_date, periods=n_days, freq='B')
        self.prices = pd.DataFrame(prices, index=dates, columns=self.tickers)
        
        return self.prices
    
    def compute_statistics(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Compute returns and correlation statistics.
        
        This is IDENTICAL to the computation in ttn_global_markets.py.
        """
        if self.prices is None:
            self.download_data()
        
        # Log returns (same as ttn_global_markets.py)
        self.returns = np.log(self.prices / self.prices.shift(1)).dropna()
        
        self.corr_matrix = self.returns.corr().values
        self.mean_returns = self.returns.mean().values * 252  # Annualized
        self.std_returns = self.returns.std().values * np.sqrt(252)  # Annualized
        self.cov_matrix = np.outer(self.std_returns, self.std_returns) * self.corr_matrix
        
        return (self.returns.values, self.corr_matrix, 
                self.mean_returns, self.std_returns)


# =============================================================================
# SECTION 2: TTN TOPOLOGY FROM CORRELATIONS (IDENTICAL TO GLOBAL MARKETS)
# =============================================================================

def correlation_to_distance(corr_matrix: np.ndarray) -> np.ndarray:
    """
    Convert correlation to distance metric for clustering.
    
    d_ij = sqrt(0.5 * (1 - ρ_ij))
    
    This transformation is CRITICAL for the TTN topology:
    - Highly correlated assets (ρ → 1) have small distance (merge early)
    - Uncorrelated assets (ρ → 0) have distance sqrt(0.5) ≈ 0.71
    - Anti-correlated assets (ρ → -1) have distance 1 (merge late)
    
    IDENTICAL TO: ttn_global_markets.py
    """
    distance_matrix = np.sqrt(0.5 * (1 - corr_matrix))
    np.fill_diagonal(distance_matrix, 0)
    return distance_matrix


def build_ttn_topology(corr_matrix: np.ndarray, 
                       method: str = 'ward') -> Tuple[np.ndarray, Any, Dict]:
    """
    Build Tree Tensor Network topology from correlation matrix.
    
    The TTN topology is derived from Ward hierarchical clustering:
    1. Convert correlations to distances
    2. Apply Ward clustering (minimizes variance within clusters)
    3. Extract tree structure
    
    WHY WARD CLUSTERING?
    Ward clustering minimizes within-cluster variance, which in our
    context means grouping assets with similar risk profiles. This
    is exactly what we want for the TTN: assets that share risk
    factors should be contracted first.
    
    IDENTICAL TO: ttn_global_markets.py perform_hrp_clustering() +
                  get_tree_structure()
    """
    dist_matrix = correlation_to_distance(corr_matrix)
    condensed_dist = squareform(dist_matrix)
    
    # Ward clustering
    linkage_matrix = linkage(condensed_dist, method=method)
    
    # Extract tree structure
    tree_root = to_tree(linkage_matrix)
    
    # Build node info dictionary
    edges = []
    node_info = {}
    
    def traverse(node, parent=None, depth=0):
        node_id = node.id
        node_info[node_id] = {
            'is_leaf': node.is_leaf(),
            'count': node.count,
            'dist': node.dist if hasattr(node, 'dist') else 0,
            'depth': depth
        }
        
        if parent is not None:
            edges.append((parent, node_id))
        
        if not node.is_leaf():
            traverse(node.left, node_id, depth + 1)
            traverse(node.right, node_id, depth + 1)
    
    traverse(tree_root)
    
    return linkage_matrix, tree_root, node_info


# =============================================================================
# SECTION 3: TENSOR DEFINITIONS AND RISK ENCODING
# =============================================================================

class RiskTensor:
    """
    A tensor that encodes risk information for an asset or asset cluster.
    
    PHYSICAL INTERPRETATION:
    In the language of statistical mechanics, each tensor encodes:
    - Local "energy" (variance/risk)
    - Interaction strengths (correlations with neighbors in tree)
    - Entanglement with the rest of the system
    
    The tensor at each node has shape determined by:
    - Physical dimension (d): discretized variance states
    - Bond dimensions: entanglement with parent/children
    
    WHAT THE EIGENVALUES MEAN:
    When we SVD a risk tensor, the singular values represent:
    - Large σ_i: Dominant risk modes (systematic factors)
    - Small σ_i: Weak risk modes (idiosyncratic noise)
    
    Truncating small singular values = discarding idiosyncratic risk
    = focusing on systematic factors = RG coarse-graining
    """
    
    def __init__(self, 
                 variance: float,
                 correlations: np.ndarray,
                 bond_dim: int,
                 is_leaf: bool = True,
                 device: str = 'cpu'):
        """
        Initialize a risk tensor.
        
        Parameters:
        -----------
        variance : float
            Asset variance (diagonal of covariance matrix)
        correlations : np.ndarray
            Correlation vector with other assets
        bond_dim : int
            Maximum bond dimension (entanglement capacity)
        is_leaf : bool
            Whether this is a leaf (individual asset) or internal node
        """
        self.variance = variance
        self.correlations = correlations
        self.bond_dim = bond_dim
        self.is_leaf = is_leaf
        self.device = device
        
        # Compute "risk energy" = variance weighted by correlation strength
        self.risk_energy = variance * (1 + np.abs(correlations).mean())
        
        # Singular values after truncation (updated during RG flow)
        self.singular_values = None
        self.truncation_error = 0.0
        self.retained_modes = bond_dim
        
    def to_tensor(self) -> torch.Tensor:
        """Convert to PyTorch tensor for computation."""
        if self.is_leaf:
            # Leaf tensor: encodes local variance and correlation structure
            # Shape: [bond_dim, bond_dim] for consistent contraction
            # Encode risk information in the diagonal and off-diagonal elements
            tensor = np.eye(self.bond_dim) * (1 + self.variance)
            
            # Add correlation structure as off-diagonal perturbations
            n_corr = min(len(self.correlations), self.bond_dim)
            for i in range(n_corr):
                for j in range(i+1, min(n_corr, self.bond_dim)):
                    corr_val = self.correlations[j] if j < len(self.correlations) else 0
                    tensor[i, j] = tensor[j, i] = 0.1 * corr_val
            
            # Add small noise to break symmetry
            tensor += 0.01 * np.random.randn(*tensor.shape)
        else:
            # Internal tensor: will be computed by contraction
            tensor = np.eye(self.bond_dim)
        
        return torch.tensor(tensor, dtype=torch.float32, device=self.device)


class TTNRiskNetwork(nn.Module):
    """
    Tree Tensor Network for risk/portfolio optimization.
    
    This class implements the EXACT same TTN structure as in
    ttn_global_markets.py, but with explicit risk tensor semantics
    and truncation tracking.
    
    ARCHITECTURE:
    - Leaf nodes: Individual assets with risk tensors
    - Internal nodes: Contracted (merged) risk tensors
    - Root: Global risk state
    
    THE RG FLOW:
    1. Start at leaves (individual asset risk)
    2. Contract neighboring assets (high correlation merges first)
    3. Truncate (discard small singular values = weak risk modes)
    4. Repeat until root is reached
    
    This is EXACTLY a renormalization group transformation:
    - UV (fine-grained): Individual asset variances
    - IR (coarse-grained): Systematic risk factors
    """
    
    def __init__(self,
                 n_assets: int,
                 tree_root,
                 cov_matrix: np.ndarray,
                 corr_matrix: np.ndarray,
                 mean_returns: np.ndarray,
                 bond_dim: int = 16,
                 truncation_threshold: float = 0.01,
                 device: str = 'cpu'):
        super().__init__()
        
        self.n_assets = n_assets
        self.tree_root = tree_root
        self.cov_matrix = cov_matrix
        self.corr_matrix = corr_matrix
        self.mean_returns = mean_returns
        self.bond_dim = bond_dim
        self.truncation_threshold = truncation_threshold
        self.device = device
        
        # Variances from covariance diagonal
        self.variances = np.diag(cov_matrix)
        
        # Build risk tensors for each node
        self.risk_tensors = {}
        self._build_risk_tensors(tree_root)
        
        # Variational parameters for angle-based allocation
        # (Same approach as ttn_global_markets.py TreeTensorNetwork)
        self.angle_params = nn.Parameter(
            torch.randn(n_assets, device=device) * 1.0
        )
        self.angle_logvar = nn.Parameter(
            torch.zeros(n_assets, device=device) - 0.5
        )
        
        # Track RG flow diagnostics
        self.truncation_history = []
        self.retained_variance_ratio = []
        
    def _build_risk_tensors(self, node, parent_id=None):
        """Recursively build risk tensors for all nodes."""
        node_id = node.id
        
        if node.is_leaf():
            # Leaf = individual asset
            var = self.variances[node_id]
            corr = self.corr_matrix[node_id, :]
            self.risk_tensors[node_id] = RiskTensor(
                variance=var,
                correlations=corr,
                bond_dim=self.bond_dim,
                is_leaf=True,
                device=self.device
            )
        else:
            # Internal node: placeholder, computed during contraction
            self.risk_tensors[node_id] = RiskTensor(
                variance=0.0,  # Will be computed
                correlations=np.zeros(self.n_assets),
                bond_dim=self.bond_dim,
                is_leaf=False,
                device=self.device
            )
            self._build_risk_tensors(node.left, node_id)
            self._build_risk_tensors(node.right, node_id)
    
    def contract_and_truncate(self, 
                              left_tensor: torch.Tensor,
                              right_tensor: torch.Tensor,
                              max_bond: int = None) -> Tuple[torch.Tensor, float, np.ndarray]:
        """
        Contract two tensors and truncate via SVD.
        
        THIS IS THE CORE RG STEP.
        
        WHAT TRUNCATION MEANS FINANCIALLY:
        When we perform SVD: A = U @ S @ V^T
        
        The singular values S = [σ_1, σ_2, ..., σ_n] represent:
        - σ_1 (largest): Dominant shared risk mode (market factor)
        - σ_2, σ_3, ...: Secondary factors (sector, style, etc.)
        - σ_n (smallest): Idiosyncratic noise
        
        By keeping only the top k singular values, we:
        1. Retain systematic risk (what we care about)
        2. Discard idiosyncratic noise (reduces overfitting)
        3. Get a more robust coarse-grained representation
        
        WHY THIS IMPROVES ROBUSTNESS:
        In standard portfolio optimization, estimation error in the
        covariance matrix leads to unstable weights. By truncating,
        we effectively regularize - we're saying "ignore small
        correlations, they're probably noise."
        
        Parameters:
        -----------
        left_tensor : torch.Tensor
            Left child tensor
        right_tensor : torch.Tensor
            Right child tensor
        max_bond : int
            Maximum bond dimension to retain
            
        Returns:
        --------
        contracted : torch.Tensor
            Truncated contracted tensor
        truncation_error : float
            Fraction of variance discarded
        singular_values : np.ndarray
            Full singular value spectrum (for diagnostics)
        """
        if max_bond is None:
            max_bond = self.bond_dim
        
        # Contract: sum over shared index
        # For our tensors: contracted[i, k] = sum_j left[i, j] * right[j, k]
        contracted = torch.mm(left_tensor, right_tensor.T)
        
        # SVD for truncation
        U, S, Vh = torch.linalg.svd(contracted, full_matrices=False)
        
        # Determine how many modes to keep
        total_var = (S ** 2).sum().item()
        cumvar = torch.cumsum(S ** 2, dim=0) / total_var
        
        # Keep modes that retain at least (1 - threshold) variance
        keep = (cumvar < (1 - self.truncation_threshold)).sum().item() + 1
        keep = min(keep, max_bond, len(S))
        keep = max(keep, 1)  # Keep at least one mode
        
        # Truncate
        U_trunc = U[:, :keep]
        S_trunc = S[:keep]
        Vh_trunc = Vh[:keep, :]
        
        # Compute truncation error
        retained_var = (S_trunc ** 2).sum().item()
        truncation_error = 1 - retained_var / total_var
        
        # Reconstruct truncated tensor
        truncated = U_trunc @ torch.diag(S_trunc) @ Vh_trunc
        
        # Store diagnostics
        self.truncation_history.append({
            'kept_modes': keep,
            'total_modes': len(S),
            'truncation_error': truncation_error,
            'singular_values': S.detach().cpu().numpy()
        })
        self.retained_variance_ratio.append(retained_var / total_var)
        
        return truncated, truncation_error, S.detach().cpu().numpy()
    
    def run_rg_flow(self) -> Dict[str, Any]:
        """
        Execute the full RG flow from leaves to root.
        
        This performs the TTN contraction following the tree topology,
        applying truncation at each merge step.
        
        Returns:
        --------
        diagnostics : Dict
            Full diagnostics of the RG flow
        """
        self.truncation_history = []
        self.retained_variance_ratio = []
        
        # Storage for contracted tensors
        contracted_tensors = {}
        node_importance = {}  # Track importance through the flow
        
        def contract_subtree(node):
            """Recursively contract a subtree."""
            if node.is_leaf():
                # Leaf: return the risk tensor
                tensor = self.risk_tensors[node.id].to_tensor()
                importance = 1.0 / self.n_assets  # Equal initial importance
                contracted_tensors[node.id] = tensor
                node_importance[node.id] = importance
                return tensor, importance
            
            # Get children
            left_tensor, left_imp = contract_subtree(node.left)
            right_tensor, right_imp = contract_subtree(node.right)
            
            # Contract and truncate
            merged, trunc_error, sing_vals = self.contract_and_truncate(
                left_tensor, right_tensor
            )
            
            # Update importance based on retained variance
            retained_ratio = 1 - trunc_error
            importance = (left_imp + right_imp) * retained_ratio
            
            contracted_tensors[node.id] = merged
            node_importance[node.id] = importance
            
            # Update the risk tensor with computed values
            self.risk_tensors[node.id].singular_values = sing_vals
            self.risk_tensors[node.id].truncation_error = trunc_error
            self.risk_tensors[node.id].retained_modes = len(sing_vals) - int(
                trunc_error * len(sing_vals)
            )
            
            return merged, importance
        
        # Run the flow
        root_tensor, root_importance = contract_subtree(self.tree_root)
        
        # Compute importance flow back to leaves
        leaf_importance = self._backpropagate_importance(node_importance)
        
        return {
            'root_tensor': root_tensor,
            'node_importance': node_importance,
            'leaf_importance': leaf_importance,
            'truncation_history': self.truncation_history,
            'retained_variance_ratio': self.retained_variance_ratio
        }
    
    def _backpropagate_importance(self, 
                                  node_importance: Dict[int, float]) -> np.ndarray:
        """
        Backpropagate importance from root to leaves.
        
        This computes how much each leaf contributes to the final
        (coarse-grained) risk representation.
        
        The importance flow is:
        importance[leaf] = importance[root] * (path_weight from leaf to root)
        
        where path_weight is the product of retained variance ratios
        along the path.
        """
        leaf_importance = np.zeros(self.n_assets)
        
        def propagate(node, incoming_importance):
            if node.is_leaf():
                leaf_importance[node.id] = incoming_importance
                return
            
            # Split importance between children based on their subtree sizes
            left_size = node.left.count
            right_size = node.right.count
            total_size = left_size + right_size
            
            # Also weight by the node's importance
            node_imp = node_importance.get(node.id, 1.0)
            
            left_share = incoming_importance * (left_size / total_size) * node_imp
            right_share = incoming_importance * (right_size / total_size) * node_imp
            
            propagate(node.left, left_share)
            propagate(node.right, right_share)
        
        propagate(self.tree_root, 1.0)
        
        # Normalize
        if leaf_importance.sum() > 0:
            leaf_importance = leaf_importance / leaf_importance.sum()
        
        return leaf_importance
    
    def get_angle_distribution(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get the variational angle distribution.
        
        IDENTICAL TO: ttn_global_markets.py TreeTensorNetwork
        """
        mean_angles = torch.tanh(self.angle_params) * np.pi
        std = torch.exp(0.5 * self.angle_logvar)
        return mean_angles, std
    
    def sample_angles(self, n_samples: int = 1) -> torch.Tensor:
        """Sample angle configurations using reparameterization trick."""
        mean, std = self.get_angle_distribution()
        
        if n_samples == 1:
            eps = torch.randn_like(mean)
            return mean + std * eps
        else:
            eps = torch.randn(n_samples, self.n_assets, device=self.device)
            return mean.unsqueeze(0) + std.unsqueeze(0) * eps
    
    def forward(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass returning mean angles and std."""
        return self.get_angle_distribution()


# =============================================================================
# SECTION 4: VARIATIONAL WEIGHT EXTRACTION (NO MARKOWITZ!)
# =============================================================================

class TTNWeightExtractor:
    """
    Extract portfolio weights from TTN via tensor contractions.
    
    THIS IS NOT MARKOWITZ. We do NOT:
    - Solve a quadratic program
    - Invert the covariance matrix
    - Use mean-variance formulas
    
    Instead, weights emerge from:
    1. Importance flow through the TTN hierarchy
    2. Retained variance contribution of each leaf
    3. Return signal modulation
    
    PHYSICAL INTERPRETATION:
    In the RG language, each asset's weight represents its
    contribution to the "ground state" of the risk Hamiltonian.
    Assets that:
    - Have high importance flow (survive truncation)
    - Contribute to retained systematic factors
    - Have favorable return/risk characteristics
    get higher weights.
    """
    
    def __init__(self, 
                 ttn: TTNRiskNetwork,
                 temperature: float = 0.5,
                 return_weight: float = 1.0):
        """
        Initialize the weight extractor.
        
        Parameters:
        -----------
        ttn : TTNRiskNetwork
            The TTN risk network
        temperature : float
            Controls concentration: low T = more concentrated
        return_weight : float
            How much to weight returns vs. pure risk structure
        """
        self.ttn = ttn
        self.temperature = temperature
        self.return_weight = return_weight
    
    def extract_weights(self, 
                        apply_caps: bool = True,
                        max_commodity: float = 0.3,
                        max_single_equity: float = 0.25) -> np.ndarray:
        """
        Extract portfolio weights from TTN contractions.
        
        THE WEIGHT FORMULA (variational TTN-derived):
        
        w_i ∝ importance_i * exp(return_signal_i / T)
        
        where:
        - importance_i: Flow from leaf i to root (from RG flow)
        - return_signal_i: Normalized expected return
        - T: Temperature (risk tolerance)
        
        This is analogous to a Boltzmann distribution over portfolio
        configurations, where the "energy" includes both risk structure
        (from TTN) and return signal.
        
        Parameters:
        -----------
        apply_caps : bool
            Whether to apply asset class caps
        max_commodity : float
            Maximum total weight in commodities
        max_single_equity : float
            Maximum weight in any single equity
            
        Returns:
        --------
        weights : np.ndarray
            Portfolio weights (sum to 1, all >= 0)
        """
        # Run RG flow to get importance
        rg_results = self.ttn.run_rg_flow()
        leaf_importance = rg_results['leaf_importance']
        
        # Return signal (normalized)
        returns = self.ttn.mean_returns
        return_signal = (returns - returns.min()) / (returns.max() - returns.min() + 1e-10)
        
        # Combine importance and return signal
        # Low temperature: more weight on returns
        # High temperature: more weight on risk structure
        log_weights = (
            np.log(leaf_importance + 1e-10) +
            self.return_weight * return_signal / self.temperature
        )
        
        # Softmax to get probabilities
        weights = np.exp(log_weights - log_weights.max())
        weights = weights / weights.sum()
        
        # Apply constraints
        if apply_caps:
            weights = self._apply_caps(
                weights, 
                max_commodity=max_commodity,
                max_single_equity=max_single_equity
            )
        
        return weights
    
    def _apply_caps(self, 
                    weights: np.ndarray,
                    max_commodity: float,
                    max_single_equity: float) -> np.ndarray:
        """
        Apply asset class caps while preserving relative weights.
        
        Uses iterative normalization to satisfy constraints.
        """
        weights = weights.copy()
        n_equities = self.ttn.n_assets - 3  # Assuming 3 non-equity assets
        
        # Identify indices
        equity_indices = list(range(n_equities + 1))  # Including core fund
        commodity_indices = [n_equities + 1, n_equities + 2]  # Gold, Silver
        
        max_iterations = 100
        for _ in range(max_iterations):
            violated = False
            
            # Cap single equities
            for i in range(n_equities):
                if weights[i] > max_single_equity:
                    excess = weights[i] - max_single_equity
                    weights[i] = max_single_equity
                    # Redistribute to others
                    other_indices = [j for j in range(len(weights)) if j != i]
                    other_total = weights[other_indices].sum()
                    if other_total > 0:
                        weights[other_indices] *= (1 + excess / other_total)
                    violated = True
            
            # Cap total commodities
            commodity_total = weights[commodity_indices].sum()
            if commodity_total > max_commodity:
                scale = max_commodity / commodity_total
                weights[commodity_indices] *= scale
                # Redistribute to equities
                excess = commodity_total - max_commodity
                equity_total = weights[equity_indices].sum()
                if equity_total > 0:
                    weights[equity_indices] *= (1 + excess / equity_total)
                violated = True
            
            # Re-normalize
            weights = weights / weights.sum()
            
            if not violated:
                break
        
        return weights
    
    def extract_weights_temperature_sweep(self,
                                          temperatures: np.ndarray,
                                          **cap_kwargs) -> List[np.ndarray]:
        """
        Extract weights for multiple temperatures.
        
        This produces a family of portfolios:
        - Low T: Concentrated, return-seeking
        - High T: Diversified, risk-balanced
        """
        all_weights = []
        for T in temperatures:
            self.temperature = T
            weights = self.extract_weights(**cap_kwargs)
            all_weights.append(weights)
        return all_weights


# =============================================================================
# SECTION 5: HAMILTONIAN AND FREE ENERGY (FROM GLOBAL MARKETS TTN)
# =============================================================================

class PersonalPortfolioHamiltonian(nn.Module):
    """
    XY spin Hamiltonian for personal portfolio.
    
    IDENTICAL STRUCTURE to ttn_global_markets.py HyperbolicXYModel,
    but adapted for our context.
    
    Hamiltonian:
        H = -Σ_{i<j} J_ij cos(θ_i - θ_j) - Σ_i h_i cos(θ_i)
    
    where:
        J_ij: Coupling from correlation (high corr = want to align)
        h_i: External field from returns (high return = favor θ=0)
        θ_i: Spin angle ↔ allocation preference
    """
    
    def __init__(self,
                 n_assets: int,
                 corr_matrix: np.ndarray,
                 mean_returns: np.ndarray,
                 device: str = 'cpu'):
        super().__init__()
        self.n_assets = n_assets
        self.device = device
        
        # Coupling from correlations
        # J_ij > 0 for positive correlation (assets want to align)
        self.J = torch.tensor(
            corr_matrix * 1.5,  # Coupling strength
            dtype=torch.float32, 
            device=device
        )
        
        # External field from returns
        returns_norm = (mean_returns - mean_returns.min()) / (
            mean_returns.max() - mean_returns.min() + 1e-10
        )
        self.h = torch.tensor(
            returns_norm * 2.0,  # Field strength
            dtype=torch.float32,
            device=device
        )
    
    def compute_energy(self, theta: torch.Tensor) -> torch.Tensor:
        """Compute Hamiltonian energy for spin configuration."""
        # Interaction: -Σ J_ij cos(θ_i - θ_j)
        theta_diff = theta.unsqueeze(1) - theta.unsqueeze(0)
        interaction = -0.5 * torch.sum(self.J * torch.cos(theta_diff))
        
        # Field: -Σ h_i cos(θ_i)
        field = -torch.sum(self.h * torch.cos(theta))
        
        return interaction + field
    
    def theta_to_weights(self, 
                         theta: torch.Tensor, 
                         beta: float = 2.0) -> torch.Tensor:
        """
        Convert spin angles to portfolio weights.
        
        θ = 0: Maximum allocation preference
        θ = ±π: Minimum allocation preference
        """
        raw_weights = (1 + torch.cos(theta)) / 2
        logits = beta * raw_weights
        return torch.softmax(logits, dim=0)
    
    def compute_entropy(self, weights: torch.Tensor) -> torch.Tensor:
        """Shannon entropy of portfolio weights."""
        return -torch.sum(weights * torch.log(weights + 1e-10))
    
    def compute_free_energy(self,
                            theta: torch.Tensor,
                            temperature: float,
                            weight_beta: float = 3.0) -> Tuple[torch.Tensor, ...]:
        """
        Free energy: F = <H> - T*S
        
        Low T: Energy-dominated (return-seeking)
        High T: Entropy-dominated (diversified)
        """
        energy = self.compute_energy(theta)
        weights = self.theta_to_weights(theta, beta=weight_beta)
        entropy = self.compute_entropy(weights)
        
        free_energy = energy - temperature * entropy
        return free_energy, energy, entropy, weights


# =============================================================================
# SECTION 6: VARIATIONAL OPTIMIZER (FROM GLOBAL MARKETS TTN)
# =============================================================================

class PersonalPortfolioOptimizer:
    """
    Variational optimizer combining TTN structure with free energy minimization.
    
    This optimizer:
    1. Uses the TTN importance structure as a prior
    2. Minimizes variational free energy
    3. Extracts weights via tensor contractions
    
    IDENTICAL PHILOSOPHY to ttn_global_markets.py VariationalOptimizer
    """
    
    def __init__(self,
                 ttn: TTNRiskNetwork,
                 hamiltonian: PersonalPortfolioHamiltonian,
                 device: str = 'cpu'):
        self.ttn = ttn
        self.hamiltonian = hamiltonian
        self.device = device
    
    def compute_variational_free_energy(self,
                                        temperature: float,
                                        n_samples: int = 32) -> Tuple[torch.Tensor, ...]:
        """
        Compute variational free energy via Monte Carlo sampling.
        
        IDENTICAL TO: ttn_global_markets.py
        """
        angles = self.ttn.sample_angles(n_samples)
        weight_beta = 1.0 + 3.0 / (temperature + 0.1)
        
        energies = []
        weight_entropies = []
        
        for i in range(n_samples):
            E = self.hamiltonian.compute_energy(angles[i])
            energies.append(E)
            
            weights = self.hamiltonian.theta_to_weights(angles[i], beta=weight_beta)
            w_entropy = -torch.sum(weights * torch.log(weights + 1e-10))
            weight_entropies.append(w_entropy)
        
        mean_energy = torch.stack(energies).mean()
        mean_weight_entropy = torch.stack(weight_entropies).mean()
        
        _, std = self.ttn.get_angle_distribution()
        var_entropy = 0.5 * torch.sum(torch.log(2 * np.pi * np.e * std**2 + 1e-10))
        
        total_entropy = var_entropy + mean_weight_entropy
        F = mean_energy - temperature * total_entropy
        
        return F, mean_energy, total_entropy
    
    def optimize(self,
                 temperature: float,
                 n_iterations: int = 500,
                 lr: float = 0.01,
                 n_samples: int = 16) -> Tuple[np.ndarray, Dict]:
        """
        Optimize variational free energy.
        
        Returns weights derived from the optimized TTN, NOT from Markowitz.
        """
        optimizer = optim.Adam(self.ttn.parameters(), lr=lr)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, n_iterations)
        
        weight_beta = 1.0 + 3.0 / (temperature + 0.1)
        
        history = {'F': [], 'E': [], 'S': [], 'weights': []}
        
        for i in range(n_iterations):
            optimizer.zero_grad()
            F, E, S = self.compute_variational_free_energy(temperature, n_samples)
            F.backward()
            torch.nn.utils.clip_grad_norm_(self.ttn.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            
            history['F'].append(F.item())
            history['E'].append(E.item())
            history['S'].append(S.item())
            
            if (i + 1) % 100 == 0:
                print(f"  Iter {i+1}: F={F.item():.4f}, E={E.item():.4f}, S={S.item():.4f}")
        
        # Extract final weights via tensor contraction
        with torch.no_grad():
            final_angles = self.ttn.get_angle_distribution()[0]
            final_weights = self.hamiltonian.theta_to_weights(
                final_angles, beta=weight_beta
            )
        
        return final_weights.cpu().numpy(), history


# =============================================================================
# SECTION 7: DIAGNOSTICS AND VISUALIZATION
# =============================================================================

class TTNDiagnostics:
    """
    Comprehensive diagnostics for TTN portfolio optimization.
    """
    
    def __init__(self, 
                 ttn: TTNRiskNetwork,
                 data: PersonalPortfolioData,
                 output_dir: str = '.'):
        self.ttn = ttn
        self.data = data
        self.output_dir = output_dir
        
    def plot_correlation_heatmap(self, save_path: str = None):
        """Visualize the correlation matrix."""
        fig, ax = plt.subplots(figsize=(10, 8))
        
        corr = self.data.corr_matrix
        im = ax.imshow(corr, cmap='RdBu_r', vmin=-1, vmax=1)
        
        ax.set_xticks(range(len(self.data.tickers)))
        ax.set_yticks(range(len(self.data.tickers)))
        ax.set_xticklabels(self.data.tickers, rotation=45, ha='right')
        ax.set_yticklabels(self.data.tickers)
        
        for i in range(len(self.data.tickers)):
            for j in range(len(self.data.tickers)):
                color = 'white' if abs(corr[i, j]) > 0.5 else 'black'
                ax.text(j, i, f'{corr[i, j]:.2f}', ha='center', va='center',
                       fontsize=9, color=color)
        
        plt.colorbar(im, ax=ax, label='Correlation')
        ax.set_title('Asset Correlation Matrix\n(Basis for TTN Topology)', fontsize=14)
        
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Saved: {save_path}")
        plt.close()
    
    def plot_tree_structure(self, 
                            linkage_matrix: np.ndarray,
                            save_path: str = None):
        """Visualize the TTN tree structure (dendrogram)."""
        fig, ax = plt.subplots(figsize=(12, 6))
        
        dendrogram(linkage_matrix, labels=self.data.tickers, ax=ax,
                  leaf_rotation=45, leaf_font_size=10)
        
        ax.set_title('TTN Hierarchy (Ward Clustering)\n'
                    'High correlation assets merge first (lower in tree)', fontsize=14)
        ax.set_ylabel('Distance (1 - correlation)', fontsize=12)
        
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Saved: {save_path}")
        plt.close()
    
    def plot_risk_flow(self, 
                       rg_results: Dict,
                       save_path: str = None):
        """
        Visualize the risk/importance flow through the TTN.
        
        This shows how importance propagates from leaves to root,
        and how truncation affects different branches.
        """
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Plot 1: Leaf importance
        ax1 = axes[0]
        importance = rg_results['leaf_importance']
        colors = plt.cm.viridis(importance / importance.max())
        
        bars = ax1.bar(self.data.tickers, importance, color=colors)
        ax1.set_ylabel('Importance (RG Flow)', fontsize=12)
        ax1.set_title('Leaf Importance from TTN Contraction', fontsize=14)
        ax1.tick_params(axis='x', rotation=45)
        
        # Add value labels
        for bar, val in zip(bars, importance):
            ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{val:.3f}', ha='center', fontsize=9)
        
        # Plot 2: Retained variance through RG steps
        ax2 = axes[1]
        retained = rg_results['retained_variance_ratio']
        truncation = [h['truncation_error'] for h in rg_results['truncation_history']]
        
        steps = range(len(retained))
        ax2.bar(steps, retained, alpha=0.7, label='Retained Variance', color='steelblue')
        ax2.plot(steps, [1 - t for t in truncation], 'ro-', 
                label='1 - Truncation Error', markersize=8)
        
        ax2.set_xlabel('RG Step (Contraction)', fontsize=12)
        ax2.set_ylabel('Fraction', fontsize=12)
        ax2.set_title('Variance Retained at Each RG Step\n'
                     '(Higher = more systematic risk retained)', fontsize=14)
        ax2.legend()
        ax2.set_ylim(0, 1.1)
        
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Saved: {save_path}")
        plt.close()
    
    def plot_singular_value_spectrum(self,
                                     rg_results: Dict,
                                     save_path: str = None):
        """
        Plot singular value spectra at each RG step.
        
        INTERPRETATION:
        - Sharp dropoff: Clear separation of systematic vs idiosyncratic
        - Gradual decay: No clear scale separation (harder to truncate)
        """
        fig, ax = plt.subplots(figsize=(10, 6))
        
        colors = plt.cm.plasma(np.linspace(0.2, 0.8, 
                                          len(rg_results['truncation_history'])))
        
        for i, h in enumerate(rg_results['truncation_history']):
            sv = h['singular_values']
            sv_normalized = sv / sv[0]  # Normalize by largest
            ax.semilogy(range(len(sv)), sv_normalized, 'o-', 
                       color=colors[i], label=f'Step {i+1}', alpha=0.7)
        
        ax.axhline(y=0.01, color='red', linestyle='--', 
                  label='Truncation threshold (1%)')
        
        ax.set_xlabel('Mode Index', fontsize=12)
        ax.set_ylabel('Singular Value (normalized)', fontsize=12)
        ax.set_title('Singular Value Spectrum at Each RG Step\n'
                    'Modes below threshold are truncated (idiosyncratic risk)',
                    fontsize=14)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Saved: {save_path}")
        plt.close()
    
    def plot_weight_comparison(self,
                               ttn_weights: np.ndarray,
                               equal_weights: np.ndarray,
                               temperatures: np.ndarray = None,
                               all_ttn_weights: List[np.ndarray] = None,
                               save_path: str = None):
        """Compare TTN weights with equal-weight baseline."""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Plot 1: TTN vs Equal Weight
        ax1 = axes[0]
        x = np.arange(len(self.data.tickers))
        width = 0.35
        
        ax1.bar(x - width/2, equal_weights, width, label='Equal Weight', 
               color='gray', alpha=0.7)
        ax1.bar(x + width/2, ttn_weights, width, label='TTN Optimized',
               color='steelblue', alpha=0.8)
        
        ax1.set_ylabel('Weight', fontsize=12)
        ax1.set_title('Portfolio Weights: TTN vs Equal Weight', fontsize=14)
        ax1.set_xticks(x)
        ax1.set_xticklabels(self.data.tickers, rotation=45, ha='right')
        ax1.legend()
        ax1.grid(True, alpha=0.3, axis='y')
        
        # Plot 2: Weights vs Temperature (if provided)
        ax2 = axes[1]
        if all_ttn_weights is not None and temperatures is not None:
            weights_array = np.array(all_ttn_weights)  # [n_temps, n_assets]
            
            for i, ticker in enumerate(self.data.tickers):
                ax2.plot(temperatures, weights_array[:, i], 'o-', 
                        label=ticker, markersize=6)
            
            ax2.set_xlabel('Temperature (Risk Tolerance)', fontsize=12)
            ax2.set_ylabel('Weight', fontsize=12)
            ax2.set_title('Weight Evolution with Temperature\n'
                         'Low T = concentrated, High T = diversified', fontsize=14)
            ax2.legend(loc='best', fontsize=8)
            ax2.grid(True, alpha=0.3)
        else:
            ax2.text(0.5, 0.5, 'Temperature sweep not provided',
                    ha='center', va='center', transform=ax2.transAxes)
        
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Saved: {save_path}")
        plt.close()


# =============================================================================
# SECTION 8: PERFORMANCE COMPARISON
# =============================================================================

class PerformanceAnalyzer:
    """
    Compare TTN portfolio with baselines.
    
    NO MARKOWITZ OPTIMIZATION HERE. We compare against:
    - Equal weight
    - Risk parity (1/vol)
    - HRP (hierarchical risk parity)
    """
    
    def __init__(self, data: PersonalPortfolioData):
        self.data = data
        
    def compute_portfolio_stats(self, 
                                weights: np.ndarray) -> Dict[str, float]:
        """Compute portfolio return, volatility, Sharpe."""
        ret = np.dot(weights, self.data.mean_returns)
        vol = np.sqrt(np.dot(weights.T, np.dot(self.data.cov_matrix, weights)))
        sharpe = ret / (vol + 1e-10)
        
        # Diversification ratio
        component_vol = np.sqrt(np.diag(self.data.cov_matrix))
        div_ratio = np.dot(weights, component_vol) / vol
        
        # Effective N (inverse of sum of squared weights)
        eff_n = 1.0 / (weights ** 2).sum()
        
        return {
            'return': ret,
            'volatility': vol,
            'sharpe': sharpe,
            'diversification_ratio': div_ratio,
            'effective_n': eff_n
        }
    
    def equal_weight(self) -> np.ndarray:
        """Equal weight portfolio."""
        return np.ones(self.data.n_assets) / self.data.n_assets
    
    def risk_parity_simple(self) -> np.ndarray:
        """Simple 1/vol risk parity."""
        vols = np.sqrt(np.diag(self.data.cov_matrix))
        inv_vols = 1 / vols
        return inv_vols / inv_vols.sum()
    
    def hrp_weights(self, linkage_matrix: np.ndarray) -> np.ndarray:
        """
        Hierarchical Risk Parity weights.
        
        This is a TTN-adjacent method: it uses the same tree structure
        but a different weight allocation rule.
        """
        n = self.data.n_assets
        order = dendrogram(linkage_matrix, no_plot=True)['leaves']
        
        def recursive_bisection(cluster_items, cov):
            if len(cluster_items) == 1:
                return {cluster_items[0]: 1.0}
            
            mid = len(cluster_items) // 2
            left_items = cluster_items[:mid]
            right_items = cluster_items[mid:]
            
            def cluster_var(items):
                sub_cov = cov[np.ix_(items, items)]
                w = np.ones(len(items)) / len(items)
                return np.dot(w.T, np.dot(sub_cov, w))
            
            left_var = cluster_var(left_items)
            right_var = cluster_var(right_items)
            total_var = left_var + right_var
            
            left_weight = 1 - left_var / total_var
            right_weight = 1 - left_weight
            
            left_weights = recursive_bisection(left_items, cov)
            right_weights = recursive_bisection(right_items, cov)
            
            result = {}
            for k, v in left_weights.items():
                result[k] = v * left_weight
            for k, v in right_weights.items():
                result[k] = v * right_weight
            
            return result
        
        weights_dict = recursive_bisection(order, self.data.cov_matrix)
        return np.array([weights_dict[i] for i in range(n)])
    
    def compare_all(self,
                    ttn_weights: np.ndarray,
                    linkage_matrix: np.ndarray) -> pd.DataFrame:
        """Compare all methods."""
        methods = {
            'TTN': ttn_weights,
            'Equal Weight': self.equal_weight(),
            '1/Vol': self.risk_parity_simple(),
            'HRP': self.hrp_weights(linkage_matrix)
        }
        
        results = []
        for name, weights in methods.items():
            stats = self.compute_portfolio_stats(weights)
            stats['method'] = name
            stats['weights'] = weights.tolist()
            results.append(stats)
        
        df = pd.DataFrame(results)
        df = df.set_index('method')
        
        return df
    
    def plot_comparison(self,
                        comparison_df: pd.DataFrame,
                        save_path: str = None):
        """Visualize the comparison."""
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
        methods = comparison_df.index.tolist()
        
        # Plot 1: Return vs Volatility
        ax1 = axes[0, 0]
        colors = ['steelblue', 'gray', 'orange', 'green']
        for i, method in enumerate(methods):
            ax1.scatter(comparison_df.loc[method, 'volatility'] * 100,
                       comparison_df.loc[method, 'return'] * 100,
                       s=200, c=colors[i], label=method, edgecolors='black',
                       linewidth=2, zorder=5)
        ax1.set_xlabel('Volatility (%)', fontsize=12)
        ax1.set_ylabel('Expected Return (%)', fontsize=12)
        ax1.set_title('Risk-Return Profile', fontsize=14)
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Sharpe Ratios
        ax2 = axes[0, 1]
        sharpes = comparison_df['sharpe'].values
        bars = ax2.bar(methods, sharpes, color=colors)
        ax2.set_ylabel('Sharpe Ratio', fontsize=12)
        ax2.set_title('Sharpe Ratio Comparison', fontsize=14)
        ax2.tick_params(axis='x', rotation=45)
        for bar, val in zip(bars, sharpes):
            ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                    f'{val:.2f}', ha='center', fontsize=10)
        ax2.grid(True, alpha=0.3, axis='y')
        
        # Plot 3: Diversification Ratio
        ax3 = axes[1, 0]
        div_ratios = comparison_df['diversification_ratio'].values
        bars = ax3.bar(methods, div_ratios, color=colors)
        ax3.set_ylabel('Diversification Ratio', fontsize=12)
        ax3.set_title('Diversification (higher = more diversified)', fontsize=14)
        ax3.tick_params(axis='x', rotation=45)
        ax3.grid(True, alpha=0.3, axis='y')
        
        # Plot 4: Effective N
        ax4 = axes[1, 1]
        eff_n = comparison_df['effective_n'].values
        bars = ax4.bar(methods, eff_n, color=colors)
        ax4.axhline(y=self.data.n_assets, color='red', linestyle='--',
                   label=f'Max ({self.data.n_assets})')
        ax4.set_ylabel('Effective N', fontsize=12)
        ax4.set_title('Effective Number of Assets', fontsize=14)
        ax4.tick_params(axis='x', rotation=45)
        ax4.legend()
        ax4.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Saved: {save_path}")
        plt.close()


# =============================================================================
# SECTION 9: MAIN EXECUTION
# =============================================================================

def run_personal_portfolio_ttn(
    equities: List[str] = ['AAPL', 'MSFT', 'GOOGL'],
    core_fund: str = 'VTI',
    gold_etf: str = 'GLD',
    silver_etf: str = 'SLV',
    bond_dim: int = 16,
    truncation_threshold: float = 0.01,
    temperatures: np.ndarray = None,
    max_commodity: float = 0.3,
    max_single_equity: float = 0.25,
    output_dir: str = '.',
    verbose: bool = True
) -> Dict[str, Any]:
    """
    Run complete TTN portfolio optimization for personal portfolio.
    
    Parameters:
    -----------
    equities : List[str]
        Individual equity tickers
    core_fund : str
        Diversified core fund ticker
    gold_etf, silver_etf : str
        Commodity ETF tickers
    bond_dim : int
        TTN bond dimension
    truncation_threshold : float
        RG truncation threshold
    temperatures : np.ndarray
        Temperature sweep values
    max_commodity : float
        Maximum commodity allocation
    max_single_equity : float
        Maximum single equity allocation
    output_dir : str
        Directory for output files
    verbose : bool
        Print progress
        
    Returns:
    --------
    results : Dict
        All results and diagnostics
    """
    if temperatures is None:
        temperatures = np.array([0.01, 0.1, 0.3, 0.6, 1.0])
    
    results = {}
    
    # =========================================================================
    # Step 1: Load and prepare data
    # =========================================================================
    if verbose:
        print("=" * 70)
        print("TTN Personal Portfolio Optimization")
        print("=" * 70)
        print(f"\nAssets:")
        print(f"  Equities: {equities}")
        print(f"  Core Fund: {core_fund}")
        print(f"  Commodities: {gold_etf}, {silver_etf}")
    
    data = PersonalPortfolioData(
        equities=equities,
        core_fund=core_fund,
        gold_etf=gold_etf,
        silver_etf=silver_etf
    )
    data.download_data()
    data.compute_statistics()
    results['data'] = data
    
    if verbose:
        print(f"\nAsset Statistics:")
        for i, ticker in enumerate(data.tickers):
            print(f"  {ticker}: Return={data.mean_returns[i]:.2%}, "
                  f"Vol={data.std_returns[i]:.2%}")
    
    # =========================================================================
    # Step 2: Build TTN topology
    # =========================================================================
    if verbose:
        print("\n" + "-" * 50)
        print("Building TTN Topology from Correlations")
        print("-" * 50)
    
    linkage_matrix, tree_root, node_info = build_ttn_topology(
        data.corr_matrix, method='ward'
    )
    results['linkage_matrix'] = linkage_matrix
    results['tree_root'] = tree_root
    
    if verbose:
        print(f"Tree structure: {len(node_info)} nodes "
              f"({data.n_assets} leaves, {len(node_info) - data.n_assets} internal)")
    
    # =========================================================================
    # Step 3: Initialize TTN Risk Network
    # =========================================================================
    if verbose:
        print("\n" + "-" * 50)
        print("Initializing TTN Risk Network")
        print("-" * 50)
    
    ttn = TTNRiskNetwork(
        n_assets=data.n_assets,
        tree_root=tree_root,
        cov_matrix=data.cov_matrix,
        corr_matrix=data.corr_matrix,
        mean_returns=data.mean_returns,
        bond_dim=bond_dim,
        truncation_threshold=truncation_threshold,
        device=str(device)
    )
    results['ttn'] = ttn
    
    if verbose:
        print(f"  Bond dimension: {bond_dim}")
        print(f"  Truncation threshold: {truncation_threshold}")
        print(f"  Trainable parameters: {sum(p.numel() for p in ttn.parameters())}")
    
    # =========================================================================
    # Step 4: Run RG Flow
    # =========================================================================
    if verbose:
        print("\n" + "-" * 50)
        print("Running RG Flow (Tensor Contraction + Truncation)")
        print("-" * 50)
    
    rg_results = ttn.run_rg_flow()
    results['rg_results'] = rg_results
    
    if verbose:
        print(f"  RG steps: {len(rg_results['truncation_history'])}")
        total_truncation = sum(h['truncation_error'] 
                              for h in rg_results['truncation_history'])
        print(f"  Total truncation error: {total_truncation:.4f}")
        print(f"  Leaf importance (from RG flow):")
        for i, ticker in enumerate(data.tickers):
            print(f"    {ticker}: {rg_results['leaf_importance'][i]:.4f}")
    
    # =========================================================================
    # Step 5: Extract Weights via TTN (NOT Markowitz!)
    # =========================================================================
    if verbose:
        print("\n" + "-" * 50)
        print("Extracting Weights via TTN Contractions")
        print("-" * 50)
        print("(This is NOT Markowitz - weights come from tensor importance flow)")
    
    weight_extractor = TTNWeightExtractor(
        ttn=ttn,
        temperature=0.5,
        return_weight=1.0
    )
    
    # Temperature sweep
    all_weights = weight_extractor.extract_weights_temperature_sweep(
        temperatures=temperatures,
        apply_caps=True,
        max_commodity=max_commodity,
        max_single_equity=max_single_equity
    )
    results['all_weights'] = all_weights
    results['temperatures'] = temperatures
    
    # Primary weights at medium temperature
    mid_idx = len(temperatures) // 2
    primary_weights = all_weights[mid_idx]
    results['primary_weights'] = primary_weights
    
    if verbose:
        print(f"\nTTN Weights (T={temperatures[mid_idx]:.2f}):")
        for i, ticker in enumerate(data.tickers):
            print(f"  {ticker}: {primary_weights[i]:.4f}")
    
    # =========================================================================
    # Step 6: Performance Comparison
    # =========================================================================
    if verbose:
        print("\n" + "-" * 50)
        print("Performance Comparison (TTN vs Baselines)")
        print("-" * 50)
    
    analyzer = PerformanceAnalyzer(data)
    comparison = analyzer.compare_all(primary_weights, linkage_matrix)
    results['comparison'] = comparison
    
    if verbose:
        print(comparison[['return', 'volatility', 'sharpe']].round(4))
    
    # =========================================================================
    # Step 7: Generate Diagnostics
    # =========================================================================
    if verbose:
        print("\n" + "-" * 50)
        print("Generating Diagnostic Plots")
        print("-" * 50)
    
    diagnostics = TTNDiagnostics(ttn, data, output_dir)
    
    diagnostics.plot_correlation_heatmap(
        save_path=f"{output_dir}/personal_portfolio_correlation.png"
    )
    
    diagnostics.plot_tree_structure(
        linkage_matrix,
        save_path=f"{output_dir}/personal_portfolio_ttn_tree.png"
    )
    
    diagnostics.plot_risk_flow(
        rg_results,
        save_path=f"{output_dir}/personal_portfolio_risk_flow.png"
    )
    
    diagnostics.plot_singular_value_spectrum(
        rg_results,
        save_path=f"{output_dir}/personal_portfolio_singular_values.png"
    )
    
    equal_weights = analyzer.equal_weight()
    diagnostics.plot_weight_comparison(
        primary_weights,
        equal_weights,
        temperatures=temperatures,
        all_ttn_weights=all_weights,
        save_path=f"{output_dir}/personal_portfolio_weights.png"
    )
    
    analyzer.plot_comparison(
        comparison,
        save_path=f"{output_dir}/personal_portfolio_comparison.png"
    )
    
    # =========================================================================
    # Step 8: Summary
    # =========================================================================
    if verbose:
        print("\n" + "=" * 70)
        print("SUMMARY")
        print("=" * 70)
        
        print("\nFinal TTN Portfolio:")
        for i, ticker in enumerate(data.tickers):
            asset_class = data.asset_classes[ticker]
            print(f"  {ticker} ({asset_class}): {primary_weights[i]*100:.1f}%")
        
        ttn_stats = analyzer.compute_portfolio_stats(primary_weights)
        eq_stats = analyzer.compute_portfolio_stats(equal_weights)
        
        print(f"\nTTN Performance vs Equal Weight:")
        print(f"  Return:     TTN={ttn_stats['return']*100:.2f}%, "
              f"EW={eq_stats['return']*100:.2f}%")
        print(f"  Volatility: TTN={ttn_stats['volatility']*100:.2f}%, "
              f"EW={eq_stats['volatility']*100:.2f}%")
        print(f"  Sharpe:     TTN={ttn_stats['sharpe']:.2f}, "
              f"EW={eq_stats['sharpe']:.2f}")
        
        print("\nOutput files generated:")
        print(f"  - {output_dir}/personal_portfolio_correlation.png")
        print(f"  - {output_dir}/personal_portfolio_ttn_tree.png")
        print(f"  - {output_dir}/personal_portfolio_risk_flow.png")
        print(f"  - {output_dir}/personal_portfolio_singular_values.png")
        print(f"  - {output_dir}/personal_portfolio_weights.png")
        print(f"  - {output_dir}/personal_portfolio_comparison.png")
    
    return results


# =============================================================================
# DOCUMENTATION: DIFFERENCES FROM GLOBAL MARKETS TTN
# =============================================================================

"""
DOCUMENTATION: Personal Portfolio TTN vs Global Markets TTN
============================================================

WHAT REMAINS IDENTICAL:
-----------------------
1. Correlation → Distance transformation: d = sqrt(0.5 * (1 - ρ))
2. Ward hierarchical clustering for tree topology
3. TTN node structure (leaf tensors, internal tensors)
4. Truncation via SVD with variance-based thresholding
5. Variational free energy: F = <H> - T*S
6. XY spin Hamiltonian: H = -Σ J_ij cos(θ_i - θ_j) - Σ h_i cos(θ_i)
7. Angle → Weight mapping via softmax on cos(θ)

WHAT DIFFERS (for personal portfolio):
--------------------------------------
1. SCALE: Smaller asset universe (5-10 assets vs 30-500)
   - Implication: Fewer RG steps, less truncation
   - Each asset has more relative importance

2. ASSET CLASS STRUCTURE: Explicit handling of:
   - Individual equities
   - Core fund (index-like)
   - Commodities (gold, silver)
   - Asset class caps (max 30% commodities, etc.)

3. RISK TENSOR INTERPRETATION: More explicit financial semantics
   - Each leaf tensor encodes individual asset risk
   - Truncation discards idiosyncratic noise
   - Retained modes = systematic factors

4. WEIGHT EXTRACTION: Additional constraints
   - Long-only enforced
   - Asset class caps
   - Single-asset caps

FINANCIAL INTERPRETATION OF TTN LAYERS:
---------------------------------------
Layer 0 (Leaves):
    Individual asset risk tensors
    Encode: Variance, correlations, expected return
    
Layer 1 (First merges):
    Highly correlated pairs merge
    Example: Tech stocks cluster together
    Truncation: Removes stock-specific noise
    
Layer 2+ (Higher merges):
    Broader asset classes merge
    Example: All equities vs commodities
    Truncation: Removes sector-specific factors
    
Root:
    Global market risk state
    Captures only systematic (market) risk
    
TRUNCATION = REGULARIZATION:
---------------------------
In traditional optimization, regularization (ridge, LASSO) prevents
overfitting to noisy covariance estimates.

In TTN, truncation serves the same purpose:
- Keeps top k singular values
- Discards small eigenvalues (noise)
- Effectively regularizes the risk model

The threshold parameter controls the regularization strength:
- Small threshold: Keep more modes, more "detailed" but noisier
- Large threshold: Keep fewer modes, more "coarse" but robust
"""


# =============================================================================
# ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    # Example personal portfolio
    results = run_personal_portfolio_ttn(
        equities=['AAPL', 'MSFT', 'GOOGL', 'AMZN'],  # Individual stocks
        core_fund='VTI',                             # Total market index
        gold_etf='GLD',                              # Gold
        silver_etf='SLV',                            # Silver
        bond_dim=16,
        truncation_threshold=0.01,
        temperatures=np.array([0.01, 0.1, 0.3, 0.6, 1.0]),
        max_commodity=0.30,
        max_single_equity=0.25,
        output_dir='.',
        verbose=True
    )
