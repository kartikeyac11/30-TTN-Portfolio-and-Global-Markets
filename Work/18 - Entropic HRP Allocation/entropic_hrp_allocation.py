# =============================================================================
# Hierarchical Entropic Optimal Flow Portfolio Allocation
# Based on: Free-energy functional F[p] = Sum p_n rho_n + T Sum p_n log(p_n)
# Equilibrium: p_n* proportional to exp(-rho_n / T)
# GPU-Accelerated Version using PyTorch
# =============================================================================

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.cluster.hierarchy import linkage, dendrogram, to_tree, leaves_list
from scipy.spatial.distance import squareform
from scipy.optimize import minimize, minimize_scalar
from typing import Dict, List, Tuple, Optional
import time

# PyTorch for GPU acceleration
import torch

# -----------------------------------------------------------------------------
# GPU Setup
# -----------------------------------------------------------------------------

def setup_device():
    """Setup compute device (GPU if available, else CPU)."""
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"  GPU detected: {torch.cuda.get_device_name(0)}")
        print(f"  CUDA version: {torch.version.cuda}")
        print(f"  GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    else:
        device = torch.device("cpu")
        print("  No GPU detected, using CPU")
    return device

DEVICE = None  # Will be set in main()

def to_torch(arr: np.ndarray, device=None) -> torch.Tensor:
    """Convert numpy array to torch tensor on device."""
    if device is None:
        device = DEVICE if DEVICE is not None else torch.device("cpu")
    return torch.tensor(arr, dtype=torch.float64, device=device)

def to_numpy(tensor: torch.Tensor) -> np.ndarray:
    """Convert torch tensor to numpy array."""
    return tensor.detach().cpu().numpy()

# -----------------------------------------------------------------------------
# 1. Data Loading and Preprocessing (GPU-accelerated)
# -----------------------------------------------------------------------------

def load_sp500_prices(filepath: str) -> np.ndarray:
    """Load weekly S&P500 prices from text file."""
    print("Loading price data...")
    prices = np.loadtxt(filepath)
    print(f"  Loaded price matrix: {prices.shape[0]} weeks x {prices.shape[1]} assets")
    return prices

def compute_returns_gpu(prices: np.ndarray, log_returns: bool = True) -> np.ndarray:
    """Compute weekly returns from prices using GPU."""
    prices_t = to_torch(prices)
    
    if log_returns:
        log_prices = torch.log(prices_t)
        returns_t = log_prices[1:] - log_prices[:-1]
    else:
        returns_t = (prices_t[1:] - prices_t[:-1]) / prices_t[:-1]
    
    # Handle any NaN/Inf values
    returns_t = torch.nan_to_num(returns_t, nan=0.0, posinf=0.0, neginf=0.0)
    
    returns = to_numpy(returns_t)
    print(f"  Computed returns (GPU): {returns.shape[0]} periods x {returns.shape[1]} assets")
    return returns

def compute_returns(prices: np.ndarray, log_returns: bool = True) -> np.ndarray:
    """Compute weekly returns from prices."""
    if DEVICE is not None and DEVICE.type == 'cuda':
        return compute_returns_gpu(prices, log_returns)
    
    if log_returns:
        returns = np.diff(np.log(prices), axis=0)
    else:
        returns = np.diff(prices, axis=0) / prices[:-1]
    
    # Handle any NaN/Inf values
    returns = np.nan_to_num(returns, nan=0.0, posinf=0.0, neginf=0.0)
    print(f"  Computed returns: {returns.shape[0]} periods x {returns.shape[1]} assets")
    return returns

def filter_assets(returns: np.ndarray, min_variance: float = 1e-10) -> Tuple[np.ndarray, np.ndarray]:
    """Filter out assets with near-zero variance."""
    variances = np.var(returns, axis=0)
    valid_mask = variances > min_variance
    filtered_returns = returns[:, valid_mask]
    valid_indices = np.where(valid_mask)[0]
    print(f"  Filtered to {filtered_returns.shape[1]} assets (removed {np.sum(~valid_mask)} low-variance)")
    return filtered_returns, valid_indices

# -----------------------------------------------------------------------------
# 2. Correlation and Distance Metrics (GPU-accelerated)
# -----------------------------------------------------------------------------

def compute_covariance_matrix_gpu(returns: np.ndarray) -> np.ndarray:
    """Compute covariance matrix using GPU."""
    returns_t = to_torch(returns)
    
    # Center the data
    mean_returns = returns_t.mean(dim=0, keepdim=True)
    centered = returns_t - mean_returns
    
    # Compute covariance: (X^T @ X) / (n-1)
    n = returns_t.shape[0]
    cov_t = (centered.T @ centered) / (n - 1)
    
    return to_numpy(cov_t)

def compute_correlation_matrix_gpu(returns: np.ndarray) -> np.ndarray:
    """Compute correlation matrix using GPU."""
    returns_t = to_torch(returns)
    
    # Center the data
    mean_returns = returns_t.mean(dim=0, keepdim=True)
    centered = returns_t - mean_returns
    
    # Compute covariance
    n = returns_t.shape[0]
    cov_t = (centered.T @ centered) / (n - 1)
    
    # Compute standard deviations
    std_t = torch.sqrt(torch.diag(cov_t))
    
    # Compute correlation: cov / (std_i * std_j)
    outer_std = torch.outer(std_t, std_t)
    corr_t = cov_t / (outer_std + 1e-10)
    
    # Ensure numerical stability
    corr_t = torch.clamp(corr_t, -1, 1)
    corr_t.fill_diagonal_(1.0)
    
    return to_numpy(corr_t)

def compute_correlation_matrix(returns: np.ndarray) -> np.ndarray:
    """Compute correlation matrix from returns."""
    if DEVICE is not None and DEVICE.type == 'cuda':
        return compute_correlation_matrix_gpu(returns)
    
    corr = np.corrcoef(returns.T)
    # Ensure numerical stability
    corr = np.clip(corr, -1, 1)
    np.fill_diagonal(corr, 1.0)
    return corr

def compute_covariance_matrix(returns: np.ndarray) -> np.ndarray:
    """Compute covariance matrix from returns."""
    if DEVICE is not None and DEVICE.type == 'cuda':
        return compute_covariance_matrix_gpu(returns)
    return np.cov(returns.T)

def correlation_to_distance_gpu(corr: np.ndarray) -> np.ndarray:
    """Convert correlation to distance metric using GPU."""
    corr_t = to_torch(corr)
    corr_t = torch.clamp(corr_t, -1, 1)
    distance_t = torch.sqrt(2 * (1 - corr_t))
    distance_t.fill_diagonal_(0)
    return to_numpy(distance_t)

def correlation_to_distance(corr: np.ndarray) -> np.ndarray:
    """
    Convert correlation to distance metric.
    Using d = sqrt(2(1 - corr)) which is a proper metric.
    """
    if DEVICE is not None and DEVICE.type == 'cuda':
        return correlation_to_distance_gpu(corr)
    
    # Ensure correlation is in valid range
    corr = np.clip(corr, -1, 1)
    distance = np.sqrt(2 * (1 - corr))
    # Ensure diagonal is zero
    np.fill_diagonal(distance, 0)
    return distance

# -----------------------------------------------------------------------------
# 3. Hierarchical Clustering (HRP Dendrogram)
# -----------------------------------------------------------------------------

def build_hierarchical_tree(distance_matrix: np.ndarray, method: str = 'ward') -> np.ndarray:
    """
    Perform hierarchical clustering and return linkage matrix.
    """
    condensed = squareform(distance_matrix, checks=False)
    linkage_matrix = linkage(condensed, method=method)
    return linkage_matrix

def get_cluster_ordering(linkage_matrix: np.ndarray) -> np.ndarray:
    """Get quasi-diagonal ordering of assets from dendrogram."""
    return leaves_list(linkage_matrix)

# -----------------------------------------------------------------------------
# 4. Tree Structure and Risk Assignment
# -----------------------------------------------------------------------------

class TreeNode:
    """Node in the hierarchical tree."""
    def __init__(self, node_id: int, is_leaf: bool = False):
        self.node_id = node_id
        self.is_leaf = is_leaf
        self.left: Optional['TreeNode'] = None
        self.right: Optional['TreeNode'] = None
        self.parent: Optional['TreeNode'] = None
        self.leaf_indices: List[int] = []  # Indices of leaf assets in this subtree
        self.effective_risk: float = 0.0
        self.expected_return: float = 0.0  # Expected return for this subtree
        self.weight: float = 0.0
        
def build_tree_from_linkage(linkage_matrix: np.ndarray, n_leaves: int) -> TreeNode:
    """
    Build tree structure from scipy linkage matrix.
    """
    nodes: Dict[int, TreeNode] = {}
    
    # Create leaf nodes
    for i in range(n_leaves):
        node = TreeNode(i, is_leaf=True)
        node.leaf_indices = [i]
        nodes[i] = node
    
    # Create internal nodes from linkage matrix
    for i, (left_id, right_id, dist, count) in enumerate(linkage_matrix):
        internal_id = n_leaves + i
        node = TreeNode(internal_id, is_leaf=False)
        
        left_child = nodes[int(left_id)]
        right_child = nodes[int(right_id)]
        
        node.left = left_child
        node.right = right_child
        left_child.parent = node
        right_child.parent = node
        
        node.leaf_indices = left_child.leaf_indices + right_child.leaf_indices
        nodes[internal_id] = node
    
    # Return root (last created node)
    root_id = n_leaves + len(linkage_matrix) - 1
    return nodes[root_id]

def compute_subtree_covariance(node: TreeNode, cov_matrix: np.ndarray) -> np.ndarray:
    """Extract covariance sub-matrix for assets in this subtree."""
    idx = node.leaf_indices
    return cov_matrix[np.ix_(idx, idx)]

def compute_effective_risk(node: TreeNode, cov_matrix: np.ndarray, 
                           risk_type: str = 'variance') -> float:
    """
    Compute effective risk for a node.
    
    For leaf nodes: individual asset variance
    For internal nodes: variance of equally-weighted portfolio of subtree
    
    This represents the "residual uncertainty" after accounting for correlations.
    """
    if node.is_leaf:
        idx = node.leaf_indices[0]
        return cov_matrix[idx, idx]
    
    sub_cov = compute_subtree_covariance(node, cov_matrix)
    n = len(node.leaf_indices)
    
    if risk_type == 'variance':
        # Variance of equally-weighted portfolio
        weights = np.ones(n) / n
        portfolio_var = weights @ sub_cov @ weights
        return portfolio_var
    elif risk_type == 'total_variance':
        # Sum of variances (ignoring correlations)
        return np.trace(sub_cov) / n
    elif risk_type == 'avg_correlation':
        # Average pairwise correlation as risk proxy
        std = np.sqrt(np.diag(sub_cov))
        corr = sub_cov / np.outer(std, std + 1e-10)
        np.fill_diagonal(corr, 0)
        return np.mean(np.abs(corr))
    else:
        raise ValueError(f"Unknown risk_type: {risk_type}")

def assign_risks_recursive(node: TreeNode, cov_matrix: np.ndarray, 
                           risk_type: str = 'variance'):
    """Recursively assign effective risks to all nodes."""
    if node.is_leaf:
        node.effective_risk = compute_effective_risk(node, cov_matrix, risk_type)
        return
    
    # First assign risks to children
    assign_risks_recursive(node.left, cov_matrix, risk_type)
    assign_risks_recursive(node.right, cov_matrix, risk_type)
    
    # Then compute this node's risk
    node.effective_risk = compute_effective_risk(node, cov_matrix, risk_type)

def compute_subtree_return(node: TreeNode, mean_returns: np.ndarray) -> float:
    """
    Compute expected return for a node's subtree.
    Uses equally-weighted portfolio of assets in subtree.
    """
    idx = node.leaf_indices
    return np.mean(mean_returns[idx])

def assign_returns_recursive(node: TreeNode, mean_returns: np.ndarray):
    """Recursively assign expected returns to all nodes."""
    if node.is_leaf:
        node.expected_return = mean_returns[node.leaf_indices[0]]
        return
    
    # First assign returns to children
    assign_returns_recursive(node.left, mean_returns)
    assign_returns_recursive(node.right, mean_returns)
    
    # Compute this node's expected return (average of subtree)
    node.expected_return = compute_subtree_return(node, mean_returns)

# -----------------------------------------------------------------------------
# 5. Entropic Optimal Flow Allocation (with Return Term)
# -----------------------------------------------------------------------------

def gibbs_probability(risks: np.ndarray, temperature: float, 
                      returns: np.ndarray = None, lambda_ret: float = 0.0) -> np.ndarray:
    """
    Compute Gibbs distribution: p_n ∝ exp((λμ_n - ρ_n) / T)
    
    This is the equilibrium of the free-energy functional:
    F[p] = Σ p_n ρ_n - λ Σ p_n μ_n + T Σ p_n log(p_n)
    
    Args:
        risks: Array of effective risks (variances)
        temperature: Temperature parameter T
        returns: Array of expected returns μ_n (optional)
        lambda_ret: Return preference parameter λ (higher = more return-seeking)
    """
    # Compute effective "energy": -ρ + λμ (negative because we want low risk, high return)
    if returns is not None and lambda_ret > 0:
        # Higher return = lower effective energy = higher probability
        effective_energy = risks - lambda_ret * returns
    else:
        effective_energy = risks
    
    # Use log-sum-exp trick for numerical stability
    log_weights = -effective_energy / temperature
    log_weights -= np.max(log_weights)  # Subtract max for stability
    weights = np.exp(log_weights)
    return weights / np.sum(weights)

def entropic_allocation_recursive(node: TreeNode, parent_weight: float, 
                                   temperature: float, lambda_ret: float = 0.0):
    """
    Downward probability propagation through the tree.
    
    At each internal node, distribute parent probability to children
    according to Gibbs rule based on effective risks and expected returns.
    
    Free energy: F[p] = Σ p_n ρ_n - λ Σ p_n μ_n + T Σ p_n log(p_n)
    Equilibrium: p_n* ∝ exp((λμ_n - ρ_n) / T)
    """
    if node.is_leaf:
        node.weight = parent_weight
        return
    
    # Get children risks and returns
    left_risk = node.left.effective_risk
    right_risk = node.right.effective_risk
    left_return = node.left.expected_return
    right_return = node.right.expected_return
    
    # Compute Gibbs weights for children (with return term)
    risks = np.array([left_risk, right_risk])
    returns = np.array([left_return, right_return])
    child_probs = gibbs_probability(risks, temperature, returns, lambda_ret)
    
    # Propagate down
    entropic_allocation_recursive(node.left, parent_weight * child_probs[0], temperature, lambda_ret)
    entropic_allocation_recursive(node.right, parent_weight * child_probs[1], temperature, lambda_ret)

def compute_entropic_allocation(root: TreeNode, temperature: float, 
                                 lambda_ret: float = 0.0) -> np.ndarray:
    """
    Compute final allocation using entropic optimal flow.
    
    Free energy: F[p] = Σ p_n ρ_n - λ Σ p_n μ_n + T Σ p_n log(p_n)
    
    Args:
        root: Root node of the hierarchical tree
        temperature: Temperature parameter T (controls entropy regularization)
        lambda_ret: Return preference parameter λ (higher = more return-seeking)
    
    Returns array of weights for each leaf asset.
    """
    # Start from root with weight 1.0
    entropic_allocation_recursive(root, 1.0, temperature, lambda_ret)
    
    # Collect leaf weights
    n_leaves = len(root.leaf_indices)
    weights = np.zeros(n_leaves)
    
    def collect_weights(node: TreeNode):
        if node.is_leaf:
            weights[node.leaf_indices[0]] = node.weight
        else:
            collect_weights(node.left)
            collect_weights(node.right)
    
    collect_weights(root)
    return weights

def compute_free_energy(weights: np.ndarray, risks: np.ndarray, 
                        temperature: float, returns: np.ndarray = None,
                        lambda_ret: float = 0.0) -> float:
    """
    Compute the free-energy functional:
    F[p] = Σ p_n ρ_n - λ Σ p_n μ_n + T Σ p_n log(p_n)
    
    Args:
        weights: Portfolio weights
        risks: Asset variances (ρ_n)
        temperature: Temperature parameter T
        returns: Expected returns (μ_n)
        lambda_ret: Return preference parameter λ
    """
    # Filter out zero weights to avoid log(0)
    mask = weights > 1e-15
    w = weights[mask]
    r = risks[mask]
    
    # Risk term: Σ p_n ρ_n
    risk_term = np.sum(w * r)
    
    # Return term: -λ Σ p_n μ_n
    if returns is not None and lambda_ret > 0:
        mu = returns[mask]
        return_term = -lambda_ret * np.sum(w * mu)
    else:
        return_term = 0.0
    
    # Entropy term: T Σ p_n log(p_n)
    entropy_term = temperature * np.sum(w * np.log(w))
    
    return risk_term + return_term + entropy_term

# -----------------------------------------------------------------------------
# 6. Standard HRP for Comparison
# -----------------------------------------------------------------------------

def standard_hrp_allocation(linkage_matrix: np.ndarray, cov_matrix: np.ndarray) -> np.ndarray:
    """
    Standard Hierarchical Risk Parity allocation.
    Uses inverse variance weighting at each bifurcation.
    """
    n = cov_matrix.shape[0]
    weights = np.ones(n)
    cluster_items = {i: [i] for i in range(n)}
    
    # Process linkage matrix from bottom to top
    for i in range(len(linkage_matrix)):
        left_id = int(linkage_matrix[i, 0])
        right_id = int(linkage_matrix[i, 1])
        new_id = n + i
        
        left_items = cluster_items[left_id]
        right_items = cluster_items[right_id]
        
        # Compute cluster variances
        def cluster_variance(items):
            sub_cov = cov_matrix[np.ix_(items, items)]
            w = np.ones(len(items)) / len(items)
            return w @ sub_cov @ w
        
        left_var = cluster_variance(left_items)
        right_var = cluster_variance(right_items)
        
        # Inverse variance weighting
        total_inv_var = 1/left_var + 1/right_var
        alpha = (1/left_var) / total_inv_var  # Weight for left cluster
        
        # Update weights
        for item in left_items:
            weights[item] *= alpha
        for item in right_items:
            weights[item] *= (1 - alpha)
        
        cluster_items[new_id] = left_items + right_items
    
    return weights / np.sum(weights)

# -----------------------------------------------------------------------------
# 7. Markowitz Efficient Frontier
# -----------------------------------------------------------------------------

def minimum_variance_portfolio_gpu(cov_matrix: np.ndarray, 
                                    allow_short: bool = False,
                                    max_iter: int = 2000,
                                    lr: float = 0.01,
                                    tol: float = 1e-8) -> np.ndarray:
    """
    Compute minimum variance portfolio using GPU-accelerated optimization.
    Uses projected gradient descent with softmax reparameterization for long-only.
    """
    n = cov_matrix.shape[0]
    cov_t = to_torch(cov_matrix)
    
    if allow_short:
        # For short-allowed, use direct optimization with penalty
        w = torch.zeros(n, device=DEVICE, dtype=torch.float64, requires_grad=True)
        optimizer = torch.optim.Adam([w], lr=lr)
        
        for i in range(max_iter):
            optimizer.zero_grad()
            weights = w / (w.sum() + 1e-10)  # Normalize
            variance = weights @ cov_t @ weights
            # Add penalty for constraint violation
            constraint_penalty = 1000 * (weights.sum() - 1)**2
            loss = variance + constraint_penalty
            loss.backward()
            optimizer.step()
            
            if i > 100 and loss.item() < tol:
                break
    else:
        # For long-only, use softmax reparameterization (automatically satisfies constraints)
        logits = torch.zeros(n, device=DEVICE, dtype=torch.float64, requires_grad=True)
        optimizer = torch.optim.Adam([logits], lr=lr)
        
        prev_loss = float('inf')
        for i in range(max_iter):
            optimizer.zero_grad()
            weights = torch.softmax(logits, dim=0)
            variance = weights @ cov_t @ weights
            variance.backward()
            optimizer.step()
            
            # Check convergence
            if i > 100 and abs(prev_loss - variance.item()) < tol:
                break
            prev_loss = variance.item()
        
        weights = torch.softmax(logits, dim=0)
    
    return to_numpy(weights.detach())

def minimum_variance_portfolio(cov_matrix: np.ndarray, 
                                allow_short: bool = False) -> np.ndarray:
    """
    Compute the global minimum variance portfolio.
    """
    if DEVICE is not None and DEVICE.type == 'cuda':
        return minimum_variance_portfolio_gpu(cov_matrix, allow_short)
    
    n = cov_matrix.shape[0]
    
    def portfolio_variance(w):
        return w @ cov_matrix @ w
    
    def portfolio_variance_grad(w):
        return 2 * cov_matrix @ w
    
    # Constraints: weights sum to 1
    constraints = [{'type': 'eq', 'fun': lambda w: np.sum(w) - 1}]
    
    # Bounds: no short selling unless allowed
    if allow_short:
        bounds = tuple((-1, 1) for _ in range(n))
    else:
        bounds = tuple((0, 1) for _ in range(n))
    
    # Initial guess: equal weights
    w0 = np.ones(n) / n
    
    result = minimize(portfolio_variance, w0, method='SLSQP',
                      jac=portfolio_variance_grad,
                      bounds=bounds, constraints=constraints,
                      options={'ftol': 1e-10, 'maxiter': 500})
    
    return result.x

def maximum_sharpe_portfolio_gpu(mean_returns: np.ndarray, cov_matrix: np.ndarray,
                                  risk_free_rate: float = 0.0,
                                  allow_short: bool = False,
                                  max_iter: int = 3000,
                                  lr: float = 0.01) -> np.ndarray:
    """
    Compute maximum Sharpe portfolio using GPU-accelerated optimization.
    """
    n = cov_matrix.shape[0]
    mu_t = to_torch(mean_returns)
    cov_t = to_torch(cov_matrix)
    rf = risk_free_rate
    
    # Use softmax reparameterization for long-only
    logits = torch.zeros(n, device=DEVICE, dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.Adam([logits], lr=lr)
    
    best_sharpe = -float('inf')
    best_weights = None
    
    for i in range(max_iter):
        optimizer.zero_grad()
        weights = torch.softmax(logits, dim=0)
        
        port_return = weights @ mu_t
        port_var = weights @ cov_t @ weights
        port_vol = torch.sqrt(port_var + 1e-10)
        
        # Negative Sharpe (we minimize)
        sharpe = (port_return - rf) / port_vol
        neg_sharpe = -sharpe
        
        neg_sharpe.backward()
        optimizer.step()
        
        # Track best
        if sharpe.item() > best_sharpe:
            best_sharpe = sharpe.item()
            best_weights = weights.detach().clone()
    
    return to_numpy(best_weights)

def maximum_sharpe_portfolio(mean_returns: np.ndarray, cov_matrix: np.ndarray,
                              risk_free_rate: float = 0.0,
                              allow_short: bool = False) -> np.ndarray:
    """
    Compute the maximum Sharpe ratio (tangency) portfolio.
    Uses the reformulated problem for better numerical stability.
    """
    if DEVICE is not None and DEVICE.type == 'cuda':
        return maximum_sharpe_portfolio_gpu(mean_returns, cov_matrix, risk_free_rate, allow_short)
    
    n = cov_matrix.shape[0]
    excess_returns = mean_returns - risk_free_rate
    
    # Reformulate: maximize (w'mu - rf) / sqrt(w'Cov w)
    # Equivalent to minimizing w'Cov w subject to w'(mu-rf) = 1, then normalize
    
    def portfolio_variance(w):
        return w @ cov_matrix @ w
    
    def portfolio_variance_grad(w):
        return 2 * cov_matrix @ w
    
    # First solve unconstrained tangency problem
    constraints = [
        {'type': 'eq', 'fun': lambda w: w @ excess_returns - 1}  # w'(mu-rf) = 1
    ]
    
    if allow_short:
        bounds = tuple((-10, 10) for _ in range(n))
    else:
        bounds = tuple((0, 10) for _ in range(n))
    
    # Start with inverse-variance weighted guess
    inv_var = 1 / np.diag(cov_matrix)
    w0 = inv_var / (inv_var @ excess_returns + 1e-10)
    
    result = minimize(portfolio_variance, w0, method='SLSQP',
                      jac=portfolio_variance_grad,
                      bounds=bounds, constraints=constraints,
                      options={'ftol': 1e-10, 'maxiter': 500})
    
    # Normalize weights to sum to 1
    weights = result.x / np.sum(result.x)
    
    # If normalization fails, fall back to direct optimization
    if np.any(np.isnan(weights)) or np.sum(weights) < 0.99:
        def neg_sharpe(w):
            port_return = w @ mean_returns
            port_vol = np.sqrt(w @ cov_matrix @ w)
            if port_vol < 1e-10:
                return 1e10
            return -(port_return - risk_free_rate) / port_vol
        
        constraints = [{'type': 'eq', 'fun': lambda w: np.sum(w) - 1}]
        bounds = tuple((0, 1) for _ in range(n))
        w0 = np.ones(n) / n
        
        result = minimize(neg_sharpe, w0, method='SLSQP',
                          bounds=bounds, constraints=constraints,
                          options={'ftol': 1e-10, 'maxiter': 500})
        weights = result.x
    
    return weights

def target_return_portfolio(mean_returns: np.ndarray, cov_matrix: np.ndarray,
                            target_return: float,
                            allow_short: bool = False) -> np.ndarray:
    """
    Compute minimum variance portfolio for a given target return.
    """
    n = cov_matrix.shape[0]
    
    def portfolio_variance(w):
        return w @ cov_matrix @ w
    
    constraints = [
        {'type': 'eq', 'fun': lambda w: np.sum(w) - 1},
        {'type': 'eq', 'fun': lambda w: w @ mean_returns - target_return}
    ]
    
    if allow_short:
        bounds = tuple((-1, 1) for _ in range(n))
    else:
        bounds = tuple((0, 1) for _ in range(n))
    
    w0 = np.ones(n) / n
    
    result = minimize(portfolio_variance, w0, method='SLSQP',
                      bounds=bounds, constraints=constraints,
                      options={'ftol': 1e-12, 'maxiter': 1000})
    
    if result.success:
        return result.x
    else:
        return None

def target_return_portfolio_gpu(mean_returns: np.ndarray, cov_matrix: np.ndarray,
                                 target_return: float, max_iter: int = 1000,
                                 lr: float = 0.02) -> np.ndarray:
    """
    Compute minimum variance portfolio for target return using GPU.
    """
    n = len(mean_returns)
    mu_t = to_torch(mean_returns)
    cov_t = to_torch(cov_matrix)
    target = target_return
    
    # Softmax reparameterization
    logits = torch.zeros(n, device=DEVICE, dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.Adam([logits], lr=lr)
    
    for i in range(max_iter):
        optimizer.zero_grad()
        weights = torch.softmax(logits, dim=0)
        
        # Objective: minimize variance
        variance = weights @ cov_t @ weights
        
        # Penalty for return constraint
        port_return = weights @ mu_t
        return_penalty = 100 * (port_return - target)**2
        
        loss = variance + return_penalty
        loss.backward()
        optimizer.step()
    
    weights = torch.softmax(logits, dim=0)
    return to_numpy(weights.detach())

def compute_efficient_frontier_gpu(mean_returns: np.ndarray, cov_matrix: np.ndarray,
                                    n_points: int = 25) -> Tuple[np.ndarray, np.ndarray, List]:
    """
    Compute efficient frontier using GPU-accelerated batch optimization.
    """
    print("  Computing efficient frontier (GPU)...")
    n = len(mean_returns)
    
    # Min variance portfolio
    min_var_weights = minimum_variance_portfolio_gpu(cov_matrix, allow_short=False)
    min_var_return = min_var_weights @ mean_returns
    min_var_vol = np.sqrt(min_var_weights @ cov_matrix @ min_var_weights)
    
    max_return = np.max(mean_returns) * 0.95
    
    target_returns = np.linspace(min_var_return, max_return, n_points)
    
    frontier_returns = [min_var_return]
    frontier_vols = [min_var_vol]
    weights_list = [min_var_weights]
    
    # Batch compute frontier points on GPU
    for i, target in enumerate(target_returns[1:]):
        if i % 5 == 0:
            print(f"    Frontier point {i+1}/{n_points-1} (GPU)...")
        
        weights = target_return_portfolio_gpu(mean_returns, cov_matrix, target)
        port_return = weights @ mean_returns
        port_vol = np.sqrt(weights @ cov_matrix @ weights)
        
        frontier_returns.append(port_return)
        frontier_vols.append(port_vol)
        weights_list.append(weights)
    
    return np.array(frontier_returns), np.array(frontier_vols), weights_list

def compute_efficient_frontier(mean_returns: np.ndarray, cov_matrix: np.ndarray,
                               n_points: int = 25,
                               allow_short: bool = False) -> Tuple[np.ndarray, np.ndarray, List]:
    """
    Compute the efficient frontier using analytical solution where possible.
    
    Returns:
        returns: Array of portfolio returns along the frontier
        volatilities: Array of portfolio volatilities along the frontier
        weights_list: List of weight arrays for each frontier portfolio
    """
    if DEVICE is not None and DEVICE.type == 'cuda':
        return compute_efficient_frontier_gpu(mean_returns, cov_matrix, n_points)
    
    print("  Computing efficient frontier...")
    n = len(mean_returns)
    
    # For long-only constraints, we need numerical optimization
    # Use a faster approach: parametric optimization
    
    # Find minimum variance portfolio first
    min_var_weights = minimum_variance_portfolio(cov_matrix, allow_short)
    min_var_return = min_var_weights @ mean_returns
    min_var_vol = np.sqrt(min_var_weights @ cov_matrix @ min_var_weights)
    
    # Find maximum return achievable (best single asset for long-only)
    if allow_short:
        max_return = np.max(mean_returns) * 1.2
    else:
        max_return = np.max(mean_returns) * 0.95  # Slightly below to ensure feasibility
    
    # Generate target returns (fewer points for speed)
    target_returns = np.linspace(min_var_return, max_return, n_points)
    
    frontier_returns = [min_var_return]
    frontier_vols = [min_var_vol]
    weights_list = [min_var_weights]
    
    # Use warm starting - each optimization starts from previous solution
    prev_weights = min_var_weights.copy()
    
    for i, target in enumerate(target_returns[1:]):
        if i % 5 == 0:
            print(f"    Frontier point {i+1}/{n_points-1}...")
        
        weights = target_return_portfolio_fast(mean_returns, cov_matrix, target, 
                                                allow_short, prev_weights)
        if weights is not None:
            port_return = weights @ mean_returns
            port_vol = np.sqrt(weights @ cov_matrix @ weights)
            frontier_returns.append(port_return)
            frontier_vols.append(port_vol)
            weights_list.append(weights)
            prev_weights = weights.copy()
    
    return np.array(frontier_returns), np.array(frontier_vols), weights_list

def target_return_portfolio_fast(mean_returns: np.ndarray, cov_matrix: np.ndarray,
                                  target_return: float, allow_short: bool = False,
                                  warm_start: np.ndarray = None) -> np.ndarray:
    """
    Fast version with warm starting.
    """
    n = cov_matrix.shape[0]
    
    def portfolio_variance(w):
        return w @ cov_matrix @ w
    
    def portfolio_variance_grad(w):
        return 2 * cov_matrix @ w
    
    constraints = [
        {'type': 'eq', 'fun': lambda w: np.sum(w) - 1},
        {'type': 'eq', 'fun': lambda w: w @ mean_returns - target_return}
    ]
    
    if allow_short:
        bounds = tuple((-1, 1) for _ in range(n))
    else:
        bounds = tuple((0, 1) for _ in range(n))
    
    w0 = warm_start if warm_start is not None else np.ones(n) / n
    
    result = minimize(portfolio_variance, w0, method='SLSQP',
                      jac=portfolio_variance_grad,
                      bounds=bounds, constraints=constraints,
                      options={'ftol': 1e-9, 'maxiter': 500})
    
    if result.success:
        return result.x
    else:
        return None

def compute_markowitz_portfolios(returns: np.ndarray, cov_matrix: np.ndarray,
                                  risk_free_rate: float = 0.0,
                                  n_frontier_points: int = 20) -> Dict:
    """
    Compute key Markowitz portfolios and efficient frontier.
    """
    mean_returns = np.mean(returns, axis=0)
    
    print("\nComputing Markowitz portfolios...")
    
    # Minimum variance portfolio
    print("  Computing minimum variance portfolio...")
    min_var_weights = minimum_variance_portfolio(cov_matrix, allow_short=False)
    
    # Maximum Sharpe portfolio
    print("  Computing maximum Sharpe portfolio...")
    max_sharpe_weights = maximum_sharpe_portfolio(mean_returns, cov_matrix, 
                                                   risk_free_rate, allow_short=False)
    
    # Equal weight portfolio
    n = cov_matrix.shape[0]
    equal_weights = np.ones(n) / n
    
    # Efficient frontier
    frontier_returns, frontier_vols, frontier_weights = compute_efficient_frontier(
        mean_returns, cov_matrix, n_frontier_points, allow_short=False
    )
    
    return {
        'min_var_weights': min_var_weights,
        'max_sharpe_weights': max_sharpe_weights,
        'equal_weights': equal_weights,
        'mean_returns': mean_returns,
        'frontier_returns': frontier_returns,
        'frontier_vols': frontier_vols,
        'frontier_weights': frontier_weights,
        'risk_free_rate': risk_free_rate
    }

def plot_efficient_frontier_comparison(markowitz_data: Dict,
                                        entropic_weights: np.ndarray,
                                        hrp_weights: np.ndarray,
                                        returns: np.ndarray,
                                        cov_matrix: np.ndarray,
                                        figsize: Tuple[int, int] = (12, 8)) -> plt.Figure:
    """
    Plot efficient frontier with all portfolio allocations.
    """
    mean_returns = markowitz_data['mean_returns']
    
    # Annualize (weekly to annual)
    annual_factor_ret = 52
    annual_factor_vol = np.sqrt(52)
    
    # Efficient frontier (annualized)
    frontier_returns = markowitz_data['frontier_returns'] * annual_factor_ret
    frontier_vols = markowitz_data['frontier_vols'] * annual_factor_vol
    
    # Compute portfolio metrics for each allocation
    def get_portfolio_point(weights):
        ret = weights @ mean_returns * annual_factor_ret
        vol = np.sqrt(weights @ cov_matrix @ weights) * annual_factor_vol
        return ret, vol
    
    # Key portfolios
    min_var_ret, min_var_vol = get_portfolio_point(markowitz_data['min_var_weights'])
    max_sharpe_ret, max_sharpe_vol = get_portfolio_point(markowitz_data['max_sharpe_weights'])
    equal_ret, equal_vol = get_portfolio_point(markowitz_data['equal_weights'])
    entropic_ret, entropic_vol = get_portfolio_point(entropic_weights)
    hrp_ret, hrp_vol = get_portfolio_point(hrp_weights)
    
    # Individual assets
    asset_returns = mean_returns * annual_factor_ret
    asset_vols = np.sqrt(np.diag(cov_matrix)) * annual_factor_vol
    
    # Create figure
    fig, ax = plt.subplots(figsize=figsize)
    
    # Plot individual assets (small gray dots)
    ax.scatter(asset_vols, asset_returns, c='lightgray', s=10, alpha=0.5, 
               label='Individual Assets', zorder=1)
    
    # Plot efficient frontier
    ax.plot(frontier_vols, frontier_returns, 'b-', linewidth=2.5, 
            label='Efficient Frontier', zorder=2)
    
    # Plot Capital Market Line (from risk-free to tangency)
    rf = markowitz_data['risk_free_rate'] * annual_factor_ret
    max_vol = max(frontier_vols) * 1.1
    cml_vols = np.linspace(0, max_vol, 100)
    sharpe = (max_sharpe_ret - rf) / max_sharpe_vol
    cml_returns = rf + sharpe * cml_vols
    ax.plot(cml_vols, cml_returns, 'k--', linewidth=1.5, alpha=0.7, 
            label=f'Capital Market Line (Sharpe={sharpe:.3f})', zorder=2)
    
    # Plot key portfolios with different markers
    marker_size = 200
    
    ax.scatter(min_var_vol, min_var_ret, c='green', marker='s', s=marker_size, 
               edgecolors='black', linewidth=2, label='Min Variance', zorder=4)
    
    ax.scatter(max_sharpe_vol, max_sharpe_ret, c='gold', marker='*', s=marker_size*1.5, 
               edgecolors='black', linewidth=2, label='Max Sharpe (Tangency)', zorder=4)
    
    ax.scatter(equal_vol, equal_ret, c='purple', marker='D', s=marker_size*0.8, 
               edgecolors='black', linewidth=2, label='Equal Weight', zorder=4)
    
    ax.scatter(entropic_vol, entropic_ret, c='steelblue', marker='o', s=marker_size, 
               edgecolors='black', linewidth=2, label='Entropic Allocation', zorder=4)
    
    ax.scatter(hrp_vol, hrp_ret, c='darkorange', marker='^', s=marker_size, 
               edgecolors='black', linewidth=2, label='Standard HRP', zorder=4)
    
    # Labels and formatting
    ax.set_xlabel('Annualized Volatility (%)', fontsize=12)
    ax.set_ylabel('Annualized Return (%)', fontsize=12)
    ax.set_title('Efficient Frontier with Portfolio Allocations', fontsize=14, fontweight='bold')
    
    # Format as percentage
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'{x*100:.0f}%'))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f'{y*100:.0f}%'))
    
    ax.legend(loc='upper left', fontsize=10)
    ax.grid(True, alpha=0.3)
    
    # Set reasonable axis limits
    ax.set_xlim(0, max(asset_vols) * 1.1)
    y_min = min(min(frontier_returns), min(asset_returns)) - 0.02
    y_max = max(max(frontier_returns), max(asset_returns)) + 0.02
    ax.set_ylim(y_min, y_max)
    
    plt.tight_layout()
    return fig

def plot_weights_comparison_all(entropic_weights: np.ndarray,
                                 hrp_weights: np.ndarray,
                                 min_var_weights: np.ndarray,
                                 max_sharpe_weights: np.ndarray,
                                 figsize: Tuple[int, int] = (14, 10)) -> plt.Figure:
    """
    Compare weight distributions across all allocation methods.
    """
    n = len(entropic_weights)
    x = np.arange(n)
    
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    
    # Entropic
    axes[0, 0].bar(x, entropic_weights, color='steelblue', alpha=0.7)
    axes[0, 0].set_title('Entropic Allocation', fontweight='bold')
    axes[0, 0].set_xlabel('Asset Index')
    axes[0, 0].set_ylabel('Weight')
    axes[0, 0].set_xlim(-1, n)
    
    # HRP
    axes[0, 1].bar(x, hrp_weights, color='darkorange', alpha=0.7)
    axes[0, 1].set_title('Standard HRP', fontweight='bold')
    axes[0, 1].set_xlabel('Asset Index')
    axes[0, 1].set_ylabel('Weight')
    axes[0, 1].set_xlim(-1, n)
    
    # Min Variance
    axes[1, 0].bar(x, min_var_weights, color='green', alpha=0.7)
    axes[1, 0].set_title('Minimum Variance (Markowitz)', fontweight='bold')
    axes[1, 0].set_xlabel('Asset Index')
    axes[1, 0].set_ylabel('Weight')
    axes[1, 0].set_xlim(-1, n)
    
    # Max Sharpe
    axes[1, 1].bar(x, max_sharpe_weights, color='gold', alpha=0.7)
    axes[1, 1].set_title('Maximum Sharpe (Tangency)', fontweight='bold')
    axes[1, 1].set_xlabel('Asset Index')
    axes[1, 1].set_ylabel('Weight')
    axes[1, 1].set_xlim(-1, n)
    
    plt.tight_layout()
    return fig

def print_comparison_table(stats_list: List[Tuple[str, Dict]]):
    """Print a comparison table of all portfolios."""
    print("\n" + "="*90)
    print("  PORTFOLIO COMPARISON TABLE")
    print("="*90)
    print(f"{'Portfolio':<25} {'Return':<12} {'Vol':<12} {'Sharpe':<10} {'Div.Ratio':<12} {'Eff.N':<10}")
    print("-"*90)
    
    for name, stats in stats_list:
        print(f"{name:<25} {stats['expected_return']*100:>10.2f}% {stats['volatility']*100:>10.2f}% "
              f"{stats['sharpe_ratio']:>9.3f} {stats['diversification_ratio']:>11.3f} {stats['effective_n']:>9.1f}")
    
    print("="*90)

# -----------------------------------------------------------------------------
# 8. Visualization
# -----------------------------------------------------------------------------

def plot_dendrogram(linkage_matrix: np.ndarray, title: str = "HRP Dendrogram",
                    figsize: Tuple[int, int] = (14, 6), 
                    max_display: int = 50):
    """Plot the hierarchical clustering dendrogram."""
    n_leaves = linkage_matrix.shape[0] + 1
    
    fig, ax = plt.subplots(figsize=figsize)
    
    if n_leaves <= max_display:
        dendrogram(linkage_matrix, ax=ax, leaf_rotation=90)
    else:
        # Truncate for large trees
        dendrogram(linkage_matrix, ax=ax, truncate_mode='lastp', 
                   p=max_display, leaf_rotation=90)
    
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_xlabel("Asset Index / Cluster")
    ax.set_ylabel("Distance")
    plt.tight_layout()
    return fig

def plot_clustered_correlation(corr_matrix: np.ndarray, linkage_matrix: np.ndarray,
                                title: str = "Clustered Correlation Matrix",
                                figsize: Tuple[int, int] = (10, 8)):
    """Plot correlation matrix reordered by hierarchical clustering."""
    order = leaves_list(linkage_matrix)
    clustered_corr = corr_matrix[np.ix_(order, order)]
    
    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(clustered_corr, cmap='RdBu_r', vmin=-1, vmax=1, aspect='auto')
    plt.colorbar(im, ax=ax, label='Correlation')
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_xlabel("Asset (reordered)")
    ax.set_ylabel("Asset (reordered)")
    plt.tight_layout()
    return fig

def plot_allocation_comparison(entropic_weights: np.ndarray, 
                                hrp_weights: np.ndarray,
                                temperature: float,
                                figsize: Tuple[int, int] = (14, 5)):
    """Compare entropic and standard HRP allocations."""
    n = len(entropic_weights)
    x = np.arange(n)
    
    fig, axes = plt.subplots(1, 3, figsize=figsize)
    
    # Plot 1: Entropic allocation
    axes[0].bar(x, entropic_weights, color='steelblue', alpha=0.7)
    axes[0].set_title(f"Entropic Allocation (T={temperature:.3f})", fontweight='bold')
    axes[0].set_xlabel("Asset Index")
    axes[0].set_ylabel("Weight")
    axes[0].set_xlim(-1, n)
    
    # Plot 2: Standard HRP
    axes[1].bar(x, hrp_weights, color='darkorange', alpha=0.7)
    axes[1].set_title("Standard HRP Allocation", fontweight='bold')
    axes[1].set_xlabel("Asset Index")
    axes[1].set_ylabel("Weight")
    axes[1].set_xlim(-1, n)
    
    # Plot 3: Comparison scatter
    axes[2].scatter(hrp_weights, entropic_weights, alpha=0.5, s=20)
    max_w = max(np.max(hrp_weights), np.max(entropic_weights))
    axes[2].plot([0, max_w], [0, max_w], 'k--', alpha=0.5, label='y=x')
    axes[2].set_xlabel("Standard HRP Weight")
    axes[2].set_ylabel("Entropic Weight")
    axes[2].set_title("Allocation Comparison", fontweight='bold')
    axes[2].legend()
    
    plt.tight_layout()
    return fig

def plot_temperature_sensitivity(root: TreeNode, cov_matrix: np.ndarray,
                                  temperatures: np.ndarray,
                                  figsize: Tuple[int, int] = (12, 5)):
    """Analyze how allocation changes with temperature."""
    n_leaves = len(root.leaf_indices)
    
    # Compute allocations for different temperatures
    allocations = []
    entropies = []
    concentrations = []  # Herfindahl index
    
    for T in temperatures:
        weights = compute_entropic_allocation(root, T)
        allocations.append(weights)
        
        # Entropy of allocation
        mask = weights > 1e-15
        entropy = -np.sum(weights[mask] * np.log(weights[mask]))
        entropies.append(entropy)
        
        # Concentration (Herfindahl)
        concentrations.append(np.sum(weights**2))
    
    allocations = np.array(allocations)
    
    fig, axes = plt.subplots(1, 3, figsize=figsize)
    
    # Plot 1: Allocation evolution with temperature
    for i in range(min(10, n_leaves)):  # Show top 10 assets
        axes[0].plot(temperatures, allocations[:, i], alpha=0.7, linewidth=1)
    axes[0].set_xlabel("Temperature T")
    axes[0].set_ylabel("Weight")
    axes[0].set_title("Allocation vs Temperature", fontweight='bold')
    axes[0].set_xscale('log')
    
    # Plot 2: Entropy vs Temperature
    axes[1].plot(temperatures, entropies, 'b-', linewidth=2)
    axes[1].axhline(np.log(n_leaves), color='r', linestyle='--', 
                    label=f'Max entropy = ln({n_leaves})')
    axes[1].set_xlabel("Temperature T")
    axes[1].set_ylabel("Allocation Entropy")
    axes[1].set_title("Entropy vs Temperature", fontweight='bold')
    axes[1].set_xscale('log')
    axes[1].legend()
    
    # Plot 3: Concentration vs Temperature
    axes[2].plot(temperatures, concentrations, 'g-', linewidth=2)
    axes[2].axhline(1/n_leaves, color='r', linestyle='--', 
                    label=f'Equal weight = {1/n_leaves:.4f}')
    axes[2].set_xlabel("Temperature T")
    axes[2].set_ylabel("Herfindahl Index (Σw²)")
    axes[2].set_title("Concentration vs Temperature", fontweight='bold')
    axes[2].set_xscale('log')
    axes[2].set_yscale('log')
    axes[2].legend()
    
    plt.tight_layout()
    return fig

def plot_risk_vs_weight(leaf_risks: np.ndarray, weights: np.ndarray,
                        temperature: float, figsize: Tuple[int, int] = (8, 6)):
    """Plot relationship between risk and allocation weight."""
    fig, ax = plt.subplots(figsize=figsize)
    
    ax.scatter(leaf_risks, weights, alpha=0.6, s=30)
    
    # Theoretical Gibbs curve
    risk_range = np.linspace(leaf_risks.min(), leaf_risks.max(), 100)
    theoretical = np.exp(-risk_range / temperature)
    theoretical /= np.sum(np.exp(-leaf_risks / temperature))  # Normalize properly
    
    ax.plot(risk_range, theoretical * len(weights), 'r-', linewidth=2, 
            label='Gibbs: exp(-ρ/T)', alpha=0.7)
    
    ax.set_xlabel("Effective Risk (Variance)")
    ax.set_ylabel("Allocation Weight")
    ax.set_title(f"Risk vs Weight (T={temperature:.4f})", fontweight='bold')
    ax.legend()
    
    plt.tight_layout()
    return fig

# -----------------------------------------------------------------------------
# 8. Portfolio Analytics
# -----------------------------------------------------------------------------

def portfolio_statistics(weights: np.ndarray, returns: np.ndarray, 
                         cov_matrix: np.ndarray) -> Dict:
    """Compute portfolio statistics."""
    # Expected return (annualized, assuming weekly data)
    mean_returns = np.mean(returns, axis=0)
    expected_return = np.dot(weights, mean_returns) * 52
    
    # Volatility (annualized)
    portfolio_var = weights @ cov_matrix @ weights
    volatility = np.sqrt(portfolio_var * 52)
    
    # Sharpe ratio (assuming 0 risk-free rate)
    sharpe = expected_return / volatility if volatility > 0 else 0
    
    # Diversification ratio
    weighted_vol = np.sum(weights * np.sqrt(np.diag(cov_matrix)))
    portfolio_vol = np.sqrt(portfolio_var)
    diversification_ratio = weighted_vol / portfolio_vol if portfolio_vol > 0 else 1
    
    # Effective number of bets
    effective_n = 1 / np.sum(weights**2)
    
    # Min weight (excluding zeros)
    positive_weights = weights[weights > 1e-10]
    min_weight = np.min(positive_weights) if len(positive_weights) > 0 else 0
    
    return {
        'expected_return': expected_return,
        'volatility': volatility,
        'sharpe_ratio': sharpe,
        'diversification_ratio': diversification_ratio,
        'effective_n': effective_n,
        'max_weight': np.max(weights),
        'min_weight': min_weight
    }

def print_statistics(stats: Dict, name: str):
    """Print portfolio statistics."""
    print(f"\n{'='*50}")
    print(f"  {name}")
    print(f"{'='*50}")
    print(f"  Expected Return (ann.): {stats['expected_return']*100:.2f}%")
    print(f"  Volatility (ann.):      {stats['volatility']*100:.2f}%")
    print(f"  Sharpe Ratio:           {stats['sharpe_ratio']:.3f}")
    print(f"  Diversification Ratio:  {stats['diversification_ratio']:.3f}")
    print(f"  Effective N (1/Sum w^2):{stats['effective_n']:.1f}")
    print(f"  Max Weight:             {stats['max_weight']*100:.2f}%")
    min_w = stats.get('min_weight', 0)
    if min_w is not None and min_w > 0:
        print(f"  Min Weight:             {min_w*100:.4f}%")
    else:
        print(f"  Min Weight:             ~0%")

# -----------------------------------------------------------------------------
# 9. Main Execution
# -----------------------------------------------------------------------------

def main():
    global DEVICE
    
    print("\n" + "="*70)
    print("  HIERARCHICAL ENTROPIC OPTIMAL FLOW PORTFOLIO ALLOCATION")
    print("  GPU-Accelerated Version")
    print("="*70)
    
    # Setup GPU
    print("\nInitializing compute device...")
    DEVICE = setup_device()
    
    total_start = time.time()
    
    # Load data
    filepath = r"c:\Users\Admin\Downloads\wk_price_SP500.txt"
    prices = load_sp500_prices(filepath)
    
    # Compute returns
    t0 = time.time()
    returns = compute_returns(prices, log_returns=True)
    print(f"    Time: {time.time()-t0:.2f}s")
    
    # Filter low-variance assets
    returns_filtered, valid_idx = filter_assets(returns, min_variance=1e-8)
    n_assets = returns_filtered.shape[1]
    
    # Compute correlation and covariance
    print("\nComputing correlation structure...")
    t0 = time.time()
    corr_matrix = compute_correlation_matrix(returns_filtered)
    cov_matrix = compute_covariance_matrix(returns_filtered)
    print(f"    Time: {time.time()-t0:.2f}s")
    
    # Convert to distance
    distance_matrix = correlation_to_distance(corr_matrix)
    
    # Build hierarchical tree
    print("Building hierarchical tree (Ward linkage)...")
    linkage_matrix = build_hierarchical_tree(distance_matrix, method='ward')
    
    # Build tree structure for entropic allocation
    print("Constructing tree structure...")
    root = build_tree_from_linkage(linkage_matrix, n_assets)
    
    # Compute mean returns for each asset
    mean_returns = np.mean(returns_filtered, axis=0)
    
    # Assign effective risks
    print("Computing effective risks for all nodes...")
    assign_risks_recursive(root, cov_matrix, risk_type='variance')
    
    # Assign expected returns to all nodes
    print("Computing expected returns for all nodes...")
    assign_returns_recursive(root, mean_returns)
    
    # Collect leaf risks and returns for analysis
    leaf_risks = np.array([cov_matrix[i, i] for i in range(n_assets)])
    leaf_returns = mean_returns
    
    # Parameters selection
    # Temperature: controls entropy regularization (uncertainty)
    median_risk = np.median(leaf_risks)
    temperature = median_risk * 1.0  # Can adjust multiplier
    
    # Lambda: controls return preference
    # Scale lambda relative to risk/return magnitudes
    # Higher lambda = more aggressive (return-seeking)
    median_return = np.median(np.abs(mean_returns))
    lambda_ret = median_risk / (median_return + 1e-10) * 0.5  # Balanced risk-return tradeoff
    
    print(f"\n  Free Energy: F[p] = Sum p_n*rho_n - lambda*Sum p_n*mu_n + T*Sum p_n*log(p_n)")
    print(f"\n  Parameters:")
    print(f"    Temperature T = {temperature:.6f} (entropy regularization)")
    print(f"    Lambda = {lambda_ret:.4f} (return preference)")
    print(f"    Median risk: {median_risk:.6f}")
    print(f"    Median |return|: {median_return:.6f}")
    
    # Compute entropic allocation with return term
    print("\nComputing entropic optimal flow allocation (with returns)...")
    entropic_weights = compute_entropic_allocation(root, temperature, lambda_ret)
    
    # Compute standard HRP for comparison
    print("Computing standard HRP allocation...")
    hrp_weights = standard_hrp_allocation(linkage_matrix, cov_matrix)
    
    # Compute Markowitz portfolios
    t0 = time.time()
    markowitz_data = compute_markowitz_portfolios(returns_filtered, cov_matrix, 
                                                   risk_free_rate=0.0, n_frontier_points=25)
    print(f"  Markowitz optimization time: {time.time()-t0:.2f}s")
    
    # Compute statistics for all portfolios
    entropic_stats = portfolio_statistics(entropic_weights, returns_filtered, cov_matrix)
    hrp_stats = portfolio_statistics(hrp_weights, returns_filtered, cov_matrix)
    min_var_stats = portfolio_statistics(markowitz_data['min_var_weights'], returns_filtered, cov_matrix)
    max_sharpe_stats = portfolio_statistics(markowitz_data['max_sharpe_weights'], returns_filtered, cov_matrix)
    equal_stats = portfolio_statistics(markowitz_data['equal_weights'], returns_filtered, cov_matrix)
    
    print_statistics(entropic_stats, "ENTROPIC OPTIMAL FLOW ALLOCATION")
    print_statistics(hrp_stats, "STANDARD HRP ALLOCATION")
    print_statistics(min_var_stats, "MINIMUM VARIANCE (MARKOWITZ)")
    print_statistics(max_sharpe_stats, "MAXIMUM SHARPE (TANGENCY)")
    print_statistics(equal_stats, "EQUAL WEIGHT (1/N)")
    
    # Print comparison table
    print_comparison_table([
        ("Entropic Allocation", entropic_stats),
        ("Standard HRP", hrp_stats),
        ("Minimum Variance", min_var_stats),
        ("Maximum Sharpe", max_sharpe_stats),
        ("Equal Weight (1/N)", equal_stats)
    ])
    
    # Free energy with return term
    F_entropic = compute_free_energy(entropic_weights, leaf_risks, temperature, leaf_returns, lambda_ret)
    F_hrp = compute_free_energy(hrp_weights, leaf_risks, temperature, leaf_returns, lambda_ret)
    F_minvar = compute_free_energy(markowitz_data['min_var_weights'], leaf_risks, temperature, leaf_returns, lambda_ret)
    F_maxsharpe = compute_free_energy(markowitz_data['max_sharpe_weights'], leaf_risks, temperature, leaf_returns, lambda_ret)
    
    print(f"\n  Free Energy Comparison (F = risk - lambda*return + T*entropy):")
    print(f"    Entropic:   {F_entropic:.6f}")
    print(f"    HRP:        {F_hrp:.6f}")
    print(f"    Min Var:    {F_minvar:.6f}")
    print(f"    Max Sharpe: {F_maxsharpe:.6f}")
    print(f"    (Lower is better - entropic should minimize this)")
    
    # Visualizations
    print("\nGenerating visualizations...")
    
    # 1. Dendrogram
    fig1 = plot_dendrogram(linkage_matrix, title="HRP Dendrogram (Ward Linkage)")
    fig1.savefig(r"c:\Users\Admin\Downloads\entropic_hrp_dendrogram.png", dpi=150, bbox_inches='tight')
    print("  Saved: entropic_hrp_dendrogram.png")
    
    # 2. Clustered correlation
    fig2 = plot_clustered_correlation(corr_matrix, linkage_matrix,
                                       title="Clustered Correlation Matrix")
    fig2.savefig(r"c:\Users\Admin\Downloads\entropic_hrp_correlation.png", dpi=150, bbox_inches='tight')
    print("  Saved: entropic_hrp_correlation.png")
    
    # 3. Allocation comparison
    fig3 = plot_allocation_comparison(entropic_weights, hrp_weights, temperature)
    fig3.savefig(r"c:\Users\Admin\Downloads\entropic_hrp_allocation_comparison.png", dpi=150, bbox_inches='tight')
    print("  Saved: entropic_hrp_allocation_comparison.png")
    
    # 4. Temperature sensitivity
    temperatures = np.logspace(-6, -2, 50)
    fig4 = plot_temperature_sensitivity(root, cov_matrix, temperatures)
    fig4.savefig(r"c:\Users\Admin\Downloads\entropic_hrp_temperature.png", dpi=150, bbox_inches='tight')
    print("  Saved: entropic_hrp_temperature.png")
    
    # 5. Risk vs Weight
    fig5 = plot_risk_vs_weight(leaf_risks, entropic_weights, temperature)
    fig5.savefig(r"c:\Users\Admin\Downloads\entropic_hrp_risk_weight.png", dpi=150, bbox_inches='tight')
    print("  Saved: entropic_hrp_risk_weight.png")
    
    # 6. Efficient Frontier with all portfolios
    fig6 = plot_efficient_frontier_comparison(markowitz_data, entropic_weights, hrp_weights,
                                               returns_filtered, cov_matrix)
    fig6.savefig(r"c:\Users\Admin\Downloads\entropic_hrp_efficient_frontier.png", dpi=150, bbox_inches='tight')
    print("  Saved: entropic_hrp_efficient_frontier.png")
    
    # 7. All weights comparison
    fig7 = plot_weights_comparison_all(entropic_weights, hrp_weights,
                                        markowitz_data['min_var_weights'],
                                        markowitz_data['max_sharpe_weights'])
    fig7.savefig(r"c:\Users\Admin\Downloads\entropic_hrp_weights_all.png", dpi=150, bbox_inches='tight')
    print("  Saved: entropic_hrp_weights_all.png")
    
    # Close all figures to free memory
    plt.close('all')
    
    total_time = time.time() - total_start
    print("\n" + "="*70)
    print(f"  COMPLETE - Total time: {total_time:.2f}s")
    if DEVICE.type == 'cuda':
        print(f"  GPU Memory Used: {torch.cuda.max_memory_allocated() / 1e6:.1f} MB")
    print("="*70)
    
    return {
        'entropic_weights': entropic_weights,
        'hrp_weights': hrp_weights,
        'min_var_weights': markowitz_data['min_var_weights'],
        'max_sharpe_weights': markowitz_data['max_sharpe_weights'],
        'linkage_matrix': linkage_matrix,
        'corr_matrix': corr_matrix,
        'cov_matrix': cov_matrix,
        'mean_returns': mean_returns,
        'temperature': temperature,
        'lambda_ret': lambda_ret,
        'entropic_stats': entropic_stats,
        'hrp_stats': hrp_stats,
        'min_var_stats': min_var_stats,
        'max_sharpe_stats': max_sharpe_stats,
        'markowitz_data': markowitz_data,
        'valid_indices': valid_idx
    }

if __name__ == "__main__":
    results = main()
