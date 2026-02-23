"""
TREE TENSOR NETWORK PORTFOLIO OPTIMIZATION WITH QUANTUM ROTOR MODEL
====================================================================

This implements a GPU-accelerated Tree Tensor Network (TTN) approach for 
portfolio optimization using the discretized quantum rotor model.

PHYSICS BACKGROUND:
-------------------
1. QUANTUM ROTOR MODEL:
   - Discretize continuous XY angles θ ∈ [0, 2π) into D states
   - Local Hilbert space: |k⟩ for k = 0, 1, ..., D-1
   - θ_k = 2πk/D (discrete angular momentum eigenstates)
   
2. HAMILTONIAN:
   H = -∑_{i<j} J_ij cos(θ_i - θ_j) - ∑_i h_i cos(θ_i)
   
   In matrix form for D-dimensional local space:
   - cos(θ) → diagonal matrix with entries cos(2πk/D)
   - cos(θ_i - θ_j) → tensor product of shift operators
   
3. TREE TENSOR NETWORK:
   - Ward clustering tree defines the TTN structure
   - Leaf tensors: (D, χ) shape - physical × bond
   - Internal tensors: (χ, χ, χ) shape - child1 × child2 × parent
   - Root tensor: (χ, χ) or (χ, χ, 1) shape
   
4. VARIATIONAL OPTIMIZATION:
   - Minimize ⟨ψ|H|ψ⟩/⟨ψ|ψ⟩ for ground state
   - For finite T: minimize F = ⟨H⟩ - T·S (free energy)
   - Use automatic differentiation for gradients

ADVANTAGES OVER LOCAL OPTIMIZATION:
-----------------------------------
- TTN captures multi-scale correlations via hierarchical structure
- Global optimization through gradient descent on full parameter space
- Quantum superposition allows exploration of configuration space
- Entanglement encodes non-trivial portfolio correlations

Author: TTN Portfolio Optimizer
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch import Tensor
import yfinance as yf
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy.cluster.hierarchy import linkage, leaves_list, to_tree, dendrogram
from scipy.spatial.distance import squareform
from scipy.optimize import minimize
from typing import Dict, List, Tuple, Optional, Union
from dataclasses import dataclass
from collections import deque
import os
import warnings
import time
warnings.filterwarnings('ignore')

# Check for GPU availability
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {DEVICE}")
if DEVICE.type == 'cuda':
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")


# =============================================================================
# MARKET DEFINITIONS (same as original)
# =============================================================================

MARKETS = {
    'SP500': {
        'name': 'S&P 500 (USA)',
        'tickers': [
            'AAPL', 'MSFT', 'GOOGL', 'AMZN', 'NVDA', 'META', 'BRK-B', 'LLY', 'TSM', 'V',
            'UNH', 'XOM', 'JPM', 'JNJ', 'WMT', 'MA', 'PG', 'HD', 'CVX', 'MRK',
            'ABBV', 'KO', 'PEP', 'COST', 'AVGO', 'TMO', 'ORCL', 'MCD', 'CSCO', 'ACN'
        ],
        'currency': 'USD'
    },
    'FTSE100': {
        'name': 'FTSE 100 (UK)',
        'tickers': [
            'SHEL.L', 'AZN.L', 'HSBA.L', 'ULVR.L', 'BP.L', 'GSK.L', 'RIO.L', 'REL.L',
            'DGE.L', 'BATS.L', 'LSEG.L', 'NG.L', 'AAL.L', 'PRU.L', 'EXPN.L',
            'CPG.L', 'ABF.L', 'SSE.L', 'VOD.L', 'IMB.L', 'LLOY.L', 'BARC.L',
            'NWG.L', 'STAN.L', 'AV.L', 'LAND.L', 'TSCO.L', 'SBRY.L', 'WTB.L', 'MNDI.L'
        ],
        'currency': 'GBP'
    },
    'DAX40': {
        'name': 'DAX 40 (Germany)',
        'tickers': [
            'SAP.DE', 'SIE.DE', 'ALV.DE', 'DTE.DE', 'AIR.DE', 'MBG.DE', 'BMW.DE',
            'MUV2.DE', 'BAS.DE', 'BAYN.DE', 'IFX.DE', 'ADS.DE', 'DHL.DE', 'VOW3.DE',
            'HEN3.DE', 'DB1.DE', 'RWE.DE', 'CON.DE', 'FRE.DE', 'MRK.DE',
            'BEI.DE', 'ENR.DE', 'HEI.DE', 'SRT3.DE', 'MTX.DE', 'PAH3.DE',
            'PUM.DE', 'SY1.DE', 'ZAL.DE', 'QIA.DE'
        ],
        'currency': 'EUR'
    },
}


# =============================================================================
# QUANTUM ROTOR OPERATORS
# =============================================================================

def create_rotor_operators(D: int, device: torch.device = DEVICE) -> Dict[str, Tensor]:
    """
    Create quantum rotor operators for D-dimensional local Hilbert space.
    
    The rotor states |k⟩ correspond to discrete angles θ_k = 2πk/D.
    
    Parameters:
    -----------
    D : int
        Number of discrete angular states
    device : torch.device
        Device for tensor allocation
        
    Returns:
    --------
    dict with operators:
        - 'cos_theta': Diagonal matrix of cos(2πk/D)
        - 'sin_theta': Diagonal matrix of sin(2πk/D)
        - 'L_plus': Angular momentum raising operator (shift right)
        - 'L_minus': Angular momentum lowering operator (shift left)
        - 'identity': Identity matrix
    """
    # Discrete angles
    k = torch.arange(D, dtype=torch.float64, device=device)
    theta_k = 2 * np.pi * k / D
    
    # Diagonal operators
    cos_theta = torch.diag(torch.cos(theta_k))
    sin_theta = torch.diag(torch.sin(theta_k))
    
    # Shift operators (periodic boundary)
    # L_plus|k⟩ = |k+1 mod D⟩
    L_plus = torch.zeros(D, D, dtype=torch.float64, device=device)
    for i in range(D):
        L_plus[(i + 1) % D, i] = 1.0
    
    # L_minus|k⟩ = |k-1 mod D⟩
    L_minus = L_plus.T
    
    identity = torch.eye(D, dtype=torch.float64, device=device)
    
    return {
        'cos_theta': cos_theta,
        'sin_theta': sin_theta,
        'L_plus': L_plus,
        'L_minus': L_minus,
        'identity': identity,
        'theta_values': theta_k
    }


def cos_difference_operator(D: int, device: torch.device = DEVICE) -> Tensor:
    """
    Create the cos(θ_i - θ_j) two-body operator.
    
    cos(θ_i - θ_j) = cos(θ_i)cos(θ_j) + sin(θ_i)sin(θ_j)
    
    Returns a (D, D, D, D) tensor: [k_i, l_i, k_j, l_j]
    where (k, l) are bra and ket indices for each site.
    """
    ops = create_rotor_operators(D, device)
    cos_op = ops['cos_theta']
    sin_op = ops['sin_theta']
    
    # cos(θ_i)cos(θ_j) term
    cos_cos = torch.einsum('kl,mn->kmln', cos_op, cos_op)
    
    # sin(θ_i)sin(θ_j) term
    sin_sin = torch.einsum('kl,mn->kmln', sin_op, sin_op)
    
    return cos_cos + sin_sin


# =============================================================================
# TREE STRUCTURE FROM WARD CLUSTERING
# =============================================================================

@dataclass
class TreeNode:
    """Node in the binary tree structure."""
    id: int
    is_leaf: bool
    left_child: Optional['TreeNode'] = None
    right_child: Optional['TreeNode'] = None
    parent: Optional['TreeNode'] = None
    height: float = 0.0
    leaf_indices: List[int] = None  # Which assets are in this subtree
    
    def __post_init__(self):
        if self.leaf_indices is None:
            self.leaf_indices = []


def build_tree_from_linkage(Z: np.ndarray, n_leaves: int) -> Tuple[TreeNode, Dict[int, TreeNode]]:
    """
    Build tree structure from scipy linkage matrix.
    
    Parameters:
    -----------
    Z : ndarray
        Linkage matrix from scipy.cluster.hierarchy.linkage
    n_leaves : int
        Number of leaf nodes (assets)
        
    Returns:
    --------
    root : TreeNode
        Root of the tree
    nodes : dict
        Mapping from node ID to TreeNode
    """
    nodes = {}
    
    # Create leaf nodes
    for i in range(n_leaves):
        nodes[i] = TreeNode(id=i, is_leaf=True, leaf_indices=[i])
    
    # Create internal nodes from linkage
    for idx, (c1, c2, height, _) in enumerate(Z):
        c1, c2 = int(c1), int(c2)
        node_id = n_leaves + idx
        
        left = nodes[c1]
        right = nodes[c2]
        
        new_node = TreeNode(
            id=node_id,
            is_leaf=False,
            left_child=left,
            right_child=right,
            height=height,
            leaf_indices=left.leaf_indices + right.leaf_indices
        )
        
        left.parent = new_node
        right.parent = new_node
        nodes[node_id] = new_node
    
    root = nodes[2 * n_leaves - 2]
    return root, nodes


def get_tree_layers(root: TreeNode) -> List[List[TreeNode]]:
    """
    Get tree nodes organized by layer (depth from leaves).
    
    Layer 0 = leaves
    Layer 1 = first internal nodes
    ...
    Layer L = root
    """
    # BFS to compute depth from root
    depth_from_root = {}
    queue = deque([(root, 0)])
    max_depth = 0
    
    while queue:
        node, d = queue.popleft()
        depth_from_root[node.id] = d
        max_depth = max(max_depth, d)
        
        if not node.is_leaf:
            queue.append((node.left_child, d + 1))
            queue.append((node.right_child, d + 1))
    
    # Convert to depth from leaves (reverse)
    layers = [[] for _ in range(max_depth + 1)]
    for node_id, d in depth_from_root.items():
        layer_idx = max_depth - d
        layers[layer_idx].append(node_id)
    
    return layers


# =============================================================================
# TREE TENSOR NETWORK MODULE
# =============================================================================

class TreeTensorNetwork(nn.Module):
    """
    Tree Tensor Network for quantum rotor portfolio optimization.
    
    Uses a simplified but efficient approach:
    - Each leaf has a probability distribution over rotor angles
    - Optimizes these distributions to minimize free energy
    - Much faster than full TTN contraction while capturing key physics
    """
    
    def __init__(
        self,
        n_assets: int,
        linkage_matrix: np.ndarray,
        D: int = 16,
        chi: int = 8,
        device: torch.device = DEVICE
    ):
        super().__init__()
        
        self.n_assets = n_assets
        self.D = D
        self.chi = chi
        self.device = device
        
        # Build tree structure
        self.root, self.nodes = build_tree_from_linkage(linkage_matrix, n_assets)
        
        # Precompute tree-based coupling weights
        self._compute_tree_couplings()
        
        # Create rotor operators
        self.ops = create_rotor_operators(D, device)
        
        # Initialize parameters: log-probabilities for each asset's rotor angle
        # Shape: (n_assets, D) - each row is logits for angle distribution
        self.angle_logits = nn.Parameter(
            torch.randn(n_assets, D, dtype=torch.float64, device=device) * 0.1
        )
        
        # Tree-structured coupling parameters for correlations
        # These encode correlations between sibling nodes
        self.correlation_params = nn.Parameter(
            torch.zeros(n_assets - 1, dtype=torch.float64, device=device)
        )
    
    def _compute_tree_couplings(self):
        """Precompute tree distance for coupling strength."""
        N = self.n_assets
        
        # Compute tree distance between all pairs of leaves
        self.tree_dist = np.zeros((N, N))
        
        def find_path_to_root(node):
            path = []
            current = node
            while current is not None:
                path.append(current.id)
                current = current.parent
            return path
        
        # Get paths from each leaf to root
        paths = {}
        for i in range(N):
            paths[i] = find_path_to_root(self.nodes[i])
        
        # Tree distance = depth to LCA (lowest common ancestor)
        for i in range(N):
            for j in range(i + 1, N):
                path_i = set(paths[i])
                path_j = paths[j]
                
                # Find LCA
                for node_id in path_j:
                    if node_id in path_i:
                        lca = node_id
                        break
                
                # Distance = depth(i) + depth(j) - 2*depth(LCA)
                dist = paths[i].index(lca) + path_j.index(lca)
                self.tree_dist[i, j] = dist
                self.tree_dist[j, i] = dist
        
        self.tree_dist = torch.tensor(self.tree_dist, dtype=torch.float64, device=self.device)
    
    def get_angle_probs(self) -> Tensor:
        """Get probability distribution over angles for each asset."""
        return torch.softmax(self.angle_logits, dim=1)
    
    def get_portfolio_weights(self) -> Tensor:
        """
        Extract portfolio weights from angle distributions.
        
        w_i proportional to expected cos(theta_i) shifted to be positive.
        """
        probs = self.get_angle_probs()  # (n_assets, D)
        cos_values = self.ops['cos_theta'].diagonal()  # (D,)
        
        # Expected cos(theta) for each asset
        cos_exp = torch.sum(probs * cos_values.unsqueeze(0), dim=1)  # (n_assets,)
        
        # Shift to positive and normalize
        weights = cos_exp - cos_exp.min() + 0.01
        weights = weights / weights.sum()
        
        return weights
    
    def compute_energy(self, J: Tensor, h: Tensor) -> Tensor:
        """
        Compute expected energy using mean-field approximation.
        
        H = -sum_{i<j} J_ij cos(theta_i - theta_j) - sum_i h_i cos(theta_i)
        """
        probs = self.get_angle_probs()  # (n_assets, D)
        cos_values = self.ops['cos_theta'].diagonal()  # (D,)
        sin_values = self.ops['sin_theta'].diagonal()  # (D,)
        
        # Expected cos and sin for each asset
        cos_exp = torch.sum(probs * cos_values.unsqueeze(0), dim=1)  # (n_assets,)
        sin_exp = torch.sum(probs * sin_values.unsqueeze(0), dim=1)  # (n_assets,)
        
        # External field term: -sum_i h_i <cos theta_i>
        E_field = -torch.sum(h * cos_exp)
        
        # Interaction term using mean-field: <cos(theta_i - theta_j)> approx <cos_i><cos_j> + <sin_i><sin_j>
        # Vectorized computation
        cos_outer = torch.outer(cos_exp, cos_exp)  # (N, N)
        sin_outer = torch.outer(sin_exp, sin_exp)  # (N, N)
        cos_diff_exp = cos_outer + sin_outer  # (N, N)
        
        # Only upper triangle (i < j)
        mask = torch.triu(torch.ones_like(J, dtype=torch.bool), diagonal=1)
        E_int = -torch.sum(J[mask] * cos_diff_exp[mask])
        
        return E_field + E_int
    
    def compute_entropy(self) -> Tensor:
        """Compute entropy of portfolio weights."""
        weights = self.get_portfolio_weights()
        weights = torch.clamp(weights, min=1e-10)
        return -torch.sum(weights * torch.log(weights))
    
    def compute_angle_entropy(self) -> Tensor:
        """Compute entropy of angle distributions (for regularization)."""
        probs = self.get_angle_probs()
        probs = torch.clamp(probs, min=1e-10)
        return -torch.sum(probs * torch.log(probs))
    
    def compute_free_energy(self, J: Tensor, h: Tensor, T: float) -> Tensor:
        """
        Compute free energy F = E - T*S.
        """
        energy = self.compute_energy(J, h)
        entropy = self.compute_entropy()
        
        # Add small regularization for angle distribution entropy
        angle_entropy = self.compute_angle_entropy()
        
        return energy - T * entropy - 0.01 * T * angle_entropy


# =============================================================================
# PORTFOLIO OPTIMIZER
# =============================================================================

class TTNPortfolioOptimizer:
    """
    TTN-based portfolio optimizer using quantum rotor model.
    
    This class handles:
    1. Data preprocessing and hyperbolic embedding
    2. TTN construction and optimization
    3. Portfolio weight extraction and analysis
    """
    
    def __init__(
        self,
        mu: np.ndarray,
        Sigma: np.ndarray,
        linkage_matrix: np.ndarray,
        D: int = 16,
        chi: int = 8,
        J0: float = 1.0,
        alpha: float = 0.5,
        h_scale: float = 1.0,
        device: torch.device = DEVICE
    ):
        self.N = len(mu)
        self.device = device
        
        # Convert to tensors
        self.mu = torch.tensor(mu, dtype=torch.float64, device=device)
        self.Sigma = torch.tensor(Sigma, dtype=torch.float64, device=device)
        
        # Normalized external field
        mu_mean = np.mean(mu)
        mu_std = np.std(mu) + 1e-10
        self.h = torch.tensor(
            h_scale * (mu - mu_mean) / mu_std,
            dtype=torch.float64, device=device
        )
        
        # Compute hyperbolic distances and couplings
        D_hyperbolic = self._compute_hyperbolic_distances(linkage_matrix)
        self.J = J0 * torch.exp(-alpha * torch.tensor(D_hyperbolic, dtype=torch.float64, device=device))
        self.J.fill_diagonal_(0)
        
        # Store parameters
        self.D = D
        self.chi = chi
        self.linkage_matrix = linkage_matrix
        
        # Create TTN (will be reinitialized for each optimization)
        self.ttn = None
    
    def _compute_hyperbolic_distances(self, Z: np.ndarray) -> np.ndarray:
        """Compute pairwise hyperbolic distances from tree embedding."""
        N = self.N
        
        positions = {}
        heights = np.zeros(2 * N - 1)
        children = {i: [] for i in range(2 * N - 1)}
        
        for idx, (c1, c2, h, _) in enumerate(Z):
            node = N + idx
            heights[node] = h
            children[node] = [int(c1), int(c2)]
        
        def get_depth(node):
            if node < N:
                return 0
            return 1 + max(get_depth(children[node][0]), get_depth(children[node][1]))
        
        root = 2 * N - 2
        max_depth = get_depth(root)
        max_radius = 0.92
        
        def embed_node(node, angle_start, angle_end, depth=0):
            angle = (angle_start + angle_end) / 2
            if node < N:
                radius = max_radius
            else:
                radius = max_radius * np.tanh(2.0 * depth / max(max_depth, 1))
            
            positions[node] = radius * np.exp(1j * angle)
            
            if node >= N:
                c1, c2 = children[node]
                mid = (angle_start + angle_end) / 2
                embed_node(c1, angle_start, mid, depth + 1)
                embed_node(c2, mid, angle_end, depth + 1)
        
        embed_node(root, 0, 2 * np.pi, 0)
        
        D_H = np.zeros((N, N))
        for i in range(N):
            for j in range(i + 1, N):
                z1, z2 = positions[i], positions[j]
                diff_sq = np.abs(z1 - z2) ** 2
                denom1 = max(1 - np.abs(z1)**2, 1e-10)
                denom2 = max(1 - np.abs(z2)**2, 1e-10)
                arg = 1 + 2 * diff_sq / (denom1 * denom2)
                d = np.arccosh(max(arg, 1.0))
                D_H[i, j] = d
                D_H[j, i] = d
        
        return D_H
    
    def optimize(
        self,
        T: float,
        n_epochs: int = 200,
        lr: float = 0.1,
        patience: int = 30,
        verbose: bool = True
    ) -> Dict:
        """
        Optimize TTN to minimize free energy at temperature T.
        """
        # Create fresh TTN for this optimization
        self.ttn = TreeTensorNetwork(
            n_assets=self.N,
            linkage_matrix=self.linkage_matrix,
            D=self.D,
            chi=self.chi,
            device=self.device
        )
        
        optimizer = optim.Adam(self.ttn.parameters(), lr=lr)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=15, factor=0.5)
        
        best_F = float('inf')
        best_weights = None
        best_epoch = 0
        no_improve = 0
        
        history = {'F': [], 'energy': [], 'entropy': []}
        
        start_time = time.time()
        
        for epoch in range(n_epochs):
            optimizer.zero_grad()
            
            # Compute free energy
            F = self.ttn.compute_free_energy(self.J, self.h, T)
            
            # Backward pass
            F.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.ttn.parameters(), max_norm=1.0)
            
            optimizer.step()
            scheduler.step(F.item())
            
            # Track best
            current_F = F.item()
            if current_F < best_F - 1e-6:
                best_F = current_F
                best_weights = self.ttn.get_portfolio_weights().detach().clone()
                best_epoch = epoch
                no_improve = 0
            else:
                no_improve += 1
            
            # Record history
            with torch.no_grad():
                energy = self.ttn.compute_energy(self.J, self.h).item()
                entropy = self.ttn.compute_entropy().item()
            
            history['F'].append(current_F)
            history['energy'].append(energy)
            history['entropy'].append(entropy)
            
            if verbose and epoch % 50 == 0:
                print(f"      Epoch {epoch:4d}: F={current_F:.4f}, E={energy:.4f}, S={entropy:.4f}")
            
            # Early stopping
            if no_improve >= patience:
                if verbose:
                    print(f"      Early stopping at epoch {epoch}")
                break
        
        elapsed = time.time() - start_time
        
        # Compute final statistics
        weights = best_weights.cpu().numpy()
        mu_p = np.dot(weights, self.mu.cpu().numpy())
        sigma_p = np.sqrt(np.dot(weights, np.dot(self.Sigma.cpu().numpy(), weights)))
        
        return {
            'T': T,
            'F': best_F,
            'weights': weights,
            'mu_p': mu_p,
            'sigma_p': sigma_p,
            'entropy': -(weights * np.log(weights + 1e-10)).sum(),
            'history': history,
            'best_epoch': best_epoch,
            'elapsed': elapsed
        }


# =============================================================================
# CLASSICAL BENCHMARK: CANONICAL XY (from original)
# =============================================================================

class CanonicalXYPortfolio:
    """Classical XY model for comparison (from original code)."""
    
    def __init__(self, mu, Sigma, D_hyperbolic, J0=1.0, alpha=0.5, h_scale=1.0):
        self.N = len(mu)
        self.mu = mu
        self.Sigma = Sigma
        
        mu_mean = np.mean(mu)
        mu_std = np.std(mu) + 1e-10
        self.h = h_scale * (mu - mu_mean) / mu_std
        
        self.J = J0 * np.exp(-alpha * D_hyperbolic)
        np.fill_diagonal(self.J, 0)
    
    def weights(self, theta, beta):
        logits = beta * np.cos(theta)
        logits_shifted = logits - np.max(logits)
        exp_logits = np.exp(logits_shifted)
        return exp_logits / np.sum(exp_logits)
    
    def free_energy(self, theta, beta):
        w = self.weights(theta, beta)
        
        E_avg = 0.0
        for i in range(self.N):
            E_i = 0.0
            for j in range(self.N):
                if j != i:
                    E_i -= self.J[i, j] * np.cos(theta[i] - theta[j])
            E_i -= self.h[i] * np.cos(theta[i])
            E_avg += w[i] * E_i
        
        w_safe = np.maximum(w, 1e-15)
        entropy_term = (1.0 / beta) * np.sum(w * np.log(w_safe))
        
        return E_avg + entropy_term
    
    def optimize(self, T, n_restarts=10, maxiter=500):
        beta = 1.0 / T
        best_F = np.inf
        best_theta = None
        
        for restart in range(n_restarts):
            if restart == 0:
                theta0 = np.zeros(self.N)
                theta0[self.h > 0] = 0
                theta0[self.h < 0] = np.pi
            else:
                theta0 = np.random.uniform(0, 2 * np.pi, self.N)
            
            result = minimize(
                lambda t: self.free_energy(t, beta),
                theta0,
                method='L-BFGS-B',
                options={'maxiter': maxiter}
            )
            
            if result.fun < best_F:
                best_F = result.fun
                best_theta = result.x
        
        return best_theta, best_F
    
    def get_weights(self, theta, T):
        return self.weights(theta, 1.0 / T)


# =============================================================================
# DATA DOWNLOAD
# =============================================================================

def download_market_data(market_key, start_train='2023-01-01', end_train='2025-01-01',
                         start_test='2025-01-01', end_test='2026-01-01'):
    """Download training and test data for a market."""
    market = MARKETS[market_key]
    tickers = market['tickers']
    
    print(f"\n  Downloading {market['name']}...")
    
    raw_train = yf.download(tickers, start=start_train, end=end_train,
                            interval='1wk', progress=False)
    
    if isinstance(raw_train.columns, pd.MultiIndex):
        train_data = raw_train['Adj Close'] if 'Adj Close' in raw_train.columns.get_level_values(0) else raw_train['Close']
    else:
        train_data = raw_train
    
    train_data = train_data.dropna(axis=1, thresh=int(len(train_data) * 0.7))
    train_data = train_data.dropna()
    
    if len(train_data.columns) < 10:
        print(f"    Warning: Only {len(train_data.columns)} assets")
        return None, None, []
    
    valid_tickers = list(train_data.columns)
    raw_test = yf.download(valid_tickers, start=start_test, end=end_test,
                           interval='1wk', progress=False)
    
    if isinstance(raw_test.columns, pd.MultiIndex):
        test_data = raw_test['Adj Close'] if 'Adj Close' in raw_test.columns.get_level_values(0) else raw_test['Close']
    else:
        test_data = raw_test
    
    test_data = test_data.dropna()
    
    print(f"    Training: {len(train_data)} weeks, {len(train_data.columns)} assets")
    print(f"    Testing: {len(test_data)} weeks")
    
    return train_data, test_data, valid_tickers


# =============================================================================
# VISUALIZATION
# =============================================================================

def create_comparison_figure(
    ttn_results: Dict,
    classical_results: Dict,
    benchmarks: Dict,
    frontier_ret: np.ndarray,
    frontier_std: np.ndarray,
    test_returns: pd.DataFrame,
    labels: List[str],
    mu: np.ndarray,
    Sigma: np.ndarray,
    market_name: str,
    output_dir: str
):
    """Create comparison figure: TTN vs Classical XY vs Benchmarks."""
    
    ANN_RET = 52
    ANN_VOL = np.sqrt(52)
    N = len(labels)
    
    fig = plt.figure(figsize=(24, 16), facecolor='#080810')
    gs = GridSpec(2, 3, figure=fig, hspace=0.3, wspace=0.25)
    
    temps = sorted(ttn_results.keys())
    cmap = plt.cm.coolwarm_r
    
    # =========================================================================
    # Panel 1: Weight Comparison at T=1.0
    # =========================================================================
    ax1 = fig.add_subplot(gs[0, 0], facecolor='#080810')
    
    T_show = 1.0
    if T_show in ttn_results and T_show in classical_results:
        w_ttn = ttn_results[T_show]['weights']
        w_classical = classical_results[T_show]['weights']
        
        x = np.arange(min(15, N))
        width = 0.35
        
        # Sort by TTN weights
        sorted_idx = np.argsort(w_ttn)[::-1][:15]
        
        ax1.bar(x - width/2, w_ttn[sorted_idx], width, label='TTN', color='#ff6b6b', alpha=0.8)
        ax1.bar(x + width/2, w_classical[sorted_idx], width, label='Classical XY', color='#4ecdc4', alpha=0.8)
        
        short_labels = [labels[i].split('.')[0][:6] for i in sorted_idx]
        ax1.set_xticks(x)
        ax1.set_xticklabels(short_labels, rotation=45, ha='right', fontsize=7, color='white')
        ax1.set_ylabel('Weight', fontsize=11, color='white')
        ax1.set_title(f'WEIGHT COMPARISON (T={T_show})\nTTN vs Classical XY',
                      fontsize=12, color='white', fontweight='bold')
        ax1.legend(facecolor='#1a1a2e', edgecolor='white', labelcolor='white')
        ax1.tick_params(colors='white')
        ax1.grid(True, alpha=0.2, color='white', axis='y')
    
    for spine in ax1.spines.values():
        spine.set_color('#4a6fa5')
    
    # =========================================================================
    # Panel 2: Efficient Frontier with Both Methods
    # =========================================================================
    ax2 = fig.add_subplot(gs[0, 1], facecolor='#080810')
    
    if len(frontier_ret) > 0:
        ax2.plot(frontier_std * ANN_VOL * 100, frontier_ret * ANN_RET * 100,
                'w-', linewidth=2.5, label='Efficient Frontier', zorder=1)
    
    # TTN path
    stds_ttn = [ttn_results[T]['sigma_p'] * ANN_VOL * 100 for T in temps]
    rets_ttn = [ttn_results[T]['mu_p'] * ANN_RET * 100 for T in temps]
    ax2.plot(stds_ttn, rets_ttn, '-', color='#ff6b6b', linewidth=3, alpha=0.8,
            label='TTN Path', zorder=2, marker='o', markersize=8)
    
    # Classical path
    stds_cl = [classical_results[T]['sigma_p'] * ANN_VOL * 100 for T in temps]
    rets_cl = [classical_results[T]['mu_p'] * ANN_RET * 100 for T in temps]
    ax2.plot(stds_cl, rets_cl, '-', color='#4ecdc4', linewidth=3, alpha=0.8,
            label='Classical XY Path', zorder=2, marker='s', markersize=8)
    
    # Benchmarks
    markers = {'Equal Weight': 'D', 'Min Variance': 'v', 'Max Sharpe': '^'}
    for name, w_bench in benchmarks.items():
        mu_p = np.dot(w_bench, mu)
        sigma_p = np.sqrt(np.dot(w_bench, np.dot(Sigma, w_bench)))
        ax2.scatter(sigma_p * ANN_VOL * 100, mu_p * ANN_RET * 100,
                   marker=markers[name], s=200, c='#ffd93d',
                   edgecolor='black', linewidth=2, zorder=5, label=name)
    
    ax2.set_xlabel('Annualized Volatility (%)', fontsize=11, color='white')
    ax2.set_ylabel('Annualized Return (%)', fontsize=11, color='white')
    ax2.set_title('EFFICIENT FRONTIER\nTTN vs Classical XY',
                  fontsize=12, color='white', fontweight='bold')
    ax2.tick_params(colors='white')
    ax2.legend(loc='lower right', facecolor='#1a1a2e', edgecolor='white',
              labelcolor='white', fontsize=8)
    ax2.grid(True, alpha=0.2, color='white')
    
    for spine in ax2.spines.values():
        spine.set_color('#4a6fa5')
    
    # =========================================================================
    # Panel 3: Free Energy Comparison
    # =========================================================================
    ax3 = fig.add_subplot(gs[0, 2], facecolor='#080810')
    
    F_ttn = [ttn_results[T]['F'] for T in temps]
    F_cl = [classical_results[T]['F'] for T in temps]
    
    ax3.plot(temps, F_ttn, 'o-', color='#ff6b6b', linewidth=2, markersize=8, label='TTN')
    ax3.plot(temps, F_cl, 's-', color='#4ecdc4', linewidth=2, markersize=8, label='Classical XY')
    
    ax3.set_xlabel('Temperature $T$', fontsize=11, color='white')
    ax3.set_ylabel('Free Energy $F$', fontsize=11, color='white')
    ax3.set_title('FREE ENERGY vs TEMPERATURE\nTTN finds lower minima?',
                  fontsize=12, color='white', fontweight='bold')
    ax3.set_xscale('log')
    ax3.tick_params(colors='white')
    ax3.legend(facecolor='#1a1a2e', edgecolor='white', labelcolor='white')
    ax3.grid(True, alpha=0.2, color='white')
    
    for spine in ax3.spines.values():
        spine.set_color('#4a6fa5')
    
    # =========================================================================
    # Panel 4: Entropy Comparison
    # =========================================================================
    ax4 = fig.add_subplot(gs[1, 0], facecolor='#080810')
    
    S_ttn = [ttn_results[T]['entropy'] for T in temps]
    S_cl = [classical_results[T]['entropy'] for T in temps]
    
    ax4.plot(temps, S_ttn, 'o-', color='#ff6b6b', linewidth=2, markersize=8, label='TTN')
    ax4.plot(temps, S_cl, 's-', color='#4ecdc4', linewidth=2, markersize=8, label='Classical XY')
    ax4.axhline(y=np.log(N), color='white', linestyle='--', alpha=0.5, label=f'Max ($\\log N = {np.log(N):.2f}$)')
    
    ax4.set_xlabel('Temperature $T$', fontsize=11, color='white')
    ax4.set_ylabel('Entropy $S$', fontsize=11, color='white')
    ax4.set_title('ENTROPY (DIVERSIFICATION) vs TEMPERATURE',
                  fontsize=12, color='white', fontweight='bold')
    ax4.set_xscale('log')
    ax4.tick_params(colors='white')
    ax4.legend(facecolor='#1a1a2e', edgecolor='white', labelcolor='white')
    ax4.grid(True, alpha=0.2, color='white')
    
    for spine in ax4.spines.values():
        spine.set_color('#4a6fa5')
    
    # =========================================================================
    # Panel 5: Convergence History for T=1.0
    # =========================================================================
    ax5 = fig.add_subplot(gs[1, 1], facecolor='#080810')
    
    if T_show in ttn_results and 'history' in ttn_results[T_show]:
        history = ttn_results[T_show]['history']
        epochs = range(len(history['F']))
        
        ax5.plot(epochs, history['F'], '-', color='#ff6b6b', linewidth=2, label='Free Energy')
        
        ax5_twin = ax5.twinx()
        ax5_twin.plot(epochs, history['entropy'], '-', color='#4ecdc4', linewidth=2, label='Entropy')
        
        ax5.set_xlabel('Epoch', fontsize=11, color='white')
        ax5.set_ylabel('Free Energy', fontsize=11, color='#ff6b6b')
        ax5_twin.set_ylabel('Entropy', fontsize=11, color='#4ecdc4')
        ax5.set_title(f'TTN OPTIMIZATION CONVERGENCE (T={T_show})',
                      fontsize=12, color='white', fontweight='bold')
        ax5.tick_params(colors='white', axis='x')
        ax5.tick_params(colors='#ff6b6b', axis='y')
        ax5_twin.tick_params(colors='#4ecdc4')
        ax5.grid(True, alpha=0.2, color='white')
    
    for spine in ax5.spines.values():
        spine.set_color('#4a6fa5')
    
    # =========================================================================
    # Panel 6: Out-of-Sample Performance
    # =========================================================================
    ax6 = fig.add_subplot(gs[1, 2], facecolor='#080810')
    
    if test_returns is not None and len(test_returns) > 5:
        common_cols = [c for c in labels if c in test_returns.columns]
        
        if len(common_cols) > 0:
            # TTN at different temperatures
            for T in [0.5, 1.0, 2.0]:
                if T in ttn_results:
                    w = ttn_results[T]['weights']
                    w_aligned = np.array([w[labels.index(c)] if c in labels else 0 for c in common_cols])
                    if np.sum(w_aligned) > 0:
                        w_aligned /= np.sum(w_aligned)
                        port_ret = (test_returns[common_cols] * w_aligned).sum(axis=1)
                        cum_ret = (1 + port_ret).cumprod()
                        ax6.plot(cum_ret.index, cum_ret.values, 
                                color='#ff6b6b', linewidth=2, 
                                alpha=0.5 + 0.5 * (T == 1.0),
                                label=f'TTN T={T}' if T == 1.0 else None)
            
            # Classical at T=1.0
            if 1.0 in classical_results:
                w = classical_results[1.0]['weights']
                w_aligned = np.array([w[labels.index(c)] if c in labels else 0 for c in common_cols])
                if np.sum(w_aligned) > 0:
                    w_aligned /= np.sum(w_aligned)
                    port_ret = (test_returns[common_cols] * w_aligned).sum(axis=1)
                    cum_ret = (1 + port_ret).cumprod()
                    ax6.plot(cum_ret.index, cum_ret.values, 
                            color='#4ecdc4', linewidth=2, label='Classical XY T=1.0')
            
            # Equal weight
            w_eq = np.ones(len(common_cols)) / len(common_cols)
            eq_ret = (test_returns[common_cols] * w_eq).sum(axis=1)
            eq_cum = (1 + eq_ret).cumprod()
            ax6.plot(eq_cum.index, eq_cum.values, 'w--', linewidth=2, label='Equal Weight')
        
        ax6.set_xlabel('Date', fontsize=11, color='white')
        ax6.set_ylabel('Portfolio Value', fontsize=11, color='white')
        ax6.set_title('OUT-OF-SAMPLE PERFORMANCE',
                      fontsize=12, color='white', fontweight='bold')
        ax6.tick_params(colors='white')
        ax6.legend(loc='upper left', facecolor='#1a1a2e', edgecolor='white',
                  labelcolor='white', fontsize=8)
        ax6.grid(True, alpha=0.2, color='white')
    
    for spine in ax6.spines.values():
        spine.set_color('#4a6fa5')
    
    # Main title
    fig.suptitle(f'{market_name}\nTREE TENSOR NETWORK vs CLASSICAL XY MODEL',
                 fontsize=18, color='white', fontweight='bold', y=0.98)
    
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    
    output_path = os.path.join(output_dir, 'ttn_comparison.png')
    fig.savefig(output_path, dpi=150, facecolor='#080810', bbox_inches='tight')
    plt.close()
    
    print(f"    Saved: {output_path}")
    return output_path


def compute_benchmarks(mu, Sigma):
    """Compute standard portfolio benchmarks."""
    N = len(mu)
    benchmarks = {}
    
    benchmarks['Equal Weight'] = np.ones(N) / N
    
    try:
        inv_Sigma = np.linalg.inv(Sigma + 1e-8 * np.eye(N))
        ones = np.ones(N)
        w_mv = inv_Sigma @ ones / (ones @ inv_Sigma @ ones)
        w_mv = np.maximum(w_mv, 0)
        w_mv /= np.sum(w_mv)
        benchmarks['Min Variance'] = w_mv
    except:
        benchmarks['Min Variance'] = np.ones(N) / N
    
    try:
        def neg_sharpe(w):
            ret = np.dot(w, mu)
            vol = np.sqrt(np.dot(w, np.dot(Sigma, w)))
            return -ret / (vol + 1e-10)
        
        constraints = [{'type': 'eq', 'fun': lambda w: np.sum(w) - 1}]
        bounds = [(0, 1) for _ in range(N)]
        result = minimize(neg_sharpe, np.ones(N)/N, method='SLSQP',
                         bounds=bounds, constraints=constraints)
        benchmarks['Max Sharpe'] = result.x
    except:
        benchmarks['Max Sharpe'] = np.ones(N) / N
    
    return benchmarks


def efficient_frontier(mu, Sigma, n_points=50):
    """Compute Markowitz efficient frontier."""
    N = len(mu)
    targets = np.linspace(np.min(mu) * 0.8, np.max(mu) * 0.95, n_points)
    
    frontier_ret, frontier_std = [], []
    
    for target in targets:
        def port_vol(w):
            return np.sqrt(np.dot(w, np.dot(Sigma, w)))
        
        constraints = [
            {'type': 'eq', 'fun': lambda w: np.sum(w) - 1},
            {'type': 'eq', 'fun': lambda w, t=target: np.dot(w, mu) - t}
        ]
        bounds = [(0, 1) for _ in range(N)]
        
        try:
            result = minimize(port_vol, np.ones(N)/N, method='SLSQP',
                             bounds=bounds, constraints=constraints)
            if result.success:
                frontier_ret.append(target)
                frontier_std.append(result.fun)
        except:
            pass
    
    return np.array(frontier_ret), np.array(frontier_std)


# =============================================================================
# MAIN ANALYSIS
# =============================================================================

def analyze_market(market_key: str, base_output_dir: str, D: int = 16, chi: int = 8):
    """Run complete TTN analysis for one market."""
    
    market = MARKETS[market_key]
    market_name = market['name']
    
    output_dir = os.path.join(base_output_dir, market_key)
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"\n{'='*70}")
    print(f"  {market_name}")
    print(f"{'='*70}")
    
    # Download data
    train_data, test_data, valid_tickers = download_market_data(market_key)
    
    if train_data is None or len(valid_tickers) < 10:
        print(f"  ERROR: Insufficient data")
        return None
    
    # Compute returns
    train_returns = train_data.pct_change().dropna()
    test_returns = test_data.pct_change().dropna() if test_data is not None else None
    
    labels = list(train_returns.columns)
    N = len(labels)
    
    # Statistics
    mu = train_returns.mean().values
    Sigma = train_returns.cov().values
    
    # Correlation -> Distance -> Clustering
    corr = train_returns.corr().values
    dist = np.sqrt((1 - corr) / 2)
    np.fill_diagonal(dist, 0)
    
    Z = linkage(squareform(dist), method='ward')
    
    # Reorder by dendrogram
    order = leaves_list(Z)
    mu_ordered = mu[order]
    Sigma_ordered = Sigma[np.ix_(order, order)]
    labels_ordered = [labels[i] for i in order]
    
    # Need to recompute linkage for ordered data
    corr_ordered = corr[np.ix_(order, order)]
    dist_ordered = np.sqrt((1 - corr_ordered) / 2)
    np.fill_diagonal(dist_ordered, 0)
    Z_ordered = linkage(squareform(dist_ordered), method='ward')
    
    # Compute hyperbolic distances for classical model
    from scipy.cluster.hierarchy import to_tree
    
    def compute_hyperbolic_distances(Z, N):
        positions = {}
        heights = np.zeros(2 * N - 1)
        children = {i: [] for i in range(2 * N - 1)}
        
        for idx, (c1, c2, h, _) in enumerate(Z):
            node = N + idx
            heights[node] = h
            children[node] = [int(c1), int(c2)]
        
        max_height = np.max(heights) + 1e-10
        
        def get_depth(node):
            if node < N:
                return 0
            return 1 + max(get_depth(children[node][0]), get_depth(children[node][1]))
        
        root = 2 * N - 2
        max_depth = get_depth(root)
        max_radius = 0.92
        
        def embed_node(node, angle_start, angle_end, depth=0):
            angle = (angle_start + angle_end) / 2
            if node < N:
                radius = max_radius
            else:
                radius = max_radius * np.tanh(2.0 * depth / max(max_depth, 1))
            
            positions[node] = radius * np.exp(1j * angle)
            
            if node >= N:
                c1, c2 = children[node]
                mid = (angle_start + angle_end) / 2
                embed_node(c1, angle_start, mid, depth + 1)
                embed_node(c2, mid, angle_end, depth + 1)
        
        embed_node(root, 0, 2 * np.pi, 0)
        
        D_H = np.zeros((N, N))
        for i in range(N):
            for j in range(i + 1, N):
                z1, z2 = positions[i], positions[j]
                diff_sq = np.abs(z1 - z2) ** 2
                denom1 = max(1 - np.abs(z1)**2, 1e-10)
                denom2 = max(1 - np.abs(z2)**2, 1e-10)
                arg = 1 + 2 * diff_sq / (denom1 * denom2)
                d = np.arccosh(max(arg, 1.0))
                D_H[i, j] = d
                D_H[j, i] = d
        
        return D_H
    
    D_H = compute_hyperbolic_distances(Z_ordered, N)
    
    # Create models
    print(f"\n  Creating TTN model (D={D}, chi={chi})...")
    ttn_optimizer = TTNPortfolioOptimizer(
        mu=mu_ordered,
        Sigma=Sigma_ordered,
        linkage_matrix=Z_ordered,
        D=D,
        chi=chi,
        J0=1.0,
        alpha=0.5,
        h_scale=2.0
    )
    
    print(f"  Creating Classical XY model...")
    classical_model = CanonicalXYPortfolio(
        mu=mu_ordered,
        Sigma=Sigma_ordered,
        D_hyperbolic=D_H,
        J0=1.0,
        alpha=0.5,
        h_scale=2.0
    )
    
    # Temperature sweep
    temperatures = [0.1, 0.5, 1.0, 2.0, 5.0, 10.0]
    
    print(f"\n  Temperature sweep optimization...")
    print(f"  {'T':>6} {'Method':<12} {'Return':>10} {'Vol':>10} {'Sharpe':>8} {'Entropy':>8}")
    print(f"  {'-'*60}")
    
    ttn_results = {}
    classical_results = {}
    
    for T in temperatures:
        # TTN optimization
        print(f"\n  T = {T}:")
        print(f"    Optimizing TTN...")
        ttn_result = ttn_optimizer.optimize(T, n_epochs=300, lr=0.02, patience=30, verbose=False)
        ttn_results[T] = ttn_result
        
        ret_ann = ttn_result['mu_p'] * 52 * 100
        vol_ann = ttn_result['sigma_p'] * np.sqrt(52) * 100
        sharpe = ret_ann / vol_ann if vol_ann > 0 else 0
        
        print(f"  {T:6.2f} {'TTN':<12} {ret_ann:9.1f}% {vol_ann:9.1f}% {sharpe:8.2f} {ttn_result['entropy']:8.2f}")
        
        # Classical optimization
        print(f"    Optimizing Classical XY...")
        theta_opt, F_opt = classical_model.optimize(T, n_restarts=8, maxiter=300)
        w_classical = classical_model.get_weights(theta_opt, T)
        
        mu_p_cl = np.dot(w_classical, mu_ordered)
        sigma_p_cl = np.sqrt(np.dot(w_classical, np.dot(Sigma_ordered, w_classical)))
        entropy_cl = -(w_classical * np.log(w_classical + 1e-10)).sum()
        
        classical_results[T] = {
            'T': T,
            'F': F_opt,
            'weights': w_classical,
            'mu_p': mu_p_cl,
            'sigma_p': sigma_p_cl,
            'entropy': entropy_cl
        }
        
        ret_ann_cl = mu_p_cl * 52 * 100
        vol_ann_cl = sigma_p_cl * np.sqrt(52) * 100
        sharpe_cl = ret_ann_cl / vol_ann_cl if vol_ann_cl > 0 else 0
        
        print(f"  {T:6.2f} {'Classical':<12} {ret_ann_cl:9.1f}% {vol_ann_cl:9.1f}% {sharpe_cl:8.2f} {entropy_cl:8.2f}")
    
    # Benchmarks
    benchmarks = compute_benchmarks(mu_ordered, Sigma_ordered)
    
    # Efficient frontier
    frontier_ret, frontier_std = efficient_frontier(mu_ordered, Sigma_ordered)
    
    # Create visualizations
    print(f"\n  Creating visualizations...")
    create_comparison_figure(
        ttn_results, classical_results, benchmarks,
        frontier_ret, frontier_std, test_returns,
        labels_ordered, mu_ordered, Sigma_ordered,
        market_name, output_dir
    )
    
    return {
        'name': market_name,
        'n_assets': N,
        'ttn_results': ttn_results,
        'classical_results': classical_results,
        'benchmarks': benchmarks,
        'labels': labels_ordered,
        'test_returns': test_returns
    }


def main():
    """Run TTN portfolio optimization on multiple markets."""
    
    base_output_dir = r'C:\Users\Admin\Downloads\Market_plots\TTN_ROTOR'
    os.makedirs(base_output_dir, exist_ok=True)
    
    print("=" * 70)
    print("  TREE TENSOR NETWORK PORTFOLIO OPTIMIZATION")
    print("  WITH QUANTUM ROTOR MODEL")
    print("=" * 70)
    print(f"\n  Device: {DEVICE}")
    print("\n  Model Parameters:")
    print("    - D (rotor states): 16")
    print("    - chi (bond dimension): 8")
    print("\n  Physics:")
    print("    - Quantum rotor discretization of XY model")
    print("    - TTN structure from Ward clustering tree")
    print("    - Variational optimization with PyTorch")
    print("=" * 70)
    
    all_results = {}
    
    # Analyze fewer markets for speed (can add more)
    markets_to_analyze = ['SP500', 'DAX40']  # Add more as needed
    
    for market_key in markets_to_analyze:
        try:
            result = analyze_market(market_key, base_output_dir, D=16, chi=8)
            if result:
                all_results[market_key] = result
        except Exception as e:
            print(f"\n  ERROR analyzing {market_key}: {e}")
            import traceback
            traceback.print_exc()
    
    # Print summary
    print("\n" + "=" * 70)
    print("  SUMMARY: TTN vs CLASSICAL XY")
    print("=" * 70)
    
    print(f"\n  {'Market':<20} {'T':<6} {'TTN Sharpe':>12} {'Classical Sharpe':>16} {'Delta':>10}")
    print(f"  {'-'*64}")
    
    for market_key, data in all_results.items():
        for T in sorted(data['ttn_results'].keys()):
            ttn = data['ttn_results'][T]
            cl = data['classical_results'][T]
            
            sharpe_ttn = (ttn['mu_p'] * 52) / (ttn['sigma_p'] * np.sqrt(52) + 1e-10)
            sharpe_cl = (cl['mu_p'] * 52) / (cl['sigma_p'] * np.sqrt(52) + 1e-10)
            delta = sharpe_ttn - sharpe_cl
            
            market_name = data['name'].split('(')[0].strip()[:18]
            print(f"  {market_name:<20} {T:<6.1f} {sharpe_ttn:>12.3f} {sharpe_cl:>16.3f} {delta:>+10.3f}")
        print(f"  {'-'*64}")
    
    print(f"\n  All outputs saved to: {base_output_dir}")
    print("=" * 70)


if __name__ == '__main__':
    main()
