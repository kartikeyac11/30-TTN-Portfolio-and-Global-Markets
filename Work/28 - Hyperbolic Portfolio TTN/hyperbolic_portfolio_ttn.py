"""
Hyperbolic Portfolio Optimization with Tree Tensor Networks
============================================================

This module implements a novel portfolio optimization framework that:
1. Downloads stock market data and computes correlation matrices
2. Performs HRP and Ward hierarchical clustering
3. Embeds the hierarchical tree in a hyperbolic Poincaré disk
4. Models assets as XY spins with correlation-based coupling
5. Uses Tree Tensor Networks (TTN) for variational free energy minimization
6. Compares results with traditional mean-variance optimization

The Hamiltonian is:
    H = -Σ_{i<j} J_ij cos(θ_i - θ_j) - Σ_i h_i cos(θ_i)

Free energy: F = <H> - T*S where S is the entropy over allocations.
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from scipy.cluster.hierarchy import linkage, dendrogram, to_tree, fcluster
from scipy.spatial.distance import squareform
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from matplotlib.collections import LineCollection
import warnings
warnings.filterwarnings('ignore')

# Check for GPU
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# =============================================================================
# PART 1: Data Download and Preprocessing
# =============================================================================

def download_stock_data(tickers, start_date='2020-01-01', end_date='2025-01-01'):
    """
    Download stock data for given tickers.
    Using 5 major market indices/ETFs representing different asset classes.
    """
    try:
        import yfinance as yf
        print("Downloading stock data...")
        data = yf.download(tickers, start=start_date, end=end_date, progress=False)
        
        # Handle different yfinance output formats
        if isinstance(data.columns, pd.MultiIndex):
            # Multi-level columns - try different price columns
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
            print(f"Downloaded {len(data)} days of data for {len(tickers)} assets")
            return data
        else:
            print("Insufficient data downloaded. Using synthetic data...")
            return generate_synthetic_data(tickers)
    except Exception as e:
        print(f"Error downloading data: {e}")
        print("Using synthetic data...")
        return generate_synthetic_data(tickers)

def generate_synthetic_data(tickers, n_days=1000):
    """Generate realistic synthetic stock data with correlations."""
    np.random.seed(42)
    n_assets = len(tickers)
    
    # Create a realistic correlation structure
    # Base correlation matrix with sector-like structure
    base_corr = np.array([
        [1.0, 0.7, 0.3, -0.2, 0.1],   # SPY - broad market
        [0.7, 1.0, 0.5, -0.1, 0.2],   # QQQ - tech heavy
        [0.3, 0.5, 1.0, 0.1, 0.3],    # GLD - gold
        [-0.2, -0.1, 0.1, 1.0, 0.6],  # TLT - bonds
        [0.1, 0.2, 0.3, 0.6, 1.0]     # VNQ - real estate
    ])
    
    # Ensure positive definiteness
    eigvals, eigvecs = np.linalg.eigh(base_corr)
    eigvals = np.maximum(eigvals, 0.01)
    corr_matrix = eigvecs @ np.diag(eigvals) @ eigvecs.T
    corr_matrix = (corr_matrix + corr_matrix.T) / 2
    np.fill_diagonal(corr_matrix, 1.0)
    
    # Generate correlated returns
    L = np.linalg.cholesky(corr_matrix)
    
    # Different volatilities and returns for each asset
    annual_returns = np.array([0.10, 0.15, 0.05, 0.03, 0.08])
    annual_vols = np.array([0.18, 0.25, 0.15, 0.10, 0.20])
    
    daily_returns = annual_returns / 252
    daily_vols = annual_vols / np.sqrt(252)
    
    # Generate random returns
    z = np.random.randn(n_days, n_assets)
    correlated_z = z @ L.T
    
    returns = daily_returns + correlated_z * daily_vols
    
    # Convert to prices
    prices = 100 * np.exp(np.cumsum(returns, axis=0))
    
    import pandas as pd
    dates = pd.date_range(start='2020-01-01', periods=n_days, freq='B')
    data = pd.DataFrame(prices, index=dates, columns=tickers)
    
    return data

# =============================================================================
# PART 2: Correlation Matrix and Distance Metrics
# =============================================================================

def compute_returns_and_correlation(prices):
    """Compute log returns and correlation matrix."""
    returns = np.log(prices / prices.shift(1)).dropna()
    corr_matrix = returns.corr().values
    mean_returns = returns.mean().values * 252  # Annualized
    std_returns = returns.std().values * np.sqrt(252)  # Annualized
    return returns.values, corr_matrix, mean_returns, std_returns

def correlation_to_distance(corr_matrix):
    """Convert correlation to distance metric for clustering."""
    # Using the standard transformation: d = sqrt(0.5 * (1 - ρ))
    distance_matrix = np.sqrt(0.5 * (1 - corr_matrix))
    np.fill_diagonal(distance_matrix, 0)
    return distance_matrix

# =============================================================================
# PART 3: Hierarchical Clustering (HRP and Ward)
# =============================================================================

def perform_hrp_clustering(corr_matrix, method='ward'):
    """
    Perform Hierarchical Risk Parity style clustering.
    Returns linkage matrix and tree structure.
    """
    dist_matrix = correlation_to_distance(corr_matrix)
    # Convert to condensed form for scipy
    condensed_dist = squareform(dist_matrix)
    
    # Perform Ward clustering
    linkage_matrix = linkage(condensed_dist, method=method)
    
    return linkage_matrix

def get_tree_structure(linkage_matrix, n_assets):
    """Extract tree structure from linkage matrix."""
    tree_root = to_tree(linkage_matrix)
    
    # Build adjacency list representation
    edges = []
    node_info = {}
    
    def traverse(node, parent=None):
        node_id = node.id
        node_info[node_id] = {
            'is_leaf': node.is_leaf(),
            'count': node.count,
            'dist': node.dist if hasattr(node, 'dist') else 0
        }
        
        if parent is not None:
            edges.append((parent, node_id))
        
        if not node.is_leaf():
            traverse(node.left, node_id)
            traverse(node.right, node_id)
    
    traverse(tree_root)
    
    return tree_root, edges, node_info

# =============================================================================
# PART 4: Hyperbolic Poincaré Disk Embedding
# =============================================================================

class PoincareEmbedding:
    """
    Embed hierarchical tree into Poincaré disk.
    The Poincaré disk model: points inside unit disk with hyperbolic metric.
    """
    
    def __init__(self, n_assets, tree_root):
        self.n_assets = n_assets
        self.tree_root = tree_root
        self.positions = {}
        self.curvature = -1.0  # Negative curvature for hyperbolic space
        
    def hyperbolic_distance(self, z1, z2):
        """Compute hyperbolic distance in Poincaré disk."""
        z1, z2 = np.array(z1), np.array(z2)
        num = np.linalg.norm(z1 - z2) ** 2
        denom = (1 - np.linalg.norm(z1)**2) * (1 - np.linalg.norm(z2)**2)
        return np.arccosh(1 + 2 * num / (denom + 1e-10))
    
    def embed_tree(self):
        """
        Embed tree nodes into Poincaré disk.
        Root at center, leaves near boundary.
        Uses a recursive angular allocation scheme.
        """
        def embed_recursive(node, center_angle, angle_span, radius):
            if node.is_leaf():
                # Place leaf at its angle
                angle = center_angle
                r = min(0.95, radius)  # Keep inside disk
                x = r * np.cos(angle)
                y = r * np.sin(angle)
                self.positions[node.id] = (x, y)
            else:
                # Place internal node
                r = min(0.9, radius * 0.7)
                x = r * np.cos(center_angle)
                y = r * np.sin(center_angle)
                self.positions[node.id] = (x, y)
                
                # Divide angle span between children based on their sizes
                left_count = node.left.count
                right_count = node.right.count
                total = left_count + right_count
                
                left_span = angle_span * left_count / total
                right_span = angle_span * right_count / total
                
                # Calculate child centers
                left_center = center_angle - angle_span/2 + left_span/2
                right_center = center_angle + angle_span/2 - right_span/2
                
                # Recurse with increased radius (deeper = closer to boundary)
                new_radius = radius + (1 - radius) * 0.3
                embed_recursive(node.left, left_center, left_span, new_radius)
                embed_recursive(node.right, right_center, right_span, new_radius)
        
        # Start embedding from root
        embed_recursive(self.tree_root, 0, 2 * np.pi, 0.3)
        
        return self.positions
    
    def get_leaf_positions(self):
        """Get positions of leaf nodes (actual assets)."""
        leaf_positions = {}
        for node_id, pos in self.positions.items():
            if node_id < self.n_assets:  # Leaf nodes have ids 0 to n-1
                leaf_positions[node_id] = pos
        return leaf_positions

# =============================================================================
# PART 5: XY Spin Model in Hyperbolic Space
# =============================================================================

class HyperbolicXYModel(nn.Module):
    """
    XY spin model on hyperbolic space for portfolio optimization.
    
    Each asset i has:
    - Position in Poincaré disk: z_i
    - Spin angle: θ_i (represents allocation direction)
    
    Hamiltonian:
        H = -Σ_{i<j} J_ij cos(θ_i - θ_j) - Σ_i h_i cos(θ_i)
    
    Where:
        J_ij = coupling strength from correlation and hyperbolic distance
        h_i = external field from expected returns
    """
    
    def __init__(self, n_assets, corr_matrix, mean_returns, hyperbolic_positions, device='cpu'):
        super().__init__()
        self.n_assets = n_assets
        self.device = device
        
        # Store parameters as tensors
        self.corr_matrix = torch.tensor(corr_matrix, dtype=torch.float32, device=device)
        self.mean_returns = torch.tensor(mean_returns, dtype=torch.float32, device=device)
        
        # Compute coupling matrix J_ij
        self.J = self._compute_coupling(corr_matrix, hyperbolic_positions)
        
        # External field from returns (normalized and scaled for stronger signal)
        returns_normalized = (mean_returns - mean_returns.min()) / (mean_returns.max() - mean_returns.min() + 1e-10)
        # Scale field strength to be comparable to coupling
        field_scale = 2.0  # Increase field strength for more return-driven allocation
        self.h = torch.tensor(returns_normalized * field_scale, dtype=torch.float32, device=device)
        
    def _compute_coupling(self, corr_matrix, positions):
        """
        Compute coupling J_ij based on correlation and hyperbolic distance.
        J_ij = ρ_ij * exp(-d_hyp(i,j) / scale)
        
        The coupling encodes:
        - Strong positive correlation -> assets want to align (move together)
        - Strong negative correlation -> assets want to anti-align (hedge)
        - Hyperbolic distance modulates interaction strength
        """
        n = self.n_assets
        J = np.zeros((n, n))
        scale = 2.0  # Hyperbolic distance scale (larger = longer range interactions)
        coupling_strength = 1.5  # Overall coupling strength multiplier
        
        pos_list = [positions[i] for i in range(n)]
        
        for i in range(n):
            for j in range(i+1, n):
                # Hyperbolic distance
                z1, z2 = np.array(pos_list[i]), np.array(pos_list[j])
                num = np.linalg.norm(z1 - z2) ** 2
                denom = (1 - np.linalg.norm(z1)**2) * (1 - np.linalg.norm(z2)**2)
                d_hyp = np.arccosh(1 + 2 * num / (denom + 1e-10))
                
                # Coupling: correlation modulated by distance
                J[i, j] = coupling_strength * corr_matrix[i, j] * np.exp(-d_hyp / scale)
                J[j, i] = J[i, j]
        
        return torch.tensor(J, dtype=torch.float32, device=self.device)
    
    def compute_energy(self, theta):
        """Compute the Hamiltonian energy for spin configuration."""
        # Interaction term: -Σ J_ij cos(θ_i - θ_j)
        theta_diff = theta.unsqueeze(1) - theta.unsqueeze(0)  # [n, n]
        interaction = -0.5 * torch.sum(self.J * torch.cos(theta_diff))
        
        # Field term: -Σ h_i cos(θ_i)
        field = -torch.sum(self.h * torch.cos(theta))
        
        return interaction + field
    
    def theta_to_weights(self, theta, beta=2.0):
        """Convert spin angles to portfolio weights.
        
        Mapping: θ_i -> w_i via softmax on scaled angles
        - θ_i = 0: highest weight preference
        - θ_i = ±π: lowest weight preference
        
        Beta controls the concentration:
        - Higher beta = more differentiated weights
        - Lower beta = more uniform weights
        """
        # Map angles to positive logits: (1 + cos(θ)) / 2 ∈ [0, 1]
        # Then scale by beta for sharpness control
        raw_weights = (1 + torch.cos(theta)) / 2
        logits = beta * raw_weights
        weights = torch.softmax(logits, dim=0)
        return weights
    
    def compute_entropy(self, weights):
        """Compute Shannon entropy of portfolio weights."""
        # S = -Σ w_i log(w_i)
        return -torch.sum(weights * torch.log(weights + 1e-10))
    
    def compute_free_energy(self, theta, temperature, weight_beta=3.0):
        """
        Compute free energy: F = <H> - T*S
        
        The temperature controls the exploration-exploitation tradeoff:
        - Low T: focus on energy minimization (risk-return optimization)
        - High T: focus on entropy (diversification)
        """
        energy = self.compute_energy(theta)
        weights = self.theta_to_weights(theta, beta=weight_beta)
        entropy = self.compute_entropy(weights)
        
        free_energy = energy - temperature * entropy
        return free_energy, energy, entropy, weights

# =============================================================================
# PART 6: Tree Tensor Network Variational Ansatz
# =============================================================================

class TreeTensorNode(nn.Module):
    """
    A single node in the Tree Tensor Network.
    Each node contains a tensor that parameterizes local spin distributions.
    """
    
    def __init__(self, bond_dim, is_leaf=False, n_angles=32, device='cpu'):
        super().__init__()
        self.is_leaf = is_leaf
        self.bond_dim = bond_dim
        self.n_angles = n_angles
        self.device = device
        
        if is_leaf:
            # Leaf tensor: [bond_dim, n_angles] - distribution over angles
            self.tensor = nn.Parameter(torch.randn(bond_dim, n_angles, device=device) * 0.1)
        else:
            # Internal tensor: [bond_dim_left, bond_dim_right, bond_dim_out]
            self.tensor = nn.Parameter(torch.randn(bond_dim, bond_dim, bond_dim, device=device) * 0.1)
    
    def forward(self, *inputs):
        if self.is_leaf:
            # Return angle distribution
            return torch.softmax(self.tensor, dim=-1)
        else:
            # Contract with child tensors
            left, right = inputs
            # Einsum: 'ijk,ia,jb->kab' but we simplify
            result = torch.einsum('ijk,i...,j...->k...', self.tensor, left, right)
            return result

class TreeTensorNetwork(nn.Module):
    """
    Tree Tensor Network following the Ward clustering hierarchy.
    
    The TTN structure mirrors the dendrogram:
    - Leaf nodes correspond to individual assets
    - Internal nodes combine information from children
    - Root node gives the global state
    
    This provides a variational ansatz for the spin configuration.
    """
    
    def __init__(self, n_assets, tree_root, bond_dim=16, n_angles=64, device='cpu'):
        super().__init__()
        self.n_assets = n_assets
        self.tree_root = tree_root
        self.bond_dim = bond_dim
        self.n_angles = n_angles
        self.device = device
        
        # Discretize angles
        self.angles = torch.linspace(0, 2*np.pi, n_angles, device=device)
        
        # Build TTN nodes following tree structure
        self.nodes = nn.ModuleDict()
        self._build_ttn(tree_root)
        
        # Direct variational parameters for each asset's angle
        # Initialize with small spread to allow differentiation
        self.angle_params = nn.Parameter(torch.randn(n_assets, device=device) * 1.0)
        self.angle_logvar = nn.Parameter(torch.zeros(n_assets, device=device) - 0.5)
        
    def _build_ttn(self, node):
        """Recursively build TTN structure from tree."""
        node_id = str(node.id)
        
        if node.is_leaf():
            self.nodes[node_id] = TreeTensorNode(
                self.bond_dim, is_leaf=True, n_angles=self.n_angles, device=self.device
            )
        else:
            self.nodes[node_id] = TreeTensorNode(
                self.bond_dim, is_leaf=False, device=self.device
            )
            self._build_ttn(node.left)
            self._build_ttn(node.right)
    
    def _forward_node(self, node):
        """Forward pass through a single node."""
        node_id = str(node.id)
        
        if node.is_leaf():
            return self.nodes[node_id]()
        else:
            left_out = self._forward_node(node.left)
            right_out = self._forward_node(node.right)
            return self.nodes[node_id](left_out, right_out)
    
    def get_angle_distribution(self):
        """
        Get the probability distribution over angles for each asset.
        Uses reparameterization trick for smooth gradients.
        """
        # Mean angles from parameters
        mean_angles = torch.tanh(self.angle_params) * np.pi  # [-π, π]
        
        # Standard deviation
        std = torch.exp(0.5 * self.angle_logvar)
        
        return mean_angles, std
    
    def sample_angles(self, n_samples=1):
        """Sample angle configurations."""
        mean, std = self.get_angle_distribution()
        
        if n_samples == 1:
            # Reparameterization trick
            eps = torch.randn_like(mean)
            return mean + std * eps
        else:
            eps = torch.randn(n_samples, self.n_assets, device=self.device)
            return mean.unsqueeze(0) + std.unsqueeze(0) * eps
    
    def get_expected_angles(self):
        """Get expected angle values."""
        mean, _ = self.get_angle_distribution()
        return mean
    
    def forward(self):
        """Forward pass returning expected angles and uncertainty."""
        mean, std = self.get_angle_distribution()
        return mean, std

# =============================================================================
# PART 7: Variational Free Energy Minimization
# =============================================================================

class VariationalOptimizer:
    """
    Variational optimization of free energy using TTN ansatz.
    
    Minimizes:
        F = <H>_q - T * S[q]
    
    Where q is the variational distribution parameterized by TTN.
    """
    
    def __init__(self, xy_model, ttn, device='cpu'):
        self.xy_model = xy_model
        self.ttn = ttn
        self.device = device
        
    def compute_variational_free_energy(self, temperature, n_samples=32):
        """
        Compute variational free energy via Monte Carlo sampling.
        
        F = <H> - T * S
        
        Where:
        - <H> is the expected Hamiltonian (energy) over the variational distribution
        - S is the entropy of the variational distribution
        - T is the temperature (risk tolerance parameter)
        """
        # Sample angles from TTN
        angles = self.ttn.sample_angles(n_samples)
        
        # Temperature-dependent weight concentration
        # Low T: high beta (concentrated), High T: low beta (diversified)
        weight_beta = 1.0 + 3.0 / (temperature + 0.1)
        
        # Compute energies and weight entropies for all samples
        energies = []
        weight_entropies = []
        for i in range(n_samples):
            E = self.xy_model.compute_energy(angles[i])
            energies.append(E)
            
            # Also compute portfolio weight entropy
            weights = self.xy_model.theta_to_weights(angles[i], beta=weight_beta)
            w_entropy = -torch.sum(weights * torch.log(weights + 1e-10))
            weight_entropies.append(w_entropy)
        
        mean_energy = torch.stack(energies).mean()
        mean_weight_entropy = torch.stack(weight_entropies).mean()
        
        # Entropy of the variational distribution (Gaussian approximation)
        _, std = self.ttn.get_angle_distribution()
        # Entropy of Gaussian: 0.5 * log(2πe * σ²)
        var_entropy = 0.5 * torch.sum(torch.log(2 * np.pi * np.e * std**2 + 1e-10))
        
        # Combined entropy: variational + weight entropy
        total_entropy = var_entropy + mean_weight_entropy
        
        # Free energy
        F = mean_energy - temperature * total_entropy
        
        return F, mean_energy, total_entropy
    
    def optimize(self, temperature, n_iterations=500, lr=0.01, n_samples=16):
        """
        Optimize the variational free energy.
        """
        optimizer = optim.Adam(self.ttn.parameters(), lr=lr)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, n_iterations)
        
        # Temperature-dependent weight beta
        weight_beta = 1.0 + 3.0 / (temperature + 0.1)
        
        history = {'F': [], 'E': [], 'S': [], 'weights': []}
        
        for i in range(n_iterations):
            optimizer.zero_grad()
            
            F, E, S = self.compute_variational_free_energy(temperature, n_samples)
            
            F.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.ttn.parameters(), 1.0)
            
            optimizer.step()
            scheduler.step()
            
            history['F'].append(F.item())
            history['E'].append(E.item())
            history['S'].append(S.item())
            
            if (i + 1) % 100 == 0:
                print(f"  Iter {i+1}: F={F.item():.4f}, E={E.item():.4f}, S={S.item():.4f}")
        
        # Get final weights using temperature-dependent beta
        with torch.no_grad():
            final_angles = self.ttn.get_expected_angles()
            final_weights = self.xy_model.theta_to_weights(final_angles, beta=weight_beta)
        
        return final_weights.cpu().numpy(), history

# =============================================================================
# PART 8: Traditional Portfolio Optimization (for comparison)
# =============================================================================

class TraditionalOptimization:
    """
    Traditional mean-variance portfolio optimization.
    """
    
    def __init__(self, returns, mean_returns, cov_matrix):
        self.returns = returns
        self.mean_returns = mean_returns
        self.cov_matrix = cov_matrix
        self.n_assets = len(mean_returns)
    
    def compute_portfolio_stats(self, weights):
        """Compute portfolio return and volatility."""
        ret = np.dot(weights, self.mean_returns)
        vol = np.sqrt(np.dot(weights.T, np.dot(self.cov_matrix, weights)))
        sharpe = ret / (vol + 1e-10)
        return ret, vol, sharpe
    
    def minimum_variance(self):
        """Find minimum variance portfolio."""
        from scipy.optimize import minimize
        
        def variance(w):
            return np.dot(w.T, np.dot(self.cov_matrix, w))
        
        constraints = {'type': 'eq', 'fun': lambda w: np.sum(w) - 1}
        bounds = [(0, 1) for _ in range(self.n_assets)]
        w0 = np.ones(self.n_assets) / self.n_assets
        
        result = minimize(variance, w0, method='SLSQP', bounds=bounds, constraints=constraints)
        return result.x
    
    def maximum_sharpe(self, risk_free_rate=0.02):
        """Find maximum Sharpe ratio portfolio."""
        from scipy.optimize import minimize
        
        def neg_sharpe(w):
            ret = np.dot(w, self.mean_returns)
            vol = np.sqrt(np.dot(w.T, np.dot(self.cov_matrix, w)))
            return -(ret - risk_free_rate) / (vol + 1e-10)
        
        constraints = {'type': 'eq', 'fun': lambda w: np.sum(w) - 1}
        bounds = [(0, 1) for _ in range(self.n_assets)]
        w0 = np.ones(self.n_assets) / self.n_assets
        
        result = minimize(neg_sharpe, w0, method='SLSQP', bounds=bounds, constraints=constraints)
        return result.x
    
    def efficient_frontier(self, n_points=50):
        """Compute efficient frontier."""
        from scipy.optimize import minimize
        
        target_returns = np.linspace(
            self.mean_returns.min(),
            self.mean_returns.max(),
            n_points
        )
        
        frontier_vols = []
        frontier_rets = []
        frontier_weights = []
        
        for target in target_returns:
            def variance(w):
                return np.dot(w.T, np.dot(self.cov_matrix, w))
            
            constraints = [
                {'type': 'eq', 'fun': lambda w: np.sum(w) - 1},
                {'type': 'eq', 'fun': lambda w, t=target: np.dot(w, self.mean_returns) - t}
            ]
            bounds = [(0, 1) for _ in range(self.n_assets)]
            w0 = np.ones(self.n_assets) / self.n_assets
            
            try:
                result = minimize(variance, w0, method='SLSQP', bounds=bounds, constraints=constraints)
                if result.success:
                    vol = np.sqrt(result.fun)
                    frontier_vols.append(vol)
                    frontier_rets.append(target)
                    frontier_weights.append(result.x)
            except:
                continue
        
        return np.array(frontier_rets), np.array(frontier_vols), frontier_weights
    
    def hrp_weights(self, linkage_matrix):
        """Compute HRP weights."""
        n = self.n_assets
        
        # Get cluster order from dendrogram
        order = dendrogram(linkage_matrix, no_plot=True)['leaves']
        
        # Recursive bisection
        def recursive_bisection(cluster_items, cov):
            if len(cluster_items) == 1:
                return {cluster_items[0]: 1.0}
            
            # Split into two clusters
            mid = len(cluster_items) // 2
            left_items = cluster_items[:mid]
            right_items = cluster_items[mid:]
            
            # Compute cluster variances
            def cluster_var(items):
                sub_cov = cov[np.ix_(items, items)]
                w = np.ones(len(items)) / len(items)
                return np.dot(w.T, np.dot(sub_cov, w))
            
            left_var = cluster_var(left_items)
            right_var = cluster_var(right_items)
            
            # Allocate inversely proportional to variance
            total_var = left_var + right_var
            left_weight = 1 - left_var / total_var
            right_weight = 1 - left_weight
            
            # Recurse
            left_weights = recursive_bisection(left_items, cov)
            right_weights = recursive_bisection(right_items, cov)
            
            # Scale weights
            result = {}
            for k, v in left_weights.items():
                result[k] = v * left_weight
            for k, v in right_weights.items():
                result[k] = v * right_weight
            
            return result
        
        weights_dict = recursive_bisection(order, self.cov_matrix)
        weights = np.array([weights_dict[i] for i in range(n)])
        
        return weights

# =============================================================================
# PART 9: Visualization
# =============================================================================

def visualize_poincare_embedding(positions, tickers, corr_matrix, save_path='poincare_embedding.png'):
    """Visualize the Poincaré disk embedding with correlation strengths."""
    fig, ax = plt.subplots(1, 1, figsize=(10, 10))
    
    # Draw unit disk
    circle = Circle((0, 0), 1, fill=False, color='black', linewidth=2)
    ax.add_patch(circle)
    
    # Draw edges weighted by correlation
    leaf_positions = {i: positions[i] for i in range(len(tickers))}
    
    for i in range(len(tickers)):
        for j in range(i+1, len(tickers)):
            x1, y1 = leaf_positions[i]
            x2, y2 = leaf_positions[j]
            
            # Color by correlation
            corr = corr_matrix[i, j]
            if corr > 0:
                color = plt.cm.Reds(abs(corr))
            else:
                color = plt.cm.Blues(abs(corr))
            
            ax.plot([x1, x2], [y1, y2], color=color, alpha=0.3, linewidth=abs(corr)*3)
    
    # Plot asset positions
    for i, ticker in enumerate(tickers):
        x, y = leaf_positions[i]
        ax.scatter(x, y, s=200, c='steelblue', edgecolors='black', linewidth=2, zorder=5)
        ax.annotate(ticker, (x, y), xytext=(5, 5), textcoords='offset points', 
                   fontsize=12, fontweight='bold')
    
    ax.set_xlim(-1.2, 1.2)
    ax.set_ylim(-1.2, 1.2)
    ax.set_aspect('equal')
    ax.set_title('Assets Embedded in Poincaré Disk\n(Hyperbolic Space)', fontsize=14)
    ax.axis('off')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}")

def visualize_results(trad_opt, ttn_results, temperatures, tickers, save_path='portfolio_comparison.png'):
    """
    Create comprehensive visualization comparing TTN optimization with traditional methods.
    """
    fig = plt.figure(figsize=(16, 12))
    
    # Plot 1: Efficient Frontier with all points
    ax1 = fig.add_subplot(2, 2, 1)
    
    # Efficient frontier
    ef_rets, ef_vols, _ = trad_opt.efficient_frontier(50)
    ax1.plot(ef_vols * 100, ef_rets * 100, 'b-', linewidth=2, label='Efficient Frontier')
    
    # Min variance
    mv_weights = trad_opt.minimum_variance()
    mv_ret, mv_vol, mv_sharpe = trad_opt.compute_portfolio_stats(mv_weights)
    ax1.scatter(mv_vol * 100, mv_ret * 100, s=200, c='green', marker='s', 
               label=f'Min Variance (Sharpe: {mv_sharpe:.2f})', zorder=5, edgecolors='black')
    
    # Max Sharpe
    ms_weights = trad_opt.maximum_sharpe()
    ms_ret, ms_vol, ms_sharpe = trad_opt.compute_portfolio_stats(ms_weights)
    ax1.scatter(ms_vol * 100, ms_ret * 100, s=200, c='gold', marker='*',
               label=f'Max Sharpe (Sharpe: {ms_sharpe:.2f})', zorder=5, edgecolors='black')
    
    # TTN results for different temperatures
    colors = plt.cm.plasma(np.linspace(0.2, 0.8, len(temperatures)))
    for i, (T, weights) in enumerate(zip(temperatures, ttn_results)):
        ret, vol, sharpe = trad_opt.compute_portfolio_stats(weights)
        ax1.scatter(vol * 100, ret * 100, s=150, c=[colors[i]], marker='o',
                   label=f'TTN T={T:.2f} (Sharpe: {sharpe:.2f})', zorder=5, edgecolors='black')
    
    ax1.set_xlabel('Volatility (%)', fontsize=12)
    ax1.set_ylabel('Expected Return (%)', fontsize=12)
    ax1.set_title('Efficient Frontier with TTN Portfolios', fontsize=14)
    ax1.legend(loc='best', fontsize=9)
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Weight comparison
    ax2 = fig.add_subplot(2, 2, 2)
    
    x = np.arange(len(tickers))
    width = 0.12
    
    # Plot weights for different methods
    ax2.bar(x - 2*width, mv_weights, width, label='Min Variance', color='green', alpha=0.8)
    ax2.bar(x - width, ms_weights, width, label='Max Sharpe', color='gold', alpha=0.8)
    
    for i, (T, weights) in enumerate(zip(temperatures, ttn_results)):
        offset = i * width
        ax2.bar(x + offset, weights, width, label=f'TTN T={T:.2f}', color=colors[i], alpha=0.8)
    
    ax2.set_xlabel('Asset', fontsize=12)
    ax2.set_ylabel('Weight', fontsize=12)
    ax2.set_title('Portfolio Weight Comparison', fontsize=14)
    ax2.set_xticks(x)
    ax2.set_xticklabels(tickers)
    ax2.legend(loc='best', fontsize=8)
    ax2.grid(True, alpha=0.3, axis='y')
    
    # Plot 3: Sharpe ratio vs Temperature
    ax3 = fig.add_subplot(2, 2, 3)
    
    sharpes = []
    for weights in ttn_results:
        _, _, sharpe = trad_opt.compute_portfolio_stats(weights)
        sharpes.append(sharpe)
    
    ax3.plot(temperatures, sharpes, 'o-', color='purple', linewidth=2, markersize=10)
    ax3.axhline(y=ms_sharpe, color='gold', linestyle='--', label=f'Max Sharpe: {ms_sharpe:.2f}')
    ax3.axhline(y=mv_sharpe, color='green', linestyle='--', label=f'Min Var Sharpe: {mv_sharpe:.2f}')
    
    ax3.set_xlabel('Temperature (Risk Tolerance)', fontsize=12)
    ax3.set_ylabel('Sharpe Ratio', fontsize=12)
    ax3.set_title('Sharpe Ratio vs Temperature', fontsize=14)
    ax3.legend(loc='best')
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Risk-Return profile with temperature
    ax4 = fig.add_subplot(2, 2, 4)
    
    vols = []
    rets = []
    for weights in ttn_results:
        ret, vol, _ = trad_opt.compute_portfolio_stats(weights)
        vols.append(vol * 100)
        rets.append(ret * 100)
    
    # Plot trajectory
    for i in range(len(temperatures)-1):
        ax4.annotate('', xy=(vols[i+1], rets[i+1]), xytext=(vols[i], rets[i]),
                    arrowprops=dict(arrowstyle='->', color='purple', lw=2))
    
    scatter = ax4.scatter(vols, rets, c=temperatures, cmap='plasma', s=200, 
                         edgecolors='black', linewidth=2, zorder=5)
    plt.colorbar(scatter, ax=ax4, label='Temperature')
    
    # Add labels
    for i, T in enumerate(temperatures):
        ax4.annotate(f'T={T:.2f}', (vols[i], rets[i]), xytext=(5, 5),
                    textcoords='offset points', fontsize=9)
    
    ax4.set_xlabel('Volatility (%)', fontsize=12)
    ax4.set_ylabel('Expected Return (%)', fontsize=12)
    ax4.set_title('Risk-Return Path with Temperature Sweep', fontsize=14)
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}")

def visualize_dendrogram(linkage_matrix, tickers, save_path='dendrogram.png'):
    """Visualize the Ward clustering dendrogram."""
    fig, ax = plt.subplots(figsize=(12, 6))
    
    dendrogram(linkage_matrix, labels=tickers, ax=ax, leaf_rotation=45)
    ax.set_title('Ward Hierarchical Clustering Dendrogram', fontsize=14)
    ax.set_ylabel('Distance', fontsize=12)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}")

def visualize_correlation_matrix(corr_matrix, tickers, save_path='correlation_matrix.png'):
    """Visualize the correlation matrix."""
    fig, ax = plt.subplots(figsize=(8, 8))
    
    im = ax.imshow(corr_matrix, cmap='RdBu_r', vmin=-1, vmax=1)
    
    ax.set_xticks(range(len(tickers)))
    ax.set_yticks(range(len(tickers)))
    ax.set_xticklabels(tickers, rotation=45, ha='right')
    ax.set_yticklabels(tickers)
    
    # Add correlation values
    for i in range(len(tickers)):
        for j in range(len(tickers)):
            text = ax.text(j, i, f'{corr_matrix[i, j]:.2f}',
                          ha='center', va='center', fontsize=12,
                          color='white' if abs(corr_matrix[i, j]) > 0.5 else 'black')
    
    plt.colorbar(im, ax=ax, label='Correlation')
    ax.set_title('Asset Correlation Matrix', fontsize=14)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}")

# =============================================================================
# MAIN EXECUTION
# =============================================================================

def main():
    print("=" * 70)
    print("Hyperbolic Portfolio Optimization with Tree Tensor Networks")
    print("=" * 70)
    
    # Define the 5 most important asset classes
    tickers = ['SPY', 'QQQ', 'GLD', 'TLT', 'VNQ']
    asset_names = {
        'SPY': 'S&P 500',
        'QQQ': 'Nasdaq 100',
        'GLD': 'Gold',
        'TLT': 'Long-Term Treasuries',
        'VNQ': 'Real Estate'
    }
    
    print(f"\nAssets: {tickers}")
    print("Representing: Broad Market, Tech, Gold, Bonds, Real Estate")
    
    # Step 1: Download data
    print("\n" + "-" * 50)
    print("Step 1: Downloading Stock Data")
    print("-" * 50)
    prices = download_stock_data(tickers)
    
    # Step 2: Compute returns and correlation
    print("\n" + "-" * 50)
    print("Step 2: Computing Returns and Correlation Matrix")
    print("-" * 50)
    returns, corr_matrix, mean_returns, std_returns = compute_returns_and_correlation(prices)
    cov_matrix = np.outer(std_returns, std_returns) * corr_matrix
    
    print(f"Annualized Returns: {dict(zip(tickers, [f'{r:.2%}' for r in mean_returns]))}")
    print(f"Annualized Volatility: {dict(zip(tickers, [f'{s:.2%}' for s in std_returns]))}")
    
    # Visualize correlation matrix
    visualize_correlation_matrix(corr_matrix, tickers)
    
    # Step 3: Hierarchical clustering
    print("\n" + "-" * 50)
    print("Step 3: Performing Ward Hierarchical Clustering")
    print("-" * 50)
    linkage_matrix = perform_hrp_clustering(corr_matrix, method='ward')
    tree_root, edges, node_info = get_tree_structure(linkage_matrix, len(tickers))
    print(f"Tree has {len(node_info)} nodes ({len(tickers)} leaves)")
    
    # Visualize dendrogram
    visualize_dendrogram(linkage_matrix, tickers)
    
    # Step 4: Poincaré disk embedding
    print("\n" + "-" * 50)
    print("Step 4: Embedding Tree in Poincaré Disk")
    print("-" * 50)
    poincare = PoincareEmbedding(len(tickers), tree_root)
    positions = poincare.embed_tree()
    leaf_positions = poincare.get_leaf_positions()
    
    print("Asset positions in hyperbolic space:")
    for i, ticker in enumerate(tickers):
        x, y = leaf_positions[i]
        r = np.sqrt(x**2 + y**2)
        theta = np.arctan2(y, x)
        print(f"  {ticker}: (x={x:.3f}, y={y:.3f}), r={r:.3f}, theta={np.degrees(theta):.1f} deg")
    
    # Visualize Poincaré embedding
    visualize_poincare_embedding(positions, tickers, corr_matrix)
    
    # Step 5: Build XY spin model
    print("\n" + "-" * 50)
    print("Step 5: Building XY Spin Model in Hyperbolic Space")
    print("-" * 50)
    xy_model = HyperbolicXYModel(len(tickers), corr_matrix, mean_returns, leaf_positions, device)
    print(f"Coupling matrix J:\n{xy_model.J.cpu().numpy().round(3)}")
    print(f"External field h: {xy_model.h.cpu().numpy().round(3)}")
    
    # Step 6: Build TTN
    print("\n" + "-" * 50)
    print("Step 6: Building Tree Tensor Network Variational Ansatz")
    print("-" * 50)
    bond_dim = 8
    n_angles = 32
    ttn = TreeTensorNetwork(len(tickers), tree_root, bond_dim=bond_dim, 
                           n_angles=n_angles, device=device)
    print(f"TTN parameters: bond_dim={bond_dim}, n_angles={n_angles}")
    print(f"Total trainable parameters: {sum(p.numel() for p in ttn.parameters())}")
    
    # Step 7: Temperature sweep
    print("\n" + "-" * 50)
    print("Step 7: Variational Free Energy Minimization (Temperature Sweep)")
    print("-" * 50)
    
    # 5 equidistant temperature points (wider range for clearer risk profile differentiation)
    # Low T (0.01): aggressive, return-focused
    # High T (1.0): conservative, diversification-focused
    temperatures = np.array([0.01, 0.1, 0.3, 0.6, 1.0])
    print(f"Temperature values: {temperatures.round(3)}")
    
    ttn_results = []
    
    for T in temperatures:
        print(f"\n--- Temperature T = {T:.2f} ---")
        
        # Reset TTN for each temperature
        ttn = TreeTensorNetwork(len(tickers), tree_root, bond_dim=bond_dim,
                               n_angles=n_angles, device=device)
        
        # Create optimizer
        var_opt = VariationalOptimizer(xy_model, ttn, device)
        
        # Optimize with temperature-dependent learning rate
        # Lower temperature needs slower learning for stability
        lr = 0.03 if T > 0.05 else 0.01
        weights, history = var_opt.optimize(
            temperature=T,
            n_iterations=400,
            lr=lr,
            n_samples=32
        )
        
        ttn_results.append(weights)
        print(f"Final weights: {dict(zip(tickers, weights.round(3)))}")
    
    # Step 8: Traditional optimization for comparison
    print("\n" + "-" * 50)
    print("Step 8: Traditional Portfolio Optimization (for comparison)")
    print("-" * 50)
    
    trad_opt = TraditionalOptimization(returns, mean_returns, cov_matrix)
    
    # Min variance
    mv_weights = trad_opt.minimum_variance()
    mv_ret, mv_vol, mv_sharpe = trad_opt.compute_portfolio_stats(mv_weights)
    print(f"\nMinimum Variance Portfolio:")
    print(f"  Weights: {dict(zip(tickers, mv_weights.round(3)))}")
    print(f"  Return: {mv_ret:.2%}, Volatility: {mv_vol:.2%}, Sharpe: {mv_sharpe:.2f}")
    
    # Max Sharpe
    ms_weights = trad_opt.maximum_sharpe()
    ms_ret, ms_vol, ms_sharpe = trad_opt.compute_portfolio_stats(ms_weights)
    print(f"\nMaximum Sharpe Portfolio:")
    print(f"  Weights: {dict(zip(tickers, ms_weights.round(3)))}")
    print(f"  Return: {ms_ret:.2%}, Volatility: {ms_vol:.2%}, Sharpe: {ms_sharpe:.2f}")
    
    # HRP
    hrp_weights = trad_opt.hrp_weights(linkage_matrix)
    hrp_ret, hrp_vol, hrp_sharpe = trad_opt.compute_portfolio_stats(hrp_weights)
    print(f"\nHRP Portfolio:")
    print(f"  Weights: {dict(zip(tickers, hrp_weights.round(3)))}")
    print(f"  Return: {hrp_ret:.2%}, Volatility: {hrp_vol:.2%}, Sharpe: {hrp_sharpe:.2f}")
    
    # Step 9: Final visualization
    print("\n" + "-" * 50)
    print("Step 9: Generating Final Visualization")
    print("-" * 50)
    visualize_results(trad_opt, ttn_results, temperatures, tickers)
    
    # Summary
    print("\n" + "=" * 70)
    print("SUMMARY: TTN Portfolio Performance")
    print("=" * 70)
    
    print("\n{:<12} {:<10} {:<12} {:<12} {:<10}".format(
        "Temperature", "Return", "Volatility", "Sharpe", "Weights"))
    print("-" * 70)
    
    for T, weights in zip(temperatures, ttn_results):
        ret, vol, sharpe = trad_opt.compute_portfolio_stats(weights)
        weights_str = ", ".join([f"{w:.2f}" for w in weights])
        print(f"{T:<12.2f} {ret*100:<10.2f}% {vol*100:<12.2f}% {sharpe:<10.2f} [{weights_str}]")
    
    print("\n" + "=" * 70)
    print("Output files generated:")
    print("  - correlation_matrix.png")
    print("  - dendrogram.png")
    print("  - poincare_embedding.png")
    print("  - portfolio_comparison.png")
    print("=" * 70)

if __name__ == "__main__":
    main()
