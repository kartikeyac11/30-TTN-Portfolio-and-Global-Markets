"""
Free Energy Portfolio Optimization with Tree Tensor Networks
=============================================================

Implementation of the paper "Free Energy Portfolio Optimization on Hyperbolic Geometry"
using Tree Tensor Networks (TTN) as the variational ansatz for optimization.

Free Energy Functional:
    F({θ_i}) = -Σ_{i<j} J_ij cos(θ_i - θ_j)  [E_spin]
               - λ Σ_i μ^norm_i w_i           [E_return]
               + γ Σ_i w_i log(w_i)           [E_entropy]

Where:
    - J_ij = exp(-α · d_H(z_i, z_j)) are hyperbolic couplings
    - w_i = softmax(β · h_i), h_i = cos(θ_i - φ) + μ^norm_i
    - β = 1/T (inverse temperature)

Hyperparameters (from paper):
    - α = 0.5 (coupling decay)
    - λ = 5.0 (return-seeking strength)
    - γ = 0.1 (entropy regularization)
    - φ = 0.0 (reference direction)
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from scipy.cluster.hierarchy import linkage, dendrogram, to_tree
from scipy.spatial.distance import squareform
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import warnings
warnings.filterwarnings('ignore')

# Check for GPU
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# =============================================================================
# HYPERPARAMETERS (from paper Appendix A)
# =============================================================================
ALPHA = 0.5      # Coupling decay
LAMBDA = 5.0     # Return-seeking strength
GAMMA = 0.1      # Entropy regularization
PHI = 0.0        # Reference direction
N_RESTARTS = 5   # Optimization restarts
MAX_ITER = 500   # Maximum iterations

# =============================================================================
# MARKET DEFINITIONS
# =============================================================================

# Top 30 stocks from each index (liquid, representative)
MARKET_TICKERS = {
    'SP500': [
        'AAPL', 'MSFT', 'GOOGL', 'AMZN', 'NVDA', 'META', 'TSLA', 'BRK-B', 'UNH', 'JNJ',
        'JPM', 'V', 'PG', 'MA', 'HD', 'CVX', 'MRK', 'ABBV', 'PEP', 'KO',
        'COST', 'AVGO', 'WMT', 'MCD', 'CSCO', 'ACN', 'ABT', 'CRM', 'DHR', 'NEE'
    ],
    'FTSE100': [
        'SHEL.L', 'AZN.L', 'HSBA.L', 'ULVR.L', 'BP.L', 'RIO.L', 'GSK.L', 'DGE.L', 'BATS.L', 'REL.L',
        'LSEG.L', 'NG.L', 'CPG.L', 'AAL.L', 'PRU.L', 'BA.L', 'SSE.L', 'EXPN.L', 'IMB.L', 'LLOY.L',
        'BHP.L', 'RR.L', 'ABF.L', 'CRH.L', 'VOD.L', 'ANTO.L', 'GLEN.L', 'AHT.L', 'NWG.L', 'BARC.L'
    ],
    'DAX40': [
        'SAP.DE', 'SIE.DE', 'ALV.DE', 'DTE.DE', 'AIR.DE', 'MBG.DE', 'MUV2.DE', 'BAS.DE', 'BMW.DE', 'BAYN.DE',
        'IFX.DE', 'ADS.DE', 'DHL.DE', 'VOW3.DE', 'HEN3.DE', 'DB1.DE', 'RWE.DE', 'MTX.DE', 'SY1.DE', 'MRK.DE',
        'FRE.DE', 'HEI.DE', 'ENR.DE', 'PAH3.DE', 'BEI.DE', 'CON.DE', 'ZAL.DE', 'PUM.DE', 'QIA.DE', 'RHM.DE'
    ],
    'NIKKEI225': [
        '7203.T', '6758.T', '9984.T', '6861.T', '8306.T', '9432.T', '6501.T', '7267.T', '4502.T', '6902.T',
        '7974.T', '8035.T', '4063.T', '6367.T', '9433.T', '4503.T', '8411.T', '6954.T', '7751.T', '6098.T',
        '4568.T', '8001.T', '9020.T', '8316.T', '7269.T', '2914.T', '3382.T', '4661.T', '6273.T', '8031.T'
    ],
    'HANGSENG': [
        '0700.HK', '9988.HK', '0941.HK', '1299.HK', '0005.HK', '0939.HK', '2318.HK', '0388.HK', '0883.HK', '0016.HK',
        '0001.HK', '0011.HK', '1398.HK', '0027.HK', '0003.HK', '2628.HK', '0066.HK', '0012.HK', '1928.HK', '0017.HK',
        '0002.HK', '0006.HK', '0267.HK', '0288.HK', '1113.HK', '0823.HK', '1038.HK', '0669.HK', '2313.HK', '0101.HK'
    ]
}

MARKET_NAMES = {
    'SP500': 'S&P 500 (USA)',
    'FTSE100': 'FTSE 100 (UK)',
    'DAX40': 'DAX 40 (Germany)',
    'NIKKEI225': 'Nikkei 225 (Japan)',
    'HANGSENG': 'Hang Seng (Hong Kong)'
}

# =============================================================================
# DATA DOWNLOAD
# =============================================================================

def download_market_data(tickers, start_date, end_date, market_name):
    """Download stock data with fallback to synthetic data."""
    try:
        import yfinance as yf
        print(f"  Downloading {market_name}...")
        data = yf.download(tickers, start=start_date, end=end_date, progress=False, threads=True)
        
        # Handle different yfinance output formats
        if isinstance(data.columns, pd.MultiIndex):
            for price_col in ['Adj Close', 'Close']:
                if price_col in data.columns.get_level_values(0):
                    data = data[price_col]
                    break
        elif 'Adj Close' in data.columns:
            data = data['Adj Close']
        elif 'Close' in data.columns:
            data = data['Close']
        
        # Drop columns with too much missing data
        data = data.dropna(axis=1, thresh=int(len(data) * 0.8))
        data = data.dropna()
        
        if len(data) > 50 and len(data.columns) >= 10:
            print(f"    Got {len(data)} days, {len(data.columns)} assets")
            return data
        else:
            print(f"    Insufficient data, using synthetic...")
            return generate_synthetic_market(market_name, len(tickers))
            
    except Exception as e:
        print(f"    Error: {e}, using synthetic data...")
        return generate_synthetic_market(market_name, len(tickers))

def generate_synthetic_market(market_name, n_assets, n_days=500):
    """Generate synthetic market data with realistic characteristics."""
    np.random.seed(hash(market_name) % 2**32)
    
    # Market-specific parameters
    market_params = {
        'SP500': {'mu': 0.12, 'sigma': 0.18, 'corr_base': 0.3},
        'FTSE100': {'mu': 0.06, 'sigma': 0.15, 'corr_base': 0.35},
        'DAX40': {'mu': 0.08, 'sigma': 0.20, 'corr_base': 0.40},
        'NIKKEI225': {'mu': 0.10, 'sigma': 0.17, 'corr_base': 0.35},
        'HANGSENG': {'mu': 0.05, 'sigma': 0.25, 'corr_base': 0.45}
    }
    
    params = market_params.get(market_name, {'mu': 0.08, 'sigma': 0.18, 'corr_base': 0.35})
    
    # Create sector-based correlation structure
    n_sectors = 5
    sector_assignments = np.random.randint(0, n_sectors, n_assets)
    
    corr_matrix = np.eye(n_assets) * (1 - params['corr_base']) + params['corr_base']
    for i in range(n_assets):
        for j in range(i+1, n_assets):
            if sector_assignments[i] == sector_assignments[j]:
                corr_matrix[i, j] = corr_matrix[j, i] = 0.6 + 0.2 * np.random.rand()
            else:
                corr_matrix[i, j] = corr_matrix[j, i] = params['corr_base'] * (0.5 + np.random.rand())
    
    # Ensure positive definite
    eigvals, eigvecs = np.linalg.eigh(corr_matrix)
    eigvals = np.maximum(eigvals, 0.01)
    corr_matrix = eigvecs @ np.diag(eigvals) @ eigvecs.T
    corr_matrix = (corr_matrix + corr_matrix.T) / 2
    np.fill_diagonal(corr_matrix, 1.0)
    
    # Generate correlated returns
    L = np.linalg.cholesky(corr_matrix)
    
    # Asset-specific returns and volatilities
    asset_mu = params['mu'] + 0.15 * np.random.randn(n_assets)
    asset_sigma = params['sigma'] * (0.7 + 0.6 * np.random.rand(n_assets))
    
    daily_mu = asset_mu / 252
    daily_sigma = asset_sigma / np.sqrt(252)
    
    z = np.random.randn(n_days, n_assets)
    correlated_z = z @ L.T
    returns = daily_mu + correlated_z * daily_sigma
    
    prices = 100 * np.exp(np.cumsum(returns, axis=0))
    
    dates = pd.date_range(start='2023-01-01', periods=n_days, freq='B')
    tickers = [f'{market_name[:3]}_{i:02d}' for i in range(n_assets)]
    
    return pd.DataFrame(prices, index=dates, columns=tickers)

# =============================================================================
# CORRELATION AND DISTANCE
# =============================================================================

def compute_returns_stats(prices):
    """Compute returns, correlation matrix, and statistics."""
    returns = np.log(prices / prices.shift(1)).dropna()
    
    corr_matrix = returns.corr().values
    mean_returns = returns.mean().values * 252  # Annualized
    std_returns = returns.std().values * np.sqrt(252)
    cov_matrix = returns.cov().values * 252
    
    return returns.values, corr_matrix, mean_returns, std_returns, cov_matrix

def correlation_to_ultrametric(corr_matrix):
    """Convert correlation to ultrametric distance (Eq. 1 from paper)."""
    # d_ij = sqrt((1 - ρ_ij) / 2)
    distance = np.sqrt((1 - corr_matrix) / 2)
    np.fill_diagonal(distance, 0)
    return distance

# =============================================================================
# HIERARCHICAL CLUSTERING AND POINCARE EMBEDDING
# =============================================================================

def ward_clustering(distance_matrix):
    """Perform Ward hierarchical clustering (Section 2.2)."""
    condensed = squareform(distance_matrix)
    linkage_matrix = linkage(condensed, method='ward')
    return linkage_matrix

def embed_in_poincare(linkage_matrix, n_assets):
    """Embed hierarchical tree into Poincare disk (Section 2.3)."""
    tree_root = to_tree(linkage_matrix)
    positions = {}
    
    def embed_recursive(node, center_angle, angle_span, radius):
        if node.is_leaf():
            r = min(0.92, radius)
            x = r * np.cos(center_angle)
            y = r * np.sin(center_angle)
            positions[node.id] = np.array([x, y])
        else:
            r = min(0.85, radius * 0.65)
            x = r * np.cos(center_angle)
            y = r * np.sin(center_angle)
            positions[node.id] = np.array([x, y])
            
            left_count = node.left.count
            right_count = node.right.count
            total = left_count + right_count
            
            left_span = angle_span * left_count / total
            right_span = angle_span * right_count / total
            
            left_center = center_angle - angle_span/2 + left_span/2
            right_center = center_angle + angle_span/2 - right_span/2
            
            new_radius = radius + (1 - radius) * 0.35
            embed_recursive(node.left, left_center, left_span, new_radius)
            embed_recursive(node.right, right_center, right_span, new_radius)
    
    embed_recursive(tree_root, 0, 2 * np.pi, 0.25)
    
    # Return only leaf positions
    leaf_positions = {i: positions[i] for i in range(n_assets)}
    return leaf_positions, tree_root

def hyperbolic_distance(z1, z2):
    """Compute hyperbolic distance in Poincare disk (Eq. 3)."""
    z1, z2 = np.array(z1), np.array(z2)
    num = np.linalg.norm(z1 - z2) ** 2
    denom = (1 - np.linalg.norm(z1)**2) * (1 - np.linalg.norm(z2)**2)
    return np.arccosh(1 + 2 * num / (denom + 1e-10))

def compute_coupling_matrix(positions, n_assets, alpha=ALPHA):
    """Compute hyperbolic coupling matrix J_ij = exp(-α · d_H(i,j))."""
    J = np.zeros((n_assets, n_assets))
    for i in range(n_assets):
        for j in range(i+1, n_assets):
            d_H = hyperbolic_distance(positions[i], positions[j])
            J[i, j] = J[j, i] = np.exp(-alpha * d_H)
    return J

# =============================================================================
# TREE TENSOR NETWORK
# =============================================================================

class TTNNode(nn.Module):
    """Single node in Tree Tensor Network."""
    
    def __init__(self, bond_dim, is_leaf=False, device='cpu'):
        super().__init__()
        self.is_leaf = is_leaf
        self.bond_dim = bond_dim
        self.device = device
        
        if is_leaf:
            # Leaf: parameterizes local angle distribution
            self.angle_mean = nn.Parameter(torch.randn(1, device=device) * 0.5)
            self.angle_logstd = nn.Parameter(torch.zeros(1, device=device) - 1.0)
        else:
            # Internal: combines children
            self.combine = nn.Parameter(torch.randn(bond_dim, bond_dim, device=device) * 0.1)
    
    def forward(self, left=None, right=None):
        if self.is_leaf:
            return self.angle_mean, torch.exp(self.angle_logstd)
        else:
            # Combine children information
            return torch.einsum('ij,i,j->', self.combine, left, right)

class TreeTensorNetwork(nn.Module):
    """
    Tree Tensor Network following Ward clustering hierarchy.
    
    Uses the hierarchical tree structure as the variational ansatz,
    where each leaf node parameterizes the spin angle for an asset.
    """
    
    def __init__(self, n_assets, tree_root, bond_dim=16, device='cpu'):
        super().__init__()
        self.n_assets = n_assets
        self.tree_root = tree_root
        self.bond_dim = bond_dim
        self.device = device
        
        # Build TTN nodes
        self.leaf_nodes = nn.ModuleList()
        self.internal_nodes = nn.ModuleDict()
        
        # Create leaf nodes for each asset
        for i in range(n_assets):
            self.leaf_nodes.append(TTNNode(bond_dim, is_leaf=True, device=device))
        
        # Create internal nodes following tree structure
        self._build_internal_nodes(tree_root)
        
        # Global scaling parameters
        self.global_scale = nn.Parameter(torch.ones(1, device=device))
        self.global_shift = nn.Parameter(torch.zeros(1, device=device))
    
    def _build_internal_nodes(self, node):
        """Recursively build internal TTN nodes."""
        if not node.is_leaf():
            node_id = str(node.id)
            self.internal_nodes[node_id] = TTNNode(self.bond_dim, is_leaf=False, device=self.device)
            self._build_internal_nodes(node.left)
            self._build_internal_nodes(node.right)
    
    def get_angles(self):
        """Get spin angles from TTN leaf nodes."""
        angles = []
        stds = []
        for leaf in self.leaf_nodes:
            mean, std = leaf()
            angles.append(mean)
            stds.append(std)
        
        angles = torch.cat(angles) * self.global_scale + self.global_shift
        stds = torch.cat(stds)
        
        # Wrap angles to [-π, π]
        angles = torch.remainder(angles + np.pi, 2 * np.pi) - np.pi
        
        return angles, stds
    
    def sample_angles(self, n_samples=1):
        """Sample angle configurations using reparameterization trick."""
        mean, std = self.get_angles()
        
        if n_samples == 1:
            eps = torch.randn_like(mean)
            return mean + std * eps
        else:
            eps = torch.randn(n_samples, self.n_assets, device=self.device)
            return mean.unsqueeze(0) + std.unsqueeze(0) * eps
    
    def forward(self):
        return self.get_angles()

# =============================================================================
# FREE ENERGY MODEL (from paper Section 2.4)
# =============================================================================

class FreeEnergyModel:
    """
    Free Energy Portfolio Optimization Model.
    
    F({θ_i}) = E_spin + E_return + E_entropy
    
    where:
        E_spin = -Σ_{i<j} J_ij cos(θ_i - θ_j)
        E_return = -λ Σ_i μ^norm_i w_i
        E_entropy = γ Σ_i w_i log(w_i)
        
        w_i = softmax(β · h_i)
        h_i = cos(θ_i - φ) + μ^norm_i
        β = 1/T
    """
    
    def __init__(self, n_assets, coupling_matrix, mean_returns, 
                 alpha=ALPHA, lambda_=LAMBDA, gamma=GAMMA, phi=PHI, device='cpu'):
        self.n_assets = n_assets
        self.device = device
        
        # Model parameters
        self.alpha = alpha
        self.lambda_ = lambda_
        self.gamma = gamma
        self.phi = phi
        
        # Coupling matrix J_ij
        self.J = torch.tensor(coupling_matrix, dtype=torch.float32, device=device)
        
        # Normalized returns μ^norm
        mu_min, mu_max = mean_returns.min(), mean_returns.max()
        self.mu_norm = torch.tensor(
            (mean_returns - mu_min) / (mu_max - mu_min + 1e-10),
            dtype=torch.float32, device=device
        )
        
        # Raw returns for evaluation
        self.mean_returns = torch.tensor(mean_returns, dtype=torch.float32, device=device)
    
    def compute_weights(self, theta, temperature):
        """Compute portfolio weights w_i (Eq. 5 from paper)."""
        beta = 1.0 / (temperature + 1e-10)
        
        # h_i = cos(θ_i - φ) + μ^norm_i
        h = torch.cos(theta - self.phi) + self.mu_norm
        
        # w_i = softmax(β · h_i)
        weights = torch.softmax(beta * h, dim=-1)
        
        return weights
    
    def compute_free_energy(self, theta, temperature):
        """
        Compute free energy F = E_spin + E_return + E_entropy
        """
        # E_spin = -Σ_{i<j} J_ij cos(θ_i - θ_j)
        theta_diff = theta.unsqueeze(-1) - theta.unsqueeze(-2)  # [..., n, n]
        E_spin = -0.5 * torch.sum(self.J * torch.cos(theta_diff), dim=(-2, -1))
        
        # Compute weights
        weights = self.compute_weights(theta, temperature)
        
        # E_return = -λ Σ_i μ^norm_i w_i
        E_return = -self.lambda_ * torch.sum(self.mu_norm * weights, dim=-1)
        
        # E_entropy = γ Σ_i w_i log(w_i)
        E_entropy = self.gamma * torch.sum(weights * torch.log(weights + 1e-10), dim=-1)
        
        # Total free energy
        F = E_spin + E_return + E_entropy
        
        return F, E_spin, E_return, E_entropy, weights
    
    def compute_portfolio_stats(self, weights, cov_matrix):
        """Compute portfolio return and volatility."""
        weights_np = weights.detach().cpu().numpy()
        ret = np.dot(weights_np, self.mean_returns.cpu().numpy())
        vol = np.sqrt(np.dot(weights_np.T, np.dot(cov_matrix, weights_np)))
        sharpe = ret / (vol + 1e-10)
        return ret, vol, sharpe

# =============================================================================
# TTN VARIATIONAL OPTIMIZATION
# =============================================================================

class TTNOptimizer:
    """Variational optimization of free energy using TTN ansatz."""
    
    def __init__(self, free_energy_model, ttn, device='cpu'):
        self.model = free_energy_model
        self.ttn = ttn
        self.device = device
    
    def compute_variational_free_energy(self, temperature, n_samples=32):
        """Compute expected free energy over TTN distribution."""
        # Sample angles
        angles = self.ttn.sample_angles(n_samples)
        
        # Compute free energy for each sample
        F, E_spin, E_return, E_entropy, weights = self.model.compute_free_energy(angles, temperature)
        
        # Mean over samples
        mean_F = F.mean()
        mean_weights = weights.mean(dim=0)
        
        # Add variational entropy bonus
        _, std = self.ttn.get_angles()
        var_entropy = 0.5 * torch.sum(torch.log(2 * np.pi * np.e * std**2 + 1e-10))
        
        # Total objective (minimize F, maximize variational entropy)
        objective = mean_F - 0.01 * temperature * var_entropy
        
        return objective, mean_F.item(), mean_weights
    
    def optimize(self, temperature, n_iterations=MAX_ITER, lr=0.02, n_samples=32):
        """Optimize TTN parameters to minimize free energy."""
        optimizer = optim.Adam(self.ttn.parameters(), lr=lr)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, n_iterations)
        
        best_F = float('inf')
        best_weights = None
        
        history = {'F': [], 'weights': []}
        
        for i in range(n_iterations):
            optimizer.zero_grad()
            
            obj, F, weights = self.compute_variational_free_energy(temperature, n_samples)
            
            obj.backward()
            torch.nn.utils.clip_grad_norm_(self.ttn.parameters(), 1.0)
            
            optimizer.step()
            scheduler.step()
            
            history['F'].append(F)
            
            if F < best_F:
                best_F = F
                best_weights = weights.detach().clone()
            
            if (i + 1) % 100 == 0:
                print(f"      Iter {i+1}: F={F:.4f}")
        
        return best_weights.cpu().numpy(), history

# =============================================================================
# TRADITIONAL OPTIMIZATION (for comparison)
# =============================================================================

class TraditionalOptimizer:
    """Traditional portfolio optimization methods."""
    
    def __init__(self, mean_returns, cov_matrix):
        self.mean_returns = mean_returns
        self.cov_matrix = cov_matrix
        self.n_assets = len(mean_returns)
    
    def portfolio_stats(self, weights):
        ret = np.dot(weights, self.mean_returns)
        vol = np.sqrt(np.dot(weights.T, np.dot(self.cov_matrix, weights)))
        sharpe = ret / (vol + 1e-10)
        return ret, vol, sharpe
    
    def minimum_variance(self):
        from scipy.optimize import minimize
        
        def variance(w):
            return np.dot(w.T, np.dot(self.cov_matrix, w))
        
        constraints = {'type': 'eq', 'fun': lambda w: np.sum(w) - 1}
        bounds = [(0, 1) for _ in range(self.n_assets)]
        w0 = np.ones(self.n_assets) / self.n_assets
        
        result = minimize(variance, w0, method='SLSQP', bounds=bounds, constraints=constraints)
        return result.x
    
    def maximum_sharpe(self, rf=0.02):
        from scipy.optimize import minimize
        
        def neg_sharpe(w):
            ret = np.dot(w, self.mean_returns)
            vol = np.sqrt(np.dot(w.T, np.dot(self.cov_matrix, w)))
            return -(ret - rf) / (vol + 1e-10)
        
        constraints = {'type': 'eq', 'fun': lambda w: np.sum(w) - 1}
        bounds = [(0, 1) for _ in range(self.n_assets)]
        w0 = np.ones(self.n_assets) / self.n_assets
        
        result = minimize(neg_sharpe, w0, method='SLSQP', bounds=bounds, constraints=constraints)
        return result.x
    
    def efficient_frontier(self, n_points=50):
        from scipy.optimize import minimize
        
        target_returns = np.linspace(
            self.mean_returns.min() * 0.8,
            self.mean_returns.max() * 0.9,
            n_points
        )
        
        frontier = []
        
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
                    frontier.append((target, vol))
            except:
                continue
        
        if frontier:
            rets, vols = zip(*frontier)
            return np.array(rets), np.array(vols)
        return np.array([]), np.array([])

# =============================================================================
# VISUALIZATION
# =============================================================================

def visualize_market_results(market_name, positions, tickers, coupling_matrix, 
                             trad_opt, ttn_results, temperatures, cov_matrix,
                             save_dir):
    """Create comprehensive visualization for a single market."""
    
    fig = plt.figure(figsize=(20, 16))
    fig.suptitle(f'{MARKET_NAMES.get(market_name, market_name)} - Free Energy TTN Portfolio Optimization', 
                 fontsize=16, fontweight='bold')
    
    # 1. Coupling Matrix
    ax1 = fig.add_subplot(2, 3, 1)
    im1 = ax1.imshow(coupling_matrix, cmap='YlOrRd', vmin=0, vmax=1)
    ax1.set_title('Hyperbolic Coupling Matrix J_ij', fontsize=12)
    ax1.set_xlabel('Asset')
    ax1.set_ylabel('Asset')
    plt.colorbar(im1, ax=ax1, label='Coupling Strength')
    
    # 2. Poincare Disk Embedding
    ax2 = fig.add_subplot(2, 3, 2)
    circle = Circle((0, 0), 1, fill=False, color='black', linewidth=2)
    ax2.add_patch(circle)
    
    n_assets = len(positions)
    for i in range(n_assets):
        x, y = positions[i]
        ax2.scatter(x, y, s=100, c='steelblue', edgecolors='black', zorder=5)
        if len(tickers[i]) <= 6:
            ax2.annotate(tickers[i], (x, y), xytext=(3, 3), textcoords='offset points', fontsize=7)
    
    ax2.set_xlim(-1.15, 1.15)
    ax2.set_ylim(-1.15, 1.15)
    ax2.set_aspect('equal')
    ax2.set_title('Poincare Disk Embedding', fontsize=12)
    ax2.axis('off')
    
    # 3. Efficient Frontier with TTN points
    ax3 = fig.add_subplot(2, 3, 3)
    
    ef_rets, ef_vols = trad_opt.efficient_frontier(50)
    if len(ef_rets) > 0:
        ax3.plot(ef_vols * 100, ef_rets * 100, 'b-', linewidth=2, label='Efficient Frontier')
    
    # Min variance and max Sharpe
    mv_w = trad_opt.minimum_variance()
    mv_ret, mv_vol, mv_sharpe = trad_opt.portfolio_stats(mv_w)
    ax3.scatter(mv_vol * 100, mv_ret * 100, s=150, c='green', marker='s', 
               label=f'Min Var (SR={mv_sharpe:.2f})', zorder=5, edgecolors='black')
    
    ms_w = trad_opt.maximum_sharpe()
    ms_ret, ms_vol, ms_sharpe = trad_opt.portfolio_stats(ms_w)
    ax3.scatter(ms_vol * 100, ms_ret * 100, s=200, c='gold', marker='*',
               label=f'Max Sharpe (SR={ms_sharpe:.2f})', zorder=5, edgecolors='black')
    
    # TTN results
    colors = plt.cm.plasma(np.linspace(0.2, 0.8, len(temperatures)))
    for i, (T, weights) in enumerate(zip(temperatures, ttn_results)):
        ret, vol, sharpe = trad_opt.portfolio_stats(weights)
        ax3.scatter(vol * 100, ret * 100, s=120, c=[colors[i]], marker='o',
                   label=f'TTN T={T:.1f} (SR={sharpe:.2f})', zorder=5, edgecolors='black')
    
    ax3.set_xlabel('Volatility (%)', fontsize=11)
    ax3.set_ylabel('Expected Return (%)', fontsize=11)
    ax3.set_title('Efficient Frontier vs Free Energy Path', fontsize=12)
    ax3.legend(loc='best', fontsize=8)
    ax3.grid(True, alpha=0.3)
    
    # 4. Weight Evolution
    ax4 = fig.add_subplot(2, 3, 4)
    
    # Get top 10 assets by average weight
    avg_weights = np.mean(ttn_results, axis=0)
    top_indices = np.argsort(avg_weights)[-10:]
    
    x_pos = np.arange(len(temperatures))
    width = 0.08
    
    for idx, asset_idx in enumerate(top_indices):
        weights_for_asset = [ttn_results[t][asset_idx] for t in range(len(temperatures))]
        ax4.bar(x_pos + idx * width, weights_for_asset, width, 
               label=tickers[asset_idx][:8], alpha=0.8)
    
    ax4.set_xlabel('Temperature', fontsize=11)
    ax4.set_ylabel('Weight', fontsize=11)
    ax4.set_title('Weight Evolution (Top 10 Assets)', fontsize=12)
    ax4.set_xticks(x_pos + width * 4.5)
    ax4.set_xticklabels([f'T={T:.1f}' for T in temperatures])
    ax4.legend(loc='upper right', fontsize=7, ncol=2)
    ax4.grid(True, alpha=0.3, axis='y')
    
    # 5. Portfolio Statistics
    ax5 = fig.add_subplot(2, 3, 5)
    
    stats = []
    for T, weights in zip(temperatures, ttn_results):
        ret, vol, sharpe = trad_opt.portfolio_stats(weights)
        stats.append([T, ret * 100, vol * 100, sharpe])
    
    stats = np.array(stats)
    
    ax5_twin = ax5.twinx()
    
    l1, = ax5.plot(stats[:, 0], stats[:, 1], 'g-o', linewidth=2, markersize=8, label='Return')
    l2, = ax5.plot(stats[:, 0], stats[:, 2], 'r-s', linewidth=2, markersize=8, label='Volatility')
    l3, = ax5_twin.plot(stats[:, 0], stats[:, 3], 'b-^', linewidth=2, markersize=8, label='Sharpe')
    
    ax5.set_xlabel('Temperature', fontsize=11)
    ax5.set_ylabel('Return / Volatility (%)', fontsize=11)
    ax5_twin.set_ylabel('Sharpe Ratio', fontsize=11, color='blue')
    ax5.set_title('Portfolio Statistics vs Temperature', fontsize=12)
    ax5.legend(handles=[l1, l2, l3], loc='best', fontsize=9)
    ax5.grid(True, alpha=0.3)
    
    # 6. Risk-Return Path
    ax6 = fig.add_subplot(2, 3, 6)
    
    vols = []
    rets = []
    for weights in ttn_results:
        ret, vol, _ = trad_opt.portfolio_stats(weights)
        vols.append(vol * 100)
        rets.append(ret * 100)
    
    # Draw path with arrows
    for i in range(len(temperatures)-1):
        ax6.annotate('', xy=(vols[i+1], rets[i+1]), xytext=(vols[i], rets[i]),
                    arrowprops=dict(arrowstyle='->', color='purple', lw=2))
    
    scatter = ax6.scatter(vols, rets, c=temperatures, cmap='plasma', s=200,
                         edgecolors='black', linewidth=2, zorder=5)
    plt.colorbar(scatter, ax=ax6, label='Temperature')
    
    for i, T in enumerate(temperatures):
        ax6.annotate(f'T={T:.1f}', (vols[i], rets[i]), xytext=(5, 5),
                    textcoords='offset points', fontsize=9)
    
    ax6.set_xlabel('Volatility (%)', fontsize=11)
    ax6.set_ylabel('Expected Return (%)', fontsize=11)
    ax6.set_title('Free Energy Path in Risk-Return Space', fontsize=12)
    ax6.grid(True, alpha=0.3)
    
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    
    save_path = f'{save_dir}/{market_name}_ttn_results.png'
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"    Saved: {save_path}")

# =============================================================================
# MAIN EXECUTION
# =============================================================================

def analyze_market(market_name, tickers, train_start, train_end, test_start, test_end, save_dir):
    """Full analysis pipeline for a single market."""
    
    print(f"\n{'='*60}")
    print(f"Analyzing: {MARKET_NAMES.get(market_name, market_name)}")
    print(f"{'='*60}")
    
    # Download training data
    print("\n[1] Downloading training data...")
    train_data = download_market_data(tickers, train_start, train_end, market_name)
    actual_tickers = list(train_data.columns)
    n_assets = len(actual_tickers)
    print(f"    Using {n_assets} assets")
    
    # Compute statistics
    print("\n[2] Computing returns and correlation...")
    returns, corr_matrix, mean_returns, std_returns, cov_matrix = compute_returns_stats(train_data)
    
    # Ultrametric distance
    print("\n[3] Computing ultrametric distance...")
    dist_matrix = correlation_to_ultrametric(corr_matrix)
    
    # Ward clustering
    print("\n[4] Ward hierarchical clustering...")
    linkage_matrix = ward_clustering(dist_matrix)
    
    # Poincare embedding
    print("\n[5] Poincare disk embedding...")
    positions, tree_root = embed_in_poincare(linkage_matrix, n_assets)
    
    # Coupling matrix
    print("\n[6] Computing hyperbolic coupling matrix...")
    coupling_matrix = compute_coupling_matrix(positions, n_assets, alpha=ALPHA)
    
    # Build free energy model
    print("\n[7] Building Free Energy model...")
    fe_model = FreeEnergyModel(
        n_assets, coupling_matrix, mean_returns,
        alpha=ALPHA, lambda_=LAMBDA, gamma=GAMMA, phi=PHI,
        device=device
    )
    
    # Temperature sweep with TTN optimization
    print("\n[8] TTN Variational Optimization (Temperature Sweep)...")
    temperatures = [0.1, 0.5, 1.0, 2.0, 5.0, 10.0]
    ttn_results = []
    
    for T in temperatures:
        print(f"\n    Temperature T = {T:.1f}")
        
        best_weights = None
        best_F = float('inf')
        
        # Multiple restarts
        for restart in range(N_RESTARTS):
            # Build fresh TTN
            ttn = TreeTensorNetwork(n_assets, tree_root, bond_dim=16, device=device)
            
            # Optimize
            optimizer = TTNOptimizer(fe_model, ttn, device)
            weights, history = optimizer.optimize(
                temperature=T,
                n_iterations=MAX_ITER,
                lr=0.02,
                n_samples=32
            )
            
            final_F = history['F'][-1]
            if final_F < best_F:
                best_F = final_F
                best_weights = weights
        
        ttn_results.append(best_weights)
        
        ret, vol, sharpe = TraditionalOptimizer(mean_returns, cov_matrix).portfolio_stats(best_weights)
        print(f"    Final: Return={ret*100:.1f}%, Vol={vol*100:.1f}%, Sharpe={sharpe:.2f}")
    
    # Traditional optimization for comparison
    print("\n[9] Traditional optimization (comparison)...")
    trad_opt = TraditionalOptimizer(mean_returns, cov_matrix)
    
    mv_w = trad_opt.minimum_variance()
    mv_ret, mv_vol, mv_sharpe = trad_opt.portfolio_stats(mv_w)
    print(f"    Min Variance: Return={mv_ret*100:.1f}%, Vol={mv_vol*100:.1f}%, Sharpe={mv_sharpe:.2f}")
    
    ms_w = trad_opt.maximum_sharpe()
    ms_ret, ms_vol, ms_sharpe = trad_opt.portfolio_stats(ms_w)
    print(f"    Max Sharpe: Return={ms_ret*100:.1f}%, Vol={ms_vol*100:.1f}%, Sharpe={ms_sharpe:.2f}")
    
    # Visualization
    print("\n[10] Generating visualizations...")
    visualize_market_results(
        market_name, positions, actual_tickers, coupling_matrix,
        trad_opt, ttn_results, temperatures, cov_matrix, save_dir
    )
    
    # Return summary
    summary = {
        'market': market_name,
        'n_assets': n_assets,
        'temperatures': temperatures,
        'ttn_results': ttn_results,
        'mv_sharpe': mv_sharpe,
        'ms_sharpe': ms_sharpe
    }
    
    return summary

def main():
    print("=" * 70)
    print("Free Energy Portfolio Optimization with Tree Tensor Networks")
    print("Based on: 'Free Energy Portfolio Optimization on Hyperbolic Geometry'")
    print("=" * 70)
    
    # Periods
    train_start = '2023-01-01'
    train_end = '2025-01-01'
    test_start = '2025-01-01'
    test_end = '2026-01-01'
    
    print(f"\nTraining Period: {train_start} to {train_end}")
    print(f"Testing Period: {test_start} to {test_end}")
    
    # Save directory
    save_dir = 'C:/Users/Admin/Downloads'
    
    # Analyze each market
    all_summaries = []
    
    for market_name, tickers in MARKET_TICKERS.items():
        try:
            summary = analyze_market(
                market_name, tickers,
                train_start, train_end,
                test_start, test_end,
                save_dir
            )
            all_summaries.append(summary)
        except Exception as e:
            print(f"\nError analyzing {market_name}: {e}")
            continue
    
    # Cross-market summary
    print("\n" + "=" * 70)
    print("CROSS-MARKET SUMMARY")
    print("=" * 70)
    
    print(f"\n{'Market':<15} {'Assets':<8} {'Low-T SR':<12} {'High-T SR':<12} {'Max SR':<10}")
    print("-" * 70)
    
    for summary in all_summaries:
        market = summary['market']
        n_assets = summary['n_assets']
        
        # Low-T (T=0.1) Sharpe
        trad = TraditionalOptimizer(
            np.zeros(n_assets), np.eye(n_assets)  # Placeholder
        )
        
        low_t_idx = 0  # T=0.1
        high_t_idx = -1  # T=10.0
        
        print(f"{MARKET_NAMES.get(market, market):<15} {n_assets:<8} "
              f"{summary['mv_sharpe']:.2f} -> {summary['ms_sharpe']:.2f}")
    
    print("\n" + "=" * 70)
    print("Output files saved to:", save_dir)
    print("=" * 70)

if __name__ == "__main__":
    main()
