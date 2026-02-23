"""
FREE ENERGY PORTFOLIO OPTIMIZATION ON HYPERBOLIC GEOMETRY

Combines:
- XY model spin dynamics
- Hyperbolic geometry from Ward clustering
- Entropy-regularized portfolio weights
- Comparison with Markowitz efficient frontier

Variables:
- theta_i: angular variables (XY spins) for each asset
- s_i = (cos(theta_i), sin(theta_i)): spin vectors
- z_i: hyperbolic positions from Ward tree embedding
- d_ij: hyperbolic distances
- J_ij = exp(-alpha * d_ij): geometry-based couplings
- w_i(theta) = softmax(beta * cos(theta_i - phi)): portfolio weights

Free Energy:
F({theta}) = -sum_{i<j} J_ij (s_i . s_j) - lambda * sum_i mu_i w_i - gamma * H(w)

where H(w) = -sum_i w_i log(w_i) is entropy (diversification)
"""

import numpy as np
import pandas as pd
import yfinance as yf
from scipy.cluster.hierarchy import linkage, to_tree
from scipy.spatial.distance import squareform
from scipy.optimize import minimize
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from matplotlib.gridspec import GridSpec
import warnings
warnings.filterwarnings('ignore')

# ═══════════════════════════════════════════════════════════════════════════════
# HYPERBOLIC GEOMETRY
# ═══════════════════════════════════════════════════════════════════════════════

def poincare_distance(z1, z2):
    """Hyperbolic distance in Poincare disk."""
    delta_sq = np.abs(z1 - z2) ** 2
    denom1 = np.maximum(1 - np.abs(z1) ** 2, 1e-10)
    denom2 = np.maximum(1 - np.abs(z2) ** 2, 1e-10)
    arg = 1 + 2 * delta_sq / (denom1 * denom2)
    return np.arccosh(np.maximum(arg, 1.0))


def poincare_geodesic(p1, p2, num_points=50):
    """Compute hyperbolic geodesic."""
    x1, y1 = p1.real, p1.imag
    x2, y2 = p2.real, p2.imag
    dist = np.sqrt((x2-x1)**2 + (y2-y1)**2)
    if dist < 1e-10:
        return np.array([[x1, y1]])
    cross = x1 * y2 - x2 * y1
    if abs(cross) < 1e-8:
        t = np.linspace(0, 1, num_points)
        return np.column_stack([x1 + t * (x2 - x1), y1 + t * (y2 - y1)])
    mx, my = (x1 + x2) / 2, (y1 + y2) / 2
    px, py = -(y2 - y1), (x2 - x1)
    a = 2 * (mx * px + my * py + px * (x1 - mx) + py * (y1 - my))
    b = (x1 - mx)**2 + (y1 - my)**2 - mx**2 - my**2 + 1
    if abs(a) < 1e-10:
        t = np.linspace(0, 1, num_points)
        return np.column_stack([x1 + t * (x2 - x1), y1 + t * (y2 - y1)])
    t_param = b / a
    cx, cy = mx + t_param * px, my + t_param * py
    R = np.sqrt((cx - x1)**2 + (cy - y1)**2)
    theta1 = np.arctan2(y1 - cy, x1 - cx)
    theta2 = np.arctan2(y2 - cy, x2 - cx)
    for arc_adjust in [0, 2*np.pi, -2*np.pi]:
        theta2_adj = theta2 + arc_adjust
        theta_mid = (theta1 + theta2_adj) / 2
        x_mid = cx + R * np.cos(theta_mid)
        y_mid = cy + R * np.sin(theta_mid)
        if x_mid**2 + y_mid**2 < 1:
            theta = np.linspace(theta1, theta2_adj, num_points)
            break
    else:
        theta = np.linspace(theta1, theta2, num_points)
    return np.column_stack([cx + R * np.cos(theta), cy + R * np.sin(theta)])


def tree_embed(tree_root, labels, boundary_radius=0.92):
    """Embed Ward tree into Poincare disk."""
    positions = {}
    
    def get_max_depth(node, depth=0):
        if node.is_leaf(): return depth
        return max(get_max_depth(node.get_left(), depth+1), 
                   get_max_depth(node.get_right(), depth+1))
    max_depth = max(get_max_depth(tree_root), 1)
    
    def traverse(node, angle_start, angle_end, depth=0):
        radius = boundary_radius if node.is_leaf() else boundary_radius * np.tanh(2.0 * depth / max_depth)
        angle = (angle_start + angle_end) / 2
        z = radius * np.exp(1j * angle)
        
        node_id = labels[node.id] if node.is_leaf() else f'node_{node.id}'
        positions[node_id] = z
        
        if not node.is_leaf():
            left, right = node.get_left(), node.get_right()
            total = left.get_count() + right.get_count()
            split = angle_start + (angle_end - angle_start) * left.get_count() / total
            traverse(left, angle_start, split, depth+1)
            traverse(right, split, angle_end, depth+1)
    
    traverse(tree_root, 0, 2*np.pi)
    return positions


# ═══════════════════════════════════════════════════════════════════════════════
# FREE ENERGY FUNCTIONAL
# ═══════════════════════════════════════════════════════════════════════════════

class FreeEnergyPortfolio:
    """
    Free Energy Portfolio Optimization on Hyperbolic Geometry
    
    F({theta}) = -sum_{i<j} J_ij (s_i . s_j) 
                 - lambda * sum_i mu_i w_i 
                 + gamma * sum_i w_i log(w_i)
    
    where:
    - s_i = (cos(theta_i), sin(theta_i)) are XY spins
    - J_ij = exp(-alpha * d_ij) are hyperbolic couplings
    - w_i = softmax(beta * cos(theta_i - phi)) are portfolio weights
    """
    
    def __init__(self, mu, Sigma, z_positions, labels, alpha=1.0, lam=1.0, gamma=0.1):
        """
        Parameters:
        - mu: expected returns (N,)
        - Sigma: covariance matrix (N, N)
        - z_positions: dict of hyperbolic positions {label: complex}
        - labels: list of asset labels
        - alpha: coupling decay rate
        - lam: return weight (lambda)
        - gamma: entropy regularization
        """
        self.mu = np.array(mu)
        self.Sigma = np.array(Sigma)
        self.labels = labels
        self.N = len(labels)
        self.alpha = alpha
        self.lam = lam
        self.gamma = gamma
        
        # Compute hyperbolic distances and couplings
        self.z = np.array([z_positions[label] for label in labels])
        self.d_H = np.zeros((self.N, self.N))
        for i in range(self.N):
            for j in range(i+1, self.N):
                d = poincare_distance(self.z[i], self.z[j])
                self.d_H[i, j] = d
                self.d_H[j, i] = d
        
        # Couplings: J_ij = exp(-alpha * d_ij)
        self.J = np.exp(-self.alpha * self.d_H)
        np.fill_diagonal(self.J, 0)  # No self-coupling
    
    def weights(self, theta, beta, phi=0.0):
        """
        Compute portfolio weights from spin angles using LOCAL alignment.
        
        w_i = softmax(beta * h_i)
        
        where h_i = sum_j J_ij cos(theta_i - theta_j) is the local field
        (how aligned spin i is with its geometry-weighted neighbors)
        
        At high beta (low T): weights concentrate on most aligned spins
        At low beta (high T): weights approach uniform
        """
        # Compute local field for each spin
        theta_diff = theta[:, None] - theta[None, :]  # (N, N)
        cos_diff = np.cos(theta_diff)
        local_field = np.sum(self.J * cos_diff, axis=1)  # Sum over neighbors
        
        # Add return preference
        local_field += self.lam * self.mu / (np.std(self.mu) + 1e-8)
        
        logits = beta * local_field
        # Stable softmax
        logits_max = np.max(logits)
        exp_logits = np.exp(logits - logits_max)
        return exp_logits / np.sum(exp_logits)
    
    def spin_vectors(self, theta):
        """Compute spin vectors s_i = (cos(theta_i), sin(theta_i))."""
        return np.column_stack([np.cos(theta), np.sin(theta)])
    
    def spin_interaction(self, theta):
        """Compute XY spin interaction: sum_{i<j} J_ij (s_i . s_j)."""
        # s_i . s_j = cos(theta_i - theta_j)
        theta_diff = theta[:, None] - theta[None, :]
        cos_diff = np.cos(theta_diff)
        # Sum over i < j with coupling weights
        interaction = 0.5 * np.sum(self.J * cos_diff)  # 0.5 because we count i,j and j,i
        return interaction
    
    def free_energy(self, theta, beta, phi=0.0):
        """
        Compute free energy F({theta}).
        
        F = -sum_{i<j} J_ij (s_i . s_j)  [spin alignment]
            - lambda * sum_i mu_i w_i     [expected return]
            + gamma * sum_i w_i log(w_i)  [negative entropy]
        """
        # Weights
        w = self.weights(theta, beta, phi)
        
        # Spin interaction (want to maximize -> negative in F)
        E_spin = -self.spin_interaction(theta)
        
        # Expected return (want to maximize -> negative in F)
        E_return = -self.lam * np.dot(self.mu, w)
        
        # Entropy (want to maximize -> add negative entropy to F)
        # H = -sum w log w, so -H = sum w log w
        w_safe = np.maximum(w, 1e-10)
        E_entropy = self.gamma * np.sum(w * np.log(w_safe))
        
        return E_spin + E_return + E_entropy
    
    def free_energy_grad(self, theta, beta, phi=0.0):
        """Gradient of free energy with respect to theta."""
        N = self.N
        grad = np.zeros(N)
        
        # Gradient of spin interaction
        # d/d(theta_i) sum_{j!=i} J_ij cos(theta_i - theta_j) = -sum_{j!=i} J_ij sin(theta_i - theta_j)
        for i in range(N):
            for j in range(N):
                if i != j:
                    grad[i] += self.J[i, j] * np.sin(theta[i] - theta[j])
        
        # Gradient of return and entropy terms through weights
        w = self.weights(theta, beta, phi)
        
        # dw_i/d(theta_k) = w_i * (delta_ik - w_k) * beta * (-sin(theta_k - phi))
        # This is complex, use numerical gradient for stability
        eps = 1e-5
        F0 = self.free_energy(theta, beta, phi)
        for i in range(N):
            theta_plus = theta.copy()
            theta_plus[i] += eps
            F_plus = self.free_energy(theta_plus, beta, phi)
            grad[i] = (F_plus - F0) / eps
        
        return grad
    
    def optimize(self, beta, phi=0.0, n_restarts=5, maxiter=500):
        """Minimize free energy using L-BFGS-B with multiple restarts."""
        best_theta = None
        best_F = np.inf
        best_phi = phi
        
        for restart in range(n_restarts):
            # Random initialization with different strategies
            if restart == 0:
                # Start with spins aligned by expected return
                theta0 = np.arctan2(self.mu, np.abs(self.mu) + 1e-6)
            else:
                # Random initialization
                theta0 = np.random.uniform(0, 2*np.pi, self.N)
            
            # Try different reference directions
            for phi_trial in [0, np.pi/4, np.pi/2, np.pi]:
                # Optimize
                result = minimize(
                    lambda t: self.free_energy(t, beta, phi_trial),
                    theta0,
                    method='L-BFGS-B',
                    options={'maxiter': maxiter, 'disp': False}
                )
                
                if result.fun < best_F:
                    best_F = result.fun
                    best_theta = result.x
                    best_phi = phi_trial
        
        return best_theta, best_F
    
    def portfolio_stats(self, theta, beta, phi=0.0):
        """Compute portfolio return and variance."""
        w = self.weights(theta, beta, phi)
        mu_p = np.dot(w, self.mu)
        sigma_p = np.sqrt(np.dot(w, np.dot(self.Sigma, w)))
        return mu_p, sigma_p, w


# ═══════════════════════════════════════════════════════════════════════════════
# MARKOWITZ EFFICIENT FRONTIER
# ═══════════════════════════════════════════════════════════════════════════════

def efficient_frontier(mu, Sigma, n_points=100):
    """Compute Markowitz efficient frontier."""
    from scipy.optimize import minimize
    
    N = len(mu)
    
    def portfolio_variance(w, Sigma):
        return np.dot(w, np.dot(Sigma, w))
    
    def portfolio_return(w, mu):
        return np.dot(w, mu)
    
    # Find min and max return portfolios
    # Min variance portfolio
    cons = [{'type': 'eq', 'fun': lambda w: np.sum(w) - 1}]
    bounds = [(0, 1) for _ in range(N)]
    
    result = minimize(
        lambda w: portfolio_variance(w, Sigma),
        np.ones(N) / N,
        method='SLSQP',
        bounds=bounds,
        constraints=cons
    )
    min_var_w = result.x
    min_ret = portfolio_return(min_var_w, mu)
    
    # Max return portfolio (all in highest return asset)
    max_ret = np.max(mu)
    
    # Generate frontier
    target_returns = np.linspace(min_ret, max_ret * 0.95, n_points)
    frontier_returns = []
    frontier_stds = []
    
    for target in target_returns:
        cons = [
            {'type': 'eq', 'fun': lambda w: np.sum(w) - 1},
            {'type': 'eq', 'fun': lambda w, t=target: portfolio_return(w, mu) - t}
        ]
        
        result = minimize(
            lambda w: portfolio_variance(w, Sigma),
            np.ones(N) / N,
            method='SLSQP',
            bounds=bounds,
            constraints=cons
        )
        
        if result.success:
            frontier_returns.append(portfolio_return(result.x, mu))
            frontier_stds.append(np.sqrt(portfolio_variance(result.x, Sigma)))
    
    return np.array(frontier_stds), np.array(frontier_returns)


def compute_benchmark_portfolios(mu, Sigma, rf=0.0):
    """
    Compute standard benchmark portfolios:
    - Minimum Variance
    - Maximum Sharpe Ratio (Tangency)
    - Equal Weight
    - Risk Parity (simplified)
    """
    from scipy.optimize import minimize
    
    N = len(mu)
    
    def portfolio_variance(w):
        return np.dot(w, np.dot(Sigma, w))
    
    def portfolio_return(w):
        return np.dot(w, mu)
    
    def portfolio_std(w):
        return np.sqrt(portfolio_variance(w))
    
    def neg_sharpe(w):
        ret = portfolio_return(w)
        std = portfolio_std(w)
        return -(ret - rf) / (std + 1e-10)
    
    bounds = [(0, 1) for _ in range(N)]
    cons = [{'type': 'eq', 'fun': lambda w: np.sum(w) - 1}]
    
    results = {}
    
    # 1. Equal Weight
    w_eq = np.ones(N) / N
    results['Equal Weight'] = {
        'weights': w_eq,
        'return': portfolio_return(w_eq),
        'std': portfolio_std(w_eq),
        'color': '#00ff88',
        'marker': 's'
    }
    
    # 2. Minimum Variance
    res = minimize(portfolio_variance, w_eq, method='SLSQP', bounds=bounds, constraints=cons)
    if res.success:
        results['Min Variance'] = {
            'weights': res.x,
            'return': portfolio_return(res.x),
            'std': portfolio_std(res.x),
            'color': '#00d4ff',
            'marker': '^'
        }
    
    # 3. Maximum Sharpe Ratio
    res = minimize(neg_sharpe, w_eq, method='SLSQP', bounds=bounds, constraints=cons)
    if res.success:
        results['Max Sharpe'] = {
            'weights': res.x,
            'return': portfolio_return(res.x),
            'std': portfolio_std(res.x),
            'color': '#ffd700',
            'marker': '*'
        }
    
    # 4. Risk Parity (inverse volatility weighted)
    vols = np.sqrt(np.diag(Sigma))
    w_rp = (1 / vols) / np.sum(1 / vols)
    results['Risk Parity'] = {
        'weights': w_rp,
        'return': portfolio_return(w_rp),
        'std': portfolio_std(w_rp),
        'color': '#ff6b6b',
        'marker': 'D'
    }
    
    # 5. Maximum Return (100% in best asset)
    best_idx = np.argmax(mu)
    w_max = np.zeros(N)
    w_max[best_idx] = 1.0
    results['Max Return'] = {
        'weights': w_max,
        'return': portfolio_return(w_max),
        'std': portfolio_std(w_max),
        'color': '#ff4444',
        'marker': 'v'
    }
    
    return results


# ═══════════════════════════════════════════════════════════════════════════════
# DATA
# ═══════════════════════════════════════════════════════════════════════════════

SP500_TICKERS = [
    'AAPL', 'MSFT', 'GOOGL', 'AMZN', 'NVDA', 'META', 'TSLA', 'BRK-B', 'UNH', 'JNJ',
    'XOM', 'JPM', 'V', 'PG', 'MA', 'HD', 'CVX', 'MRK', 'ABBV', 'LLY',
    'PEP', 'KO', 'COST', 'AVGO', 'TMO', 'MCD', 'WMT', 'CSCO', 'ACN', 'ABT',
    'DHR', 'NEE', 'VZ', 'ADBE', 'CMCSA', 'NKE', 'PM', 'TXN', 'BMY', 'UPS',
    'RTX', 'HON', 'QCOM', 'LOW', 'ORCL', 'MS', 'SPGI', 'GS', 'BLK', 'AMD'
]

SECTOR_COLORS = {
    'Tech': '#00e5ff', 'Finance': '#ff5252', 'Healthcare': '#69f0ae',
    'Consumer': '#ffd740', 'Energy': '#ff6e40', 'Industrial': '#b388ff', 'Telecom': '#f48fb1'
}

SECTOR_MAP = {
    'AAPL': 'Tech', 'MSFT': 'Tech', 'GOOGL': 'Tech', 'AMZN': 'Tech', 'NVDA': 'Tech',
    'META': 'Tech', 'TSLA': 'Tech', 'AVGO': 'Tech', 'CSCO': 'Tech', 'ADBE': 'Tech',
    'TXN': 'Tech', 'QCOM': 'Tech', 'ORCL': 'Tech', 'AMD': 'Tech', 'ACN': 'Tech',
    'JPM': 'Finance', 'V': 'Finance', 'MA': 'Finance', 'MS': 'Finance', 'GS': 'Finance',
    'SPGI': 'Finance', 'BLK': 'Finance', 'BRK-B': 'Finance',
    'UNH': 'Healthcare', 'JNJ': 'Healthcare', 'MRK': 'Healthcare', 'ABBV': 'Healthcare',
    'LLY': 'Healthcare', 'TMO': 'Healthcare', 'ABT': 'Healthcare', 'DHR': 'Healthcare', 'BMY': 'Healthcare',
    'PG': 'Consumer', 'HD': 'Consumer', 'PEP': 'Consumer', 'KO': 'Consumer', 'COST': 'Consumer',
    'MCD': 'Consumer', 'WMT': 'Consumer', 'NKE': 'Consumer', 'LOW': 'Consumer', 'PM': 'Consumer',
    'XOM': 'Energy', 'CVX': 'Energy', 'NEE': 'Energy',
    'HON': 'Industrial', 'UPS': 'Industrial', 'RTX': 'Industrial',
    'VZ': 'Telecom', 'CMCSA': 'Telecom',
}


def download_data():
    print("[1] Downloading S&P 500 weekly data...")
    data = yf.download(SP500_TICKERS, period='2y', interval='1wk', auto_adjust=True, progress=False)
    prices = data['Close'] if 'Close' in data.columns.get_level_values(0) else data
    prices = prices.dropna(axis=1, thresh=int(len(prices) * 0.8)).dropna()
    returns = np.log(prices / prices.shift(1)).dropna()
    print(f"    {len(returns.columns)} tickers, {len(returns)} weeks")
    return returns


# ═══════════════════════════════════════════════════════════════════════════════
# VISUALIZATION
# ═══════════════════════════════════════════════════════════════════════════════

def create_figure(model, temperatures, results, frontier_std, frontier_ret, labels, benchmarks=None):
    """Create comprehensive visualization."""
    
    fig = plt.figure(figsize=(24, 18), facecolor='#080810')
    gs = GridSpec(2, 3, figure=fig, height_ratios=[1, 1], hspace=0.25, wspace=0.2)
    
    # ═══════════════════════════════════════════════════════════════════════════
    # TOP LEFT: Efficient Frontier with Temperature Points and Benchmarks
    # ═══════════════════════════════════════════════════════════════════════════
    ax1 = fig.add_subplot(gs[0, 0], facecolor='#080810')
    
    # Plot Markowitz frontier
    ax1.plot(frontier_std * np.sqrt(52) * 100, frontier_ret * 52 * 100, 
             'w-', linewidth=3, label='Markowitz Frontier', zorder=1)
    ax1.fill_between(frontier_std * np.sqrt(52) * 100, frontier_ret * 52 * 100,
                     alpha=0.1, color='white')
    
    # Plot benchmark portfolios
    if benchmarks:
        for name, data in benchmarks.items():
            std_ann = data['std'] * np.sqrt(52) * 100
            ret_ann = data['return'] * 52 * 100
            ax1.scatter(std_ann, ret_ann, c=data['color'], s=250, 
                       marker=data['marker'], edgecolors='white', linewidth=2,
                       zorder=5, label=name)
            # Add label
            if name == 'Min Variance':
                offset = (-15, -25)
            elif name == 'Max Sharpe':
                offset = (15, 10)
            elif name == 'Equal Weight':
                offset = (-20, 15)
            elif name == 'Risk Parity':
                offset = (15, -20)
            else:
                offset = (10, 10)
            
            ha = 'left' if offset[0] > 0 else 'right'
            ax1.annotate(name, (std_ann, ret_ann), 
                        xytext=offset, textcoords='offset points',
                        fontsize=9, color=data['color'], fontweight='bold', ha=ha)
    
    # Plot temperature sweep results - 8 key points
    temps = list(results.keys())
    stds = [results[T]['sigma'] * np.sqrt(52) * 100 for T in temps]
    rets = [results[T]['mu'] * 52 * 100 for T in temps]
    
    # Color gradient from red (low T) to blue (high T)
    cmap = plt.cm.coolwarm_r
    colors = [cmap(i / (len(temps) - 1)) for i in range(len(temps))]
    
    # Connect with line first
    ax1.plot(stds, rets, '-', color='#ffaa00', linewidth=3, alpha=0.8, zorder=2,
             label='Free Energy Path')
    
    # Plot each temperature point with large marker
    for i, T in enumerate(temps):
        ax1.scatter(stds[i], rets[i], c=[colors[i]], s=350, edgecolors='white', 
                    linewidth=2.5, zorder=4, marker='o')
    
    # Create a separate legend/table for temperature points instead of crowded labels
    # Only label a few key points on the plot
    key_points = [0, 4, 6, 7]  # T=0.1, T=2.0, T=10.0, T=30.0
    key_offsets = [
        (25, -30),   # T=0.1
        (30, 15),    # T=2.0
        (-50, 15),   # T=10.0
        (-55, 5),    # T=30.0
    ]
    
    for j, i in enumerate(key_points):
        T = temps[i]
        offset = key_offsets[j]
        ha = 'left' if offset[0] > 0 else 'right'
        
        ax1.annotate(f'T={T}', (stds[i], rets[i]), 
                     xytext=offset, textcoords='offset points',
                     fontsize=12, color='white', fontweight='bold',
                     ha=ha,
                     arrowprops=dict(arrowstyle='->', color='white', alpha=0.7, lw=1.5),
                     bbox=dict(boxstyle='round,pad=0.4', facecolor=colors[i], 
                               edgecolor='white', alpha=0.95, linewidth=1.5))
    
    # Add a table showing all 8 temperature points
    table_text = "  T      Return   Vol\n" + "-" * 22 + "\n"
    for i, T in enumerate(temps):
        table_text += f"{T:5.1f}    {rets[i]:5.1f}%   {stds[i]:4.1f}%\n"
    
    ax1.text(0.98, 0.60, table_text, transform=ax1.transAxes, fontsize=9,
             verticalalignment='top', horizontalalignment='right',
             color='white', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='#1a1a2e', edgecolor='#4a6fa5', alpha=0.95))
    
    # Add benchmark table
    if benchmarks:
        bench_text = "BENCHMARKS\n" + "-" * 22 + "\n"
        for name, data in benchmarks.items():
            if name != 'Max Return':  # Skip max return as it's extreme
                ret_ann = data['return'] * 52 * 100
                std_ann = data['std'] * np.sqrt(52) * 100
                bench_text += f"{name[:12]:<12} {ret_ann:5.1f}% {std_ann:4.1f}%\n"
        
        ax1.text(0.98, 0.25, bench_text, transform=ax1.transAxes, fontsize=9,
                 verticalalignment='top', horizontalalignment='right',
                 color='#00ff88', fontfamily='monospace',
                 bbox=dict(boxstyle='round', facecolor='#1a1a2e', edgecolor='#00ff88', alpha=0.95))
    
    ax1.set_xlabel('Annualized Volatility (%)', fontsize=13, color='white')
    ax1.set_ylabel('Annualized Return (%)', fontsize=13, color='white')
    ax1.set_title('EFFICIENT FRONTIER: Free Energy vs Benchmarks\n'
                  'Temperature sweep + Min Var / Max Sharpe / Risk Parity', 
                  fontsize=14, color='white', fontweight='bold')
    ax1.tick_params(colors='white', labelsize=11)
    ax1.spines['bottom'].set_color('#4a6fa5')
    ax1.spines['left'].set_color('#4a6fa5')
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)
    ax1.grid(True, alpha=0.2, color='#4a6fa5')
    ax1.legend(loc='lower right', fontsize=9, facecolor='#1a1a2e', edgecolor='#4a6fa5', 
               labelcolor='white', ncol=2)
    
    # Add text box explaining the temperature meaning
    textstr = 'Low T (red): High risk/return\nHigh T (blue): Low risk/return'
    ax1.text(0.02, 0.98, textstr, transform=ax1.transAxes, fontsize=10,
             verticalalignment='top', color='white', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='#1a1a2e', edgecolor='#4a6fa5', alpha=0.9))
    
    # ═══════════════════════════════════════════════════════════════════════════
    # TOP MIDDLE: Poincare Disk at Low Temperature (Concentrated)
    # ═══════════════════════════════════════════════════════════════════════════
    T_low = temps[0]  # Lowest temperature (most concentrated)
    ax2 = fig.add_subplot(gs[0, 1], facecolor='#080810')
    ax2.set_aspect('equal')
    
    plot_poincare_state(ax2, model, results[T_low], labels, f'LOW T = {T_low:.2f} (Concentrated)')
    
    # ═══════════════════════════════════════════════════════════════════════════
    # TOP RIGHT: Poincare Disk at High Temperature (Diversified)
    # ═══════════════════════════════════════════════════════════════════════════
    T_high = temps[-1]  # Highest temperature (most uniform)
    ax3 = fig.add_subplot(gs[0, 2], facecolor='#080810')
    ax3.set_aspect('equal')
    
    plot_poincare_state(ax3, model, results[T_high], labels, f'HIGH T = {T_high:.2f} (Diversified)')
    
    # ═══════════════════════════════════════════════════════════════════════════
    # BOTTOM LEFT: Weight Evolution with Temperature
    # ═══════════════════════════════════════════════════════════════════════════
    ax4 = fig.add_subplot(gs[1, 0], facecolor='#080810')
    
    # Stack plot of weights vs temperature
    weight_matrix = np.array([results[T]['weights'] for T in temps])
    
    # Sort by average weight for cleaner visualization
    avg_weights = np.mean(weight_matrix, axis=0)
    sort_idx = np.argsort(avg_weights)[::-1][:15]  # Top 15 assets
    
    for i, idx in enumerate(sort_idx):
        color = SECTOR_COLORS.get(SECTOR_MAP.get(labels[idx], 'Tech'), '#ffffff')
        ax4.plot(temps, weight_matrix[:, idx], '-', color=color, linewidth=2, 
                 label=labels[idx], alpha=0.8)
    
    ax4.set_xlabel('Temperature T', fontsize=12, color='white')
    ax4.set_ylabel('Portfolio Weight', fontsize=12, color='white')
    ax4.set_title('WEIGHT EVOLUTION vs TEMPERATURE\n(Top 15 assets)', 
                  fontsize=14, color='white', fontweight='bold')
    ax4.tick_params(colors='white')
    ax4.spines['bottom'].set_color('#4a6fa5')
    ax4.spines['left'].set_color('#4a6fa5')
    ax4.spines['top'].set_visible(False)
    ax4.spines['right'].set_visible(False)
    ax4.grid(True, alpha=0.2, color='#4a6fa5')
    ax4.legend(loc='upper right', fontsize=7, ncol=3, facecolor='#1a1a2e', 
               edgecolor='#4a6fa5', labelcolor='white')
    ax4.set_xlim(max(temps), min(temps))  # Reverse so low T is on right
    
    # ═══════════════════════════════════════════════════════════════════════════
    # BOTTOM MIDDLE: Entropy vs Temperature
    # ═══════════════════════════════════════════════════════════════════════════
    ax5 = fig.add_subplot(gs[1, 1], facecolor='#080810')
    
    entropies = []
    for T in temps:
        w = results[T]['weights']
        w_safe = np.maximum(w, 1e-10)
        H = -np.sum(w * np.log(w_safe))
        entropies.append(H)
    
    max_entropy = np.log(len(labels))  # Uniform distribution
    
    ax5.plot(temps, entropies, 'o-', color='#00e5ff', linewidth=2, markersize=8)
    ax5.axhline(y=max_entropy, color='#ff6b6b', linestyle='--', linewidth=2, 
                label=f'Max entropy (uniform) = {max_entropy:.2f}')
    
    ax5.set_xlabel('Temperature T', fontsize=12, color='white')
    ax5.set_ylabel('Portfolio Entropy H(w)', fontsize=12, color='white')
    ax5.set_title('ENTROPY (DIVERSIFICATION) vs TEMPERATURE', 
                  fontsize=14, color='white', fontweight='bold')
    ax5.tick_params(colors='white')
    ax5.spines['bottom'].set_color('#4a6fa5')
    ax5.spines['left'].set_color('#4a6fa5')
    ax5.spines['top'].set_visible(False)
    ax5.spines['right'].set_visible(False)
    ax5.grid(True, alpha=0.2, color='#4a6fa5')
    ax5.legend(loc='lower right', facecolor='#1a1a2e', edgecolor='#4a6fa5', labelcolor='white')
    ax5.set_xlim(max(temps), min(temps))
    
    # ═══════════════════════════════════════════════════════════════════════════
    # BOTTOM RIGHT: Coupling Matrix (J_ij)
    # ═══════════════════════════════════════════════════════════════════════════
    ax6 = fig.add_subplot(gs[1, 2], facecolor='#080810')
    
    im = ax6.imshow(model.J, cmap='viridis', aspect='equal')
    ax6.set_title('COUPLING MATRIX J_ij = exp(-alpha * d_H)\n(Hyperbolic geometry)', 
                  fontsize=14, color='white', fontweight='bold')
    ax6.set_xticks(range(0, len(labels), 5))
    ax6.set_yticks(range(0, len(labels), 5))
    ax6.set_xticklabels([labels[i] for i in range(0, len(labels), 5)], rotation=90, fontsize=7, color='white')
    ax6.set_yticklabels([labels[i] for i in range(0, len(labels), 5)], fontsize=7, color='white')
    
    cbar = plt.colorbar(im, ax=ax6, shrink=0.8)
    cbar.set_label('Coupling Strength', color='white')
    cbar.ax.yaxis.set_tick_params(color='white')
    plt.setp(plt.getp(cbar.ax.axes, 'yticklabels'), color='white')
    
    # Main title
    fig.suptitle('FREE ENERGY PORTFOLIO OPTIMIZATION ON HYPERBOLIC GEOMETRY\n'
                 r'$F(\{\theta\}) = -\sum_{i<j} J_{ij}(s_i \cdot s_j) - \lambda\sum_i \mu_i w_i + \gamma\sum_i w_i\log w_i$',
                 fontsize=18, color='white', fontweight='bold', y=0.98)
    
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    return fig


def plot_poincare_state(ax, model, result, labels, title):
    """Plot Poincare disk with current XY spin state."""
    
    theta = result['theta']
    weights = result['weights']
    N = len(labels)
    
    # Boundary
    boundary = Circle((0, 0), 1, fill=False, color='#4a6fa5', linewidth=2)
    ax.add_patch(boundary)
    
    # Inner shading
    for r in np.linspace(0.95, 0.1, 10):
        ax.add_patch(Circle((0, 0), r, fill=True, facecolor='#1a2a4a', alpha=0.02*(1-r)))
    
    # Draw spin directions as arrows from each node
    for i, label in enumerate(labels):
        z = model.z[i]
        color = SECTOR_COLORS.get(SECTOR_MAP.get(label, 'Tech'), '#ffffff')
        
        # Node size by weight
        size = 30 + 800 * weights[i]
        ax.scatter(z.real, z.imag, s=size, c=color, edgecolors='white', 
                   linewidth=0.8, zorder=5, alpha=0.9)
        
        # Draw spin arrow
        arrow_len = 0.08
        dx = arrow_len * np.cos(theta[i])
        dy = arrow_len * np.sin(theta[i])
        ax.arrow(z.real, z.imag, dx, dy, head_width=0.02, head_length=0.01,
                 fc=color, ec='white', linewidth=0.5, zorder=6)
    
    # Draw high-coupling connections
    for i in range(N):
        for j in range(i+1, N):
            if model.J[i, j] > 0.5:  # Strong coupling
                geo = poincare_geodesic(model.z[i], model.z[j])
                alpha = 0.2 + 0.3 * model.J[i, j]
                ax.plot(geo[:, 0], geo[:, 1], color='#4a90d9', linewidth=1, alpha=alpha)
    
    ax.set_xlim(-1.15, 1.15)
    ax.set_ylim(-1.15, 1.15)
    ax.axis('off')
    ax.set_title(title, fontsize=12, color='white', fontweight='bold')
    
    # Legend
    legend_elements = [plt.scatter([], [], c=color, s=60, label=sector, edgecolors='white')
                       for sector, color in list(SECTOR_COLORS.items())[:4]]
    ax.legend(handles=legend_elements, loc='upper left', fontsize=7,
              framealpha=0.8, facecolor='#101020', edgecolor='#4a6fa5', labelcolor='white')


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 70)
    print("  FREE ENERGY PORTFOLIO OPTIMIZATION")
    print("  XY Model on Hyperbolic Geometry")
    print("=" * 70)
    
    # Download data
    returns = download_data()
    labels = list(returns.columns)
    N = len(labels)
    
    # Compute statistics
    print("\n[2] Computing return statistics...")
    mu_raw = returns.mean().values  # Expected returns
    # Scale expected returns for better differentiation
    mu = (mu_raw - mu_raw.mean()) / mu_raw.std()  # Standardized
    mu = mu_raw  # Use raw but the optimization will scale
    Sigma = returns.cov().values  # Covariance matrix
    corr = returns.corr().clip(-1, 1)
    
    # Ward clustering and hyperbolic embedding
    print("[3] Ward clustering and hyperbolic embedding...")
    D = np.sqrt((1 - corr.values) / 2)
    np.fill_diagonal(D, 0)
    link = linkage(squareform(D), method='ward')
    tree_root, _ = to_tree(link, rd=True)
    z_positions = tree_embed(tree_root, labels)
    
    # Create model
    print("[4] Creating free energy model...")
    model = FreeEnergyPortfolio(
        mu=mu,
        Sigma=Sigma,
        z_positions=z_positions,
        labels=labels,
        alpha=0.3,      # Coupling decay rate (smaller = longer range)
        lam=50.0,       # Return weight (stronger)
        gamma=0.02      # Entropy regularization (weaker = more concentration)
    )
    
    # Temperature sweep - 8 key points for clear visualization
    print("[5] Temperature sweep optimization...")
    temperatures = np.array([0.1, 0.3, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0])
    results = {}
    
    for T in temperatures:
        beta = 1.0 / T
        theta_opt, F_opt = model.optimize(beta, phi=0.0, n_restarts=3, maxiter=200)
        mu_p, sigma_p, w = model.portfolio_stats(theta_opt, beta)
        
        results[T] = {
            'theta': theta_opt,
            'weights': w,
            'mu': mu_p,
            'sigma': sigma_p,
            'F': F_opt
        }
        print(f"    T={T:.3f}: mu={mu_p*52*100:.2f}%, sigma={sigma_p*np.sqrt(52)*100:.2f}%")
    
    # Compute Markowitz frontier
    print("\n[6] Computing Markowitz efficient frontier...")
    frontier_std, frontier_ret = efficient_frontier(mu, Sigma, n_points=50)
    
    # Compute benchmark portfolios
    print("[7] Computing benchmark portfolios...")
    benchmarks = compute_benchmark_portfolios(mu, Sigma)
    for name, data in benchmarks.items():
        print(f"    {name}: mu={data['return']*52*100:.2f}%, sigma={data['std']*np.sqrt(52)*100:.2f}%")
    
    # Create visualization
    print("\n[8] Creating visualization...")
    fig = create_figure(model, list(results.keys()), results, frontier_std, frontier_ret, labels, benchmarks)
    
    # Save
    output_path = r'C:\Users\Admin\Downloads\sp500_free_energy_portfolio.png'
    fig.savefig(output_path, dpi=200, bbox_inches='tight', facecolor='#080810')
    print(f"\n[OK] Saved: {output_path}")
    
    # Print summary
    print("\n" + "=" * 70)
    print("  INTERPRETATION")
    print("=" * 70)
    print("""
    HIGH TEMPERATURE (T >> 1):
    - beta = 1/T is small
    - Weights approach uniform distribution
    - Maximum entropy / diversification
    - Low expected return, low risk
    
    LOW TEMPERATURE (T << 1):
    - beta = 1/T is large
    - Weights concentrate on aligned spins
    - Geometry-aware selection
    - Higher expected return, higher risk
    
    OPTIMAL TEMPERATURE:
    - Balances return vs risk
    - Respects hyperbolic geometry (sector structure)
    - Provides diversification through entropy term
    """)
    
    plt.show()


if __name__ == '__main__':
    main()
