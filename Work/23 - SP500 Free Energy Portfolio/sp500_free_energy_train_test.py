"""
FREE ENERGY PORTFOLIO - TRAIN/TEST SPLIT

Data: Jan 2023 - Jan 2026 (3 years)
Training: Jan 2023 - Jan 2025 (2 years) - estimate mu, Sigma, clustering
Testing: Jan 2025 - Jan 2026 (1 year) - actual portfolio performance

Saves all plots to: C:/Users/Admin/Downloads/Market_plots/
"""

import numpy as np
import pandas as pd
import yfinance as yf
from scipy.cluster.hierarchy import linkage, to_tree
from scipy.spatial.distance import squareform
from scipy.optimize import minimize
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import os
import warnings
warnings.filterwarnings('ignore')

# ═══════════════════════════════════════════════════════════════════════════════
# CREATE OUTPUT FOLDER
# ═══════════════════════════════════════════════════════════════════════════════

OUTPUT_DIR = r'C:\Users\Admin\Downloads\Market_plots'
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ═══════════════════════════════════════════════════════════════════════════════
# HELPER FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════════

def poincare_distance(z1, z2):
    delta_sq = np.abs(z1 - z2) ** 2
    denom1 = np.maximum(1 - np.abs(z1) ** 2, 1e-10)
    denom2 = np.maximum(1 - np.abs(z2) ** 2, 1e-10)
    arg = 1 + 2 * delta_sq / (denom1 * denom2)
    return np.arccosh(np.maximum(arg, 1.0))

def poincare_geodesic(p1, p2, num_points=50):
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
    positions = {}
    def get_max_depth(node, depth=0):
        if node.is_leaf(): return depth
        return max(get_max_depth(node.get_left(), depth+1), get_max_depth(node.get_right(), depth+1))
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


class FreeEnergyPortfolio:
    def __init__(self, mu, Sigma, z_positions, labels, alpha=1.0, lam=1.0, gamma=0.1):
        self.mu = np.array(mu)
        self.Sigma = np.array(Sigma)
        self.labels = labels
        self.N = len(labels)
        self.alpha = alpha
        self.lam = lam
        self.gamma = gamma
        self.z = np.array([z_positions[label] for label in labels])
        self.d_H = np.zeros((self.N, self.N))
        for i in range(self.N):
            for j in range(i+1, self.N):
                d = poincare_distance(self.z[i], self.z[j])
                self.d_H[i, j] = d
                self.d_H[j, i] = d
        self.J = np.exp(-self.alpha * self.d_H)
        np.fill_diagonal(self.J, 0)
    
    def weights(self, theta, beta, phi=0.0):
        """
        Compute portfolio weights using spin alignment with return-weighted direction.
        
        Key insight: 
        - φ (reference direction) is set to favor high-return assets
        - w_i ∝ exp(β * [geometry_term + return_alignment_term])
        
        At low T (large β):
        - Weights concentrate on assets aligned with high-return direction
        - Geometry (clustering) still matters for tie-breaking
        
        At high T (small β):
        - Weights become more uniform
        - Entropy dominates
        """
        theta_diff = theta[:, None] - theta[None, :]
        cos_diff = np.cos(theta_diff)
        
        # Geometry term: alignment with hyperbolic neighbors
        h_geometry = np.sum(self.J * cos_diff, axis=1)
        h_geometry /= (np.max(np.abs(h_geometry)) + 1e-8)  # Normalize to [-1, 1]
        
        # Return term: alignment with return-weighted direction
        # High-return assets define the "target" direction
        mu_normalized = self.mu / (np.std(self.mu) + 1e-8)
        
        # Compute return-weighted reference direction
        # φ_target = angle of average return-weighted spin
        phi_target = np.arctan2(
            np.sum(mu_normalized * np.sin(theta)),
            np.sum(mu_normalized * np.cos(theta))
        )
        
        # Alignment with return-favoring direction
        h_return = np.cos(theta - phi_target) * np.abs(mu_normalized)
        h_return /= (np.max(np.abs(h_return)) + 1e-8)  # Normalize
        
        # Combine: geometry matters more at low T, both matter at mid T
        # Use temperature to interpolate between pure return and pure geometry
        T = 1.0 / max(beta, 1e-3)
        geometry_mix = np.tanh(T)  # 0 at low T, 1 at high T
        
        h_total = (1 - geometry_mix) * h_return + geometry_mix * h_geometry
        
        # Softmax with temperature
        logits = beta * h_total
        logits_max = np.max(logits)
        exp_logits = np.exp(logits - logits_max)
        
        return exp_logits / np.sum(exp_logits)
    
    def spin_interaction(self, theta):
        theta_diff = theta[:, None] - theta[None, :]
        cos_diff = np.cos(theta_diff)
        return 0.5 * np.sum(self.J * cos_diff)
    
    def free_energy(self, theta, beta, phi=0.0):
        """
        Free energy functional:
        
        F({θ_i}) = -∑_{i<j} J_ij cos(θ_i - θ_j)     [Spin alignment - minimize]
                   - λ ∑_i μ_i w_i(θ)               [Return - maximize]
                   + γ ∑_i w_i log(w_i)             [Entropy penalty]
        
        The spin alignment term encourages correlated assets to align.
        The return term rewards portfolios with high expected return.
        The entropy term penalizes concentration.
        """
        w = self.weights(theta, beta, phi)
        
        # Spin-spin interaction (XY model)
        E_spin = -self.spin_interaction(theta)
        
        # Expected return (negative because we minimize F)
        E_return = -self.lam * np.dot(self.mu, w)
        
        # Entropy regularization
        w_safe = np.maximum(w, 1e-10)
        E_entropy = self.gamma * np.sum(w * np.log(w_safe))
        
        return E_spin + E_return + E_entropy
    
    def optimize(self, beta, phi=0.0, n_restarts=5, maxiter=500):
        best_theta = None
        best_F = np.inf
        for restart in range(n_restarts):
            if restart == 0:
                theta0 = np.arctan2(self.mu, np.abs(self.mu) + 1e-6)
            else:
                theta0 = np.random.uniform(0, 2*np.pi, self.N)
            for phi_trial in [0, np.pi/4, np.pi/2, np.pi]:
                result = minimize(lambda t: self.free_energy(t, beta, phi_trial), theta0,
                                  method='L-BFGS-B', options={'maxiter': maxiter, 'disp': False})
                if result.fun < best_F:
                    best_F = result.fun
                    best_theta = result.x
        return best_theta, best_F
    
    def portfolio_stats(self, theta, beta, phi=0.0):
        w = self.weights(theta, beta, phi)
        mu_p = np.dot(w, self.mu)
        sigma_p = np.sqrt(np.dot(w, np.dot(self.Sigma, w)))
        return mu_p, sigma_p, w


def compute_benchmark_portfolios(mu, Sigma, rf=0.0):
    N = len(mu)
    def portfolio_variance(w): return np.dot(w, np.dot(Sigma, w))
    def portfolio_return(w): return np.dot(w, mu)
    def portfolio_std(w): return np.sqrt(portfolio_variance(w))
    def neg_sharpe(w): return -(portfolio_return(w) - rf) / (portfolio_std(w) + 1e-10)
    bounds = [(0, 1) for _ in range(N)]
    cons = [{'type': 'eq', 'fun': lambda w: np.sum(w) - 1}]
    results = {}
    w_eq = np.ones(N) / N
    results['Equal Weight'] = {'weights': w_eq, 'return': portfolio_return(w_eq), 
                                'std': portfolio_std(w_eq), 'color': '#00ff88', 'marker': 's'}
    res = minimize(portfolio_variance, w_eq, method='SLSQP', bounds=bounds, constraints=cons)
    if res.success:
        results['Min Variance'] = {'weights': res.x, 'return': portfolio_return(res.x),
                                    'std': portfolio_std(res.x), 'color': '#00d4ff', 'marker': '^'}
    res = minimize(neg_sharpe, w_eq, method='SLSQP', bounds=bounds, constraints=cons)
    if res.success:
        results['Max Sharpe'] = {'weights': res.x, 'return': portfolio_return(res.x),
                                  'std': portfolio_std(res.x), 'color': '#ffd700', 'marker': '*'}
    vols = np.sqrt(np.diag(Sigma))
    w_rp = (1 / vols) / np.sum(1 / vols)
    results['Risk Parity'] = {'weights': w_rp, 'return': portfolio_return(w_rp),
                               'std': portfolio_std(w_rp), 'color': '#ff6b6b', 'marker': 'D'}
    return results


def efficient_frontier(mu, Sigma, n_points=100):
    N = len(mu)
    def portfolio_variance(w): return np.dot(w, np.dot(Sigma, w))
    def portfolio_return(w): return np.dot(w, mu)
    cons = [{'type': 'eq', 'fun': lambda w: np.sum(w) - 1}]
    bounds = [(0, 1) for _ in range(N)]
    result = minimize(portfolio_variance, np.ones(N)/N, method='SLSQP', bounds=bounds, constraints=cons)
    min_ret = portfolio_return(result.x)
    max_ret = np.max(mu) * 0.95
    target_returns = np.linspace(min_ret, max_ret, n_points)
    frontier_returns, frontier_stds = [], []
    for target in target_returns:
        cons = [{'type': 'eq', 'fun': lambda w: np.sum(w) - 1},
                {'type': 'eq', 'fun': lambda w, t=target: portfolio_return(w) - t}]
        result = minimize(portfolio_variance, np.ones(N)/N, method='SLSQP', bounds=bounds, constraints=cons)
        if result.success:
            frontier_returns.append(portfolio_return(result.x))
            frontier_stds.append(np.sqrt(portfolio_variance(result.x)))
    return np.array(frontier_stds), np.array(frontier_returns)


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


# ═══════════════════════════════════════════════════════════════════════════════
# PLOTTING FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════════

def plot_efficient_frontier(temps, results, frontier_std, frontier_ret, benchmarks, output_path):
    """Plot efficient frontier with temperature sweep and benchmarks."""
    fig, ax = plt.subplots(figsize=(14, 10), facecolor='#080810')
    ax.set_facecolor('#080810')
    
    ax.plot(frontier_std * np.sqrt(52) * 100, frontier_ret * 52 * 100, 
            'w-', linewidth=3, label='Markowitz Frontier', zorder=1)
    ax.fill_between(frontier_std * np.sqrt(52) * 100, frontier_ret * 52 * 100, alpha=0.1, color='white')
    
    for name, data in benchmarks.items():
        std_ann = data['std'] * np.sqrt(52) * 100
        ret_ann = data['return'] * 52 * 100
        ax.scatter(std_ann, ret_ann, c=data['color'], s=300, marker=data['marker'], 
                   edgecolors='white', linewidth=2, zorder=5, label=name)
    
    stds = [results[T]['sigma'] * np.sqrt(52) * 100 for T in temps]
    rets = [results[T]['mu'] * 52 * 100 for T in temps]
    cmap = plt.cm.coolwarm_r
    colors = [cmap(i / (len(temps) - 1)) for i in range(len(temps))]
    
    ax.plot(stds, rets, '-', color='#ffaa00', linewidth=3, alpha=0.8, zorder=2, label='Free Energy Path')
    
    for i, T in enumerate(temps):
        ax.scatter(stds[i], rets[i], c=[colors[i]], s=300, edgecolors='white', linewidth=2, zorder=4)
        ax.annotate(f'T={T}', (stds[i], rets[i]), xytext=(10, 10 - i*5), textcoords='offset points',
                    fontsize=10, color='white', fontweight='bold',
                    bbox=dict(boxstyle='round,pad=0.3', facecolor=colors[i], edgecolor='white', alpha=0.9))
    
    ax.set_xlabel('Annualized Volatility (%)', fontsize=14, color='white')
    ax.set_ylabel('Annualized Return (%)', fontsize=14, color='white')
    ax.set_title('EFFICIENT FRONTIER (Training: Jan 2023 - Jan 2025)\nFree Energy vs Benchmarks', 
                 fontsize=16, color='white', fontweight='bold')
    ax.tick_params(colors='white', labelsize=12)
    ax.spines['bottom'].set_color('#4a6fa5')
    ax.spines['left'].set_color('#4a6fa5')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(True, alpha=0.2, color='#4a6fa5')
    ax.legend(loc='lower right', fontsize=11, facecolor='#1a1a2e', edgecolor='#4a6fa5', labelcolor='white')
    
    plt.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches='tight', facecolor='#080810')
    plt.close()
    print(f"    Saved: {output_path}")


def plot_poincare_disk(model, result, labels, title, output_path):
    """Plot Poincare disk state."""
    fig, ax = plt.subplots(figsize=(12, 12), facecolor='#080810')
    ax.set_facecolor('#080810')
    ax.set_aspect('equal')
    
    theta = result['theta']
    weights = result['weights']
    N = len(labels)
    
    boundary = Circle((0, 0), 1, fill=False, color='#4a6fa5', linewidth=3)
    ax.add_patch(boundary)
    
    for r in np.linspace(0.95, 0.1, 10):
        ax.add_patch(Circle((0, 0), r, fill=True, facecolor='#1a2a4a', alpha=0.02*(1-r)))
    
    for r in [0.3, 0.5, 0.7, 0.85]:
        ax.add_patch(Circle((0, 0), r, fill=False, color='#1e3050', linewidth=0.5, alpha=0.4))
    
    for i in range(N):
        for j in range(i+1, N):
            if model.J[i, j] > 0.5:
                geo = poincare_geodesic(model.z[i], model.z[j])
                ax.plot(geo[:, 0], geo[:, 1], color='#4a90d9', linewidth=1, alpha=0.3 + 0.3*model.J[i,j])
    
    for i, label in enumerate(labels):
        z = model.z[i]
        color = SECTOR_COLORS.get(SECTOR_MAP.get(label, 'Tech'), '#ffffff')
        size = 50 + 1000 * weights[i]
        ax.scatter(z.real, z.imag, s=size, c=color, edgecolors='white', linewidth=1.5, zorder=5, alpha=0.9)
        
        arrow_len = 0.06
        dx, dy = arrow_len * np.cos(theta[i]), arrow_len * np.sin(theta[i])
        ax.arrow(z.real, z.imag, dx, dy, head_width=0.02, head_length=0.01,
                 fc=color, ec='white', linewidth=0.5, zorder=6)
        
        angle = np.angle(z)
        label_r = 1.05
        lx, ly = label_r * np.cos(angle), label_r * np.sin(angle)
        rotation = np.degrees(angle)
        ha = 'right' if 90 < rotation < 270 else 'left'
        if 90 < rotation < 270: rotation += 180
        ax.text(lx, ly, label, fontsize=9, color=color, ha=ha, va='center',
                rotation=rotation, rotation_mode='anchor', fontfamily='monospace', fontweight='bold')
    
    ax.set_xlim(-1.2, 1.2)
    ax.set_ylim(-1.2, 1.2)
    ax.axis('off')
    ax.set_title(title, fontsize=18, color='white', fontweight='bold', pad=20)
    
    legend_elements = [plt.scatter([], [], c=color, s=100, label=sector, edgecolors='white')
                       for sector, color in SECTOR_COLORS.items()]
    ax.legend(handles=legend_elements, loc='upper left', fontsize=10,
              framealpha=0.8, facecolor='#101020', edgecolor='#4a6fa5', labelcolor='white')
    
    plt.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches='tight', facecolor='#080810')
    plt.close()
    print(f"    Saved: {output_path}")


def plot_weight_evolution(temps, results, labels, output_path):
    """Plot weight evolution vs temperature."""
    fig, ax = plt.subplots(figsize=(14, 8), facecolor='#080810')
    ax.set_facecolor('#080810')
    
    weight_matrix = np.array([results[T]['weights'] for T in temps])
    avg_weights = np.mean(weight_matrix, axis=0)
    sort_idx = np.argsort(avg_weights)[::-1][:15]
    
    for idx in sort_idx:
        color = SECTOR_COLORS.get(SECTOR_MAP.get(labels[idx], 'Tech'), '#ffffff')
        ax.plot(temps, weight_matrix[:, idx], 'o-', color=color, linewidth=2, 
                markersize=8, label=labels[idx], alpha=0.8)
    
    ax.set_xlabel('Temperature T', fontsize=14, color='white')
    ax.set_ylabel('Portfolio Weight', fontsize=14, color='white')
    ax.set_title('WEIGHT EVOLUTION vs TEMPERATURE\nTop 15 Assets', 
                 fontsize=16, color='white', fontweight='bold')
    ax.tick_params(colors='white', labelsize=12)
    ax.spines['bottom'].set_color('#4a6fa5')
    ax.spines['left'].set_color('#4a6fa5')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(True, alpha=0.2, color='#4a6fa5')
    ax.legend(loc='upper right', fontsize=9, ncol=3, facecolor='#1a1a2e', edgecolor='#4a6fa5', labelcolor='white')
    ax.set_xscale('log')
    
    plt.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches='tight', facecolor='#080810')
    plt.close()
    print(f"    Saved: {output_path}")


def plot_entropy(temps, results, N, output_path):
    """Plot entropy vs temperature."""
    fig, ax = plt.subplots(figsize=(12, 8), facecolor='#080810')
    ax.set_facecolor('#080810')
    
    entropies = []
    for T in temps:
        w = results[T]['weights']
        w_safe = np.maximum(w, 1e-10)
        H = -np.sum(w * np.log(w_safe))
        entropies.append(H)
    
    max_entropy = np.log(N)
    
    ax.plot(temps, entropies, 'o-', color='#00e5ff', linewidth=3, markersize=12)
    ax.axhline(y=max_entropy, color='#ff6b6b', linestyle='--', linewidth=2, 
               label=f'Max entropy (uniform) = {max_entropy:.2f}')
    
    ax.set_xlabel('Temperature T', fontsize=14, color='white')
    ax.set_ylabel('Portfolio Entropy H(w)', fontsize=14, color='white')
    ax.set_title('ENTROPY (DIVERSIFICATION) vs TEMPERATURE', 
                 fontsize=16, color='white', fontweight='bold')
    ax.tick_params(colors='white', labelsize=12)
    ax.spines['bottom'].set_color('#4a6fa5')
    ax.spines['left'].set_color('#4a6fa5')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(True, alpha=0.2, color='#4a6fa5')
    ax.legend(loc='lower right', fontsize=12, facecolor='#1a1a2e', edgecolor='#4a6fa5', labelcolor='white')
    ax.set_xscale('log')
    
    plt.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches='tight', facecolor='#080810')
    plt.close()
    print(f"    Saved: {output_path}")


def plot_coupling_matrix(model, labels, output_path):
    """Plot coupling matrix."""
    fig, ax = plt.subplots(figsize=(12, 10), facecolor='#080810')
    ax.set_facecolor('#080810')
    
    im = ax.imshow(model.J, cmap='viridis', aspect='equal')
    ax.set_title('COUPLING MATRIX: J_ij = exp(-alpha * d_H)', 
                 fontsize=16, color='white', fontweight='bold', pad=15)
    ax.set_xticks(range(0, len(labels), 5))
    ax.set_yticks(range(0, len(labels), 5))
    ax.set_xticklabels([labels[i] for i in range(0, len(labels), 5)], rotation=90, fontsize=9, color='white')
    ax.set_yticklabels([labels[i] for i in range(0, len(labels), 5)], fontsize=9, color='white')
    
    cbar = plt.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label('Coupling Strength', color='white', fontsize=12)
    cbar.ax.yaxis.set_tick_params(color='white')
    plt.setp(plt.getp(cbar.ax.axes, 'yticklabels'), color='white')
    
    plt.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches='tight', facecolor='#080810')
    plt.close()
    print(f"    Saved: {output_path}")


def plot_actual_performance(test_returns, temps, results, benchmarks, labels, output_path):
    """
    Plot ACTUAL portfolio performance on test data (Jan 2025 - Jan 2026).
    No Monte Carlo - just real cumulative returns!
    """
    fig, ax = plt.subplots(figsize=(16, 10), facecolor='#080810')
    ax.set_facecolor('#080810')
    
    initial_value = 10000
    dates = test_returns.index
    
    # Define portfolios to track
    portfolios = {}
    
    # Free energy portfolios at key temperatures
    key_temps = [0.1, 2.0, 10.0, 30.0]
    fe_colors = ['#ff4444', '#ff8844', '#44aaff', '#4444ff']
    fe_styles = ['-', '-', '-', '-']
    for i, T in enumerate(key_temps):
        if T in results:
            portfolios[f'Free Energy T={T}'] = {
                'weights': results[T]['weights'],
                'color': fe_colors[i],
                'linestyle': fe_styles[i],
                'linewidth': 2.5
            }
    
    # Benchmark portfolios
    bench_styles = {'Min Variance': '--', 'Max Sharpe': '-.', 'Equal Weight': ':', 'Risk Parity': '--'}
    for name, data in benchmarks.items():
        portfolios[name] = {
            'weights': data['weights'],
            'color': data['color'],
            'linestyle': bench_styles.get(name, '-'),
            'linewidth': 2
        }
    
    # Calculate actual cumulative returns
    final_values = {}
    for name, portfolio in portfolios.items():
        weights = portfolio['weights']
        
        # Portfolio returns = weighted sum of asset returns
        port_returns = (test_returns.values @ weights)
        
        # Cumulative wealth
        cumulative = initial_value * np.cumprod(1 + port_returns)
        cumulative = np.insert(cumulative, 0, initial_value)  # Add initial value
        
        final_values[name] = cumulative[-1]
        
        # Plot
        plot_dates = [dates[0] - pd.Timedelta(weeks=1)] + list(dates)
        ax.plot(plot_dates, cumulative, color=portfolio['color'], 
                linewidth=portfolio['linewidth'], linestyle=portfolio['linestyle'],
                label=f"{name}: ${cumulative[-1]:,.0f}", zorder=3)
    
    # Reference line
    ax.axhline(y=initial_value, color='white', linestyle=':', linewidth=1, alpha=0.5)
    
    ax.set_xlabel('Date', fontsize=14, color='white')
    ax.set_ylabel('Portfolio Value ($)', fontsize=14, color='white')
    ax.set_title('ACTUAL PORTFOLIO PERFORMANCE (Test: Jan 2025 - Jan 2026)\n'
                 'Weights trained on Jan 2023 - Jan 2025 | Initial: $10,000', 
                 fontsize=16, color='white', fontweight='bold')
    ax.tick_params(colors='white', labelsize=11)
    ax.spines['bottom'].set_color('#4a6fa5')
    ax.spines['left'].set_color('#4a6fa5')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(True, alpha=0.2, color='#4a6fa5')
    ax.legend(loc='upper left', fontsize=10, facecolor='#1a1a2e', edgecolor='#4a6fa5', labelcolor='white', ncol=2)
    
    # Format y-axis
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x:,.0f}'))
    
    # Rotate x-axis labels
    plt.xticks(rotation=45)
    
    plt.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches='tight', facecolor='#080810')
    plt.close()
    print(f"    Saved: {output_path}")
    
    return final_values


def plot_performance_summary(final_values, output_path):
    """Bar chart summary of final portfolio values."""
    fig, ax = plt.subplots(figsize=(14, 8), facecolor='#080810')
    ax.set_facecolor('#080810')
    
    names = list(final_values.keys())
    values = list(final_values.values())
    returns = [(v - 10000) / 10000 * 100 for v in values]
    
    # Sort by return
    sorted_idx = np.argsort(returns)[::-1]
    names = [names[i] for i in sorted_idx]
    values = [values[i] for i in sorted_idx]
    returns = [returns[i] for i in sorted_idx]
    
    # Colors based on return
    colors = ['#00ff88' if r > 0 else '#ff4444' for r in returns]
    
    bars = ax.barh(names, returns, color=colors, edgecolor='white', linewidth=1.5)
    
    # Add value labels
    for i, (bar, val, ret) in enumerate(zip(bars, values, returns)):
        ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2, 
                f'${val:,.0f} ({ret:+.1f}%)', va='center', fontsize=11, color='white', fontweight='bold')
    
    ax.axvline(x=0, color='white', linewidth=1)
    ax.set_xlabel('Return (%)', fontsize=14, color='white')
    ax.set_title('PORTFOLIO PERFORMANCE SUMMARY (Jan 2025 - Jan 2026)\n'
                 'Initial Investment: $10,000', 
                 fontsize=16, color='white', fontweight='bold')
    ax.tick_params(colors='white', labelsize=12)
    ax.spines['bottom'].set_color('#4a6fa5')
    ax.spines['left'].set_color('#4a6fa5')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(True, alpha=0.2, color='#4a6fa5', axis='x')
    
    plt.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches='tight', facecolor='#080810')
    plt.close()
    print(f"    Saved: {output_path}")


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 70)
    print("  FREE ENERGY PORTFOLIO - TRAIN/TEST SPLIT")
    print("  Training: Jan 2023 - Jan 2025 | Testing: Jan 2025 - Jan 2026")
    print("=" * 70)
    
    # Download FULL data (Jan 2023 - Jan 2026)
    print("\n[1] Downloading S&P 500 weekly data (Jan 2023 - Jan 2026)...")
    data = yf.download(
        SP500_TICKERS, 
        start='2023-01-01', 
        end='2026-01-29',  # Today
        interval='1wk', 
        auto_adjust=True, 
        progress=False
    )
    prices = data['Close'] if 'Close' in data.columns.get_level_values(0) else data
    prices = prices.dropna(axis=1, thresh=int(len(prices) * 0.8)).dropna()
    returns = np.log(prices / prices.shift(1)).dropna()
    labels = list(returns.columns)
    N = len(labels)
    print(f"    {N} tickers, {len(returns)} weeks total")
    print(f"    Date range: {returns.index[0].strftime('%Y-%m-%d')} to {returns.index[-1].strftime('%Y-%m-%d')}")
    
    # Split into train/test
    print("\n[2] Splitting into train/test...")
    split_date = '2025-01-01'
    train_returns = returns[returns.index < split_date]
    test_returns = returns[returns.index >= split_date]
    print(f"    Training: {len(train_returns)} weeks ({train_returns.index[0].strftime('%Y-%m-%d')} to {train_returns.index[-1].strftime('%Y-%m-%d')})")
    print(f"    Testing:  {len(test_returns)} weeks ({test_returns.index[0].strftime('%Y-%m-%d')} to {test_returns.index[-1].strftime('%Y-%m-%d')})")
    
    # Train statistics (from training data only!)
    print("\n[3] Computing statistics from TRAINING data...")
    mu_train = train_returns.mean().values
    Sigma_train = train_returns.cov().values
    corr_train = train_returns.corr().clip(-1, 1)
    
    # Clustering and embedding (from training data)
    print("[4] Ward clustering and hyperbolic embedding (training data)...")
    D = np.sqrt((1 - corr_train.values) / 2)
    np.fill_diagonal(D, 0)
    link = linkage(squareform(D), method='ward')
    tree_root, _ = to_tree(link, rd=True)
    z_positions = tree_embed(tree_root, labels)
    
    # Create model (trained on training data)
    print("[5] Creating free energy model...")
    model = FreeEnergyPortfolio(
        mu=mu_train, 
        Sigma=Sigma_train, 
        z_positions=z_positions, 
        labels=labels,
        alpha=0.3, 
        lam=50.0, 
        gamma=0.02
    )
    
    # Temperature sweep (optimize on training data)
    print("[6] Temperature sweep optimization...")
    temperatures = [0.1, 0.3, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0]
    results = {}
    for T in temperatures:
        beta = 1.0 / T
        theta_opt, F_opt = model.optimize(beta, n_restarts=3, maxiter=200)
        mu_p, sigma_p, w = model.portfolio_stats(theta_opt, beta)
        results[T] = {'theta': theta_opt, 'weights': w, 'mu': mu_p, 'sigma': sigma_p}
        print(f"    T={T}: mu={mu_p*52*100:.1f}%, sigma={sigma_p*np.sqrt(52)*100:.1f}%")
    
    # Benchmark portfolios (optimized on training data)
    print("[7] Computing benchmark portfolios (training data)...")
    benchmarks = compute_benchmark_portfolios(mu_train, Sigma_train)
    for name, data in benchmarks.items():
        print(f"    {name}: mu={data['return']*52*100:.1f}%, sigma={data['std']*np.sqrt(52)*100:.1f}%")
    
    # Efficient frontier (from training data)
    print("[8] Computing efficient frontier...")
    frontier_std, frontier_ret = efficient_frontier(mu_train, Sigma_train, n_points=50)
    
    # Generate plots
    print("\n[9] Generating plots to Market_plots folder...")
    
    plot_efficient_frontier(temperatures, results, frontier_std, frontier_ret, benchmarks,
                           f'{OUTPUT_DIR}\\1_efficient_frontier.png')
    
    plot_poincare_disk(model, results[0.1], labels, 'POINCARE DISK: LOW T = 0.1 (Concentrated)',
                       f'{OUTPUT_DIR}\\2_poincare_low_T.png')
    
    plot_poincare_disk(model, results[30.0], labels, 'POINCARE DISK: HIGH T = 30.0 (Diversified)',
                       f'{OUTPUT_DIR}\\3_poincare_high_T.png')
    
    plot_weight_evolution(temperatures, results, labels, f'{OUTPUT_DIR}\\4_weight_evolution.png')
    
    plot_entropy(temperatures, results, N, f'{OUTPUT_DIR}\\5_entropy_plot.png')
    
    plot_coupling_matrix(model, labels, f'{OUTPUT_DIR}\\6_coupling_matrix.png')
    
    # ACTUAL PERFORMANCE on test data
    print("\n[10] Computing ACTUAL performance on TEST data (Jan 2025 - Jan 2026)...")
    final_values = plot_actual_performance(test_returns, temperatures, results, benchmarks, labels,
                                           f'{OUTPUT_DIR}\\7_actual_performance.png')
    
    plot_performance_summary(final_values, f'{OUTPUT_DIR}\\8_performance_summary.png')
    
    # Print summary
    print("\n" + "=" * 70)
    print("  PERFORMANCE SUMMARY (Test Period: Jan 2025 - Jan 2026)")
    print("=" * 70)
    sorted_portfolios = sorted(final_values.items(), key=lambda x: x[1], reverse=True)
    print(f"  {'Portfolio':<25} {'Final Value':>12} {'Return':>10}")
    print("  " + "-" * 50)
    for name, value in sorted_portfolios:
        ret = (value - 10000) / 10000 * 100
        print(f"  {name:<25} ${value:>10,.0f} {ret:>+9.1f}%")
    
    print("\n" + "=" * 70)
    print(f"  ALL PLOTS SAVED TO: {OUTPUT_DIR}")
    print("=" * 70)


if __name__ == '__main__':
    main()
