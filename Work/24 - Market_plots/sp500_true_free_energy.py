"""
TRUE FREE ENERGY MODEL

Implements the original proposal:

F({theta}) = -sum_{i<j} J_ij cos(theta_i - theta_j)   [XY spin energy]
           - lambda * sum_i mu_i * w_i(theta)         [return seeking]
           + gamma * sum_i w_i(theta) * log(w_i)      [entropy regularization]

where:
    w_i(theta) = exp(beta * cos(theta_i - phi)) / Z
    beta = 1/T
    J_ij = exp(-alpha * d_ij^hyperbolic)

Temperature controls beta (weight concentration).
gamma controls explicit entropy penalty.
lambda controls return-seeking strength.
"""

import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import squareform
from scipy.optimize import minimize
import warnings
warnings.filterwarnings('ignore')

# =============================================================================
# DATA
# =============================================================================

def download_data():
    tickers = [
        'AAPL', 'MSFT', 'GOOGL', 'AMZN', 'NVDA', 'META', 'BRK-B', 'LLY', 'TSM', 'V',
        'UNH', 'XOM', 'JPM', 'JNJ', 'WMT', 'MA', 'PG', 'HD', 'CVX', 'MRK',
        'ABBV', 'KO', 'PEP', 'COST', 'AVGO', 'TMO', 'ORCL', 'MCD', 'CSCO', 'ACN'
    ]
    
    print("Downloading data...")
    raw = yf.download(tickers, start='2023-01-01', end='2025-01-01', 
                      interval='1wk', progress=False)
    
    if isinstance(raw.columns, pd.MultiIndex):
        data = raw['Adj Close'] if 'Adj Close' in raw.columns.get_level_values(0) else raw['Close']
    else:
        data = raw
    
    data = data.dropna(axis=1, how='any')
    
    raw_test = yf.download(list(data.columns), start='2025-01-01', end='2026-01-01',
                           interval='1wk', progress=False)
    
    if isinstance(raw_test.columns, pd.MultiIndex):
        test_data = raw_test['Adj Close'] if 'Adj Close' in raw_test.columns.get_level_values(0) else raw_test['Close']
    else:
        test_data = raw_test
    
    return data, test_data

# =============================================================================
# HYPERBOLIC EMBEDDING
# =============================================================================

def poincare_distance(z1, z2):
    """Hyperbolic distance in Poincare disk"""
    diff = np.abs(z1 - z2)
    denom = np.abs(1 - np.conj(z1) * z2)
    arg = 2 * diff**2 / ((1 - np.abs(z1)**2) * (1 - np.abs(z2)**2))
    return np.arccosh(1 + arg + 1e-10)

def embed_tree_hyperbolic(linkage_matrix, n_assets, max_radius=0.95):
    """Embed Ward tree into Poincare disk"""
    n_nodes = 2 * n_assets - 1
    positions = {}
    
    # Get tree structure
    heights = np.zeros(n_nodes)
    children = {i: [] for i in range(n_nodes)}
    
    for idx, (c1, c2, h, _) in enumerate(linkage_matrix):
        node = n_assets + idx
        heights[node] = h
        children[node] = [int(c1), int(c2)]
    
    max_height = np.max(heights)
    
    def embed_node(node, angle_start, angle_end, parent_radius=0):
        if node < n_assets:
            # Leaf: place at boundary
            angle = (angle_start + angle_end) / 2
            radius = max_radius
            positions[node] = radius * np.exp(1j * angle)
        else:
            # Internal node
            h = heights[node]
            radius = max_radius * (h / max_height) ** 0.5
            angle = (angle_start + angle_end) / 2
            positions[node] = radius * np.exp(1j * angle)
            
            # Recurse on children
            c1, c2 = children[node]
            mid_angle = (angle_start + angle_end) / 2
            embed_node(c1, angle_start, mid_angle, radius)
            embed_node(c2, mid_angle, angle_end, radius)
    
    # Start from root
    root = 2 * n_assets - 2
    embed_node(root, 0, 2 * np.pi)
    
    return positions

def compute_hyperbolic_distances(positions, n_assets):
    """Compute pairwise hyperbolic distances between leaves"""
    D = np.zeros((n_assets, n_assets))
    for i in range(n_assets):
        for j in range(i+1, n_assets):
            D[i, j] = poincare_distance(positions[i], positions[j])
            D[j, i] = D[i, j]
    return D

# =============================================================================
# TRUE FREE ENERGY MODEL
# =============================================================================

class TrueFreeEnergyModel:
    """
    Implements the full free energy functional:
    
    F({theta}) = E_spin + E_return + E_entropy
    
    where:
        E_spin   = -sum_{i<j} J_ij cos(theta_i - theta_j)
        E_return = -lambda * sum_i mu_i * w_i(theta)
        E_entropy = gamma * sum_i w_i * log(w_i)
        
        w_i(theta) = softmax(beta * cos(theta_i - phi))
        J_ij = exp(-alpha * d_H(i,j))
    """
    
    def __init__(self, mu, Sigma, D_hyperbolic, alpha=1.0):
        """
        Args:
            mu: Expected returns (N,)
            Sigma: Covariance matrix (N, N)
            D_hyperbolic: Hyperbolic distance matrix (N, N)
            alpha: Coupling decay rate
        """
        self.N = len(mu)
        self.mu = mu
        self.Sigma = Sigma
        
        # Normalize mu for stability
        self.mu_normalized = (mu - np.mean(mu)) / (np.std(mu) + 1e-8)
        
        # Compute couplings from hyperbolic distances
        self.J = np.exp(-alpha * D_hyperbolic)
        np.fill_diagonal(self.J, 0)
        
        # Normalize J so that sum_j J_ij ~ 1 for each i
        row_sums = np.sum(self.J, axis=1, keepdims=True)
        self.J = self.J / (row_sums + 1e-8)
        
        print(f"\n[TrueFreeEnergyModel]")
        print(f"  N = {self.N} assets")
        print(f"  J_ij range: [{np.min(self.J[self.J>0]):.4f}, {np.max(self.J):.4f}]")
        print(f"  mu_norm range: [{np.min(self.mu_normalized):.2f}, {np.max(self.mu_normalized):.2f}]")
    
    def weights(self, theta, beta, phi):
        """
        Compute portfolio weights from spin angles AND returns.
        
        w_i = softmax(beta * h_i)
        
        where h_i = cos(theta_i - phi) + return_weight * mu_normalized
        
        This ensures weights depend on BOTH spin alignment AND returns,
        so even when spins align (to minimize XY energy), weights still
        differentiate based on expected returns.
        
        Args:
            theta: Spin angles (N,)
            beta: Inverse temperature 1/T
            phi: Reference direction
        """
        # Spin alignment component
        alignment = np.cos(theta - phi)
        
        # Combined local field: spin alignment + return signal
        # The return_weight controls how much returns matter vs spin alignment
        return_weight = 1.0
        h = alignment + return_weight * self.mu_normalized
        
        logits = beta * h
        logits = logits - np.max(logits)  # Numerical stability
        exp_logits = np.exp(logits)
        return exp_logits / np.sum(exp_logits)
    
    def free_energy(self, theta, T, lam, gamma, phi):
        """
        Compute total free energy.
        
        F = E_spin + E_return + E_entropy
        
        Args:
            theta: Spin angles (N,)
            T: Temperature
            lam: Return-seeking strength (lambda)
            gamma: Entropy regularization strength
            phi: Reference direction
        """
        beta = 1.0 / T
        
        # 1. XY spin energy: -sum_{i<j} J_ij cos(theta_i - theta_j)
        E_spin = 0.0
        for i in range(self.N):
            for j in range(i+1, self.N):
                E_spin -= self.J[i, j] * np.cos(theta[i] - theta[j])
        
        # 2. Portfolio weights
        w = self.weights(theta, beta, phi)
        
        # 3. Return term: -lambda * sum_i mu_i * w_i
        # Use normalized mu to keep terms comparable
        E_return = -lam * np.dot(self.mu_normalized, w)
        
        # 4. Entropy term: gamma * sum_i w_i * log(w_i)
        w_safe = np.maximum(w, 1e-10)
        E_entropy = gamma * np.sum(w * np.log(w_safe))
        
        return E_spin + E_return + E_entropy
    
    def optimize(self, T, lam, gamma, phi=0.0, n_restarts=10):
        """
        Minimize free energy over spin configurations.
        """
        best_F = np.inf
        best_theta = None
        
        for restart in range(n_restarts):
            # Random initialization
            theta0 = np.random.uniform(0, 2*np.pi, self.N)
            
            result = minimize(
                lambda x: self.free_energy(x, T, lam, gamma, phi),
                theta0,
                method='L-BFGS-B',
                options={'maxiter': 500}
            )
            
            if result.fun < best_F:
                best_F = result.fun
                best_theta = result.x
        
        return best_theta, best_F
    
    def portfolio_stats(self, theta, T, phi=0.0):
        """Compute portfolio return and volatility"""
        beta = 1.0 / T
        w = self.weights(theta, beta, phi)
        
        mu_p = np.dot(w, self.mu)
        sigma_p = np.sqrt(np.dot(w, np.dot(self.Sigma, w)))
        
        # Entropy
        w_safe = np.maximum(w, 1e-10)
        entropy = -np.sum(w * np.log(w_safe))
        
        return mu_p, sigma_p, w, entropy

# =============================================================================
# BENCHMARKS & FRONTIER
# =============================================================================

def compute_benchmarks(mu, Sigma):
    N = len(mu)
    benchmarks = {}
    
    w_eq = np.ones(N) / N
    benchmarks['Equal Weight'] = w_eq
    
    inv_Sigma = np.linalg.inv(Sigma + 1e-6 * np.eye(N))
    ones = np.ones(N)
    w_mv = inv_Sigma @ ones / (ones @ inv_Sigma @ ones)
    w_mv = np.maximum(w_mv, 0)
    w_mv = w_mv / np.sum(w_mv)
    benchmarks['Min Variance'] = w_mv
    
    def neg_sharpe(w):
        ret = np.dot(w, mu)
        vol = np.sqrt(np.dot(w, np.dot(Sigma, w)))
        return -ret / (vol + 1e-8)
    
    constraints = [{'type': 'eq', 'fun': lambda w: np.sum(w) - 1}]
    bounds = [(0, 1) for _ in range(N)]
    result = minimize(neg_sharpe, w_eq, method='SLSQP', bounds=bounds, constraints=constraints)
    benchmarks['Max Sharpe'] = result.x
    
    return benchmarks

def efficient_frontier(mu, Sigma, n_points=50):
    N = len(mu)
    target_returns = np.linspace(np.min(mu), np.max(mu), n_points)
    frontier_std, frontier_ret = [], []
    
    for target in target_returns:
        def portfolio_vol(w):
            return np.sqrt(np.dot(w, np.dot(Sigma, w)))
        
        constraints = [
            {'type': 'eq', 'fun': lambda w: np.sum(w) - 1},
            {'type': 'eq', 'fun': lambda w, t=target: np.dot(w, mu) - t}
        ]
        bounds = [(0, 1) for _ in range(N)]
        
        result = minimize(portfolio_vol, np.ones(N)/N, method='SLSQP', 
                         bounds=bounds, constraints=constraints)
        
        if result.success:
            frontier_std.append(result.fun)
            frontier_ret.append(target)
    
    return np.array(frontier_ret), np.array(frontier_std)

# =============================================================================
# VISUALIZATION
# =============================================================================

def create_plots(model, results, benchmarks, frontier_ret, frontier_std,
                 positions, labels, mu, Sigma, test_returns, output_dir):
    
    ann_ret = 52
    ann_vol = np.sqrt(52)
    N = len(labels)
    
    # =========================================================================
    # Plot 1: Coupling Matrix
    # =========================================================================
    fig, ax = plt.subplots(figsize=(10, 8), facecolor='#080810')
    ax.set_facecolor('#080810')
    
    im = ax.imshow(model.J, cmap='magma', aspect='equal')
    ax.set_title('HYPERBOLIC COUPLING MATRIX\nJ_ij = exp(-alpha * d_H(i,j))', 
                 fontsize=14, color='white', fontweight='bold')
    ax.set_xticks(range(N))
    ax.set_yticks(range(N))
    ax.set_xticklabels(labels, rotation=90, fontsize=7, color='white')
    ax.set_yticklabels(labels, fontsize=7, color='white')
    
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('J_ij (normalized)', color='white')
    cbar.ax.yaxis.set_tick_params(color='white')
    plt.setp(plt.getp(cbar.ax.axes, 'yticklabels'), color='white')
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/1_coupling_matrix.png', dpi=150, facecolor='#080810', bbox_inches='tight')
    plt.close()
    print("Saved: 1_coupling_matrix.png")
    
    # =========================================================================
    # Plot 2: Poincare Disk with Spins at Different T
    # =========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(18, 6), facecolor='#080810')
    
    T_examples = [0.1, 1.0, 10.0]
    
    for ax, T in zip(axes, T_examples):
        ax.set_facecolor('#080810')
        ax.set_aspect('equal')
        
        # Draw disk boundary
        theta_circle = np.linspace(0, 2*np.pi, 100)
        ax.plot(np.cos(theta_circle), np.sin(theta_circle), 'w-', linewidth=2)
        ax.fill(np.cos(theta_circle), np.sin(theta_circle), color='#0a0a15', alpha=0.5)
        
        # Get results for this T
        r = results[T]
        theta = r['theta']
        w = r['weights']
        
        # Plot assets
        for i in range(N):
            z = positions[i]
            x, y = z.real, z.imag
            
            # Node size proportional to weight
            size = 100 + 2000 * w[i]
            
            # Color by spin angle
            color = plt.cm.hsv(theta[i] / (2 * np.pi))
            
            ax.scatter(x, y, s=size, c=[color], edgecolor='white', linewidth=0.5, zorder=3)
            
            # Draw spin arrow
            arrow_len = 0.08
            dx = arrow_len * np.cos(theta[i])
            dy = arrow_len * np.sin(theta[i])
            ax.arrow(x, y, dx, dy, head_width=0.02, head_length=0.01, 
                    fc='white', ec='white', zorder=4)
        
        # Labels for top 5 holdings
        top_5 = np.argsort(w)[-5:]
        for i in top_5:
            z = positions[i]
            ax.annotate(labels[i], (z.real, z.imag), fontsize=8, color='white',
                       ha='center', va='bottom', xytext=(0, 10), textcoords='offset points')
        
        ax.set_xlim(-1.2, 1.2)
        ax.set_ylim(-1.2, 1.2)
        ax.set_title(f'T = {T}\nEntropy = {r["entropy"]:.2f}', 
                     fontsize=12, color='white', fontweight='bold')
        ax.axis('off')
    
    fig.suptitle('POINCARE DISK: SPIN CONFIGURATIONS AT DIFFERENT TEMPERATURES\n'
                 'Arrow = spin direction, Size = portfolio weight, Color = angle',
                 fontsize=14, color='white', fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{output_dir}/2_poincare_spins.png', dpi=150, facecolor='#080810', bbox_inches='tight')
    plt.close()
    print("Saved: 2_poincare_spins.png")
    
    # =========================================================================
    # Plot 3: Efficient Frontier
    # =========================================================================
    fig, ax = plt.subplots(figsize=(12, 8), facecolor='#080810')
    ax.set_facecolor('#080810')
    
    # Plot frontier
    ax.plot(frontier_std * ann_vol * 100, frontier_ret * ann_ret * 100,
            'w-', linewidth=2.5, label='Efficient Frontier', zorder=1)
    
    # Plot temperature results
    temps = sorted(results.keys())
    cmap = plt.cm.coolwarm_r
    
    # Connect points
    stds = [results[T]['sigma'] * ann_vol * 100 for T in temps]
    rets = [results[T]['mu'] * ann_ret * 100 for T in temps]
    ax.plot(stds, rets, '-', color='#ffaa00', linewidth=2.5, alpha=0.8, 
            label='Free Energy Path', zorder=2)
    
    # Plot each temperature
    for i, T in enumerate(temps):
        r = results[T]
        color = cmap(i / (len(temps) - 1))
        ax.scatter(r['sigma'] * ann_vol * 100, r['mu'] * ann_ret * 100,
                  c=[color], s=200, zorder=3, edgecolor='white', linewidth=2)
        
        # Label
        offset_y = 8 if i % 2 == 0 else -15
        ax.annotate(f'T={T}', 
                   (r['sigma'] * ann_vol * 100, r['mu'] * ann_ret * 100),
                   xytext=(8, offset_y), textcoords='offset points',
                   fontsize=9, color='white', fontweight='bold')
    
    # Benchmarks
    markers = {'Equal Weight': 'D', 'Min Variance': 'v', 'Max Sharpe': '^'}
    for name, w_bench in benchmarks.items():
        mu_p = np.dot(w_bench, mu)
        sigma_p = np.sqrt(np.dot(w_bench, np.dot(Sigma, w_bench)))
        ax.scatter(sigma_p * ann_vol * 100, mu_p * ann_ret * 100,
                  marker=markers[name], s=200, c='lime', 
                  edgecolor='black', linewidth=2, zorder=4, label=name)
    
    ax.set_xlabel('Annualized Volatility (%)', fontsize=12, color='white')
    ax.set_ylabel('Annualized Return (%)', fontsize=12, color='white')
    ax.set_title('EFFICIENT FRONTIER vs FREE ENERGY MODEL\n'
                 'F = -J*cos(dtheta) - lambda*mu*w + gamma*w*log(w)', 
                 fontsize=14, color='white', fontweight='bold')
    ax.tick_params(colors='white')
    ax.legend(loc='lower right', facecolor='#1a1a2e', edgecolor='white', labelcolor='white')
    ax.grid(True, alpha=0.2, color='white')
    
    for spine in ax.spines.values():
        spine.set_color('#4a6fa5')
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/3_efficient_frontier.png', dpi=150, facecolor='#080810', bbox_inches='tight')
    plt.close()
    print("Saved: 3_efficient_frontier.png")
    
    # =========================================================================
    # Plot 4: Weight Evolution
    # =========================================================================
    fig, axes = plt.subplots(2, 4, figsize=(16, 8), facecolor='#080810')
    
    for idx, T in enumerate(temps):
        ax = axes[idx // 4, idx % 4]
        ax.set_facecolor('#080810')
        
        w = results[T]['weights']
        sorted_idx = np.argsort(w)[::-1]
        
        colors = plt.cm.viridis(np.linspace(0.3, 0.9, N))
        ax.barh(range(N), w[sorted_idx], color=colors)
        ax.set_yticks(range(N))
        ax.set_yticklabels([labels[i] for i in sorted_idx], fontsize=6, color='white')
        ax.set_title(f'T = {T}\nH = {results[T]["entropy"]:.2f}', 
                     fontsize=10, color='white', fontweight='bold')
        ax.tick_params(colors='white', labelsize=8)
        ax.set_xlim(0, max(0.3, np.max(w) * 1.1))
        ax.invert_yaxis()
        
        for spine in ax.spines.values():
            spine.set_color('#4a6fa5')
    
    fig.suptitle('WEIGHT DISTRIBUTION vs TEMPERATURE', fontsize=14, color='white', fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{output_dir}/4_weight_evolution.png', dpi=150, facecolor='#080810', bbox_inches='tight')
    plt.close()
    print("Saved: 4_weight_evolution.png")
    
    # =========================================================================
    # Plot 5: Statistics Table
    # =========================================================================
    fig, ax = plt.subplots(figsize=(14, 6), facecolor='#080810')
    ax.set_facecolor('#080810')
    ax.axis('off')
    
    headers = ['T', 'Return (%)', 'Vol (%)', 'Sharpe', 'Entropy', 'Top Holding', 'F']
    table_data = []
    
    for T in temps:
        r = results[T]
        ret = r['mu'] * ann_ret * 100
        vol = r['sigma'] * ann_vol * 100
        sharpe = ret / vol if vol > 0 else 0
        top_idx = np.argmax(r['weights'])
        
        table_data.append([
            f'{T}', f'{ret:.1f}', f'{vol:.1f}', f'{sharpe:.2f}',
            f'{r["entropy"]:.2f}', f'{labels[top_idx]} ({r["weights"][top_idx]*100:.1f}%)',
            f'{r["F"]:.2f}'
        ])
    
    table = ax.table(cellText=table_data, colLabels=headers,
                     loc='center', cellLoc='center',
                     colColours=['#2a2a4a']*len(headers))
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 2.2)
    
    for key, cell in table.get_celld().items():
        cell.set_edgecolor('#4a6fa5')
        cell.set_text_props(color='white')
        if key[0] == 0:
            cell.set_facecolor('#3a3a6a')
            cell.set_text_props(fontweight='bold', color='white')
        else:
            cell.set_facecolor('#1a1a2e')
    
    ax.set_title('PORTFOLIO STATISTICS BY TEMPERATURE', fontsize=14, color='white', 
                 fontweight='bold', pad=20)
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/5_stats_table.png', dpi=150, facecolor='#080810', bbox_inches='tight')
    plt.close()
    print("Saved: 5_stats_table.png")
    
    # =========================================================================
    # Plot 6: Out-of-sample Performance
    # =========================================================================
    if test_returns is not None and len(test_returns) > 0:
        fig, ax = plt.subplots(figsize=(12, 6), facecolor='#080810')
        ax.set_facecolor('#080810')
        
        common_cols = [c for c in labels if c in test_returns.columns]
        cmap = plt.cm.coolwarm_r
        
        for i, T in enumerate(temps):
            w = results[T]['weights']
            w_aligned = np.array([w[labels.index(c)] for c in common_cols])
            w_aligned = w_aligned / np.sum(w_aligned)
            
            portfolio_returns = (test_returns[common_cols] * w_aligned).sum(axis=1)
            cum_returns = (1 + portfolio_returns).cumprod()
            
            color = cmap(i / (len(temps) - 1))
            ax.plot(cum_returns.index, cum_returns.values, 
                   color=color, linewidth=2, label=f'T={T}')
        
        # Equal weight
        w_eq = np.ones(len(common_cols)) / len(common_cols)
        eq_returns = (test_returns[common_cols] * w_eq).sum(axis=1)
        eq_cum = (1 + eq_returns).cumprod()
        ax.plot(eq_cum.index, eq_cum.values, 'w--', linewidth=2, label='Equal Weight')
        
        ax.set_xlabel('Date', fontsize=11, color='white')
        ax.set_ylabel('Portfolio Value ($1)', fontsize=11, color='white')
        ax.set_title('OUT-OF-SAMPLE PERFORMANCE (2025)', fontsize=14, color='white', fontweight='bold')
        ax.tick_params(colors='white')
        ax.legend(loc='upper left', facecolor='#1a1a2e', edgecolor='white', labelcolor='white', fontsize=9)
        ax.grid(True, alpha=0.2, color='white')
        
        for spine in ax.spines.values():
            spine.set_color('#4a6fa5')
        
        plt.tight_layout()
        plt.savefig(f'{output_dir}/6_oos_performance.png', dpi=150, facecolor='#080810', bbox_inches='tight')
        plt.close()
        print("Saved: 6_oos_performance.png")

# =============================================================================
# MAIN
# =============================================================================

def main():
    output_dir = r'C:\Users\Admin\Downloads\Market_plots'
    
    # Download data
    train_data, test_data = download_data()
    
    train_returns = train_data.pct_change().dropna()
    test_returns = test_data.pct_change().dropna()
    
    labels = list(train_returns.columns)
    N = len(labels)
    
    print(f"\nAssets: {N}")
    print(f"Training: {train_returns.index[0].date()} to {train_returns.index[-1].date()}")
    print(f"Test: {test_returns.index[0].date()} to {test_returns.index[-1].date()}")
    
    # Statistics
    mu = train_returns.mean().values
    Sigma = train_returns.cov().values
    
    # Correlation -> Distance -> Ward clustering
    corr = train_returns.corr().values
    dist = np.sqrt((1 - corr) / 2)
    np.fill_diagonal(dist, 0)
    dist_condensed = squareform(dist)
    
    Z = linkage(dist_condensed, method='ward')
    
    # Hyperbolic embedding
    print("\nEmbedding Ward tree in Poincare disk...")
    positions = embed_tree_hyperbolic(Z, N)
    
    # Compute hyperbolic distances
    D_hyperbolic = compute_hyperbolic_distances(positions, N)
    print(f"Hyperbolic distances: range [{np.min(D_hyperbolic[D_hyperbolic>0]):.2f}, {np.max(D_hyperbolic):.2f}]")
    
    # Reorder by dendrogram
    order = leaves_list(Z)
    D_ordered = D_hyperbolic[np.ix_(order, order)]
    positions_ordered = {i: positions[order[i]] for i in range(N)}
    labels_ordered = [labels[i] for i in order]
    mu_ordered = mu[order]
    Sigma_ordered = Sigma[np.ix_(order, order)]
    
    # Create model
    print("\n" + "="*60)
    print("  TRUE FREE ENERGY MODEL")
    print("="*60)
    
    model = TrueFreeEnergyModel(
        mu=mu_ordered,
        Sigma=Sigma_ordered,
        D_hyperbolic=D_ordered,
        alpha=0.5  # Coupling decay rate
    )
    
    # Parameters - tuned for smooth temperature variation
    lam = 5.0    # Return-seeking strength (increased)
    gamma = 0.1  # Entropy regularization (decreased for smoother transition)
    phi = 0.0    # Reference direction
    
    print(f"\nParameters: lambda={lam}, gamma={gamma}, phi={phi}")
    
    # Temperature sweep - focused on interesting range
    temperatures = [0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0]
    
    print("\nRunning temperature sweep...")
    print("-" * 70)
    
    results = {}
    for T in temperatures:
        theta_opt, F_opt = model.optimize(T, lam, gamma, phi, n_restarts=10)
        mu_p, sigma_p, w, entropy = model.portfolio_stats(theta_opt, T, phi)
        
        results[T] = {
            'theta': theta_opt,
            'weights': w,
            'mu': mu_p,
            'sigma': sigma_p,
            'entropy': entropy,
            'F': F_opt
        }
        
        top_idx = np.argmax(w)
        print(f"T={T:5.1f}: Ret={mu_p*52*100:6.1f}%, Vol={sigma_p*np.sqrt(52)*100:6.1f}%, "
              f"H={entropy:.2f}, F={F_opt:.2f}, Top={labels_ordered[top_idx]} ({w[top_idx]*100:.1f}%)")
    
    # Benchmarks
    print("\nComputing benchmarks...")
    benchmarks = compute_benchmarks(mu_ordered, Sigma_ordered)
    
    print("Computing efficient frontier...")
    frontier_ret, frontier_std = efficient_frontier(mu_ordered, Sigma_ordered)
    
    # Create plots
    print("\nCreating plots...")
    create_plots(model, results, benchmarks, frontier_ret, frontier_std,
                 positions_ordered, labels_ordered, mu_ordered, Sigma_ordered, 
                 test_returns, output_dir)
    
    print("\n" + "="*60)
    print("  DONE")
    print("="*60)

if __name__ == '__main__':
    main()
