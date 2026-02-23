"""
TRUE XY MODEL FOR PORTFOLIO OPTIMIZATION

This implements the CORRECT XY model physics:

1. Degrees of freedom: theta_i in [0, 2pi), S_i = (cos(theta_i), sin(theta_i))

2. Hamiltonian:
   H(theta) = -sum_{i<j} J_ij cos(theta_i - theta_j) - lambda * sum_i mu_i^norm cos(theta_i - phi)
   
   First term: spin-spin interaction (geometry)
   Second term: external field (returns)

3. Boltzmann distribution: P(theta) ~ exp(-beta * H(theta))

4. Effective local field (DERIVED, not assumed):
   h_i^eff = sum_j J_ij S_j + h_i^ext
   
5. Weights from spin physics (NO softmax hack):
   w_i = |h_i^eff| / sum_j |h_j^eff|
"""

import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import squareform
from scipy.optimize import minimize
import os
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
# HYPERBOLIC GEOMETRY
# =============================================================================

def poincare_distance(z1, z2):
    diff = np.abs(z1 - z2)
    arg = 2 * diff**2 / ((1 - np.abs(z1)**2) * (1 - np.abs(z2)**2) + 1e-10)
    return np.arccosh(1 + arg + 1e-10)

def embed_tree_hyperbolic(linkage_matrix, n_assets, max_radius=0.95):
    n_nodes = 2 * n_assets - 1
    positions = {}
    heights = np.zeros(n_nodes)
    children = {i: [] for i in range(n_nodes)}
    
    for idx, (c1, c2, h, _) in enumerate(linkage_matrix):
        node = n_assets + idx
        heights[node] = h
        children[node] = [int(c1), int(c2)]
    
    max_height = np.max(heights) + 1e-10
    
    def embed_node(node, angle_start, angle_end):
        if node < n_assets:
            angle = (angle_start + angle_end) / 2
            positions[node] = max_radius * np.exp(1j * angle)
        else:
            h = heights[node]
            radius = max_radius * (h / max_height) ** 0.5
            angle = (angle_start + angle_end) / 2
            positions[node] = radius * np.exp(1j * angle)
            c1, c2 = children[node]
            mid_angle = (angle_start + angle_end) / 2
            embed_node(c1, angle_start, mid_angle)
            embed_node(c2, mid_angle, angle_end)
    
    embed_node(2 * n_assets - 2, 0, 2 * np.pi)
    return positions

def compute_hyperbolic_distances(positions, n_assets):
    D = np.zeros((n_assets, n_assets))
    for i in range(n_assets):
        for j in range(i+1, n_assets):
            D[i, j] = poincare_distance(positions[i], positions[j])
            D[j, i] = D[i, j]
    return D

# =============================================================================
# TRUE XY MODEL
# =============================================================================

class TrueXYModel:
    """
    TRUE XY MODEL with correct physics:
    
    H(theta) = -sum_{i<j} J_ij cos(theta_i - theta_j) - sum_i h_i^ext . S_i
    
    where:
        S_i = (cos(theta_i), sin(theta_i))
        h_i^ext = lambda * mu_i^norm * (cos(phi), sin(phi))
        
    So the Hamiltonian becomes:
        H(theta) = -sum_{i<j} J_ij cos(theta_i - theta_j) - lambda * sum_i mu_i^norm * cos(theta_i - phi)
    
    Effective local field (DERIVED):
        h_i^eff = sum_j J_ij * S_j + h_i^ext
        
    Weights (NO softmax):
        w_i = |h_i^eff| / sum_j |h_j^eff|
    """
    
    def __init__(self, mu, Sigma, D_hyperbolic, alpha=0.5):
        self.N = len(mu)
        self.mu = mu
        self.Sigma = Sigma
        
        # Normalized returns
        self.mu_norm = (mu - np.mean(mu)) / (np.std(mu) + 1e-8)
        
        # Coupling matrix from hyperbolic distances
        self.J = np.exp(-alpha * D_hyperbolic)
        np.fill_diagonal(self.J, 0)
        
        # Normalize J so each spin's interaction contribution is O(1)
        # This allows external field (returns) to compete
        row_sums = np.sum(self.J, axis=1, keepdims=True)
        self.J = self.J / (row_sums + 1e-8)  # Each row sums to ~1
        
        print(f"\n[TRUE XY MODEL]")
        print(f"  N = {self.N} assets")
        print(f"  J_ij: mean = {np.mean(self.J[self.J > 0]):.4f}")
        print(f"  mu_norm: range [{self.mu_norm.min():.2f}, {self.mu_norm.max():.2f}]")
    
    def hamiltonian(self, theta, lam, phi):
        """
        TRUE XY Hamiltonian:
        H = -sum_{i<j} J_ij cos(theta_i - theta_j) - lambda * sum_i mu_i^norm cos(theta_i - phi)
        """
        # Spin-spin interaction term
        H_interaction = 0.0
        for i in range(self.N):
            for j in range(i+1, self.N):
                H_interaction -= self.J[i, j] * np.cos(theta[i] - theta[j])
        
        # External field term (returns as field in direction phi)
        H_field = -lam * np.sum(self.mu_norm * np.cos(theta - phi))
        
        return H_interaction + H_field
    
    def effective_local_field(self, theta, lam, phi):
        """
        Compute the DERIVED effective local field:
        
        h_i^eff = sum_j J_ij * S_j + h_i^ext
        
        where S_j = (cos(theta_j), sin(theta_j))
        and h_i^ext = lambda * mu_i^norm * (cos(phi), sin(phi))
        
        Returns: h_eff as complex numbers (h_x + i*h_y)
        """
        # Spin vectors
        S_x = np.cos(theta)
        S_y = np.sin(theta)
        
        # Interaction contribution: sum_j J_ij * S_j
        h_interaction_x = self.J @ S_x  # (N,)
        h_interaction_y = self.J @ S_y  # (N,)
        
        # External field contribution: lambda * mu_i^norm * (cos(phi), sin(phi))
        h_ext_x = lam * self.mu_norm * np.cos(phi)
        h_ext_y = lam * self.mu_norm * np.sin(phi)
        
        # Total effective field
        h_eff_x = h_interaction_x + h_ext_x
        h_eff_y = h_interaction_y + h_ext_y
        
        return h_eff_x, h_eff_y
    
    def weights_from_field(self, theta, lam, phi):
        """
        Weights from spin physics (NO SOFTMAX):
        
        w_i = |h_i^eff| / sum_j |h_j^eff|
        
        Capital flows to assets with strongest collective alignment signal.
        """
        h_x, h_y = self.effective_local_field(theta, lam, phi)
        
        # Magnitude of effective field
        h_mag = np.sqrt(h_x**2 + h_y**2)
        
        # Handle zero case
        h_mag = np.maximum(h_mag, 1e-10)
        
        # Weights proportional to field magnitude
        w = h_mag / np.sum(h_mag)
        
        return w
    
    def find_equilibrium(self, beta, lam, phi, n_restarts=10, maxiter=500):
        """
        Find spin configuration that minimizes H (ground state at T=0)
        or samples from Boltzmann distribution P ~ exp(-beta*H).
        
        For simplicity, we find the energy minimum (T -> 0 limit).
        For finite T, we use gradient descent on the free energy.
        """
        best_H = np.inf
        best_theta = None
        
        for _ in range(n_restarts):
            # Initialize randomly
            theta0 = np.random.uniform(0, 2*np.pi, self.N)
            
            # Minimize H
            result = minimize(
                lambda x: self.hamiltonian(x, lam, phi),
                theta0,
                method='L-BFGS-B',
                options={'maxiter': maxiter}
            )
            
            if result.fun < best_H:
                best_H = result.fun
                best_theta = result.x % (2 * np.pi)
        
        return best_theta, best_H
    
    def thermal_average_weights(self, beta, lam, phi, n_samples=1000):
        """
        Compute thermal average of weights using Monte Carlo.
        
        <w_i> = integral w_i(theta) * exp(-beta*H(theta)) d^N theta / Z
        
        For high beta (low T), this approaches the ground state.
        For low beta (high T), this approaches uniform (disorder).
        """
        # First find the energy minimum as starting point
        theta_min, _ = self.find_equilibrium(beta, lam, phi, n_restarts=5)
        
        # Metropolis-Hastings sampling
        theta_current = theta_min.copy()
        H_current = self.hamiltonian(theta_current, lam, phi)
        
        weights_sum = np.zeros(self.N)
        n_accepted = 0
        
        for step in range(n_samples):
            # Propose new configuration
            theta_proposed = theta_current + np.random.randn(self.N) * 0.3
            theta_proposed = theta_proposed % (2 * np.pi)
            
            H_proposed = self.hamiltonian(theta_proposed, lam, phi)
            
            # Metropolis acceptance
            dH = H_proposed - H_current
            if dH < 0 or np.random.rand() < np.exp(-beta * dH):
                theta_current = theta_proposed
                H_current = H_proposed
                n_accepted += 1
            
            # Accumulate weights
            w = self.weights_from_field(theta_current, lam, phi)
            weights_sum += w
        
        # Average
        weights_avg = weights_sum / n_samples
        
        print(f"    MC acceptance rate: {n_accepted/n_samples:.2%}")
        
        return weights_avg, theta_current
    
    def portfolio_stats(self, w):
        mu_p = np.dot(w, self.mu)
        sigma_p = np.sqrt(np.dot(w, np.dot(self.Sigma, w)))
        
        # Entropy
        w_safe = np.maximum(w, 1e-10)
        entropy = -np.sum(w * np.log(w_safe))
        
        return mu_p, sigma_p, entropy

# =============================================================================
# BENCHMARKS
# =============================================================================

def compute_benchmarks(mu, Sigma):
    N = len(mu)
    benchmarks = {}
    
    benchmarks['Equal Weight'] = np.ones(N) / N
    
    try:
        inv_Sigma = np.linalg.inv(Sigma + 1e-6 * np.eye(N))
        ones = np.ones(N)
        w_mv = inv_Sigma @ ones / (ones @ inv_Sigma @ ones)
        w_mv = np.maximum(w_mv, 0)
        w_mv = w_mv / np.sum(w_mv)
        benchmarks['Min Variance'] = w_mv
    except:
        benchmarks['Min Variance'] = np.ones(N) / N
    
    try:
        def neg_sharpe(w):
            return -np.dot(w, mu) / (np.sqrt(np.dot(w, np.dot(Sigma, w))) + 1e-8)
        constraints = [{'type': 'eq', 'fun': lambda w: np.sum(w) - 1}]
        bounds = [(0, 1) for _ in range(N)]
        result = minimize(neg_sharpe, np.ones(N)/N, method='SLSQP', bounds=bounds, constraints=constraints)
        benchmarks['Max Sharpe'] = result.x
    except:
        benchmarks['Max Sharpe'] = np.ones(N) / N
    
    return benchmarks

def monte_carlo_sample(model, beta, lam, phi, n_samples=2000, n_burn=500):
    """
    Monte Carlo sampling from Boltzmann distribution P(theta) ~ exp(-beta * H(theta))
    
    At low T (high beta): spins aligned → interaction dominates → cluster structure matters
    At high T (low beta): spins disordered → only external field (returns) matters
    
    The KEY insight: weights should come from the RETURN-ALIGNED component of h_eff,
    not just its magnitude. This gives proper temperature dependence.
    """
    N = model.N
    
    # Initialize from energy minimum
    theta_current, _ = model.find_equilibrium(beta, lam, phi, n_restarts=3)
    H_current = model.hamiltonian(theta_current, lam, phi)
    
    # Adaptive step size
    step_size = 0.5 / np.sqrt(beta + 0.1)
    
    # Storage: accumulate h_eff components separately
    h_interaction_x_sum = np.zeros(N)
    h_interaction_y_sum = np.zeros(N)
    H_sum = 0.0
    n_accepted = 0
    
    for step in range(n_burn + n_samples):
        # Propose: update one spin at a time
        for i in range(N):
            theta_proposed = theta_current.copy()
            theta_proposed[i] = (theta_current[i] + np.random.randn() * step_size) % (2 * np.pi)
            
            H_proposed = model.hamiltonian(theta_proposed, lam, phi)
            dH = H_proposed - H_current
            
            if dH < 0 or np.random.rand() < np.exp(-beta * dH):
                theta_current = theta_proposed
                H_current = H_proposed
                if step >= n_burn:
                    n_accepted += 1
        
        # Accumulate after burn-in
        if step >= n_burn:
            S_x = np.cos(theta_current)
            S_y = np.sin(theta_current)
            h_int_x = model.J @ S_x
            h_int_y = model.J @ S_y
            h_interaction_x_sum += h_int_x
            h_interaction_y_sum += h_int_y
            H_sum += H_current
    
    # Thermal averages
    h_int_x_avg = h_interaction_x_sum / n_samples
    h_int_y_avg = h_interaction_y_sum / n_samples
    H_avg = H_sum / n_samples
    
    # Total effective field = interaction + external
    h_ext_x = lam * model.mu_norm * np.cos(phi)
    h_ext_y = lam * model.mu_norm * np.sin(phi)
    
    h_x_avg = h_int_x_avg + h_ext_x
    h_y_avg = h_int_y_avg + h_ext_y
    
    # Weights from magnitude of THERMAL-AVERAGED effective field
    h_mag = np.sqrt(h_x_avg**2 + h_y_avg**2)
    h_mag = np.maximum(h_mag, 1e-10)
    w_avg = h_mag / np.sum(h_mag)
    
    acceptance_rate = n_accepted / (n_samples * N)
    print(f"    MC: acceptance = {acceptance_rate:.1%}, <|h_int|> = {np.mean(np.sqrt(h_int_x_avg**2 + h_int_y_avg**2)):.3f}")
    
    return theta_current, w_avg, h_x_avg, h_y_avg, H_avg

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
        try:
            result = minimize(portfolio_vol, np.ones(N)/N, method='SLSQP', bounds=bounds, constraints=constraints)
            if result.success:
                frontier_std.append(result.fun)
                frontier_ret.append(target)
        except:
            pass
    
    return np.array(frontier_ret), np.array(frontier_std)

# =============================================================================
# VISUALIZATION
# =============================================================================

def create_plots(model, results, benchmarks, frontier_ret, frontier_std,
                 positions, labels, mu, Sigma, test_returns, output_dir):
    
    ann_ret = 52
    ann_vol = np.sqrt(52)
    N = len(labels)
    short_labels = [l[:6] for l in labels]
    
    # Plot 1: Coupling Matrix
    fig, ax = plt.subplots(figsize=(10, 8), facecolor='#080810')
    ax.set_facecolor('#080810')
    im = ax.imshow(model.J, cmap='magma', aspect='equal')
    ax.set_title('TRUE XY MODEL: COUPLING MATRIX J_ij', fontsize=14, color='white', fontweight='bold')
    ax.set_xticks(range(N))
    ax.set_yticks(range(N))
    ax.set_xticklabels(short_labels, rotation=90, fontsize=6, color='white')
    ax.set_yticklabels(short_labels, fontsize=6, color='white')
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('J_ij', color='white')
    cbar.ax.yaxis.set_tick_params(color='white')
    plt.setp(plt.getp(cbar.ax.axes, 'yticklabels'), color='white')
    plt.tight_layout()
    plt.savefig(f'{output_dir}/1_coupling_matrix.png', dpi=150, facecolor='#080810', bbox_inches='tight')
    plt.close()
    print("Saved: 1_coupling_matrix.png")
    
    # Plot 2: Effective Field Visualization
    fig, axes = plt.subplots(1, 3, figsize=(18, 6), facecolor='#080810')
    T_examples = [0.1, 1.0, 10.0]
    
    for ax, T in zip(axes, T_examples):
        ax.set_facecolor('#080810')
        ax.set_aspect('equal')
        
        theta_circle = np.linspace(0, 2*np.pi, 100)
        ax.plot(np.cos(theta_circle), np.sin(theta_circle), 'w-', linewidth=2)
        ax.fill(np.cos(theta_circle), np.sin(theta_circle), color='#0a0a15', alpha=0.5)
        
        if T in results:
            r = results[T]
            theta = r['theta']
            w = r['weights']
            h_x, h_y = r['h_eff']
            
            for i in range(N):
                z = positions[i]
                x, y = z.real, z.imag
                
                # Size proportional to weight
                size = 50 + 1500 * w[i]
                
                # Color by effective field direction
                h_angle = np.arctan2(h_y[i], h_x[i])
                color = plt.cm.hsv((h_angle + np.pi) / (2 * np.pi))
                
                ax.scatter(x, y, s=size, c=[color], edgecolor='white', linewidth=0.3, zorder=3)
                
                # Draw effective field arrow
                h_mag = np.sqrt(h_x[i]**2 + h_y[i]**2)
                if h_mag > 0.01:
                    arrow_scale = 0.1
                    dx = arrow_scale * h_x[i] / (h_mag + 1e-10)
                    dy = arrow_scale * h_y[i] / (h_mag + 1e-10)
                    ax.arrow(x, y, dx, dy, head_width=0.02, head_length=0.01, 
                            fc='white', ec='white', zorder=4, alpha=0.7)
            
            # Top 3 labels
            top_3 = np.argsort(w)[-3:]
            for i in top_3:
                z = positions[i]
                ax.annotate(short_labels[i], (z.real, z.imag), fontsize=7, color='white',
                           ha='center', va='bottom', xytext=(0, 8), textcoords='offset points')
        
        ax.set_xlim(-1.3, 1.3)
        ax.set_ylim(-1.3, 1.3)
        ax.set_title(f'T = {T}\nH = {results[T]["entropy"]:.2f}' if T in results else f'T = {T}', 
                     fontsize=12, color='white', fontweight='bold')
        ax.axis('off')
    
    fig.suptitle('TRUE XY MODEL: EFFECTIVE FIELD VECTORS\n'
                 'Arrow = h_i^eff direction, Size = weight w_i', 
                 fontsize=14, color='white', fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{output_dir}/2_effective_fields.png', dpi=150, facecolor='#080810', bbox_inches='tight')
    plt.close()
    print("Saved: 2_effective_fields.png")
    
    # Plot 3: Efficient Frontier
    fig, ax = plt.subplots(figsize=(12, 8), facecolor='#080810')
    ax.set_facecolor('#080810')
    
    if len(frontier_ret) > 0:
        ax.plot(frontier_std * ann_vol * 100, frontier_ret * ann_ret * 100,
                'w-', linewidth=2.5, label='Efficient Frontier', zorder=1)
    
    temps = sorted(results.keys())
    cmap = plt.cm.coolwarm_r
    
    stds = [results[T]['sigma'] * ann_vol * 100 for T in temps]
    rets = [results[T]['mu'] * ann_ret * 100 for T in temps]
    ax.plot(stds, rets, '-', color='#ffaa00', linewidth=2.5, alpha=0.8, label='XY Model Path', zorder=2)
    
    for i, T in enumerate(temps):
        r = results[T]
        color = cmap(i / (len(temps) - 1))
        ax.scatter(r['sigma'] * ann_vol * 100, r['mu'] * ann_ret * 100,
                  c=[color], s=200, zorder=3, edgecolor='white', linewidth=2)
        offset_y = 8 if i % 2 == 0 else -15
        ax.annotate(f'T={T}', (r['sigma'] * ann_vol * 100, r['mu'] * ann_ret * 100),
                   xytext=(8, offset_y), textcoords='offset points', fontsize=9, color='white')
    
    markers = {'Equal Weight': 'D', 'Min Variance': 'v', 'Max Sharpe': '^'}
    for name, w_bench in benchmarks.items():
        mu_p = np.dot(w_bench, mu)
        sigma_p = np.sqrt(np.dot(w_bench, np.dot(Sigma, w_bench)))
        ax.scatter(sigma_p * ann_vol * 100, mu_p * ann_ret * 100,
                  marker=markers[name], s=200, c='lime', edgecolor='black', linewidth=2, zorder=4, label=name)
    
    ax.set_xlabel('Annualized Volatility (%)', fontsize=12, color='white')
    ax.set_ylabel('Annualized Return (%)', fontsize=12, color='white')
    ax.set_title('TRUE XY MODEL: EFFICIENT FRONTIER\n'
                 'w_i = |h_i^eff| / sum |h_j^eff| (no softmax)', 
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
    
    # Plot 4: Weight Evolution
    fig, axes = plt.subplots(2, 4, figsize=(16, 8), facecolor='#080810')
    for idx, T in enumerate(temps):
        ax = axes[idx // 4, idx % 4]
        ax.set_facecolor('#080810')
        w = results[T]['weights']
        sorted_idx = np.argsort(w)[::-1][:15]
        colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(sorted_idx)))
        ax.barh(range(len(sorted_idx)), w[sorted_idx], color=colors)
        ax.set_yticks(range(len(sorted_idx)))
        ax.set_yticklabels([short_labels[i] for i in sorted_idx], fontsize=6, color='white')
        ax.set_title(f'T = {T}\nH = {results[T]["entropy"]:.2f}', fontsize=9, color='white', fontweight='bold')
        ax.tick_params(colors='white', labelsize=7)
        ax.set_xlim(0, max(0.3, np.max(w) * 1.1))
        ax.invert_yaxis()
        for spine in ax.spines.values():
            spine.set_color('#4a6fa5')
    fig.suptitle('TRUE XY MODEL: WEIGHT DISTRIBUTION\nw_i = |h_i^eff| / sum |h_j^eff|', 
                 fontsize=14, color='white', fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{output_dir}/4_weight_evolution.png', dpi=150, facecolor='#080810', bbox_inches='tight')
    plt.close()
    print("Saved: 4_weight_evolution.png")
    
    # Plot 5: Statistics Table
    fig, ax = plt.subplots(figsize=(14, 6), facecolor='#080810')
    ax.set_facecolor('#080810')
    ax.axis('off')
    
    headers = ['T', 'Return (%)', 'Vol (%)', 'Sharpe', 'Entropy', 'Top Holding', 'H (energy)']
    table_data = []
    for T in temps:
        r = results[T]
        ret = r['mu'] * ann_ret * 100
        vol = r['sigma'] * ann_vol * 100
        sharpe = ret / vol if vol > 0 else 0
        top_idx = np.argmax(r['weights'])
        table_data.append([
            f'{T}', f'{ret:.1f}', f'{vol:.1f}', f'{sharpe:.2f}',
            f'{r["entropy"]:.2f}', f'{short_labels[top_idx]} ({r["weights"][top_idx]*100:.1f}%)',
            f'{r["H"]:.2f}'
        ])
    
    table = ax.table(cellText=table_data, colLabels=headers, loc='center', cellLoc='center',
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
    ax.set_title('TRUE XY MODEL: PORTFOLIO STATISTICS', fontsize=14, color='white', fontweight='bold', pad=20)
    plt.tight_layout()
    plt.savefig(f'{output_dir}/5_stats_table.png', dpi=150, facecolor='#080810', bbox_inches='tight')
    plt.close()
    print("Saved: 5_stats_table.png")
    
    # Plot 6: Out-of-sample Performance
    if test_returns is not None and len(test_returns) > 5:
        fig, ax = plt.subplots(figsize=(12, 6), facecolor='#080810')
        ax.set_facecolor('#080810')
        
        common_cols = [c for c in labels if c in test_returns.columns]
        if len(common_cols) > 0:
            for i, T in enumerate(temps):
                w = results[T]['weights']
                w_aligned = np.array([w[labels.index(c)] if c in labels else 0 for c in common_cols])
                if np.sum(w_aligned) > 0:
                    w_aligned = w_aligned / np.sum(w_aligned)
                    portfolio_returns = (test_returns[common_cols] * w_aligned).sum(axis=1)
                    cum_returns = (1 + portfolio_returns).cumprod()
                    color = cmap(i / (len(temps) - 1))
                    ax.plot(cum_returns.index, cum_returns.values, color=color, linewidth=2, label=f'T={T}')
            
            w_eq = np.ones(len(common_cols)) / len(common_cols)
            eq_returns = (test_returns[common_cols] * w_eq).sum(axis=1)
            eq_cum = (1 + eq_returns).cumprod()
            ax.plot(eq_cum.index, eq_cum.values, 'w--', linewidth=2, label='Equal Weight')
        
        ax.set_xlabel('Date', fontsize=11, color='white')
        ax.set_ylabel('Portfolio Value ($1)', fontsize=11, color='white')
        ax.set_title('TRUE XY MODEL: OUT-OF-SAMPLE PERFORMANCE', fontsize=14, color='white', fontweight='bold')
        ax.tick_params(colors='white')
        ax.legend(loc='upper left', facecolor='#1a1a2e', edgecolor='white', labelcolor='white', fontsize=8)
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
    output_dir = r'C:\Users\Admin\Downloads\Market_plots\TRUE_XY'
    os.makedirs(output_dir, exist_ok=True)
    
    # Download data
    train_data, test_data = download_data()
    train_returns = train_data.pct_change().dropna()
    test_returns = test_data.pct_change().dropna()
    
    labels = list(train_returns.columns)
    N = len(labels)
    
    print(f"\nAssets: {N}")
    print(f"Training: {train_returns.index[0].date()} to {train_returns.index[-1].date()}")
    
    mu = train_returns.mean().values
    Sigma = train_returns.cov().values
    
    # Clustering and embedding
    corr = train_returns.corr().values
    dist = np.sqrt((1 - corr) / 2)
    np.fill_diagonal(dist, 0)
    Z = linkage(squareform(dist), method='ward')
    
    positions = embed_tree_hyperbolic(Z, N)
    D_hyperbolic = compute_hyperbolic_distances(positions, N)
    
    # Reorder
    order = leaves_list(Z)
    D_ordered = D_hyperbolic[np.ix_(order, order)]
    positions_ordered = {i: positions[order[i]] for i in range(N)}
    labels_ordered = [labels[i] for i in order]
    mu_ordered = mu[order]
    Sigma_ordered = Sigma[np.ix_(order, order)]
    
    # Create TRUE XY model
    model = TrueXYModel(mu_ordered, Sigma_ordered, D_ordered, alpha=0.5)
    
    # Parameters
    # lambda ~ O(1) so external field and interaction are comparable
    # At low T: h_int ~ 0.3, h_ext ~ lambda * mu_norm ~ lambda * 3
    # For balance: lambda ~ 0.1
    lam = 0.3  # External field strength (return sensitivity)
    phi = 0.0  # External field direction
    
    print(f"\nParameters: lambda = {lam}, phi = {phi}")
    
    # Temperature sweep using Monte Carlo
    temperatures = [0.1, 0.3, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0]
    
    print("\n" + "="*70)
    print("  TRUE XY MODEL: TEMPERATURE SWEEP (Monte Carlo)")
    print("="*70)
    
    results = {}
    for T in temperatures:
        beta = 1.0 / T
        print(f"\nT = {T} (beta = {beta:.2f}):")
        
        # Monte Carlo sampling from Boltzmann distribution
        theta_samples, w_avg, h_x_avg, h_y_avg, H_avg = monte_carlo_sample(
            model, beta, lam, phi, n_samples=2000, n_burn=500
        )
        
        # Use averaged quantities
        w = w_avg
        mu_p, sigma_p, entropy = model.portfolio_stats(w)
        
        results[T] = {
            'theta': theta_samples[-1],  # Last sample
            'weights': w,
            'h_eff': (h_x_avg, h_y_avg),
            'mu': mu_p,
            'sigma': sigma_p,
            'entropy': entropy,
            'H': H_avg
        }
        
        top_idx = np.argmax(w)
        print(f"  Return = {mu_p*52*100:.1f}%, Vol = {sigma_p*np.sqrt(52)*100:.1f}%")
        print(f"  Entropy = {entropy:.2f}, <H> = {H_avg:.2f}")
        print(f"  Top: {labels_ordered[top_idx]} ({w[top_idx]*100:.1f}%)")
    
    # Benchmarks
    print("\nComputing benchmarks...")
    benchmarks = compute_benchmarks(mu_ordered, Sigma_ordered)
    
    print("Computing efficient frontier...")
    frontier_ret, frontier_std = efficient_frontier(mu_ordered, Sigma_ordered)
    
    # Plots
    print("\nCreating plots...")
    create_plots(model, results, benchmarks, frontier_ret, frontier_std,
                 positions_ordered, labels_ordered, mu_ordered, Sigma_ordered,
                 test_returns, output_dir)
    
    print("\n" + "="*70)
    print("  DONE - TRUE XY MODEL")
    print("="*70)
    print(f"\nPlots saved to: {output_dir}")

if __name__ == '__main__':
    main()
