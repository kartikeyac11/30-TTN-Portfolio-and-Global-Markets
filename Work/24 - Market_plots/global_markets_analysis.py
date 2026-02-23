"""
GLOBAL MARKETS FREE ENERGY PORTFOLIO ANALYSIS

Tests the free energy portfolio optimization on 5 global markets:
1. S&P 500 (USA)
2. FTSE 100 (UK)
3. DAX 40 (Germany)
4. Nikkei 225 (Japan)
5. Hang Seng (Hong Kong)

Each market gets its own folder with 6 plots.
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
# MARKET DEFINITIONS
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
    'NIKKEI225': {
        'name': 'Nikkei 225 (Japan)',
        'tickers': [
            '7203.T', '6758.T', '9984.T', '8306.T', '6861.T', '6902.T', '7267.T',
            '9432.T', '4063.T', '8035.T', '6501.T', '7751.T', '4502.T', '6954.T',
            '8316.T', '9433.T', '4503.T', '6367.T', '7974.T', '8411.T',
            '6098.T', '4661.T', '9983.T', '2914.T', '6594.T', '7733.T', '4568.T',
            '6273.T', '3382.T', '8031.T'
        ],
        'currency': 'JPY'
    },
    'HANGSENG': {
        'name': 'Hang Seng (Hong Kong)',
        'tickers': [
            '0700.HK', '9988.HK', '0005.HK', '1299.HK', '0941.HK', '2318.HK', '0883.HK',
            '0011.HK', '0388.HK', '0016.HK', '0001.HK', '0003.HK', '0027.HK', '1398.HK',
            '0066.HK', '0012.HK', '2388.HK', '0002.HK', '0006.HK', '0017.HK',
            '0101.HK', '0175.HK', '0267.HK', '0386.HK', '0688.HK', '0762.HK',
            '0823.HK', '0857.HK', '0939.HK', '1109.HK'
        ],
        'currency': 'HKD'
    }
}

# =============================================================================
# DATA DOWNLOAD
# =============================================================================

def download_market_data(market_key, start_train='2023-01-01', end_train='2025-01-01',
                         start_test='2025-01-01', end_test='2026-01-01'):
    """Download data for a specific market"""
    market = MARKETS[market_key]
    tickers = market['tickers']
    
    print(f"\n  Downloading {market['name']}...")
    
    # Training data
    raw_train = yf.download(tickers, start=start_train, end=end_train, 
                            interval='1wk', progress=False)
    
    if isinstance(raw_train.columns, pd.MultiIndex):
        if 'Adj Close' in raw_train.columns.get_level_values(0):
            train_data = raw_train['Adj Close']
        else:
            train_data = raw_train['Close']
    else:
        train_data = raw_train
    
    # Drop columns with too many NaNs
    train_data = train_data.dropna(axis=1, thresh=int(len(train_data) * 0.8))
    train_data = train_data.dropna()
    
    if len(train_data.columns) < 10:
        print(f"    Warning: Only {len(train_data.columns)} assets available")
        return None, None, []
    
    # Test data
    valid_tickers = list(train_data.columns)
    raw_test = yf.download(valid_tickers, start=start_test, end=end_test,
                           interval='1wk', progress=False)
    
    if isinstance(raw_test.columns, pd.MultiIndex):
        if 'Adj Close' in raw_test.columns.get_level_values(0):
            test_data = raw_test['Adj Close']
        else:
            test_data = raw_test['Close']
    else:
        test_data = raw_test
    
    test_data = test_data.dropna()
    
    print(f"    Training: {len(train_data)} weeks, {len(train_data.columns)} assets")
    print(f"    Testing: {len(test_data)} weeks")
    
    return train_data, test_data, valid_tickers

# =============================================================================
# HYPERBOLIC EMBEDDING
# =============================================================================

def poincare_distance(z1, z2):
    """Hyperbolic distance in Poincare disk"""
    diff = np.abs(z1 - z2)
    denom = np.abs(1 - np.conj(z1) * z2)
    arg = 2 * diff**2 / ((1 - np.abs(z1)**2) * (1 - np.abs(z2)**2) + 1e-10)
    return np.arccosh(1 + arg + 1e-10)

def embed_tree_hyperbolic(linkage_matrix, n_assets, max_radius=0.95):
    """Embed Ward tree into Poincare disk"""
    n_nodes = 2 * n_assets - 1
    positions = {}
    
    heights = np.zeros(n_nodes)
    children = {i: [] for i in range(n_nodes)}
    
    for idx, (c1, c2, h, _) in enumerate(linkage_matrix):
        node = n_assets + idx
        heights[node] = h
        children[node] = [int(c1), int(c2)]
    
    max_height = np.max(heights) + 1e-10
    
    def embed_node(node, angle_start, angle_end, parent_radius=0):
        if node < n_assets:
            angle = (angle_start + angle_end) / 2
            radius = max_radius
            positions[node] = radius * np.exp(1j * angle)
        else:
            h = heights[node]
            radius = max_radius * (h / max_height) ** 0.5
            angle = (angle_start + angle_end) / 2
            positions[node] = radius * np.exp(1j * angle)
            
            c1, c2 = children[node]
            mid_angle = (angle_start + angle_end) / 2
            embed_node(c1, angle_start, mid_angle, radius)
            embed_node(c2, mid_angle, angle_end, radius)
    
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
# FREE ENERGY MODEL
# =============================================================================

class FreeEnergyModel:
    """Free Energy Portfolio Optimization Model"""
    
    def __init__(self, mu, Sigma, D_hyperbolic, alpha=0.5):
        self.N = len(mu)
        self.mu = mu
        self.Sigma = Sigma
        self.mu_normalized = (mu - np.mean(mu)) / (np.std(mu) + 1e-8)
        
        # Couplings from hyperbolic distances
        self.J = np.exp(-alpha * D_hyperbolic)
        np.fill_diagonal(self.J, 0)
        row_sums = np.sum(self.J, axis=1, keepdims=True)
        self.J = self.J / (row_sums + 1e-8)
    
    def weights(self, theta, beta, phi=0.0):
        alignment = np.cos(theta - phi)
        h = alignment + self.mu_normalized
        logits = beta * h
        logits = logits - np.max(logits)
        exp_logits = np.exp(logits)
        return exp_logits / np.sum(exp_logits)
    
    def free_energy(self, theta, T, lam=5.0, gamma=0.1, phi=0.0):
        beta = 1.0 / T
        
        # XY spin energy
        E_spin = 0.0
        for i in range(self.N):
            for j in range(i+1, self.N):
                E_spin -= self.J[i, j] * np.cos(theta[i] - theta[j])
        
        # Weights
        w = self.weights(theta, beta, phi)
        
        # Return term
        E_return = -lam * np.dot(self.mu_normalized, w)
        
        # Entropy term
        w_safe = np.maximum(w, 1e-10)
        E_entropy = gamma * np.sum(w * np.log(w_safe))
        
        return E_spin + E_return + E_entropy
    
    def optimize(self, T, lam=5.0, gamma=0.1, phi=0.0, n_restarts=10):
        best_F = np.inf
        best_theta = None
        
        for _ in range(n_restarts):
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
        beta = 1.0 / T
        w = self.weights(theta, beta, phi)
        mu_p = np.dot(w, self.mu)
        sigma_p = np.sqrt(np.dot(w, np.dot(self.Sigma, w)))
        w_safe = np.maximum(w, 1e-10)
        entropy = -np.sum(w * np.log(w_safe))
        return mu_p, sigma_p, w, entropy

# =============================================================================
# BENCHMARKS
# =============================================================================

def compute_benchmarks(mu, Sigma):
    N = len(mu)
    benchmarks = {}
    
    # Equal weight
    benchmarks['Equal Weight'] = np.ones(N) / N
    
    # Min variance
    try:
        inv_Sigma = np.linalg.inv(Sigma + 1e-6 * np.eye(N))
        ones = np.ones(N)
        w_mv = inv_Sigma @ ones / (ones @ inv_Sigma @ ones)
        w_mv = np.maximum(w_mv, 0)
        w_mv = w_mv / np.sum(w_mv)
        benchmarks['Min Variance'] = w_mv
    except:
        benchmarks['Min Variance'] = np.ones(N) / N
    
    # Max Sharpe
    try:
        def neg_sharpe(w):
            ret = np.dot(w, mu)
            vol = np.sqrt(np.dot(w, np.dot(Sigma, w)))
            return -ret / (vol + 1e-8)
        
        constraints = [{'type': 'eq', 'fun': lambda w: np.sum(w) - 1}]
        bounds = [(0, 1) for _ in range(N)]
        result = minimize(neg_sharpe, np.ones(N)/N, method='SLSQP', 
                         bounds=bounds, constraints=constraints)
        benchmarks['Max Sharpe'] = result.x
    except:
        benchmarks['Max Sharpe'] = np.ones(N) / N
    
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
        
        try:
            result = minimize(portfolio_vol, np.ones(N)/N, method='SLSQP', 
                             bounds=bounds, constraints=constraints)
            if result.success:
                frontier_std.append(result.fun)
                frontier_ret.append(target)
        except:
            pass
    
    return np.array(frontier_ret), np.array(frontier_std)

# =============================================================================
# VISUALIZATION
# =============================================================================

def create_market_plots(model, results, benchmarks, frontier_ret, frontier_std,
                        positions, labels, mu, Sigma, test_returns, 
                        market_name, output_dir):
    """Create all 6 plots for a market"""
    
    ann_ret = 52
    ann_vol = np.sqrt(52)
    N = len(labels)
    
    # Shorten labels for display
    short_labels = [l.split('.')[0][:6] for l in labels]
    
    # =========================================================================
    # Plot 1: Coupling Matrix
    # =========================================================================
    fig, ax = plt.subplots(figsize=(10, 8), facecolor='#080810')
    ax.set_facecolor('#080810')
    
    im = ax.imshow(model.J, cmap='magma', aspect='equal')
    ax.set_title(f'{market_name}\nHYPERBOLIC COUPLING MATRIX', 
                 fontsize=14, color='white', fontweight='bold')
    
    if N <= 30:
        ax.set_xticks(range(N))
        ax.set_yticks(range(N))
        ax.set_xticklabels(short_labels, rotation=90, fontsize=6, color='white')
        ax.set_yticklabels(short_labels, fontsize=6, color='white')
    else:
        ax.set_xticks([])
        ax.set_yticks([])
    
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('J_ij', color='white')
    cbar.ax.yaxis.set_tick_params(color='white')
    plt.setp(plt.getp(cbar.ax.axes, 'yticklabels'), color='white')
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/1_coupling_matrix.png', dpi=150, facecolor='#080810', bbox_inches='tight')
    plt.close()
    
    # =========================================================================
    # Plot 2: Poincare Disk with Spins
    # =========================================================================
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
            
            for i in range(N):
                z = positions[i]
                x, y = z.real, z.imag
                size = 50 + 1500 * w[i]
                color = plt.cm.hsv(theta[i] / (2 * np.pi))
                ax.scatter(x, y, s=size, c=[color], edgecolor='white', linewidth=0.3, zorder=3)
            
            # Top 3 labels
            top_3 = np.argsort(w)[-3:]
            for i in top_3:
                z = positions[i]
                ax.annotate(short_labels[i], (z.real, z.imag), fontsize=7, color='white',
                           ha='center', va='bottom', xytext=(0, 8), textcoords='offset points')
        
        ax.set_xlim(-1.2, 1.2)
        ax.set_ylim(-1.2, 1.2)
        ax.set_title(f'T = {T}', fontsize=12, color='white', fontweight='bold')
        ax.axis('off')
    
    fig.suptitle(f'{market_name} - POINCARE DISK EMBEDDINGS', 
                 fontsize=14, color='white', fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{output_dir}/2_poincare_spins.png', dpi=150, facecolor='#080810', bbox_inches='tight')
    plt.close()
    
    # =========================================================================
    # Plot 3: Efficient Frontier
    # =========================================================================
    fig, ax = plt.subplots(figsize=(12, 8), facecolor='#080810')
    ax.set_facecolor('#080810')
    
    if len(frontier_ret) > 0:
        ax.plot(frontier_std * ann_vol * 100, frontier_ret * ann_ret * 100,
                'w-', linewidth=2.5, label='Efficient Frontier', zorder=1)
    
    temps = sorted(results.keys())
    cmap = plt.cm.coolwarm_r
    
    stds = [results[T]['sigma'] * ann_vol * 100 for T in temps]
    rets = [results[T]['mu'] * ann_ret * 100 for T in temps]
    ax.plot(stds, rets, '-', color='#ffaa00', linewidth=2.5, alpha=0.8, 
            label='Free Energy Path', zorder=2)
    
    for i, T in enumerate(temps):
        r = results[T]
        color = cmap(i / (len(temps) - 1))
        ax.scatter(r['sigma'] * ann_vol * 100, r['mu'] * ann_ret * 100,
                  c=[color], s=150, zorder=3, edgecolor='white', linewidth=1.5)
        
        offset_y = 8 if i % 2 == 0 else -15
        ax.annotate(f'T={T}', 
                   (r['sigma'] * ann_vol * 100, r['mu'] * ann_ret * 100),
                   xytext=(8, offset_y), textcoords='offset points',
                   fontsize=8, color='white')
    
    markers = {'Equal Weight': 'D', 'Min Variance': 'v', 'Max Sharpe': '^'}
    for name, w_bench in benchmarks.items():
        mu_p = np.dot(w_bench, mu)
        sigma_p = np.sqrt(np.dot(w_bench, np.dot(Sigma, w_bench)))
        ax.scatter(sigma_p * ann_vol * 100, mu_p * ann_ret * 100,
                  marker=markers[name], s=150, c='lime', 
                  edgecolor='black', linewidth=1.5, zorder=4, label=name)
    
    ax.set_xlabel('Annualized Volatility (%)', fontsize=12, color='white')
    ax.set_ylabel('Annualized Return (%)', fontsize=12, color='white')
    ax.set_title(f'{market_name}\nEFFICIENT FRONTIER vs FREE ENERGY', 
                 fontsize=14, color='white', fontweight='bold')
    ax.tick_params(colors='white')
    ax.legend(loc='best', facecolor='#1a1a2e', edgecolor='white', labelcolor='white', fontsize=8)
    ax.grid(True, alpha=0.2, color='white')
    
    for spine in ax.spines.values():
        spine.set_color('#4a6fa5')
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/3_efficient_frontier.png', dpi=150, facecolor='#080810', bbox_inches='tight')
    plt.close()
    
    # =========================================================================
    # Plot 4: Weight Evolution
    # =========================================================================
    fig, axes = plt.subplots(2, 4, figsize=(16, 8), facecolor='#080810')
    
    for idx, T in enumerate(temps):
        ax = axes[idx // 4, idx % 4]
        ax.set_facecolor('#080810')
        
        w = results[T]['weights']
        sorted_idx = np.argsort(w)[::-1][:15]  # Top 15
        
        colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(sorted_idx)))
        ax.barh(range(len(sorted_idx)), w[sorted_idx], color=colors)
        ax.set_yticks(range(len(sorted_idx)))
        ax.set_yticklabels([short_labels[i] for i in sorted_idx], fontsize=6, color='white')
        ax.set_title(f'T = {T}\nH = {results[T]["entropy"]:.2f}', 
                     fontsize=9, color='white', fontweight='bold')
        ax.tick_params(colors='white', labelsize=7)
        ax.set_xlim(0, max(0.3, np.max(w) * 1.1))
        ax.invert_yaxis()
        
        for spine in ax.spines.values():
            spine.set_color('#4a6fa5')
    
    fig.suptitle(f'{market_name} - WEIGHT DISTRIBUTION vs TEMPERATURE', 
                 fontsize=14, color='white', fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{output_dir}/4_weight_evolution.png', dpi=150, facecolor='#080810', bbox_inches='tight')
    plt.close()
    
    # =========================================================================
    # Plot 5: Statistics Table
    # =========================================================================
    fig, ax = plt.subplots(figsize=(14, 6), facecolor='#080810')
    ax.set_facecolor('#080810')
    ax.axis('off')
    
    headers = ['T', 'Return (%)', 'Vol (%)', 'Sharpe', 'Entropy', 'Top Holding']
    table_data = []
    
    for T in temps:
        r = results[T]
        ret = r['mu'] * ann_ret * 100
        vol = r['sigma'] * ann_vol * 100
        sharpe = ret / vol if vol > 0 else 0
        top_idx = np.argmax(r['weights'])
        
        table_data.append([
            f'{T}', f'{ret:.1f}', f'{vol:.1f}', f'{sharpe:.2f}',
            f'{r["entropy"]:.2f}', f'{short_labels[top_idx]} ({r["weights"][top_idx]*100:.1f}%)'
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
    
    ax.set_title(f'{market_name} - PORTFOLIO STATISTICS', fontsize=14, color='white', 
                 fontweight='bold', pad=20)
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/5_stats_table.png', dpi=150, facecolor='#080810', bbox_inches='tight')
    plt.close()
    
    # =========================================================================
    # Plot 6: Out-of-sample Performance
    # =========================================================================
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
                    ax.plot(cum_returns.index, cum_returns.values, 
                           color=color, linewidth=2, label=f'T={T}')
            
            # Equal weight
            w_eq = np.ones(len(common_cols)) / len(common_cols)
            eq_returns = (test_returns[common_cols] * w_eq).sum(axis=1)
            eq_cum = (1 + eq_returns).cumprod()
            ax.plot(eq_cum.index, eq_cum.values, 'w--', linewidth=2, label='Equal Weight')
        
        ax.set_xlabel('Date', fontsize=11, color='white')
        ax.set_ylabel('Portfolio Value ($1)', fontsize=11, color='white')
        ax.set_title(f'{market_name} - OUT-OF-SAMPLE PERFORMANCE (2025)', 
                     fontsize=14, color='white', fontweight='bold')
        ax.tick_params(colors='white')
        ax.legend(loc='best', facecolor='#1a1a2e', edgecolor='white', labelcolor='white', fontsize=8)
        ax.grid(True, alpha=0.2, color='white')
        
        for spine in ax.spines.values():
            spine.set_color('#4a6fa5')
        
        plt.tight_layout()
        plt.savefig(f'{output_dir}/6_oos_performance.png', dpi=150, facecolor='#080810', bbox_inches='tight')
        plt.close()
    else:
        # Create placeholder
        fig, ax = plt.subplots(figsize=(12, 6), facecolor='#080810')
        ax.set_facecolor('#080810')
        ax.text(0.5, 0.5, 'Insufficient test data', ha='center', va='center', 
                fontsize=20, color='white')
        ax.axis('off')
        plt.savefig(f'{output_dir}/6_oos_performance.png', dpi=150, facecolor='#080810', bbox_inches='tight')
        plt.close()
    
    print(f"    Saved 6 plots to {output_dir}")

# =============================================================================
# MAIN ANALYSIS FUNCTION
# =============================================================================

def analyze_market(market_key, base_output_dir):
    """Run full analysis on a single market"""
    
    market = MARKETS[market_key]
    market_name = market['name']
    
    # Create output directory
    output_dir = os.path.join(base_output_dir, market_key)
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"\n{'='*60}")
    print(f"  ANALYZING: {market_name}")
    print(f"{'='*60}")
    
    # Download data
    train_data, test_data, valid_tickers = download_market_data(market_key)
    
    if train_data is None or len(valid_tickers) < 10:
        print(f"  ERROR: Insufficient data for {market_name}")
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
    dist_condensed = squareform(dist)
    
    Z = linkage(dist_condensed, method='ward')
    
    # Hyperbolic embedding
    positions = embed_tree_hyperbolic(Z, N)
    D_hyperbolic = compute_hyperbolic_distances(positions, N)
    
    # Reorder by dendrogram
    order = leaves_list(Z)
    D_ordered = D_hyperbolic[np.ix_(order, order)]
    positions_ordered = {i: positions[order[i]] for i in range(N)}
    labels_ordered = [labels[i] for i in order]
    mu_ordered = mu[order]
    Sigma_ordered = Sigma[np.ix_(order, order)]
    
    # Create model
    model = FreeEnergyModel(
        mu=mu_ordered,
        Sigma=Sigma_ordered,
        D_hyperbolic=D_ordered,
        alpha=0.5
    )
    
    # Temperature sweep
    temperatures = [0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0]
    
    print(f"\n  Running temperature sweep...")
    
    results = {}
    for T in temperatures:
        theta_opt, F_opt = model.optimize(T, lam=5.0, gamma=0.1, n_restarts=5)
        mu_p, sigma_p, w, entropy = model.portfolio_stats(theta_opt, T)
        
        results[T] = {
            'theta': theta_opt,
            'weights': w,
            'mu': mu_p,
            'sigma': sigma_p,
            'entropy': entropy,
            'F': F_opt
        }
        
        top_idx = np.argmax(w)
        print(f"    T={T:5.2f}: Ret={mu_p*52*100:6.1f}%, Vol={sigma_p*np.sqrt(52)*100:6.1f}%, "
              f"H={entropy:.2f}")
    
    # Benchmarks
    benchmarks = compute_benchmarks(mu_ordered, Sigma_ordered)
    
    # Efficient frontier
    frontier_ret, frontier_std = efficient_frontier(mu_ordered, Sigma_ordered)
    
    # Create plots
    print(f"\n  Creating plots...")
    create_market_plots(
        model, results, benchmarks, frontier_ret, frontier_std,
        positions_ordered, labels_ordered, mu_ordered, Sigma_ordered,
        test_returns, market_name, output_dir
    )
    
    return {
        'market': market_name,
        'n_assets': N,
        'results': results,
        'benchmarks': benchmarks
    }

# =============================================================================
# MAIN
# =============================================================================

def main():
    base_output_dir = r'C:\Users\Admin\Downloads\Market_plots'
    
    print("="*70)
    print("  GLOBAL MARKETS FREE ENERGY PORTFOLIO ANALYSIS")
    print("="*70)
    
    all_results = {}
    
    for market_key in MARKETS.keys():
        try:
            result = analyze_market(market_key, base_output_dir)
            if result:
                all_results[market_key] = result
        except Exception as e:
            print(f"\n  ERROR analyzing {market_key}: {e}")
    
    # Summary
    print("\n" + "="*70)
    print("  SUMMARY")
    print("="*70)
    
    for key, result in all_results.items():
        print(f"\n  {result['market']}: {result['n_assets']} assets")
        if 0.1 in result['results'] and 10.0 in result['results']:
            r_low = result['results'][0.1]
            r_high = result['results'][10.0]
            print(f"    T=0.1:  Return={r_low['mu']*52*100:.1f}%, Vol={r_low['sigma']*np.sqrt(52)*100:.1f}%")
            print(f"    T=10.0: Return={r_high['mu']*52*100:.1f}%, Vol={r_high['sigma']*np.sqrt(52)*100:.1f}%")
    
    print("\n" + "="*70)
    print("  DONE - All plots saved to Market_plots/<MARKET>/")
    print("="*70)

if __name__ == '__main__':
    main()
