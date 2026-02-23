"""
HYPERBOLIC DISTANCE VALIDATION

This script validates whether the Poincare disk embedding preserves
the correlation-based distance metric.

Key question: Is d_H(i,j) ~ f(1 - rho_ij)?

If yes -> embedding is metrically faithful
If no  -> embedding is only visually suggestive

We compute:
- Actual Poincare disk hyperbolic distance: d_H(z1, z2)
- Correlation-based distance: sqrt((1 - rho_ij) / 2)
- Scatter plot + correlation analysis
"""

import numpy as np
import pandas as pd
import yfinance as yf
from scipy.cluster.hierarchy import linkage, to_tree
from scipy.spatial.distance import squareform
from scipy.stats import spearmanr, pearsonr
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import warnings
warnings.filterwarnings('ignore')

# ═══════════════════════════════════════════════════════════════════════════════
# POINCARE DISK HYPERBOLIC DISTANCE
# ═══════════════════════════════════════════════════════════════════════════════

def poincare_distance(z1, z2):
    """
    Compute the hyperbolic distance between two points in the Poincare disk.
    
    Formula (curvature K = -1):
    d_H(z1, z2) = arcosh(1 + 2|z1 - z2|^2 / ((1 - |z1|^2)(1 - |z2|^2)))
    
    Equivalently:
    d_H(z1, z2) = 2 * arctanh(|z1 - z2| / |1 - z1 * conj(z2)|)
    
    Properties:
    - d_H >= 0
    - d_H(z, z) = 0
    - d_H -> infinity as points approach boundary
    """
    # Convert to complex numbers if given as tuples
    if isinstance(z1, tuple):
        z1 = complex(z1[0], z1[1])
    if isinstance(z2, tuple):
        z2 = complex(z2[0], z2[1])
    
    # Euclidean distance squared
    delta_sq = abs(z1 - z2) ** 2
    
    # Conformal factors
    denom1 = 1 - abs(z1) ** 2
    denom2 = 1 - abs(z2) ** 2
    
    # Handle numerical edge cases (points very close to boundary)
    denom1 = max(denom1, 1e-10)
    denom2 = max(denom2, 1e-10)
    
    # Hyperbolic distance via arcosh formula
    arg = 1 + 2 * delta_sq / (denom1 * denom2)
    
    # arcosh(x) = log(x + sqrt(x^2 - 1)) for x >= 1
    if arg < 1:
        arg = 1  # Numerical safety
    
    d_H = np.arccosh(arg)
    
    return d_H


def poincare_distance_matrix(positions):
    """Compute pairwise hyperbolic distances for all leaf nodes."""
    leaves = {k: v for k, v in positions.items() if not k.startswith('node_')}
    tickers = list(leaves.keys())
    n = len(tickers)
    
    d_H = np.zeros((n, n))
    
    for i, t1 in enumerate(tickers):
        for j, t2 in enumerate(tickers):
            if i < j:
                z1 = complex(leaves[t1][0], leaves[t1][1])
                z2 = complex(leaves[t2][0], leaves[t2][1])
                d = poincare_distance(z1, z2)
                d_H[i, j] = d
                d_H[j, i] = d
    
    return pd.DataFrame(d_H, index=tickers, columns=tickers)


# ═══════════════════════════════════════════════════════════════════════════════
# DATA & EMBEDDING (reuse from main script)
# ═══════════════════════════════════════════════════════════════════════════════

SP500_TICKERS = [
    'AAPL', 'MSFT', 'GOOGL', 'AMZN', 'NVDA', 'META', 'TSLA', 'BRK-B', 'UNH', 'JNJ',
    'XOM', 'JPM', 'V', 'PG', 'MA', 'HD', 'CVX', 'MRK', 'ABBV', 'LLY',
    'PEP', 'KO', 'COST', 'AVGO', 'TMO', 'MCD', 'WMT', 'CSCO', 'ACN', 'ABT',
    'DHR', 'NEE', 'VZ', 'ADBE', 'CMCSA', 'NKE', 'PM', 'TXN', 'BMY', 'UPS',
    'RTX', 'HON', 'QCOM', 'LOW', 'ORCL', 'MS', 'SPGI', 'GS', 'BLK', 'AMD'
]


def download_weekly_returns(tickers, period='2y'):
    print("[DOWNLOAD] Downloading S&P 500 weekly data...")
    data = yf.download(tickers, period=period, interval='1wk', auto_adjust=True, progress=False)
    if 'Close' in data.columns.get_level_values(0):
        prices = data['Close']
    else:
        prices = data
    prices = prices.dropna(axis=1, thresh=int(len(prices) * 0.8))
    prices = prices.dropna()
    returns = np.log(prices / prices.shift(1)).dropna()
    print(f"   + {len(returns.columns)} tickers, {len(returns)} weeks of data")
    return returns


def embed_tree_to_poincare(tree_root, labels, boundary_radius=0.92):
    """Embed ultrametric tree into Poincare disk."""
    positions = {}
    edges = []
    
    def get_max_depth(node, depth=0):
        if node.is_leaf():
            return depth
        return max(get_max_depth(node.get_left(), depth + 1),
                   get_max_depth(node.get_right(), depth + 1))
    
    max_depth = get_max_depth(tree_root)
    
    def traverse(node, angle_start, angle_end, depth=0, parent_pos=None):
        if max_depth > 0:
            normalized_depth = depth / max_depth
        else:
            normalized_depth = 0
        
        k = 2.5
        radius = boundary_radius * np.tanh(k * normalized_depth)
        
        if node.is_leaf():
            radius = boundary_radius
        
        angle = (angle_start + angle_end) / 2
        x = radius * np.cos(angle)
        y = radius * np.sin(angle)
        
        node_id = labels[node.id] if node.is_leaf() else f'node_{node.id}'
        positions[node_id] = (x, y, radius, angle, node.is_leaf())
        
        if parent_pos is not None:
            edges.append((parent_pos, (x, y)))
        
        if not node.is_leaf():
            left = node.get_left()
            right = node.get_right()
            left_count = left.get_count()
            right_count = right.get_count()
            total = left_count + right_count
            split_angle = angle_start + (angle_end - angle_start) * left_count / total
            traverse(left, angle_start, split_angle, depth + 1, (x, y))
            traverse(right, split_angle, angle_end, depth + 1, (x, y))
    
    traverse(tree_root, 0, 2 * np.pi, depth=0, parent_pos=None)
    return positions, edges


# ═══════════════════════════════════════════════════════════════════════════════
# VALIDATION VISUALIZATION
# ═══════════════════════════════════════════════════════════════════════════════

def create_validation_figure(corr_matrix, dist_matrix, d_H_matrix, positions):
    """
    Create the distance sanity check figure:
    - Panel 1: Scatter plot of d_H vs sqrt(1-rho)
    - Panel 2: Scatter plot of d_H vs ultrametric distance
    - Panel 3: Residual analysis
    - Panel 4: The Poincare disk with distance annotations
    """
    
    fig = plt.figure(figsize=(20, 16), facecolor='#0a0a14')
    
    # Extract pairwise data
    tickers = list(d_H_matrix.columns)
    n = len(tickers)
    
    d_H_values = []
    d_corr_values = []  # sqrt((1-rho)/2)
    d_raw_values = []   # 1 - rho
    rho_values = []
    pairs = []
    
    for i in range(n):
        for j in range(i+1, n):
            t1, t2 = tickers[i], tickers[j]
            
            if t1 in corr_matrix.columns and t2 in corr_matrix.columns:
                rho = corr_matrix.loc[t1, t2]
                d_H = d_H_matrix.loc[t1, t2]
                d_corr = np.sqrt((1 - rho) / 2)
                d_raw = 1 - rho
                
                d_H_values.append(d_H)
                d_corr_values.append(d_corr)
                d_raw_values.append(d_raw)
                rho_values.append(rho)
                pairs.append((t1, t2))
    
    d_H_values = np.array(d_H_values)
    d_corr_values = np.array(d_corr_values)
    d_raw_values = np.array(d_raw_values)
    rho_values = np.array(rho_values)
    
    # Compute statistics
    spearman_corr, spearman_p = spearmanr(d_H_values, d_corr_values)
    pearson_corr, pearson_p = pearsonr(d_H_values, d_corr_values)
    
    spearman_raw, _ = spearmanr(d_H_values, d_raw_values)
    
    # ═══════════════════════════════════════════════════════════════════════════
    # PANEL 1: d_H vs sqrt((1-rho)/2) - THE KEY VALIDATION
    # ═══════════════════════════════════════════════════════════════════════════
    
    ax1 = fig.add_subplot(2, 2, 1, facecolor='#0a0a14')
    
    # Color by correlation strength
    colors = plt.cm.coolwarm(1 - (rho_values - rho_values.min()) / (rho_values.max() - rho_values.min()))
    
    scatter1 = ax1.scatter(d_corr_values, d_H_values, c=rho_values, cmap='coolwarm_r', 
                           s=15, alpha=0.6, edgecolors='none')
    
    # Fit line (linear regression)
    z = np.polyfit(d_corr_values, d_H_values, 1)
    p = np.poly1d(z)
    x_fit = np.linspace(d_corr_values.min(), d_corr_values.max(), 100)
    ax1.plot(x_fit, p(x_fit), 'w--', linewidth=2, alpha=0.8, label=f'Linear fit')
    
    # Perfect monotonic reference
    ax1.plot([0, 1], [0, d_H_values.max()], 'g:', linewidth=1.5, alpha=0.5, label='Ideal monotonic')
    
    ax1.set_xlabel(r'Correlation Distance: $\sqrt{(1-\rho_{ij})/2}$', fontsize=12, color='white')
    ax1.set_ylabel(r'Hyperbolic Distance: $d_H(i,j)$', fontsize=12, color='white')
    ax1.set_title('METRIC VALIDATION: Hyperbolic vs Correlation Distance', 
                  fontsize=14, color='white', fontweight='bold', pad=10)
    
    # Statistics box
    stats_text = (f'Spearman r = {spearman_corr:.4f}\n'
                  f'Pearson r = {pearson_corr:.4f}\n'
                  f'n = {len(d_H_values)} pairs')
    ax1.text(0.05, 0.95, stats_text, transform=ax1.transAxes, fontsize=11,
             verticalalignment='top', color='#00ff88', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='#1a1a2e', edgecolor='#00ff88', alpha=0.8))
    
    # Verdict
    if spearman_corr > 0.8:
        verdict = "STRONG MONOTONIC RELATIONSHIP"
        verdict_color = '#00ff88'
    elif spearman_corr > 0.5:
        verdict = "MODERATE MONOTONIC TREND"
        verdict_color = '#ffaa00'
    else:
        verdict = "WEAK/NO RELATIONSHIP"
        verdict_color = '#ff4444'
    
    ax1.text(0.95, 0.05, verdict, transform=ax1.transAxes, fontsize=12,
             horizontalalignment='right', color=verdict_color, fontweight='bold',
             fontfamily='monospace')
    
    cbar1 = plt.colorbar(scatter1, ax=ax1, shrink=0.8)
    cbar1.set_label(r'Correlation $\rho_{ij}$', color='white', fontsize=10)
    cbar1.ax.yaxis.set_tick_params(color='white')
    plt.setp(plt.getp(cbar1.ax.axes, 'yticklabels'), color='white')
    
    ax1.tick_params(colors='white')
    ax1.spines['bottom'].set_color('#4a6fa5')
    ax1.spines['left'].set_color('#4a6fa5')
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)
    ax1.grid(True, alpha=0.2, color='#4a6fa5')
    
    # ═══════════════════════════════════════════════════════════════════════════
    # PANEL 2: d_H vs (1 - rho) raw
    # ═══════════════════════════════════════════════════════════════════════════
    
    ax2 = fig.add_subplot(2, 2, 2, facecolor='#0a0a14')
    
    scatter2 = ax2.scatter(d_raw_values, d_H_values, c=rho_values, cmap='coolwarm_r',
                           s=15, alpha=0.6, edgecolors='none')
    
    # Fit
    z2 = np.polyfit(d_raw_values, d_H_values, 1)
    p2 = np.poly1d(z2)
    x_fit2 = np.linspace(d_raw_values.min(), d_raw_values.max(), 100)
    ax2.plot(x_fit2, p2(x_fit2), 'w--', linewidth=2, alpha=0.8)
    
    ax2.set_xlabel(r'Raw Dissimilarity: $1 - \rho_{ij}$', fontsize=12, color='white')
    ax2.set_ylabel(r'Hyperbolic Distance: $d_H(i,j)$', fontsize=12, color='white')
    ax2.set_title('Hyperbolic vs Raw Dissimilarity', fontsize=14, color='white', fontweight='bold', pad=10)
    
    ax2.text(0.05, 0.95, f'Spearman r = {spearman_raw:.4f}', transform=ax2.transAxes, 
             fontsize=11, verticalalignment='top', color='#00ff88', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='#1a1a2e', edgecolor='#00ff88', alpha=0.8))
    
    cbar2 = plt.colorbar(scatter2, ax=ax2, shrink=0.8)
    cbar2.set_label(r'$\rho_{ij}$', color='white', fontsize=10)
    cbar2.ax.yaxis.set_tick_params(color='white')
    plt.setp(plt.getp(cbar2.ax.axes, 'yticklabels'), color='white')
    
    ax2.tick_params(colors='white')
    ax2.spines['bottom'].set_color('#4a6fa5')
    ax2.spines['left'].set_color('#4a6fa5')
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)
    ax2.grid(True, alpha=0.2, color='#4a6fa5')
    
    # ═══════════════════════════════════════════════════════════════════════════
    # PANEL 3: Residual / Rank comparison
    # ═══════════════════════════════════════════════════════════════════════════
    
    ax3 = fig.add_subplot(2, 2, 3, facecolor='#0a0a14')
    
    # Rank-rank plot (more robust)
    from scipy.stats import rankdata
    rank_d_H = rankdata(d_H_values)
    rank_d_corr = rankdata(d_corr_values)
    
    ax3.scatter(rank_d_corr, rank_d_H, c='#00d4ff', s=10, alpha=0.4, edgecolors='none')
    
    # Perfect rank line
    ax3.plot([0, len(rank_d_H)], [0, len(rank_d_H)], 'g--', linewidth=2, alpha=0.7, 
             label='Perfect rank preservation')
    
    ax3.set_xlabel('Rank by Correlation Distance', fontsize=12, color='white')
    ax3.set_ylabel('Rank by Hyperbolic Distance', fontsize=12, color='white')
    ax3.set_title('RANK PRESERVATION CHECK', fontsize=14, color='white', fontweight='bold', pad=10)
    
    ax3.tick_params(colors='white')
    ax3.spines['bottom'].set_color('#4a6fa5')
    ax3.spines['left'].set_color('#4a6fa5')
    ax3.spines['top'].set_visible(False)
    ax3.spines['right'].set_visible(False)
    ax3.grid(True, alpha=0.2, color='#4a6fa5')
    ax3.legend(loc='lower right', facecolor='#1a1a2e', edgecolor='#4a6fa5', labelcolor='white')
    
    # ═══════════════════════════════════════════════════════════════════════════
    # PANEL 4: Distribution comparison
    # ═══════════════════════════════════════════════════════════════════════════
    
    ax4 = fig.add_subplot(2, 2, 4, facecolor='#0a0a14')
    
    # Normalize both to [0, 1] for comparison
    d_H_norm = (d_H_values - d_H_values.min()) / (d_H_values.max() - d_H_values.min())
    d_corr_norm = (d_corr_values - d_corr_values.min()) / (d_corr_values.max() - d_corr_values.min())
    
    ax4.hist(d_H_norm, bins=40, alpha=0.6, color='#00d4ff', label='Hyperbolic $d_H$ (normalized)', density=True)
    ax4.hist(d_corr_norm, bins=40, alpha=0.6, color='#ff6b6b', label='Correlation dist (normalized)', density=True)
    
    ax4.set_xlabel('Normalized Distance', fontsize=12, color='white')
    ax4.set_ylabel('Density', fontsize=12, color='white')
    ax4.set_title('DISTRIBUTION COMPARISON', fontsize=14, color='white', fontweight='bold', pad=10)
    
    ax4.tick_params(colors='white')
    ax4.spines['bottom'].set_color('#4a6fa5')
    ax4.spines['left'].set_color('#4a6fa5')
    ax4.spines['top'].set_visible(False)
    ax4.spines['right'].set_visible(False)
    ax4.legend(loc='upper right', facecolor='#1a1a2e', edgecolor='#4a6fa5', labelcolor='white')
    
    # ═══════════════════════════════════════════════════════════════════════════
    # MAIN TITLE
    # ═══════════════════════════════════════════════════════════════════════════
    
    fig.suptitle('HYPERBOLIC DISTANCE VALIDATION\n'
                 r'Is $d_H(i,j) \approx f(\rho_{ij})$? Testing metric faithfulness of Poincare embedding',
                 fontsize=18, color='white', fontweight='bold', y=0.98)
    
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    
    return fig, {
        'spearman': spearman_corr,
        'spearman_p': spearman_p,
        'pearson': pearson_corr,
        'pearson_p': pearson_p,
        'n_pairs': len(d_H_values)
    }


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 70)
    print("  HYPERBOLIC DISTANCE VALIDATION")
    print("  Testing: d_H(i,j) ~ f(1 - rho_ij)?")
    print("=" * 70)
    print()
    
    # Download data
    returns = download_weekly_returns(SP500_TICKERS)
    
    # Compute correlation matrix
    print("[CORR] Computing correlation matrix...")
    corr_matrix = returns.corr()
    corr_matrix = corr_matrix.clip(-1, 1)
    
    # Compute ultrametric distance
    print("[DIST] Computing ultrametric distance...")
    dist_matrix = np.sqrt((1 - corr_matrix) / 2)
    np.fill_diagonal(dist_matrix.values, 0)
    
    # Build tree and embed
    print("[TREE] Building HRP tree...")
    condensed = squareform(dist_matrix.values)
    Z = linkage(condensed, method='single')
    tree_root, _ = to_tree(Z, rd=True)
    
    print("[EMBED] Embedding into Poincare disk...")
    labels = list(dist_matrix.columns)
    positions, edges = embed_tree_to_poincare(tree_root, labels)
    
    # Compute hyperbolic distances
    print("[d_H] Computing pairwise hyperbolic distances...")
    d_H_matrix = poincare_distance_matrix(positions)
    
    # Create validation figure
    print("[PLOT] Creating validation figure...")
    fig, stats = create_validation_figure(corr_matrix, dist_matrix, d_H_matrix, positions)
    
    # Save
    output_path = r'C:\Users\Admin\Downloads\hyperbolic_distance_validation.png'
    fig.savefig(output_path, dpi=200, bbox_inches='tight', facecolor='#0a0a14', edgecolor='none')
    print(f"\n[OK] Saved: {output_path}")
    
    # Print summary
    print("\n" + "=" * 70)
    print("  VALIDATION RESULTS")
    print("=" * 70)
    print(f"""
    Spearman correlation:  {stats['spearman']:.4f}  (p = {stats['spearman_p']:.2e})
    Pearson correlation:   {stats['pearson']:.4f}  (p = {stats['pearson_p']:.2e})
    Number of pairs:       {stats['n_pairs']}
    
    INTERPRETATION:
    """)
    
    if stats['spearman'] > 0.8:
        print("    [STRONG] The embedding preserves metric structure well.")
        print("    Hyperbolic distances are monotonically related to correlation distances.")
        print("    The Poincare disk is METRICALLY FAITHFUL, not just visually suggestive.")
    elif stats['spearman'] > 0.5:
        print("    [MODERATE] Partial metric preservation.")
        print("    Hyperbolic distances show trend but with significant scatter.")
        print("    Embedding captures structure but loses some metric precision.")
    else:
        print("    [WEAK] Poor metric preservation.")
        print("    The embedding is primarily structural/topological, not metric.")
        print("    Use with caution for distance-based analysis.")
    
    print("""
    CAVEATS:
    - Curvature K = -1 is ASSUMED, not inferred from data
    - Tree embedding places all leaves at same radius (boundary)
    - Angular separation, not radial, carries the metric information
    - This is a TREE embedding, not a general hyperbolic MDS
    """)
    
    plt.show()


if __name__ == '__main__':
    main()
