"""
S&P 500 Hyperbolic Embedding: ALL LINKAGE METHODS COMPARISON

Compare all scipy hierarchical clustering linkage methods:
- single: minimum/nearest neighbor
- complete: maximum/farthest neighbor  
- average: UPGMA (unweighted pair group method with arithmetic mean)
- weighted: WPGMA (weighted pair group method with arithmetic mean)
- centroid: UPGMC (unweighted pair group method using centroids)
- median: WPGMC (weighted pair group method using centroids)
- ward: Ward's minimum variance method

All produce valid ultrametric trees -> All embed into hyperbolic space
Question: Which ultrametric best preserves the original correlation metric?
"""

import numpy as np
import pandas as pd
import yfinance as yf
from scipy.cluster.hierarchy import linkage, to_tree, dendrogram
from scipy.spatial.distance import squareform
from scipy.stats import spearmanr, pearsonr
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from matplotlib.gridspec import GridSpec
import warnings
warnings.filterwarnings('ignore')

# ═══════════════════════════════════════════════════════════════════════════════
# POINCARE GEOMETRY
# ═══════════════════════════════════════════════════════════════════════════════

def poincare_distance(z1, z2):
    """Hyperbolic distance in Poincare disk (K = -1)."""
    delta_sq = np.abs(z1 - z2) ** 2
    denom1 = np.maximum(1 - np.abs(z1) ** 2, 1e-10)
    denom2 = np.maximum(1 - np.abs(z2) ** 2, 1e-10)
    arg = 1 + 2 * delta_sq / (denom1 * denom2)
    return np.arccosh(np.maximum(arg, 1.0))


def poincare_geodesic(p1, p2, num_points=50):
    """Compute hyperbolic geodesic (circular arc orthogonal to boundary)."""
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
    """Embed tree into Poincare disk."""
    positions = {}
    
    def get_max_depth(node, depth=0):
        if node.is_leaf(): return depth
        return max(get_max_depth(node.get_left(), depth+1), 
                   get_max_depth(node.get_right(), depth+1))
    max_depth = max(get_max_depth(tree_root), 1)
    
    def traverse(node, angle_start, angle_end, depth=0):
        radius = boundary_radius if node.is_leaf() else boundary_radius * np.tanh(2.5 * depth / max_depth)
        angle = (angle_start + angle_end) / 2
        x, y = radius * np.cos(angle), radius * np.sin(angle)
        
        node_id = labels[node.id] if node.is_leaf() else f'node_{node.id}'
        positions[node_id] = (x, y, radius, angle, node.is_leaf())
        
        if not node.is_leaf():
            left, right = node.get_left(), node.get_right()
            total = left.get_count() + right.get_count()
            split = angle_start + (angle_end - angle_start) * left.get_count() / total
            traverse(left, angle_start, split, depth+1)
            traverse(right, split, angle_end, depth+1)
    
    traverse(tree_root, 0, 2*np.pi)
    return positions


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

# All linkage methods
LINKAGE_METHODS = {
    'single': 'Single (min)',
    'complete': 'Complete (max)',
    'average': 'Average (UPGMA)',
    'weighted': 'Weighted (WPGMA)',
    'centroid': 'Centroid (UPGMC)',
    'median': 'Median (WPGMC)',
    'ward': 'Ward (variance)'
}


def download_data():
    print("[1] Downloading S&P 500 weekly data...")
    data = yf.download(SP500_TICKERS, period='2y', interval='1wk', auto_adjust=True, progress=False)
    prices = data['Close'] if 'Close' in data.columns.get_level_values(0) else data
    prices = prices.dropna(axis=1, thresh=int(len(prices) * 0.8)).dropna()
    returns = np.log(prices / prices.shift(1)).dropna()
    print(f"    {len(returns.columns)} tickers, {len(returns)} weeks")
    return returns


def compute_embedding(returns, method='ward'):
    """Compute embedding and validation metrics for a given linkage method."""
    
    labels = list(returns.columns)
    n = len(labels)
    
    # Correlation -> Distance
    corr = returns.corr().clip(-1, 1)
    D_corr = np.sqrt((1 - corr.values) / 2)
    np.fill_diagonal(D_corr, 0)
    
    # Hierarchical clustering
    condensed = squareform(D_corr)
    
    try:
        Z = linkage(condensed, method=method)
        tree_root, _ = to_tree(Z, rd=True)
    except Exception as e:
        print(f"    Warning: {method} failed - {e}")
        return None
    
    # Embed into Poincare disk
    positions = tree_embed(tree_root, labels)
    
    # Get coordinates
    coords = np.array([complex(positions[labels[i]][0], positions[labels[i]][1]) for i in range(n)])
    
    # Compute hyperbolic distances
    D_H = np.zeros((n, n))
    for i in range(n):
        for j in range(i+1, n):
            d = poincare_distance(coords[i], coords[j])
            D_H[i, j] = d
            D_H[j, i] = d
    
    # Validation
    mask = np.triu(np.ones((n, n), dtype=bool), k=1)
    spearman_r, spearman_p = spearmanr(D_H[mask], D_corr[mask])
    pearson_r, pearson_p = pearsonr(D_H[mask], D_corr[mask])
    
    return {
        'method': method,
        'coords': coords,
        'positions': positions,
        'D_H': D_H,
        'D_corr': D_corr,
        'corr': corr,
        'Z': Z,
        'labels': labels,
        'spearman': spearman_r,
        'spearman_p': spearman_p,
        'pearson': pearson_r,
        'pearson_p': pearson_p,
        'tree_depth': tree_root.dist
    }


def create_comparison_figure(all_results, returns):
    """Create comprehensive comparison of all linkage methods."""
    
    # Sort by Spearman r
    sorted_results = sorted(all_results, key=lambda x: x['spearman'], reverse=True)
    
    n_methods = len(sorted_results)
    
    fig = plt.figure(figsize=(28, 24), facecolor='#080810')
    
    # Layout: 
    # Row 1-2: Poincare disks (7 methods in 2 rows)
    # Row 3: Bar chart comparison + scatter for best method
    # Row 4: All dendrograms
    
    gs = GridSpec(4, 4, figure=fig, height_ratios=[1, 1, 0.8, 0.7], 
                  hspace=0.3, wspace=0.25)
    
    # Color scale for performance
    spearman_values = [r['spearman'] for r in sorted_results]
    min_s, max_s = min(spearman_values), max(spearman_values)
    
    def get_color(spearman):
        """Color from red (low) to green (high)."""
        if max_s == min_s:
            norm = 0.5
        else:
            norm = (spearman - min_s) / (max_s - min_s)
        r = int(255 * (1 - norm))
        g = int(255 * norm)
        return f'#{r:02x}{g:02x}88'
    
    # ═══════════════════════════════════════════════════════════════════════════
    # ROWS 1-2: POINCARE DISKS
    # ═══════════════════════════════════════════════════════════════════════════
    
    n = len(sorted_results[0]['labels'])
    
    for idx, results in enumerate(sorted_results):
        row = idx // 4
        col = idx % 4
        
        ax = fig.add_subplot(gs[row, col], facecolor='#080810')
        ax.set_aspect('equal')
        
        # Boundary
        boundary = Circle((0, 0), 1, fill=False, color='#4a6fa5', linewidth=2)
        ax.add_patch(boundary)
        
        # Horocycles
        for r in [0.5, 0.75]:
            ax.add_patch(Circle((0, 0), r, fill=False, color='#1e3050', linewidth=0.3, alpha=0.3))
        
        coords = results['coords']
        labels = results['labels']
        corr = results['corr']
        
        # High-correlation geodesics
        for i in range(n):
            for j in range(i+1, n):
                rho = corr.iloc[i, j]
                if rho > 0.8:
                    geo = poincare_geodesic(coords[i], coords[j])
                    ax.plot(geo[:, 0], geo[:, 1], color='#ff4757', linewidth=1, alpha=0.4)
        
        # Nodes
        for i, label in enumerate(labels):
            z = coords[i]
            color = SECTOR_COLORS.get(SECTOR_MAP.get(label, 'Tech'), '#ffffff')
            ax.scatter(z.real, z.imag, s=50, c=color, edgecolors='white', linewidth=0.5, zorder=5)
        
        ax.set_xlim(-1.15, 1.15)
        ax.set_ylim(-1.15, 1.15)
        ax.axis('off')
        
        # Title with color based on performance
        title_color = get_color(results['spearman'])
        method_name = LINKAGE_METHODS[results['method']]
        ax.set_title(f'{method_name}\nr = {results["spearman"]:.4f}', 
                     fontsize=12, color=title_color, fontweight='bold', pad=5)
        
        # Rank badge
        rank = idx + 1
        badge_color = '#ffd700' if rank == 1 else '#c0c0c0' if rank == 2 else '#cd7f32' if rank == 3 else '#4a6fa5'
        ax.text(-1.0, 1.0, f'#{rank}', fontsize=14, color=badge_color, fontweight='bold',
                bbox=dict(boxstyle='circle', facecolor='#1a1a2e', edgecolor=badge_color, linewidth=2))
    
    # ═══════════════════════════════════════════════════════════════════════════
    # ROW 3: BAR CHART + BEST METHOD SCATTER
    # ═══════════════════════════════════════════════════════════════════════════
    
    # Bar chart
    ax_bar = fig.add_subplot(gs[2, 0:2], facecolor='#080810')
    
    methods = [LINKAGE_METHODS[r['method']] for r in sorted_results]
    spearman_vals = [r['spearman'] for r in sorted_results]
    pearson_vals = [r['pearson'] for r in sorted_results]
    
    x = np.arange(len(methods))
    width = 0.35
    
    bars1 = ax_bar.bar(x - width/2, spearman_vals, width, label='Spearman r', 
                       color=[get_color(s) for s in spearman_vals], edgecolor='white', linewidth=1)
    bars2 = ax_bar.bar(x + width/2, pearson_vals, width, label='Pearson r',
                       color='#4a90d9', alpha=0.7, edgecolor='white', linewidth=1)
    
    ax_bar.set_ylabel('Correlation with d_corr', fontsize=12, color='white')
    ax_bar.set_title('METRIC PRESERVATION BY LINKAGE METHOD\n(Higher = Better)', 
                     fontsize=14, color='white', fontweight='bold')
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels([m.split()[0] for m in methods], rotation=45, ha='right', fontsize=10)
    ax_bar.tick_params(colors='white')
    ax_bar.legend(loc='upper right', facecolor='#1a1a2e', edgecolor='#4a6fa5', labelcolor='white')
    ax_bar.spines['bottom'].set_color('#4a6fa5')
    ax_bar.spines['left'].set_color('#4a6fa5')
    ax_bar.spines['top'].set_visible(False)
    ax_bar.spines['right'].set_visible(False)
    ax_bar.grid(True, axis='y', alpha=0.2, color='#4a6fa5')
    
    # Add value labels
    for bar, val in zip(bars1, spearman_vals):
        ax_bar.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                    f'{val:.3f}', ha='center', va='bottom', fontsize=8, color='white')
    
    # Scatter plot for best method
    ax_scatter = fig.add_subplot(gs[2, 2:4], facecolor='#080810')
    
    best = sorted_results[0]
    mask = np.triu(np.ones((n, n), dtype=bool), k=1)
    d_corr_flat = best['D_corr'][mask]
    d_H_flat = best['D_H'][mask]
    rho_flat = best['corr'].values[mask]
    
    scatter = ax_scatter.scatter(d_corr_flat, d_H_flat, c=rho_flat, cmap='coolwarm_r',
                                  s=15, alpha=0.6, edgecolors='none')
    
    # Fit line
    z = np.polyfit(d_corr_flat, d_H_flat, 1)
    p = np.poly1d(z)
    x_fit = np.linspace(d_corr_flat.min(), d_corr_flat.max(), 100)
    ax_scatter.plot(x_fit, p(x_fit), 'w--', linewidth=2, alpha=0.7)
    
    ax_scatter.set_xlabel(r'Correlation Distance: $\sqrt{(1-\rho)/2}$', fontsize=11, color='white')
    ax_scatter.set_ylabel(r'Hyperbolic Distance: $d_H$', fontsize=11, color='white')
    ax_scatter.set_title(f'BEST METHOD: {LINKAGE_METHODS[best["method"]]}\n'
                         f'Spearman r = {best["spearman"]:.4f}',
                         fontsize=14, color='#00ff88', fontweight='bold')
    
    cbar = plt.colorbar(scatter, ax=ax_scatter, shrink=0.8)
    cbar.set_label(r'$\rho_{ij}$', color='white')
    cbar.ax.yaxis.set_tick_params(color='white')
    plt.setp(plt.getp(cbar.ax.axes, 'yticklabels'), color='white')
    
    ax_scatter.tick_params(colors='white')
    ax_scatter.spines['bottom'].set_color('#4a6fa5')
    ax_scatter.spines['left'].set_color('#4a6fa5')
    ax_scatter.spines['top'].set_visible(False)
    ax_scatter.spines['right'].set_visible(False)
    ax_scatter.grid(True, alpha=0.2, color='#4a6fa5')
    
    # ═══════════════════════════════════════════════════════════════════════════
    # ROW 4: SUMMARY TABLE
    # ═══════════════════════════════════════════════════════════════════════════
    
    ax_table = fig.add_subplot(gs[3, :], facecolor='#080810')
    ax_table.axis('off')
    
    # Create table data
    table_data = []
    for idx, r in enumerate(sorted_results):
        rank = idx + 1
        method = LINKAGE_METHODS[r['method']]
        spearman = f"{r['spearman']:.4f}"
        pearson = f"{r['pearson']:.4f}"
        status = 'WEAK' if r['spearman'] < 0.5 else 'MODERATE' if r['spearman'] < 0.8 else 'STRONG'
        table_data.append([f"#{rank}", method, spearman, pearson, status])
    
    table = ax_table.table(
        cellText=table_data,
        colLabels=['Rank', 'Linkage Method', 'Spearman r', 'Pearson r', 'Status'],
        loc='center',
        cellLoc='center',
        colWidths=[0.08, 0.25, 0.15, 0.15, 0.12]
    )
    
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1.2, 1.8)
    
    # Style table
    for i in range(len(sorted_results) + 1):
        for j in range(5):
            cell = table[(i, j)]
            cell.set_facecolor('#1a1a2e')
            cell.set_edgecolor('#4a6fa5')
            if i == 0:  # Header
                cell.set_text_props(color='white', fontweight='bold')
                cell.set_facecolor('#2a3a5a')
            else:
                cell.set_text_props(color='white')
                # Color rank column
                if j == 0:
                    rank = i
                    if rank == 1:
                        cell.set_text_props(color='#ffd700', fontweight='bold')
                    elif rank == 2:
                        cell.set_text_props(color='#c0c0c0', fontweight='bold')
                    elif rank == 3:
                        cell.set_text_props(color='#cd7f32', fontweight='bold')
    
    ax_table.set_title('COMPLETE RANKING TABLE', fontsize=14, color='white', fontweight='bold', pad=20)
    
    # Main title
    fig.suptitle('S&P 500 HYPERBOLIC EMBEDDING: ALL LINKAGE METHODS COMPARED\n'
                 'Which ultrametric best preserves the correlation metric?',
                 fontsize=20, color='white', fontweight='bold', y=0.98)
    
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    return fig, sorted_results


def main():
    print("=" * 70)
    print("  S&P 500 HYPERBOLIC EMBEDDING: ALL LINKAGE METHODS")
    print("=" * 70)
    
    # Download data
    returns = download_data()
    
    # Compute all embeddings
    print("\n[2] Computing embeddings for all linkage methods...")
    all_results = []
    
    for method in LINKAGE_METHODS.keys():
        print(f"    {method}...", end=" ")
        result = compute_embedding(returns, method=method)
        if result is not None:
            all_results.append(result)
            print(f"Spearman r = {result['spearman']:.4f}")
        else:
            print("FAILED")
    
    # Create comparison figure
    print("\n[3] Creating comparison figure...")
    fig, sorted_results = create_comparison_figure(all_results, returns)
    
    # Save
    output_path = r'C:\Users\Admin\Downloads\sp500_all_linkages.png'
    fig.savefig(output_path, dpi=200, bbox_inches='tight', facecolor='#080810')
    print(f"\n[OK] Saved: {output_path}")
    
    # Print summary
    print("\n" + "=" * 70)
    print("  FINAL RANKING")
    print("=" * 70)
    print(f"\n{'Rank':<6} {'Method':<20} {'Spearman r':<12} {'Pearson r':<12} {'Status':<10}")
    print("-" * 60)
    for idx, r in enumerate(sorted_results):
        rank = idx + 1
        method = r['method']
        spearman = r['spearman']
        pearson = r['pearson']
        status = 'WEAK' if spearman < 0.5 else 'MODERATE' if spearman < 0.8 else 'STRONG'
        print(f"#{rank:<5} {method:<20} {spearman:<12.4f} {pearson:<12.4f} {status:<10}")
    
    print("\n" + "=" * 70)
    best = sorted_results[0]
    worst = sorted_results[-1]
    print(f"\n  WINNER: {best['method'].upper()} (r = {best['spearman']:.4f})")
    print(f"  WORST:  {worst['method']} (r = {worst['spearman']:.4f})")
    print(f"  Improvement: {(best['spearman'] - worst['spearman']) / abs(worst['spearman']) * 100:+.1f}%")
    
    plt.show()


if __name__ == '__main__':
    main()
