"""
S&P 500 Hyperbolic Embedding with WARD LINKAGE

Comparing Ward vs Single-Linkage:
- Both produce ultrametric trees
- Ward minimizes within-cluster variance
- Single-linkage uses minimum pairwise distance

Let's see if Ward gives better metric preservation!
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
    dx, dy = x2 - x1, y2 - y1
    px, py = -dy, dx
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


# ═══════════════════════════════════════════════════════════════════════════════
# TREE EMBEDDING
# ═══════════════════════════════════════════════════════════════════════════════

def tree_embed(tree_root, labels, boundary_radius=0.92):
    """Embed tree into Poincare disk: depth -> radius, hierarchy -> angle."""
    positions = {}
    edges = []
    
    def get_max_depth(node, depth=0):
        if node.is_leaf(): return depth
        return max(get_max_depth(node.get_left(), depth+1), 
                   get_max_depth(node.get_right(), depth+1))
    max_depth = get_max_depth(tree_root)
    
    def traverse(node, angle_start, angle_end, depth=0, parent_pos=None):
        radius = boundary_radius if node.is_leaf() else boundary_radius * np.tanh(2.5 * depth / max(max_depth, 1))
        angle = (angle_start + angle_end) / 2
        x, y = radius * np.cos(angle), radius * np.sin(angle)
        
        node_id = labels[node.id] if node.is_leaf() else f'node_{node.id}'
        positions[node_id] = (x, y, radius, angle, node.is_leaf())
        
        if parent_pos is not None:
            edges.append((parent_pos, complex(x, y)))
        
        if not node.is_leaf():
            left, right = node.get_left(), node.get_right()
            split = angle_start + (angle_end - angle_start) * left.get_count() / (left.get_count() + right.get_count())
            traverse(left, angle_start, split, depth+1, complex(x, y))
            traverse(right, split, angle_end, depth+1, complex(x, y))
    
    traverse(tree_root, 0, 2*np.pi)
    return positions, edges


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


def compute_embedding_and_validate(returns, method='ward'):
    """Compute embedding and validation metrics for a given linkage method."""
    
    labels = list(returns.columns)
    n = len(labels)
    
    # Correlation -> Distance
    corr = returns.corr().clip(-1, 1)
    D_corr = np.sqrt((1 - corr.values) / 2)
    np.fill_diagonal(D_corr, 0)
    
    # Hierarchical clustering
    condensed = squareform(D_corr)
    Z = linkage(condensed, method=method)
    tree_root, _ = to_tree(Z, rd=True)
    
    # Embed into Poincare disk
    positions, edges = tree_embed(tree_root, labels)
    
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
    spearman_r, _ = spearmanr(D_H[mask], D_corr[mask])
    pearson_r, _ = pearsonr(D_H[mask], D_corr[mask])
    
    return {
        'coords': coords,
        'positions': positions,
        'edges': edges,
        'D_H': D_H,
        'D_corr': D_corr,
        'corr': corr,
        'Z': Z,
        'labels': labels,
        'spearman': spearman_r,
        'pearson': pearson_r,
        'tree_depth': tree_root.dist
    }


def create_comparison_figure(results_ward, results_single):
    """Create side-by-side comparison of Ward vs Single-linkage."""
    
    fig = plt.figure(figsize=(24, 20), facecolor='#080810')
    gs = GridSpec(3, 2, figure=fig, height_ratios=[1.2, 0.8, 0.8], hspace=0.25, wspace=0.2)
    
    n = len(results_ward['labels'])
    mask = np.triu(np.ones((n, n), dtype=bool), k=1)
    
    # ═══════════════════════════════════════════════════════════════════════════
    # ROW 1: Poincare Disk Embeddings
    # ═══════════════════════════════════════════════════════════════════════════
    
    for col, (results, method_name) in enumerate([(results_single, 'SINGLE-LINKAGE'), 
                                                    (results_ward, 'WARD LINKAGE')]):
        ax = fig.add_subplot(gs[0, col], facecolor='#080810')
        ax.set_aspect('equal')
        
        # Boundary
        boundary = Circle((0, 0), 1, fill=False, color='#4a6fa5', linewidth=2.5)
        ax.add_patch(boundary)
        
        # Horocycles
        for r in [0.3, 0.5, 0.7, 0.85]:
            ax.add_patch(Circle((0, 0), r, fill=False, color='#1e3050', linewidth=0.5, alpha=0.4))
        
        # Tree edges as geodesics
        for p1, p2 in results['edges']:
            geo = poincare_geodesic(p1, p2)
            ax.plot(geo[:, 0], geo[:, 1], color='#3d5a7c', linewidth=0.8, alpha=0.5)
        
        # High-correlation geodesics
        labels = results['labels']
        coords = results['coords']
        corr = results['corr']
        
        for i in range(n):
            for j in range(i+1, n):
                rho = corr.iloc[i, j]
                if rho > 0.75:
                    geo = poincare_geodesic(coords[i], coords[j])
                    alpha = 0.3 + 0.5 * (rho - 0.75) / 0.25
                    ax.plot(geo[:, 0], geo[:, 1], color='#ff4757', linewidth=1.5, alpha=alpha)
        
        # Nodes
        for i, label in enumerate(labels):
            z = coords[i]
            color = SECTOR_COLORS.get(SECTOR_MAP.get(label, 'Tech'), '#ffffff')
            ax.scatter(z.real, z.imag, s=100, c=color, edgecolors='white', linewidth=1, zorder=5)
            
            # Labels
            theta = np.angle(z)
            label_r = 1.05
            lx, ly = label_r * np.cos(theta), label_r * np.sin(theta)
            rotation = np.degrees(theta)
            ha = 'right' if 90 < rotation < 270 else 'left'
            if 90 < rotation < 270:
                rotation += 180
            ax.text(lx, ly, label, fontsize=7, color=color, ha=ha, va='center',
                    rotation=rotation, rotation_mode='anchor', fontfamily='monospace', fontweight='bold')
        
        ax.set_xlim(-1.25, 1.25)
        ax.set_ylim(-1.25, 1.25)
        ax.axis('off')
        
        # Color based on performance
        title_color = '#00ff88' if results['spearman'] > 0.3 else '#ff6b6b'
        ax.set_title(f'{method_name}\nSpearman r = {results["spearman"]:.4f}', 
                     fontsize=16, color=title_color, fontweight='bold', pad=15)
    
    # Legend on first panel only
    legend_elements = [plt.scatter([], [], c=color, s=80, label=sector, edgecolors='white')
                       for sector, color in SECTOR_COLORS.items()]
    fig.axes[0].legend(handles=legend_elements, loc='upper left', fontsize=9,
                       framealpha=0.8, facecolor='#101020', edgecolor='#4a6fa5', labelcolor='white')
    
    # ═══════════════════════════════════════════════════════════════════════════
    # ROW 2: Validation Scatter Plots
    # ═══════════════════════════════════════════════════════════════════════════
    
    for col, (results, method_name) in enumerate([(results_single, 'Single-Linkage'), 
                                                    (results_ward, 'Ward')]):
        ax = fig.add_subplot(gs[1, col], facecolor='#080810')
        
        d_corr_flat = results['D_corr'][mask]
        d_H_flat = results['D_H'][mask]
        rho_flat = results['corr'].values[mask]
        
        scatter = ax.scatter(d_corr_flat, d_H_flat, c=rho_flat, cmap='coolwarm_r',
                             s=12, alpha=0.6, edgecolors='none')
        
        # Fit line
        z = np.polyfit(d_corr_flat, d_H_flat, 1)
        p = np.poly1d(z)
        x_fit = np.linspace(d_corr_flat.min(), d_corr_flat.max(), 100)
        ax.plot(x_fit, p(x_fit), 'w--', linewidth=2, alpha=0.7)
        
        ax.set_xlabel(r'Correlation Distance: $\sqrt{(1-\rho)/2}$', fontsize=11, color='white')
        ax.set_ylabel(r'Hyperbolic Distance: $d_H$', fontsize=11, color='white')
        
        status = 'WEAK' if results['spearman'] < 0.5 else 'MODERATE' if results['spearman'] < 0.8 else 'STRONG'
        title_color = '#00ff88' if results['spearman'] > 0.3 else '#ff6b6b'
        ax.set_title(f'{method_name}: r = {results["spearman"]:.4f} ({status})',
                     fontsize=14, color=title_color, fontweight='bold')
        
        cbar = plt.colorbar(scatter, ax=ax, shrink=0.8)
        cbar.set_label(r'$\rho_{ij}$', color='white')
        cbar.ax.yaxis.set_tick_params(color='white')
        plt.setp(plt.getp(cbar.ax.axes, 'yticklabels'), color='white')
        
        ax.tick_params(colors='white')
        for spine in ['bottom', 'left']:
            ax.spines[spine].set_color('#4a6fa5')
        for spine in ['top', 'right']:
            ax.spines[spine].set_visible(False)
        ax.grid(True, alpha=0.2, color='#4a6fa5')
    
    # ═══════════════════════════════════════════════════════════════════════════
    # ROW 3: Dendrograms
    # ═══════════════════════════════════════════════════════════════════════════
    
    for col, (results, method_name) in enumerate([(results_single, 'Single-Linkage'), 
                                                    (results_ward, 'Ward')]):
        ax = fig.add_subplot(gs[2, col], facecolor='#080810')
        
        dendrogram(results['Z'], labels=results['labels'], leaf_rotation=90, leaf_font_size=7,
                   color_threshold=0.4, above_threshold_color='#4a6a8a', ax=ax)
        
        ax.set_title(f'{method_name} Dendrogram', fontsize=14, color='white', fontweight='bold')
        ax.set_ylabel('Ultrametric Distance', color='#7090b0', fontsize=10)
        ax.tick_params(colors='white', labelsize=7)
        ax.spines['bottom'].set_color('#4a6fa5')
        ax.spines['left'].set_color('#4a6fa5')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
    
    # Main title
    fig.suptitle('WARD vs SINGLE-LINKAGE: Which Ultrametric is Better?\n'
                 r'Both produce valid ultrametric trees $\rightarrow$ Both embed into hyperbolic space',
                 fontsize=20, color='white', fontweight='bold', y=0.98)
    
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    return fig


def create_summary_table(results_ward, results_single):
    """Print comparison summary."""
    print("\n" + "=" * 70)
    print("  COMPARISON: WARD vs SINGLE-LINKAGE")
    print("=" * 70)
    print(f"""
    Metric                    Single-Linkage    Ward
    -----------------------------------------------------
    Spearman r               {results_single['spearman']:>12.4f}    {results_ward['spearman']:>8.4f}
    Pearson r                {results_single['pearson']:>12.4f}    {results_ward['pearson']:>8.4f}
    Tree depth               {results_single['tree_depth']:>12.4f}    {results_ward['tree_depth']:>8.4f}
    -----------------------------------------------------
    
    Winner: {'WARD' if results_ward['spearman'] > results_single['spearman'] else 'SINGLE-LINKAGE'}
    Improvement: {abs(results_ward['spearman'] - results_single['spearman']) / max(abs(results_single['spearman']), 0.001) * 100:+.1f}%
    """)


def main():
    print("=" * 70)
    print("  S&P 500 HYPERBOLIC EMBEDDING: WARD vs SINGLE-LINKAGE")
    print("=" * 70)
    
    # Download data
    returns = download_data()
    
    # Compute both embeddings
    print("\n[2] Computing SINGLE-LINKAGE embedding...")
    results_single = compute_embedding_and_validate(returns, method='single')
    print(f"    Spearman r = {results_single['spearman']:.4f}")
    
    print("\n[3] Computing WARD embedding...")
    results_ward = compute_embedding_and_validate(returns, method='ward')
    print(f"    Spearman r = {results_ward['spearman']:.4f}")
    
    # Create comparison figure
    print("\n[4] Creating comparison figure...")
    fig = create_comparison_figure(results_ward, results_single)
    
    # Save
    output_path = r'C:\Users\Admin\Downloads\sp500_ward_vs_single.png'
    fig.savefig(output_path, dpi=200, bbox_inches='tight', facecolor='#080810')
    print(f"\n[OK] Saved: {output_path}")
    
    # Summary
    create_summary_table(results_ward, results_single)
    
    plt.show()


if __name__ == '__main__':
    main()
