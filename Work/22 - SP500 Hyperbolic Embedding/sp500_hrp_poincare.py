"""
S&P 500 HIERARCHICAL RISK PARITY (HRP) with WARD CLUSTERING

1. Download S&P 500 weekly returns
2. Compute correlation matrix
3. Ward hierarchical clustering
4. Show: Original vs HRP-reordered correlation matrix
5. Embed the HRP tree into Poincare disk

The reordered matrix reveals the block-diagonal structure
that HRP exploits for portfolio construction.
"""

import numpy as np
import pandas as pd
import yfinance as yf
from scipy.cluster.hierarchy import linkage, to_tree, dendrogram, leaves_list
from scipy.spatial.distance import squareform
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from matplotlib.gridspec import GridSpec
from matplotlib.colors import LinearSegmentedColormap
import warnings
warnings.filterwarnings('ignore')

# ═══════════════════════════════════════════════════════════════════════════════
# POINCARE GEOMETRY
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


def tree_embed_with_edges(tree_root, labels, boundary_radius=0.92):
    """Embed tree into Poincare disk with edge information."""
    positions = {}
    edges = []
    
    def get_max_depth(node, depth=0):
        if node.is_leaf(): return depth
        return max(get_max_depth(node.get_left(), depth+1), 
                   get_max_depth(node.get_right(), depth+1))
    max_depth = max(get_max_depth(tree_root), 1)
    
    def traverse(node, angle_start, angle_end, depth=0, parent_pos=None):
        # Internal nodes: radius based on depth
        # Leaves: at boundary
        if node.is_leaf():
            radius = boundary_radius
        else:
            radius = boundary_radius * np.tanh(2.0 * depth / max_depth)
        
        angle = (angle_start + angle_end) / 2
        x, y = radius * np.cos(angle), radius * np.sin(angle)
        z = complex(x, y)
        
        node_id = labels[node.id] if node.is_leaf() else f'node_{node.id}'
        positions[node_id] = {
            'z': z,
            'x': x,
            'y': y,
            'radius': radius,
            'angle': angle,
            'is_leaf': node.is_leaf(),
            'depth': depth
        }
        
        if parent_pos is not None:
            edges.append((parent_pos, z))
        
        if not node.is_leaf():
            left, right = node.get_left(), node.get_right()
            total = left.get_count() + right.get_count()
            split = angle_start + (angle_end - angle_start) * left.get_count() / total
            traverse(left, angle_start, split, depth+1, z)
            traverse(right, split, angle_end, depth+1, z)
    
    traverse(tree_root, 0, 2*np.pi)
    return positions, edges


# ═══════════════════════════════════════════════════════════════════════════════
# DATA & SECTORS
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
# HRP FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════════

def get_quasi_diagonal(link):
    """
    Get the quasi-diagonal reordering from hierarchical clustering.
    This is the key insight of HRP: reorder so similar items are adjacent.
    """
    return list(leaves_list(link))


def get_cluster_var(cov, cluster_items):
    """Compute variance of an equal-weight portfolio of cluster items."""
    cov_slice = cov.iloc[cluster_items, cluster_items]
    n = len(cluster_items)
    w = np.ones(n) / n
    return np.dot(w, np.dot(cov_slice, w))


def get_rec_bipart(cov, sort_ix, weights):
    """
    Recursive bisection for HRP weights.
    Allocates weights inversely proportional to cluster variance.
    """
    if len(sort_ix) == 1:
        return
    
    # Split into two clusters
    mid = len(sort_ix) // 2
    left_ix = sort_ix[:mid]
    right_ix = sort_ix[mid:]
    
    # Compute cluster variances
    left_var = get_cluster_var(cov, left_ix)
    right_var = get_cluster_var(cov, right_ix)
    
    # Allocate inversely proportional to variance
    alpha = 1 - left_var / (left_var + right_var)
    
    # Update weights
    weights[left_ix] *= alpha
    weights[right_ix] *= (1 - alpha)
    
    # Recurse
    get_rec_bipart(cov, left_ix, weights)
    get_rec_bipart(cov, right_ix, weights)


def hrp_weights(cov, link):
    """Compute HRP portfolio weights."""
    sort_ix = get_quasi_diagonal(link)
    n = len(sort_ix)
    weights = pd.Series(1.0, index=cov.index)
    get_rec_bipart(cov, sort_ix, weights)
    return weights


# ═══════════════════════════════════════════════════════════════════════════════
# VISUALIZATION
# ═══════════════════════════════════════════════════════════════════════════════

def create_hrp_figure(returns, corr, cov, link, positions, edges, hrp_w, labels):
    """Create comprehensive HRP visualization."""
    
    fig = plt.figure(figsize=(24, 20), facecolor='#080810')
    gs = GridSpec(2, 3, figure=fig, height_ratios=[1, 1.2], hspace=0.25, wspace=0.2)
    
    # Get HRP ordering
    hrp_order = get_quasi_diagonal(link)
    ordered_labels = [labels[i] for i in hrp_order]
    
    # Custom colormap: blue (negative) -> white (zero) -> red (positive)
    colors_corr = ['#0066cc', '#004499', '#1a1a2e', '#1a1a2e', '#993333', '#cc3333']
    cmap_corr = LinearSegmentedColormap.from_list('corr', colors_corr)
    
    # ═══════════════════════════════════════════════════════════════════════════
    # TOP LEFT: Original Correlation Matrix
    # ═══════════════════════════════════════════════════════════════════════════
    ax1 = fig.add_subplot(gs[0, 0])
    
    im1 = ax1.imshow(corr.values, cmap='RdBu_r', vmin=-1, vmax=1, aspect='equal')
    ax1.set_title('ORIGINAL CORRELATION MATRIX\n(Alphabetical order)', 
                  fontsize=14, color='white', fontweight='bold', pad=10)
    ax1.set_xticks(range(len(labels)))
    ax1.set_yticks(range(len(labels)))
    ax1.set_xticklabels(labels, rotation=90, fontsize=6, color='white')
    ax1.set_yticklabels(labels, fontsize=6, color='white')
    
    # Add sector color bars
    for i, label in enumerate(labels):
        color = SECTOR_COLORS.get(SECTOR_MAP.get(label, 'Tech'), '#ffffff')
        ax1.add_patch(plt.Rectangle((-1.5, i-0.5), 0.8, 1, facecolor=color, edgecolor='none'))
        ax1.add_patch(plt.Rectangle((i-0.5, -1.5), 1, 0.8, facecolor=color, edgecolor='none'))
    
    ax1.set_xlim(-1.5, len(labels)-0.5)
    ax1.set_ylim(len(labels)-0.5, -1.5)
    
    cbar1 = plt.colorbar(im1, ax=ax1, shrink=0.8, pad=0.02)
    cbar1.set_label('Correlation', color='white')
    cbar1.ax.yaxis.set_tick_params(color='white')
    plt.setp(plt.getp(cbar1.ax.axes, 'yticklabels'), color='white')
    
    # ═══════════════════════════════════════════════════════════════════════════
    # TOP MIDDLE: HRP Reordered Correlation Matrix
    # ═══════════════════════════════════════════════════════════════════════════
    ax2 = fig.add_subplot(gs[0, 1])
    
    # Reorder correlation matrix
    corr_ordered = corr.iloc[hrp_order, hrp_order]
    
    im2 = ax2.imshow(corr_ordered.values, cmap='RdBu_r', vmin=-1, vmax=1, aspect='equal')
    ax2.set_title('HRP-REORDERED CORRELATION MATRIX\n(Ward clustering reveals block structure)', 
                  fontsize=14, color='#00ff88', fontweight='bold', pad=10)
    ax2.set_xticks(range(len(ordered_labels)))
    ax2.set_yticks(range(len(ordered_labels)))
    ax2.set_xticklabels(ordered_labels, rotation=90, fontsize=6, color='white')
    ax2.set_yticklabels(ordered_labels, fontsize=6, color='white')
    
    # Add sector color bars for ordered matrix
    for i, label in enumerate(ordered_labels):
        color = SECTOR_COLORS.get(SECTOR_MAP.get(label, 'Tech'), '#ffffff')
        ax2.add_patch(plt.Rectangle((-1.5, i-0.5), 0.8, 1, facecolor=color, edgecolor='none'))
        ax2.add_patch(plt.Rectangle((i-0.5, -1.5), 1, 0.8, facecolor=color, edgecolor='none'))
    
    ax2.set_xlim(-1.5, len(ordered_labels)-0.5)
    ax2.set_ylim(len(ordered_labels)-0.5, -1.5)
    
    cbar2 = plt.colorbar(im2, ax=ax2, shrink=0.8, pad=0.02)
    cbar2.set_label('Correlation', color='white')
    cbar2.ax.yaxis.set_tick_params(color='white')
    plt.setp(plt.getp(cbar2.ax.axes, 'yticklabels'), color='white')
    
    # ═══════════════════════════════════════════════════════════════════════════
    # TOP RIGHT: Dendrogram
    # ═══════════════════════════════════════════════════════════════════════════
    ax3 = fig.add_subplot(gs[0, 2], facecolor='#080810')
    
    # Color function for dendrogram
    def color_func(k):
        return '#4a90d9'
    
    dendro = dendrogram(link, labels=labels, leaf_rotation=90, leaf_font_size=7,
                        color_threshold=0, above_threshold_color='#4a90d9', ax=ax3)
    
    ax3.set_title('WARD DENDROGRAM\n(Hierarchical clustering tree)', 
                  fontsize=14, color='white', fontweight='bold', pad=10)
    ax3.set_ylabel('Distance', color='#7090b0', fontsize=10)
    ax3.tick_params(colors='white', labelsize=7)
    ax3.spines['bottom'].set_color('#4a6fa5')
    ax3.spines['left'].set_color('#4a6fa5')
    ax3.spines['top'].set_visible(False)
    ax3.spines['right'].set_visible(False)
    
    # Color leaf labels by sector
    xlbls = ax3.get_xmajorticklabels()
    for lbl in xlbls:
        ticker = lbl.get_text()
        color = SECTOR_COLORS.get(SECTOR_MAP.get(ticker, 'Tech'), '#ffffff')
        lbl.set_color(color)
    
    # ═══════════════════════════════════════════════════════════════════════════
    # BOTTOM: Poincare Disk Embedding
    # ═══════════════════════════════════════════════════════════════════════════
    ax4 = fig.add_subplot(gs[1, 0:2], facecolor='#080810')
    ax4.set_aspect('equal')
    
    # Boundary circle
    boundary = Circle((0, 0), 1, fill=False, color='#4a6fa5', linewidth=3)
    ax4.add_patch(boundary)
    
    # Inner gradient
    for r in np.linspace(0.98, 0.1, 15):
        alpha = 0.02 * (1 - r)
        inner = Circle((0, 0), r, fill=True, facecolor='#1a2a4a', alpha=alpha)
        ax4.add_patch(inner)
    
    # Horocycles
    for r in [0.3, 0.5, 0.7, 0.85]:
        ax4.add_patch(Circle((0, 0), r, fill=False, color='#1e3050', linewidth=0.5, alpha=0.4))
    
    # Draw tree edges as hyperbolic geodesics
    for p1, p2 in edges:
        geo = poincare_geodesic(p1, p2, num_points=80)
        ax4.plot(geo[:, 0], geo[:, 1], color='#3d5a7c', linewidth=1.2, alpha=0.6, zorder=2)
    
    # Draw high-correlation geodesics
    n = len(labels)
    for i in range(n):
        for j in range(i+1, n):
            if labels[i] in corr.columns and labels[j] in corr.columns:
                rho = corr.loc[labels[i], labels[j]]
                if rho > 0.75:
                    z1 = positions[labels[i]]['z']
                    z2 = positions[labels[j]]['z']
                    geo = poincare_geodesic(z1, z2, num_points=80)
                    alpha = 0.3 + 0.5 * (rho - 0.75) / 0.25
                    ax4.plot(geo[:, 0], geo[:, 1], color='#ff4757', linewidth=1.5, alpha=alpha, zorder=3)
    
    # Plot nodes
    for label in labels:
        pos = positions[label]
        z = pos['z']
        color = SECTOR_COLORS.get(SECTOR_MAP.get(label, 'Tech'), '#ffffff')
        
        # Size by HRP weight
        weight = hrp_w[label]
        size = 50 + 500 * weight  # Scale for visibility
        
        ax4.scatter(z.real, z.imag, s=size, c=color, edgecolors='white', 
                    linewidth=1, zorder=5, alpha=0.9)
        
        # Labels
        theta = pos['angle']
        label_r = 1.05
        lx, ly = label_r * np.cos(theta), label_r * np.sin(theta)
        rotation = np.degrees(theta)
        ha = 'right' if 90 < rotation < 270 else 'left'
        if 90 < rotation < 270:
            rotation += 180
        ax4.text(lx, ly, label, fontsize=8, color=color, ha=ha, va='center',
                 rotation=rotation, rotation_mode='anchor', fontfamily='monospace', fontweight='bold')
    
    # Plot internal nodes
    for node_id, pos in positions.items():
        if not pos['is_leaf']:
            ax4.scatter(pos['x'], pos['y'], s=20, c='#2a3a5a', edgecolors='#4a6a8a', 
                        linewidth=0.5, alpha=0.5, zorder=4)
    
    ax4.set_xlim(-1.25, 1.25)
    ax4.set_ylim(-1.25, 1.25)
    ax4.axis('off')
    ax4.set_title('POINCARE DISK EMBEDDING\n(Node size = HRP weight, Red arcs = high correlation pairs)', 
                  fontsize=16, color='white', fontweight='bold', pad=15)
    
    # Legend
    legend_elements = [plt.scatter([], [], c=color, s=100, label=sector, edgecolors='white')
                       for sector, color in SECTOR_COLORS.items()]
    ax4.legend(handles=legend_elements, loc='upper left', fontsize=10,
               framealpha=0.8, facecolor='#101020', edgecolor='#4a6fa5', labelcolor='white')
    
    # ═══════════════════════════════════════════════════════════════════════════
    # BOTTOM RIGHT: HRP Weights
    # ═══════════════════════════════════════════════════════════════════════════
    ax5 = fig.add_subplot(gs[1, 2], facecolor='#080810')
    
    # Sort weights
    sorted_weights = hrp_w.sort_values(ascending=True)
    colors = [SECTOR_COLORS.get(SECTOR_MAP.get(t, 'Tech'), '#ffffff') for t in sorted_weights.index]
    
    y_pos = np.arange(len(sorted_weights))
    ax5.barh(y_pos, sorted_weights.values, color=colors, edgecolor='white', linewidth=0.5)
    ax5.set_yticks(y_pos)
    ax5.set_yticklabels(sorted_weights.index, fontsize=7, color='white')
    ax5.set_xlabel('HRP Weight', fontsize=11, color='white')
    ax5.set_title('HRP PORTFOLIO WEIGHTS\n(Inverse variance allocation)', 
                  fontsize=14, color='white', fontweight='bold', pad=10)
    
    ax5.tick_params(colors='white')
    ax5.spines['bottom'].set_color('#4a6fa5')
    ax5.spines['left'].set_color('#4a6fa5')
    ax5.spines['top'].set_visible(False)
    ax5.spines['right'].set_visible(False)
    ax5.grid(True, axis='x', alpha=0.2, color='#4a6fa5')
    
    # Add equal weight line
    equal_w = 1 / len(labels)
    ax5.axvline(x=equal_w, color='#ff6b6b', linestyle='--', linewidth=2, label=f'Equal weight = {equal_w:.3f}')
    ax5.legend(loc='lower right', facecolor='#1a1a2e', edgecolor='#4a6fa5', labelcolor='white')
    
    # Main title
    fig.suptitle('HIERARCHICAL RISK PARITY (HRP) with WARD CLUSTERING\n'
                 'S&P 500 Weekly Returns -> Correlation -> Ward Tree -> Poincare Disk',
                 fontsize=20, color='white', fontweight='bold', y=0.98)
    
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    return fig


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 70)
    print("  HIERARCHICAL RISK PARITY (HRP) with WARD CLUSTERING")
    print("=" * 70)
    
    # Download data
    returns = download_data()
    labels = list(returns.columns)
    n = len(labels)
    
    # Compute correlation and covariance
    print("\n[2] Computing correlation and covariance matrices...")
    corr = returns.corr().clip(-1, 1)
    cov = returns.cov()
    
    # Correlation -> Distance
    print("[3] Computing distance matrix...")
    D = np.sqrt((1 - corr.values) / 2)
    np.fill_diagonal(D, 0)
    
    # Ward hierarchical clustering
    print("[4] Ward hierarchical clustering...")
    condensed = squareform(D)
    link = linkage(condensed, method='ward')
    tree_root, _ = to_tree(link, rd=True)
    
    # Compute HRP weights
    print("[5] Computing HRP portfolio weights...")
    hrp_w = hrp_weights(cov, link)
    
    # Embed into Poincare disk
    print("[6] Embedding tree into Poincare disk...")
    positions, edges = tree_embed_with_edges(tree_root, labels)
    
    # Create visualization
    print("[7] Creating HRP visualization...")
    fig = create_hrp_figure(returns, corr, cov, link, positions, edges, hrp_w, labels)
    
    # Save
    output_path = r'C:\Users\Admin\Downloads\sp500_hrp_poincare.png'
    fig.savefig(output_path, dpi=200, bbox_inches='tight', facecolor='#080810')
    print(f"\n[OK] Saved: {output_path}")
    
    # Print top/bottom weights
    print("\n" + "=" * 70)
    print("  HRP PORTFOLIO WEIGHTS")
    print("=" * 70)
    
    sorted_w = hrp_w.sort_values(ascending=False)
    print("\nTop 10 weights:")
    for ticker, weight in sorted_w.head(10).items():
        sector = SECTOR_MAP.get(ticker, '?')
        print(f"  {ticker:<6} ({sector:<12}): {weight:.4f}")
    
    print("\nBottom 10 weights:")
    for ticker, weight in sorted_w.tail(10).items():
        sector = SECTOR_MAP.get(ticker, '?')
        print(f"  {ticker:<6} ({sector:<12}): {weight:.4f}")
    
    print(f"\nSum of weights: {hrp_w.sum():.6f}")
    print(f"Equal weight:   {1/n:.6f}")
    
    plt.show()


if __name__ == '__main__':
    main()
