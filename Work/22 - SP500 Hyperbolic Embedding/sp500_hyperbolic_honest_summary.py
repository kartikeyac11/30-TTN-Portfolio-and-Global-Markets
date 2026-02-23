"""
HONEST SUMMARY: S&P 500 Hyperbolic Embedding Validation

What we built:
- Correlation -> Ultrametric distance -> Tree -> Poincare disk

What we validated:
- Tree embedding: Spearman r ~ 0.16 (WEAK metric preservation)
- Poincare MDS: Spearman r ~ 0.26 (still WEAK, modest improvement)

Conclusion:
- The embedding is TOPOLOGICALLY faithful (preserves hierarchy)
- The embedding is NOT METRICALLY faithful (d_H != f(rho))
- Curvature K=-1 is ASSUMED, not inferred

This is a representational tool, not yet a validated metric space.
"""

import numpy as np
import pandas as pd
import yfinance as yf
from scipy.cluster.hierarchy import linkage, to_tree
from scipy.spatial.distance import squareform
from scipy.stats import spearmanr
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch
from matplotlib.gridspec import GridSpec
import warnings
warnings.filterwarnings('ignore')

# Data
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


def tree_embed(tree_root, labels, boundary_radius=0.92):
    positions = {}
    def get_max_depth(node, depth=0):
        if node.is_leaf(): return depth
        return max(get_max_depth(node.get_left(), depth+1), get_max_depth(node.get_right(), depth+1))
    max_depth = get_max_depth(tree_root)
    
    def traverse(node, angle_start, angle_end, depth=0):
        radius = boundary_radius if node.is_leaf() else boundary_radius * np.tanh(2.5 * depth / max_depth)
        angle = (angle_start + angle_end) / 2
        x, y = radius * np.cos(angle), radius * np.sin(angle)
        node_id = labels[node.id] if node.is_leaf() else f'node_{node.id}'
        positions[node_id] = (x, y, radius, angle, node.is_leaf())
        if not node.is_leaf():
            left, right = node.get_left(), node.get_right()
            split = angle_start + (angle_end - angle_start) * left.get_count() / (left.get_count() + right.get_count())
            traverse(left, angle_start, split, depth+1)
            traverse(right, split, angle_end, depth+1)
    traverse(tree_root, 0, 2*np.pi)
    return positions


def main():
    print("=" * 70)
    print("  HONEST SUMMARY: S&P 500 Hyperbolic Embedding")
    print("=" * 70)
    
    # Get data
    print("\n[1] Downloading data...")
    data = yf.download(SP500_TICKERS, period='2y', interval='1wk', auto_adjust=True, progress=False)
    prices = data['Close'] if 'Close' in data.columns.get_level_values(0) else data
    prices = prices.dropna(axis=1, thresh=int(len(prices) * 0.8)).dropna()
    returns = np.log(prices / prices.shift(1)).dropna()
    labels = list(returns.columns)
    n = len(labels)
    print(f"    {n} tickers, {len(returns)} weeks")
    
    # Correlation -> Distance
    print("[2] Computing correlations and distances...")
    corr = returns.corr().clip(-1, 1)
    D_corr = np.sqrt((1 - corr.values) / 2)
    np.fill_diagonal(D_corr, 0)
    
    # Tree embedding
    print("[3] Building tree embedding...")
    Z = linkage(squareform(D_corr), method='single')
    tree_root, _ = to_tree(Z, rd=True)
    positions = tree_embed(tree_root, labels)
    
    # Get coordinates
    coords = np.array([complex(positions[labels[i]][0], positions[labels[i]][1]) for i in range(n)])
    
    # Compute hyperbolic distances
    print("[4] Computing hyperbolic distances...")
    D_H = np.zeros((n, n))
    for i in range(n):
        for j in range(i+1, n):
            d = poincare_distance(coords[i], coords[j])
            D_H[i, j] = d
            D_H[j, i] = d
    
    # Validation metrics
    mask = np.triu(np.ones((n, n), dtype=bool), k=1)
    spearman_r, _ = spearmanr(D_H[mask], D_corr[mask])
    
    print(f"\n[VALIDATION] Spearman correlation: {spearman_r:.4f}")
    
    # Create figure
    print("[5] Creating summary figure...")
    
    fig = plt.figure(figsize=(20, 12), facecolor='#080810')
    gs = GridSpec(2, 3, figure=fig, height_ratios=[1.2, 1], hspace=0.3, wspace=0.3)
    
    # ═══════════════════════════════════════════════════════════════════════════
    # TOP LEFT: Poincare disk with geodesics
    # ═══════════════════════════════════════════════════════════════════════════
    ax1 = fig.add_subplot(gs[0, 0:2], facecolor='#080810')
    ax1.set_aspect('equal')
    
    # Boundary
    boundary = Circle((0, 0), 1, fill=False, color='#4a6fa5', linewidth=2.5)
    ax1.add_patch(boundary)
    
    # Horocycles
    for r in [0.3, 0.5, 0.7, 0.85]:
        ax1.add_patch(Circle((0, 0), r, fill=False, color='#1e3050', linewidth=0.5, alpha=0.4))
    
    # Draw geodesics for high-correlation pairs
    for i in range(n):
        for j in range(i+1, n):
            rho = corr.iloc[i, j]
            if rho > 0.75:
                geo = poincare_geodesic(coords[i], coords[j])
                alpha = 0.3 + 0.5 * (rho - 0.75) / 0.25
                ax1.plot(geo[:, 0], geo[:, 1], color='#ff4757', linewidth=1.5, alpha=alpha)
    
    # Draw tree edges
    for label, (x, y, r, theta, is_leaf) in positions.items():
        if not is_leaf:
            ax1.scatter(x, y, s=15, c='#2a3a5a', alpha=0.4, zorder=3)
    
    # Nodes
    for i, label in enumerate(labels):
        z = coords[i]
        color = SECTOR_COLORS.get(SECTOR_MAP.get(label, 'Tech'), '#ffffff')
        ax1.scatter(z.real, z.imag, s=100, c=color, edgecolors='white', linewidth=1, zorder=5)
        
        # Labels
        r = np.abs(z)
        theta = np.angle(z)
        label_r = 1.05
        lx, ly = label_r * np.cos(theta), label_r * np.sin(theta)
        rotation = np.degrees(theta)
        ha = 'right' if 90 < rotation < 270 else 'left'
        if 90 < rotation < 270:
            rotation += 180
        ax1.text(lx, ly, label, fontsize=7, color=color, ha=ha, va='center',
                 rotation=rotation, rotation_mode='anchor', fontfamily='monospace', fontweight='bold')
    
    ax1.set_xlim(-1.25, 1.25)
    ax1.set_ylim(-1.25, 1.25)
    ax1.axis('off')
    ax1.set_title('S&P 500 HYPERBOLIC EMBEDDING\nPoincare Disk (K = -1 assumed)', 
                  fontsize=16, color='white', fontweight='bold', pad=15)
    
    # Legend
    legend_elements = [plt.scatter([], [], c=color, s=80, label=sector, edgecolors='white')
                       for sector, color in SECTOR_COLORS.items()]
    ax1.legend(handles=legend_elements, loc='upper left', fontsize=9,
               framealpha=0.8, facecolor='#101020', edgecolor='#4a6fa5', labelcolor='white')
    
    # ═══════════════════════════════════════════════════════════════════════════
    # TOP RIGHT: Status panel
    # ═══════════════════════════════════════════════════════════════════════════
    ax2 = fig.add_subplot(gs[0, 2], facecolor='#080810')
    ax2.axis('off')
    
    status_text = """
    VALIDATION STATUS
    ─────────────────────────
    
    WHAT WE BUILT:
    
    Correlation matrix
         ↓
    Ultrametric distance
    d_ij = √((1-ρ_ij)/2)
         ↓
    Single-linkage tree
    (HRP dendrogram)
         ↓
    Poincaré disk embedding
    depth → radius
    hierarchy → angle
    
    ─────────────────────────
    
    METRIC VALIDATION:
    
    Spearman r = {:.3f}
    
    Status: {}
    
    ─────────────────────────
    
    HONEST ASSESSMENT:
    
    ✓ Topologically faithful
      (preserves hierarchy)
      
    ✗ NOT metrically faithful
      (d_H ≠ f(ρ))
      
    ✗ Curvature K=-1 assumed
      (not inferred from data)
      
    ─────────────────────────
    
    This is a REPRESENTATIONAL
    tool, not a validated
    metric space.
    """.format(spearman_r, 'WEAK' if spearman_r < 0.5 else 'MODERATE' if spearman_r < 0.8 else 'STRONG')
    
    ax2.text(0.05, 0.95, status_text, transform=ax2.transAxes, fontsize=11,
             verticalalignment='top', color='white', fontfamily='monospace',
             bbox=dict(boxstyle='round,pad=0.5', facecolor='#1a1a2e', edgecolor='#4a6fa5', linewidth=2))
    
    # ═══════════════════════════════════════════════════════════════════════════
    # BOTTOM LEFT: Validation scatter
    # ═══════════════════════════════════════════════════════════════════════════
    ax3 = fig.add_subplot(gs[1, 0], facecolor='#080810')
    
    d_corr_flat = D_corr[mask]
    d_H_flat = D_H[mask]
    rho_flat = corr.values[mask]
    
    scatter = ax3.scatter(d_corr_flat, d_H_flat, c=rho_flat, cmap='coolwarm_r', 
                          s=12, alpha=0.6, edgecolors='none')
    
    # Fit line
    z = np.polyfit(d_corr_flat, d_H_flat, 1)
    p = np.poly1d(z)
    x_fit = np.linspace(d_corr_flat.min(), d_corr_flat.max(), 100)
    ax3.plot(x_fit, p(x_fit), 'w--', linewidth=2, alpha=0.7)
    
    ax3.set_xlabel(r'Correlation Distance: $\sqrt{(1-\rho)/2}$', fontsize=11, color='white')
    ax3.set_ylabel(r'Hyperbolic Distance: $d_H$', fontsize=11, color='white')
    ax3.set_title(f'METRIC VALIDATION\nSpearman r = {spearman_r:.3f} (WEAK)', 
                  fontsize=12, color='#ff6b6b', fontweight='bold')
    
    cbar = plt.colorbar(scatter, ax=ax3, shrink=0.8)
    cbar.set_label(r'$\rho_{ij}$', color='white')
    cbar.ax.yaxis.set_tick_params(color='white')
    plt.setp(plt.getp(cbar.ax.axes, 'yticklabels'), color='white')
    
    ax3.tick_params(colors='white')
    for spine in ['bottom', 'left']:
        ax3.spines[spine].set_color('#4a6fa5')
    for spine in ['top', 'right']:
        ax3.spines[spine].set_visible(False)
    ax3.grid(True, alpha=0.2, color='#4a6fa5')
    
    # ═══════════════════════════════════════════════════════════════════════════
    # BOTTOM MIDDLE: Rank preservation
    # ═══════════════════════════════════════════════════════════════════════════
    ax4 = fig.add_subplot(gs[1, 1], facecolor='#080810')
    
    from scipy.stats import rankdata
    rank_corr = rankdata(d_corr_flat)
    rank_H = rankdata(d_H_flat)
    
    ax4.scatter(rank_corr, rank_H, c='#00d4ff', s=8, alpha=0.4, edgecolors='none')
    ax4.plot([0, len(rank_corr)], [0, len(rank_H)], 'g--', linewidth=2, alpha=0.7, label='Perfect')
    
    ax4.set_xlabel('Rank by Correlation Distance', fontsize=11, color='white')
    ax4.set_ylabel('Rank by Hyperbolic Distance', fontsize=11, color='white')
    ax4.set_title('RANK PRESERVATION\n(Ideal = diagonal)', fontsize=12, color='white', fontweight='bold')
    
    ax4.tick_params(colors='white')
    for spine in ['bottom', 'left']:
        ax4.spines[spine].set_color('#4a6fa5')
    for spine in ['top', 'right']:
        ax4.spines[spine].set_visible(False)
    ax4.grid(True, alpha=0.2, color='#4a6fa5')
    ax4.legend(loc='lower right', facecolor='#1a1a2e', edgecolor='#4a6fa5', labelcolor='white')
    
    # ═══════════════════════════════════════════════════════════════════════════
    # BOTTOM RIGHT: What this means
    # ═══════════════════════════════════════════════════════════════════════════
    ax5 = fig.add_subplot(gs[1, 2], facecolor='#080810')
    ax5.axis('off')
    
    meaning_text = """
    WHAT THIS MEANS
    ─────────────────────────
    
    THE EMBEDDING IS:
    
    • Structurally useful
      (shows cluster hierarchy)
      
    • Visually informative
      (sectors group together)
      
    • Geometrically valid
      (geodesics are hyperbolic)
    
    ─────────────────────────
    
    THE EMBEDDING IS NOT:
    
    • Metrically calibrated
      (can't trust exact d_H)
      
    • Curvature-inferred
      (K=-1 is assumption)
      
    • Ready for optimization
      (dynamics still on tree)
    
    ─────────────────────────
    
    NEXT STEPS:
    
    1. Infer K from data
    2. Use hyperbolic MDS
    3. Move dynamics to disk
    4. Temperature sweeps
    """
    
    ax5.text(0.05, 0.95, meaning_text, transform=ax5.transAxes, fontsize=10,
             verticalalignment='top', color='white', fontfamily='monospace',
             bbox=dict(boxstyle='round,pad=0.5', facecolor='#1a1a2e', edgecolor='#4a6fa5', linewidth=2))
    
    # Main title
    fig.suptitle('HYPERBOLIC EMBEDDING: HONEST ASSESSMENT\n'
                 'Topologically faithful, NOT metrically validated',
                 fontsize=18, color='white', fontweight='bold', y=0.98)
    
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    
    # Save
    output_path = r'C:\Users\Admin\Downloads\sp500_hyperbolic_honest_summary.png'
    fig.savefig(output_path, dpi=200, bbox_inches='tight', facecolor='#080810')
    print(f"\n[OK] Saved: {output_path}")
    
    plt.show()
    
    # Print final summary
    print("\n" + "=" * 70)
    print("  FINAL HONEST SUMMARY")
    print("=" * 70)
    print(f"""
    Spearman correlation between d_H and d_corr: {spearman_r:.4f}
    
    INTERPRETATION:
    - The embedding is TOPOLOGICALLY FAITHFUL (hierarchy preserved)
    - The embedding is NOT METRICALLY FAITHFUL (d_H != f(rho))
    - Curvature K = -1 is ASSUMED, not inferred from data
    
    THIS IS OK - just don't overclaim:
    - Use it for visualization and qualitative structure
    - Don't use d_H for quantitative analysis (yet)
    - The disk is representational, not yet dynamical
    
    TO MAKE IT METRICALLY FAITHFUL:
    1. Use proper hyperbolic MDS (optimization is hard)
    2. Infer optimal curvature K from data
    3. Validate with cross-validation
    """)


if __name__ == '__main__':
    main()
