"""
POINCARE MDS EMBEDDING - Metrically Faithful Hyperbolic Embedding

The tree embedding fails metric validation because:
- All leaves at same radius
- Only angular separation encodes information
- Quantized by tree structure

Solution: Poincare MDS
- Optimize positions to minimize distortion
- Both radial AND angular positions are free
- Target: d_H(i,j) ~ d_corr(i,j)

Uses Riemannian gradient descent on the Poincare disk manifold.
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
# POINCARE DISK GEOMETRY
# ═══════════════════════════════════════════════════════════════════════════════

def poincare_distance(z1, z2):
    """
    Hyperbolic distance in Poincare disk (K = -1).
    d_H(z1, z2) = arcosh(1 + 2|z1 - z2|^2 / ((1 - |z1|^2)(1 - |z2|^2)))
    """
    delta_sq = np.abs(z1 - z2) ** 2
    denom1 = np.maximum(1 - np.abs(z1) ** 2, 1e-10)
    denom2 = np.maximum(1 - np.abs(z2) ** 2, 1e-10)
    arg = 1 + 2 * delta_sq / (denom1 * denom2)
    return np.arccosh(np.maximum(arg, 1.0))


def poincare_distance_matrix_from_coords(coords):
    """Compute pairwise hyperbolic distances from complex coordinates."""
    n = len(coords)
    D = np.zeros((n, n))
    for i in range(n):
        for j in range(i+1, n):
            d = poincare_distance(coords[i], coords[j])
            D[i, j] = d
            D[j, i] = d
    return D


def project_to_disk(z, max_radius=0.95):
    """Project point back into Poincare disk if it escapes."""
    r = np.abs(z)
    if r >= max_radius:
        return z / r * max_radius * 0.99
    return z


def poincare_grad(z, target_z, target_dist, alpha=1.0):
    """
    Riemannian gradient for MDS loss on Poincare disk.
    
    Loss: L = (d_H(z, target_z) - target_dist)^2
    
    The Riemannian gradient accounts for the hyperbolic metric:
    grad_R = (1 - |z|^2)^2 / 4 * grad_E
    """
    current_dist = poincare_distance(z, target_z)
    
    if current_dist < 1e-10:
        return 0j
    
    # Error
    error = current_dist - target_dist
    
    # Euclidean gradient of arcosh
    delta = z - target_z
    denom1 = 1 - np.abs(z) ** 2
    denom2 = 1 - np.abs(target_z) ** 2
    
    # d(arcosh(u))/dz where u = 1 + 2|z-w|^2 / ((1-|z|^2)(1-|w|^2))
    u = 1 + 2 * np.abs(delta) ** 2 / (denom1 * denom2)
    
    # du/dz
    du_dz = (2 * np.conj(delta) / (denom1 * denom2) + 
             2 * np.abs(delta) ** 2 * 2 * np.conj(z) / (denom1 ** 2 * denom2))
    
    # d(arcosh(u))/dz = du/dz / sqrt(u^2 - 1)
    grad_E = du_dz / np.sqrt(np.maximum(u ** 2 - 1, 1e-10))
    
    # Convert to Riemannian gradient
    conformal_factor = (1 - np.abs(z) ** 2) ** 2 / 4
    grad_R = conformal_factor * grad_E
    
    # Scale by error
    return alpha * 2 * error * grad_R


# ═══════════════════════════════════════════════════════════════════════════════
# POINCARE MDS OPTIMIZATION
# ═══════════════════════════════════════════════════════════════════════════════

def poincare_mds(target_distances, n_iter=500, lr=0.1, init_method='tree', 
                 tree_positions=None, labels=None, verbose=True):
    """
    Multidimensional scaling on the Poincare disk.
    
    Minimizes: sum_{i<j} (d_H(z_i, z_j) - d_target(i,j))^2
    
    Uses Riemannian SGD with retraction to stay in disk.
    """
    n = len(target_distances)
    
    # Initialize
    if init_method == 'tree' and tree_positions is not None:
        # Start from tree embedding
        coords = np.array([complex(tree_positions[labels[i]][0], 
                                   tree_positions[labels[i]][1]) 
                          for i in range(n)])
        # Perturb slightly to break symmetry
        coords += 0.01 * (np.random.randn(n) + 1j * np.random.randn(n))
    else:
        # Random initialization
        angles = np.linspace(0, 2*np.pi, n, endpoint=False)
        radii = 0.5 + 0.3 * np.random.rand(n)
        coords = radii * np.exp(1j * angles)
    
    # Ensure inside disk
    coords = np.array([project_to_disk(z) for z in coords])
    
    # Normalize target distances to reasonable range
    D_target = target_distances / target_distances.max() * 3.0  # Scale to ~[0, 3]
    
    # Optimization history
    losses = []
    spearman_history = []
    
    for iteration in range(n_iter):
        # Compute current distance matrix
        D_current = poincare_distance_matrix_from_coords(coords)
        
        # Compute loss
        mask = np.triu(np.ones((n, n), dtype=bool), k=1)
        loss = np.sum((D_current[mask] - D_target[mask]) ** 2) / mask.sum()
        losses.append(loss)
        
        # Compute Spearman correlation
        rho, _ = spearmanr(D_current[mask], D_target[mask])
        spearman_history.append(rho)
        
        if verbose and iteration % 50 == 0:
            print(f"   Iter {iteration:4d}: Loss = {loss:.4f}, Spearman = {rho:.4f}")
        
        # Riemannian gradient descent
        grads = np.zeros(n, dtype=complex)
        
        for i in range(n):
            for j in range(n):
                if i != j:
                    g = poincare_grad(coords[i], coords[j], D_target[i, j], alpha=1.0)
                    grads[i] += g
        
        # Update with adaptive learning rate
        adaptive_lr = lr / (1 + iteration / 100)
        coords = coords - adaptive_lr * grads
        
        # Project back to disk
        coords = np.array([project_to_disk(z) for z in coords])
    
    return coords, losses, spearman_history


# ═══════════════════════════════════════════════════════════════════════════════
# GEODESIC DRAWING
# ═══════════════════════════════════════════════════════════════════════════════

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


def download_weekly_returns(tickers, period='2y'):
    print("[DOWNLOAD] S&P 500 weekly data...")
    data = yf.download(tickers, period=period, interval='1wk', auto_adjust=True, progress=False)
    if 'Close' in data.columns.get_level_values(0):
        prices = data['Close']
    else:
        prices = data
    prices = prices.dropna(axis=1, thresh=int(len(prices) * 0.8)).dropna()
    returns = np.log(prices / prices.shift(1)).dropna()
    print(f"   + {len(returns.columns)} tickers, {len(returns)} weeks")
    return returns


def tree_embed(tree_root, labels, boundary_radius=0.92):
    """Tree embedding for initialization."""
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


# ═══════════════════════════════════════════════════════════════════════════════
# VISUALIZATION
# ═══════════════════════════════════════════════════════════════════════════════

def create_comparison_figure(coords_mds, coords_tree, labels, corr_matrix, 
                              losses, spearman_history, D_target):
    """Create side-by-side comparison: Tree vs MDS embedding with validation."""
    
    fig = plt.figure(figsize=(24, 16), facecolor='#080810')
    
    n = len(labels)
    
    # Compute final metrics for MDS
    D_mds = poincare_distance_matrix_from_coords(coords_mds)
    mask = np.triu(np.ones((n, n), dtype=bool), k=1)
    spearman_mds, _ = spearmanr(D_mds[mask], D_target[mask])
    
    # Compute metrics for tree
    D_tree = poincare_distance_matrix_from_coords(coords_tree)
    spearman_tree, _ = spearmanr(D_tree[mask], D_target[mask])
    
    # ═══════════════════════════════════════════════════════════════════════════
    # PANEL 1: TREE EMBEDDING
    # ═══════════════════════════════════════════════════════════════════════════
    ax1 = fig.add_subplot(2, 3, 1, facecolor='#080810')
    ax1.set_aspect('equal')
    
    # Boundary
    boundary = Circle((0, 0), 1, fill=False, color='#4a6fa5', linewidth=2)
    ax1.add_patch(boundary)
    
    # Points
    for i, label in enumerate(labels):
        z = coords_tree[i]
        color = SECTOR_COLORS.get(SECTOR_MAP.get(label, 'Tech'), '#ffffff')
        ax1.scatter(z.real, z.imag, s=80, c=color, edgecolors='white', linewidth=0.5, zorder=5)
        ax1.text(z.real * 1.08, z.imag * 1.08, label, fontsize=6, color=color,
                 ha='center', va='center', fontfamily='monospace')
    
    ax1.set_xlim(-1.2, 1.2)
    ax1.set_ylim(-1.2, 1.2)
    ax1.set_title(f'TREE EMBEDDING\nSpearman r = {spearman_tree:.3f}', 
                  fontsize=14, color='white', fontweight='bold')
    ax1.axis('off')
    
    # ═══════════════════════════════════════════════════════════════════════════
    # PANEL 2: MDS EMBEDDING
    # ═══════════════════════════════════════════════════════════════════════════
    ax2 = fig.add_subplot(2, 3, 2, facecolor='#080810')
    ax2.set_aspect('equal')
    
    boundary = Circle((0, 0), 1, fill=False, color='#4a6fa5', linewidth=2)
    ax2.add_patch(boundary)
    
    # Draw some geodesics for high-correlation pairs
    for i in range(n):
        for j in range(i+1, n):
            if labels[i] in corr_matrix.columns and labels[j] in corr_matrix.columns:
                rho = corr_matrix.loc[labels[i], labels[j]]
                if rho > 0.7:
                    geo = poincare_geodesic(coords_mds[i], coords_mds[j])
                    alpha = 0.2 + 0.5 * (rho - 0.7) / 0.3
                    ax2.plot(geo[:, 0], geo[:, 1], color='#ff4757', linewidth=1, alpha=alpha)
    
    # Points
    for i, label in enumerate(labels):
        z = coords_mds[i]
        color = SECTOR_COLORS.get(SECTOR_MAP.get(label, 'Tech'), '#ffffff')
        ax2.scatter(z.real, z.imag, s=80, c=color, edgecolors='white', linewidth=0.5, zorder=5)
        ax2.text(z.real * 1.08, z.imag * 1.08, label, fontsize=6, color=color,
                 ha='center', va='center', fontfamily='monospace')
    
    ax2.set_xlim(-1.2, 1.2)
    ax2.set_ylim(-1.2, 1.2)
    ax2.set_title(f'POINCARE MDS EMBEDDING\nSpearman r = {spearman_mds:.3f}', 
                  fontsize=14, color='#00ff88', fontweight='bold')
    ax2.axis('off')
    
    # ═══════════════════════════════════════════════════════════════════════════
    # PANEL 3: CONVERGENCE
    # ═══════════════════════════════════════════════════════════════════════════
    ax3 = fig.add_subplot(2, 3, 3, facecolor='#080810')
    
    ax3.plot(losses, color='#00d4ff', linewidth=2, label='MDS Loss')
    ax3.set_xlabel('Iteration', fontsize=12, color='white')
    ax3.set_ylabel('Loss', fontsize=12, color='white')
    ax3.set_title('OPTIMIZATION CONVERGENCE', fontsize=14, color='white', fontweight='bold')
    ax3.tick_params(colors='white')
    ax3.spines['bottom'].set_color('#4a6fa5')
    ax3.spines['left'].set_color('#4a6fa5')
    ax3.spines['top'].set_visible(False)
    ax3.spines['right'].set_visible(False)
    ax3.grid(True, alpha=0.2, color='#4a6fa5')
    
    ax3_twin = ax3.twinx()
    ax3_twin.plot(spearman_history, color='#00ff88', linewidth=2, label='Spearman r')
    ax3_twin.set_ylabel('Spearman r', fontsize=12, color='#00ff88')
    ax3_twin.tick_params(colors='#00ff88')
    ax3_twin.spines['right'].set_color('#00ff88')
    
    # ═══════════════════════════════════════════════════════════════════════════
    # PANEL 4: TREE VALIDATION SCATTER
    # ═══════════════════════════════════════════════════════════════════════════
    ax4 = fig.add_subplot(2, 3, 4, facecolor='#080810')
    
    d_corr = np.sqrt((1 - corr_matrix.values) / 2)
    np.fill_diagonal(d_corr, 0)
    d_corr_flat = d_corr[mask]
    
    ax4.scatter(d_corr_flat, D_tree[mask], c='#ff6b6b', s=10, alpha=0.5, edgecolors='none')
    ax4.plot([0, d_corr_flat.max()], [0, D_tree[mask].max()], 'w--', linewidth=1, alpha=0.5)
    ax4.set_xlabel(r'$\sqrt{(1-\rho)/2}$', fontsize=12, color='white')
    ax4.set_ylabel(r'$d_H$ (Tree)', fontsize=12, color='white')
    ax4.set_title(f'TREE: r = {spearman_tree:.3f}', fontsize=14, color='#ff6b6b', fontweight='bold')
    ax4.tick_params(colors='white')
    ax4.spines['bottom'].set_color('#4a6fa5')
    ax4.spines['left'].set_color('#4a6fa5')
    ax4.spines['top'].set_visible(False)
    ax4.spines['right'].set_visible(False)
    ax4.grid(True, alpha=0.2, color='#4a6fa5')
    
    # ═══════════════════════════════════════════════════════════════════════════
    # PANEL 5: MDS VALIDATION SCATTER
    # ═══════════════════════════════════════════════════════════════════════════
    ax5 = fig.add_subplot(2, 3, 5, facecolor='#080810')
    
    ax5.scatter(d_corr_flat, D_mds[mask], c='#00ff88', s=10, alpha=0.5, edgecolors='none')
    ax5.plot([0, d_corr_flat.max()], [0, D_mds[mask].max()], 'w--', linewidth=1, alpha=0.5)
    ax5.set_xlabel(r'$\sqrt{(1-\rho)/2}$', fontsize=12, color='white')
    ax5.set_ylabel(r'$d_H$ (MDS)', fontsize=12, color='white')
    ax5.set_title(f'MDS: r = {spearman_mds:.3f}', fontsize=14, color='#00ff88', fontweight='bold')
    ax5.tick_params(colors='white')
    ax5.spines['bottom'].set_color('#4a6fa5')
    ax5.spines['left'].set_color('#4a6fa5')
    ax5.spines['top'].set_visible(False)
    ax5.spines['right'].set_visible(False)
    ax5.grid(True, alpha=0.2, color='#4a6fa5')
    
    # ═══════════════════════════════════════════════════════════════════════════
    # PANEL 6: SUMMARY
    # ═══════════════════════════════════════════════════════════════════════════
    ax6 = fig.add_subplot(2, 3, 6, facecolor='#080810')
    ax6.axis('off')
    
    summary_text = f"""
    METRIC VALIDATION SUMMARY
    -------------------------
    
    Tree Embedding:
      Spearman r = {spearman_tree:.4f}
      Status: {'WEAK' if spearman_tree < 0.5 else 'MODERATE' if spearman_tree < 0.8 else 'STRONG'}
      
    Poincare MDS:
      Spearman r = {spearman_mds:.4f}
      Status: {'WEAK' if spearman_mds < 0.5 else 'MODERATE' if spearman_mds < 0.8 else 'STRONG'}
      
    Improvement: {(spearman_mds - spearman_tree) / abs(spearman_tree) * 100:+.1f}%
    
    -------------------------
    
    The MDS embedding optimizes positions so that
    hyperbolic distances match correlation distances.
    
    Both radial AND angular position now encode metric.
    """
    
    ax6.text(0.1, 0.9, summary_text, transform=ax6.transAxes, fontsize=12,
             verticalalignment='top', color='white', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='#1a1a2e', edgecolor='#4a6fa5'))
    
    # Main title
    fig.suptitle('POINCARE MDS vs TREE EMBEDDING\n'
                 r'Optimizing $d_H(i,j) \approx \sqrt{(1-\rho_{ij})/2}$',
                 fontsize=20, color='white', fontweight='bold', y=0.98)
    
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    return fig


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 70)
    print("  POINCARE MDS EMBEDDING")
    print("  Metrically faithful hyperbolic embedding via optimization")
    print("=" * 70)
    print()
    
    # Download data
    returns = download_weekly_returns(SP500_TICKERS)
    
    # Correlation matrix
    print("[CORR] Computing correlation matrix...")
    corr_matrix = returns.corr().clip(-1, 1)
    labels = list(corr_matrix.columns)
    n = len(labels)
    
    # Target distance matrix
    print("[DIST] Computing target distances...")
    D_target = np.sqrt((1 - corr_matrix.values) / 2)
    np.fill_diagonal(D_target, 0)
    
    # Tree embedding for initialization
    print("[TREE] Building tree embedding...")
    condensed = squareform(D_target)
    Z = linkage(condensed, method='single')
    tree_root, _ = to_tree(Z, rd=True)
    tree_positions = tree_embed(tree_root, labels)
    
    coords_tree = np.array([complex(tree_positions[labels[i]][0], 
                                     tree_positions[labels[i]][1]) 
                            for i in range(n)])
    
    # Poincare MDS
    print("[MDS] Running Poincare MDS optimization...")
    coords_mds, losses, spearman_history = poincare_mds(
        D_target, n_iter=500, lr=0.15, init_method='tree',
        tree_positions=tree_positions, labels=labels, verbose=True
    )
    
    # Create comparison figure
    print("[PLOT] Creating comparison figure...")
    fig = create_comparison_figure(coords_mds, coords_tree, labels, corr_matrix,
                                    losses, spearman_history, D_target)
    
    # Save
    output_path = r'C:\Users\Admin\Downloads\poincare_mds_comparison.png'
    fig.savefig(output_path, dpi=200, bbox_inches='tight', facecolor='#080810')
    print(f"\n[OK] Saved: {output_path}")
    
    plt.show()


if __name__ == '__main__':
    main()
