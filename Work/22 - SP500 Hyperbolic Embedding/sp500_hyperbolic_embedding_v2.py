"""
S&P 500 Correlation Structure -> Hyperbolic Space Embedding (Enhanced Version)

Pipeline:
1. Download weekly S&P 500 returns
2. Compute correlation matrix
3. Convert to ultrametric distance: d_ij = sqrt((1 - rho_ij) / 2)
4. Single-linkage hierarchical clustering -> HRP dendrogram (ultrametric tree)
5. Embed tree into Poincare disk (hyperbolic space)
   - depth -> radius (with exponential scaling to push leaves toward boundary)
   - hierarchy -> angle
6. Draw TRUE hyperbolic geodesics (circular arcs orthogonal to boundary)
"""

import numpy as np
import pandas as pd
import yfinance as yf
from scipy.cluster.hierarchy import linkage, dendrogram, to_tree
from scipy.spatial.distance import squareform
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from matplotlib.collections import LineCollection
import warnings
warnings.filterwarnings('ignore')

# S&P 500 TICKERS (top 50 by market cap)
SP500_TICKERS = [
    'AAPL', 'MSFT', 'GOOGL', 'AMZN', 'NVDA', 'META', 'TSLA', 'BRK-B', 'UNH', 'JNJ',
    'XOM', 'JPM', 'V', 'PG', 'MA', 'HD', 'CVX', 'MRK', 'ABBV', 'LLY',
    'PEP', 'KO', 'COST', 'AVGO', 'TMO', 'MCD', 'WMT', 'CSCO', 'ACN', 'ABT',
    'DHR', 'NEE', 'VZ', 'ADBE', 'CMCSA', 'NKE', 'PM', 'TXN', 'BMY', 'UPS',
    'RTX', 'HON', 'QCOM', 'LOW', 'ORCL', 'MS', 'SPGI', 'GS', 'BLK', 'AMD'
]

def download_weekly_returns(tickers, period='2y'):
    """Download weekly adjusted close prices and compute returns."""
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


def correlation_to_distance(returns):
    """Convert correlation matrix to ultrametric distance: d_ij = sqrt((1 - rho_ij) / 2)"""
    print("[METRIC] Converting correlations to ultrametric distance...")
    
    corr_matrix = returns.corr()
    corr_matrix = corr_matrix.clip(-1, 1)
    dist_matrix = np.sqrt((1 - corr_matrix) / 2)
    np.fill_diagonal(dist_matrix.values, 0)
    
    print(f"   + Distance matrix: {dist_matrix.shape}")
    return corr_matrix, dist_matrix


def build_hrp_tree(dist_matrix):
    """Build HRP dendrogram using single-linkage clustering (produces ultrametric space)."""
    print("[TREE] Building HRP dendrogram (single-linkage)...")
    
    condensed = squareform(dist_matrix.values)
    Z = linkage(condensed, method='single')
    tree_root, node_list = to_tree(Z, rd=True)
    
    print(f"   + Tree depth: {tree_root.dist:.4f}")
    return Z, tree_root, node_list


def compute_tree_depths(node, depths=None, parent_depth=0):
    """Compute the depth of each node from the root."""
    if depths is None:
        depths = {}
    
    # Node depth in tree hierarchy (0 = root, increasing toward leaves)
    if node.is_leaf():
        depths[node.id] = parent_depth
    else:
        depths[f'internal_{node.id}'] = parent_depth
        left = node.get_left()
        right = node.get_right()
        compute_tree_depths(left, depths, parent_depth + 1)
        compute_tree_depths(right, depths, parent_depth + 1)
    
    return depths


def embed_tree_to_poincare(tree_root, labels, boundary_radius=0.92):
    """
    Embed ultrametric tree into Poincare disk with leaves pushed toward boundary.
    
    Key principle: In hyperbolic space, volume grows exponentially toward the boundary.
    Leaves (individual assets) should be near the boundary; the root (market factor) at center.
    """
    print("[HYPERBOLIC] Embedding tree into Poincare disk...")
    
    positions = {}
    edges = []
    
    # Find maximum tree depth for normalization
    def get_max_depth(node, depth=0):
        if node.is_leaf():
            return depth
        return max(get_max_depth(node.get_left(), depth + 1),
                   get_max_depth(node.get_right(), depth + 1))
    
    max_depth = get_max_depth(tree_root)
    
    def traverse(node, angle_start, angle_end, depth=0, parent_pos=None):
        """Recursively embed subtree with depth-based radial positioning."""
        
        # Map tree depth to Poincare disk radius
        # Use exponential scaling: deeper nodes pushed toward boundary
        # r = tanh(k * depth/max_depth) maps [0, inf) -> [0, 1)
        if max_depth > 0:
            normalized_depth = depth / max_depth
        else:
            normalized_depth = 0
        
        # Exponential/tanh scaling pushes leaves toward boundary
        # Adjust scaling factor k for visual spread
        k = 2.5
        radius = boundary_radius * np.tanh(k * normalized_depth)
        
        # For leaves, push them all the way to the boundary
        if node.is_leaf():
            radius = boundary_radius
        
        # Angular position: center of allocated sector
        angle = (angle_start + angle_end) / 2
        
        # Poincare coordinates
        x = radius * np.cos(angle)
        y = radius * np.sin(angle)
        
        node_id = labels[node.id] if node.is_leaf() else f'node_{node.id}'
        positions[node_id] = (x, y, radius, angle, node.is_leaf())
        
        # Add edge to parent (for hyperbolic geodesic)
        if parent_pos is not None:
            edges.append((parent_pos, (x, y)))
        
        # Recurse on children
        if not node.is_leaf():
            left = node.get_left()
            right = node.get_right()
            
            # Proportional angle allocation based on leaf count
            left_count = left.get_count()
            right_count = right.get_count()
            total = left_count + right_count
            
            split_angle = angle_start + (angle_end - angle_start) * left_count / total
            
            traverse(left, angle_start, split_angle, depth + 1, (x, y))
            traverse(right, split_angle, angle_end, depth + 1, (x, y))
    
    # Start traversal from root
    traverse(tree_root, 0, 2 * np.pi, depth=0, parent_pos=None)
    
    n_leaves = len([k for k in positions if not k.startswith('node_')])
    print(f"   + Embedded {n_leaves} leaves, max_depth = {max_depth}")
    return positions, edges


def poincare_geodesic(p1, p2, num_points=80):
    """
    Compute the hyperbolic geodesic between two points in the Poincare disk.
    
    In the Poincare disk model (curvature K = -1):
    - Geodesics are circular arcs orthogonal to the unit circle
    - Special case: diameters (straight lines through origin)
    
    Mathematical derivation:
    For a circle to be orthogonal to the unit circle, its center (cx, cy) must satisfy:
    cx^2 + cy^2 = r^2 + 1 (where r is the geodesic circle's radius)
    """
    x1, y1 = p1
    x2, y2 = p2
    
    # Handle points very close together
    dist = np.sqrt((x2-x1)**2 + (y2-y1)**2)
    if dist < 1e-10:
        return np.array([[x1, y1]])
    
    # Check if geodesic passes through origin (straight line/diameter case)
    cross = x1 * y2 - x2 * y1  # Cross product z-component
    if abs(cross) < 1e-8:
        # Geodesic is a diameter - use straight line
        t = np.linspace(0, 1, num_points)
        return np.column_stack([x1 + t * (x2 - x1), y1 + t * (y2 - y1)])
    
    # General case: find the unique circle through p1, p2 orthogonal to unit circle
    # 
    # Let the circle have center (cx, cy) and radius R.
    # Orthogonality to unit circle: cx^2 + cy^2 = R^2 + 1
    # Points on circle: (x1-cx)^2 + (y1-cy)^2 = R^2
    #                   (x2-cx)^2 + (y2-cy)^2 = R^2
    #
    # Subtracting the point equations:
    # (x1-cx)^2 - (x2-cx)^2 + (y1-cy)^2 - (y2-cy)^2 = 0
    # This gives the perpendicular bisector of p1-p2
    
    # Midpoint of p1-p2
    mx, my = (x1 + x2) / 2, (y1 + y2) / 2
    
    # Direction perpendicular to p1-p2
    dx, dy = x2 - x1, y2 - y1
    px, py = -dy, dx  # Perpendicular
    
    # Center lies on: (cx, cy) = (mx, my) + t * (px, py) for some t
    # Using orthogonality condition and point-on-circle:
    # (mx + t*px)^2 + (my + t*py)^2 = R^2 + 1
    # (x1 - mx - t*px)^2 + (y1 - my - t*py)^2 = R^2
    #
    # Eliminating R^2 and solving for t:
    
    # Let's use: (mx + t*px)^2 + (my + t*py)^2 - 1 = (x1 - mx - t*px)^2 + (y1 - my - t*py)^2
    # Expanding and simplifying (t^2 terms cancel):
    # 2*mx*t*px + 2*my*t*py + mx^2 + my^2 - 1 = (x1-mx)^2 + (y1-my)^2 - 2*t*px*(x1-mx) - 2*t*py*(y1-my)
    # 
    # Rearranging for t:
    # t * [2*mx*px + 2*my*py + 2*px*(x1-mx) + 2*py*(y1-my)] = (x1-mx)^2 + (y1-my)^2 - mx^2 - my^2 + 1
    
    a = 2 * (mx * px + my * py + px * (x1 - mx) + py * (y1 - my))
    b = (x1 - mx)**2 + (y1 - my)**2 - mx**2 - my**2 + 1
    
    if abs(a) < 1e-10:
        # Fallback to straight line
        t = np.linspace(0, 1, num_points)
        return np.column_stack([x1 + t * (x2 - x1), y1 + t * (y2 - y1)])
    
    t_param = b / a
    
    # Circle center
    cx = mx + t_param * px
    cy = my + t_param * py
    
    # Circle radius
    R = np.sqrt((cx - x1)**2 + (cy - y1)**2)
    
    # Verify orthogonality (debug check)
    # orthog_check = cx**2 + cy**2 - R**2 - 1  # Should be ~0
    
    # Parameterize arc from p1 to p2
    theta1 = np.arctan2(y1 - cy, x1 - cx)
    theta2 = np.arctan2(y2 - cy, x2 - cx)
    
    # Choose the arc that lies inside the disk
    # Test midpoint of each possible arc
    for arc_adjust in [0, 2*np.pi, -2*np.pi]:
        theta2_adj = theta2 + arc_adjust
        theta_mid = (theta1 + theta2_adj) / 2
        x_mid = cx + R * np.cos(theta_mid)
        y_mid = cy + R * np.sin(theta_mid)
        
        if x_mid**2 + y_mid**2 < 1:
            # This arc is inside the disk
            theta = np.linspace(theta1, theta2_adj, num_points)
            break
    else:
        # Default
        theta = np.linspace(theta1, theta2, num_points)
    
    x = cx + R * np.cos(theta)
    y = cy + R * np.sin(theta)
    
    return np.column_stack([x, y])


def visualize_poincare_embedding(positions, edges, corr_matrix, title="S&P 500 Hyperbolic Embedding"):
    """Visualize the Poincare disk embedding with true hyperbolic geodesics."""
    print("[RENDER] Rendering hyperbolic visualization...")
    
    # Custom dark theme
    fig, ax = plt.subplots(figsize=(18, 18), facecolor='#080810')
    ax.set_facecolor('#080810')
    
    # Draw the Poincare disk boundary (the "horizon" of hyperbolic space)
    boundary = Circle((0, 0), 1, fill=False, color='#4a6fa5', linewidth=3, linestyle='-')
    ax.add_patch(boundary)
    
    # Draw inner fill with gradient effect (concentric circles)
    for r in np.linspace(0.99, 0.1, 20):
        alpha = 0.03 * (1 - r)
        inner = Circle((0, 0), r, fill=True, facecolor='#1a2a4a', alpha=alpha)
        ax.add_patch(inner)
    
    # Draw horocycle reference circles (constant hyperbolic distance from origin)
    for r in [0.3, 0.5, 0.7, 0.85]:
        horocycle = Circle((0, 0), r, fill=False, color='#1e3050', linewidth=0.7, 
                           linestyle=':', alpha=0.5)
        ax.add_patch(horocycle)
    
    # Draw radial guide lines
    for theta in np.linspace(0, 2*np.pi, 12, endpoint=False):
        ax.plot([0, 0.98*np.cos(theta)], [0, 0.98*np.sin(theta)], 
                color='#1e3050', linewidth=0.5, alpha=0.3)
    
    # Color scheme by sector
    sector_colors = {
        'Tech': '#00e5ff',      # Electric cyan
        'Finance': '#ff5252',   # Vibrant red
        'Healthcare': '#69f0ae', # Bright green
        'Consumer': '#ffd740',  # Amber
        'Energy': '#ff6e40',    # Deep orange
        'Industrial': '#b388ff', # Light purple
        'Telecom': '#f48fb1',   # Pink
    }
    
    sector_map = {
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
    
    # Draw tree edges as hyperbolic geodesics
    for p1, p2 in edges:
        geodesic = poincare_geodesic(p1, p2, num_points=100)
        ax.plot(geodesic[:, 0], geodesic[:, 1], 
                color='#3d5a7c', linewidth=1.2, alpha=0.7, zorder=2)
    
    # Draw highlighted geodesics between highly correlated pairs
    leaf_positions = {k: v for k, v in positions.items() if not k.startswith('node_')}
    tickers = list(leaf_positions.keys())
    
    highlight_pairs = []
    for i, t1 in enumerate(tickers):
        for t2 in tickers[i+1:]:
            if t1 in corr_matrix.columns and t2 in corr_matrix.columns:
                corr = corr_matrix.loc[t1, t2]
                if corr > 0.75:
                    highlight_pairs.append((t1, t2, corr))
    
    highlight_pairs.sort(key=lambda x: x[2], reverse=True)
    for t1, t2, corr in highlight_pairs[:15]:
        p1 = (leaf_positions[t1][0], leaf_positions[t1][1])
        p2 = (leaf_positions[t2][0], leaf_positions[t2][1])
        geodesic = poincare_geodesic(p1, p2, num_points=100)
        
        # Color intensity by correlation
        alpha = 0.2 + 0.6 * (corr - 0.75) / 0.25
        ax.plot(geodesic[:, 0], geodesic[:, 1], 
                color='#ff1744', linewidth=2, alpha=alpha,
                linestyle='-', zorder=3)
    
    # Plot nodes
    for label, (x, y, r, theta, is_leaf) in positions.items():
        if not is_leaf:
            # Internal nodes (smaller, muted)
            ax.scatter(x, y, s=30, c='#2a3a5a', alpha=0.6, edgecolors='#4a6a8a', 
                       linewidth=0.5, zorder=4)
            continue
        
        sector = sector_map.get(label, 'Tech')
        color = sector_colors.get(sector, '#ffffff')
        
        # Leaf nodes
        ax.scatter(x, y, s=120, c=color, alpha=0.95, edgecolors='white', 
                   linewidth=1, zorder=5)
        
        # Label positioning (outside the boundary)
        label_r = 1.03
        label_x = label_r * np.cos(theta)
        label_y = label_r * np.sin(theta)
        
        # Rotate text to be radial
        rotation = np.degrees(theta)
        if 90 < rotation < 270:
            rotation += 180
            ha = 'right'
        else:
            ha = 'left'
        
        ax.text(label_x, label_y, label, fontsize=9, color=color,
                ha=ha, va='center', rotation=rotation, rotation_mode='anchor',
                fontweight='bold', alpha=0.95,
                fontfamily='monospace')
    
    # Legend
    legend_elements = [plt.scatter([], [], c=color, s=100, label=sector, edgecolors='white', linewidth=1)
                       for sector, color in sector_colors.items()]
    legend = ax.legend(handles=legend_elements, loc='upper left', fontsize=11, 
                       framealpha=0.8, facecolor='#101020', edgecolor='#4a6fa5',
                       labelcolor='white')
    legend.get_frame().set_linewidth(1.5)
    
    # Title
    ax.set_title(title, fontsize=24, color='white', fontweight='bold', pad=25,
                 fontfamily='monospace')
    
    # Subtitle
    ax.text(0, -1.18, 
            'POINCARE DISK MODEL  |  Correlation -> Distance -> Ultrametric Tree -> Hyperbolic Embedding\n'
            'Geodesics are circular arcs orthogonal to boundary  |  Curvature K = -1  |  Red arcs = high correlation pairs',
            ha='center', va='top', fontsize=11, color='#7090b0', style='italic',
            fontfamily='monospace')
    
    # Mathematical annotation
    ax.text(-1.15, 1.15, 
            r'$d_{ij} = \sqrt{\frac{1-\rho_{ij}}{2}}$',
            ha='left', va='top', fontsize=14, color='#90b0d0',
            fontfamily='serif')
    
    ax.set_xlim(-1.28, 1.28)
    ax.set_ylim(-1.28, 1.28)
    ax.set_aspect('equal')
    ax.axis('off')
    
    plt.tight_layout()
    return fig


def main():
    print("=" * 70)
    print("  S&P 500 CORRELATION -> HYPERBOLIC GEOMETRY (Enhanced)")
    print("  Embedding Market Structure in the Poincare Disk")
    print("=" * 70)
    print()
    
    # Step 1: Download data
    returns = download_weekly_returns(SP500_TICKERS)
    
    # Step 2: Compute correlation distance
    corr_matrix, dist_matrix = correlation_to_distance(returns)
    
    # Step 3: Build HRP tree
    Z, tree_root, node_list = build_hrp_tree(dist_matrix)
    
    # Step 4: Embed into Poincare disk
    labels = list(dist_matrix.columns)
    positions, edges = embed_tree_to_poincare(tree_root, labels)
    
    # Step 5: Visualize
    fig = visualize_poincare_embedding(positions, edges, corr_matrix)
    
    # Save figure
    output_path = r'C:\Users\Admin\Downloads\sp500_hyperbolic_v2.png'
    fig.savefig(output_path, dpi=200, bbox_inches='tight', 
                facecolor='#080810', edgecolor='none')
    print(f"\n[OK] Saved: {output_path}")
    
    # Create comparison dendrogram
    fig2, ax2 = plt.subplots(figsize=(18, 8), facecolor='#080810')
    ax2.set_facecolor('#080810')
    
    dendrogram(Z, labels=labels, leaf_rotation=90, leaf_font_size=9,
               color_threshold=0.35, above_threshold_color='#4a6a8a',
               ax=ax2)
    
    ax2.set_title('HRP Dendrogram (Single-Linkage Ultrametric Tree)', 
                  fontsize=18, color='white', fontweight='bold', pad=15)
    ax2.set_ylabel('Ultrametric Distance', color='#7090b0', fontsize=12)
    ax2.tick_params(colors='white', labelsize=9)
    ax2.spines['bottom'].set_color('#4a6fa5')
    ax2.spines['left'].set_color('#4a6fa5')
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)
    
    dendro_path = r'C:\Users\Admin\Downloads\sp500_dendrogram_v2.png'
    fig2.savefig(dendro_path, dpi=150, bbox_inches='tight',
                 facecolor='#080810', edgecolor='none')
    print(f"[OK] Saved: {dendro_path}")
    
    plt.show()
    
    print("\n" + "=" * 70)
    print("  GEOMETRIC INTERPRETATION")
    print("=" * 70)
    print("""
    The Poincare disk reveals the market's HYPERBOLIC structure:
    
    TOPOLOGY:
    * CENTER = Root of hierarchy (systemic market factor)
    * BOUNDARY = Individual assets (idiosyncratic risk)
    * RADIUS = Hierarchical depth (factor specificity)
    * ANGULAR SECTOR = Cluster membership (sector exposure)
    
    HYPERBOLIC PROPERTIES (why this is NOT Euclidean):
    - Geodesics are CIRCULAR ARCS, not straight lines
    - Volume grows EXPONENTIALLY toward boundary
    - The disk boundary is at INFINITE hyperbolic distance
    - No global translation invariance (finance is local)
    
    FINANCIAL INTERPRETATION:
    - Curved geodesics = non-linear correlation decay
    - Boundary dominance = idiosyncratic risk dominates
    - Tree structure = hierarchical factor model
    - Negative curvature = diversification is powerful
    """)


if __name__ == '__main__':
    main()
