"""
S&P 500 Correlation Structure → Hyperbolic Space Embedding

Pipeline:
1. Download weekly S&P 500 returns
2. Compute correlation matrix
3. Convert to ultrametric distance: d_ij = sqrt((1 - ρ_ij) / 2)
4. Single-linkage hierarchical clustering → HRP dendrogram (ultrametric tree)
5. Embed tree into Poincaré disk (hyperbolic space)
   - depth → radius
   - hierarchy → angle
6. Draw true hyperbolic geodesics (not Euclidean lines)
"""

import numpy as np
import pandas as pd
import yfinance as yf
from scipy.cluster.hierarchy import linkage, dendrogram, to_tree
from scipy.spatial.distance import squareform
import matplotlib.pyplot as plt
from matplotlib.patches import Arc, Circle
from matplotlib.collections import LineCollection
import warnings
warnings.filterwarnings('ignore')

# ═══════════════════════════════════════════════════════════════════════════════
# S&P 500 TICKERS (top 50 by market cap for cleaner visualization)
# ═══════════════════════════════════════════════════════════════════════════════

SP500_TICKERS = [
    'AAPL', 'MSFT', 'GOOGL', 'AMZN', 'NVDA', 'META', 'TSLA', 'BRK-B', 'UNH', 'JNJ',
    'XOM', 'JPM', 'V', 'PG', 'MA', 'HD', 'CVX', 'MRK', 'ABBV', 'LLY',
    'PEP', 'KO', 'COST', 'AVGO', 'TMO', 'MCD', 'WMT', 'CSCO', 'ACN', 'ABT',
    'DHR', 'NEE', 'VZ', 'ADBE', 'CMCSA', 'NKE', 'PM', 'TXN', 'BMY', 'UPS',
    'RTX', 'HON', 'QCOM', 'LOW', 'ORCL', 'MS', 'SPGI', 'GS', 'BLK', 'AMD'
]

# ═══════════════════════════════════════════════════════════════════════════════
# STEP 1: DATA ACQUISITION
# ═══════════════════════════════════════════════════════════════════════════════

def download_weekly_returns(tickers, period='2y'):
    """Download weekly adjusted close prices and compute returns."""
    print("[DOWNLOAD] Downloading S&P 500 weekly data...")
    
    data = yf.download(tickers, period=period, interval='1wk', auto_adjust=True, progress=False)
    
    if 'Close' in data.columns.get_level_values(0):
        prices = data['Close']
    else:
        prices = data
    
    # Drop tickers with too much missing data
    prices = prices.dropna(axis=1, thresh=int(len(prices) * 0.8))
    prices = prices.dropna()
    
    # Compute log returns
    returns = np.log(prices / prices.shift(1)).dropna()
    
    print(f"   + {len(returns.columns)} tickers, {len(returns)} weeks of data")
    return returns

# ═══════════════════════════════════════════════════════════════════════════════
# STEP 2: CORRELATION → ULTRAMETRIC DISTANCE
# ═══════════════════════════════════════════════════════════════════════════════

def correlation_to_distance(returns):
    """
    Convert correlation matrix to ultrametric distance.
    d_ij = sqrt((1 - ρ_ij) / 2)
    
    This metric satisfies:
    - d_ij = 0 iff i = j
    - d_ij ∈ [0, 1]
    - Triangle inequality (and ultrametric inequality after clustering)
    """
    print("[METRIC] Converting correlations to ultrametric distance...")
    
    corr_matrix = returns.corr()
    
    # Ensure correlation values are in [-1, 1]
    corr_matrix = corr_matrix.clip(-1, 1)
    
    # Distance metric: d_ij = sqrt((1 - ρ_ij) / 2)
    dist_matrix = np.sqrt((1 - corr_matrix) / 2)
    
    # Clean up diagonal
    np.fill_diagonal(dist_matrix.values, 0)
    
    print(f"   + Distance matrix: {dist_matrix.shape}")
    return corr_matrix, dist_matrix

# ═══════════════════════════════════════════════════════════════════════════════
# STEP 3: SINGLE-LINKAGE HIERARCHICAL CLUSTERING
# ═══════════════════════════════════════════════════════════════════════════════

def build_hrp_tree(dist_matrix):
    """
    Build HRP dendrogram using single-linkage clustering.
    
    Single-linkage produces an ultrametric space:
    - For any triple (i, j, k): d(i,k) ≤ max(d(i,j), d(j,k))
    - This is the ultrametric (strong triangle) inequality
    - Equivalent to a finite tree metric
    """
    print("[TREE] Building HRP dendrogram (single-linkage)...")
    
    # Convert to condensed form for scipy
    condensed = squareform(dist_matrix.values)
    
    # Single-linkage clustering
    Z = linkage(condensed, method='single')
    
    # Convert to tree structure
    tree_root, node_list = to_tree(Z, rd=True)
    
    print(f"   + Tree depth: {tree_root.dist:.4f}")
    return Z, tree_root, node_list

# ═══════════════════════════════════════════════════════════════════════════════
# STEP 4: POINCARÉ DISK EMBEDDING
# ═══════════════════════════════════════════════════════════════════════════════

def embed_tree_to_poincare(tree_root, labels, scale=0.95):
    """
    Embed ultrametric tree into Poincaré disk.
    
    The Poincaré disk model of hyperbolic space:
    - Unit disk {z ∈ ℂ : |z| < 1}
    - Metric: ds² = 4(dx² + dy²)/(1 - x² - y²)²
    - Geodesics: circular arcs orthogonal to boundary
    
    Embedding strategy:
    - depth → radius (deeper = closer to boundary)
    - hierarchy → angular sector
    """
    print("[HYPERBOLIC] Embedding tree into Poincare disk...")
    
    positions = {}
    edges = []
    max_depth = tree_root.dist
    
    def traverse(node, angle_start, angle_end, parent_pos=None):
        """Recursively embed subtree."""
        
        # Compute radius from depth
        # Map depth [0, max_depth] to radius [0, scale]
        # Use tanh for smooth hyperbolic scaling
        if max_depth > 0:
            normalized_depth = node.dist / max_depth
        else:
            normalized_depth = 0
        
        # Hyperbolic radius transformation
        # Points deeper in tree → closer to boundary
        radius = scale * (1 - np.exp(-3 * normalized_depth))
        
        # Angular position: center of allocated sector
        angle = (angle_start + angle_end) / 2
        
        # Poincaré coordinates
        x = radius * np.cos(angle)
        y = radius * np.sin(angle)
        
        if node.is_leaf():
            # Leaf node: use ticker label
            positions[labels[node.id]] = (x, y, radius, angle)
        else:
            # Internal node
            positions[f'node_{node.id}'] = (x, y, radius, angle)
        
        # Add edge to parent
        if parent_pos is not None:
            edges.append((parent_pos, (x, y)))
        
        # Recurse on children
        if not node.is_leaf():
            left = node.get_left()
            right = node.get_right()
            
            # Count leaves in each subtree for proportional angle allocation
            left_count = left.get_count()
            right_count = right.get_count()
            total = left_count + right_count
            
            # Split angular sector proportionally
            split_angle = angle_start + (angle_end - angle_start) * left_count / total
            
            traverse(left, angle_start, split_angle, (x, y))
            traverse(right, split_angle, angle_end, (x, y))
    
    # Start traversal from root
    traverse(tree_root, 0, 2 * np.pi, None)
    
    print(f"   + Embedded {len([k for k in positions if not k.startswith('node_')])} leaves")
    return positions, edges

# ═══════════════════════════════════════════════════════════════════════════════
# HYPERBOLIC GEODESICS
# ═══════════════════════════════════════════════════════════════════════════════

def poincare_geodesic(p1, p2, num_points=50):
    """
    Compute the hyperbolic geodesic between two points in the Poincaré disk.
    
    In the Poincaré disk model, geodesics are:
    - Circular arcs orthogonal to the unit circle
    - Diameters (straight lines through origin) as special case
    
    Algorithm:
    1. Find the unique circle through p1, p2 orthogonal to unit circle
    2. The center of this circle lies on the perpendicular bisector of p1-p2
    3. AND on the radical axis (which for unit circle gives a constraint)
    """
    x1, y1 = p1
    x2, y2 = p2
    
    # Handle points very close together
    dist = np.sqrt((x2-x1)**2 + (y2-y1)**2)
    if dist < 1e-10:
        return np.array([[x1, y1]])
    
    # Check if geodesic passes through origin (straight line case)
    cross = x1 * y2 - x2 * y1
    if abs(cross) < 1e-10:
        # Geodesic is a diameter - straight line
        t = np.linspace(0, 1, num_points)
        return np.column_stack([
            x1 + t * (x2 - x1),
            y1 + t * (y2 - y1)
        ])
    
    # General case: find circle center
    # The geodesic is an arc of a circle orthogonal to the unit circle
    # Such a circle has center (cx, cy) satisfying cx² + cy² = r² + 1
    # where r is the radius of the geodesic circle
    
    # Using the formula for the geodesic circle:
    # Center is at the intersection of:
    # 1. Perpendicular bisector of p1-p2
    # 2. The locus cx² + cy² - 1 = (cx-x1)² + (cy-y1)² (point on circle)
    
    # Midpoint and perpendicular bisector direction
    mx, my = (x1 + x2) / 2, (y1 + y2) / 2
    dx, dy = x2 - x1, y2 - y1
    
    # Perpendicular direction
    px, py = -dy, dx
    
    # From orthogonality condition: |center|² = r² + 1
    # And center lies on perpendicular bisector: center = (mx, my) + t*(px, py)
    # And p1 lies on circle: (mx + t*px - x1)² + (my + t*py - y1)² = r²
    
    # Combining these constraints:
    # (mx + t*px)² + (my + t*py)² - 1 = (mx + t*px - x1)² + (my + t*py - y1)²
    
    # Solve for t:
    # mx² + 2*t*mx*px + t²*px² + my² + 2*t*my*py + t²*py² - 1 = 
    # (mx-x1)² + 2*t*px*(mx-x1) + t²*px² + (my-y1)² + 2*t*py*(my-y1) + t²*py²
    
    # Simplifying (t² terms cancel):
    # mx² + 2*t*mx*px + my² + 2*t*my*py - 1 = 
    # (mx-x1)² + 2*t*px*(mx-x1) + (my-y1)² + 2*t*py*(my-y1)
    
    # Let's compute more directly
    denom = 2 * (px * (mx - x1) + py * (my - y1) - mx * px - my * py)
    
    if abs(denom) < 1e-10:
        # Fallback to straight line
        t = np.linspace(0, 1, num_points)
        return np.column_stack([x1 + t * (x2 - x1), y1 + t * (y2 - y1)])
    
    numer = mx**2 + my**2 - 1 - (mx - x1)**2 - (my - y1)**2
    t_param = numer / denom
    
    # Circle center
    cx = mx + t_param * px
    cy = my + t_param * py
    
    # Circle radius
    r = np.sqrt((cx - x1)**2 + (cy - y1)**2)
    
    # Parameterize arc from p1 to p2
    theta1 = np.arctan2(y1 - cy, x1 - cx)
    theta2 = np.arctan2(y2 - cy, x2 - cx)
    
    # Choose the shorter arc (the one inside the disk)
    # Check if midpoint of arc is inside disk
    theta_mid = (theta1 + theta2) / 2
    x_mid = cx + r * np.cos(theta_mid)
    y_mid = cy + r * np.sin(theta_mid)
    
    if x_mid**2 + y_mid**2 > 1:
        # Wrong arc, go the other way
        if theta2 > theta1:
            theta2 -= 2 * np.pi
        else:
            theta1 -= 2 * np.pi
    
    # Generate arc points
    theta = np.linspace(theta1, theta2, num_points)
    x = cx + r * np.cos(theta)
    y = cy + r * np.sin(theta)
    
    return np.column_stack([x, y])

# ═══════════════════════════════════════════════════════════════════════════════
# VISUALIZATION
# ═══════════════════════════════════════════════════════════════════════════════

def visualize_poincare_embedding(positions, edges, corr_matrix, title="S&P 500 Hyperbolic Embedding"):
    """
    Visualize the Poincaré disk embedding with true hyperbolic geodesics.
    """
    print("[RENDER] Rendering hyperbolic visualization...")
    
    # Dark theme inspired by astronomical charts
    plt.style.use('dark_background')
    fig, ax = plt.subplots(figsize=(16, 16), facecolor='#0a0a12')
    ax.set_facecolor('#0a0a12')
    
    # Draw the boundary circle (horizon of hyperbolic space)
    boundary = Circle((0, 0), 1, fill=False, color='#2a4858', linewidth=2, linestyle='-')
    ax.add_patch(boundary)
    
    # Draw concentric circles for depth reference (horospheres)
    for r in [0.3, 0.5, 0.7, 0.85, 0.95]:
        horocycle = Circle((0, 0), r, fill=False, color='#1a2838', linewidth=0.5, alpha=0.5)
        ax.add_patch(horocycle)
    
    # Draw hyperbolic geodesics (tree edges)
    for p1, p2 in edges:
        geodesic = poincare_geodesic(p1, p2, num_points=100)
        ax.plot(geodesic[:, 0], geodesic[:, 1], 
                color='#3d5a6c', linewidth=0.8, alpha=0.6)
    
    # Sector colors by industry (simplified grouping)
    sector_colors = {
        'Tech': '#00d4ff',      # Cyan
        'Finance': '#ff6b6b',   # Coral
        'Healthcare': '#4ecdc4', # Teal
        'Consumer': '#ffe66d',  # Yellow
        'Energy': '#ff8c42',    # Orange
        'Industrial': '#a8e6cf', # Mint
        'Telecom': '#dda0dd',   # Plum
    }
    
    # Simplified sector mapping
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
    
    # Plot leaf nodes (tickers)
    for label, (x, y, r, theta) in positions.items():
        if label.startswith('node_'):
            continue
            
        sector = sector_map.get(label, 'Tech')
        color = sector_colors.get(sector, '#ffffff')
        
        # Node size based on depth (closer to boundary = smaller)
        size = max(50, 200 * (1 - r))
        
        ax.scatter(x, y, s=size, c=color, alpha=0.9, edgecolors='white', 
                   linewidth=0.5, zorder=5)
        
        # Label positioning
        label_r = r + 0.05
        label_x = label_r * np.cos(theta)
        label_y = label_r * np.sin(theta)
        
        # Rotate text to be radial
        rotation = np.degrees(theta)
        if 90 < rotation < 270:
            rotation += 180
            ha = 'right'
        else:
            ha = 'left'
        
        ax.text(label_x, label_y, label, fontsize=7, color=color,
                ha=ha, va='center', rotation=rotation, rotation_mode='anchor',
                fontweight='bold', alpha=0.9)
    
    # Draw a few example geodesics between highly correlated pairs
    # to demonstrate hyperbolic geometry
    leaf_positions = {k: v for k, v in positions.items() if not k.startswith('node_')}
    tickers = list(leaf_positions.keys())
    
    # Find top correlated pairs
    if len(tickers) > 5:
        highlight_pairs = []
        for i, t1 in enumerate(tickers):
            for t2 in tickers[i+1:]:
                if t1 in corr_matrix.columns and t2 in corr_matrix.columns:
                    corr = corr_matrix.loc[t1, t2]
                    if corr > 0.7:  # Highly correlated
                        highlight_pairs.append((t1, t2, corr))
        
        # Sort by correlation and take top 10
        highlight_pairs.sort(key=lambda x: x[2], reverse=True)
        for t1, t2, corr in highlight_pairs[:10]:
            p1 = (leaf_positions[t1][0], leaf_positions[t1][1])
            p2 = (leaf_positions[t2][0], leaf_positions[t2][1])
            geodesic = poincare_geodesic(p1, p2, num_points=100)
            
            # Color by correlation strength
            ax.plot(geodesic[:, 0], geodesic[:, 1], 
                    color='#ff4757', linewidth=1.5, alpha=0.4 + 0.5 * corr,
                    linestyle='--', zorder=3)
    
    # Legend for sectors
    legend_elements = [plt.scatter([], [], c=color, s=100, label=sector, edgecolors='white')
                       for sector, color in sector_colors.items()]
    ax.legend(handles=legend_elements, loc='upper left', fontsize=10, 
              framealpha=0.3, facecolor='#0a0a12', edgecolor='#2a4858',
              labelcolor='white')
    
    # Title and styling
    ax.set_title(title, fontsize=20, color='white', fontweight='bold', pad=20,
                 fontfamily='monospace')
    
    # Add subtitle explaining the geometry
    ax.text(0, -1.15, 
            'Poincare Disk Model: Correlation distances embedded as ultrametric tree in hyperbolic space\n'
            'Geodesics are circular arcs orthogonal to boundary | Depth <-> Radius | Hierarchy <-> Angle',
            ha='center', va='top', fontsize=10, color='#6a8a9a', style='italic')
    
    ax.set_xlim(-1.25, 1.25)
    ax.set_ylim(-1.25, 1.25)
    ax.set_aspect('equal')
    ax.axis('off')
    
    plt.tight_layout()
    return fig

# ═══════════════════════════════════════════════════════════════════════════════
# MAIN PIPELINE
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 70)
    print("  S&P 500 CORRELATION -> HYPERBOLIC GEOMETRY")
    print("  Embedding Market Structure in the Poincare Disk")
    print("=" * 70)
    print()
    
    # Step 1: Download data
    returns = download_weekly_returns(SP500_TICKERS)
    
    # Step 2: Compute correlation distance
    corr_matrix, dist_matrix = correlation_to_distance(returns)
    
    # Step 3: Build HRP tree
    Z, tree_root, node_list = build_hrp_tree(dist_matrix)
    
    # Step 4: Embed into Poincaré disk
    labels = list(dist_matrix.columns)
    positions, edges = embed_tree_to_poincare(tree_root, labels)
    
    # Step 5: Visualize
    fig = visualize_poincare_embedding(positions, edges, corr_matrix)
    
    # Save figure
    output_path = r'C:\Users\Admin\Downloads\sp500_hyperbolic_embedding.png'
    fig.savefig(output_path, dpi=200, bbox_inches='tight', 
                facecolor='#0a0a12', edgecolor='none')
    print(f"\n[OK] Saved: {output_path}")
    
    # Also create dendrogram for comparison
    fig2, ax2 = plt.subplots(figsize=(16, 8), facecolor='#0a0a12')
    ax2.set_facecolor('#0a0a12')
    
    dendrogram(Z, labels=labels, leaf_rotation=90, leaf_font_size=8,
               color_threshold=0.3, above_threshold_color='#3d5a6c',
               ax=ax2)
    
    ax2.set_title('HRP Dendrogram (Single-Linkage Ultrametric Tree)', 
                  fontsize=16, color='white', fontweight='bold')
    ax2.tick_params(colors='white')
    ax2.spines['bottom'].set_color('#2a4858')
    ax2.spines['left'].set_color('#2a4858')
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)
    
    dendro_path = r'C:\Users\Admin\Downloads\sp500_dendrogram.png'
    fig2.savefig(dendro_path, dpi=150, bbox_inches='tight',
                 facecolor='#0a0a12', edgecolor='none')
    print(f"[OK] Saved: {dendro_path}")
    
    plt.show()
    
    print("\n" + "=" * 70)
    print("  GEOMETRIC INTERPRETATION")
    print("=" * 70)
    print("""
    The Poincare disk reveals the market's hyperbolic structure:
    
    * CENTER = Root of hierarchy (most general market factor)
    * BOUNDARY = Individual assets (maximum specificity)
    * RADIUS = Hierarchical depth (distance from market factor)
    * ANGULAR SECTOR = Cluster membership (sector/industry grouping)
    
    Hyperbolic properties:
    - Volume grows exponentially toward boundary
    - Geodesics curve away from boundary (clustering effect)
    - Parallel lines diverge (no global correlation structure)
    
    Financial interpretation:
    - Nearby points = high correlation
    - Same angular sector = same factor exposure
    - Distance to center = specificity of returns
    """)

if __name__ == '__main__':
    main()
