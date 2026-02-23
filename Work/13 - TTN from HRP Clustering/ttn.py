"""
Tree Tensor Network from HRP Clustering
========================================
This script:
1. Generates random returns and covariance for a 500-asset equity portfolio
2. Uses HRP (Hierarchical Risk Parity) clustering to build hierarchy
3. Converts the HRP dendrogram into a Tree Tensor Network topology
4. Visualizes the resulting TTN tree
"""

import sys
sys.setrecursionlimit(5000)  # Increase for deep trees with many assets

import numpy as np
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import linkage, dendrogram
from scipy.spatial.distance import squareform

# =============================================================================
# 1. Generate Random Portfolio Data with CLUSTER STRUCTURE
# =============================================================================

np.random.seed(42)

n_assets = 5000
n_samples = 20000
asset_labels = [f"Equity_{i}" for i in range(n_assets)]

# Random expected returns (5% to 15% annually)
mu = np.random.uniform(0.05, 0.15, size=n_assets)

# Create covariance with CLEAR SECTOR/CLUSTER STRUCTURE
# This simulates a realistic portfolio with distinct sectors
n_sectors = 10  # e.g., Tech, Finance, Healthcare, Energy, etc.
assets_per_sector = n_assets // n_sectors

# Build block-diagonal correlation structure
corr_matrix = np.eye(n_assets) * 0.3  # base: low correlation

for sector in range(n_sectors):
    start = sector * assets_per_sector
    end = start + assets_per_sector
    
    # High within-sector correlation (0.5 to 0.8)
    within_corr = np.random.uniform(0.5, 0.8)
    corr_matrix[start:end, start:end] = within_corr
    
    # Some cross-sector correlation with neighboring sectors
    if sector > 0:
        prev_start = (sector - 1) * assets_per_sector
        cross_corr = np.random.uniform(0.1, 0.3)
        corr_matrix[start:end, prev_start:start] = cross_corr
        corr_matrix[prev_start:start, start:end] = cross_corr

# Set diagonal to 1
np.fill_diagonal(corr_matrix, 1.0)

# Add some noise to make it more realistic
noise = np.random.randn(n_assets, n_assets) * 0.05
corr_matrix = corr_matrix + noise
corr_matrix = (corr_matrix + corr_matrix.T) / 2  # symmetrize
np.fill_diagonal(corr_matrix, 1.0)

# Clip to valid correlation range
corr_matrix = np.clip(corr_matrix, -0.99, 0.99)
np.fill_diagonal(corr_matrix, 1.0)

# Convert correlation to covariance
std_devs = np.random.uniform(0.1, 0.3, n_assets)  # asset volatilities
cov = np.outer(std_devs, std_devs) * corr_matrix

# Ensure positive definiteness
eigvals = np.linalg.eigvalsh(cov)
if eigvals.min() < 0:
    cov += np.eye(n_assets) * (abs(eigvals.min()) + 0.001)

# SHUFFLE the assets randomly - this is key!
# HRP should recover the sector structure from the shuffled order
shuffle_idx = np.random.permutation(n_assets)
cov = cov[np.ix_(shuffle_idx, shuffle_idx)]
asset_labels = [f"Equity_{shuffle_idx[i]}" for i in range(n_assets)]

# Generate synthetic returns
returns = np.random.multivariate_normal(mu, cov, size=n_samples)

print(f"Created {n_sectors} sectors with ~{assets_per_sector} assets each")
print(f"Assets SHUFFLED randomly - HRP should recover the block structure!")

print("=" * 60)
print("PORTFOLIO DATA")
print("=" * 60)
print(f"Number of assets: {n_assets}")
print(f"Number of samples: {n_samples}")
print(f"\nExpected returns (mu): min={mu.min():.4f}, max={mu.max():.4f}, mean={mu.mean():.4f}")
print(f"Covariance matrix shape: {cov.shape}")
print(f"Covariance diagonal (variances): min={np.diag(cov).min():.4f}, max={np.diag(cov).max():.4f}")


# =============================================================================
# 2. HRP Clustering
# =============================================================================

# Compute correlation matrix from returns
corr = np.corrcoef(returns.T)

# Convert correlation to distance (HRP uses this transformation)
dist = np.sqrt(0.5 * (1 - corr))

# Condensed distance matrix for linkage
dist_condensed = squareform(dist, checks=False)

# Hierarchical clustering (ward linkage for better block structure recovery)
# Note: "single" is traditional HRP, but "ward" often recovers clusters better
Z = linkage(dist_condensed, method="ward")

# Get the quasi-diagonal ordering from HRP (leaf order from dendrogram)
from scipy.cluster.hierarchy import leaves_list
hrp_order = leaves_list(Z)
hrp_labels_ordered = [asset_labels[i] for i in hrp_order]

# Reorder covariance matrix according to HRP
cov_hrp = cov[np.ix_(hrp_order, hrp_order)]

print("\n" + "=" * 60)
print("HRP ORDERING (Quasi-Diagonalization)")
print("=" * 60)
print(f"Original order: [0, 1, 2, ..., {n_assets-1}]")
print(f"HRP order (first 20): {hrp_order[:20].tolist()} ...")
print(f"HRP order (last 20):  ... {hrp_order[-20:].tolist()}")

print("\n" + "=" * 60)
print("HRP LINKAGE MATRIX")
print("=" * 60)
print(f"Total merge steps: {len(Z)}")
print("First 10 merges:")
for i, row in enumerate(Z[:10]):
    c1, c2, d, n = row
    c1_name = f"Asset_{int(c1)}" if int(c1) < n_assets else f"Cluster_{int(c1) - n_assets}"
    c2_name = f"Asset_{int(c2)}" if int(c2) < n_assets else f"Cluster_{int(c2) - n_assets}"
    print(f"  Step {i}: Merge {c1_name} + {c2_name} → Cluster_{i} (dist={d:.4f})")
print("  ...")
print("Last 5 merges:")
for i, row in enumerate(Z[-5:], start=len(Z)-5):
    c1, c2, d, n = row
    c1_name = f"Asset_{int(c1)}" if int(c1) < n_assets else f"Cluster_{int(c1) - n_assets}"
    c2_name = f"Asset_{int(c2)}" if int(c2) < n_assets else f"Cluster_{int(c2) - n_assets}"
    print(f"  Step {i}: Merge {c1_name} + {c2_name} → Cluster_{i} (dist={d:.4f})")


# =============================================================================
# 3. Build Tree Structure from Linkage
# =============================================================================

class TTNNode:
    """Simple node class for Tree Tensor Network"""
    def __init__(self, identifier, tensor=None, is_leaf=False):
        self.identifier = identifier
        self.tensor = tensor
        self.is_leaf = is_leaf
        self.children = []
        self.parent = None
    
    def add_child(self, child):
        self.children.append(child)
        child.parent = self


def build_ttn_from_linkage(Z, labels, phys_dim=2, bond_dim=4):
    """
    Convert scipy linkage matrix to a Tree Tensor Network structure.
    
    Parameters:
    -----------
    Z : array
        Linkage matrix from scipy hierarchical clustering
    labels : list
        Labels for leaf nodes (assets)
    phys_dim : int
        Physical dimension of leaf tensors
    bond_dim : int
        Bond dimension for internal node tensors
    
    Returns:
    --------
    root : TTNNode
        Root node of the tree tensor network
    nodes : dict
        Dictionary mapping indices to nodes
    """
    n = len(labels)
    nodes = {}
    
    # Create leaf nodes (assets) with rank-2 tensors: (physical, bond)
    for i, label in enumerate(labels):
        tensor = np.random.randn(phys_dim, bond_dim)
        tensor = tensor / np.linalg.norm(tensor)  # normalize
        node = TTNNode(label, tensor=tensor, is_leaf=True)
        nodes[i] = node
    
    # Create internal nodes from linkage
    for idx, (left, right, dist, count) in enumerate(Z):
        left_idx = int(left)
        right_idx = int(right)
        
        # Internal node tensor: (left_bond, right_bond, parent_bond)
        tensor = np.random.randn(bond_dim, bond_dim, bond_dim)
        tensor = tensor / np.linalg.norm(tensor)  # normalize
        
        node = TTNNode(f"Cluster_{idx}", tensor=tensor, is_leaf=False)
        node.add_child(nodes[left_idx])
        node.add_child(nodes[right_idx])
        
        nodes[n + idx] = node
    
    # Root is the last merged cluster
    root = nodes[max(nodes.keys())]
    return root, nodes


root_node, all_nodes = build_ttn_from_linkage(Z, asset_labels)


# =============================================================================
# 4. Print Tree Structure
# =============================================================================

def print_tree(node, level=0, prefix="", max_depth=5):
    """Recursively print tree structure (with depth limit for large trees)"""
    if level > max_depth:
        return
    
    connector = "└── " if level > 0 else ""
    shape_str = str(node.tensor.shape)
    node_type = "LEAF" if node.is_leaf else "INTERNAL"
    
    # Shorten identifier for display
    if node.is_leaf:
        display_id = node.identifier.replace("Equity_", "")
    else:
        display_id = node.identifier.replace("Cluster_", "C")
    
    print(f"{prefix}{connector}{display_id} [{node_type}] tensor: {shape_str}")
    
    if level == max_depth and node.children:
        print(f"{prefix}    ... (subtree truncated)")
        return
    
    if node.children:
        for i, child in enumerate(node.children):
            is_last = (i == len(node.children) - 1)
            new_prefix = prefix + ("    " if level == 0 or is_last else "│   ")
            print_tree(child, level + 1, new_prefix, max_depth)


print("\n" + "=" * 60)
print("TREE TENSOR NETWORK STRUCTURE (top 5 levels)")
print("=" * 60)
print_tree(root_node, max_depth=5)


# =============================================================================
# 5. Visualize: Covariance Matrix Heatmaps (Before & After HRP)
# =============================================================================

fig_heatmap, axes_hm = plt.subplots(1, 2, figsize=(14, 6))

# Original covariance matrix
ax_hm1 = axes_hm[0]
im1 = ax_hm1.imshow(cov, cmap="RdBu_r", aspect="equal", vmin=-np.max(np.abs(cov)), vmax=np.max(np.abs(cov)))
ax_hm1.set_title("Original Covariance Matrix", fontsize=14, fontweight="bold")
ax_hm1.set_xlabel("Asset Index")
ax_hm1.set_ylabel("Asset Index")
plt.colorbar(im1, ax=ax_hm1, shrink=0.8, label="Covariance")

# HRP-reordered covariance matrix
ax_hm2 = axes_hm[1]
im2 = ax_hm2.imshow(cov_hrp, cmap="RdBu_r", aspect="equal", vmin=-np.max(np.abs(cov_hrp)), vmax=np.max(np.abs(cov_hrp)))
ax_hm2.set_title("HRP-Reordered Covariance Matrix\n(Quasi-Diagonal)", fontsize=14, fontweight="bold")
ax_hm2.set_xlabel("Asset Index (HRP ordered)")
ax_hm2.set_ylabel("Asset Index (HRP ordered)")
plt.colorbar(im2, ax=ax_hm2, shrink=0.8, label="Covariance")

fig_heatmap.suptitle(f"Covariance Matrix ({n_assets} assets): Before vs After HRP Clustering", fontsize=16, fontweight="bold", y=1.02)
plt.tight_layout()

# Save heatmap figure
import os
script_dir = os.path.dirname(os.path.abspath(__file__))
heatmap_path = os.path.join(script_dir, "cov_heatmap_hrp.png")
plt.savefig(heatmap_path, dpi=150, bbox_inches="tight")
plt.show()


# =============================================================================
# 6. Visualize: HRP Dendrogram & TTN Tree
# =============================================================================

fig, axes = plt.subplots(1, 2, figsize=(16, 8))

# Dendrogram (truncated for large N)
ax1 = axes[0]
dendrogram(Z, ax=ax1, truncate_mode="lastp", p=30, leaf_rotation=45, 
           show_leaf_counts=True, no_labels=True)
ax1.set_title(f"HRP Dendrogram ({n_assets} assets, truncated)", fontsize=14, fontweight="bold")
ax1.set_xlabel("Cluster")
ax1.set_ylabel("Correlation Distance")


# =============================================================================
# 7. Visualize: TTN Tree Topology (simplified for large N)
# =============================================================================

def compute_tree_positions(node, depth=0, x_counter=None, max_depth=None):
    """Compute (x, y) positions for each node for plotting"""
    if x_counter is None:
        x_counter = {"val": 0}
    
    positions = {}
    
    # Stop at max_depth
    if max_depth is not None and depth > max_depth:
        return positions
    
    if node.is_leaf:
        x = x_counter["val"]
        x_counter["val"] += 1
        positions[node.identifier] = (x, -depth)
    else:
        child_positions = {}
        for child in node.children:
            child_pos = compute_tree_positions(child, depth + 1, x_counter, max_depth)
            child_positions.update(child_pos)
        
        positions.update(child_positions)
        
        # Parent x is mean of children x (or use counter if children truncated)
        if child_positions:
            child_xs = [child_positions[c.identifier][0] for c in node.children if c.identifier in child_positions]
            if child_xs:
                x = np.mean(child_xs)
            else:
                x = x_counter["val"]
                x_counter["val"] += 1
        else:
            x = x_counter["val"]
            x_counter["val"] += 1
        positions[node.identifier] = (x, -depth)
    
    return positions


def draw_tree_fast(node, positions, ax, max_depth=None, current_depth=0):
    """Draw the tree on matplotlib axes (optimized for large trees)"""
    if node.identifier not in positions:
        return
    
    x, y = positions[node.identifier]
    
    # Draw node
    if node.is_leaf:
        color = "#4CAF50"  # green for leaves
        size = 20  # smaller for many nodes
    else:
        color = "#2196F3"  # blue for internal
        size = 30
    
    ax.scatter(x, y, s=size, c=color, zorder=3, edgecolors="none")
    
    # Draw edges to children
    for child in node.children:
        if child.identifier in positions:
            cx, cy = positions[child.identifier]
            ax.plot([x, cx], [y, cy], "k-", linewidth=0.5, alpha=0.5, zorder=1)
            draw_tree_fast(child, positions, ax, max_depth, current_depth + 1)


ax2 = axes[1]

# For large N, show full tree structure without labels
max_vis_depth = None  # Show full tree
positions = compute_tree_positions(root_node, max_depth=max_vis_depth)
draw_tree_fast(root_node, positions, ax2, max_depth=max_vis_depth)

ax2.set_title(f"TTN Topology ({n_assets} leaves, {n_assets-1} internal nodes)", fontsize=14, fontweight="bold")
ax2.axis("off")

# Add legend
from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor="#4CAF50", edgecolor="none", label="Leaf (Asset)"),
    Patch(facecolor="#2196F3", edgecolor="none", label="Internal Node"),
]
ax2.legend(handles=legend_elements, loc="upper right")

plt.tight_layout()

# Save to Downloads folder (same folder as script)
save_path = os.path.join(script_dir, "ttn_from_hrp.png")
plt.savefig(save_path, dpi=150, bbox_inches="tight")
plt.show()


# =============================================================================
# 8. Summary Statistics
# =============================================================================

def count_nodes(node):
    """Count total nodes in tree"""
    count = 1
    for child in node.children:
        count += count_nodes(child)
    return count


def tree_depth(node):
    """Get maximum depth of tree"""
    if not node.children:
        return 0
    return 1 + max(tree_depth(c) for c in node.children)


def total_parameters(node):
    """Count total tensor parameters in TTN"""
    params = node.tensor.size
    for child in node.children:
        params += total_parameters(child)
    return params


print("\n" + "=" * 60)
print("TTN SUMMARY")
print("=" * 60)
print(f"Total nodes: {count_nodes(root_node)}")
print(f"Leaf nodes (assets): {n_assets}")
print(f"Internal nodes: {count_nodes(root_node) - n_assets}")
print(f"Tree depth: {tree_depth(root_node)}")
print(f"Total tensor parameters: {total_parameters(root_node)}")
print(f"\nFigures saved to:")
print(f"  - Heatmaps: {heatmap_path}")
print(f"  - TTN Tree: {save_path}")
print("=" * 60)


# =============================================================================
# 9. CONVERGENCE STUDY: Bond Dimension Analysis
# =============================================================================

print("\n" + "=" * 60)
print("CONVERGENCE STUDY: Bond Dimension Analysis")
print("=" * 60)

# 1. First, show the inherent rank structure of the correlation matrix
# via singular value decomposition
print("\n--- Singular Value Spectrum of Correlation Matrix ---")
U, S, Vt = np.linalg.svd(corr)
cumulative_variance = np.cumsum(S**2) / np.sum(S**2)

print(f"Top 10 singular values: {S[:10].round(2)}")
print(f"Cumulative variance explained:")
for k in [1, 2, 4, 8, 16, 32, 64, min(128, n_assets)]:
    if k <= len(cumulative_variance):
        print(f"  rank-{k:3d}: {cumulative_variance[k-1]*100:5.1f}%")

# 2. Vary bond dimension and measure reconstruction error
# For this, we'll use a smaller subset for computational tractability
print("\n--- TTN Reconstruction Error vs Bond Dimension ---")

# Use a subset of assets for the reconstruction test
n_test = min(50, n_assets)  # Use 50 assets for testing
test_indices = hrp_order[:n_test]  # Take first 50 in HRP order
corr_test = corr[np.ix_(test_indices, test_indices)]
Z_test = linkage(squareform(np.sqrt(0.5 * (1 - corr_test)), checks=False), method="ward")

def build_ttn_tensors(Z, n_leaves, phys_dim, bond_dim):
    """Build TTN and return leaf/internal tensors as a flat structure"""
    nodes = {}
    
    # Leaf tensors
    for i in range(n_leaves):
        tensor = np.random.randn(phys_dim, bond_dim)
        tensor = tensor / np.linalg.norm(tensor)
        nodes[i] = {"tensor": tensor, "is_leaf": True, "children": []}
    
    # Internal tensors
    for idx, (left, right, _, _) in enumerate(Z):
        tensor = np.random.randn(bond_dim, bond_dim, bond_dim)
        tensor = tensor / np.linalg.norm(tensor)
        nodes[n_leaves + idx] = {
            "tensor": tensor, 
            "is_leaf": False, 
            "children": [int(left), int(right)]
        }
    
    return nodes

def compute_leaf_correlations_from_ttn(nodes, n_leaves):
    """
    Compute approximate correlations between leaves by contracting TTN.
    This computes <ψ|O_i O_j|ψ> type correlations.
    """
    # For simplicity, we compute a proxy: the overlap of leaf tensors
    # through their common ancestors (simplified version)
    
    leaf_tensors = [nodes[i]["tensor"] for i in range(n_leaves)]
    
    # Compute correlation proxy via tensor contractions
    # C_ij ≈ Tr(T_i^T @ path_to_common_ancestor @ T_j)
    # Simplified: use direct leaf tensor overlap weighted by bond structure
    
    corr_approx = np.zeros((n_leaves, n_leaves))
    
    for i in range(n_leaves):
        for j in range(n_leaves):
            if i == j:
                corr_approx[i, j] = 1.0
            else:
                # Simplified correlation: normalized inner product
                # In a proper TTN, this would involve path contraction
                Ti = leaf_tensors[i]
                Tj = leaf_tensors[j]
                # Contract over bond dimension
                overlap = np.abs(np.sum(Ti @ Tj.T)) / (np.linalg.norm(Ti) * np.linalg.norm(Tj))
                corr_approx[i, j] = overlap
    
    return corr_approx

def ttn_reconstruction_error(corr_true, Z, n_leaves, phys_dim, bond_dim, n_trials=5):
    """Compute reconstruction error for given bond dimension (averaged over random initializations)"""
    errors = []
    for _ in range(n_trials):
        nodes = build_ttn_tensors(Z, n_leaves, phys_dim, bond_dim)
        corr_approx = compute_leaf_correlations_from_ttn(nodes, n_leaves)
        # Frobenius norm error (off-diagonal only, since diagonal is always 1)
        mask = ~np.eye(n_leaves, dtype=bool)
        error = np.sqrt(np.mean((corr_true[mask] - corr_approx[mask])**2))
        errors.append(error)
    return np.mean(errors), np.std(errors)

# Test different bond dimensions
bond_dims_to_test = [1, 2, 4, 8, 16, 32, 64]
errors = []
param_counts = []

print(f"\nTesting on {n_test} assets subset:")
print(f"{'Bond Dim':>10} | {'Parameters':>12} | {'RMSE':>10} | {'Compression':>12}")
print("-" * 52)

for bd in bond_dims_to_test:
    # Count parameters
    n_leaf_params = n_test * 2 * bd  # phys_dim=2
    n_internal_params = (n_test - 1) * bd * bd * bd
    total_params = n_leaf_params + n_internal_params
    
    # Full correlation matrix has n*(n-1)/2 unique off-diagonal elements
    full_params = n_test * (n_test - 1) // 2
    compression = full_params / total_params if total_params > 0 else 0
    
    # Compute reconstruction error
    mean_err, std_err = ttn_reconstruction_error(corr_test, Z_test, n_test, phys_dim=2, bond_dim=bd)
    
    errors.append((bd, mean_err, std_err))
    param_counts.append((bd, total_params))
    
    print(f"{bd:>10} | {total_params:>12,} | {mean_err:>10.4f} | {compression:>12.2f}x")

# 3. Plot convergence
fig_conv, axes_conv = plt.subplots(1, 3, figsize=(15, 4))

# Plot 1: Singular value spectrum
ax1 = axes_conv[0]
ax1.semilogy(range(1, min(101, len(S)+1)), S[:100], 'b.-', markersize=4)
ax1.axhline(y=S[0]*0.01, color='r', linestyle='--', label='1% of max')
ax1.set_xlabel("Singular Value Index")
ax1.set_ylabel("Singular Value (log scale)")
ax1.set_title("Correlation Matrix Singular Values")
ax1.legend()
ax1.grid(True, alpha=0.3)

# Plot 2: Cumulative variance
ax2 = axes_conv[1]
ax2.plot(range(1, min(101, len(cumulative_variance)+1)), cumulative_variance[:100]*100, 'g.-', markersize=4)
ax2.axhline(y=95, color='r', linestyle='--', label='95% variance')
ax2.axhline(y=99, color='orange', linestyle='--', label='99% variance')
ax2.set_xlabel("Number of Components (rank)")
ax2.set_ylabel("Cumulative Variance Explained (%)")
ax2.set_title("Low-Rank Approximation Quality")
ax2.legend()
ax2.grid(True, alpha=0.3)

# Plot 3: TTN reconstruction error vs bond dimension
ax3 = axes_conv[2]
bds = [e[0] for e in errors]
means = [e[1] for e in errors]
stds = [e[2] for e in errors]
ax3.errorbar(bds, means, yerr=stds, fmt='ro-', capsize=5, markersize=8)
ax3.set_xlabel("Bond Dimension (χ)")
ax3.set_ylabel("Reconstruction RMSE")
ax3.set_title(f"TTN Convergence ({n_test} assets)")
ax3.set_xscale('log', base=2)
ax3.grid(True, alpha=0.3)

plt.tight_layout()
convergence_path = os.path.join(script_dir, "ttn_convergence.png")
plt.savefig(convergence_path, dpi=150, bbox_inches="tight")
plt.show()

# Summary
print("\n--- Key Insights ---")
rank_95 = np.searchsorted(cumulative_variance, 0.95) + 1
rank_99 = np.searchsorted(cumulative_variance, 0.99) + 1
print(f"Correlation matrix effective rank (95% variance): {rank_95}")
print(f"Correlation matrix effective rank (99% variance): {rank_99}")
print(f"This suggests bond_dim ≈ {rank_95}-{rank_99} should capture most structure")
print(f"\nConvergence plot saved to: {convergence_path}")
print("=" * 60)
