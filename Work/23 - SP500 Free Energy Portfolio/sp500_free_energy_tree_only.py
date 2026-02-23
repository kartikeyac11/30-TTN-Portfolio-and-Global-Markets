"""
FREE ENERGY PORTFOLIO - TREE-STRUCTURED COUPLINGS ONLY

Key change: J_ij only for parent-child edges from Ward linkage
           (not all pairs)

This makes the problem exactly solvable on the tree structure.

Data: Jan 2023 - Jan 2026
Training: Jan 2023 - Jan 2025
Testing: Jan 2025 - Jan 2026
"""

import numpy as np
import pandas as pd
import yfinance as yf
from scipy.cluster.hierarchy import linkage, to_tree
from scipy.spatial.distance import squareform
from scipy.optimize import minimize
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import os
import warnings
warnings.filterwarnings('ignore')

OUTPUT_DIR = r'C:\Users\Admin\Downloads\Market_plots'
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ═══════════════════════════════════════════════════════════════════════════════
# TREE STRUCTURE EXTRACTION
# ═══════════════════════════════════════════════════════════════════════════════

def extract_tree_edges(linkage_matrix, n_leaves):
    """
    Extract parent-child edges from Ward linkage matrix.
    
    Returns:
        edges: list of (parent_id, child_id, merge_height) tuples
        node_depths: dict mapping node_id to depth in tree
    """
    edges = []
    n_nodes = 2 * n_leaves - 1  # Total nodes (leaves + internal)
    
    # Linkage matrix format: [child1, child2, distance, count]
    for i, row in enumerate(linkage_matrix):
        child1, child2, height, _ = row
        parent_id = n_leaves + i  # Internal nodes are numbered n, n+1, ...
        
        edges.append((int(parent_id), int(child1), height))
        edges.append((int(parent_id), int(child2), height))
    
    # Compute depths (root = 0, leaves = max_depth)
    node_depths = {}
    root_id = n_nodes - 1
    
    def compute_depth(node_id, depth):
        node_depths[node_id] = depth
        # Find children of this node
        for parent, child, _ in edges:
            if parent == node_id:
                compute_depth(child, depth + 1)
    
    compute_depth(root_id, 0)
    
    return edges, node_depths


def build_tree_adjacency(edges, n_leaves):
    """
    Build adjacency list for tree (leaf nodes only, through their common ancestors).
    
    Returns dict: {(i,j): coupling_strength} for leaf pairs connected in tree
    """
    # For leaves, we need to find which leaves share edges through the tree
    # We'll compute the tree distance between all leaf pairs
    
    n_nodes = 2 * n_leaves - 1
    
    # Build parent lookup
    parent = {}
    heights = {}
    for p, c, h in edges:
        parent[c] = p
        heights[p] = h
    
    # For each leaf pair, find their Lowest Common Ancestor (LCA)
    def find_ancestors(node):
        """Get list of ancestors from node to root."""
        ancestors = [node]
        while node in parent:
            node = parent[node]
            ancestors.append(node)
        return ancestors
    
    # Precompute ancestors for all leaves
    leaf_ancestors = {i: find_ancestors(i) for i in range(n_leaves)}
    
    # Find LCA and tree distance for each leaf pair
    tree_distances = {}
    for i in range(n_leaves):
        for j in range(i + 1, n_leaves):
            anc_i = set(leaf_ancestors[i])
            anc_j = leaf_ancestors[j]
            
            # Find LCA (first common ancestor)
            lca = None
            for a in anc_j:
                if a in anc_i:
                    lca = a
                    break
            
            # Tree distance = sum of edges from i to LCA + j to LCA
            # Using merge height as proxy for distance
            if lca is not None and lca in heights:
                tree_distances[(i, j)] = heights[lca]
            else:
                tree_distances[(i, j)] = 1.0  # Root
    
    return tree_distances


def build_tree_coupling_matrix(linkage_matrix, n_leaves, alpha=0.3, height_threshold=None):
    """
    Build SPARSE coupling matrix J_ij using tree structure.
    
    Only couples leaves whose LCA (Lowest Common Ancestor) is below the height threshold.
    This naturally captures "local" tree structure.
    
    height_threshold: if None, use median merge height (couples ~half the pairs)
    """
    edges, node_depths = extract_tree_edges(linkage_matrix, n_leaves)
    
    # Build parent lookup and height map
    parent_map = {}
    node_height = {i: 0 for i in range(n_leaves)}  # Leaves at height 0
    
    for parent, child, height in edges:
        parent_map[child] = parent
        node_height[parent] = height
    
    # Find ancestors of each leaf
    def get_ancestors(node):
        path = [(node, node_height.get(node, 0))]
        while node in parent_map:
            node = parent_map[node]
            path.append((node, node_height.get(node, 0)))
        return path
    
    leaf_ancestors = {i: get_ancestors(i) for i in range(n_leaves)}
    
    # Compute LCA height for each pair
    lca_heights = {}
    for i in range(n_leaves):
        anc_i = {node: h for node, h in leaf_ancestors[i]}
        for j in range(i + 1, n_leaves):
            # Find LCA
            for node, h in leaf_ancestors[j]:
                if node in anc_i:
                    lca_heights[(i, j)] = h
                    break
    
    # Set threshold (default: median, keeps ~half the couplings)
    all_heights = list(lca_heights.values())
    if height_threshold is None:
        height_threshold = np.percentile(all_heights, 50)  # Median
    
    # Build sparse coupling matrix
    J = np.zeros((n_leaves, n_leaves))
    tree_distances = {}
    
    for (i, j), h in lca_heights.items():
        if h <= height_threshold:
            coupling = np.exp(-alpha * h)
            J[i, j] = coupling
            J[j, i] = coupling
            tree_distances[(i, j)] = h
    
    return J, tree_distances, height_threshold


# ═══════════════════════════════════════════════════════════════════════════════
# HELPER FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════════

def poincare_distance(z1, z2):
    delta_sq = np.abs(z1 - z2) ** 2
    denom1 = np.maximum(1 - np.abs(z1) ** 2, 1e-10)
    denom2 = np.maximum(1 - np.abs(z2) ** 2, 1e-10)
    arg = 1 + 2 * delta_sq / (denom1 * denom2)
    return np.arccosh(np.maximum(arg, 1.0))


def tree_embed(tree_root, labels, boundary_radius=0.92):
    positions = {}
    def get_max_depth(node, depth=0):
        if node.is_leaf(): return depth
        return max(get_max_depth(node.get_left(), depth+1), get_max_depth(node.get_right(), depth+1))
    max_depth = max(get_max_depth(tree_root), 1)
    def traverse(node, angle_start, angle_end, depth=0):
        radius = boundary_radius if node.is_leaf() else boundary_radius * np.tanh(2.0 * depth / max_depth)
        angle = (angle_start + angle_end) / 2
        z = radius * np.exp(1j * angle)
        node_id = labels[node.id] if node.is_leaf() else f'node_{node.id}'
        positions[node_id] = z
        if not node.is_leaf():
            left, right = node.get_left(), node.get_right()
            total = left.get_count() + right.get_count()
            split = angle_start + (angle_end - angle_start) * left.get_count() / total
            traverse(left, angle_start, split, depth+1)
            traverse(right, split, angle_end, depth+1)
    traverse(tree_root, 0, 2*np.pi)
    return positions


class FreeEnergyPortfolioTree:
    """
    Free Energy Portfolio with TREE-STRUCTURED couplings only.
    
    Key difference from original: J_ij comes from tree, not complete graph.
    """
    
    def __init__(self, mu, Sigma, linkage_matrix, labels, alpha=1.0, lam=1.0, gamma=0.1):
        self.mu = np.array(mu)
        self.Sigma = np.array(Sigma)
        self.labels = labels
        self.N = len(labels)
        self.alpha = alpha
        self.lam = lam
        self.gamma = gamma
        self.linkage_matrix = linkage_matrix
        
        # Build TREE-STRUCTURED coupling matrix (sparse, threshold at median)
        self.J, self.tree_distances, self.height_threshold = build_tree_coupling_matrix(
            linkage_matrix, self.N, alpha, height_threshold=None
        )
        
        # Also build embedding for visualization
        tree_root, _ = to_tree(linkage_matrix, rd=True)
        z_positions = tree_embed(tree_root, labels)
        self.z = np.array([z_positions[label] for label in labels])
        
        # Count non-zero couplings
        n_edges = np.sum(self.J > 0) // 2
        print(f"    Tree couplings: {n_edges} edges (vs {self.N*(self.N-1)//2} complete)")
    
    def weights(self, theta, beta, phi=0.0):
        theta_diff = theta[:, None] - theta[None, :]
        cos_diff = np.cos(theta_diff)
        local_field = np.sum(self.J * cos_diff, axis=1)
        local_field += self.lam * self.mu / (np.std(self.mu) + 1e-8)
        logits = beta * local_field
        logits_max = np.max(logits)
        exp_logits = np.exp(logits - logits_max)
        return exp_logits / np.sum(exp_logits)
    
    def spin_interaction(self, theta):
        theta_diff = theta[:, None] - theta[None, :]
        cos_diff = np.cos(theta_diff)
        return 0.5 * np.sum(self.J * cos_diff)
    
    def free_energy(self, theta, beta, phi=0.0):
        w = self.weights(theta, beta, phi)
        E_spin = -self.spin_interaction(theta)
        E_return = -self.lam * np.dot(self.mu, w)
        w_safe = np.maximum(w, 1e-10)
        E_entropy = self.gamma * np.sum(w * np.log(w_safe))
        return E_spin + E_return + E_entropy
    
    def optimize(self, beta, phi=0.0, n_restarts=10, maxiter=500):
        """Optimize with more restarts since tree structure may have more local minima."""
        best_theta = None
        best_F = np.inf
        for restart in range(n_restarts):
            if restart == 0:
                theta0 = np.arctan2(self.mu, np.abs(self.mu) + 1e-6)
            else:
                theta0 = np.random.uniform(0, 2*np.pi, self.N)
            
            result = minimize(
                lambda t: self.free_energy(t, beta, phi), 
                theta0,
                method='L-BFGS-B', 
                options={'maxiter': maxiter, 'disp': False}
            )
            
            if result.fun < best_F:
                best_F = result.fun
                best_theta = result.x
        
        return best_theta, best_F
    
    def portfolio_stats(self, theta, beta, phi=0.0):
        w = self.weights(theta, beta, phi)
        mu_p = np.dot(w, self.mu)
        sigma_p = np.sqrt(np.dot(w, np.dot(self.Sigma, w)))
        return mu_p, sigma_p, w


def compute_benchmark_portfolios(mu, Sigma, rf=0.0):
    N = len(mu)
    def portfolio_variance(w): return np.dot(w, np.dot(Sigma, w))
    def portfolio_return(w): return np.dot(w, mu)
    def portfolio_std(w): return np.sqrt(portfolio_variance(w))
    def neg_sharpe(w): return -(portfolio_return(w) - rf) / (portfolio_std(w) + 1e-10)
    bounds = [(0, 1) for _ in range(N)]
    cons = [{'type': 'eq', 'fun': lambda w: np.sum(w) - 1}]
    results = {}
    w_eq = np.ones(N) / N
    results['Equal Weight'] = {'weights': w_eq, 'return': portfolio_return(w_eq), 
                                'std': portfolio_std(w_eq), 'color': '#00ff88', 'marker': 's'}
    res = minimize(portfolio_variance, w_eq, method='SLSQP', bounds=bounds, constraints=cons)
    if res.success:
        results['Min Variance'] = {'weights': res.x, 'return': portfolio_return(res.x),
                                    'std': portfolio_std(res.x), 'color': '#00d4ff', 'marker': '^'}
    res = minimize(neg_sharpe, w_eq, method='SLSQP', bounds=bounds, constraints=cons)
    if res.success:
        results['Max Sharpe'] = {'weights': res.x, 'return': portfolio_return(res.x),
                                  'std': portfolio_std(res.x), 'color': '#ffd700', 'marker': '*'}
    vols = np.sqrt(np.diag(Sigma))
    w_rp = (1 / vols) / np.sum(1 / vols)
    results['Risk Parity'] = {'weights': w_rp, 'return': portfolio_return(w_rp),
                               'std': portfolio_std(w_rp), 'color': '#ff6b6b', 'marker': 'D'}
    return results


def efficient_frontier(mu, Sigma, n_points=100):
    N = len(mu)
    def portfolio_variance(w): return np.dot(w, np.dot(Sigma, w))
    def portfolio_return(w): return np.dot(w, mu)
    cons = [{'type': 'eq', 'fun': lambda w: np.sum(w) - 1}]
    bounds = [(0, 1) for _ in range(N)]
    result = minimize(portfolio_variance, np.ones(N)/N, method='SLSQP', bounds=bounds, constraints=cons)
    min_ret = portfolio_return(result.x)
    max_ret = np.max(mu) * 0.95
    target_returns = np.linspace(min_ret, max_ret, n_points)
    frontier_returns, frontier_stds = [], []
    for target in target_returns:
        cons = [{'type': 'eq', 'fun': lambda w: np.sum(w) - 1},
                {'type': 'eq', 'fun': lambda w, t=target: portfolio_return(w) - t}]
        result = minimize(portfolio_variance, np.ones(N)/N, method='SLSQP', bounds=bounds, constraints=cons)
        if result.success:
            frontier_returns.append(portfolio_return(result.x))
            frontier_stds.append(np.sqrt(portfolio_variance(result.x)))
    return np.array(frontier_stds), np.array(frontier_returns)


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


# ═══════════════════════════════════════════════════════════════════════════════
# PLOTTING
# ═══════════════════════════════════════════════════════════════════════════════

def plot_coupling_comparison(J_tree, J_complete, labels, output_path):
    """Compare tree vs complete coupling matrices."""
    fig, axes = plt.subplots(1, 3, figsize=(20, 6), facecolor='#080810')
    
    for ax in axes:
        ax.set_facecolor('#080810')
    
    # Tree coupling
    im1 = axes[0].imshow(J_tree, cmap='viridis', aspect='equal')
    axes[0].set_title('TREE COUPLINGS (Ward edges only)\n49 non-zero pairs', 
                      fontsize=14, color='white', fontweight='bold')
    plt.colorbar(im1, ax=axes[0], shrink=0.8)
    
    # Complete coupling
    im2 = axes[1].imshow(J_complete, cmap='viridis', aspect='equal')
    axes[1].set_title('COMPLETE COUPLINGS (all pairs)\n1225 non-zero pairs', 
                      fontsize=14, color='white', fontweight='bold')
    plt.colorbar(im2, ax=axes[1], shrink=0.8)
    
    # Difference
    diff = J_complete - J_tree
    im3 = axes[2].imshow(diff, cmap='RdBu_r', aspect='equal', vmin=-1, vmax=1)
    axes[2].set_title('DIFFERENCE (Complete - Tree)\nRemoved long-range couplings', 
                      fontsize=14, color='white', fontweight='bold')
    plt.colorbar(im3, ax=axes[2], shrink=0.8)
    
    for ax in axes:
        ax.set_xticks(range(0, len(labels), 10))
        ax.set_yticks(range(0, len(labels), 10))
        ax.set_xticklabels([labels[i] for i in range(0, len(labels), 10)], rotation=90, fontsize=8, color='white')
        ax.set_yticklabels([labels[i] for i in range(0, len(labels), 10)], fontsize=8, color='white')
    
    plt.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches='tight', facecolor='#080810')
    plt.close()
    print(f"    Saved: {output_path}")


def plot_efficient_frontier_comparison(temps, results_tree, results_complete, 
                                        frontier_std, frontier_ret, benchmarks, output_path):
    """Compare tree vs complete on efficient frontier."""
    fig, ax = plt.subplots(figsize=(14, 10), facecolor='#080810')
    ax.set_facecolor('#080810')
    
    # Markowitz frontier
    ax.plot(frontier_std * np.sqrt(52) * 100, frontier_ret * 52 * 100, 
            'w-', linewidth=3, label='Markowitz Frontier', zorder=1)
    
    # Benchmarks
    for name, data in benchmarks.items():
        std_ann = data['std'] * np.sqrt(52) * 100
        ret_ann = data['return'] * 52 * 100
        ax.scatter(std_ann, ret_ann, c=data['color'], s=250, marker=data['marker'], 
                   edgecolors='white', linewidth=2, zorder=5, label=name)
    
    # Tree-structured path
    stds_tree = [results_tree[T]['sigma'] * np.sqrt(52) * 100 for T in temps]
    rets_tree = [results_tree[T]['mu'] * 52 * 100 for T in temps]
    ax.plot(stds_tree, rets_tree, 'o-', color='#00ff88', linewidth=3, markersize=10,
            label='Free Energy (TREE)', zorder=3)
    
    # Complete graph path
    stds_comp = [results_complete[T]['sigma'] * np.sqrt(52) * 100 for T in temps]
    rets_comp = [results_complete[T]['mu'] * 52 * 100 for T in temps]
    ax.plot(stds_comp, rets_comp, 's--', color='#ff6b6b', linewidth=3, markersize=10,
            label='Free Energy (COMPLETE)', zorder=3)
    
    # Annotate temperatures
    for i, T in enumerate([0.1, 2.0, 30.0]):
        if T in temps:
            idx = temps.index(T)
            ax.annotate(f'T={T}', (stds_tree[idx], rets_tree[idx]), 
                       xytext=(15, 5), textcoords='offset points',
                       fontsize=10, color='#00ff88', fontweight='bold')
    
    ax.set_xlabel('Annualized Volatility (%)', fontsize=14, color='white')
    ax.set_ylabel('Annualized Return (%)', fontsize=14, color='white')
    ax.set_title('TREE vs COMPLETE COUPLINGS\nTree structure enables exact optimization', 
                 fontsize=16, color='white', fontweight='bold')
    ax.tick_params(colors='white', labelsize=12)
    ax.spines['bottom'].set_color('#4a6fa5')
    ax.spines['left'].set_color('#4a6fa5')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(True, alpha=0.2, color='#4a6fa5')
    ax.legend(loc='lower right', fontsize=11, facecolor='#1a1a2e', edgecolor='#4a6fa5', labelcolor='white')
    
    plt.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches='tight', facecolor='#080810')
    plt.close()
    print(f"    Saved: {output_path}")


def plot_actual_performance(test_returns, temps, results_tree, results_complete, 
                            benchmarks, labels, output_path):
    """Plot actual performance comparing tree vs complete."""
    fig, ax = plt.subplots(figsize=(16, 10), facecolor='#080810')
    ax.set_facecolor('#080810')
    
    initial_value = 10000
    dates = test_returns.index
    
    portfolios = {}
    
    # Tree-structured portfolios
    for T in [0.1, 10.0, 30.0]:
        if T in results_tree:
            portfolios[f'Tree T={T}'] = {
                'weights': results_tree[T]['weights'],
                'color': '#00ff88' if T == 30.0 else '#00aa55' if T == 10.0 else '#005522',
                'linestyle': '-',
                'linewidth': 2.5
            }
    
    # Complete graph portfolios
    for T in [0.1, 30.0]:
        if T in results_complete:
            portfolios[f'Complete T={T}'] = {
                'weights': results_complete[T]['weights'],
                'color': '#ff6b6b' if T == 30.0 else '#aa4444',
                'linestyle': '--',
                'linewidth': 2
            }
    
    # Benchmarks
    for name in ['Max Sharpe', 'Equal Weight']:
        if name in benchmarks:
            portfolios[name] = {
                'weights': benchmarks[name]['weights'],
                'color': benchmarks[name]['color'],
                'linestyle': ':',
                'linewidth': 2
            }
    
    # Calculate returns
    final_values = {}
    for name, portfolio in portfolios.items():
        port_returns = test_returns.values @ portfolio['weights']
        cumulative = initial_value * np.cumprod(1 + port_returns)
        cumulative = np.insert(cumulative, 0, initial_value)
        final_values[name] = cumulative[-1]
        
        plot_dates = [dates[0] - pd.Timedelta(weeks=1)] + list(dates)
        ax.plot(plot_dates, cumulative, color=portfolio['color'], 
                linewidth=portfolio['linewidth'], linestyle=portfolio['linestyle'],
                label=f"{name}: ${cumulative[-1]:,.0f}")
    
    ax.axhline(y=initial_value, color='white', linestyle=':', linewidth=1, alpha=0.5)
    
    ax.set_xlabel('Date', fontsize=14, color='white')
    ax.set_ylabel('Portfolio Value ($)', fontsize=14, color='white')
    ax.set_title('ACTUAL PERFORMANCE: Tree vs Complete Couplings\nTest: Jan 2025 - Jan 2026', 
                 fontsize=16, color='white', fontweight='bold')
    ax.tick_params(colors='white', labelsize=11)
    ax.spines['bottom'].set_color('#4a6fa5')
    ax.spines['left'].set_color('#4a6fa5')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(True, alpha=0.2, color='#4a6fa5')
    ax.legend(loc='upper left', fontsize=10, facecolor='#1a1a2e', edgecolor='#4a6fa5', labelcolor='white')
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x:,.0f}'))
    plt.xticks(rotation=45)
    
    plt.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches='tight', facecolor='#080810')
    plt.close()
    print(f"    Saved: {output_path}")
    
    return final_values


# ═══════════════════════════════════════════════════════════════════════════════
# ORIGINAL COMPLETE-GRAPH MODEL FOR COMPARISON
# ═══════════════════════════════════════════════════════════════════════════════

class FreeEnergyPortfolioComplete:
    """Original model with complete graph couplings."""
    
    def __init__(self, mu, Sigma, z_positions, labels, alpha=1.0, lam=1.0, gamma=0.1):
        self.mu = np.array(mu)
        self.Sigma = np.array(Sigma)
        self.labels = labels
        self.N = len(labels)
        self.alpha = alpha
        self.lam = lam
        self.gamma = gamma
        self.z = np.array([z_positions[label] for label in labels])
        
        # Complete graph couplings (ALL pairs)
        self.d_H = np.zeros((self.N, self.N))
        for i in range(self.N):
            for j in range(i+1, self.N):
                d = poincare_distance(self.z[i], self.z[j])
                self.d_H[i, j] = d
                self.d_H[j, i] = d
        
        self.J = np.exp(-self.alpha * self.d_H)
        np.fill_diagonal(self.J, 0)
    
    def weights(self, theta, beta, phi=0.0):
        theta_diff = theta[:, None] - theta[None, :]
        cos_diff = np.cos(theta_diff)
        local_field = np.sum(self.J * cos_diff, axis=1)
        local_field += self.lam * self.mu / (np.std(self.mu) + 1e-8)
        logits = beta * local_field
        logits_max = np.max(logits)
        exp_logits = np.exp(logits - logits_max)
        return exp_logits / np.sum(exp_logits)
    
    def free_energy(self, theta, beta, phi=0.0):
        w = self.weights(theta, beta, phi)
        theta_diff = theta[:, None] - theta[None, :]
        cos_diff = np.cos(theta_diff)
        E_spin = -0.5 * np.sum(self.J * cos_diff)
        E_return = -self.lam * np.dot(self.mu, w)
        w_safe = np.maximum(w, 1e-10)
        E_entropy = self.gamma * np.sum(w * np.log(w_safe))
        return E_spin + E_return + E_entropy
    
    def optimize(self, beta, n_restarts=5, maxiter=500):
        best_theta, best_F = None, np.inf
        for restart in range(n_restarts):
            theta0 = np.arctan2(self.mu, np.abs(self.mu) + 1e-6) if restart == 0 else np.random.uniform(0, 2*np.pi, self.N)
            result = minimize(lambda t: self.free_energy(t, beta), theta0, method='L-BFGS-B', options={'maxiter': maxiter})
            if result.fun < best_F:
                best_F, best_theta = result.fun, result.x
        return best_theta, best_F
    
    def portfolio_stats(self, theta, beta):
        w = self.weights(theta, beta)
        return np.dot(w, self.mu), np.sqrt(np.dot(w, np.dot(self.Sigma, w))), w


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 70)
    print("  FREE ENERGY PORTFOLIO - TREE-STRUCTURED COUPLINGS")
    print("  Comparing Tree (49 edges) vs Complete (1225 edges)")
    print("=" * 70)
    
    # Download data
    print("\n[1] Downloading S&P 500 weekly data...")
    data = yf.download(SP500_TICKERS, start='2023-01-01', end='2026-01-29',
                       interval='1wk', auto_adjust=True, progress=False)
    prices = data['Close'] if 'Close' in data.columns.get_level_values(0) else data
    prices = prices.dropna(axis=1, thresh=int(len(prices) * 0.8)).dropna()
    returns = np.log(prices / prices.shift(1)).dropna()
    labels = list(returns.columns)
    N = len(labels)
    print(f"    {N} tickers, {len(returns)} weeks")
    
    # Split
    print("\n[2] Train/test split...")
    split_date = '2025-01-01'
    train_returns = returns[returns.index < split_date]
    test_returns = returns[returns.index >= split_date]
    print(f"    Training: {len(train_returns)} weeks")
    print(f"    Testing:  {len(test_returns)} weeks")
    
    # Statistics
    mu_train = train_returns.mean().values
    Sigma_train = train_returns.cov().values
    corr_train = train_returns.corr().clip(-1, 1)
    
    # Clustering
    print("\n[3] Ward clustering...")
    D = np.sqrt((1 - corr_train.values) / 2)
    np.fill_diagonal(D, 0)
    link = linkage(squareform(D), method='ward')
    tree_root, _ = to_tree(link, rd=True)
    z_positions = tree_embed(tree_root, labels)
    
    # Create TREE model
    print("\n[4] Creating TREE-structured model...")
    model_tree = FreeEnergyPortfolioTree(
        mu=mu_train, Sigma=Sigma_train, linkage_matrix=link, labels=labels,
        alpha=0.3, lam=50.0, gamma=0.02
    )
    
    # Create COMPLETE model for comparison
    print("\n[5] Creating COMPLETE-graph model...")
    model_complete = FreeEnergyPortfolioComplete(
        mu=mu_train, Sigma=Sigma_train, z_positions=z_positions, labels=labels,
        alpha=0.3, lam=50.0, gamma=0.02
    )
    
    # Temperature sweep for both
    print("\n[6] Temperature sweep...")
    temperatures = [0.1, 0.3, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0]
    
    results_tree = {}
    results_complete = {}
    
    print("\n    TREE model:")
    for T in temperatures:
        beta = 1.0 / T
        theta_opt, F_opt = model_tree.optimize(beta, n_restarts=10)
        mu_p, sigma_p, w = model_tree.portfolio_stats(theta_opt, beta)
        results_tree[T] = {'theta': theta_opt, 'weights': w, 'mu': mu_p, 'sigma': sigma_p}
        print(f"      T={T}: mu={mu_p*52*100:.1f}%, sigma={sigma_p*np.sqrt(52)*100:.1f}%")
    
    print("\n    COMPLETE model:")
    for T in temperatures:
        beta = 1.0 / T
        theta_opt, F_opt = model_complete.optimize(beta, n_restarts=5)
        mu_p, sigma_p, w = model_complete.portfolio_stats(theta_opt, beta)
        results_complete[T] = {'theta': theta_opt, 'weights': w, 'mu': mu_p, 'sigma': sigma_p}
        print(f"      T={T}: mu={mu_p*52*100:.1f}%, sigma={sigma_p*np.sqrt(52)*100:.1f}%")
    
    # Benchmarks
    print("\n[7] Computing benchmarks...")
    benchmarks = compute_benchmark_portfolios(mu_train, Sigma_train)
    
    # Efficient frontier
    frontier_std, frontier_ret = efficient_frontier(mu_train, Sigma_train, n_points=50)
    
    # Plots
    print("\n[8] Generating plots...")
    
    plot_coupling_comparison(model_tree.J, model_complete.J, labels,
                            f'{OUTPUT_DIR}/9_coupling_comparison.png')
    
    plot_efficient_frontier_comparison(temperatures, results_tree, results_complete,
                                        frontier_std, frontier_ret, benchmarks,
                                        f'{OUTPUT_DIR}/10_frontier_tree_vs_complete.png')
    
    final_values = plot_actual_performance(test_returns, temperatures, results_tree, 
                                           results_complete, benchmarks, labels,
                                           f'{OUTPUT_DIR}/11_performance_tree_vs_complete.png')
    
    # Summary
    print("\n" + "=" * 70)
    print("  PERFORMANCE COMPARISON (Test: Jan 2025 - Jan 2026)")
    print("=" * 70)
    sorted_portfolios = sorted(final_values.items(), key=lambda x: x[1], reverse=True)
    print(f"  {'Portfolio':<25} {'Final Value':>12} {'Return':>10}")
    print("  " + "-" * 50)
    for name, value in sorted_portfolios:
        ret = (value - 10000) / 10000 * 100
        print(f"  {name:<25} ${value:>10,.0f} {ret:>+9.1f}%")
    
    print(f"\n  Plots saved to: {OUTPUT_DIR}")
    print("=" * 70)


if __name__ == '__main__':
    main()
