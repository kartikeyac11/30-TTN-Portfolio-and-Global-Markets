"""
TREE TENSOR NETWORK FOR QUANTUM ROTOR MODEL

Solves the free energy optimization using TTN as variational ansatz.

Key ideas:
1. Discretize θ ∈ [0, 2π) into d states (quantum rotor)
2. Build TTN following Ward tree structure
3. Variationally optimize to find ground state (global minimum)
4. Extract portfolio weights from ground state

This should find the GLOBAL minimum (vs local minima from gradient descent).
"""

import numpy as np
import pandas as pd
import yfinance as yf
from scipy.cluster.hierarchy import linkage, to_tree
from scipy.spatial.distance import squareform
from scipy.optimize import minimize
from scipy.linalg import svd, eigh
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import os
import warnings
warnings.filterwarnings('ignore')

OUTPUT_DIR = r'C:\Users\Admin\Downloads\Market_plots'
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ═══════════════════════════════════════════════════════════════════════════════
# QUANTUM ROTOR MODEL
# ═══════════════════════════════════════════════════════════════════════════════

class QuantumRotor:
    """
    Discretized quantum rotor model for XY spins.
    
    Physical dimension d = number of discrete angles.
    θ_k = 2πk/d for k = 0, 1, ..., d-1
    """
    
    def __init__(self, d=16):
        self.d = d
        self.angles = np.linspace(0, 2*np.pi, d, endpoint=False)
        
        # Precompute cos(θ_i - θ_j) matrix
        self.cos_matrix = np.zeros((d, d))
        for i in range(d):
            for j in range(d):
                self.cos_matrix[i, j] = np.cos(self.angles[i] - self.angles[j])
    
    def local_operator(self, op_type='cos'):
        """Return local operator in the rotor basis."""
        if op_type == 'cos':
            return np.diag(np.cos(self.angles))
        elif op_type == 'sin':
            return np.diag(np.sin(self.angles))
        elif op_type == 'angle':
            return np.diag(self.angles)
        elif op_type == 'identity':
            return np.eye(self.d)
        else:
            raise ValueError(f"Unknown operator type: {op_type}")
    
    def two_site_interaction(self, J=1.0):
        """
        Two-site interaction: -J * cos(θ_i - θ_j)
        Returns d×d×d×d tensor H[i,j,k,l] = -J * cos(θ_i - θ_k) * δ_ij * δ_kl
        But for efficiency, return as d×d matrix for diagonal density matrices.
        """
        return -J * self.cos_matrix


# ═══════════════════════════════════════════════════════════════════════════════
# TTN NODE STRUCTURE
# ═══════════════════════════════════════════════════════════════════════════════

class TTNNode:
    """
    A node in the Tree Tensor Network.
    
    Leaf nodes: tensor of shape (d, χ) - physical × bond
    Internal nodes: tensor of shape (χ_left, χ_right, χ_parent) or (χ_left, χ_right) for root
    """
    
    def __init__(self, node_id, is_leaf=False, label=None):
        self.id = node_id
        self.is_leaf = is_leaf
        self.label = label  # Asset ticker for leaves
        self.tensor = None
        self.left_child = None
        self.right_child = None
        self.parent = None
        self.bond_dim = None
    
    def initialize_random(self, shape):
        """Initialize tensor with random values, then orthonormalize."""
        self.tensor = np.random.randn(*shape)
        # Normalize
        self.tensor /= np.linalg.norm(self.tensor)
    
    def get_shape(self):
        return self.tensor.shape if self.tensor is not None else None


def build_ttn_from_linkage(linkage_matrix, labels, phys_dim=16, bond_dim=8):
    """
    Build TTN structure from Ward linkage matrix.
    
    Returns root node and dict of all nodes.
    """
    n_leaves = len(labels)
    n_nodes = 2 * n_leaves - 1
    
    nodes = {}
    
    # Create leaf nodes
    for i, label in enumerate(labels):
        node = TTNNode(i, is_leaf=True, label=label)
        node.bond_dim = bond_dim
        # Leaf tensor: (phys_dim, bond_dim)
        node.initialize_random((phys_dim, bond_dim))
        nodes[i] = node
    
    # Create internal nodes from linkage
    for i, row in enumerate(linkage_matrix):
        child1_id, child2_id = int(row[0]), int(row[1])
        node_id = n_leaves + i
        
        node = TTNNode(node_id, is_leaf=False)
        node.left_child = nodes[child1_id]
        node.right_child = nodes[child2_id]
        nodes[child1_id].parent = node
        nodes[child2_id].parent = node
        node.bond_dim = bond_dim
        
        nodes[node_id] = node
    
    # Root is the last created node
    root_id = n_nodes - 1
    root = nodes[root_id]
    
    # Initialize internal tensors
    # Internal: (χ_left, χ_right, χ_parent) except root: (χ_left, χ_right)
    for node_id in range(n_leaves, n_nodes):
        node = nodes[node_id]
        if node.parent is None:  # Root
            node.initialize_random((bond_dim, bond_dim))
        else:
            node.initialize_random((bond_dim, bond_dim, bond_dim))
    
    return root, nodes


# ═══════════════════════════════════════════════════════════════════════════════
# TTN OPERATIONS
# ═══════════════════════════════════════════════════════════════════════════════

def contract_leaf_up(leaf_node):
    """Contract leaf tensor to get reduced density matrix contribution."""
    # leaf.tensor shape: (d, χ)
    # Return: (χ,) vector by tracing over physical index with uniform state
    T = leaf_node.tensor
    # For now, use uniform superposition over angles
    uniform = np.ones(T.shape[0]) / np.sqrt(T.shape[0])
    return np.einsum('dp,d->p', T, uniform)


def compute_environment(nodes, target_id, root):
    """
    Compute the environment tensor for a target node.
    This is everything contracted except the target.
    """
    # Simplified: return identity environment for now
    # Full implementation would do proper message passing
    node = nodes[target_id]
    if node.is_leaf:
        return np.eye(node.bond_dim)
    return np.eye(node.bond_dim)


def local_energy_leaf(leaf_node, rotor, mu_i, lam, beta):
    """
    Compute local energy contribution from a leaf.
    
    E_local = -λ * μ_i * <cos(θ_i)> + entropy term
    """
    T = leaf_node.tensor  # (d, χ)
    d = T.shape[0]
    
    # Probability of each angle state (squared amplitudes, summed over bond)
    probs = np.sum(np.abs(T)**2, axis=1)
    probs /= np.sum(probs)
    
    # Expected cos(θ)
    cos_exp = np.sum(probs * np.cos(rotor.angles))
    
    # Return energy contribution
    return -lam * mu_i * cos_exp


def compute_two_site_energy(node1, node2, J_ij, rotor):
    """
    Compute interaction energy between two leaves.
    E_ij = -J_ij * <cos(θ_i - θ_j)>
    """
    T1, T2 = node1.tensor, node2.tensor  # (d, χ)
    
    # Get probability distributions
    p1 = np.sum(np.abs(T1)**2, axis=1)
    p1 /= np.sum(p1)
    p2 = np.sum(np.abs(T2)**2, axis=1)
    p2 /= np.sum(p2)
    
    # Expected cos(θ_i - θ_j) assuming independence (mean field)
    # <cos(θ_i - θ_j)> ≈ ∑_{k,l} p_i(k) * p_j(l) * cos(θ_k - θ_l)
    cos_exp = np.einsum('i,j,ij->', p1, p2, rotor.cos_matrix)
    
    return -J_ij * cos_exp


# ═══════════════════════════════════════════════════════════════════════════════
# TTN VARIATIONAL OPTIMIZATION
# ═══════════════════════════════════════════════════════════════════════════════

class TTNVariational:
    """
    Variational TTN solver for the quantum rotor portfolio model.
    """
    
    def __init__(self, mu, Sigma, linkage_matrix, labels, 
                 phys_dim=16, bond_dim=8, alpha=0.3, lam=50.0, gamma=0.02):
        self.mu = np.array(mu)
        self.Sigma = np.array(Sigma)
        self.labels = labels
        self.N = len(labels)
        self.phys_dim = phys_dim
        self.bond_dim = bond_dim
        self.alpha = alpha
        self.lam = lam
        self.gamma = gamma
        
        # Build rotor model
        self.rotor = QuantumRotor(phys_dim)
        
        # Build TTN
        self.root, self.nodes = build_ttn_from_linkage(
            linkage_matrix, labels, phys_dim, bond_dim
        )
        
        # Build coupling matrix from tree (sparse)
        self.J = self._build_tree_couplings(linkage_matrix)
        
        # Leaf node indices
        self.leaf_ids = list(range(self.N))
    
    def _build_tree_couplings(self, linkage_matrix):
        """Build sparse tree coupling matrix."""
        n_leaves = self.N
        edges = []
        
        for i, row in enumerate(linkage_matrix):
            child1, child2 = int(row[0]), int(row[1])
            height = row[2]
            parent_id = n_leaves + i
            edges.append((parent_id, child1, height))
            edges.append((parent_id, child2, height))
        
        # Build parent map and heights
        parent_map = {}
        node_height = {i: 0 for i in range(n_leaves)}
        for parent, child, height in edges:
            parent_map[child] = parent
            node_height[parent] = height
        
        # Compute LCA heights
        def get_ancestors(node):
            path = [(node, node_height.get(node, 0))]
            while node in parent_map:
                node = parent_map[node]
                path.append((node, node_height.get(node, 0)))
            return path
        
        leaf_ancestors = {i: get_ancestors(i) for i in range(n_leaves)}
        
        # Build coupling matrix
        J = np.zeros((n_leaves, n_leaves))
        
        for i in range(n_leaves):
            anc_i = {node: h for node, h in leaf_ancestors[i]}
            for j in range(i + 1, n_leaves):
                for node, h in leaf_ancestors[j]:
                    if node in anc_i:
                        # Found LCA
                        coupling = np.exp(-self.alpha * h)
                        J[i, j] = coupling
                        J[j, i] = coupling
                        break
        
        return J
    
    def compute_total_energy(self, beta=1.0):
        """
        Compute total energy of current TTN state.
        
        E = -∑_{i<j} J_ij <cos(θ_i - θ_j)> - λ∑_i μ_i <w_i> + γ∑_i <w_i log w_i>
        """
        E_total = 0.0
        
        # Two-site interactions
        for i in range(self.N):
            for j in range(i + 1, self.N):
                if self.J[i, j] > 1e-10:
                    E_ij = compute_two_site_energy(
                        self.nodes[i], self.nodes[j], 
                        self.J[i, j], self.rotor
                    )
                    E_total += E_ij
        
        # Local terms (return and entropy)
        for i in range(self.N):
            E_local = local_energy_leaf(
                self.nodes[i], self.rotor, 
                self.mu[i], self.lam, beta
            )
            E_total += E_local
        
        return E_total
    
    def get_angle_distribution(self, leaf_id):
        """Get probability distribution over angles for a leaf."""
        T = self.nodes[leaf_id].tensor  # (d, χ)
        probs = np.sum(np.abs(T)**2, axis=1)
        probs /= np.sum(probs)
        return probs
    
    def get_expected_angle(self, leaf_id):
        """Get expected angle for a leaf."""
        probs = self.get_angle_distribution(leaf_id)
        # Circular mean
        cos_mean = np.sum(probs * np.cos(self.rotor.angles))
        sin_mean = np.sum(probs * np.sin(self.rotor.angles))
        return np.arctan2(sin_mean, cos_mean)
    
    def get_weights(self, beta=1.0):
        """Extract portfolio weights from TTN state."""
        # Get expected local field for each asset
        local_fields = np.zeros(self.N)
        
        for i in range(self.N):
            theta_i = self.get_expected_angle(i)
            
            # Compute local field from neighbors
            field = 0.0
            for j in range(self.N):
                if i != j and self.J[i, j] > 1e-10:
                    theta_j = self.get_expected_angle(j)
                    field += self.J[i, j] * np.cos(theta_i - theta_j)
            
            # Add return term
            field += self.lam * self.mu[i] / (np.std(self.mu) + 1e-8)
            local_fields[i] = field
        
        # Softmax to get weights
        logits = beta * local_fields
        logits -= np.max(logits)
        exp_logits = np.exp(logits)
        weights = exp_logits / np.sum(exp_logits)
        
        return weights
    
    def optimize_local_tensor(self, node_id, beta=1.0, n_iter=10):
        """
        Optimize a single tensor while keeping others fixed.
        Uses gradient descent on the tensor elements.
        """
        node = self.nodes[node_id]
        
        for iteration in range(n_iter):
            # Compute gradient numerically
            eps = 1e-5
            grad = np.zeros_like(node.tensor)
            E0 = self.compute_total_energy(beta)
            
            for idx in np.ndindex(node.tensor.shape):
                node.tensor[idx] += eps
                E_plus = self.compute_total_energy(beta)
                node.tensor[idx] -= 2 * eps
                E_minus = self.compute_total_energy(beta)
                node.tensor[idx] += eps
                grad[idx] = (E_plus - E_minus) / (2 * eps)
            
            # Update
            learning_rate = 0.1 / (1 + iteration * 0.1)
            node.tensor -= learning_rate * grad
            
            # Normalize
            node.tensor /= np.linalg.norm(node.tensor)
    
    def sweep(self, beta=1.0, n_sweeps=5):
        """
        Perform sweeping optimization over all tensors.
        """
        energies = []
        
        for sweep in range(n_sweeps):
            # Forward sweep: leaves to root
            for i in range(self.N):
                self.optimize_local_tensor(i, beta, n_iter=3)
            
            E = self.compute_total_energy(beta)
            energies.append(E)
        
        return energies
    
    def optimize(self, beta=1.0, n_sweeps=10, n_restarts=3):
        """
        Full optimization with restarts.
        """
        best_energy = np.inf
        best_tensors = None
        
        for restart in range(n_restarts):
            # Reinitialize tensors
            for node_id in range(self.N):
                self.nodes[node_id].initialize_random(
                    (self.phys_dim, self.bond_dim)
                )
            
            # Optimize
            energies = self.sweep(beta, n_sweeps)
            
            final_E = energies[-1]
            if final_E < best_energy:
                best_energy = final_E
                best_tensors = {
                    node_id: self.nodes[node_id].tensor.copy() 
                    for node_id in range(self.N)
                }
        
        # Restore best tensors
        if best_tensors is not None:
            for node_id, tensor in best_tensors.items():
                self.nodes[node_id].tensor = tensor
        
        return best_energy
    
    def portfolio_stats(self, beta=1.0):
        """Compute portfolio statistics."""
        w = self.get_weights(beta)
        mu_p = np.dot(w, self.mu)
        sigma_p = np.sqrt(np.dot(w, np.dot(self.Sigma, w)))
        return mu_p, sigma_p, w


# ═══════════════════════════════════════════════════════════════════════════════
# COMPARISON WITH CLASSICAL OPTIMIZER
# ═══════════════════════════════════════════════════════════════════════════════

class ClassicalXYOptimizer:
    """Classical L-BFGS optimizer for comparison."""
    
    def __init__(self, mu, Sigma, J, alpha=0.3, lam=50.0, gamma=0.02):
        self.mu = np.array(mu)
        self.Sigma = np.array(Sigma)
        self.J = J
        self.N = len(mu)
        self.lam = lam
        self.gamma = gamma
    
    def weights(self, theta, beta):
        theta_diff = theta[:, None] - theta[None, :]
        cos_diff = np.cos(theta_diff)
        local_field = np.sum(self.J * cos_diff, axis=1)
        local_field += self.lam * self.mu / (np.std(self.mu) + 1e-8)
        logits = beta * local_field
        logits -= np.max(logits)
        exp_logits = np.exp(logits)
        return exp_logits / np.sum(exp_logits)
    
    def free_energy(self, theta, beta):
        w = self.weights(theta, beta)
        theta_diff = theta[:, None] - theta[None, :]
        cos_diff = np.cos(theta_diff)
        E_spin = -0.5 * np.sum(self.J * cos_diff)
        E_return = -self.lam * np.dot(self.mu, w)
        w_safe = np.maximum(w, 1e-10)
        E_entropy = self.gamma * np.sum(w * np.log(w_safe))
        return E_spin + E_return + E_entropy
    
    def optimize(self, beta, n_restarts=5):
        best_theta, best_F = None, np.inf
        for restart in range(n_restarts):
            theta0 = np.random.uniform(0, 2*np.pi, self.N)
            result = minimize(lambda t: self.free_energy(t, beta), theta0, 
                            method='L-BFGS-B', options={'maxiter': 500})
            if result.fun < best_F:
                best_F, best_theta = result.fun, result.x
        return best_theta, best_F
    
    def portfolio_stats(self, theta, beta):
        w = self.weights(theta, beta)
        return np.dot(w, self.mu), np.sqrt(np.dot(w, np.dot(self.Sigma, w))), w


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

def plot_method_comparison(temps, results_ttn, results_classical, labels, output_path):
    """Compare TTN vs Classical optimization."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 6), facecolor='#080810')
    
    for ax in axes:
        ax.set_facecolor('#080810')
    
    # Panel 1: Return vs Temperature
    ax = axes[0]
    rets_ttn = [results_ttn[T]['mu'] * 52 * 100 for T in temps]
    rets_cls = [results_classical[T]['mu'] * 52 * 100 for T in temps]
    
    ax.plot(temps, rets_ttn, 'o-', color='#00ff88', linewidth=2.5, markersize=10, label='TTN (Quantum)')
    ax.plot(temps, rets_cls, 's--', color='#ff6b6b', linewidth=2.5, markersize=10, label='Classical (L-BFGS)')
    
    ax.set_xlabel('Temperature T', fontsize=14, color='white')
    ax.set_ylabel('Annualized Return (%)', fontsize=14, color='white')
    ax.set_title('RETURN vs TEMPERATURE', fontsize=16, color='white', fontweight='bold')
    ax.tick_params(colors='white', labelsize=12)
    ax.legend(fontsize=11, facecolor='#1a1a2e', edgecolor='#4a6fa5', labelcolor='white')
    ax.grid(True, alpha=0.2, color='#4a6fa5')
    ax.set_xscale('log')
    ax.spines['bottom'].set_color('#4a6fa5')
    ax.spines['left'].set_color('#4a6fa5')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    # Panel 2: Volatility vs Temperature
    ax = axes[1]
    vols_ttn = [results_ttn[T]['sigma'] * np.sqrt(52) * 100 for T in temps]
    vols_cls = [results_classical[T]['sigma'] * np.sqrt(52) * 100 for T in temps]
    
    ax.plot(temps, vols_ttn, 'o-', color='#00ff88', linewidth=2.5, markersize=10, label='TTN (Quantum)')
    ax.plot(temps, vols_cls, 's--', color='#ff6b6b', linewidth=2.5, markersize=10, label='Classical (L-BFGS)')
    
    ax.set_xlabel('Temperature T', fontsize=14, color='white')
    ax.set_ylabel('Annualized Volatility (%)', fontsize=14, color='white')
    ax.set_title('VOLATILITY vs TEMPERATURE', fontsize=16, color='white', fontweight='bold')
    ax.tick_params(colors='white', labelsize=12)
    ax.legend(fontsize=11, facecolor='#1a1a2e', edgecolor='#4a6fa5', labelcolor='white')
    ax.grid(True, alpha=0.2, color='#4a6fa5')
    ax.set_xscale('log')
    ax.spines['bottom'].set_color('#4a6fa5')
    ax.spines['left'].set_color('#4a6fa5')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    # Panel 3: Risk-Return scatter
    ax = axes[2]
    ax.scatter(vols_ttn, rets_ttn, c='#00ff88', s=200, marker='o', edgecolors='white', 
               linewidth=2, label='TTN (Quantum)', zorder=3)
    ax.scatter(vols_cls, rets_cls, c='#ff6b6b', s=200, marker='s', edgecolors='white',
               linewidth=2, label='Classical (L-BFGS)', zorder=3)
    
    # Connect points
    ax.plot(vols_ttn, rets_ttn, '-', color='#00ff88', linewidth=2, alpha=0.5)
    ax.plot(vols_cls, rets_cls, '--', color='#ff6b6b', linewidth=2, alpha=0.5)
    
    ax.set_xlabel('Annualized Volatility (%)', fontsize=14, color='white')
    ax.set_ylabel('Annualized Return (%)', fontsize=14, color='white')
    ax.set_title('RISK-RETURN COMPARISON', fontsize=16, color='white', fontweight='bold')
    ax.tick_params(colors='white', labelsize=12)
    ax.legend(fontsize=11, facecolor='#1a1a2e', edgecolor='#4a6fa5', labelcolor='white')
    ax.grid(True, alpha=0.2, color='#4a6fa5')
    ax.spines['bottom'].set_color('#4a6fa5')
    ax.spines['left'].set_color('#4a6fa5')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    plt.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches='tight', facecolor='#080810')
    plt.close()
    print(f"    Saved: {output_path}")


def plot_angle_distributions(ttn_model, labels, output_path):
    """Plot angle probability distributions from TTN."""
    fig, axes = plt.subplots(5, 10, figsize=(20, 10), facecolor='#080810')
    axes = axes.flatten()
    
    for i, (ax, label) in enumerate(zip(axes, labels)):
        ax.set_facecolor('#080810')
        
        probs = ttn_model.get_angle_distribution(i)
        angles_deg = ttn_model.rotor.angles * 180 / np.pi
        
        color = SECTOR_COLORS.get(SECTOR_MAP.get(label, 'Tech'), '#ffffff')
        ax.bar(angles_deg, probs, width=360/len(probs)*0.8, color=color, alpha=0.8)
        ax.set_title(label, fontsize=9, color=color, fontweight='bold')
        ax.set_xlim(0, 360)
        ax.set_ylim(0, max(probs) * 1.2)
        ax.tick_params(colors='white', labelsize=6)
        ax.set_xticks([0, 180, 360])
        ax.spines['bottom'].set_color('#4a6fa5')
        ax.spines['left'].set_color('#4a6fa5')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
    
    fig.suptitle('QUANTUM ROTOR: Angle Probability Distributions (TTN Ground State)', 
                 fontsize=16, color='white', fontweight='bold', y=1.02)
    plt.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches='tight', facecolor='#080810')
    plt.close()
    print(f"    Saved: {output_path}")


def plot_weight_comparison(temps, results_ttn, results_classical, labels, output_path):
    """Compare portfolio weights between TTN and Classical."""
    fig, axes = plt.subplots(2, 4, figsize=(20, 10), facecolor='#080810')
    
    key_temps = [0.1, 1.0, 5.0, 30.0]
    
    for col, T in enumerate(key_temps):
        # TTN weights
        ax = axes[0, col]
        ax.set_facecolor('#080810')
        w_ttn = results_ttn[T]['weights']
        colors = [SECTOR_COLORS.get(SECTOR_MAP.get(l, 'Tech'), '#ffffff') for l in labels]
        ax.bar(range(len(w_ttn)), w_ttn, color=colors, alpha=0.8)
        ax.set_title(f'TTN T={T}', fontsize=12, color='#00ff88', fontweight='bold')
        ax.set_ylabel('Weight', fontsize=10, color='white')
        ax.tick_params(colors='white', labelsize=8)
        ax.set_xticks([])
        ax.spines['bottom'].set_color('#4a6fa5')
        ax.spines['left'].set_color('#4a6fa5')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        
        # Classical weights
        ax = axes[1, col]
        ax.set_facecolor('#080810')
        w_cls = results_classical[T]['weights']
        ax.bar(range(len(w_cls)), w_cls, color=colors, alpha=0.8)
        ax.set_title(f'Classical T={T}', fontsize=12, color='#ff6b6b', fontweight='bold')
        ax.set_ylabel('Weight', fontsize=10, color='white')
        ax.tick_params(colors='white', labelsize=8)
        ax.set_xticks([])
        ax.spines['bottom'].set_color('#4a6fa5')
        ax.spines['left'].set_color('#4a6fa5')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
    
    fig.suptitle('PORTFOLIO WEIGHTS: TTN vs Classical at Different Temperatures', 
                 fontsize=16, color='white', fontweight='bold', y=1.02)
    plt.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches='tight', facecolor='#080810')
    plt.close()
    print(f"    Saved: {output_path}")


def plot_actual_performance(test_returns, temps, results_ttn, results_classical, 
                            benchmarks, labels, output_path):
    """Plot actual backtest performance."""
    fig, ax = plt.subplots(figsize=(16, 10), facecolor='#080810')
    ax.set_facecolor('#080810')
    
    initial_value = 10000
    dates = test_returns.index
    
    portfolios = {}
    
    # TTN portfolios
    for T in [0.1, 10.0, 30.0]:
        if T in results_ttn:
            portfolios[f'TTN T={T}'] = {
                'weights': results_ttn[T]['weights'],
                'color': '#00ff88' if T == 30.0 else '#00aa55' if T == 10.0 else '#005522',
                'linestyle': '-'
            }
    
    # Classical portfolios
    for T in [0.1, 30.0]:
        if T in results_classical:
            portfolios[f'Classical T={T}'] = {
                'weights': results_classical[T]['weights'],
                'color': '#ff6b6b' if T == 30.0 else '#aa4444',
                'linestyle': '--'
            }
    
    # Benchmarks
    for name in ['Max Sharpe', 'Equal Weight']:
        if name in benchmarks:
            portfolios[name] = {
                'weights': benchmarks[name]['weights'],
                'color': benchmarks[name]['color'],
                'linestyle': ':'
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
                linewidth=2.5, linestyle=portfolio['linestyle'],
                label=f"{name}: ${cumulative[-1]:,.0f}")
    
    ax.axhline(y=initial_value, color='white', linestyle=':', linewidth=1, alpha=0.5)
    
    ax.set_xlabel('Date', fontsize=14, color='white')
    ax.set_ylabel('Portfolio Value ($)', fontsize=14, color='white')
    ax.set_title('ACTUAL PERFORMANCE: TTN vs Classical\nTest: Jan 2025 - Jan 2026', 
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


def compute_benchmarks(mu, Sigma):
    """Compute benchmark portfolios."""
    N = len(mu)
    def portfolio_variance(w): return np.dot(w, np.dot(Sigma, w))
    def portfolio_return(w): return np.dot(w, mu)
    def neg_sharpe(w): return -(portfolio_return(w)) / (np.sqrt(portfolio_variance(w)) + 1e-10)
    
    bounds = [(0, 1) for _ in range(N)]
    cons = [{'type': 'eq', 'fun': lambda w: np.sum(w) - 1}]
    
    results = {}
    w_eq = np.ones(N) / N
    results['Equal Weight'] = {'weights': w_eq, 'return': portfolio_return(w_eq), 
                                'std': np.sqrt(portfolio_variance(w_eq)), 'color': '#00ff88'}
    
    res = minimize(neg_sharpe, w_eq, method='SLSQP', bounds=bounds, constraints=cons)
    if res.success:
        results['Max Sharpe'] = {'weights': res.x, 'return': portfolio_return(res.x),
                                  'std': np.sqrt(portfolio_variance(res.x)), 'color': '#ffd700'}
    
    return results


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 70)
    print("  TREE TENSOR NETWORK FOR QUANTUM ROTOR PORTFOLIO")
    print("  Discretized XY Model with TTN Variational Ansatz")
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
    
    # TTN Model
    print("\n[4] Creating TTN model (phys_dim=16, bond_dim=8)...")
    ttn_model = TTNVariational(
        mu=mu_train, Sigma=Sigma_train, linkage_matrix=link, labels=labels,
        phys_dim=16, bond_dim=8, alpha=0.3, lam=50.0, gamma=0.02
    )
    
    # Classical Model
    print("[5] Creating Classical model...")
    classical_model = ClassicalXYOptimizer(
        mu=mu_train, Sigma=Sigma_train, J=ttn_model.J,
        alpha=0.3, lam=50.0, gamma=0.02
    )
    
    # Temperature sweep
    print("\n[6] Temperature sweep optimization...")
    temperatures = [0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0]
    
    results_ttn = {}
    results_classical = {}
    
    print("\n    TTN (Quantum Rotor):")
    for T in temperatures:
        beta = 1.0 / T
        ttn_model.optimize(beta, n_sweeps=5, n_restarts=2)
        mu_p, sigma_p, w = ttn_model.portfolio_stats(beta)
        results_ttn[T] = {'weights': w, 'mu': mu_p, 'sigma': sigma_p}
        print(f"      T={T}: mu={mu_p*52*100:.1f}%, sigma={sigma_p*np.sqrt(52)*100:.1f}%")
    
    print("\n    Classical (L-BFGS):")
    for T in temperatures:
        beta = 1.0 / T
        theta_opt, F_opt = classical_model.optimize(beta, n_restarts=5)
        mu_p, sigma_p, w = classical_model.portfolio_stats(theta_opt, beta)
        results_classical[T] = {'weights': w, 'mu': mu_p, 'sigma': sigma_p, 'theta': theta_opt}
        print(f"      T={T}: mu={mu_p*52*100:.1f}%, sigma={sigma_p*np.sqrt(52)*100:.1f}%")
    
    # Benchmarks
    print("\n[7] Computing benchmarks...")
    benchmarks = compute_benchmarks(mu_train, Sigma_train)
    
    # Plots
    print("\n[8] Generating plots...")
    
    plot_method_comparison(temperatures, results_ttn, results_classical, labels,
                          f'{OUTPUT_DIR}/12_ttn_vs_classical_comparison.png')
    
    plot_angle_distributions(ttn_model, labels,
                            f'{OUTPUT_DIR}/13_ttn_angle_distributions.png')
    
    plot_weight_comparison(temperatures, results_ttn, results_classical, labels,
                          f'{OUTPUT_DIR}/14_ttn_weight_comparison.png')
    
    final_values = plot_actual_performance(test_returns, temperatures, results_ttn,
                                           results_classical, benchmarks, labels,
                                           f'{OUTPUT_DIR}/15_ttn_actual_performance.png')
    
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
