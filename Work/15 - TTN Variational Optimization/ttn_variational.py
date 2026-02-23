"""
Tree Tensor Network Variational Portfolio Optimization
=======================================================
Extension of TTN from HRP Clustering to include:
1. Portfolio Hamiltonian (Ising-type mapping)
2. TTN-DMRG sweeping algorithm
3. Imaginary-time TDVP
4. Comparison metrics and validation

Author: Extended from ttn.py
"""

import sys
sys.setrecursionlimit(10000)

import numpy as np
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import squareform
from scipy.linalg import eigh
from scipy.sparse.linalg import eigsh
import time
from typing import Dict, List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')


# =============================================================================
# 1. TTN NODE STRUCTURE (reused from original)
# =============================================================================

class TTNNode:
    """
    Tree Tensor Network node.
    
    For leaf nodes: tensor shape is (phys_dim, bond_dim_to_parent)
    For internal nodes: tensor shape is (bond_left, bond_right, bond_to_parent)
    For root node: tensor shape is (bond_left, bond_right) - no parent bond
    """
    def __init__(self, identifier, tensor=None, is_leaf=False, phys_idx=None):
        self.identifier = identifier
        self.tensor = tensor
        self.is_leaf = is_leaf
        self.phys_idx = phys_idx  # Physical qubit index for leaves
        self.children = []
        self.parent = None
    
    def add_child(self, child):
        self.children.append(child)
        child.parent = self
    
    def copy(self):
        """Deep copy of this node (tensor only, not structure)"""
        new_node = TTNNode(self.identifier, 
                          tensor=self.tensor.copy() if self.tensor is not None else None,
                          is_leaf=self.is_leaf,
                          phys_idx=self.phys_idx)
        return new_node


# =============================================================================
# 2. PORTFOLIO HAMILTONIAN CONSTRUCTION (QUBO/Ising Mapping)
# =============================================================================

class PortfolioHamiltonian:
    """
    Proper QUBO-to-Ising Hamiltonian for mean-variance portfolio optimization.
    
    PROBLEM FORMULATION:
    ====================
    We want to solve the portfolio selection problem:
    
        minimize:  (λ/2) * wᵀΣw  -  μᵀw      (risk - return)
        subject to: Σᵢ wᵢ = 1                 (budget constraint)
                    wᵢ ∈ {0, 1/K, 2/K, ...}   (discrete weights)
    
    BINARY ENCODING:
    ================
    For tractability, we use binary selection variables:
        xᵢ ∈ {0, 1}  where xᵢ = 1 means "include asset i"
    
    The portfolio weight becomes: wᵢ = xᵢ / Σⱼ xⱼ  (equal weight among selected)
    
    To control the number of selected assets, we add a cardinality constraint:
        Σᵢ xᵢ = K  (select exactly K assets)
    
    QUBO FORMULATION:
    =================
    E(x) = (λ/2) Σᵢⱼ Σᵢⱼ xᵢxⱼ  -  Σᵢ μᵢ xᵢ  +  A(Σᵢ xᵢ - K)²
    
    where A is a penalty strength for the cardinality constraint.
    
    ISING CONVERSION:
    =================
    Converting xᵢ ∈ {0,1} to zᵢ ∈ {-1,+1} via: xᵢ = (1 + zᵢ)/2
    
    H = Σᵢ<ⱼ Jᵢⱼ zᵢzⱼ + Σᵢ hᵢ zᵢ + const
    
    where:
        Jᵢⱼ = (λ Σᵢⱼ + 2A) / 4
        hᵢ  = (λ/4) Σⱼ Σᵢⱼ - μᵢ/2 + (A/2)(N - 2K)
    
    EXTRACTING ALLOCATION:
    ======================
    From ground state |ψ⟩:
        1. Measure ⟨zᵢ⟩ for each asset
        2. Convert to selection: xᵢ = 1 if ⟨zᵢ⟩ > 0, else 0
        3. Compute weights: wᵢ = xᵢ / Σⱼ xⱼ
    
    Or use "soft" weights: wᵢ = (1 + ⟨zᵢ⟩) / Σⱼ(1 + ⟨zⱼ⟩)
    """
    
    def __init__(self, mu: np.ndarray, cov: np.ndarray, 
                 risk_aversion: float = 1.0,
                 target_assets: int = None,
                 penalty_strength: float = None):
        """
        Parameters:
        -----------
        mu : array (n_assets,)
            Expected returns for each asset
        cov : array (n_assets, n_assets)
            Covariance matrix (should be HRP-reordered)
        risk_aversion : float
            λ parameter controlling risk-return tradeoff
        target_assets : int
            K = number of assets to select (default: N/2)
        penalty_strength : float
            A = penalty for cardinality constraint (default: auto-scaled)
        """
        self.n_assets = len(mu)
        self.mu = mu
        self.cov = cov
        self.lam = risk_aversion
        
        # Target number of assets (K)
        if target_assets is None:
            self.K = max(1, self.n_assets // 2)
        else:
            self.K = target_assets
        
        # Penalty strength (A) - should be large enough to enforce constraint
        # but not so large that it dominates the objective
        if penalty_strength is None:
            # Scale penalty based on objective magnitude
            obj_scale = max(np.abs(mu).max(), self.lam * np.abs(cov).max())
            self.A = 2.0 * obj_scale
        else:
            self.A = penalty_strength
        
        # Compute Ising coefficients using QUBO-to-Ising conversion
        # J_ij = (λ Σ_ij + 2A) / 4  for i < j
        self.J = np.zeros((self.n_assets, self.n_assets))
        for i in range(self.n_assets):
            for j in range(i + 1, self.n_assets):
                self.J[i, j] = (self.lam * cov[i, j] + 2 * self.A) / 4.0
                self.J[j, i] = self.J[i, j]  # Symmetric
        
        # h_i = (λ/4) Σ_j Σ_ij - μ_i/2 + (A/2)(N - 2K)
        self.h = np.zeros(self.n_assets)
        for i in range(self.n_assets):
            cov_sum = np.sum(cov[i, :])  # Sum over all j including j=i
            self.h[i] = (self.lam / 4.0) * cov_sum - mu[i] / 2.0 + (self.A / 2.0) * (self.n_assets - 2 * self.K)
        
        # Pauli Z matrix
        self.Z = np.array([[1, 0], [0, -1]], dtype=np.float64)
        self.I = np.eye(2, dtype=np.float64)
        
        # Store QUBO matrix for reference
        self._build_qubo_matrix()
    
    def _build_qubo_matrix(self):
        """Build the QUBO matrix Q where E(x) = xᵀQx"""
        n = self.n_assets
        self.Q = np.zeros((n, n))
        
        # Diagonal terms (linear in QUBO): Q_ii = (λ/2)Σ_ii - μ_i + A(1 - 2K)
        for i in range(n):
            self.Q[i, i] = (self.lam / 2.0) * self.cov[i, i] - self.mu[i] + self.A * (1 - 2 * self.K)
        
        # Off-diagonal terms: Q_ij = (λ/2)(Σ_ij + Σ_ji) + 2A = λΣ_ij + 2A for i≠j
        for i in range(n):
            for j in range(i + 1, n):
                self.Q[i, j] = self.lam * self.cov[i, j] + 2 * self.A
                self.Q[j, i] = self.Q[i, j]
    
    def get_two_site_term(self, i: int, j: int) -> np.ndarray:
        """
        Get the ZZ interaction term J_ij * Z_i ⊗ Z_j.
        Returns a (4, 4) matrix acting on sites i, j.
        """
        return self.J[i, j] * np.kron(self.Z, self.Z)
    
    def get_one_site_term(self, i: int) -> np.ndarray:
        """
        Get the local field term h_i * Z_i.
        Returns a (2, 2) matrix.
        """
        return self.h[i] * self.Z
    
    def compute_classical_energy(self, z_config: np.ndarray) -> float:
        """
        Compute classical Ising energy for a given spin configuration.
        z_config : array of +1 or -1 values
        """
        energy = 0.0
        for i in range(self.n_assets):
            energy += self.h[i] * z_config[i]
            for j in range(i + 1, self.n_assets):
                energy += self.J[i, j] * z_config[i] * z_config[j]
        return energy
    
    def compute_qubo_energy(self, x_config: np.ndarray) -> float:
        """
        Compute QUBO energy for a given binary configuration.
        x_config : array of 0 or 1 values
        """
        return x_config @ self.Q @ x_config
    
    def compute_portfolio_objective(self, x_config: np.ndarray) -> dict:
        """
        Compute the actual portfolio objective for a binary selection.
        Returns dict with return, risk, constraint violation, etc.
        """
        x = np.array(x_config, dtype=float)
        n_selected = np.sum(x)
        
        if n_selected == 0:
            return {
                'return': 0.0,
                'risk': 0.0,
                'sharpe': 0.0,
                'weights': np.zeros(self.n_assets),
                'n_selected': 0,
                'constraint_violation': self.K
            }
        
        # Equal weight among selected assets
        weights = x / n_selected
        
        # Portfolio return and risk
        port_return = np.dot(weights, self.mu)
        port_variance = weights @ self.cov @ weights
        port_risk = np.sqrt(port_variance)
        
        # Sharpe ratio (assuming risk-free rate = 0)
        sharpe = port_return / port_risk if port_risk > 0 else 0.0
        
        return {
            'return': port_return,
            'risk': port_risk,
            'variance': port_variance,
            'sharpe': sharpe,
            'weights': weights,
            'n_selected': int(n_selected),
            'constraint_violation': abs(n_selected - self.K)
        }
    
    def z_to_x(self, z: np.ndarray) -> np.ndarray:
        """Convert Ising spins z ∈ {-1,+1} to binary x ∈ {0,1}"""
        return (1 + z) / 2.0
    
    def x_to_z(self, x: np.ndarray) -> np.ndarray:
        """Convert binary x ∈ {0,1} to Ising spins z ∈ {-1,+1}"""
        return 2 * x - 1
    
    def extract_allocation_hard(self, z_expectations: np.ndarray) -> np.ndarray:
        """
        Extract portfolio allocation from ⟨Z_i⟩ using hard thresholding.
        
        x_i = 1 if ⟨z_i⟩ > 0, else 0
        w_i = x_i / Σ_j x_j
        """
        x = (z_expectations > 0).astype(float)
        n_selected = np.sum(x)
        if n_selected == 0:
            # If no asset selected, select the one with highest ⟨z⟩
            x[np.argmax(z_expectations)] = 1
            n_selected = 1
        return x / n_selected
    
    def extract_allocation_soft(self, z_expectations: np.ndarray) -> np.ndarray:
        """
        Extract portfolio allocation from ⟨Z_i⟩ using soft weighting.
        
        w_i = (1 + ⟨z_i⟩) / Σ_j (1 + ⟨z_j⟩)
        
        This gives continuous weights based on the "degree of selection".
        """
        soft_x = (1 + z_expectations) / 2.0  # Map [-1,1] to [0,1]
        soft_x = np.maximum(soft_x, 0)  # Ensure non-negative
        total = np.sum(soft_x)
        if total < 1e-10:
            return np.ones(self.n_assets) / self.n_assets
        return soft_x / total
    
    def extract_allocation_topk(self, z_expectations: np.ndarray, k: int = None) -> np.ndarray:
        """
        Extract allocation by selecting top-K assets by ⟨z_i⟩.
        This enforces exactly K assets are selected.
        """
        if k is None:
            k = self.K
        
        # Select top K by ⟨z⟩
        top_k_indices = np.argsort(z_expectations)[-k:]
        
        weights = np.zeros(self.n_assets)
        weights[top_k_indices] = 1.0 / k
        return weights
    
    def build_full_hamiltonian(self) -> np.ndarray:
        """
        Build the full 2^n × 2^n Hamiltonian matrix.
        Only feasible for small n (n ≤ 14 or so).
        """
        n = self.n_assets
        dim = 2 ** n
        H = np.zeros((dim, dim), dtype=np.float64)
        
        # Single-site terms: h_i Z_i
        for i in range(n):
            op = 1.0
            for j in range(n):
                if j == i:
                    op = np.kron(op, self.Z) if j > 0 else self.Z
                else:
                    op = np.kron(op, self.I) if j > 0 else self.I
            H += self.h[i] * op
        
        # Two-site terms: J_ij Z_i Z_j
        for i in range(n):
            for j in range(i + 1, n):
                op = 1.0
                for k in range(n):
                    if k == i or k == j:
                        op = np.kron(op, self.Z) if k > 0 else self.Z
                    else:
                        op = np.kron(op, self.I) if k > 0 else self.I
                H += self.J[i, j] * op
        
        return H
    
    def find_exact_ground_state(self) -> Tuple[float, np.ndarray, np.ndarray]:
        """
        Find exact ground state by enumerating all 2^n configurations.
        Only for small n.
        
        Returns: (energy, z_config, x_config)
        """
        n = self.n_assets
        best_energy = float('inf')
        best_z = None
        best_x = None
        
        for i in range(2 ** n):
            # Convert integer to binary
            x = np.array([(i >> j) & 1 for j in range(n)], dtype=float)
            z = self.x_to_z(x)
            
            energy = self.compute_classical_energy(z)
            
            if energy < best_energy:
                best_energy = energy
                best_z = z.copy()
                best_x = x.copy()
        
        return best_energy, best_z, best_x
    
    def find_best_k_selection(self) -> Tuple[float, np.ndarray]:
        """
        Find the best selection of exactly K assets by brute force.
        Only for small n and K.
        
        Returns: (best_objective, best_weights)
        """
        from itertools import combinations
        
        n = self.n_assets
        k = self.K
        
        best_obj = float('inf')
        best_weights = None
        
        for selected in combinations(range(n), k):
            weights = np.zeros(n)
            weights[list(selected)] = 1.0 / k
            
            # Objective: λ/2 * variance - return
            obj = (self.lam / 2.0) * (weights @ self.cov @ weights) - np.dot(weights, self.mu)
            
            if obj < best_obj:
                best_obj = obj
                best_weights = weights.copy()
        
        return best_obj, best_weights


# =============================================================================
# 3. TTN BUILDER AND UTILITIES
# =============================================================================

def build_ttn_from_linkage(Z: np.ndarray, labels: List[str], 
                           phys_dim: int = 2, bond_dim: int = 4,
                           random_seed: Optional[int] = None) -> Tuple['TTNNode', Dict]:
    """
    Convert scipy linkage matrix to a Tree Tensor Network structure.
    
    Parameters:
    -----------
    Z : array
        Linkage matrix from scipy hierarchical clustering
    labels : list
        Labels for leaf nodes (assets)
    phys_dim : int
        Physical dimension of leaf tensors (2 for qubits)
    bond_dim : int
        Bond dimension for internal connections
    random_seed : int, optional
        Random seed for reproducibility
    
    Returns:
    --------
    root : TTNNode
        Root node of the tree tensor network
    nodes : dict
        Dictionary mapping indices to nodes
    """
    if random_seed is not None:
        np.random.seed(random_seed)
    
    n = len(labels)
    nodes = {}
    
    # Create leaf nodes with rank-2 tensors: (physical_dim, bond_to_parent)
    for i, label in enumerate(labels):
        tensor = np.random.randn(phys_dim, bond_dim)
        tensor = tensor / np.linalg.norm(tensor)
        node = TTNNode(label, tensor=tensor, is_leaf=True, phys_idx=i)
        nodes[i] = node
    
    # Create internal nodes from linkage matrix
    for idx, (left, right, dist, count) in enumerate(Z):
        left_idx = int(left)
        right_idx = int(right)
        
        # Check if this is the root (last merge)
        is_root = (idx == len(Z) - 1)
        
        if is_root:
            # Root tensor: (bond_left, bond_right) - no parent bond
            tensor = np.random.randn(bond_dim, bond_dim)
        else:
            # Internal tensor: (bond_left, bond_right, bond_to_parent)
            tensor = np.random.randn(bond_dim, bond_dim, bond_dim)
        
        tensor = tensor / np.linalg.norm(tensor)
        
        node = TTNNode(f"Cluster_{idx}", tensor=tensor, is_leaf=False)
        node.add_child(nodes[left_idx])
        node.add_child(nodes[right_idx])
        
        nodes[n + idx] = node
    
    root = nodes[max(nodes.keys())]
    return root, nodes


def get_all_leaves(node: TTNNode) -> List[TTNNode]:
    """Recursively collect all leaf nodes"""
    if node.is_leaf:
        return [node]
    leaves = []
    for child in node.children:
        leaves.extend(get_all_leaves(child))
    return leaves


def get_node_depth(node: TTNNode) -> int:
    """Get depth of a node (distance from root)"""
    depth = 0
    current = node
    while current.parent is not None:
        depth += 1
        current = current.parent
    return depth


def get_path_to_root(node: TTNNode) -> List[TTNNode]:
    """Get the path from a node to the root"""
    path = [node]
    current = node
    while current.parent is not None:
        path.append(current.parent)
        current = current.parent
    return path


def get_nodes_in_traversal_order(root: TTNNode) -> List[TTNNode]:
    """Get all nodes in bottom-up traversal order (leaves first, root last)"""
    result = []
    
    def traverse(node):
        for child in node.children:
            traverse(child)
        result.append(node)
    
    traverse(root)
    return result


# =============================================================================
# 4. TTN CONTRACTION UTILITIES
# =============================================================================

class TTNContractor:
    """
    Utilities for contracting TTN tensors.
    Handles the tree structure properly (not MPS-like linear chain).
    """
    
    def __init__(self, root: TTNNode, nodes: Dict, ham: PortfolioHamiltonian):
        self.root = root
        self.nodes = nodes
        self.ham = ham
        self.n_assets = ham.n_assets
        
        # Get ordered list of leaves
        self.leaves = get_all_leaves(root)
        # Sort by physical index
        self.leaves.sort(key=lambda x: x.phys_idx)
        
        # Cache for environment tensors
        self._env_cache = {}
    
    def contract_subtree_to_vector(self, node: TTNNode) -> np.ndarray:
        """
        Contract a subtree to get the state vector for qubits in that subtree.
        
        For a leaf: returns tensor[:, :] reshaped to (phys_dim,) with bond summed
        For internal: contracts children and combines with node tensor
        
        Returns:
        --------
        vec : array of shape (2^n_leaves_in_subtree,)
        """
        if node.is_leaf:
            # Leaf tensor: (phys_dim, bond_dim)
            # Contract bond dimension to get (phys_dim,)
            # For state vector, we trace out the bond (this is an approximation)
            # Actually for proper contraction, we need the parent
            return node.tensor  # Return full tensor, let parent handle contraction
        
        # Get contracted tensors from children
        left_child, right_child = node.children
        left_tensor = self.contract_subtree_to_vector(left_child)
        right_tensor = self.contract_subtree_to_vector(right_child)
        
        # Contract with node tensor
        if node.parent is None:  # Root
            # node.tensor: (bond_left, bond_right)
            # left_tensor: (..., bond_left)
            # right_tensor: (..., bond_right)
            # Contract bonds and combine physical indices
            
            # Reshape for contraction
            left_shape = left_tensor.shape
            right_shape = right_tensor.shape
            
            # left_tensor: (phys_dims_left..., bond_left)
            # right_tensor: (phys_dims_right..., bond_right)
            
            left_phys = left_shape[:-1] if len(left_shape) > 1 else ()
            right_phys = right_shape[:-1] if len(right_shape) > 1 else ()
            bond_left = left_shape[-1]
            bond_right = right_shape[-1]
            
            # Flatten physical dimensions
            left_flat = left_tensor.reshape(-1, bond_left)
            right_flat = right_tensor.reshape(-1, bond_right)
            
            # Contract: result[i,j] = sum_ab left[i,a] * node[a,b] * right[j,b]
            # First: left @ node -> (left_phys, bond_right)
            temp = left_flat @ node.tensor
            # Then outer product with right, contracting bond_right
            result = np.einsum('ib,jb->ij', temp, right_flat)
            
            return result.flatten()
        
        else:
            # Internal node (not root)
            # node.tensor: (bond_left, bond_right, bond_parent)
            left_shape = left_tensor.shape
            right_shape = right_tensor.shape
            
            left_flat = left_tensor.reshape(-1, left_shape[-1])
            right_flat = right_tensor.reshape(-1, right_shape[-1])
            
            # Contract: result[i,j,p] = sum_ab left[i,a] * node[a,b,p] * right[j,b]
            # temp[i,b,p] = sum_a left[i,a] * node[a,b,p]
            temp = np.einsum('ia,abp->ibp', left_flat, node.tensor)
            # result[i,j,p] = sum_b temp[i,b,p] * right[j,b]
            result = np.einsum('ibp,jb->ijp', temp, right_flat)
            
            # Combine first two dimensions (physical)
            new_phys_dim = result.shape[0] * result.shape[1]
            return result.reshape(new_phys_dim, result.shape[2])
    
    def compute_full_state_vector(self) -> np.ndarray:
        """
        Contract the entire TTN to get the full state vector.
        Only feasible for small N.
        """
        return self.contract_subtree_to_vector(self.root)
    
    def compute_norm_squared(self) -> float:
        """Compute <Ψ|Ψ> = ||Ψ||²"""
        psi = self.compute_full_state_vector()
        return np.dot(psi.conj(), psi).real
    
    def normalize_ttn(self):
        """Normalize the TTN state"""
        # Simple approach: normalize root tensor
        norm = np.sqrt(self.compute_norm_squared())
        if norm > 1e-15:
            self.root.tensor = self.root.tensor / norm
    
    def compute_energy(self) -> float:
        """
        Compute <Ψ|H|Ψ> / <Ψ|Ψ>
        Uses full state vector (only for small N).
        """
        psi = self.compute_full_state_vector()
        norm_sq = np.dot(psi.conj(), psi).real
        
        H = self.ham.build_full_hamiltonian()
        energy = np.dot(psi.conj(), H @ psi).real / norm_sq
        
        return energy
    
    def compute_local_expectation_Z(self, site_idx: int) -> float:
        """
        Compute <Z_i> for a single site.
        Uses full state vector contraction.
        """
        psi = self.compute_full_state_vector()
        norm_sq = np.dot(psi.conj(), psi).real
        
        # Build Z_i operator
        n = self.n_assets
        op = 1.0
        Z = self.ham.Z
        I = self.ham.I
        for j in range(n):
            if j == site_idx:
                op = np.kron(op, Z) if j > 0 else Z
            else:
                op = np.kron(op, I) if j > 0 else I
        
        exp_val = np.dot(psi.conj(), op @ psi).real / norm_sq
        return exp_val
    
    def compute_all_Z_expectations(self) -> np.ndarray:
        """Compute <Z_i> for all sites"""
        return np.array([self.compute_local_expectation_Z(i) for i in range(self.n_assets)])


# =============================================================================
# 5. EFFECTIVE HAMILTONIAN FOR LOCAL UPDATES
# =============================================================================

class EffectiveHamiltonian:
    """
    Builds the effective Hamiltonian for a single-site update in DMRG/TDVP.
    
    For a node n, the effective Hamiltonian is:
    H_eff = <env| H |env>
    where env represents all other tensors in the network.
    """
    
    def __init__(self, contractor: TTNContractor):
        self.contractor = contractor
        self.ham = contractor.ham
        self.root = contractor.root
        
    def build_effective_H_for_node(self, target_node: TTNNode) -> np.ndarray:
        """
        Build the effective Hamiltonian matrix for optimizing target_node.
        
        This contracts the Hamiltonian with all tensors except target_node
        to produce a matrix that acts on the target_node's tensor indices.
        
        For simplicity in this implementation, we use the full Hamiltonian
        approach for small systems, which is exact but only feasible for N ≤ 14.
        
        Returns:
        --------
        H_eff : array
            Effective Hamiltonian matrix of size (tensor_size, tensor_size)
        """
        # For small systems, we can build this exactly
        # by computing how H acts when we vary target_node's tensor
        
        tensor_shape = target_node.tensor.shape
        tensor_size = np.prod(tensor_shape)
        
        H_eff = np.zeros((tensor_size, tensor_size), dtype=np.float64)
        
        # Save original tensor
        original_tensor = target_node.tensor.copy()
        
        # Build H_eff by computing matrix elements
        # H_eff[i,j] = d²E / (dT_i dT_j) evaluated appropriately
        # This is the Hessian of the energy with respect to tensor elements
        
        # More direct approach: compute <Ψ(e_i)|H|Ψ(e_j)> for basis vectors e_i
        for i in range(tensor_size):
            # Create basis tensor with 1 at position i
            basis_i = np.zeros(tensor_size)
            basis_i[i] = 1.0
            target_node.tensor = basis_i.reshape(tensor_shape)
            
            # Get the state vector and normalize
            psi_i = self.contractor.compute_full_state_vector()
            
            for j in range(tensor_size):
                basis_j = np.zeros(tensor_size)
                basis_j[j] = 1.0
                target_node.tensor = basis_j.reshape(tensor_shape)
                
                psi_j = self.contractor.compute_full_state_vector()
                
                # H_eff[i,j] = <psi_i|H|psi_j>
                H_full = self.ham.build_full_hamiltonian()
                H_eff[i, j] = np.dot(psi_i.conj(), H_full @ psi_j).real
        
        # Restore original tensor
        target_node.tensor = original_tensor
        
        return H_eff
    
    def build_effective_overlap_for_node(self, target_node: TTNNode) -> np.ndarray:
        """
        Build the effective overlap matrix (metric tensor) for target_node.
        S[i,j] = <Ψ(e_i)|Ψ(e_j)>
        
        This is needed for proper normalization in TDVP.
        """
        tensor_shape = target_node.tensor.shape
        tensor_size = np.prod(tensor_shape)
        
        S = np.zeros((tensor_size, tensor_size), dtype=np.float64)
        
        original_tensor = target_node.tensor.copy()
        
        for i in range(tensor_size):
            basis_i = np.zeros(tensor_size)
            basis_i[i] = 1.0
            target_node.tensor = basis_i.reshape(tensor_shape)
            psi_i = self.contractor.compute_full_state_vector()
            
            for j in range(i, tensor_size):
                basis_j = np.zeros(tensor_size)
                basis_j[j] = 1.0
                target_node.tensor = basis_j.reshape(tensor_shape)
                psi_j = self.contractor.compute_full_state_vector()
                
                S[i, j] = np.dot(psi_i.conj(), psi_j).real
                S[j, i] = S[i, j]
        
        target_node.tensor = original_tensor
        return S


# =============================================================================
# 6. TTN-DMRG OPTIMIZER
# =============================================================================

class TTN_DMRG:
    """
    DMRG-style sweeping algorithm for TTN optimization.
    
    One-site update: for each node, solve the local eigenvalue problem
    H_eff |T⟩ = E |T⟩
    and replace the tensor with the ground-state eigenvector.
    
    Sweep order: bottom-up then top-down
    """
    
    def __init__(self, contractor: TTNContractor, max_sweeps: int = 50,
                 energy_tol: float = 1e-8, verbose: bool = True):
        self.contractor = contractor
        self.eff_ham = EffectiveHamiltonian(contractor)
        self.max_sweeps = max_sweeps
        self.energy_tol = energy_tol
        self.verbose = verbose
        
        # Get nodes in sweep order
        self.nodes_bottom_up = get_nodes_in_traversal_order(contractor.root)
        self.nodes_top_down = list(reversed(self.nodes_bottom_up))
        
        # History for diagnostics
        self.energy_history = []
        self.time_history = []
    
    def optimize_single_node(self, node: TTNNode) -> float:
        """
        Optimize a single node by solving the local eigenvalue problem.
        
        Returns the local energy contribution.
        """
        # Build effective Hamiltonian
        H_eff = self.eff_ham.build_effective_H_for_node(node)
        
        # Build effective overlap matrix
        S = self.eff_ham.build_effective_overlap_for_node(node)
        
        # Regularize S for numerical stability
        S += 1e-12 * np.eye(S.shape[0])
        
        # Solve generalized eigenvalue problem: H_eff @ v = E * S @ v
        try:
            eigenvalues, eigenvectors = eigh(H_eff, S)
            # Ground state is the one with lowest eigenvalue
            idx_min = np.argmin(eigenvalues)
            ground_energy = eigenvalues[idx_min]
            ground_state = eigenvectors[:, idx_min]
        except np.linalg.LinAlgError:
            # Fall back to standard eigenvalue problem
            eigenvalues, eigenvectors = np.linalg.eigh(H_eff)
            idx_min = np.argmin(eigenvalues)
            ground_energy = eigenvalues[idx_min]
            ground_state = eigenvectors[:, idx_min]
        
        # Normalize and update tensor
        ground_state = ground_state / np.linalg.norm(ground_state)
        node.tensor = ground_state.reshape(node.tensor.shape)
        
        return ground_energy
    
    def sweep_bottom_up(self) -> float:
        """Perform a bottom-up sweep, returns final energy"""
        for node in self.nodes_bottom_up:
            self.optimize_single_node(node)
        return self.contractor.compute_energy()
    
    def sweep_top_down(self) -> float:
        """Perform a top-down sweep, returns final energy"""
        for node in self.nodes_top_down:
            self.optimize_single_node(node)
        return self.contractor.compute_energy()
    
    def run(self) -> Tuple[float, np.ndarray]:
        """
        Run the full DMRG optimization.
        
        Returns:
        --------
        final_energy : float
        z_expectations : array of <Z_i> values
        """
        start_time = time.time()
        
        if self.verbose:
            print("\n" + "=" * 60)
            print("TTN-DMRG OPTIMIZATION")
            print("=" * 60)
        
        prev_energy = float('inf')
        
        for sweep in range(self.max_sweeps):
            sweep_start = time.time()
            
            # Bottom-up sweep
            energy = self.sweep_bottom_up()
            
            # Top-down sweep
            energy = self.sweep_top_down()
            
            # Normalize the state
            self.contractor.normalize_ttn()
            energy = self.contractor.compute_energy()
            
            sweep_time = time.time() - sweep_start
            self.energy_history.append(energy)
            self.time_history.append(time.time() - start_time)
            
            if self.verbose:
                print(f"Sweep {sweep+1:3d}: Energy = {energy:12.8f}, "
                      f"ΔE = {abs(energy - prev_energy):10.2e}, "
                      f"Time = {sweep_time:.2f}s")
            
            # Check convergence
            if abs(energy - prev_energy) < self.energy_tol:
                if self.verbose:
                    print(f"\nConverged after {sweep+1} sweeps!")
                break
            
            prev_energy = energy
        
        # Compute final observables
        z_expectations = self.contractor.compute_all_Z_expectations()
        
        total_time = time.time() - start_time
        if self.verbose:
            print(f"\nTotal optimization time: {total_time:.2f}s")
            print(f"Final energy: {energy:.8f}")
        
        return energy, z_expectations


# =============================================================================
# 7. IMAGINARY-TIME TDVP
# =============================================================================

class TTN_TDVP:
    """
    Imaginary-time Time-Dependent Variational Principle for TTNs.
    
    Evolution equation: d|Ψ⟩/dτ = -P_T H|Ψ⟩
    
    where P_T is the tangent-space projector.
    
    One-site TDVP: update each tensor by projecting H|Ψ⟩ onto the 
    tangent space of the TTN manifold at |Ψ⟩.
    """
    
    def __init__(self, contractor: TTNContractor, dt: float = 0.01,
                 max_steps: int = 1000, energy_tol: float = 1e-8,
                 verbose: bool = True):
        self.contractor = contractor
        self.eff_ham = EffectiveHamiltonian(contractor)
        self.dt = dt
        self.max_steps = max_steps
        self.energy_tol = energy_tol
        self.verbose = verbose
        
        # Get nodes in sweep order
        self.nodes = get_nodes_in_traversal_order(contractor.root)
        
        # History
        self.energy_history = []
        self.time_history = []
    
    def compute_tangent_vector(self, node: TTNNode) -> np.ndarray:
        """
        Compute the tangent vector -P_T H|Ψ⟩ projected onto the tensor subspace
        for the given node.
        
        The tangent vector gives the direction of steepest descent in
        imaginary time, projected onto the TTN manifold.
        
        Returns the gradient (reshaped to tensor shape).
        """
        # Build effective Hamiltonian and overlap
        H_eff = self.eff_ham.build_effective_H_for_node(node)
        S = self.eff_ham.build_effective_overlap_for_node(node)
        
        # Current tensor as vector
        T = node.tensor.flatten()
        
        # Regularize overlap matrix
        S_reg = S + 1e-10 * np.eye(S.shape[0])
        
        # Tangent vector: -S^{-1} H_eff T (gradient descent direction)
        # This is the projection of -H|Ψ⟩ onto tangent space
        try:
            S_inv = np.linalg.inv(S_reg)
            gradient = -S_inv @ H_eff @ T
        except np.linalg.LinAlgError:
            # Fallback: use pseudo-inverse
            S_inv = np.linalg.pinv(S_reg)
            gradient = -S_inv @ H_eff @ T
        
        # Project out the component along T (keep tangent)
        # Actually for imaginary time we want the full gradient
        
        return gradient.reshape(node.tensor.shape)
    
    def tdvp_step(self) -> float:
        """
        Perform one TDVP step (update all tensors once).
        Uses forward Euler: T_new = T_old + dt * gradient
        """
        # Update each tensor
        for node in self.nodes:
            gradient = self.compute_tangent_vector(node)
            
            # Euler step
            node.tensor = node.tensor + self.dt * gradient
            
            # Renormalize tensor
            norm = np.linalg.norm(node.tensor)
            if norm > 1e-15:
                node.tensor = node.tensor / norm
        
        # Normalize full state
        self.contractor.normalize_ttn()
        
        return self.contractor.compute_energy()
    
    def run(self) -> Tuple[float, np.ndarray]:
        """
        Run imaginary-time TDVP optimization.
        
        Returns:
        --------
        final_energy : float
        z_expectations : array of <Z_i> values
        """
        start_time = time.time()
        
        if self.verbose:
            print("\n" + "=" * 60)
            print("IMAGINARY-TIME TDVP OPTIMIZATION")
            print("=" * 60)
        
        prev_energy = float('inf')
        
        for step in range(self.max_steps):
            energy = self.tdvp_step()
            
            self.energy_history.append(energy)
            self.time_history.append(time.time() - start_time)
            
            if self.verbose and (step + 1) % 10 == 0:
                print(f"Step {step+1:4d}: Energy = {energy:12.8f}, "
                      f"ΔE = {abs(energy - prev_energy):10.2e}")
            
            # Check convergence
            if abs(energy - prev_energy) < self.energy_tol:
                if self.verbose:
                    print(f"\nConverged after {step+1} steps!")
                break
            
            prev_energy = energy
        
        # Compute final observables
        z_expectations = self.contractor.compute_all_Z_expectations()
        
        total_time = time.time() - start_time
        if self.verbose:
            print(f"\nTotal optimization time: {total_time:.2f}s")
            print(f"Final energy: {energy:.8f}")
        
        return energy, z_expectations


# =============================================================================
# 8. COMPARISON METRICS
# =============================================================================

def compute_state_overlap(contractor1: TTNContractor, contractor2: TTNContractor) -> float:
    """
    Compute |<Ψ₁|Ψ₂>| between two TTN states.
    """
    psi1 = contractor1.compute_full_state_vector()
    psi2 = contractor2.compute_full_state_vector()
    
    # Normalize
    psi1 = psi1 / np.linalg.norm(psi1)
    psi2 = psi2 / np.linalg.norm(psi2)
    
    return abs(np.dot(psi1.conj(), psi2))


def compute_portfolio_weights(z_expectations: np.ndarray, ham: PortfolioHamiltonian = None, 
                               method: str = 'soft') -> np.ndarray:
    """
    Convert <Z_i> expectations to portfolio weights.
    
    Methods:
        'soft': w_i = (1 + ⟨z_i⟩) / Σ(1 + ⟨z_j⟩) - continuous weights
        'hard': x_i = 1 if ⟨z_i⟩ > 0, w_i = x_i / Σx_j - binary selection
        'topk': select top K assets by ⟨z_i⟩ with equal weight
    """
    if ham is not None:
        if method == 'soft':
            return ham.extract_allocation_soft(z_expectations)
        elif method == 'hard':
            return ham.extract_allocation_hard(z_expectations)
        elif method == 'topk':
            return ham.extract_allocation_topk(z_expectations)
    
    # Default soft weighting (normalized)
    soft_x = (1 + z_expectations) / 2.0
    soft_x = np.maximum(soft_x, 0)
    total = np.sum(soft_x)
    if total < 1e-10:
        return np.ones(len(z_expectations)) / len(z_expectations)
    return soft_x / total


def compare_algorithms(dmrg_result: dict, tdvp_result: dict, ham: PortfolioHamiltonian,
                       exact_result: dict = None):
    """
    Print comprehensive comparison between DMRG and TDVP results.
    Now includes proper allocation extraction and comparison with optimal.
    """
    print("\n" + "=" * 70)
    print("ALGORITHM COMPARISON")
    print("=" * 70)
    
    # Energy comparison
    print("\n--- Ising Energy ---")
    print(f"DMRG final energy:  {dmrg_result['energy']:15.8f}")
    print(f"TDVP final energy:  {tdvp_result['energy']:15.8f}")
    print(f"Energy difference:  {abs(dmrg_result['energy'] - tdvp_result['energy']):15.2e}")
    if exact_result is not None:
        print(f"Exact energy:       {exact_result['energy']:15.8f}")
        print(f"DMRG error:         {abs(dmrg_result['energy'] - exact_result['energy']):15.2e}")
        print(f"TDVP error:         {abs(tdvp_result['energy'] - exact_result['energy']):15.2e}")
    
    # State overlap
    if 'overlap' in dmrg_result:
        print(f"\nState overlap |<Ψ_DMRG|Ψ_TDVP>|: {dmrg_result['overlap']:.6f}")
    
    # Convergence
    print("\n--- Convergence ---")
    print(f"DMRG iterations:  {len(dmrg_result['energy_history']):5d}")
    print(f"TDVP iterations:  {len(tdvp_result['energy_history']):5d}")
    print(f"DMRG wall time:   {dmrg_result['time']:.2f} s")
    print(f"TDVP wall time:   {tdvp_result['time']:.2f} s")
    
    # Extract allocations using different methods
    print("\n--- Portfolio Allocation (3 methods) ---")
    
    methods = ['soft', 'hard', 'topk']
    results = {}
    
    for method in methods:
        w_dmrg = compute_portfolio_weights(dmrg_result['z_exp'], ham, method=method)
        w_tdvp = compute_portfolio_weights(tdvp_result['z_exp'], ham, method=method)
        
        # Compute portfolio metrics
        ret_dmrg = np.dot(w_dmrg, ham.mu)
        ret_tdvp = np.dot(w_tdvp, ham.mu)
        risk_dmrg = np.sqrt(w_dmrg @ ham.cov @ w_dmrg)
        risk_tdvp = np.sqrt(w_tdvp @ ham.cov @ w_tdvp)
        sharpe_dmrg = ret_dmrg / risk_dmrg if risk_dmrg > 0 else 0
        sharpe_tdvp = ret_tdvp / risk_tdvp if risk_tdvp > 0 else 0
        
        # Count selected assets
        n_dmrg = np.sum(w_dmrg > 1e-6)
        n_tdvp = np.sum(w_tdvp > 1e-6)
        
        print(f"\n  [{method.upper()}] (target K={ham.K} assets)")
        print(f"    DMRG: {n_dmrg:2.0f} assets, Return={ret_dmrg:.4f}, Risk={risk_dmrg:.4f}, Sharpe={sharpe_dmrg:.4f}")
        print(f"    TDVP: {n_tdvp:2.0f} assets, Return={ret_tdvp:.4f}, Risk={risk_tdvp:.4f}, Sharpe={sharpe_tdvp:.4f}")
        
        results[method] = {
            'dmrg_weights': w_dmrg,
            'tdvp_weights': w_tdvp,
            'dmrg_return': ret_dmrg,
            'tdvp_return': ret_tdvp,
            'dmrg_risk': risk_dmrg,
            'tdvp_risk': risk_tdvp,
            'dmrg_sharpe': sharpe_dmrg,
            'tdvp_sharpe': sharpe_tdvp
        }
    
    # Compare with brute-force optimal (if small enough)
    if ham.n_assets <= 12:
        print("\n--- Comparison with Optimal K-Selection ---")
        try:
            opt_obj, opt_weights = ham.find_best_k_selection()
            opt_return = np.dot(opt_weights, ham.mu)
            opt_risk = np.sqrt(opt_weights @ ham.cov @ opt_weights)
            opt_sharpe = opt_return / opt_risk if opt_risk > 0 else 0
            
            print(f"  Optimal: Return={opt_return:.4f}, Risk={opt_risk:.4f}, Sharpe={opt_sharpe:.4f}")
            print(f"  Selected assets: {np.where(opt_weights > 0)[0].tolist()}")
            
            # Check if TTN found the optimal
            best_dmrg = results['topk']['dmrg_weights']
            best_tdvp = results['topk']['tdvp_weights']
            
            dmrg_match = np.allclose(np.sort(best_dmrg), np.sort(opt_weights), atol=0.01)
            tdvp_match = np.allclose(np.sort(best_tdvp), np.sort(opt_weights), atol=0.01)
            
            print(f"\n  DMRG found optimal: {'YES ✓' if dmrg_match else 'NO'}")
            print(f"  TDVP found optimal: {'YES ✓' if tdvp_match else 'NO'}")
            
            results['optimal'] = {
                'weights': opt_weights,
                'return': opt_return,
                'risk': opt_risk,
                'sharpe': opt_sharpe
            }
        except Exception as e:
            print(f"  Could not compute optimal: {e}")
    
    print("\n" + "=" * 70)
    
    return results


# =============================================================================
# 9. EXACT DIAGONALIZATION (for validation)
# =============================================================================

def exact_diagonalization(ham: PortfolioHamiltonian) -> Tuple[float, np.ndarray, np.ndarray]:
    """
    Exact diagonalization of the full Hamiltonian.
    Only for small N (N ≤ 14).
    
    Returns:
    --------
    ground_energy : float
    ground_state : array (2^N,)
    z_expectations : array (N,)
    """
    print("\n--- Exact Diagonalization of Ising Hamiltonian ---")
    
    H = ham.build_full_hamiltonian()
    
    # Find ground state
    eigenvalues, eigenvectors = np.linalg.eigh(H)
    
    ground_energy = eigenvalues[0]
    ground_state = eigenvectors[:, 0]
    
    print(f"Ground state energy: {ground_energy:.8f}")
    print(f"First few eigenvalues: {eigenvalues[:5]}")
    print(f"Energy gap: {eigenvalues[1] - eigenvalues[0]:.6f}")
    
    # Compute <Z_i> expectations
    n = ham.n_assets
    z_expectations = np.zeros(n)
    
    for i in range(n):
        # Build Z_i operator
        op = 1.0
        for j in range(n):
            if j == i:
                op = np.kron(op, ham.Z) if j > 0 else ham.Z
            else:
                op = np.kron(op, ham.I) if j > 0 else ham.I
        
        z_expectations[i] = np.dot(ground_state.conj(), op @ ground_state).real
    
    # Also find the classical ground state (best bitstring)
    print("\n--- Classical Ground State (Best Spin Configuration) ---")
    best_ising_energy, best_z, best_x = ham.find_exact_ground_state()
    n_selected = int(np.sum(best_x))
    print(f"Best classical energy: {best_ising_energy:.8f}")
    print(f"Best configuration: x = {best_x.astype(int).tolist()}")
    print(f"Number of assets selected: {n_selected} (target K={ham.K})")
    
    # Portfolio performance of best classical solution
    perf = ham.compute_portfolio_objective(best_x)
    print(f"Portfolio Return: {perf['return']:.4f}")
    print(f"Portfolio Risk: {perf['risk']:.4f}")
    print(f"Portfolio Sharpe: {perf['sharpe']:.4f}")
    
    return ground_energy, ground_state, z_expectations


# =============================================================================
# 10. VISUALIZATION
# =============================================================================

def plot_convergence(dmrg_result: dict, tdvp_result: dict, exact_energy: float = None,
                     save_path: str = None):
    """Plot energy convergence for both algorithms"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Energy vs iteration
    ax1 = axes[0]
    ax1.plot(dmrg_result['energy_history'], 'b-', linewidth=2, label='TTN-DMRG')
    ax1.plot(tdvp_result['energy_history'], 'r-', linewidth=2, label='Imag-time TDVP')
    if exact_energy is not None:
        ax1.axhline(y=exact_energy, color='k', linestyle='--', linewidth=1.5, 
                    label=f'Exact: {exact_energy:.4f}')
    ax1.set_xlabel('Iteration', fontsize=12)
    ax1.set_ylabel('Energy', fontsize=12)
    ax1.set_title('Energy Convergence', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    
    # Energy vs wall time
    ax2 = axes[1]
    ax2.plot(dmrg_result['time_history'], dmrg_result['energy_history'], 
             'b-', linewidth=2, label='TTN-DMRG')
    ax2.plot(tdvp_result['time_history'], tdvp_result['energy_history'], 
             'r-', linewidth=2, label='Imag-time TDVP')
    if exact_energy is not None:
        ax2.axhline(y=exact_energy, color='k', linestyle='--', linewidth=1.5, 
                    label=f'Exact')
    ax2.set_xlabel('Wall Time (s)', fontsize=12)
    ax2.set_ylabel('Energy', fontsize=12)
    ax2.set_title('Energy vs Wall Time', fontsize=14, fontweight='bold')
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def plot_z_expectations(dmrg_z: np.ndarray, tdvp_z: np.ndarray, exact_z: np.ndarray = None,
                        save_path: str = None):
    """Plot <Z_i> distributions"""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    n = len(dmrg_z)
    indices = np.arange(n)
    
    # Bar plot comparison
    ax1 = axes[0]
    width = 0.35
    ax1.bar(indices - width/2, dmrg_z, width, label='DMRG', alpha=0.8)
    ax1.bar(indices + width/2, tdvp_z, width, label='TDVP', alpha=0.8)
    if exact_z is not None:
        ax1.scatter(indices, exact_z, c='k', s=50, marker='x', label='Exact', zorder=5)
    ax1.set_xlabel('Asset Index', fontsize=12)
    ax1.set_ylabel('⟨Z_i⟩', fontsize=12)
    ax1.set_title('Expectation Values ⟨Z_i⟩', fontsize=14, fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Histogram of <Z_i> values
    ax2 = axes[1]
    ax2.hist(dmrg_z, bins=20, alpha=0.7, label='DMRG', density=True)
    ax2.hist(tdvp_z, bins=20, alpha=0.7, label='TDVP', density=True)
    ax2.set_xlabel('⟨Z_i⟩', fontsize=12)
    ax2.set_ylabel('Density', fontsize=12)
    ax2.set_title('Distribution of ⟨Z_i⟩', fontsize=14, fontweight='bold')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Scatter plot: DMRG vs TDVP
    ax3 = axes[2]
    ax3.scatter(dmrg_z, tdvp_z, alpha=0.7, s=50)
    ax3.plot([-1, 1], [-1, 1], 'k--', linewidth=1.5, label='y=x')
    ax3.set_xlabel('⟨Z_i⟩ (DMRG)', fontsize=12)
    ax3.set_ylabel('⟨Z_i⟩ (TDVP)', fontsize=12)
    ax3.set_title('DMRG vs TDVP', fontsize=14, fontweight='bold')
    ax3.set_xlim(-1.1, 1.1)
    ax3.set_ylim(-1.1, 1.1)
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def plot_portfolio_weights(dmrg_weights: np.ndarray, tdvp_weights: np.ndarray,
                           exact_weights: np.ndarray = None, save_path: str = None):
    """Plot portfolio weights comparison"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    n = len(dmrg_weights)
    indices = np.arange(n)
    
    # Weight comparison
    ax1 = axes[0]
    width = 0.35
    ax1.bar(indices - width/2, dmrg_weights, width, label='DMRG', alpha=0.8, color='blue')
    ax1.bar(indices + width/2, tdvp_weights, width, label='TDVP', alpha=0.8, color='red')
    if exact_weights is not None:
        ax1.scatter(indices, exact_weights, c='k', s=50, marker='x', label='Exact', zorder=5)
    ax1.set_xlabel('Asset Index', fontsize=12)
    ax1.set_ylabel('Weight w_i', fontsize=12)
    ax1.set_title('Portfolio Weights', fontsize=14, fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Cumulative weights
    ax2 = axes[1]
    sorted_dmrg = np.sort(dmrg_weights)[::-1]
    sorted_tdvp = np.sort(tdvp_weights)[::-1]
    ax2.plot(np.cumsum(sorted_dmrg) / np.sum(dmrg_weights), 'b-', linewidth=2, label='DMRG')
    ax2.plot(np.cumsum(sorted_tdvp) / np.sum(tdvp_weights), 'r-', linewidth=2, label='TDVP')
    ax2.set_xlabel('Number of Assets', fontsize=12)
    ax2.set_ylabel('Cumulative Weight Fraction', fontsize=12)
    ax2.set_title('Concentration Curve', fontsize=14, fontweight='bold')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def plot_bond_dimension_study(bond_dims: List[int], dmrg_energies: List[float],
                               tdvp_energies: List[float], exact_energy: float,
                               save_path: str = None):
    """Plot energy error vs bond dimension"""
    fig, ax = plt.subplots(figsize=(8, 5))
    
    dmrg_errors = np.abs(np.array(dmrg_energies) - exact_energy)
    tdvp_errors = np.abs(np.array(tdvp_energies) - exact_energy)
    
    ax.semilogy(bond_dims, dmrg_errors, 'bo-', markersize=10, linewidth=2, label='TTN-DMRG')
    ax.semilogy(bond_dims, tdvp_errors, 'rs-', markersize=10, linewidth=2, label='Imag-time TDVP')
    
    ax.set_xlabel('Bond Dimension χ', fontsize=12)
    ax.set_ylabel('|E - E_exact|', fontsize=12)
    ax.set_title('Energy Error vs Bond Dimension', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


# =============================================================================
# 11. MAIN EXECUTION
# =============================================================================

def generate_portfolio_data(n_assets: int, n_sectors: int = None, 
                            seed: int = 42) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate synthetic portfolio data with cluster structure.
    
    Returns: mu (returns), cov (covariance), hrp_order (HRP ordering)
    """
    np.random.seed(seed)
    
    if n_sectors is None:
        n_sectors = max(2, n_assets // 5)
    
    assets_per_sector = n_assets // n_sectors
    
    # Expected returns
    mu = np.random.uniform(0.05, 0.15, size=n_assets)
    
    # Build block-diagonal correlation structure
    corr_matrix = np.eye(n_assets) * 0.3
    
    for sector in range(n_sectors):
        start = sector * assets_per_sector
        end = min(start + assets_per_sector, n_assets)
        
        within_corr = np.random.uniform(0.5, 0.8)
        corr_matrix[start:end, start:end] = within_corr
        
        if sector > 0:
            prev_start = (sector - 1) * assets_per_sector
            cross_corr = np.random.uniform(0.1, 0.3)
            corr_matrix[start:end, prev_start:start] = cross_corr
            corr_matrix[prev_start:start, start:end] = cross_corr
    
    np.fill_diagonal(corr_matrix, 1.0)
    
    # Add noise
    noise = np.random.randn(n_assets, n_assets) * 0.05
    corr_matrix = corr_matrix + noise
    corr_matrix = (corr_matrix + corr_matrix.T) / 2
    np.fill_diagonal(corr_matrix, 1.0)
    corr_matrix = np.clip(corr_matrix, -0.99, 0.99)
    np.fill_diagonal(corr_matrix, 1.0)
    
    # Convert to covariance
    std_devs = np.random.uniform(0.1, 0.3, n_assets)
    cov = np.outer(std_devs, std_devs) * corr_matrix
    
    # Ensure positive definiteness
    eigvals = np.linalg.eigvalsh(cov)
    if eigvals.min() < 0:
        cov += np.eye(n_assets) * (abs(eigvals.min()) + 0.001)
    
    # HRP ordering
    corr = np.corrcoef(np.random.multivariate_normal(mu, cov, size=1000).T)
    dist = np.sqrt(0.5 * (1 - corr))
    dist_condensed = squareform(dist, checks=False)
    Z = linkage(dist_condensed, method="ward")
    hrp_order = leaves_list(Z)
    
    # Reorder
    cov_hrp = cov[np.ix_(hrp_order, hrp_order)]
    mu_hrp = mu[hrp_order]
    
    return mu_hrp, cov_hrp, hrp_order


def run_validation_test(n_assets: int = 8, bond_dim: int = 8, target_assets: int = None):
    """
    Validation test: compare TTN optimization with exact diagonalization.
    
    This test verifies that:
    1. TTN algorithms converge to the Ising ground state energy
    2. The extracted portfolio allocation matches the optimal K-selection
    """
    print("\n" + "=" * 70)
    print(f"VALIDATION TEST: N = {n_assets} ASSETS")
    print("=" * 70)
    
    # Generate data
    mu, cov, hrp_order = generate_portfolio_data(n_assets, n_sectors=2, seed=123)
    
    # Target number of assets to select
    if target_assets is None:
        target_assets = max(2, n_assets // 2)
    
    print(f"\nProblem setup:")
    print(f"  - {n_assets} assets")
    print(f"  - Target K = {target_assets} assets to select")
    print(f"  - Expected returns: min={mu.min():.4f}, max={mu.max():.4f}")
    print(f"  - Volatilities: min={np.sqrt(np.diag(cov)).min():.4f}, max={np.sqrt(np.diag(cov)).max():.4f}")
    
    # Create Hamiltonian with QUBO formulation
    ham = PortfolioHamiltonian(mu, cov, risk_aversion=1.0, target_assets=target_assets)
    
    print(f"\nHamiltonian parameters:")
    print(f"  - Risk aversion λ = {ham.lam}")
    print(f"  - Penalty strength A = {ham.A:.4f}")
    print(f"  - Target assets K = {ham.K}")
    
    # Find brute-force optimal K-selection
    print("\n--- Brute-Force Optimal K-Selection ---")
    opt_obj, opt_weights = ham.find_best_k_selection()
    opt_return = np.dot(opt_weights, ham.mu)
    opt_risk = np.sqrt(opt_weights @ ham.cov @ opt_weights)
    opt_sharpe = opt_return / opt_risk if opt_risk > 0 else 0
    opt_selected = np.where(opt_weights > 0)[0]
    
    print(f"Optimal assets: {opt_selected.tolist()}")
    print(f"Optimal Return: {opt_return:.4f}")
    print(f"Optimal Risk:   {opt_risk:.4f}")
    print(f"Optimal Sharpe: {opt_sharpe:.4f}")
    
    # Exact diagonalization of Ising Hamiltonian
    exact_energy, exact_state, exact_z = exact_diagonalization(ham)
    
    # Build TTN from simple binary tree (balanced)
    labels = [f"Asset_{i}" for i in range(n_assets)]
    
    # Create balanced binary tree linkage
    n = n_assets
    Z_balanced = []
    current_indices = list(range(n))
    next_idx = n
    
    while len(current_indices) > 1:
        new_indices = []
        for i in range(0, len(current_indices) - 1, 2):
            Z_balanced.append([current_indices[i], current_indices[i+1], 
                              i * 0.1, 2])
            new_indices.append(next_idx)
            next_idx += 1
        if len(current_indices) % 2 == 1:
            new_indices.append(current_indices[-1])
        current_indices = new_indices
    
    Z_balanced = np.array(Z_balanced)
    
    # Build TTN - DMRG version
    root_dmrg, nodes_dmrg = build_ttn_from_linkage(Z_balanced, labels, 
                                                    phys_dim=2, bond_dim=bond_dim,
                                                    random_seed=42)
    
    # Build TTN - TDVP version (same initial state)
    root_tdvp, nodes_tdvp = build_ttn_from_linkage(Z_balanced, labels,
                                                    phys_dim=2, bond_dim=bond_dim,
                                                    random_seed=42)
    
    # Create contractors
    contractor_dmrg = TTNContractor(root_dmrg, nodes_dmrg, ham)
    contractor_tdvp = TTNContractor(root_tdvp, nodes_tdvp, ham)
    
    # Run DMRG
    print(f"\nRunning TTN-DMRG with bond dimension χ = {bond_dim}...")
    dmrg = TTN_DMRG(contractor_dmrg, max_sweeps=50, energy_tol=1e-10, verbose=True)
    dmrg_energy, dmrg_z = dmrg.run()
    
    # Run TDVP
    print(f"\nRunning Imaginary-Time TDVP with bond dimension χ = {bond_dim}...")
    tdvp = TTN_TDVP(contractor_tdvp, dt=0.02, max_steps=300, energy_tol=1e-10, verbose=True)
    tdvp_energy, tdvp_z = tdvp.run()
    
    # Compute overlap
    overlap = compute_state_overlap(contractor_dmrg, contractor_tdvp)
    
    # Results
    print("\n" + "=" * 70)
    print("VALIDATION RESULTS: ISING ENERGY")
    print("=" * 70)
    print(f"\nExact Ising ground state energy: {exact_energy:.8f}")
    print(f"DMRG energy:                     {dmrg_energy:.8f} (error: {abs(dmrg_energy - exact_energy):.2e})")
    print(f"TDVP energy:                     {tdvp_energy:.8f} (error: {abs(tdvp_energy - exact_energy):.2e})")
    print(f"\nState overlap |<Ψ_DMRG|Ψ_TDVP>|: {overlap:.6f}")
    
    # Extract portfolio allocations
    print("\n" + "=" * 70)
    print("PORTFOLIO ALLOCATION EXTRACTION")
    print("=" * 70)
    
    # Method 1: Hard thresholding (⟨z_i⟩ > 0 → selected)
    print("\n[HARD THRESHOLD] x_i = 1 if ⟨z_i⟩ > 0")
    dmrg_hard = ham.extract_allocation_hard(dmrg_z)
    tdvp_hard = ham.extract_allocation_hard(tdvp_z)
    exact_hard = ham.extract_allocation_hard(exact_z)
    
    print(f"  Exact selected: {np.where(exact_hard > 0)[0].tolist()}")
    print(f"  DMRG selected:  {np.where(dmrg_hard > 0)[0].tolist()}")
    print(f"  TDVP selected:  {np.where(tdvp_hard > 0)[0].tolist()}")
    
    # Method 2: Top-K selection
    print(f"\n[TOP-K] Select top {target_assets} by ⟨z_i⟩")
    dmrg_topk = ham.extract_allocation_topk(dmrg_z)
    tdvp_topk = ham.extract_allocation_topk(tdvp_z)
    exact_topk = ham.extract_allocation_topk(exact_z)
    
    dmrg_selected = np.where(dmrg_topk > 0)[0]
    tdvp_selected = np.where(tdvp_topk > 0)[0]
    exact_selected_topk = np.where(exact_topk > 0)[0]
    
    print(f"  Exact (from ⟨z⟩): {exact_selected_topk.tolist()}")
    print(f"  DMRG selected:    {dmrg_selected.tolist()}")
    print(f"  TDVP selected:    {tdvp_selected.tolist()}")
    print(f"  TRUE OPTIMAL:     {opt_selected.tolist()}")
    
    # Check if TTN found the optimal
    dmrg_correct = set(dmrg_selected) == set(opt_selected)
    tdvp_correct = set(tdvp_selected) == set(opt_selected)
    exact_correct = set(exact_selected_topk) == set(opt_selected)
    
    print(f"\n  Exact Ising GS found optimal: {'YES ✓' if exact_correct else 'NO ✗'}")
    print(f"  DMRG found optimal:           {'YES ✓' if dmrg_correct else 'NO ✗'}")
    print(f"  TDVP found optimal:           {'YES ✓' if tdvp_correct else 'NO ✗'}")
    
    # Portfolio performance comparison
    print("\n" + "=" * 70)
    print("PORTFOLIO PERFORMANCE (using Top-K allocation)")
    print("=" * 70)
    
    def portfolio_metrics(weights, name):
        ret = np.dot(weights, mu)
        risk = np.sqrt(weights @ cov @ weights)
        sharpe = ret / risk if risk > 0 else 0
        print(f"  {name:12s}: Return={ret:.4f}, Risk={risk:.4f}, Sharpe={sharpe:.4f}")
        return ret, risk, sharpe
    
    portfolio_metrics(opt_weights, "OPTIMAL")
    portfolio_metrics(dmrg_topk, "DMRG")
    portfolio_metrics(tdvp_topk, "TDVP")
    
    # Tolerance check
    tol = 0.5  # Relaxed tolerance for energy
    dmrg_pass = abs(dmrg_energy - exact_energy) < tol
    tdvp_pass = abs(tdvp_energy - exact_energy) < tol
    
    print(f"\n--- VALIDATION STATUS ---")
    print(f"  DMRG energy convergence: {'PASSED ✓' if dmrg_pass else 'FAILED ✗'} (tol={tol})")
    print(f"  TDVP energy convergence: {'PASSED ✓' if tdvp_pass else 'FAILED ✗'} (tol={tol})")
    print(f"  DMRG found optimal portfolio: {'PASSED ✓' if dmrg_correct else 'FAILED ✗'}")
    print(f"  TDVP found optimal portfolio: {'PASSED ✓' if tdvp_correct else 'FAILED ✗'}")
    
    return {
        'exact_energy': exact_energy,
        'dmrg_energy': dmrg_energy,
        'tdvp_energy': tdvp_energy,
        'exact_z': exact_z,
        'dmrg_z': dmrg_z,
        'tdvp_z': tdvp_z,
        'dmrg_history': dmrg.energy_history,
        'tdvp_history': tdvp.energy_history,
        'dmrg_time': dmrg.time_history,
        'tdvp_time': tdvp.time_history,
        'optimal_weights': opt_weights,
        'dmrg_weights': dmrg_topk,
        'tdvp_weights': tdvp_topk,
        'dmrg_correct': dmrg_correct,
        'tdvp_correct': tdvp_correct
    }


def run_bond_dimension_study(n_assets: int = 8, bond_dims: List[int] = None):
    """
    Study how energy converges with bond dimension.
    """
    if bond_dims is None:
        bond_dims = [2, 4, 8, 16]
    
    print("\n" + "=" * 70)
    print(f"BOND DIMENSION STUDY: N = {n_assets} ASSETS")
    print("=" * 70)
    
    # Generate data
    mu, cov, _ = generate_portfolio_data(n_assets, n_sectors=2, seed=456)
    ham = PortfolioHamiltonian(mu, cov, risk_aversion=1.0)
    
    # Exact energy
    exact_energy, _, _ = exact_diagonalization(ham)
    
    labels = [f"Asset_{i}" for i in range(n_assets)]
    
    # Balanced binary tree
    n = n_assets
    Z_balanced = []
    current_indices = list(range(n))
    next_idx = n
    
    while len(current_indices) > 1:
        new_indices = []
        for i in range(0, len(current_indices) - 1, 2):
            Z_balanced.append([current_indices[i], current_indices[i+1], i * 0.1, 2])
            new_indices.append(next_idx)
            next_idx += 1
        if len(current_indices) % 2 == 1:
            new_indices.append(current_indices[-1])
        current_indices = new_indices
    
    Z_balanced = np.array(Z_balanced)
    
    dmrg_energies = []
    tdvp_energies = []
    
    for bd in bond_dims:
        print(f"\n--- Bond dimension χ = {bd} ---")
        
        # DMRG
        root, nodes = build_ttn_from_linkage(Z_balanced, labels, phys_dim=2, 
                                             bond_dim=bd, random_seed=42)
        contractor = TTNContractor(root, nodes, ham)
        dmrg = TTN_DMRG(contractor, max_sweeps=30, energy_tol=1e-10, verbose=False)
        e_dmrg, _ = dmrg.run()
        dmrg_energies.append(e_dmrg)
        
        # TDVP
        root, nodes = build_ttn_from_linkage(Z_balanced, labels, phys_dim=2,
                                             bond_dim=bd, random_seed=42)
        contractor = TTNContractor(root, nodes, ham)
        tdvp = TTN_TDVP(contractor, dt=0.05, max_steps=200, energy_tol=1e-10, verbose=False)
        e_tdvp, _ = tdvp.run()
        tdvp_energies.append(e_tdvp)
        
        print(f"  DMRG: E = {e_dmrg:.8f}, error = {abs(e_dmrg - exact_energy):.2e}")
        print(f"  TDVP: E = {e_tdvp:.8f}, error = {abs(e_tdvp - exact_energy):.2e}")
    
    return {
        'bond_dims': bond_dims,
        'dmrg_energies': dmrg_energies,
        'tdvp_energies': tdvp_energies,
        'exact_energy': exact_energy
    }


def main():
    """Main execution: full comparison pipeline"""
    import os
    script_dir = os.path.dirname(os.path.abspath(__file__))
    
    print("=" * 70)
    print("TTN VARIATIONAL PORTFOLIO OPTIMIZATION")
    print("Comparing TTN-DMRG vs Imaginary-Time TDVP")
    print("=" * 70)
    
    # =========================================================================
    # 1. VALIDATION TEST (N=8)
    # =========================================================================
    validation_results = run_validation_test(n_assets=8, bond_dim=8)
    
    # Plot validation results
    plot_convergence(
        {'energy_history': validation_results['dmrg_history'],
         'time_history': validation_results['dmrg_time']},
        {'energy_history': validation_results['tdvp_history'],
         'time_history': validation_results['tdvp_time']},
        exact_energy=validation_results['exact_energy'],
        save_path=os.path.join(script_dir, 'validation_convergence.png')
    )
    
    plot_z_expectations(
        validation_results['dmrg_z'],
        validation_results['tdvp_z'],
        exact_z=validation_results['exact_z'],
        save_path=os.path.join(script_dir, 'validation_z_expectations.png')
    )
    
    # =========================================================================
    # 2. BOND DIMENSION STUDY
    # =========================================================================
    bd_results = run_bond_dimension_study(n_assets=8, bond_dims=[2, 4, 8, 16])
    
    plot_bond_dimension_study(
        bd_results['bond_dims'],
        bd_results['dmrg_energies'],
        bd_results['tdvp_energies'],
        bd_results['exact_energy'],
        save_path=os.path.join(script_dir, 'bond_dimension_study.png')
    )
    
    # =========================================================================
    # 3. FULL COMPARISON (N=12)
    # =========================================================================
    print("\n" + "=" * 70)
    print("FULL COMPARISON: N = 12 ASSETS")
    print("=" * 70)
    
    n_assets = 12
    bond_dim = 8
    
    mu, cov, hrp_order = generate_portfolio_data(n_assets, n_sectors=3, seed=789)
    ham = PortfolioHamiltonian(mu, cov, risk_aversion=1.0)
    
    # Exact solution
    exact_energy, exact_state, exact_z = exact_diagonalization(ham)
    exact_weights = compute_portfolio_weights(exact_z)
    
    # HRP-based tree
    labels = [f"Asset_{i}" for i in range(n_assets)]
    corr = np.corrcoef(np.random.multivariate_normal(mu, cov, size=1000).T)
    dist = np.sqrt(0.5 * (1 - corr))
    Z_hrp = linkage(squareform(dist, checks=False), method="ward")
    
    # Run DMRG
    root_dmrg, nodes_dmrg = build_ttn_from_linkage(Z_hrp, labels, phys_dim=2, 
                                                    bond_dim=bond_dim, random_seed=42)
    contractor_dmrg = TTNContractor(root_dmrg, nodes_dmrg, ham)
    dmrg = TTN_DMRG(contractor_dmrg, max_sweeps=50, energy_tol=1e-10, verbose=True)
    t0 = time.time()
    dmrg_energy, dmrg_z = dmrg.run()
    dmrg_time = time.time() - t0
    
    # Run TDVP
    root_tdvp, nodes_tdvp = build_ttn_from_linkage(Z_hrp, labels, phys_dim=2,
                                                    bond_dim=bond_dim, random_seed=42)
    contractor_tdvp = TTNContractor(root_tdvp, nodes_tdvp, ham)
    tdvp = TTN_TDVP(contractor_tdvp, dt=0.02, max_steps=500, energy_tol=1e-10, verbose=True)
    t0 = time.time()
    tdvp_energy, tdvp_z = tdvp.run()
    tdvp_time = time.time() - t0
    
    # Overlap
    overlap = compute_state_overlap(contractor_dmrg, contractor_tdvp)
    
    # Compare
    dmrg_result = {
        'energy': dmrg_energy,
        'z_exp': dmrg_z,
        'energy_history': dmrg.energy_history,
        'time_history': dmrg.time_history,
        'time': dmrg_time,
        'overlap': overlap
    }
    
    tdvp_result = {
        'energy': tdvp_energy,
        'z_exp': tdvp_z,
        'energy_history': tdvp.energy_history,
        'time_history': tdvp.time_history,
        'time': tdvp_time
    }
    
    comparison = compare_algorithms(dmrg_result, tdvp_result, ham)
    
    # Plot final results
    plot_convergence(
        dmrg_result, tdvp_result,
        exact_energy=exact_energy,
        save_path=os.path.join(script_dir, 'full_comparison_convergence.png')
    )
    
    plot_z_expectations(
        dmrg_z, tdvp_z, exact_z=exact_z,
        save_path=os.path.join(script_dir, 'full_comparison_z.png')
    )
    
    plot_portfolio_weights(
        comparison['dmrg_weights'], comparison['tdvp_weights'],
        exact_weights=exact_weights,
        save_path=os.path.join(script_dir, 'full_comparison_weights.png')
    )
    
    # =========================================================================
    # FINAL SUMMARY TABLE
    # =========================================================================
    print("\n" + "=" * 70)
    print("FINAL SUMMARY TABLE")
    print("=" * 70)
    print(f"\n{'Metric':<35} | {'DMRG':>15} | {'TDVP':>15} | {'Exact':>15}")
    print("-" * 85)
    print(f"{'Ground State Energy':<35} | {dmrg_energy:>15.6f} | {tdvp_energy:>15.6f} | {exact_energy:>15.6f}")
    print(f"{'Energy Error':<35} | {abs(dmrg_energy-exact_energy):>15.2e} | {abs(tdvp_energy-exact_energy):>15.2e} | {0:>15.2e}")
    print(f"{'Iterations to Converge':<35} | {len(dmrg.energy_history):>15d} | {len(tdvp.energy_history):>15d} | {'N/A':>15}")
    print(f"{'Wall Time (s)':<35} | {dmrg_time:>15.2f} | {tdvp_time:>15.2f} | {'N/A':>15}")
    print(f"{'State Overlap with Partner':<35} | {overlap:>15.6f} | {overlap:>15.6f} | {'N/A':>15}")
    print(f"{'Portfolio Return':<35} | {comparison['dmrg_return']:>15.4f} | {comparison['tdvp_return']:>15.4f} | {np.dot(exact_weights, mu):>15.4f}")
    print(f"{'Portfolio Risk':<35} | {comparison['dmrg_risk']:>15.4f} | {comparison['tdvp_risk']:>15.4f} | {np.sqrt(exact_weights @ cov @ exact_weights):>15.4f}")
    
    print("\n" + "=" * 70)
    print("INTERPRETATION")
    print("=" * 70)
    print("""
1. DMRG vs TDVP Performance:
   - DMRG typically converges faster in iterations due to direct eigenvalue optimization
   - TDVP provides smoother convergence but may require more steps
   - Both methods achieve comparable accuracy when properly converged

2. Bond Dimension Scaling:
   - Higher bond dimensions capture more entanglement/correlations
   - Diminishing returns beyond the effective rank of the correlation structure
   - Memory scales as O(χ³) for internal nodes

3. When TTN Optimization Beats Classical Solvers:
   - TTN exploits the hierarchical structure from HRP clustering
   - Efficient for portfolios with clear sector/block structure
   - Scales better than exact diagonalization (exponential in N)
   - The HRP tree topology naturally captures correlation clusters

4. Limitations:
   - Full exact contraction still exponential for validation
   - For production use, approximate contraction methods needed
   - Real portfolios may need larger bond dimensions

5. Recommendations:
   - Use DMRG for faster convergence when accuracy matters
   - Use TDVP for smoother optimization landscapes
   - Bond dimension χ ≈ 8-16 often sufficient for structured portfolios
""")
    print("=" * 70)
    
    return {
        'validation': validation_results,
        'bond_dim_study': bd_results,
        'dmrg_result': dmrg_result,
        'tdvp_result': tdvp_result,
        'comparison': comparison
    }


def compute_optimal_weights(n_assets: int = 10, target_k: int = 4, 
                             risk_aversion: float = 1.0, seed: int = 42):
    """
    Compute and display optimal portfolio weights using multiple methods.
    
    This function shows:
    1. Brute-force optimal K-selection (discrete)
    2. Markowitz analytical solution (continuous)
    3. TTN-DMRG solution
    
    Parameters:
    -----------
    n_assets : int
        Number of assets in portfolio
    target_k : int
        Number of assets to select for K-selection problem
    risk_aversion : float
        λ parameter for mean-variance optimization
    seed : int
        Random seed for data generation
    """
    print("\n" + "=" * 70)
    print("OPTIMAL PORTFOLIO WEIGHTS COMPUTATION")
    print("=" * 70)
    
    # Generate portfolio data
    mu, cov, _ = generate_portfolio_data(n_assets, n_sectors=max(2, n_assets//4), seed=seed)
    
    print(f"\nPortfolio Setup:")
    print(f"  Number of assets: {n_assets}")
    print(f"  Target assets to select (K): {target_k}")
    print(f"  Risk aversion (λ): {risk_aversion}")
    
    # Display asset characteristics
    print(f"\nAsset Characteristics:")
    print(f"  {'Asset':<8} | {'Return':>10} | {'Volatility':>10}")
    print(f"  {'-'*8}-+-{'-'*10}-+-{'-'*10}")
    for i in range(n_assets):
        vol = np.sqrt(cov[i, i])
        print(f"  {i:<8} | {mu[i]:>10.4f} | {vol:>10.4f}")
    
    # =========================================================================
    # METHOD 1: Brute-Force Optimal K-Selection
    # =========================================================================
    print("\n" + "-" * 70)
    print("METHOD 1: OPTIMAL K-SELECTION (Select best K assets, equal weight)")
    print("-" * 70)
    
    ham = PortfolioHamiltonian(mu, cov, risk_aversion=risk_aversion, target_assets=target_k)
    opt_obj, opt_weights_k = ham.find_best_k_selection()
    
    opt_return_k = np.dot(opt_weights_k, mu)
    opt_risk_k = np.sqrt(opt_weights_k @ cov @ opt_weights_k)
    opt_sharpe_k = opt_return_k / opt_risk_k if opt_risk_k > 0 else 0
    
    print(f"\n  Selected assets: {np.where(opt_weights_k > 0)[0].tolist()}")
    print(f"\n  Optimal Weights:")
    for i in range(n_assets):
        if opt_weights_k[i] > 0:
            print(f"    Asset {i}: {opt_weights_k[i]:.4f} ({opt_weights_k[i]*100:.1f}%)")
    
    print(f"\n  Portfolio Metrics:")
    print(f"    Expected Return: {opt_return_k:.4f} ({opt_return_k*100:.2f}%)")
    print(f"    Risk (Std Dev):  {opt_risk_k:.4f} ({opt_risk_k*100:.2f}%)")
    print(f"    Sharpe Ratio:    {opt_sharpe_k:.4f}")
    
    # =========================================================================
    # METHOD 2: Markowitz Analytical Solution (Continuous Weights)
    # =========================================================================
    print("\n" + "-" * 70)
    print("METHOD 2: MARKOWITZ ANALYTICAL SOLUTION (Continuous weights)")
    print("-" * 70)
    
    # Unconstrained solution: w* = (1/λ) Σ^{-1} μ
    try:
        cov_inv = np.linalg.inv(cov + 1e-8 * np.eye(n_assets))
        w_raw = (1.0 / risk_aversion) * cov_inv @ mu
        
        # Normalize to sum to 1 (budget constraint)
        w_markowitz = w_raw / np.sum(np.abs(w_raw))
        
        # For long-only, clip negatives
        w_markowitz_long = np.maximum(w_markowitz, 0)
        if np.sum(w_markowitz_long) > 0:
            w_markowitz_long = w_markowitz_long / np.sum(w_markowitz_long)
        
        ret_markowitz = np.dot(w_markowitz_long, mu)
        risk_markowitz = np.sqrt(w_markowitz_long @ cov @ w_markowitz_long)
        sharpe_markowitz = ret_markowitz / risk_markowitz if risk_markowitz > 0 else 0
        
        print(f"\n  Markowitz Weights (long-only, normalized):")
        for i in range(n_assets):
            if w_markowitz_long[i] > 0.001:
                print(f"    Asset {i}: {w_markowitz_long[i]:.4f} ({w_markowitz_long[i]*100:.1f}%)")
        
        print(f"\n  Portfolio Metrics:")
        print(f"    Expected Return: {ret_markowitz:.4f} ({ret_markowitz*100:.2f}%)")
        print(f"    Risk (Std Dev):  {risk_markowitz:.4f} ({risk_markowitz*100:.2f}%)")
        print(f"    Sharpe Ratio:    {sharpe_markowitz:.4f}")
        
    except np.linalg.LinAlgError:
        print("  Could not compute Markowitz solution (singular covariance)")
        w_markowitz_long = None
    
    # =========================================================================
    # METHOD 3: TTN-DMRG Solution
    # =========================================================================
    print("\n" + "-" * 70)
    print("METHOD 3: TTN-DMRG VARIATIONAL SOLUTION")
    print("-" * 70)
    
    # Build TTN
    labels = [f"Asset_{i}" for i in range(n_assets)]
    
    # Create balanced binary tree
    n = n_assets
    Z_balanced = []
    current_indices = list(range(n))
    next_idx = n
    
    while len(current_indices) > 1:
        new_indices = []
        for i in range(0, len(current_indices) - 1, 2):
            Z_balanced.append([current_indices[i], current_indices[i+1], i * 0.1, 2])
            new_indices.append(next_idx)
            next_idx += 1
        if len(current_indices) % 2 == 1:
            new_indices.append(current_indices[-1])
        current_indices = new_indices
    
    Z_balanced = np.array(Z_balanced)
    
    # Run DMRG with good bond dimension
    bond_dim = min(16, 2**n_assets)
    root, nodes = build_ttn_from_linkage(Z_balanced, labels, phys_dim=2, 
                                         bond_dim=bond_dim, random_seed=42)
    contractor = TTNContractor(root, nodes, ham)
    
    print(f"\n  Running TTN-DMRG (bond_dim={bond_dim})...")
    dmrg = TTN_DMRG(contractor, max_sweeps=50, energy_tol=1e-10, verbose=False)
    dmrg_energy, dmrg_z = dmrg.run()
    
    print(f"  Converged in {len(dmrg.energy_history)} sweeps")
    print(f"  Final Ising energy: {dmrg_energy:.6f}")
    
    # Extract allocation using different methods
    print(f"\n  ⟨Z_i⟩ values from ground state:")
    for i in range(n_assets):
        marker = "✓" if dmrg_z[i] > 0 else " "
        print(f"    Asset {i}: ⟨Z⟩ = {dmrg_z[i]:+.4f} {marker}")
    
    # Top-K allocation
    w_ttn_topk = ham.extract_allocation_topk(dmrg_z)
    ttn_selected = np.where(w_ttn_topk > 0)[0]
    
    ret_ttn = np.dot(w_ttn_topk, mu)
    risk_ttn = np.sqrt(w_ttn_topk @ cov @ w_ttn_topk)
    sharpe_ttn = ret_ttn / risk_ttn if risk_ttn > 0 else 0
    
    print(f"\n  TTN Selected Assets (top-{target_k}): {ttn_selected.tolist()}")
    print(f"\n  TTN Weights:")
    for i in range(n_assets):
        if w_ttn_topk[i] > 0:
            print(f"    Asset {i}: {w_ttn_topk[i]:.4f} ({w_ttn_topk[i]*100:.1f}%)")
    
    print(f"\n  Portfolio Metrics:")
    print(f"    Expected Return: {ret_ttn:.4f} ({ret_ttn*100:.2f}%)")
    print(f"    Risk (Std Dev):  {risk_ttn:.4f} ({risk_ttn*100:.2f}%)")
    print(f"    Sharpe Ratio:    {sharpe_ttn:.4f}")
    
    # Soft allocation
    w_ttn_soft = ham.extract_allocation_soft(dmrg_z)
    
    print(f"\n  TTN Soft Weights (continuous from ⟨Z⟩):")
    for i in range(n_assets):
        if w_ttn_soft[i] > 0.01:
            print(f"    Asset {i}: {w_ttn_soft[i]:.4f} ({w_ttn_soft[i]*100:.1f}%)")
    
    # =========================================================================
    # SUMMARY COMPARISON
    # =========================================================================
    print("\n" + "=" * 70)
    print("SUMMARY: OPTIMAL PORTFOLIO ALLOCATION")
    print("=" * 70)
    
    print(f"\n{'Method':<25} | {'Return':>8} | {'Risk':>8} | {'Sharpe':>8} | Selected Assets")
    print(f"{'-'*25}-+-{'-'*8}-+-{'-'*8}-+-{'-'*8}-+-{'-'*20}")
    
    opt_selected = np.where(opt_weights_k > 0)[0].tolist()
    print(f"{'Optimal K-Selection':<25} | {opt_return_k:>8.4f} | {opt_risk_k:>8.4f} | {opt_sharpe_k:>8.4f} | {opt_selected}")
    
    if w_markowitz_long is not None:
        mark_selected = np.where(w_markowitz_long > 0.01)[0].tolist()
        print(f"{'Markowitz (long-only)':<25} | {ret_markowitz:>8.4f} | {risk_markowitz:>8.4f} | {sharpe_markowitz:>8.4f} | {mark_selected}")
    
    print(f"{'TTN-DMRG (top-K)':<25} | {ret_ttn:>8.4f} | {risk_ttn:>8.4f} | {sharpe_ttn:>8.4f} | {ttn_selected.tolist()}")
    
    # Check if TTN found optimal
    ttn_match = set(ttn_selected) == set(opt_selected)
    print(f"\n{'='*70}")
    print(f"TTN found optimal K-selection: {'YES ✓' if ttn_match else 'NO ✗'}")
    print(f"{'='*70}")
    
    return {
        'optimal_k_weights': opt_weights_k,
        'markowitz_weights': w_markowitz_long,
        'ttn_weights': w_ttn_topk,
        'ttn_soft_weights': w_ttn_soft,
        'mu': mu,
        'cov': cov
    }


if __name__ == "__main__":
    # Run a quick example to show optimal weights
    print("\n" + "=" * 70)
    print("QUICK EXAMPLE: OPTIMAL PORTFOLIO WEIGHTS")
    print("=" * 70)
    
    # Small example to show optimal weights clearly
    weights_result = compute_optimal_weights(n_assets=8, target_k=3, risk_aversion=1.0, seed=42)
    
    print("\n\nNow running full validation and comparison...")
    results = main()
