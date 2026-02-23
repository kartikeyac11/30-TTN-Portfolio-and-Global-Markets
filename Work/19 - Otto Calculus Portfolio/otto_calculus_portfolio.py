# =============================================================================
# Portfolio Allocation via Otto's Calculus (Wasserstein Gradient Flow)
# 
# Models probability flow as gradient descent in the space of probability
# measures, using the Wasserstein-2 metric structure.
#
# Reference: Felix Otto (2001), "The geometry of dissipative evolution equations"
# =============================================================================

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import squareform
from typing import Tuple, List, Dict
import time

# Try GPU acceleration
try:
    import torch
    if torch.cuda.is_available():
        DEVICE = torch.device("cuda")
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    else:
        DEVICE = torch.device("cpu")
        print("Using CPU")
except ImportError:
    DEVICE = None
    print("PyTorch not available, using NumPy")

# =============================================================================
# 1. OTTO'S CALCULUS: WASSERSTEIN GRADIENT FLOW
# =============================================================================

class WassersteinGradientFlow:
    """
    Implements gradient flow of free energy in Wasserstein space.
    
    The free energy functional:
        F[p] = Σ p_n ρ_n - λ Σ p_n μ_n + T Σ p_n log(p_n)
    
    The Wasserstein gradient flow (Otto's formulation):
        ∂p/∂t = ∇·(p ∇(δF/δp))
    
    On a discrete graph (tree), this becomes:
        dp_i/dt = Σ_j w_ij (p_j ∂F/∂p_j - p_i ∂F/∂p_i)
    
    where w_ij encodes the graph structure (tree adjacency weighted by distance).
    """
    
    def __init__(self, n_assets: int, risks: np.ndarray, returns: np.ndarray,
                 adjacency_matrix: np.ndarray = None):
        """
        Args:
            n_assets: Number of assets
            risks: Array of asset variances (ρ_n)
            returns: Array of expected returns (μ_n)  
            adjacency_matrix: Graph Laplacian or adjacency (if None, uses complete graph)
        """
        self.n = n_assets
        self.risks = risks
        self.returns = returns
        
        # Graph structure for transport
        if adjacency_matrix is not None:
            self.W = adjacency_matrix
        else:
            # Default: complete graph with uniform weights
            self.W = np.ones((n_assets, n_assets)) / n_assets
            np.fill_diagonal(self.W, 0)
        
        # Normalize rows
        row_sums = self.W.sum(axis=1, keepdims=True)
        self.W = self.W / (row_sums + 1e-10)
    
    def free_energy(self, p: np.ndarray, T: float, lamb: float) -> float:
        """
        Compute free energy F[p] = Σ p_n ρ_n - λ Σ p_n μ_n + T Σ p_n log(p_n)
        """
        # Avoid log(0)
        p_safe = np.maximum(p, 1e-15)
        
        risk_term = np.sum(p * self.risks)
        return_term = -lamb * np.sum(p * self.returns)
        entropy_term = T * np.sum(p_safe * np.log(p_safe))
        
        return risk_term + return_term + entropy_term
    
    def variational_derivative(self, p: np.ndarray, T: float, lamb: float) -> np.ndarray:
        """
        Compute δF/δp_n = ρ_n - λμ_n + T(1 + log(p_n))
        
        This is the "chemical potential" in physics language.
        """
        p_safe = np.maximum(p, 1e-15)
        return self.risks - lamb * self.returns + T * (1 + np.log(p_safe))
    
    def wasserstein_gradient(self, p: np.ndarray, T: float, lamb: float) -> np.ndarray:
        """
        Compute the Wasserstein gradient of F at p.
        
        On a discrete graph, the Wasserstein gradient flow is:
            dp_i/dt = Σ_j w_ij * p_j * (φ_j - φ_i)
        
        where φ_i = δF/δp_i is the chemical potential.
        
        This can be written as:
            dp/dt = W @ (p * φ) - p * (W @ φ)  (in matrix form)
        
        But we use the divergence form for probability conservation:
            dp_i/dt = Σ_j w_ij * (p_j * φ_j - p_i * φ_i)
        """
        phi = self.variational_derivative(p, T, lamb)
        
        # Flux from j to i: w_ij * (p_j * φ_j - p_i * φ_i)
        # This ensures probability conservation
        p_phi = p * phi
        
        # Gradient (negative because we descend)
        grad = np.zeros(self.n)
        for i in range(self.n):
            for j in range(self.n):
                if i != j:
                    # Flux from j to i (probability flows from high to low potential)
                    grad[i] += self.W[i, j] * (p_phi[j] - p_phi[i])
        
        return grad
    
    def wasserstein_gradient_matrix(self, p: np.ndarray, T: float, lamb: float) -> np.ndarray:
        """
        Vectorized version of Wasserstein gradient.
        """
        phi = self.variational_derivative(p, T, lamb)
        p_phi = p * phi
        
        # dp_i/dt = Σ_j W_ij (p_j φ_j - p_i φ_i)
        #         = (W @ (p*φ)) - p*φ * (W @ 1)
        #         = W @ (p*φ) - (p*φ) * row_sums(W)
        
        incoming = self.W @ p_phi  # Probability flowing in
        outgoing = p_phi * self.W.sum(axis=1)  # Probability flowing out
        
        return incoming - outgoing
    
    def flow_step(self, p: np.ndarray, T: float, lamb: float, dt: float) -> np.ndarray:
        """
        Single step of gradient flow: p(t+dt) = p(t) - dt * ∇_W F[p]
        
        Uses projection to ensure p stays on probability simplex.
        """
        grad = self.wasserstein_gradient_matrix(p, T, lamb)
        
        # Gradient descent step
        p_new = p - dt * grad
        
        # Project onto simplex (ensure p >= 0 and Σp = 1)
        p_new = self.project_simplex(p_new)
        
        return p_new
    
    def project_simplex(self, p: np.ndarray) -> np.ndarray:
        """
        Project onto probability simplex using Duchi et al. algorithm.
        Ensures p >= 0 and Σp = 1.
        """
        n = len(p)
        
        # Sort in descending order
        u = np.sort(p)[::-1]
        
        # Find threshold
        cssv = np.cumsum(u)
        rho = np.nonzero(u * np.arange(1, n + 1) > (cssv - 1))[0][-1]
        theta = (cssv[rho] - 1) / (rho + 1)
        
        # Project
        return np.maximum(p - theta, 0)
    
    def run_flow(self, T: float, lamb: float, dt: float = 0.01, 
                 max_iter: int = 10000, tol: float = 1e-8,
                 p_init: np.ndarray = None) -> Tuple[np.ndarray, List[float], List[np.ndarray]]:
        """
        Run gradient flow to equilibrium.
        
        Returns:
            p_final: Equilibrium distribution
            F_history: Free energy over time
            p_history: Distribution snapshots
        """
        # Initialize
        if p_init is None:
            p = np.ones(self.n) / self.n  # Uniform start
        else:
            p = p_init.copy()
        
        F_history = [self.free_energy(p, T, lamb)]
        p_history = [p.copy()]
        
        for i in range(max_iter):
            p_new = self.flow_step(p, T, lamb, dt)
            
            # Check convergence
            dp = np.max(np.abs(p_new - p))
            F_new = self.free_energy(p_new, T, lamb)
            
            p = p_new
            F_history.append(F_new)
            
            # Store snapshots
            if i % 100 == 0:
                p_history.append(p.copy())
            
            if dp < tol:
                print(f"  Converged at iteration {i}, |dp| = {dp:.2e}")
                break
        
        p_history.append(p.copy())
        return p, F_history, p_history
    
    def gibbs_equilibrium(self, T: float, lamb: float) -> np.ndarray:
        """
        Analytical equilibrium (for comparison).
        p_n* ∝ exp((λμ_n - ρ_n) / T)
        """
        log_p = (lamb * self.returns - self.risks) / T
        log_p -= np.max(log_p)  # Stability
        p = np.exp(log_p)
        return p / np.sum(p)


# =============================================================================
# 2. TREE-STRUCTURED WASSERSTEIN FLOW
# =============================================================================

class TreeWassersteinFlow(WassersteinGradientFlow):
    """
    Wasserstein gradient flow with tree-structured transport metric.
    
    The tree defines the "geometry" of probability space:
    - Assets in the same cluster are "close" (easy to transfer probability)
    - Assets in different clusters are "far" (expensive to transfer)
    
    This incorporates the hierarchical correlation structure into the dynamics.
    """
    
    def __init__(self, n_assets: int, risks: np.ndarray, returns: np.ndarray,
                 linkage_matrix: np.ndarray):
        """
        Build adjacency matrix from hierarchical tree.
        """
        self.linkage = linkage_matrix
        
        # Build tree-based adjacency
        adjacency = self.build_tree_adjacency(n_assets, linkage_matrix)
        
        super().__init__(n_assets, risks, returns, adjacency)
    
    def build_tree_adjacency(self, n: int, Z: np.ndarray) -> np.ndarray:
        """
        Build adjacency matrix where w_ij = 1/d_tree(i,j).
        
        Tree distance = number of edges in path between leaves.
        """
        # Build tree structure
        from scipy.cluster.hierarchy import to_tree
        
        root = to_tree(Z)
        
        # Compute pairwise tree distances
        distances = np.zeros((n, n))
        
        def get_path_to_root(node_id):
            """Get path from leaf to root."""
            path = []
            
            def find_path(node, target, current_path):
                if node is None:
                    return None
                if node.is_leaf() and node.id == target:
                    return current_path + [node.id]
                if not node.is_leaf():
                    left_path = find_path(node.left, target, current_path + [node.id])
                    if left_path:
                        return left_path
                    right_path = find_path(node.right, target, current_path + [node.id])
                    if right_path:
                        return right_path
                return None
            
            return find_path(root, node_id, [])
        
        # Compute LCA-based distances
        paths = [get_path_to_root(i) for i in range(n)]
        
        for i in range(n):
            for j in range(i + 1, n):
                # Tree distance = |path_i| + |path_j| - 2*|common_path|
                path_i = set(paths[i]) if paths[i] else set()
                path_j = set(paths[j]) if paths[j] else set()
                common = path_i & path_j
                dist = len(path_i) + len(path_j) - 2 * len(common)
                distances[i, j] = dist
                distances[j, i] = dist
        
        # Convert to adjacency weights (inverse distance)
        # Add small epsilon to avoid division by zero
        adjacency = 1.0 / (distances + 1)
        np.fill_diagonal(adjacency, 0)
        
        return adjacency


# =============================================================================
# 3. FOKKER-PLANCK FORMULATION
# =============================================================================

class FokkerPlanckFlow:
    """
    Fokker-Planck formulation of the probability flow.
    
    The Fokker-Planck equation:
        ∂p/∂t = ∇·(p ∇V) + T ∇²p
    
    where V(n) = ρ_n - λμ_n is the "potential".
    
    This is equivalent to the Wasserstein gradient flow of:
        F[p] = ∫ V(x) p(x) dx + T ∫ p log p dx
    
    The stationary solution is the Gibbs distribution:
        p* ∝ exp(-V/T)
    """
    
    def __init__(self, n_assets: int, risks: np.ndarray, returns: np.ndarray,
                 graph_laplacian: np.ndarray = None):
        self.n = n_assets
        self.risks = risks
        self.returns = returns
        
        # Potential V_n = ρ_n - λμ_n
        self.V = None  # Set when lambda is specified
        
        # Graph Laplacian for discrete diffusion
        if graph_laplacian is not None:
            self.L = graph_laplacian
        else:
            # Default: complete graph Laplacian
            self.L = np.eye(n_assets) * (n_assets - 1) - (np.ones((n_assets, n_assets)) - np.eye(n_assets))
            self.L = self.L / n_assets  # Normalize
    
    def set_potential(self, lamb: float):
        """Set the potential V = ρ - λμ."""
        self.V = self.risks - lamb * self.returns
    
    def drift_term(self, p: np.ndarray) -> np.ndarray:
        """
        Drift term: ∇·(p ∇V) in discrete form.
        
        On a graph: Σ_j L_ij * p_j * (V_j - V_i)
        """
        # Gradient of V on graph
        grad_V = np.outer(np.ones(self.n), self.V) - np.outer(self.V, np.ones(self.n))
        
        # Flux: p_j * ∇V_ij
        flux = p[:, np.newaxis] * grad_V
        
        # Divergence
        drift = -np.sum(self.L * flux, axis=1)
        
        return drift
    
    def diffusion_term(self, p: np.ndarray, T: float) -> np.ndarray:
        """
        Diffusion term: T ∇²p = T * L @ p
        """
        return T * (self.L @ p)
    
    def fokker_planck_rhs(self, p: np.ndarray, T: float) -> np.ndarray:
        """
        Right-hand side of Fokker-Planck equation:
        ∂p/∂t = drift + diffusion
        """
        return self.drift_term(p) + self.diffusion_term(p, T)
    
    def run_flow(self, T: float, lamb: float, dt: float = 0.001,
                 max_iter: int = 50000, tol: float = 1e-9) -> Tuple[np.ndarray, List[float]]:
        """
        Integrate Fokker-Planck equation to steady state.
        """
        self.set_potential(lamb)
        
        p = np.ones(self.n) / self.n
        F_history = []
        
        for i in range(max_iter):
            # Euler step
            dp = self.fokker_planck_rhs(p, T)
            p_new = p + dt * dp
            
            # Project to simplex
            p_new = np.maximum(p_new, 1e-15)
            p_new = p_new / np.sum(p_new)
            
            # Free energy
            F = np.sum(p_new * self.V) + T * np.sum(p_new * np.log(p_new + 1e-15))
            F_history.append(F)
            
            # Convergence
            if np.max(np.abs(p_new - p)) < tol:
                print(f"  FP converged at iteration {i}")
                break
            
            p = p_new
        
        return p, F_history


# =============================================================================
# 4. JKO SCHEME (Jordan-Kinderlehrer-Otto)
# =============================================================================

class JKOScheme:
    """
    JKO (Jordan-Kinderlehrer-Otto) implicit time-stepping scheme.
    
    At each time step, solve:
        p^{n+1} = argmin_p { (1/2τ) W_2²(p, p^n) + F[p] }
    
    where:
        - W_2 is the Wasserstein-2 distance
        - τ is the time step
        - F is the free energy
    
    This is the "proximal" or "implicit" Euler scheme in Wasserstein space.
    More stable than explicit gradient flow for large time steps.
    """
    
    def __init__(self, n_assets: int, risks: np.ndarray, returns: np.ndarray,
                 cost_matrix: np.ndarray = None):
        self.n = n_assets
        self.risks = risks
        self.returns = returns
        
        # Cost matrix for Wasserstein distance
        if cost_matrix is not None:
            self.C = cost_matrix
        else:
            # Default: squared Euclidean on index
            idx = np.arange(n_assets)
            self.C = (idx[:, np.newaxis] - idx[np.newaxis, :]) ** 2
            self.C = self.C / np.max(self.C)  # Normalize
    
    def free_energy(self, p: np.ndarray, T: float, lamb: float) -> float:
        """F[p] = Σ p_n (ρ_n - λμ_n) + T Σ p_n log p_n"""
        V = self.risks - lamb * self.returns
        return np.sum(p * V) + T * np.sum(p * np.log(p + 1e-15))
    
    def jko_objective(self, p: np.ndarray, p_prev: np.ndarray, 
                      tau: float, T: float, lamb: float) -> float:
        """
        JKO objective: (1/2τ) W_2²(p, p_prev) + F[p]
        
        For discrete distributions, we approximate W_2² using
        the Sinkhorn distance or a simpler bound.
        """
        # Approximate W_2² with weighted L2 distance
        # (This is a simplification; true W_2 requires optimal transport)
        w2_approx = np.sum(self.C * np.outer(p, p_prev))
        
        return w2_approx / (2 * tau) + self.free_energy(p, T, lamb)
    
    def jko_step(self, p_prev: np.ndarray, tau: float, T: float, lamb: float,
                 n_inner: int = 100, lr: float = 0.1) -> np.ndarray:
        """
        One JKO step: minimize JKO objective over p.
        
        Uses projected gradient descent on the simplex.
        """
        p = p_prev.copy()
        V = self.risks - lamb * self.returns
        
        for _ in range(n_inner):
            # Gradient of JKO objective
            # ∂/∂p_i [(1/2τ) Σ_j C_ij p_i p_prev_j + V_i p_i + T p_i log p_i]
            grad_w2 = self.C @ p_prev / tau
            grad_F = V + T * (1 + np.log(p + 1e-15))
            grad = grad_w2 + grad_F
            
            # Gradient step
            p = p - lr * grad
            
            # Project onto simplex
            p = self.project_simplex(p)
        
        return p
    
    def project_simplex(self, p: np.ndarray) -> np.ndarray:
        """Project onto probability simplex."""
        n = len(p)
        u = np.sort(p)[::-1]
        cssv = np.cumsum(u)
        rho = np.nonzero(u * np.arange(1, n + 1) > (cssv - 1))[0][-1]
        theta = (cssv[rho] - 1) / (rho + 1)
        return np.maximum(p - theta, 0)
    
    def run_flow(self, T: float, lamb: float, tau: float = 0.1,
                 n_steps: int = 100) -> Tuple[np.ndarray, List[float], List[np.ndarray]]:
        """
        Run JKO scheme to equilibrium.
        """
        p = np.ones(self.n) / self.n
        F_history = [self.free_energy(p, T, lamb)]
        p_history = [p.copy()]
        
        for i in range(n_steps):
            p_new = self.jko_step(p, tau, T, lamb)
            F = self.free_energy(p_new, T, lamb)
            
            F_history.append(F)
            p_history.append(p_new.copy())
            
            if np.max(np.abs(p_new - p)) < 1e-8:
                print(f"  JKO converged at step {i}")
                break
            
            p = p_new
        
        return p, F_history, p_history


# =============================================================================
# 5. VISUALIZATION AND COMPARISON
# =============================================================================

def plot_flow_comparison(results: Dict, figsize=(16, 10)):
    """Plot comparison of different flow methods."""
    
    fig, axes = plt.subplots(2, 3, figsize=figsize)
    
    # 1. Free energy evolution
    ax = axes[0, 0]
    for name, data in results.items():
        if 'F_history' in data:
            ax.plot(data['F_history'], label=name, alpha=0.8)
    ax.set_xlabel('Iteration')
    ax.set_ylabel('Free Energy F[p]')
    ax.set_title('Free Energy Convergence')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 2. Final allocations
    ax = axes[0, 1]
    x = np.arange(len(results[list(results.keys())[0]]['weights']))
    width = 0.8 / len(results)
    for i, (name, data) in enumerate(results.items()):
        ax.bar(x + i*width, data['weights'], width, label=name, alpha=0.7)
    ax.set_xlabel('Asset Index')
    ax.set_ylabel('Weight')
    ax.set_title('Final Allocations')
    ax.legend()
    
    # 3. Probability flow snapshots (for first method with history)
    ax = axes[0, 2]
    for name, data in results.items():
        if 'p_history' in data and len(data['p_history']) > 2:
            history = data['p_history']
            n_snapshots = min(5, len(history))
            indices = np.linspace(0, len(history)-1, n_snapshots, dtype=int)
            for idx in indices:
                alpha = 0.3 + 0.7 * idx / (len(history) - 1)
                ax.plot(history[idx], alpha=alpha, linewidth=1)
            ax.set_title(f'Probability Evolution ({name})')
            break
    ax.set_xlabel('Asset Index')
    ax.set_ylabel('Probability')
    ax.grid(True, alpha=0.3)
    
    # 4. Comparison with Gibbs equilibrium
    ax = axes[1, 0]
    if 'gibbs' in results:
        gibbs = results['gibbs']['weights']
        for name, data in results.items():
            if name != 'gibbs':
                ax.scatter(gibbs, data['weights'], label=name, alpha=0.6, s=20)
        ax.plot([0, max(gibbs)], [0, max(gibbs)], 'k--', alpha=0.5)
        ax.set_xlabel('Gibbs Equilibrium Weight')
        ax.set_ylabel('Flow Equilibrium Weight')
        ax.set_title('Comparison with Analytical Gibbs')
        ax.legend()
    
    # 5. Log-scale free energy (convergence rate)
    ax = axes[1, 1]
    for name, data in results.items():
        if 'F_history' in data and len(data['F_history']) > 10:
            F = np.array(data['F_history'])
            F_min = F[-1]
            F_gap = F - F_min + 1e-15
            ax.semilogy(F_gap, label=name, alpha=0.8)
    ax.set_xlabel('Iteration')
    ax.set_ylabel('F[p] - F*')
    ax.set_title('Convergence Rate (log scale)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 6. Entropy evolution
    ax = axes[1, 2]
    for name, data in results.items():
        if 'p_history' in data:
            entropies = []
            for p in data['p_history']:
                p_safe = np.maximum(p, 1e-15)
                S = -np.sum(p_safe * np.log(p_safe))
                entropies.append(S)
            ax.plot(entropies, label=name, alpha=0.8)
    ax.axhline(np.log(len(results[list(results.keys())[0]]['weights'])), 
               color='r', linestyle='--', label='Max entropy')
    ax.set_xlabel('Snapshot')
    ax.set_ylabel('Entropy S[p]')
    ax.set_title('Entropy Evolution')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig


# =============================================================================
# 6. MAIN: DEMO WITH S&P 500 DATA
# =============================================================================

def main():
    print("="*70)
    print("  OTTO'S CALCULUS: WASSERSTEIN GRADIENT FLOW FOR PORTFOLIO ALLOCATION")
    print("="*70)
    
    # Load S&P 500 data
    print("\nLoading S&P 500 data...")
    filepath = r"c:\Users\Admin\Downloads\wk_price_SP500.txt"
    prices = np.loadtxt(filepath)
    print(f"  Loaded: {prices.shape[0]} weeks x {prices.shape[1]} assets")
    
    # Compute returns
    returns = np.diff(np.log(prices), axis=0)
    returns = np.nan_to_num(returns, nan=0, posinf=0, neginf=0)
    
    # Compute statistics
    mean_returns = np.mean(returns, axis=0)
    cov_matrix = np.cov(returns.T)
    risks = np.diag(cov_matrix)  # Variances
    
    n_assets = len(risks)
    print(f"  Assets: {n_assets}")
    
    # Parameters
    median_risk = np.median(risks)
    T = median_risk  # Temperature
    lamb = median_risk / (np.median(np.abs(mean_returns)) + 1e-10) * 0.5  # Lambda
    
    print(f"\n  Parameters:")
    print(f"    Temperature T = {T:.6f}")
    print(f"    Lambda λ = {lamb:.4f}")
    
    # Build hierarchical tree for tree-based flow
    print("\nBuilding hierarchical structure...")
    corr = np.corrcoef(returns.T)
    corr = np.clip(corr, -1, 1)
    distance = np.sqrt(2 * (1 - corr))
    np.fill_diagonal(distance, 0)
    linkage_matrix = linkage(squareform(distance, checks=False), method='ward')
    
    results = {}
    
    # 1. Analytical Gibbs equilibrium
    print("\n1. Computing analytical Gibbs equilibrium...")
    log_p = (lamb * mean_returns - risks) / T
    log_p -= np.max(log_p)
    gibbs_eq = np.exp(log_p)
    gibbs_eq = gibbs_eq / np.sum(gibbs_eq)
    results['gibbs'] = {'weights': gibbs_eq}
    print(f"   Done. Effective N = {1/np.sum(gibbs_eq**2):.1f}")
    
    # 2. Wasserstein gradient flow (complete graph)
    print("\n2. Running Wasserstein gradient flow (complete graph)...")
    t0 = time.time()
    wgf = WassersteinGradientFlow(n_assets, risks, mean_returns)
    w_final, F_hist, p_hist = wgf.run_flow(T, lamb, dt=0.05, max_iter=2000)
    results['wasserstein'] = {
        'weights': w_final, 
        'F_history': F_hist, 
        'p_history': p_hist
    }
    print(f"   Time: {time.time()-t0:.2f}s, Effective N = {1/np.sum(w_final**2):.1f}")
    
    # 3. Tree-structured Wasserstein flow
    print("\n3. Running tree-structured Wasserstein flow...")
    t0 = time.time()
    twf = TreeWassersteinFlow(n_assets, risks, mean_returns, linkage_matrix)
    tw_final, tw_F_hist, tw_p_hist = twf.run_flow(T, lamb, dt=0.05, max_iter=2000)
    results['tree_wasserstein'] = {
        'weights': tw_final,
        'F_history': tw_F_hist,
        'p_history': tw_p_hist
    }
    print(f"   Time: {time.time()-t0:.2f}s, Effective N = {1/np.sum(tw_final**2):.1f}")
    
    # 4. JKO scheme
    print("\n4. Running JKO scheme...")
    t0 = time.time()
    jko = JKOScheme(n_assets, risks, mean_returns)
    jko_final, jko_F_hist, jko_p_hist = jko.run_flow(T, lamb, tau=0.5, n_steps=200)
    results['JKO'] = {
        'weights': jko_final,
        'F_history': jko_F_hist,
        'p_history': jko_p_hist
    }
    print(f"   Time: {time.time()-t0:.2f}s, Effective N = {1/np.sum(jko_final**2):.1f}")
    
    # Compare results
    print("\n" + "="*70)
    print("  RESULTS COMPARISON")
    print("="*70)
    
    # Free energies
    print("\n  Final Free Energies:")
    for name, data in results.items():
        F = wgf.free_energy(data['weights'], T, lamb)
        print(f"    {name:20s}: F = {F:.6f}")
    
    # Portfolio statistics
    print("\n  Portfolio Statistics:")
    print(f"  {'Method':<20} {'Return':>10} {'Vol':>10} {'Sharpe':>10} {'Eff.N':>10}")
    print("  " + "-"*60)
    
    for name, data in results.items():
        w = data['weights']
        ret = np.sum(w * mean_returns) * 52  # Annualized
        vol = np.sqrt(w @ cov_matrix @ w * 52)
        sharpe = ret / vol if vol > 0 else 0
        eff_n = 1 / np.sum(w**2)
        print(f"  {name:<20} {ret*100:>9.2f}% {vol*100:>9.2f}% {sharpe:>10.3f} {eff_n:>10.1f}")
    
    # Visualization
    print("\nGenerating visualizations...")
    fig = plot_flow_comparison(results)
    fig.savefig(r"c:\Users\Admin\Downloads\otto_calculus_comparison.png", 
                dpi=150, bbox_inches='tight')
    print("  Saved: otto_calculus_comparison.png")
    
    plt.close('all')
    
    print("\n" + "="*70)
    print("  COMPLETE")
    print("="*70)
    
    return results


if __name__ == "__main__":
    results = main()
