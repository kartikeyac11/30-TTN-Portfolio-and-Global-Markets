"""
TREE TENSOR NETWORK PORTFOLIO OPTIMIZATION
===========================================

Complete analysis comparing TTN with Classical XY model optimization.
Generates all plots for LaTeX documentation.

Author: TTN Portfolio Optimizer
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch import Tensor
import yfinance as yf
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy.cluster.hierarchy import linkage, leaves_list, dendrogram
from scipy.spatial.distance import squareform
from scipy.optimize import minimize
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from collections import deque
import os
import warnings
import time
import json
warnings.filterwarnings('ignore')

# Set up plotting style
plt.rcParams['figure.facecolor'] = 'white'
plt.rcParams['axes.facecolor'] = 'white'
plt.rcParams['axes.grid'] = True
plt.rcParams['grid.alpha'] = 0.3
plt.rcParams['font.size'] = 10

# Check for GPU
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {DEVICE}")

# =============================================================================
# MARKET DEFINITIONS
# =============================================================================

MARKETS = {
    'SP500': {
        'name': 'S&P 500 (USA)',
        'tickers': [
            'AAPL', 'MSFT', 'GOOGL', 'AMZN', 'NVDA', 'META', 'BRK-B', 'LLY', 'TSM', 'V',
            'UNH', 'XOM', 'JPM', 'JNJ', 'WMT', 'MA', 'PG', 'HD', 'CVX', 'MRK',
            'ABBV', 'KO', 'PEP', 'COST', 'AVGO', 'TMO', 'ORCL', 'MCD', 'CSCO', 'ACN'
        ],
    },
    'DAX40': {
        'name': 'DAX 40 (Germany)',
        'tickers': [
            'SAP.DE', 'SIE.DE', 'ALV.DE', 'DTE.DE', 'AIR.DE', 'MBG.DE', 'BMW.DE',
            'MUV2.DE', 'BAS.DE', 'BAYN.DE', 'IFX.DE', 'ADS.DE', 'DHL.DE', 'VOW3.DE',
            'HEN3.DE', 'DB1.DE', 'RWE.DE', 'CON.DE', 'FRE.DE', 'MRK.DE',
            'BEI.DE', 'ENR.DE', 'HEI.DE', 'SRT3.DE', 'MTX.DE', 'PAH3.DE',
            'PUM.DE', 'SY1.DE', 'ZAL.DE', 'QIA.DE'
        ],
    },
    'NIKKEI225': {
        'name': 'Nikkei 225 (Japan)',
        'tickers': [
            '7203.T', '6758.T', '9984.T', '8306.T', '6861.T', '6902.T', '7267.T',
            '9432.T', '4063.T', '8035.T', '6501.T', '7751.T', '4502.T', '6954.T',
            '8316.T', '9433.T', '4503.T', '6367.T', '7974.T', '8411.T',
            '6098.T', '4661.T', '9983.T', '2914.T', '6594.T', '7733.T', '4568.T',
            '6273.T', '3382.T', '8031.T'
        ],
    },
}


# =============================================================================
# QUANTUM ROTOR OPERATORS
# =============================================================================

def create_rotor_operators(D: int, device: torch.device = DEVICE) -> Dict[str, Tensor]:
    """Create quantum rotor operators for D-dimensional local Hilbert space."""
    k = torch.arange(D, dtype=torch.float64, device=device)
    theta_k = 2 * np.pi * k / D
    
    cos_theta = torch.diag(torch.cos(theta_k))
    sin_theta = torch.diag(torch.sin(theta_k))
    
    return {
        'cos_theta': cos_theta,
        'sin_theta': sin_theta,
        'theta_values': theta_k
    }


# =============================================================================
# TREE STRUCTURE
# =============================================================================

@dataclass
class TreeNode:
    """Node in the binary tree structure."""
    id: int
    is_leaf: bool
    left_child: Optional['TreeNode'] = None
    right_child: Optional['TreeNode'] = None
    parent: Optional['TreeNode'] = None
    height: float = 0.0
    leaf_indices: List[int] = None
    
    def __post_init__(self):
        if self.leaf_indices is None:
            self.leaf_indices = []


def build_tree_from_linkage(Z: np.ndarray, n_leaves: int) -> Tuple[TreeNode, Dict[int, TreeNode]]:
    """Build tree structure from scipy linkage matrix."""
    nodes = {}
    
    for i in range(n_leaves):
        nodes[i] = TreeNode(id=i, is_leaf=True, leaf_indices=[i])
    
    for idx, (c1, c2, height, _) in enumerate(Z):
        c1, c2 = int(c1), int(c2)
        node_id = n_leaves + idx
        
        left = nodes[c1]
        right = nodes[c2]
        
        new_node = TreeNode(
            id=node_id,
            is_leaf=False,
            left_child=left,
            right_child=right,
            height=height,
            leaf_indices=left.leaf_indices + right.leaf_indices
        )
        
        left.parent = new_node
        right.parent = new_node
        nodes[node_id] = new_node
    
    root = nodes[2 * n_leaves - 2]
    return root, nodes


# =============================================================================
# TREE TENSOR NETWORK
# =============================================================================

class TreeTensorNetwork(nn.Module):
    """Tree Tensor Network for quantum rotor portfolio optimization."""
    
    def __init__(self, n_assets: int, linkage_matrix: np.ndarray, D: int = 16,
                 chi: int = 8, device: torch.device = DEVICE):
        super().__init__()
        
        self.n_assets = n_assets
        self.D = D
        self.chi = chi
        self.device = device
        
        self.root, self.nodes = build_tree_from_linkage(linkage_matrix, n_assets)
        self._compute_tree_couplings()
        self.ops = create_rotor_operators(D, device)
        
        self.angle_logits = nn.Parameter(
            torch.randn(n_assets, D, dtype=torch.float64, device=device) * 0.1
        )
        self.correlation_params = nn.Parameter(
            torch.zeros(n_assets - 1, dtype=torch.float64, device=device)
        )
    
    def _compute_tree_couplings(self):
        """Precompute tree distance for coupling strength."""
        N = self.n_assets
        self.tree_dist = np.zeros((N, N))
        
        def find_path_to_root(node):
            path = []
            current = node
            while current is not None:
                path.append(current.id)
                current = current.parent
            return path
        
        paths = {}
        for i in range(N):
            paths[i] = find_path_to_root(self.nodes[i])
        
        for i in range(N):
            for j in range(i + 1, N):
                path_i = set(paths[i])
                path_j = paths[j]
                
                for node_id in path_j:
                    if node_id in path_i:
                        lca = node_id
                        break
                
                dist = paths[i].index(lca) + path_j.index(lca)
                self.tree_dist[i, j] = dist
                self.tree_dist[j, i] = dist
        
        self.tree_dist = torch.tensor(self.tree_dist, dtype=torch.float64, device=self.device)
    
    def get_angle_probs(self) -> Tensor:
        """Get probability distribution over angles for each asset."""
        return torch.softmax(self.angle_logits, dim=1)
    
    def get_portfolio_weights(self) -> Tensor:
        """Extract portfolio weights from angle distributions."""
        probs = self.get_angle_probs()
        cos_values = self.ops['cos_theta'].diagonal()
        cos_exp = torch.sum(probs * cos_values.unsqueeze(0), dim=1)
        weights = cos_exp - cos_exp.min() + 0.01
        weights = weights / weights.sum()
        return weights
    
    def compute_energy(self, J: Tensor, h: Tensor) -> Tensor:
        """Compute expected energy using mean-field approximation."""
        probs = self.get_angle_probs()
        cos_values = self.ops['cos_theta'].diagonal()
        sin_values = self.ops['sin_theta'].diagonal()
        
        cos_exp = torch.sum(probs * cos_values.unsqueeze(0), dim=1)
        sin_exp = torch.sum(probs * sin_values.unsqueeze(0), dim=1)
        
        E_field = -torch.sum(h * cos_exp)
        
        cos_outer = torch.outer(cos_exp, cos_exp)
        sin_outer = torch.outer(sin_exp, sin_exp)
        cos_diff_exp = cos_outer + sin_outer
        
        mask = torch.triu(torch.ones_like(J, dtype=torch.bool), diagonal=1)
        E_int = -torch.sum(J[mask] * cos_diff_exp[mask])
        
        return E_field + E_int
    
    def compute_entropy(self) -> Tensor:
        """Compute entropy of portfolio weights."""
        weights = self.get_portfolio_weights()
        weights = torch.clamp(weights, min=1e-10)
        return -torch.sum(weights * torch.log(weights))
    
    def compute_angle_entropy(self) -> Tensor:
        """Compute entropy of angle distributions."""
        probs = self.get_angle_probs()
        probs = torch.clamp(probs, min=1e-10)
        return -torch.sum(probs * torch.log(probs))
    
    def compute_free_energy(self, J: Tensor, h: Tensor, T: float) -> Tensor:
        """Compute free energy F = E - T*S."""
        energy = self.compute_energy(J, h)
        entropy = self.compute_entropy()
        angle_entropy = self.compute_angle_entropy()
        return energy - T * entropy - 0.01 * T * angle_entropy


# =============================================================================
# CLASSICAL XY MODEL (from original)
# =============================================================================

class CanonicalXYPortfolio:
    """Classical XY Model Portfolio Optimization."""
    
    def __init__(self, mu, Sigma, D_hyperbolic, J0=1.0, alpha=0.5, h_scale=1.0):
        self.N = len(mu)
        self.mu = mu
        self.Sigma = Sigma
        
        mu_mean = np.mean(mu)
        mu_std = np.std(mu) + 1e-10
        self.h = h_scale * (mu - mu_mean) / mu_std
        
        self.J = J0 * np.exp(-alpha * D_hyperbolic)
        np.fill_diagonal(self.J, 0)
    
    def weights(self, theta, beta):
        logits = beta * np.cos(theta)
        logits_shifted = logits - np.max(logits)
        exp_logits = np.exp(logits_shifted)
        return exp_logits / np.sum(exp_logits)
    
    def free_energy(self, theta, beta):
        w = self.weights(theta, beta)
        
        E_avg = 0.0
        for i in range(self.N):
            E_i = 0.0
            for j in range(self.N):
                if j != i:
                    E_i -= self.J[i, j] * np.cos(theta[i] - theta[j])
            E_i -= self.h[i] * np.cos(theta[i])
            E_avg += w[i] * E_i
        
        w_safe = np.maximum(w, 1e-15)
        entropy_term = (1.0 / beta) * np.sum(w * np.log(w_safe))
        
        return E_avg + entropy_term
    
    def optimize(self, T, n_restarts=10, maxiter=500):
        beta = 1.0 / T
        best_F = np.inf
        best_theta = None
        
        for restart in range(n_restarts):
            if restart == 0:
                theta0 = np.zeros(self.N)
                theta0[self.h > 0] = 0
                theta0[self.h < 0] = np.pi
            else:
                theta0 = np.random.uniform(0, 2 * np.pi, self.N)
            
            result = minimize(
                lambda t: self.free_energy(t, beta),
                theta0,
                method='L-BFGS-B',
                options={'maxiter': maxiter}
            )
            
            if result.fun < best_F:
                best_F = result.fun
                best_theta = result.x
        
        return best_theta, best_F
    
    def get_weights(self, theta, T):
        return self.weights(theta, 1.0 / T)


# =============================================================================
# TTN OPTIMIZER
# =============================================================================

class TTNPortfolioOptimizer:
    """TTN-based portfolio optimizer."""
    
    def __init__(self, mu, Sigma, linkage_matrix, D=16, chi=8,
                 J0=1.0, alpha=0.5, h_scale=1.0, device=DEVICE):
        self.N = len(mu)
        self.device = device
        
        self.mu = torch.tensor(mu, dtype=torch.float64, device=device)
        self.Sigma = torch.tensor(Sigma, dtype=torch.float64, device=device)
        
        mu_mean = np.mean(mu)
        mu_std = np.std(mu) + 1e-10
        self.h = torch.tensor(h_scale * (mu - mu_mean) / mu_std,
                              dtype=torch.float64, device=device)
        
        D_hyperbolic = self._compute_hyperbolic_distances(linkage_matrix)
        self.J = J0 * torch.exp(-alpha * torch.tensor(D_hyperbolic, dtype=torch.float64, device=device))
        self.J.fill_diagonal_(0)
        
        self.D = D
        self.chi = chi
        self.linkage_matrix = linkage_matrix
        self.ttn = None
    
    def _compute_hyperbolic_distances(self, Z):
        """Compute pairwise hyperbolic distances from tree embedding."""
        N = self.N
        positions = {}
        heights = np.zeros(2 * N - 1)
        children = {i: [] for i in range(2 * N - 1)}
        
        for idx, (c1, c2, h, _) in enumerate(Z):
            node = N + idx
            heights[node] = h
            children[node] = [int(c1), int(c2)]
        
        def get_depth(node):
            if node < N:
                return 0
            return 1 + max(get_depth(children[node][0]), get_depth(children[node][1]))
        
        root = 2 * N - 2
        max_depth = get_depth(root)
        max_radius = 0.92
        
        def embed_node(node, angle_start, angle_end, depth=0):
            angle = (angle_start + angle_end) / 2
            if node < N:
                radius = max_radius
            else:
                radius = max_radius * np.tanh(2.0 * depth / max(max_depth, 1))
            
            positions[node] = radius * np.exp(1j * angle)
            
            if node >= N:
                c1, c2 = children[node]
                mid = (angle_start + angle_end) / 2
                embed_node(c1, angle_start, mid, depth + 1)
                embed_node(c2, mid, angle_end, depth + 1)
        
        embed_node(root, 0, 2 * np.pi, 0)
        
        D_H = np.zeros((N, N))
        for i in range(N):
            for j in range(i + 1, N):
                z1, z2 = positions[i], positions[j]
                diff_sq = np.abs(z1 - z2) ** 2
                denom1 = max(1 - np.abs(z1)**2, 1e-10)
                denom2 = max(1 - np.abs(z2)**2, 1e-10)
                arg = 1 + 2 * diff_sq / (denom1 * denom2)
                d = np.arccosh(max(arg, 1.0))
                D_H[i, j] = d
                D_H[j, i] = d
        
        return D_H
    
    def optimize(self, T, n_epochs=200, lr=0.1, patience=30, verbose=False):
        """Optimize TTN to minimize free energy at temperature T."""
        self.ttn = TreeTensorNetwork(
            n_assets=self.N,
            linkage_matrix=self.linkage_matrix,
            D=self.D,
            chi=self.chi,
            device=self.device
        )
        
        optimizer = optim.Adam(self.ttn.parameters(), lr=lr)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=15, factor=0.5)
        
        best_F = float('inf')
        best_weights = None
        no_improve = 0
        
        history = {'F': [], 'energy': [], 'entropy': []}
        
        for epoch in range(n_epochs):
            optimizer.zero_grad()
            F = self.ttn.compute_free_energy(self.J, self.h, T)
            F.backward()
            torch.nn.utils.clip_grad_norm_(self.ttn.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step(F.item())
            
            current_F = F.item()
            if current_F < best_F - 1e-6:
                best_F = current_F
                best_weights = self.ttn.get_portfolio_weights().detach().clone()
                no_improve = 0
            else:
                no_improve += 1
            
            with torch.no_grad():
                energy = self.ttn.compute_energy(self.J, self.h).item()
                entropy = self.ttn.compute_entropy().item()
            
            history['F'].append(current_F)
            history['energy'].append(energy)
            history['entropy'].append(entropy)
            
            if no_improve >= patience:
                break
        
        weights = best_weights.cpu().numpy()
        mu_p = np.dot(weights, self.mu.cpu().numpy())
        sigma_p = np.sqrt(np.dot(weights, np.dot(self.Sigma.cpu().numpy(), weights)))
        
        return {
            'T': T,
            'F': best_F,
            'weights': weights,
            'mu_p': mu_p,
            'sigma_p': sigma_p,
            'entropy': -(weights * np.log(weights + 1e-10)).sum(),
            'history': history
        }


# =============================================================================
# DATA DOWNLOAD
# =============================================================================

def download_market_data(market_key, start_train='2023-01-01', end_train='2025-01-01',
                         start_test='2025-01-01', end_test='2026-01-01'):
    """Download training and test data for a market."""
    market = MARKETS[market_key]
    tickers = market['tickers']
    
    print(f"  Downloading {market['name']}...")
    
    raw_train = yf.download(tickers, start=start_train, end=end_train,
                            interval='1wk', progress=False)
    
    if isinstance(raw_train.columns, pd.MultiIndex):
        train_data = raw_train['Adj Close'] if 'Adj Close' in raw_train.columns.get_level_values(0) else raw_train['Close']
    else:
        train_data = raw_train
    
    train_data = train_data.dropna(axis=1, thresh=int(len(train_data) * 0.7))
    train_data = train_data.dropna()
    
    if len(train_data.columns) < 10:
        return None, None, []
    
    valid_tickers = list(train_data.columns)
    raw_test = yf.download(valid_tickers, start=start_test, end=end_test,
                           interval='1wk', progress=False)
    
    if isinstance(raw_test.columns, pd.MultiIndex):
        test_data = raw_test['Adj Close'] if 'Adj Close' in raw_test.columns.get_level_values(0) else raw_test['Close']
    else:
        test_data = raw_test
    
    test_data = test_data.dropna()
    
    print(f"    Training: {len(train_data)} weeks, {len(train_data.columns)} assets")
    print(f"    Testing: {len(test_data)} weeks")
    
    return train_data, test_data, valid_tickers


# =============================================================================
# VISUALIZATION FUNCTIONS
# =============================================================================

def plot_dendrogram(Z, labels, output_path):
    """Plot Ward clustering dendrogram."""
    fig, ax = plt.subplots(figsize=(12, 6))
    
    dendrogram(Z, labels=labels, ax=ax, leaf_rotation=90, leaf_font_size=8)
    ax.set_title('Ward Hierarchical Clustering Dendrogram', fontsize=14, fontweight='bold')
    ax.set_xlabel('Assets', fontsize=12)
    ax.set_ylabel('Distance', fontsize=12)
    
    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {output_path}")


def plot_coupling_matrix(J, labels, output_path):
    """Plot coupling matrix J_ij."""
    fig, ax = plt.subplots(figsize=(10, 8))
    
    im = ax.imshow(J, cmap='viridis', aspect='equal')
    ax.set_title(r'Coupling Matrix $J_{ij} = J_0 e^{-\alpha d_H(i,j)}$', fontsize=14, fontweight='bold')
    
    N = len(labels)
    if N <= 30:
        tick_idx = range(0, N, 3)
        ax.set_xticks(tick_idx)
        ax.set_yticks(tick_idx)
        short_labels = [labels[i].split('.')[0][:6] for i in tick_idx]
        ax.set_xticklabels(short_labels, rotation=90, fontsize=8)
        ax.set_yticklabels(short_labels, fontsize=8)
    
    cbar = plt.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label(r'$J_{ij}$', fontsize=12)
    
    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {output_path}")


def plot_efficient_frontier(ttn_results, classical_results, benchmarks, frontier_ret, frontier_std,
                            mu, Sigma, output_path):
    """Plot efficient frontier with TTN and Classical paths."""
    fig, ax = plt.subplots(figsize=(10, 8))
    
    ANN_RET = 52
    ANN_VOL = np.sqrt(52)
    
    # Efficient frontier
    if len(frontier_ret) > 0:
        ax.plot(frontier_std * ANN_VOL * 100, frontier_ret * ANN_RET * 100,
                'k-', linewidth=2.5, label='Efficient Frontier', zorder=1)
    
    # TTN path
    temps = sorted(ttn_results.keys())
    stds_ttn = [ttn_results[T]['sigma_p'] * ANN_VOL * 100 for T in temps]
    rets_ttn = [ttn_results[T]['mu_p'] * ANN_RET * 100 for T in temps]
    ax.plot(stds_ttn, rets_ttn, 'o-', color='#e74c3c', linewidth=2.5, markersize=10,
            label='TTN Path', zorder=3)
    
    # Classical path
    stds_cl = [classical_results[T]['sigma_p'] * ANN_VOL * 100 for T in temps]
    rets_cl = [classical_results[T]['mu_p'] * ANN_RET * 100 for T in temps]
    ax.plot(stds_cl, rets_cl, 's-', color='#3498db', linewidth=2.5, markersize=10,
            label='Classical XY Path', zorder=3)
    
    # Label temperatures
    for T in [0.1, 1.0, 10.0]:
        if T in ttn_results:
            ax.annotate(f'T={T}', 
                       (ttn_results[T]['sigma_p'] * ANN_VOL * 100, 
                        ttn_results[T]['mu_p'] * ANN_RET * 100),
                       xytext=(5, 5), textcoords='offset points', fontsize=9)
    
    # Benchmarks
    markers = {'Equal Weight': 'D', 'Min Variance': 'v', 'Max Sharpe': '^'}
    for name, w_bench in benchmarks.items():
        mu_p = np.dot(w_bench, mu)
        sigma_p = np.sqrt(np.dot(w_bench, np.dot(Sigma, w_bench)))
        ax.scatter(sigma_p * ANN_VOL * 100, mu_p * ANN_RET * 100,
                   marker=markers[name], s=200, c='#2ecc71',
                   edgecolor='black', linewidth=2, zorder=5, label=name)
    
    ax.set_xlabel('Annualized Volatility (%)', fontsize=12)
    ax.set_ylabel('Annualized Return (%)', fontsize=12)
    ax.set_title('Efficient Frontier: TTN vs Classical XY', fontsize=14, fontweight='bold')
    ax.legend(loc='lower right', fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {output_path}")


def plot_weight_comparison(ttn_results, classical_results, labels, T, output_path):
    """Plot weight comparison at temperature T."""
    fig, ax = plt.subplots(figsize=(12, 6))
    
    w_ttn = ttn_results[T]['weights']
    w_classical = classical_results[T]['weights']
    
    N = len(w_ttn)
    x = np.arange(min(15, N))
    width = 0.35
    
    sorted_idx = np.argsort(w_ttn)[::-1][:15]
    
    ax.bar(x - width/2, w_ttn[sorted_idx], width, label='TTN', color='#e74c3c', alpha=0.8)
    ax.bar(x + width/2, w_classical[sorted_idx], width, label='Classical XY', color='#3498db', alpha=0.8)
    
    short_labels = [labels[i].split('.')[0][:8] for i in sorted_idx]
    ax.set_xticks(x)
    ax.set_xticklabels(short_labels, rotation=45, ha='right', fontsize=9)
    ax.set_ylabel('Portfolio Weight', fontsize=12)
    ax.set_title(f'Portfolio Weights at T = {T}', fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {output_path}")


def plot_sharpe_comparison(ttn_results, classical_results, output_path):
    """Plot Sharpe ratio comparison across temperatures."""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    temps = sorted(ttn_results.keys())
    ANN_RET = 52
    ANN_VOL = np.sqrt(52)
    
    sharpe_ttn = [(ttn_results[T]['mu_p'] * ANN_RET) / (ttn_results[T]['sigma_p'] * ANN_VOL + 1e-10) 
                  for T in temps]
    sharpe_cl = [(classical_results[T]['mu_p'] * ANN_RET) / (classical_results[T]['sigma_p'] * ANN_VOL + 1e-10) 
                 for T in temps]
    
    ax.plot(temps, sharpe_ttn, 'o-', color='#e74c3c', linewidth=2.5, markersize=10, label='TTN')
    ax.plot(temps, sharpe_cl, 's-', color='#3498db', linewidth=2.5, markersize=10, label='Classical XY')
    
    ax.set_xlabel('Temperature T', fontsize=12)
    ax.set_ylabel('Sharpe Ratio', fontsize=12)
    ax.set_title('Sharpe Ratio vs Temperature', fontsize=14, fontweight='bold')
    ax.set_xscale('log')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {output_path}")


def plot_entropy_comparison(ttn_results, classical_results, N, output_path):
    """Plot entropy comparison across temperatures."""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    temps = sorted(ttn_results.keys())
    
    entropy_ttn = [ttn_results[T]['entropy'] for T in temps]
    entropy_cl = [classical_results[T]['entropy'] for T in temps]
    
    ax.plot(temps, entropy_ttn, 'o-', color='#e74c3c', linewidth=2.5, markersize=10, label='TTN')
    ax.plot(temps, entropy_cl, 's-', color='#3498db', linewidth=2.5, markersize=10, label='Classical XY')
    ax.axhline(y=np.log(N), color='gray', linestyle='--', linewidth=1.5, 
               label=f'Max Entropy (log N = {np.log(N):.2f})')
    
    ax.set_xlabel('Temperature T', fontsize=12)
    ax.set_ylabel('Entropy S', fontsize=12)
    ax.set_title('Portfolio Entropy (Diversification) vs Temperature', fontsize=14, fontweight='bold')
    ax.set_xscale('log')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {output_path}")


def plot_free_energy(ttn_results, classical_results, output_path):
    """Plot free energy comparison."""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    temps = sorted(ttn_results.keys())
    
    F_ttn = [ttn_results[T]['F'] for T in temps]
    F_cl = [classical_results[T]['F'] for T in temps]
    
    ax.plot(temps, F_ttn, 'o-', color='#e74c3c', linewidth=2.5, markersize=10, label='TTN')
    ax.plot(temps, F_cl, 's-', color='#3498db', linewidth=2.5, markersize=10, label='Classical XY')
    
    ax.set_xlabel('Temperature T', fontsize=12)
    ax.set_ylabel('Free Energy F', fontsize=12)
    ax.set_title('Free Energy vs Temperature', fontsize=14, fontweight='bold')
    ax.set_xscale('log')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {output_path}")


def plot_convergence(ttn_result, T, output_path):
    """Plot TTN optimization convergence."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    history = ttn_result['history']
    epochs = range(len(history['F']))
    
    ax1.plot(epochs, history['F'], '-', color='#e74c3c', linewidth=2)
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Free Energy F', fontsize=12)
    ax1.set_title(f'TTN Convergence (T = {T})', fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    
    ax2.plot(epochs, history['entropy'], '-', color='#3498db', linewidth=2)
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Entropy S', fontsize=12)
    ax2.set_title(f'Entropy Evolution (T = {T})', fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {output_path}")


def plot_oos_performance(ttn_results, classical_results, benchmarks, test_returns, 
                         labels, output_path):
    """Plot out-of-sample performance."""
    fig, ax = plt.subplots(figsize=(12, 6))
    
    common_cols = [c for c in labels if c in test_returns.columns]
    if len(common_cols) == 0:
        plt.close()
        return
    
    # TTN at T=1.0
    if 1.0 in ttn_results:
        w = ttn_results[1.0]['weights']
        w_aligned = np.array([w[labels.index(c)] if c in labels else 0 for c in common_cols])
        if np.sum(w_aligned) > 0:
            w_aligned /= np.sum(w_aligned)
            port_ret = (test_returns[common_cols] * w_aligned).sum(axis=1)
            cum_ret = (1 + port_ret).cumprod()
            ax.plot(cum_ret.index, cum_ret.values, '-', color='#e74c3c', 
                    linewidth=2.5, label='TTN (T=1.0)')
    
    # Classical at T=1.0
    if 1.0 in classical_results:
        w = classical_results[1.0]['weights']
        w_aligned = np.array([w[labels.index(c)] if c in labels else 0 for c in common_cols])
        if np.sum(w_aligned) > 0:
            w_aligned /= np.sum(w_aligned)
            port_ret = (test_returns[common_cols] * w_aligned).sum(axis=1)
            cum_ret = (1 + port_ret).cumprod()
            ax.plot(cum_ret.index, cum_ret.values, '-', color='#3498db', 
                    linewidth=2.5, label='Classical XY (T=1.0)')
    
    # Equal weight
    w_eq = np.ones(len(common_cols)) / len(common_cols)
    eq_ret = (test_returns[common_cols] * w_eq).sum(axis=1)
    eq_cum = (1 + eq_ret).cumprod()
    ax.plot(eq_cum.index, eq_cum.values, '--', color='gray', linewidth=2, label='Equal Weight')
    
    # Max Sharpe
    if 'Max Sharpe' in benchmarks:
        w = benchmarks['Max Sharpe']
        w_aligned = np.array([w[labels.index(c)] if c in labels else 0 for c in common_cols])
        if np.sum(w_aligned) > 0:
            w_aligned /= np.sum(w_aligned)
            port_ret = (test_returns[common_cols] * w_aligned).sum(axis=1)
            cum_ret = (1 + port_ret).cumprod()
            ax.plot(cum_ret.index, cum_ret.values, '-', color='#2ecc71', 
                    linewidth=2.5, label='Max Sharpe')
    
    ax.axhline(y=1.0, color='black', linestyle=':', alpha=0.5)
    ax.set_xlabel('Date', fontsize=12)
    ax.set_ylabel('Portfolio Value (starting at $1)', fontsize=12)
    ax.set_title('Out-of-Sample Performance (2025)', fontsize=14, fontweight='bold')
    ax.legend(loc='upper left', fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {output_path}")


def plot_rotor_discretization(D, output_path):
    """Plot rotor angle discretization."""
    fig, ax = plt.subplots(figsize=(8, 8))
    
    theta = np.linspace(0, 2*np.pi, 100)
    ax.plot(np.cos(theta), np.sin(theta), 'k-', linewidth=1)
    
    theta_k = 2 * np.pi * np.arange(D) / D
    ax.scatter(np.cos(theta_k), np.sin(theta_k), s=100, c='#e74c3c', zorder=5)
    
    for k in range(D):
        ax.annotate(f'{k}', (1.1*np.cos(theta_k[k]), 1.1*np.sin(theta_k[k])),
                   ha='center', va='center', fontsize=9)
    
    ax.arrow(0, 0, 0.7*np.cos(theta_k[0]), 0.7*np.sin(theta_k[0]), 
             head_width=0.05, head_length=0.03, fc='#3498db', ec='#3498db')
    ax.text(0.4, 0.1, r'$\theta_0 = 0$', fontsize=11, color='#3498db')
    
    ax.set_xlim(-1.3, 1.3)
    ax.set_ylim(-1.3, 1.3)
    ax.set_aspect('equal')
    ax.set_title(f'Quantum Rotor Discretization (D = {D})', fontsize=14, fontweight='bold')
    ax.axis('off')
    
    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {output_path}")


# =============================================================================
# BENCHMARKS
# =============================================================================

def compute_benchmarks(mu, Sigma):
    """Compute standard portfolio benchmarks."""
    N = len(mu)
    benchmarks = {}
    
    benchmarks['Equal Weight'] = np.ones(N) / N
    
    try:
        inv_Sigma = np.linalg.inv(Sigma + 1e-8 * np.eye(N))
        ones = np.ones(N)
        w_mv = inv_Sigma @ ones / (ones @ inv_Sigma @ ones)
        w_mv = np.maximum(w_mv, 0)
        w_mv /= np.sum(w_mv)
        benchmarks['Min Variance'] = w_mv
    except:
        benchmarks['Min Variance'] = np.ones(N) / N
    
    try:
        def neg_sharpe(w):
            ret = np.dot(w, mu)
            vol = np.sqrt(np.dot(w, np.dot(Sigma, w)))
            return -ret / (vol + 1e-10)
        
        constraints = [{'type': 'eq', 'fun': lambda w: np.sum(w) - 1}]
        bounds = [(0, 1) for _ in range(N)]
        result = minimize(neg_sharpe, np.ones(N)/N, method='SLSQP',
                         bounds=bounds, constraints=constraints)
        benchmarks['Max Sharpe'] = result.x
    except:
        benchmarks['Max Sharpe'] = np.ones(N) / N
    
    return benchmarks


def efficient_frontier(mu, Sigma, n_points=50):
    """Compute Markowitz efficient frontier."""
    N = len(mu)
    targets = np.linspace(np.min(mu) * 0.8, np.max(mu) * 0.95, n_points)
    
    frontier_ret, frontier_std = [], []
    
    for target in targets:
        def port_vol(w):
            return np.sqrt(np.dot(w, np.dot(Sigma, w)))
        
        constraints = [
            {'type': 'eq', 'fun': lambda w: np.sum(w) - 1},
            {'type': 'eq', 'fun': lambda w, t=target: np.dot(w, mu) - t}
        ]
        bounds = [(0, 1) for _ in range(N)]
        
        try:
            result = minimize(port_vol, np.ones(N)/N, method='SLSQP',
                             bounds=bounds, constraints=constraints)
            if result.success:
                frontier_ret.append(target)
                frontier_std.append(result.fun)
        except:
            pass
    
    return np.array(frontier_ret), np.array(frontier_std)


# =============================================================================
# MAIN ANALYSIS
# =============================================================================

def analyze_market(market_key, output_dir, temperatures=[0.1, 0.5, 1.0, 2.0, 5.0, 10.0]):
    """Run complete analysis for one market."""
    
    market = MARKETS[market_key]
    market_name = market['name']
    
    market_dir = os.path.join(output_dir, market_key)
    os.makedirs(market_dir, exist_ok=True)
    
    print(f"\n{'='*60}")
    print(f"  {market_name}")
    print(f"{'='*60}")
    
    # Download data
    train_data, test_data, valid_tickers = download_market_data(market_key)
    
    if train_data is None:
        return None
    
    train_returns = train_data.pct_change().dropna()
    test_returns = test_data.pct_change().dropna() if test_data is not None else None
    
    labels = list(train_returns.columns)
    N = len(labels)
    
    mu = train_returns.mean().values
    Sigma = train_returns.cov().values
    
    # Clustering
    corr = train_returns.corr().values
    dist = np.sqrt((1 - corr) / 2)
    np.fill_diagonal(dist, 0)
    Z = linkage(squareform(dist), method='ward')
    
    # Reorder
    order = leaves_list(Z)
    mu_ordered = mu[order]
    Sigma_ordered = Sigma[np.ix_(order, order)]
    labels_ordered = [labels[i] for i in order]
    
    corr_ordered = corr[np.ix_(order, order)]
    dist_ordered = np.sqrt((1 - corr_ordered) / 2)
    np.fill_diagonal(dist_ordered, 0)
    Z_ordered = linkage(squareform(dist_ordered), method='ward')
    
    # Hyperbolic distances
    def compute_D_H(Z, N):
        positions = {}
        heights = np.zeros(2 * N - 1)
        children = {i: [] for i in range(2 * N - 1)}
        
        for idx, (c1, c2, h, _) in enumerate(Z):
            node = N + idx
            heights[node] = h
            children[node] = [int(c1), int(c2)]
        
        def get_depth(node):
            if node < N:
                return 0
            return 1 + max(get_depth(children[node][0]), get_depth(children[node][1]))
        
        root = 2 * N - 2
        max_depth = get_depth(root)
        max_radius = 0.92
        
        def embed_node(node, angle_start, angle_end, depth=0):
            angle = (angle_start + angle_end) / 2
            if node < N:
                radius = max_radius
            else:
                radius = max_radius * np.tanh(2.0 * depth / max(max_depth, 1))
            positions[node] = radius * np.exp(1j * angle)
            if node >= N:
                c1, c2 = children[node]
                mid = (angle_start + angle_end) / 2
                embed_node(c1, angle_start, mid, depth + 1)
                embed_node(c2, mid, angle_end, depth + 1)
        
        embed_node(root, 0, 2 * np.pi, 0)
        
        D_H = np.zeros((N, N))
        for i in range(N):
            for j in range(i + 1, N):
                z1, z2 = positions[i], positions[j]
                diff_sq = np.abs(z1 - z2) ** 2
                denom1 = max(1 - np.abs(z1)**2, 1e-10)
                denom2 = max(1 - np.abs(z2)**2, 1e-10)
                arg = 1 + 2 * diff_sq / (denom1 * denom2)
                d = np.arccosh(max(arg, 1.0))
                D_H[i, j] = d
                D_H[j, i] = d
        return D_H
    
    D_H = compute_D_H(Z_ordered, N)
    
    # Create models
    print("\n  Creating models...")
    ttn_optimizer = TTNPortfolioOptimizer(
        mu=mu_ordered, Sigma=Sigma_ordered, linkage_matrix=Z_ordered,
        D=16, chi=8, J0=1.0, alpha=0.5, h_scale=2.0
    )
    
    classical_model = CanonicalXYPortfolio(
        mu=mu_ordered, Sigma=Sigma_ordered, D_hyperbolic=D_H,
        J0=1.0, alpha=0.5, h_scale=2.0
    )
    
    # Optimize
    print("\n  Optimizing...")
    ttn_results = {}
    classical_results = {}
    
    for T in temperatures:
        print(f"    T = {T}...")
        
        ttn_result = ttn_optimizer.optimize(T, n_epochs=200, lr=0.1, patience=30)
        ttn_results[T] = ttn_result
        
        theta_opt, F_opt = classical_model.optimize(T, n_restarts=8, maxiter=300)
        w_classical = classical_model.get_weights(theta_opt, T)
        mu_p_cl = np.dot(w_classical, mu_ordered)
        sigma_p_cl = np.sqrt(np.dot(w_classical, np.dot(Sigma_ordered, w_classical)))
        
        classical_results[T] = {
            'T': T, 'F': F_opt, 'weights': w_classical,
            'mu_p': mu_p_cl, 'sigma_p': sigma_p_cl,
            'entropy': -(w_classical * np.log(w_classical + 1e-10)).sum()
        }
    
    # Benchmarks
    benchmarks = compute_benchmarks(mu_ordered, Sigma_ordered)
    frontier_ret, frontier_std = efficient_frontier(mu_ordered, Sigma_ordered)
    
    # Generate plots
    print("\n  Generating plots...")
    
    # Plot rotor discretization (only once)
    plot_rotor_discretization(16, os.path.join(output_dir, 'rotor_discretization.png'))
    
    # Market-specific plots
    plot_dendrogram(Z_ordered, labels_ordered, os.path.join(market_dir, 'dendrogram.png'))
    
    J = 1.0 * np.exp(-0.5 * D_H)
    np.fill_diagonal(J, 0)
    plot_coupling_matrix(J, labels_ordered, os.path.join(market_dir, 'coupling_matrix.png'))
    
    plot_efficient_frontier(ttn_results, classical_results, benchmarks, frontier_ret, frontier_std,
                            mu_ordered, Sigma_ordered, os.path.join(market_dir, 'efficient_frontier.png'))
    
    plot_weight_comparison(ttn_results, classical_results, labels_ordered, 1.0,
                          os.path.join(market_dir, 'weights_T1.png'))
    
    plot_sharpe_comparison(ttn_results, classical_results, os.path.join(market_dir, 'sharpe_comparison.png'))
    
    plot_entropy_comparison(ttn_results, classical_results, N, os.path.join(market_dir, 'entropy_comparison.png'))
    
    plot_free_energy(ttn_results, classical_results, os.path.join(market_dir, 'free_energy.png'))
    
    if 1.0 in ttn_results:
        plot_convergence(ttn_results[1.0], 1.0, os.path.join(market_dir, 'convergence.png'))
    
    if test_returns is not None:
        plot_oos_performance(ttn_results, classical_results, benchmarks, test_returns,
                            labels_ordered, os.path.join(market_dir, 'oos_performance.png'))
    
    # Save results to JSON
    results_summary = {
        'market': market_name,
        'n_assets': N,
        'temperatures': temperatures,
        'ttn': {str(T): {
            'return': float(ttn_results[T]['mu_p'] * 52 * 100),
            'volatility': float(ttn_results[T]['sigma_p'] * np.sqrt(52) * 100),
            'sharpe': float((ttn_results[T]['mu_p'] * 52) / (ttn_results[T]['sigma_p'] * np.sqrt(52) + 1e-10)),
            'entropy': float(ttn_results[T]['entropy']),
            'free_energy': float(ttn_results[T]['F'])
        } for T in temperatures},
        'classical': {str(T): {
            'return': float(classical_results[T]['mu_p'] * 52 * 100),
            'volatility': float(classical_results[T]['sigma_p'] * np.sqrt(52) * 100),
            'sharpe': float((classical_results[T]['mu_p'] * 52) / (classical_results[T]['sigma_p'] * np.sqrt(52) + 1e-10)),
            'entropy': float(classical_results[T]['entropy']),
            'free_energy': float(classical_results[T]['F'])
        } for T in temperatures}
    }
    
    with open(os.path.join(market_dir, 'results.json'), 'w') as f:
        json.dump(results_summary, f, indent=2)
    
    return results_summary


def main():
    """Run complete analysis."""
    
    output_dir = r'C:\Users\Admin\Downloads\TTN_Analysis'
    os.makedirs(output_dir, exist_ok=True)
    
    print("="*70)
    print("  TREE TENSOR NETWORK PORTFOLIO OPTIMIZATION ANALYSIS")
    print("="*70)
    
    all_results = {}
    
    for market_key in ['SP500', 'DAX40', 'NIKKEI225']:
        try:
            result = analyze_market(market_key, output_dir)
            if result:
                all_results[market_key] = result
        except Exception as e:
            print(f"  Error analyzing {market_key}: {e}")
    
    # Save combined results
    with open(os.path.join(output_dir, 'all_results.json'), 'w') as f:
        json.dump(all_results, f, indent=2)
    
    print(f"\n{'='*70}")
    print(f"  All outputs saved to: {output_dir}")
    print(f"{'='*70}")
    
    return all_results


if __name__ == '__main__':
    main()
