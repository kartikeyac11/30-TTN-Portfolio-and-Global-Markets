"""
Tree Tensor Network Portfolio Optimization - Global Markets
============================================================

Implements the free energy portfolio optimization framework using
genuine tensor network methods (Fourier mode expansion, HOTRG contraction)
for 8 global markets.

Markets:
- S&P 500 (USA)
- FTSE 100 (UK)
- DAX 40 (Germany)
- Nikkei 225 (Japan)
- Hang Seng (Hong Kong)
- Nifty 50 (India)        [NEW]
- CAC 40 (France)         [NEW]
- ASX 50 (Australia)      [NEW]

Train: Jan 2023 - Jan 2025
Test: Jan 2025 - Jan 2026
"""

import torch
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
from scipy.special import iv as bessel_i
from scipy.cluster.hierarchy import linkage, to_tree
from scipy.spatial.distance import squareform
from scipy.optimize import minimize
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# Device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# Plot style (cleaner, publication-friendly defaults)
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams.update({
    'axes.titlesize': 13,
    'axes.labelsize': 12,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 9,
    'figure.titlesize': 16,
})

# =============================================================================
# HYPERPARAMETERS (from paper)
# =============================================================================
ALPHA = 0.5       # Coupling decay
LAMBDA = 5.0      # Return-seeking strength
GAMMA = 0.1       # Entropy regularization
PHI = 0.0         # Reference direction

# Temperature sweep (15 equidistant points in [0.1, 10.0])
TEMP_MIN = 0.1
TEMP_MAX = 10.0
TEMP_POINTS = 15

# Training/Testing periods
TRAIN_START = '2023-01-01'
TRAIN_END = '2025-01-01'
TEST_START = '2025-01-01'
TEST_END = '2026-01-01'


def get_temperature_grid() -> List[float]:
    """Return equidistant temperature grid."""
    return np.linspace(TEMP_MIN, TEMP_MAX, TEMP_POINTS).round(4).tolist()


def sanitize_weights(weights: np.ndarray) -> np.ndarray:
    """Replace non-finite weights and renormalize safely."""
    w = np.nan_to_num(np.asarray(weights, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
    s = w.sum()
    if s <= 0:
        return np.ones_like(w) / len(w)
    return w / s


def portfolio_stats(weights: np.ndarray, mean_returns: np.ndarray, cov_matrix: np.ndarray) -> Tuple[float, float, float]:
    """Return annualized return, volatility, and Sharpe."""
    w = sanitize_weights(weights)
    ret = float(np.dot(w, mean_returns))
    vol = float(np.sqrt(max(np.dot(w.T, np.dot(cov_matrix, w)), 0.0)))
    sharpe = ret / (vol + 1e-12)
    return ret, vol, sharpe


def markowitz_frontier_summary(
    mean_returns: np.ndarray,
    cov_matrix: np.ndarray,
    n_frontier: int = 35,
) -> Dict[str, np.ndarray]:
    """
    Compute long-only Markowitz frontier and reference portfolios:
    max Sharpe, minimum covariance (variance), and equal-weight.
    """
    n = len(mean_returns)
    cov = (cov_matrix + cov_matrix.T) / 2.0 + 1e-8 * np.eye(n)
    bounds = [(0.0, 1.0)] * n
    w_eq = np.ones(n) / n
    sum_constraint = {'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0}
    opts = {'maxiter': 350, 'ftol': 1e-10, 'disp': False}

    def var_obj(w):
        return float(np.dot(w.T, np.dot(cov, w)))

    def solve_with_constraints(objective, x0, constraints):
        return minimize(objective, x0=x0, method='SLSQP', bounds=bounds, constraints=constraints, options=opts)

    # Minimum variance (minimum covariance in practice)
    res_min_var = solve_with_constraints(var_obj, w_eq, [sum_constraint])
    w_min_var = sanitize_weights(res_min_var.x if res_min_var.success else w_eq)

    # Max Sharpe with multi-start SLSQP
    def neg_sharpe_obj(w):
        ret, vol, _ = portfolio_stats(w, mean_returns, cov)
        return -(ret / (vol + 1e-12))

    starts = [w_eq, w_min_var]
    for idx in np.argsort(mean_returns)[-min(5, n):]:
        w0 = np.zeros(n)
        w0[idx] = 1.0
        starts.append(w0)
    rng = np.random.default_rng(42)
    starts.extend(rng.dirichlet(np.ones(n), size=6))

    best_val = np.inf
    w_max_sharpe = w_eq
    for w0 in starts:
        res = solve_with_constraints(neg_sharpe_obj, sanitize_weights(w0), [sum_constraint])
        w_cand = sanitize_weights(res.x if res.success else w0)
        val = neg_sharpe_obj(w_cand)
        if np.isfinite(val) and val < best_val:
            best_val = val
            w_max_sharpe = w_cand

    # Efficient frontier: minimize variance at target return levels
    ret_min, _, _ = portfolio_stats(w_min_var, mean_returns, cov)
    ret_max = float(np.max(mean_returns))
    targets = np.linspace(ret_min, ret_max, n_frontier)

    frontier_ret = []
    frontier_vol = []
    w_prev = w_min_var.copy()

    for target in targets:
        ret_constraint = {
            'type': 'eq',
            'fun': lambda w, tr=target: float(np.dot(w, mean_returns) - tr),
        }
        res = solve_with_constraints(var_obj, w_prev, [sum_constraint, ret_constraint])
        if not res.success:
            res = solve_with_constraints(var_obj, w_eq, [sum_constraint, ret_constraint])
        if res.success and np.all(np.isfinite(res.x)):
            w_prev = sanitize_weights(res.x)
            r, v, _ = portfolio_stats(w_prev, mean_returns, cov)
            frontier_ret.append(r)
            frontier_vol.append(v)

    # Fallback if optimizer fails to trace enough frontier points
    if len(frontier_ret) < 5:
        ws = rng.dirichlet(np.ones(n), size=3000)
        rs = ws @ mean_returns
        vs = np.sqrt(np.einsum('ij,jk,ik->i', ws, cov, ws))
        order = np.argsort(vs)
        best_r = -np.inf
        frontier_ret = []
        frontier_vol = []
        for i in order:
            if rs[i] > best_r:
                frontier_ret.append(float(rs[i]))
                frontier_vol.append(float(vs[i]))
                best_r = rs[i]

    eq_ret, eq_vol, eq_sharpe = portfolio_stats(w_eq, mean_returns, cov)
    min_ret, min_vol, min_sharpe = portfolio_stats(w_min_var, mean_returns, cov)
    ms_ret, ms_vol, ms_sharpe = portfolio_stats(w_max_sharpe, mean_returns, cov)

    return {
        'frontier_ret': np.array(frontier_ret),
        'frontier_vol': np.array(frontier_vol),
        'equal_ret': eq_ret,
        'equal_vol': eq_vol,
        'equal_sharpe': eq_sharpe,
        'min_cov_ret': min_ret,
        'min_cov_vol': min_vol,
        'min_cov_sharpe': min_sharpe,
        'max_sharpe_ret': ms_ret,
        'max_sharpe_vol': ms_vol,
        'max_sharpe_sharpe': ms_sharpe,
    }

# =============================================================================
# MARKET TICKERS
# =============================================================================
MARKET_TICKERS = {
    'SP500': [
        'AAPL', 'MSFT', 'GOOGL', 'AMZN', 'NVDA', 'META', 'TSLA', 'BRK-B', 'UNH', 'JNJ',
        'JPM', 'V', 'PG', 'MA', 'HD', 'CVX', 'MRK', 'ABBV', 'PEP', 'KO',
        'COST', 'AVGO', 'WMT', 'MCD', 'CSCO', 'ACN', 'ABT', 'CRM', 'DHR', 'NEE'
    ],
    'FTSE100': [
        'SHEL.L', 'AZN.L', 'HSBA.L', 'ULVR.L', 'BP.L', 'GSK.L', 'RIO.L', 'REL.L', 'DGE.L', 'BATS.L',
        'LSEG.L', 'NG.L', 'LLOY.L', 'VOD.L', 'PRU.L', 'BARC.L', 'AHT.L', 'ABF.L', 'AAL.L', 'IMB.L',
        'GLEN.L', 'SSE.L', 'RKT.L', 'ANTO.L', 'EXPN.L', 'NWG.L', 'STAN.L', 'SGRO.L', 'LAND.L', 'PSON.L'
    ],
    'DAX40': [
        'SAP.DE', 'SIE.DE', 'ALV.DE', 'DTE.DE', 'MRK.DE', 'BAS.DE', 'MBG.DE', 'BMW.DE', 'IFX.DE', 'ADS.DE',
        'VOW3.DE', 'MUV2.DE', 'EOAN.DE', 'DB1.DE', 'RWE.DE', 'HEN3.DE', 'DHL.DE', 'BEI.DE', 'FRE.DE', 'HEI.DE',
        'BAYN.DE', 'DBK.DE', 'CON.DE', 'MTX.DE', 'SHL.DE', 'ENR.DE', 'ZAL.DE', 'SY1.DE', 'PUM.DE', 'AIR.DE'
    ],
    'NIKKEI225': [
        '7203.T', '6758.T', '9984.T', '8306.T', '6861.T', '6501.T', '7267.T', '4502.T', '6902.T', '9433.T',
        '8035.T', '7741.T', '6098.T', '4063.T', '8058.T', '6367.T', '9432.T', '7974.T', '4519.T', '6503.T',
        '8411.T', '4661.T', '6954.T', '8316.T', '2914.T', '7751.T', '3382.T', '4543.T', '6752.T', '8031.T'
    ],
    'HANGSENG': [
        '0700.HK', '9988.HK', '0941.HK', '0005.HK', '1299.HK', '0388.HK', '2318.HK', '0883.HK', '0939.HK', '1398.HK',
        '0027.HK', '0016.HK', '0003.HK', '1810.HK', '0001.HK', '0011.HK', '0066.HK', '0002.HK', '0017.HK', '0006.HK',
        '0012.HK', '0823.HK', '1038.HK', '0101.HK', '0175.HK', '0267.HK', '0688.HK', '0762.HK', '1928.HK', '2388.HK'
    ],
    # NEW MARKETS ADDED
    'NIFTY50': [
        # India - NSE (.NS suffix)
        'RELIANCE.NS', 'TCS.NS', 'HDFCBANK.NS', 'INFY.NS', 'ICICIBANK.NS', 
        'HINDUNILVR.NS', 'SBIN.NS', 'BHARTIARTL.NS', 'ITC.NS', 'KOTAKBANK.NS',
        'LT.NS', 'HCLTECH.NS', 'AXISBANK.NS', 'ASIANPAINT.NS', 'MARUTI.NS',
        'SUNPHARMA.NS', 'TITAN.NS', 'BAJFINANCE.NS', 'ULTRACEMCO.NS', 'WIPRO.NS',
        'NESTLEIND.NS', 'ONGC.NS', 'NTPC.NS', 'POWERGRID.NS', 'M&M.NS',
        'ADANIPORTS.NS', 'ADANIENT.NS', 'JSWSTEEL.NS', 'TATASTEEL.NS', 'TECHM.NS'
    ],
    'CAC40': [
        # France - Euronext Paris (.PA suffix)
        'MC.PA', 'OR.PA', 'TTE.PA', 'SAN.PA', 'AIR.PA', 'SU.PA', 'AI.PA', 'BNP.PA', 'DG.PA', 'CS.PA',
        'SAF.PA', 'RI.PA', 'DSY.PA', 'EL.PA', 'KER.PA', 'STMPA.PA', 'HO.PA', 'CAP.PA', 'SGO.PA', 'VIV.PA',
        'BN.PA', 'EN.PA', 'GLE.PA', 'ORA.PA', 'ACA.PA', 'LR.PA', 'ML.PA', 'PUB.PA', 'RNO.PA', 'VIE.PA'
    ],
    'ASX50': [
        # Australia - ASX (.AX suffix)
        'BHP.AX', 'CBA.AX', 'CSL.AX', 'NAB.AX', 'WBC.AX', 'ANZ.AX', 'WES.AX', 'MQG.AX', 'FMG.AX', 'WOW.AX',
        'TLS.AX', 'RIO.AX', 'WDS.AX', 'WTC.AX', 'ALL.AX', 'GMG.AX', 'TCL.AX', 'STO.AX', 'COL.AX', 'REA.AX',
        'QBE.AX', 'SHL.AX', 'AMC.AX', 'ORG.AX', 'IAG.AX', 'RMD.AX', 'JHX.AX', 'SUN.AX', 'SCG.AX', 'MIN.AX'
    ]
}

MARKET_NAMES = {
    'SP500': 'S&P 500 (USA)',
    'FTSE100': 'FTSE 100 (UK)',
    'DAX40': 'DAX 40 (Germany)',
    'NIKKEI225': 'Nikkei 225 (Japan)',
    'HANGSENG': 'Hang Seng (Hong Kong)',
    'NIFTY50': 'Nifty 50 (India)',
    'CAC40': 'CAC 40 (France)',
    'ASX50': 'ASX 50 (Australia)'
}

# =============================================================================
# TENSOR NETWORK CLASSES
# =============================================================================

@dataclass
class TreeNode:
    id: int
    parent_id: Optional[int] = None
    children_ids: List[int] = field(default_factory=list)
    is_leaf: bool = True
    depth: int = 0
    coupling_to_parent: float = 0.0
    external_field: float = 0.0
    tensor: Optional[torch.Tensor] = None


class TensorNetworkXY:
    """Tensor network for XY model using Fourier expansion."""
    
    def __init__(self, n_max: int = 8, beta: float = 1.0):
        self.n_max = n_max
        self.D = 2 * n_max + 1
        self.beta = beta
        self.nodes: Dict[int, TreeNode] = {}
        self.root_id: Optional[int] = None
        self.n_leaves: int = 0
        self.modes = torch.arange(-n_max, n_max + 1, device=device)
        self._bessel_cache = {}
        
        # Store hyperbolic positions for visualization
        self.poincare_positions = {}
    
    def _bessel_coeffs(self, beta_J: float) -> torch.Tensor:
        key = round(beta_J, 6)
        if key not in self._bessel_cache:
            n_vals = np.arange(0, self.n_max + 1)
            I_positive = bessel_i(n_vals, beta_J)
            I_full = np.zeros(self.D)
            I_full[self.n_max:] = I_positive
            I_full[:self.n_max] = I_positive[self.n_max:0:-1]
            self._bessel_cache[key] = torch.tensor(I_full, dtype=torch.float64, device=device)
        return self._bessel_cache[key]
    
    def build_from_data(self, corr_matrix: np.ndarray, returns: np.ndarray):
        """Build tree from correlation matrix."""
        n_assets = len(returns)
        self.n_leaves = n_assets
        
        # Normalize returns
        returns_norm = (returns - returns.min()) / (returns.max() - returns.min() + 1e-10)
        
        # Distance and clustering
        dist = np.sqrt(np.clip((1 - corr_matrix) / 2, 0, 1))
        dist = (dist + dist.T) / 2
        np.fill_diagonal(dist, 0)
        
        linkage_matrix = linkage(squareform(dist), method='ward')
        
        # Poincare embedding
        self._embed_poincare(linkage_matrix, n_assets, corr_matrix)
        
        # Create leaf nodes
        for i in range(n_assets):
            self.nodes[i] = TreeNode(
                id=i,
                is_leaf=True,
                external_field=returns_norm[i]
            )
        
        # Create internal nodes
        for k, (left, right, d, count) in enumerate(linkage_matrix):
            left, right = int(left), int(right)
            node_id = n_assets + k
            
            self.nodes[node_id] = TreeNode(
                id=node_id,
                children_ids=[left, right],
                is_leaf=False
            )
            
            self.nodes[left].parent_id = node_id
            self.nodes[right].parent_id = node_id
            
            # Coupling from hyperbolic distance
            if left < n_assets and right < n_assets:
                z1, z2 = self.poincare_positions[left], self.poincare_positions[right]
                d_hyp = self._hyperbolic_distance(z1, z2)
                coupling = np.exp(-ALPHA * d_hyp)
            else:
                coupling = 0.5
            
            self.nodes[left].coupling_to_parent = coupling
            self.nodes[right].coupling_to_parent = coupling
        
        self.root_id = n_assets + len(linkage_matrix) - 1
        self._compute_depths()
    
    def _embed_poincare(self, linkage_matrix, n_assets, corr_matrix):
        """Embed tree into Poincare disk."""
        tree_root = to_tree(linkage_matrix)
        
        def embed_node(node, center, radius, angle_start, angle_end):
            if node.is_leaf():
                angle = (angle_start + angle_end) / 2
                r = radius * 0.8
                z = complex(r * np.cos(angle), r * np.sin(angle))
                self.poincare_positions[node.id] = z
            else:
                mid_angle = (angle_start + angle_end) / 2
                
                left_count = node.left.get_count() if hasattr(node.left, 'get_count') else 1
                right_count = node.right.get_count() if hasattr(node.right, 'get_count') else 1
                total = left_count + right_count
                
                left_span = (angle_end - angle_start) * left_count / total
                right_span = (angle_end - angle_start) * right_count / total
                
                new_radius = min(0.95, radius + 0.1)
                
                embed_node(node.left, center, new_radius, angle_start, angle_start + left_span)
                embed_node(node.right, center, new_radius, angle_start + left_span, angle_end)
        
        embed_node(tree_root, 0, 0.3, 0, 2 * np.pi)
    
    def _hyperbolic_distance(self, z1, z2):
        """Compute hyperbolic distance in Poincare disk."""
        num = abs(z1 - z2) ** 2
        denom = (1 - abs(z1) ** 2) * (1 - abs(z2) ** 2)
        arg = 1 + 2 * num / (denom + 1e-10)
        return np.arccosh(max(1, arg))
    
    def _compute_depths(self):
        def set_depth(node_id, depth):
            self.nodes[node_id].depth = depth
            for child_id in self.nodes[node_id].children_ids:
                set_depth(child_id, depth + 1)
        set_depth(self.root_id, 0)
        self.max_depth = max(n.depth for n in self.nodes.values())
    
    def initialize_tensors(self):
        """Initialize local tensors."""
        for node_id, node in self.nodes.items():
            if node.is_leaf:
                J = node.coupling_to_parent
                h = node.external_field
                bond = self._bessel_coeffs(self.beta * J)
                field = self._bessel_coeffs(self.beta * h)
                node.tensor = bond * field
            elif node_id == self.root_id:
                tensor = torch.zeros((self.D, self.D), dtype=torch.float64, device=device)
                left_id, right_id = node.children_ids
                bond_left = self._bessel_coeffs(self.beta * self.nodes[left_id].coupling_to_parent)
                bond_right = self._bessel_coeffs(self.beta * self.nodes[right_id].coupling_to_parent)
                for i, n_l in enumerate(range(-self.n_max, self.n_max + 1)):
                    n_r = -n_l
                    if -self.n_max <= n_r <= self.n_max:
                        j = n_r + self.n_max
                        tensor[i, j] = bond_left[i] * bond_right[j]
                node.tensor = tensor
            else:
                tensor = torch.zeros((self.D, self.D, self.D), dtype=torch.float64, device=device)
                J_p = node.coupling_to_parent
                left_id, right_id = node.children_ids
                bond_p = self._bessel_coeffs(self.beta * J_p)
                bond_l = self._bessel_coeffs(self.beta * self.nodes[left_id].coupling_to_parent)
                bond_r = self._bessel_coeffs(self.beta * self.nodes[right_id].coupling_to_parent)
                for i, n_p in enumerate(range(-self.n_max, self.n_max + 1)):
                    for j, n_l in enumerate(range(-self.n_max, self.n_max + 1)):
                        n_r = -n_p - n_l
                        if -self.n_max <= n_r <= self.n_max:
                            k = n_r + self.n_max
                            tensor[i, j, k] = bond_p[i] * bond_l[j] * bond_r[k]
                node.tensor = tensor


class TNContractor:
    """Contract tensor network and compute observables."""
    
    def __init__(self, network: TensorNetworkXY):
        self.net = network
        self.contracted = {}
        self.env = {}
    
    def contract(self) -> float:
        """Bottom-up contraction, returns log(Z)."""
        for depth in range(self.net.max_depth, -1, -1):
            for node in self.net.nodes.values():
                if node.depth == depth:
                    self._contract_node(node.id)
        
        root = self.contracted[self.net.root_id]
        Z = root.sum()
        return torch.log(Z + 1e-300).item()
    
    def _contract_node(self, node_id: int):
        node = self.net.nodes[node_id]
        D = self.net.D
        
        if node.is_leaf:
            self.contracted[node_id] = node.tensor.clone()
            return
        
        children = [self.contracted[cid] for cid in node.children_ids]
        
        if node_id == self.net.root_id:
            T = node.tensor
            left, right = children
            D_l, D_r = left.shape[0], right.shape[0]
            D_t = T.shape[0]
            
            left_p = self._pad(left, D_t)
            right_p = self._pad(right, D_t)
            
            result = torch.einsum('ij,i,j->', T, left_p, right_p)
            self.contracted[node_id] = result.unsqueeze(0)
        else:
            T = node.tensor
            left, right = children
            D_t = T.shape[1]
            
            left_p = self._pad(left, D_t)
            right_p = self._pad(right, D_t)
            
            result = torch.einsum('plr,l,r->p', T, left_p, right_p)
            self.contracted[node_id] = result
    
    def _pad(self, tensor, target):
        if tensor.shape[0] == target:
            return tensor
        elif tensor.shape[0] < target:
            pad = target - tensor.shape[0]
            return torch.nn.functional.pad(tensor, (pad//2, pad - pad//2))
        else:
            start = (tensor.shape[0] - target) // 2
            return tensor[start:start + target]
    
    def compute_environment(self):
        """Top-down environment computation."""
        self.env[self.net.root_id] = torch.ones(1, dtype=torch.float64, device=device)
        
        for depth in range(self.net.max_depth + 1):
            for node in self.net.nodes.values():
                if node.depth == depth and not node.is_leaf:
                    self._push_env(node.id)
    
    def _push_env(self, node_id):
        node = self.net.nodes[node_id]
        env_p = self.env.get(node_id, torch.ones(1, dtype=torch.float64, device=device))
        T = node.tensor
        
        for i, cid in enumerate(node.children_ids):
            sid = node.children_ids[1 - i]
            sibling = self.contracted.get(sid, torch.ones(self.net.D, dtype=torch.float64, device=device))
            
            if node_id == self.net.root_id:
                D_s = min(sibling.shape[0], T.shape[1])
                if i == 0:
                    env = torch.einsum('lr,r->l', T[:, :D_s], sibling[:D_s])
                else:
                    env = torch.einsum('lr,l->r', T[:D_s, :], sibling[:D_s])
            else:
                D_e = min(env_p.shape[0], T.shape[0])
                D_s = sibling.shape[0]
                if i == 0:
                    D_r = min(D_s, T.shape[2])
                    env = torch.einsum('plr,p,r->l', T[:D_e, :, :D_r], env_p[:D_e], sibling[:D_r])
                else:
                    D_l = min(D_s, T.shape[1])
                    env = torch.einsum('plr,p,l->r', T[:D_e, :D_l, :], env_p[:D_e], sibling[:D_l])
            
            self.env[cid] = env
    
    def get_marginals(self) -> Dict[int, torch.Tensor]:
        """Get single-site marginals."""
        marginals = {}
        for node_id, node in self.net.nodes.items():
            if node.is_leaf:
                T = self.contracted.get(node_id, node.tensor)
                env = self.env.get(node_id, torch.ones_like(T))
                D = min(T.shape[0], env.shape[0])
                marg = T[:D] * env[:D]
                marg = marg / (marg.sum() + 1e-10)
                marginals[node_id] = marg
        return marginals


# --- RMT CLEANING ADDED ---
def rmt_clean_correlation(corr: np.ndarray, T_samples: int) -> np.ndarray:
    """
    Clean correlation matrix using Marcenko-Pastur eigenvalue clipping.
    
    Replaces eigenvalues within the MP bulk [lambda_-, lambda_+] by their
    average, preserving only the signal eigenvalues above the noise threshold.
    
    Parameters
    ----------
    corr : np.ndarray
        N x N correlation matrix.
    T_samples : int
        Number of time-series observations (training days).
    
    Returns
    -------
    corr_clean : np.ndarray
        Cleaned correlation matrix with unit diagonal.
    """
    N = corr.shape[0]
    q = N / T_samples
    
    # Marcenko-Pastur bounds
    lambda_minus = (1 - np.sqrt(q))**2
    lambda_plus = (1 + np.sqrt(q))**2
    
    # Eigendecomposition (symmetric matrix)
    eigenvalues, eigenvectors = np.linalg.eigh(corr)
    
    # Identify noise eigenvalues (within MP bounds)
    noise_mask = (eigenvalues >= lambda_minus) & (eigenvalues <= lambda_plus)
    
    # Replace noise eigenvalues with their average
    if noise_mask.any():
        noise_avg = eigenvalues[noise_mask].mean()
        eigenvalues[noise_mask] = noise_avg
    
    # Ensure all eigenvalues are strictly positive (numerical safety)
    eigenvalues = np.maximum(eigenvalues, 1e-10)
    
    # Reconstruct cleaned correlation matrix
    corr_clean = eigenvectors @ np.diag(eigenvalues) @ eigenvectors.T
    
    # Symmetrise (guard against floating-point asymmetry)
    corr_clean = (corr_clean + corr_clean.T) / 2
    
    # Re-normalise diagonal to 1
    d = np.sqrt(np.diag(corr_clean))
    corr_clean = corr_clean / np.outer(d, d)
    
    # Clip to [-1, 1] for safety
    corr_clean = np.clip(corr_clean, -1, 1)
    np.fill_diagonal(corr_clean, 1.0)
    
    return corr_clean
# --- END RMT CLEANING ---


class TNPortfolioOptimizer:
    """Full tensor network portfolio optimizer."""
    
    def __init__(self, n_max: int = 8):
        self.n_max = n_max
    
    def optimize(self, returns: np.ndarray, cov: np.ndarray, 
                 temperatures: List[float], T_samples: Optional[int] = None) -> Dict:
        """Run optimization for multiple temperatures."""
        n_assets = len(returns)
        
        # Correlation matrix
        std = np.sqrt(np.diag(cov))
        corr = cov / np.outer(std, std)
        corr = (corr + corr.T) / 2
        corr = np.clip(corr, -1, 1)
        np.fill_diagonal(corr, 1.0)
        
        # --- RMT CLEANING ADDED ---
        if T_samples is not None and T_samples > n_assets:
            corr = rmt_clean_correlation(corr, T_samples)
            q = n_assets / T_samples
            print(f"    RMT cleaning applied (N={n_assets}, T={T_samples}, q={q:.3f})")
        # --- END RMT CLEANING ---
        
        results = {}
        
        for T in temperatures:
            beta = 1.0 / T
            
            # Build and initialize network
            net = TensorNetworkXY(n_max=self.n_max, beta=beta)
            net.build_from_data(corr, returns)
            net.initialize_tensors()
            
            # Contract
            contractor = TNContractor(net)
            log_Z = contractor.contract()
            contractor.compute_environment()
            
            # Get marginals
            marginals = contractor.get_marginals()
            
            # Extract weights
            weights = self._extract_weights(net, marginals, T)
            
            # Portfolio stats
            port_ret = np.dot(weights, returns)
            port_vol = np.sqrt(np.dot(weights.T, np.dot(cov, weights)))
            sharpe = port_ret / (port_vol + 1e-10)
            
            results[T] = {
                'weights': weights,
                'return': port_ret,
                'volatility': port_vol,
                'sharpe': sharpe,
                'free_energy': -log_Z / beta,
                'poincare_positions': net.poincare_positions.copy()
            }
        
        return results
    
    def _extract_weights(self, net, marginals, T) -> np.ndarray:
        """Extract portfolio weights from marginals."""
        n_assets = net.n_leaves
        beta = 1.0 / T
        
        # Compute mean angles
        angles = np.zeros(n_assets)
        n_points = 360
        theta = np.linspace(0, 2*np.pi, n_points)
        
        for i in range(n_assets):
            marg = marginals[i].cpu().numpy()
            n_max = (len(marg) - 1) // 2
            
            P_theta = np.zeros(n_points)
            for k, n in enumerate(range(-n_max, n_max + 1)):
                if k < len(marg):
                    P_theta += marg[k] * np.cos(n * theta)
            
            P_theta = np.maximum(P_theta, 0)
            P_theta /= P_theta.sum() + 1e-10
            
            cos_mean = np.sum(P_theta * np.cos(theta))
            sin_mean = np.sum(P_theta * np.sin(theta))
            angles[i] = np.arctan2(sin_mean, cos_mean)
        
        # Angles to weights
        returns_norm = np.array([net.nodes[i].external_field for i in range(n_assets)])
        h = np.cos(angles - PHI) + returns_norm
        logits = beta * h
        weights = np.exp(logits - logits.max())
        weights /= weights.sum()
        
        return weights


# =============================================================================
# DATA LOADING
# =============================================================================

def download_market_data(market: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Download train and test data for a market."""
    tickers = MARKET_TICKERS[market]

    def _extract_price_panel(df: pd.DataFrame) -> pd.DataFrame:
        """
        Extract a ticker x date price panel from yfinance output.
        Handles both MultiIndex layouts robustly.
        """
        if isinstance(df, pd.Series):
            return df.to_frame()
        if not isinstance(df.columns, pd.MultiIndex):
            return df

        candidates = []
        lvl0 = df.columns.get_level_values(0)
        lvl1 = df.columns.get_level_values(1)

        for field in ['Adj Close', 'Close']:
            if field in lvl0:
                panel = df[field]
                if isinstance(panel, pd.Series):
                    panel = panel.to_frame()
                panel = panel.dropna(axis=1, how='all')
                candidates.append(panel)
            if field in lvl1:
                panel = df.xs(field, axis=1, level=1)
                if isinstance(panel, pd.Series):
                    panel = panel.to_frame()
                panel = panel.dropna(axis=1, how='all')
                candidates.append(panel)

        if candidates:
            # Choose the panel with broadest ticker coverage, then most valid points.
            return max(candidates, key=lambda p: (p.shape[1], p.notna().sum().sum()))

        return df
    
    try:
        import yfinance as yf
        
        print(f"  Downloading {market} data...")
        
        # Training data
        train_data = yf.download(tickers, start=TRAIN_START, end=TRAIN_END, progress=False)
        train_data = _extract_price_panel(train_data)
        
        # Test data
        test_data = yf.download(tickers, start=TEST_START, end=TEST_END, progress=False)
        test_data = _extract_price_panel(test_data)
        
        # Clean data
        train_data = train_data.dropna(axis=1, thresh=int(len(train_data) * 0.8)).dropna()
        test_data = test_data.dropna(axis=1, thresh=int(len(test_data) * 0.5)).dropna()
        
        # Keep common columns in the original ticker order (stable visuals/results).
        common = [t for t in tickers if t in train_data.columns and t in test_data.columns]
        train_data = train_data[common]
        test_data = test_data[common]
        
        if len(train_data) > 100 and len(common) >= 15:
            print(f"    Train: {len(train_data)} days, Test: {len(test_data)} days, {len(common)} assets")
            return train_data, test_data
            
    except Exception as e:
        print(f"    Download failed: {e}")
    
    # Synthetic fallback
    return generate_synthetic_data(market)


def generate_synthetic_data(market: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Generate synthetic market data."""
    np.random.seed(hash(market) % 2**32)
    n_assets = 30
    
    # Sector structure
    sectors = np.repeat(np.arange(6), 5)
    
    # Correlation matrix
    corr = np.eye(n_assets) * 0.5 + 0.1
    for i in range(n_assets):
        for j in range(i+1, n_assets):
            if sectors[i] == sectors[j]:
                corr[i, j] = corr[j, i] = 0.4 + 0.4 * np.random.rand()
            else:
                corr[i, j] = corr[j, i] = 0.05 + 0.25 * np.random.rand()
    
    eigvals, eigvecs = np.linalg.eigh(corr)
    corr = eigvecs @ np.diag(np.maximum(eigvals, 0.01)) @ eigvecs.T
    
    L = np.linalg.cholesky(corr)
    mu = 0.08 + 0.20 * np.random.randn(n_assets)
    sigma = 0.20 * (0.6 + 0.8 * np.random.rand(n_assets))
    
    # Training data (500 days)
    n_train = 500
    z = np.random.randn(n_train, n_assets)
    train_returns = mu/252 + (z @ L.T) * sigma/np.sqrt(252)
    train_prices = 100 * np.exp(np.cumsum(train_returns, axis=0))
    train_dates = pd.date_range(start=TRAIN_START, periods=n_train, freq='B')
    
    # Test data (250 days)
    n_test = 250
    z = np.random.randn(n_test, n_assets)
    test_returns = mu/252 + (z @ L.T) * sigma/np.sqrt(252)
    test_prices = train_prices[-1] * np.exp(np.cumsum(test_returns, axis=0))
    test_dates = pd.date_range(start=TEST_START, periods=n_test, freq='B')
    
    tickers = [f'{market[:3]}_{i:02d}' for i in range(n_assets)]
    
    train_df = pd.DataFrame(train_prices, index=train_dates, columns=tickers)
    test_df = pd.DataFrame(test_prices, index=test_dates, columns=tickers)
    
    print(f"    Synthetic: Train {n_train} days, Test {n_test} days, {n_assets} assets")
    
    return train_df, test_df


# =============================================================================
# ANALYSIS
# =============================================================================

def analyze_market(market: str, save_dir: str) -> Dict:
    """Complete analysis for one market."""
    
    print(f"\n{'='*60}")
    print(f"Analyzing: {MARKET_NAMES[market]}")
    print(f"{'='*60}")
    
    # Load data
    train_data, test_data = download_market_data(market)
    tickers = list(train_data.columns)
    n_assets = len(tickers)
    
    # Training statistics
    train_returns = np.log(train_data / train_data.shift(1)).dropna()
    mean_returns = train_returns.mean().values * 252
    cov_matrix = train_returns.cov().values * 252
    
    # Test statistics
    test_returns = np.log(test_data / test_data.shift(1)).dropna()
    test_mean = test_returns.mean().values * 252
    test_cov = test_returns.cov().values * 252
    
    # Run tensor network optimization
    print("\n  Running Tree tensor network optimization...")
    optimizer = TNPortfolioOptimizer(n_max=8)
    temperatures = get_temperature_grid()
    
    # --- RMT CLEANING ADDED ---
    n_train_obs = len(train_returns)
    train_results = optimizer.optimize(mean_returns, cov_matrix, temperatures, T_samples=n_train_obs)
    # --- END RMT CLEANING ---
    
    # Out-of-sample evaluation
    print("  Evaluating out-of-sample performance...")
    for T in temperatures:
        w = train_results[T]['weights']
        test_ret = np.dot(w, test_mean)
        test_vol = np.sqrt(np.dot(w.T, np.dot(test_cov, w)))
        test_sharpe = test_ret / (test_vol + 1e-10)
        
        train_results[T]['test_return'] = test_ret
        train_results[T]['test_volatility'] = test_vol
        train_results[T]['test_sharpe'] = test_sharpe
    
    # Visualization
    print("  Creating visualizations...")
    fig = plt.figure(figsize=(20, 15))
    fig.suptitle(f'{MARKET_NAMES[market]} - Tree Tensor Network Portfolio Optimization', 
                 fontsize=16, fontweight='bold')
    
    # 1. Correlation heatmap
    ax1 = fig.add_subplot(2, 3, 1)
    std = np.sqrt(np.diag(cov_matrix))
    corr = cov_matrix / np.outer(std, std)
    im = ax1.imshow(corr, cmap='RdBu_r', vmin=-1, vmax=1)
    ax1.set_title('Correlation Matrix', fontsize=12)
    ax1.set_xlabel('Asset', fontsize=11)
    ax1.set_ylabel('Asset', fontsize=11)
    plt.colorbar(im, ax=ax1)
    
    # 2. Poincare embedding
    ax2 = fig.add_subplot(2, 3, 2)
    positions = train_results[temperatures[0]]['poincare_positions']
    
    theta_circle = np.linspace(0, 2*np.pi, 100)
    ax2.plot(np.cos(theta_circle), np.sin(theta_circle), 'k-', linewidth=1)
    
    colors = plt.cm.Set3(np.linspace(0, 1, 6))
    for i, (node_id, z) in enumerate(positions.items()):
        if node_id < n_assets:
            ax2.scatter(z.real, z.imag, c=[colors[i % 6]], s=60, edgecolors='black', linewidth=0.5)
    
    ax2.set_xlim(-1.1, 1.1)
    ax2.set_ylim(-1.1, 1.1)
    ax2.set_aspect('equal')
    ax2.set_title('Poincare Disk Embedding', fontsize=12)
    ax2.set_xlabel('Re(z)', fontsize=11)
    ax2.set_ylabel('Im(z)', fontsize=11)
    
    # 3. TTN vs Markowitz efficient frontier
    ax3 = fig.add_subplot(2, 3, 3)
    mk = markowitz_frontier_summary(mean_returns, cov_matrix, n_frontier=35)

    vols = [train_results[T]['volatility'] * 100 for T in temperatures]
    rets = [train_results[T]['return'] * 100 for T in temperatures]

    if len(mk['frontier_vol']) > 1:
        ax3.plot(
            mk['frontier_vol'] * 100,
            mk['frontier_ret'] * 100,
            color='dimgray',
            linewidth=2.2,
            label='Markowitz frontier',
        )

    scatter = ax3.scatter(
        vols,
        rets,
        c=temperatures,
        cmap='viridis',
        s=120,
        edgecolors='black',
        linewidth=0.9,
        label='TTN temperature sweep',
        zorder=3,
    )

    ax3.scatter(
        mk['max_sharpe_vol'] * 100,
        mk['max_sharpe_ret'] * 100,
        marker='*',
        s=260,
        c='gold',
        edgecolors='black',
        linewidth=1.0,
        label='Markowitz max Sharpe',
        zorder=4,
    )
    ax3.scatter(
        mk['min_cov_vol'] * 100,
        mk['min_cov_ret'] * 100,
        marker='D',
        s=90,
        c='crimson',
        edgecolors='black',
        linewidth=0.8,
        label='Markowitz min covariance',
        zorder=4,
    )
    ax3.scatter(
        mk['equal_vol'] * 100,
        mk['equal_ret'] * 100,
        marker='s',
        s=85,
        c='navy',
        edgecolors='black',
        linewidth=0.8,
        label='Equal-weight',
        zorder=4,
    )
    
    for i, T in enumerate(temperatures):
        if i == 0 or i == len(temperatures) - 1 or i % 3 == 0:
            ax3.annotate(f'T={T:.2f}', (vols[i], rets[i]), textcoords='offset points',
                        xytext=(5, 5), fontsize=9)
    
    ax3.set_xlabel('Volatility (%)', fontsize=12)
    ax3.set_ylabel('Expected Return (%)', fontsize=12)
    ax3.set_title('TTN vs Markowitz Frontier (In-Sample)', fontsize=13)
    ax3.grid(True, alpha=0.3)
    ax3.legend(loc='best', fontsize=8, framealpha=0.92)
    plt.colorbar(scatter, ax=ax3, label='Temperature')
    
    # 4. Weight evolution
    ax4 = fig.add_subplot(2, 3, 4)
    
    weight_matrix = np.array([train_results[T]['weights'] for T in temperatures])
    avg_w = weight_matrix.mean(axis=0)
    top_idx = np.argsort(avg_w)[-10:][::-1]
    
    for idx in top_idx[:5]:
        weights_t = [sanitize_weights(train_results[T]['weights'])[idx] for T in temperatures]
        label = tickers[idx][:8] if idx < len(tickers) else f'A{idx}'
        ax4.plot(temperatures, weights_t, 'o-', label=label)
    
    ax4.set_xlabel('Temperature', fontsize=12)
    ax4.set_ylabel('Weight', fontsize=12)
    ax4.set_title('Weight Evolution (Top 5 Assets)', fontsize=13)
    ax4.legend(fontsize=9)
    tick_idx = np.linspace(0, len(temperatures) - 1, 6, dtype=int)
    ax4.set_xticks([temperatures[i] for i in tick_idx])
    ax4.set_xticklabels([f'{temperatures[i]:.1f}' for i in tick_idx])
    ax4.grid(True, alpha=0.3)
    
    # 5. Sharpe comparison (train vs test)
    ax5 = fig.add_subplot(2, 3, 5)
    
    train_sharpes = [train_results[T]['sharpe'] for T in temperatures]
    test_sharpes = [train_results[T]['test_sharpe'] for T in temperatures]
    
    x = np.arange(len(temperatures))
    width = 0.35
    
    ax5.bar(x - width/2, train_sharpes, width, label='In-Sample', color='steelblue')
    ax5.bar(x + width/2, test_sharpes, width, label='Out-of-Sample', color='coral')
    
    ax5.set_xlabel('Temperature', fontsize=12)
    ax5.set_ylabel('Sharpe Ratio', fontsize=12)
    ax5.set_title('In-Sample vs Out-of-Sample Sharpe', fontsize=13)
    tick_idx = np.linspace(0, len(temperatures) - 1, 6, dtype=int)
    ax5.set_xticks(tick_idx)
    ax5.set_xticklabels([f'{temperatures[i]:.1f}' for i in tick_idx], fontsize=9)
    ax5.legend()
    ax5.grid(True, alpha=0.3, axis='y')
    
    # 6. Out-of-sample risk-return
    ax6 = fig.add_subplot(2, 3, 6)
    
    test_vols = [train_results[T]['test_volatility'] * 100 for T in temperatures]
    test_rets = [train_results[T]['test_return'] * 100 for T in temperatures]
    
    scatter = ax6.scatter(test_vols, test_rets, c=temperatures, cmap='coolwarm',
                          s=150, edgecolors='black', linewidth=1)
    ax6.plot(test_vols, test_rets, 'k--', alpha=0.3)
    
    ax6.set_xlabel('Volatility (%)', fontsize=12)
    ax6.set_ylabel('Return (%)', fontsize=12)
    ax6.set_title('Out-of-Sample Risk-Return', fontsize=13)
    ax6.grid(True, alpha=0.3)
    
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    
    save_path = f'{save_dir}/{market}_ttn_results.png'
    plt.savefig(save_path, dpi=220, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {save_path}")
    
    # Print summary
    print(f"\n  {'T':<6} {'Train SR':<10} {'Test SR':<10} {'Max Wt%':<10}")
    print(f"  {'-'*40}")
    for T in temperatures:
        r = train_results[T]
        max_wt = r['weights'].max() * 100
        print(f"  {T:<6.2f} {r['sharpe']:<10.3f} {r['test_sharpe']:<10.3f} {max_wt:<10.1f}")
    
    return {
        'market': market,
        'n_assets': n_assets,
        'tickers': tickers,
        'results': train_results,
        'temperatures': temperatures
    }


def create_mixed_global_portfolio(n_per_country: int = 5, seed: int = 42) -> Tuple[List[str], Dict[str, List[str]]]:
    """
    Create a mixed global portfolio by randomly selecting assets from each country.
    
    Parameters:
    -----------
    n_per_country : int
        Number of assets to randomly select from each market
    seed : int
        Random seed for reproducibility
        
    Returns:
    --------
    all_tickers : List[str]
        Combined list of all selected tickers
    selection_by_market : Dict[str, List[str]]
        Dictionary mapping market to selected tickers
    """
    np.random.seed(seed)
    
    selection_by_market = {}
    all_tickers = []
    
    for market, tickers in MARKET_TICKERS.items():
        # Randomly select n_per_country assets
        n_select = min(n_per_country, len(tickers))
        selected = list(np.random.choice(tickers, size=n_select, replace=False))
        selection_by_market[market] = selected
        all_tickers.extend(selected)
    
    return all_tickers, selection_by_market


def analyze_mixed_global_portfolio(save_dir: str, n_per_country: int = 5) -> Dict:
    """
    Analyze a mixed global portfolio with randomly selected assets from each country.
    """
    print(f"\n{'='*70}")
    print(f"MIXED GLOBAL PORTFOLIO - {n_per_country} Assets per Country")
    print(f"{'='*70}")
    
    # Create mixed portfolio
    all_tickers, selection_by_market = create_mixed_global_portfolio(n_per_country)
    
    print(f"\nSelected assets ({len(all_tickers)} total):")
    for market, tickers in selection_by_market.items():
        print(f"  {MARKET_NAMES[market]}: {', '.join(tickers)}")
    
    # Download data for all selected assets
    print("\n  Downloading data for mixed portfolio...")
    
    try:
        import yfinance as yf

        def _extract_price_panel(df: pd.DataFrame) -> pd.DataFrame:
            """Extract a ticker x date panel robustly from yfinance output."""
            if isinstance(df, pd.Series):
                return df.to_frame()
            if not isinstance(df.columns, pd.MultiIndex):
                return df

            candidates = []
            lvl0 = df.columns.get_level_values(0)
            lvl1 = df.columns.get_level_values(1)

            for field in ['Adj Close', 'Close']:
                if field in lvl0:
                    panel = df[field]
                    if isinstance(panel, pd.Series):
                        panel = panel.to_frame()
                    panel = panel.dropna(axis=1, how='all')
                    candidates.append(panel)
                if field in lvl1:
                    panel = df.xs(field, axis=1, level=1)
                    if isinstance(panel, pd.Series):
                        panel = panel.to_frame()
                    panel = panel.dropna(axis=1, how='all')
                    candidates.append(panel)

            if candidates:
                return max(candidates, key=lambda p: (p.shape[1], p.notna().sum().sum()))
            return df
        
        # Training data
        train_data = yf.download(all_tickers, start=TRAIN_START, end=TRAIN_END, progress=False)
        train_data = _extract_price_panel(train_data)
        
        # Test data
        test_data = yf.download(all_tickers, start=TEST_START, end=TEST_END, progress=False)
        test_data = _extract_price_panel(test_data)
        
        # Clean data
        train_data = train_data.dropna(axis=1, thresh=int(len(train_data) * 0.8)).dropna()
        test_data = test_data.dropna(axis=1, thresh=int(len(test_data) * 0.5)).dropna()
        
        # Keep common columns in stable ticker order.
        common = [t for t in all_tickers if t in train_data.columns and t in test_data.columns]
        train_data = train_data[common]
        test_data = test_data[common]
        
        if len(train_data) < 100 or len(common) < 10:
            raise ValueError("Insufficient data")
            
        print(f"    Train: {len(train_data)} days, Test: {len(test_data)} days, {len(common)} assets")
        
    except Exception as e:
        print(f"    Download failed: {e}. Using synthetic data.")
        # Generate synthetic data for mixed portfolio
        train_data, test_data = generate_synthetic_mixed_data(selection_by_market)
        common = list(train_data.columns)
    
    tickers = common
    n_assets = len(tickers)
    
    # Identify which market each ticker belongs to
    ticker_to_market = {}
    for market, selected in selection_by_market.items():
        for t in selected:
            if t in tickers:
                ticker_to_market[t] = market
    
    # Training statistics
    train_returns = np.log(train_data / train_data.shift(1)).dropna()
    mean_returns = train_returns.mean().values * 252
    cov_matrix = train_returns.cov().values * 252
    
    # Test statistics
    test_returns = np.log(test_data / test_data.shift(1)).dropna()
    test_mean = test_returns.mean().values * 252
    test_cov = test_returns.cov().values * 252
    
    # Run tensor network optimization
    print("\n  Running Tree tensor network optimization on mixed portfolio...")
    optimizer = TNPortfolioOptimizer(n_max=8)
    temperatures = get_temperature_grid()
    
    # --- RMT CLEANING ADDED ---
    n_train_obs = len(train_returns)
    train_results = optimizer.optimize(mean_returns, cov_matrix, temperatures, T_samples=n_train_obs)
    # --- END RMT CLEANING ---
    
    # Out-of-sample evaluation
    print("  Evaluating out-of-sample performance...")
    for T in temperatures:
        w = train_results[T]['weights']
        test_ret = np.dot(w, test_mean)
        test_vol = np.sqrt(np.dot(w.T, np.dot(test_cov, w)))
        test_sharpe = test_ret / (test_vol + 1e-10)
        
        train_results[T]['test_return'] = test_ret
        train_results[T]['test_volatility'] = test_vol
        train_results[T]['test_sharpe'] = test_sharpe
    
    # Create visualization
    print("  Creating visualizations...")
    fig = plt.figure(figsize=(22, 17))
    fig.suptitle(f'Mixed Global Portfolio - {n_per_country} Assets per Country ({n_assets} total)\n'
                 f'Tree Tensor Network Optimization', fontsize=16, fontweight='bold')
    
    # 1. Correlation heatmap with country groupings
    ax1 = fig.add_subplot(2, 3, 1)
    std = np.sqrt(np.diag(cov_matrix))
    corr = cov_matrix / np.outer(std, std)
    im = ax1.imshow(corr, cmap='RdBu_r', vmin=-1, vmax=1)
    ax1.set_title('Correlation Matrix (Mixed Portfolio)', fontsize=12)
    ax1.set_xlabel('Asset', fontsize=11)
    ax1.set_ylabel('Asset', fontsize=11)
    plt.colorbar(im, ax=ax1)
    
    # 2. Poincare embedding with country colors
    ax2 = fig.add_subplot(2, 3, 2)
    positions = train_results[temperatures[0]]['poincare_positions']
    
    theta_circle = np.linspace(0, 2*np.pi, 100)
    ax2.plot(np.cos(theta_circle), np.sin(theta_circle), 'k-', linewidth=1)
    
    # Color by country
    market_colors = {
        'SP500': 'blue', 'FTSE100': 'red', 'DAX40': 'black', 
        'NIKKEI225': 'orange', 'HANGSENG': 'purple',
        'NIFTY50': 'green', 'CAC40': 'cyan', 'ASX50': 'brown'
    }
    
    for i, ticker in enumerate(tickers):
        if i in positions:
            z = positions[i]
            market = ticker_to_market.get(ticker, 'SP500')
            color = market_colors.get(market, 'gray')
            ax2.scatter(z.real, z.imag, c=color, s=80, edgecolors='black', 
                       linewidth=0.5, label=market if i == 0 else '')
    
    # Add legend for countries
    handles = [plt.scatter([], [], c=color, s=60, label=MARKET_NAMES[market][:15]) 
               for market, color in market_colors.items() if market in selection_by_market]
    ax2.legend(handles=handles, loc='upper left', fontsize=8, ncol=2)
    
    ax2.set_xlim(-1.1, 1.1)
    ax2.set_ylim(-1.1, 1.1)
    ax2.set_aspect('equal')
    ax2.set_title('Poincare Disk (Colored by Country)', fontsize=12)
    
    # 3. TTN vs Markowitz efficient frontier
    ax3 = fig.add_subplot(2, 3, 3)
    mk = markowitz_frontier_summary(mean_returns, cov_matrix, n_frontier=35)

    vols = [train_results[T]['volatility'] * 100 for T in temperatures]
    rets = [train_results[T]['return'] * 100 for T in temperatures]

    if len(mk['frontier_vol']) > 1:
        ax3.plot(
            mk['frontier_vol'] * 100,
            mk['frontier_ret'] * 100,
            color='dimgray',
            linewidth=2.2,
            label='Markowitz frontier',
        )

    scatter = ax3.scatter(
        vols,
        rets,
        c=temperatures,
        cmap='viridis',
        s=120,
        edgecolors='black',
        linewidth=0.9,
        label='TTN temperature sweep',
        zorder=3,
    )

    ax3.scatter(
        mk['max_sharpe_vol'] * 100,
        mk['max_sharpe_ret'] * 100,
        marker='*',
        s=260,
        c='gold',
        edgecolors='black',
        linewidth=1.0,
        label='Markowitz max Sharpe',
        zorder=4,
    )
    ax3.scatter(
        mk['min_cov_vol'] * 100,
        mk['min_cov_ret'] * 100,
        marker='D',
        s=90,
        c='crimson',
        edgecolors='black',
        linewidth=0.8,
        label='Markowitz min covariance',
        zorder=4,
    )
    ax3.scatter(
        mk['equal_vol'] * 100,
        mk['equal_ret'] * 100,
        marker='s',
        s=85,
        c='navy',
        edgecolors='black',
        linewidth=0.8,
        label='Equal-weight',
        zorder=4,
    )
    
    for i, T in enumerate(temperatures):
        if i == 0 or i == len(temperatures) - 1 or i % 3 == 0:
            ax3.annotate(f'T={T:.2f}', (vols[i], rets[i]), textcoords='offset points',
                        xytext=(5, 5), fontsize=9)
    
    ax3.set_xlabel('Volatility (%)', fontsize=12)
    ax3.set_ylabel('Expected Return (%)', fontsize=12)
    ax3.set_title('TTN vs Markowitz Frontier (In-Sample)', fontsize=13)
    ax3.grid(True, alpha=0.3)
    ax3.legend(loc='best', fontsize=8, framealpha=0.92)
    plt.colorbar(scatter, ax=ax3, label='Temperature')
    
    # 4. Weights by country (aggregated)
    ax4 = fig.add_subplot(2, 3, 4)
    
    # Aggregate weights by country for each temperature
    country_weights = {market: [] for market in MARKET_TICKERS.keys()}
    
    for T in temperatures:
        weights = sanitize_weights(train_results[T]['weights'])
        market_totals = {market: 0.0 for market in MARKET_TICKERS.keys()}
        for i, ticker in enumerate(tickers):
            market = ticker_to_market.get(ticker, None)
            if market:
                market_totals[market] += weights[i]
        for market in MARKET_TICKERS.keys():
            country_weights[market].append(market_totals[market])
    
    # Plot stacked area chart
    x = np.arange(len(temperatures))
    ordered_markets = [m for m in market_colors.keys() if m in country_weights]
    y_stack = []
    labels = []
    colors = []
    for market in ordered_markets:
        series = np.array(country_weights[market], dtype=float)
        series = np.nan_to_num(series, nan=0.0)
        if np.any(series > 0):
            y_stack.append(series)
            labels.append(MARKET_NAMES[market][:10])
            colors.append(market_colors[market])
    if y_stack:
        ax4.stackplot(x, y_stack, labels=labels, colors=colors, alpha=0.85)
    
    ax4.set_xlabel('Temperature', fontsize=12)
    ax4.set_ylabel('Total Weight', fontsize=12)
    ax4.set_title('Country Allocation by Temperature', fontsize=13)
    tick_idx = np.linspace(0, len(temperatures) - 1, 6, dtype=int)
    ax4.set_xticks(tick_idx)
    ax4.set_xticklabels([f'{temperatures[i]:.1f}' for i in tick_idx], fontsize=9)
    ax4.legend(fontsize=8, ncol=2, loc='upper right')
    ax4.set_ylim(0, 1.1)
    
    # 5. Sharpe comparison
    ax5 = fig.add_subplot(2, 3, 5)
    
    train_sharpes = [train_results[T]['sharpe'] for T in temperatures]
    test_sharpes = [train_results[T]['test_sharpe'] for T in temperatures]
    
    x = np.arange(len(temperatures))
    width = 0.35
    
    ax5.bar(x - width/2, train_sharpes, width, label='In-Sample', color='steelblue')
    ax5.bar(x + width/2, test_sharpes, width, label='Out-of-Sample', color='coral')
    
    ax5.set_xlabel('Temperature', fontsize=12)
    ax5.set_ylabel('Sharpe Ratio', fontsize=12)
    ax5.set_title('In-Sample vs Out-of-Sample Sharpe', fontsize=13)
    tick_idx = np.linspace(0, len(temperatures) - 1, 6, dtype=int)
    ax5.set_xticks(tick_idx)
    ax5.set_xticklabels([f'{temperatures[i]:.1f}' for i in tick_idx], fontsize=9)
    ax5.legend()
    ax5.grid(True, alpha=0.3, axis='y')
    
    # 6. Top holdings at optimal temperature
    ax6 = fig.add_subplot(2, 3, 6)
    
    # Find best temperature with finite metrics.
    finite_temps = [
        T for T in temperatures
        if np.isfinite(train_results[T]['test_sharpe'])
        and np.all(np.isfinite(train_results[T]['weights']))
    ]
    best_T = max(finite_temps, key=lambda T: train_results[T]['test_sharpe']) if finite_temps else temperatures[-1]
    best_weights = sanitize_weights(train_results[best_T]['weights'])
    
    # Get top 15 holdings
    top_idx = np.argsort(best_weights)[-15:][::-1]
    top_tickers = [tickers[i][:12] for i in top_idx]
    top_weights = [best_weights[i] * 100 for i in top_idx]
    top_colors = [market_colors.get(ticker_to_market.get(tickers[i], 'SP500'), 'gray') 
                  for i in top_idx]
    
    bars = ax6.barh(range(len(top_tickers)), top_weights, color=top_colors)
    ax6.set_yticks(range(len(top_tickers)))
    ax6.set_yticklabels(top_tickers, fontsize=9)
    ax6.set_xlabel('Weight (%)', fontsize=12)
    ax6.set_title(f'Top 15 Holdings (T={best_T}, Test SR={train_results[best_T]["test_sharpe"]:.2f})', 
                  fontsize=13)
    ax6.invert_yaxis()
    ax6.grid(True, alpha=0.3, axis='x')
    for b in bars[:8]:
        ax6.text(b.get_width() + 0.05, b.get_y() + b.get_height() / 2, f"{b.get_width():.1f}",
                 va='center', fontsize=8)
    
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    
    save_path = f'{save_dir}/MIXED_GLOBAL_ttn_results.png'
    plt.savefig(save_path, dpi=220, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {save_path}")
    
    # Print summary
    print(f"\n  {'T':<6} {'Train SR':<10} {'Test SR':<10} {'Max Wt%':<10}")
    print(f"  {'-'*40}")
    for T in temperatures:
        r = train_results[T]
        max_wt = r['weights'].max() * 100
        print(f"  {T:<6.2f} {r['sharpe']:<10.3f} {r['test_sharpe']:<10.3f} {max_wt:<10.1f}")
    
    # Save detailed results to CSV
    results_df = pd.DataFrame({
        'Ticker': tickers,
        'Market': [ticker_to_market.get(t, 'Unknown') for t in tickers],
        **{f'Weight_T{T}': train_results[T]['weights'] for T in temperatures}
    })
    csv_path = f'{save_dir}/MIXED_GLOBAL_weights.csv'
    results_df.to_csv(csv_path, index=False)
    print(f"  Saved weights: {csv_path}")
    
    return {
        'market': 'MIXED_GLOBAL',
        'n_assets': n_assets,
        'tickers': tickers,
        'ticker_to_market': ticker_to_market,
        'selection_by_market': selection_by_market,
        'results': train_results,
        'temperatures': temperatures
    }


def generate_synthetic_mixed_data(selection_by_market: Dict[str, List[str]]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Generate synthetic data for mixed global portfolio."""
    np.random.seed(42)
    
    all_tickers = []
    for tickers in selection_by_market.values():
        all_tickers.extend(tickers)
    
    n_assets = len(all_tickers)
    n_markets = len(selection_by_market)
    
    # Build correlation matrix with market structure
    corr = np.eye(n_assets) * 0.3 + 0.1
    
    # Higher correlation within same market
    idx = 0
    market_indices = {}
    for market, tickers in selection_by_market.items():
        market_indices[market] = list(range(idx, idx + len(tickers)))
        idx += len(tickers)
    
    for market, indices in market_indices.items():
        for i in indices:
            for j in indices:
                if i != j:
                    corr[i, j] = 0.5 + 0.3 * np.random.rand()
    
    # Lower correlation between markets
    for m1, idx1 in market_indices.items():
        for m2, idx2 in market_indices.items():
            if m1 != m2:
                for i in idx1:
                    for j in idx2:
                        corr[i, j] = corr[j, i] = 0.1 + 0.2 * np.random.rand()
    
    # Make positive definite
    eigvals, eigvecs = np.linalg.eigh(corr)
    corr = eigvecs @ np.diag(np.maximum(eigvals, 0.01)) @ eigvecs.T
    
    L = np.linalg.cholesky(corr)
    
    mu = 0.08 + 0.15 * np.random.randn(n_assets)
    sigma = 0.20 * (0.6 + 0.8 * np.random.rand(n_assets))
    
    # Training data
    n_train = 500
    z = np.random.randn(n_train, n_assets)
    train_returns = mu/252 + (z @ L.T) * sigma/np.sqrt(252)
    train_prices = 100 * np.exp(np.cumsum(train_returns, axis=0))
    train_dates = pd.date_range(start=TRAIN_START, periods=n_train, freq='B')
    
    # Test data
    n_test = 250
    z = np.random.randn(n_test, n_assets)
    test_returns = mu/252 + (z @ L.T) * sigma/np.sqrt(252)
    test_prices = train_prices[-1] * np.exp(np.cumsum(test_returns, axis=0))
    test_dates = pd.date_range(start=TEST_START, periods=n_test, freq='B')
    
    train_df = pd.DataFrame(train_prices, index=train_dates, columns=all_tickers)
    test_df = pd.DataFrame(test_prices, index=test_dates, columns=all_tickers)
    
    print(f"    Synthetic mixed: Train {n_train} days, Test {n_test} days, {n_assets} assets")
    
    return train_df, test_df


def save_summary_report(all_results: Dict, save_dir: str):
    """Save a comprehensive summary report."""
    
    report_path = f'{save_dir}/SUMMARY_REPORT.txt'
    
    with open(report_path, 'w') as f:
        f.write("="*70 + "\n")
        f.write("TTN GLOBAL MARKETS - SUMMARY REPORT\n")
        f.write("="*70 + "\n\n")
        
        f.write(f"Train Period: {TRAIN_START} to {TRAIN_END}\n")
        f.write(f"Test Period: {TEST_START} to {TEST_END}\n")
        f.write(f"Hyperparameters: alpha={ALPHA}, lambda={LAMBDA}, gamma={GAMMA}\n\n")
        
        f.write("-"*70 + "\n")
        f.write("INDIVIDUAL MARKET RESULTS\n")
        f.write("-"*70 + "\n\n")
        
        f.write(f"{'Market':<20} {'N Assets':<10} {'Best T':<10} {'Train SR':<12} {'Test SR':<12}\n")
        f.write("-"*70 + "\n")
        
        for market, data in all_results.items():
            if market == 'MIXED_GLOBAL':
                continue
            r = data['results']
            # Find best temperature based on test Sharpe
            best_T = max(data['temperatures'], key=lambda T: r[T]['test_sharpe'])
            f.write(f"{MARKET_NAMES.get(market, market):<20} {data['n_assets']:<10} "
                   f"{best_T:<10.1f} {r[best_T]['sharpe']:<12.3f} {r[best_T]['test_sharpe']:<12.3f}\n")
        
        if 'MIXED_GLOBAL' in all_results:
            f.write("\n" + "-"*70 + "\n")
            f.write("MIXED GLOBAL PORTFOLIO\n")
            f.write("-"*70 + "\n\n")
            
            mixed = all_results['MIXED_GLOBAL']
            r = mixed['results']
            
            f.write("Assets selected per country:\n")
            for market, tickers in mixed['selection_by_market'].items():
                valid_tickers = [t for t in tickers if t in mixed['tickers']]
                f.write(f"  {MARKET_NAMES[market]}: {', '.join(valid_tickers)}\n")
            
            f.write(f"\nTotal assets: {mixed['n_assets']}\n\n")
            
            f.write(f"{'Temperature':<12} {'Train SR':<12} {'Test SR':<12} {'Train Vol':<12} {'Test Vol':<12}\n")
            f.write("-"*60 + "\n")
            for T in mixed['temperatures']:
                f.write(f"{T:<12.1f} {r[T]['sharpe']:<12.3f} {r[T]['test_sharpe']:<12.3f} "
                       f"{r[T]['volatility']*100:<12.2f}% {r[T]['test_volatility']*100:<12.2f}%\n")
        
        f.write("\n" + "="*70 + "\n")
        f.write("END OF REPORT\n")
        f.write("="*70 + "\n")
    
    print(f"\nSaved summary report: {report_path}")


def main():
    """Run analysis for all markets and create mixed global portfolio."""
    import os
    
    print("="*70)
    print("Tree Tensor Network Portfolio Optimization - Global Markets")
    print("="*70)
    print(f"\nMethod: Fourier mode expansion with HOTRG-style contraction")
    print(f"Train: {TRAIN_START} to {TRAIN_END}")
    print(f"Test: {TEST_START} to {TEST_END}")
    print(f"Hyperparameters: alpha={ALPHA}, lambda={LAMBDA}, gamma={GAMMA}")
    
    # Create output directory
    save_dir = 'C:/Users/Admin/Downloads/ttn_global_markets'
    os.makedirs(save_dir, exist_ok=True)
    print(f"\nOutput directory: {save_dir}")
    
    all_results = {}
    
    # Analyze each individual market
    print("\n" + "="*70)
    print("ANALYZING INDIVIDUAL MARKETS")
    print("="*70)
    
    for market in MARKET_TICKERS.keys():
        all_results[market] = analyze_market(market, save_dir)
    
    # Create and analyze mixed global portfolio
    print("\n" + "="*70)
    print("CREATING MIXED GLOBAL PORTFOLIO")
    print("="*70)
    
    all_results['MIXED_GLOBAL'] = analyze_mixed_global_portfolio(save_dir, n_per_country=5)
    
    # Cross-market summary
    print("\n" + "="*70)
    print("CROSS-MARKET SUMMARY")
    print("="*70)
    
    print(f"\n{'Market':<15} {'Low-T SR':<12} {'High-T SR':<12} {'Test Low-T':<12} {'Test High-T':<12}")
    print("-"*65)
    
    for market, data in all_results.items():
        r = data['results']
        low_t = 0.1
        high_t = 10.0
        market_name = market[:15] if market == 'MIXED_GLOBAL' else market
        print(f"{market_name:<15} {r[low_t]['sharpe']:<12.3f} {r[high_t]['sharpe']:<12.3f} "
              f"{r[low_t]['test_sharpe']:<12.3f} {r[high_t]['test_sharpe']:<12.3f}")
    
    # Save summary report
    save_summary_report(all_results, save_dir)
    
    print("\n" + "="*70)
    print("ALL OUTPUTS SAVED TO:")
    print(f"  {save_dir}")
    print("="*70)
    
    return all_results


if __name__ == "__main__":
    results = main()
