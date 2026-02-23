"""
PINN-Enhanced Tensor Network Portfolio Optimization - Temperature Sweep
=======================================================================

Modified from the base PINN-TTN code with the following changes:
  1. Full-constituent index universes for each global market
  2. Fixed temperature sweep with step size 0.5 (no adaptive temp training)
  3. Markowitz frontier overlays and benchmark portfolios
  4. Actual index vs optimized portfolio out-of-sample comparison
  5. Additional global combined-index portfolio analysis

Markets: S&P 500, FTSE 100, DAX 40, Nikkei 225, Hang Seng, Nifty 50, CAC 40, ASX 50
Train: Jan 2022 - Jan 2025 | Test: Jan 2025 - Jan 2026
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import pandas as pd
from scipy.special import iv as bessel_i
from scipy.cluster.hierarchy import linkage, to_tree
from scipy.spatial.distance import squareform
from scipy.optimize import minimize
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend — must be set before pyplot import
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.colors import LinearSegmentedColormap
import os
import re
from io import StringIO
import warnings
warnings.filterwarnings('ignore')

# ── Dark theme setup ──────────────────────────────────────────────────────────
plt.style.use('dark_background')
matplotlib.rcParams.update({
    'figure.facecolor': '#0d1117',
    'axes.facecolor': '#161b22',
    'axes.edgecolor': '#30363d',
    'axes.labelcolor': '#c9d1d9',
    'text.color': '#c9d1d9',
    'xtick.color': '#8b949e',
    'ytick.color': '#8b949e',
    'grid.color': '#21262d',
    'grid.alpha': 0.6,
    'legend.facecolor': '#161b22',
    'legend.edgecolor': '#30363d',
    'figure.dpi': 150,
    'savefig.facecolor': '#0d1117',
    'savefig.edgecolor': '#0d1117',
    'font.size': 11,
})

# Elegant colour palettes
ACCENT_COLORS = ['#58a6ff', '#f0883e', '#3fb950', '#bc8cff',
                 '#f778ba', '#79c0ff', '#ffa657', '#7ee787']
CMAP_MATRIX = LinearSegmentedColormap.from_list(
    'custom_rdbu', ['#0d47a1', '#1565c0', '#1e88e5', '#42a5f5',
                     '#90caf9', '#e3f2fd', '#ffffff',
                     '#ffebee', '#ef9a9a', '#ef5350',
                     '#e53935', '#c62828', '#b71c1c'], N=256)

# Device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# =============================================================================
# HYPERPARAMETERS
# =============================================================================
ALPHA = 0.5       # Coupling decay
LAMBDA = 5.0      # Return-seeking strength
GAMMA = 0.1       # Entropy regularization
PHI = 0.0         # Reference direction

TRAIN_START = '2022-01-01'
TRAIN_END = '2025-01-01'
TEST_START = '2025-01-01'
TEST_END = '2026-01-01'

# Temperature sweep with fixed increment 0.5 in [0.5, 10.0]
TEMP_MIN = 0.5
TEMP_MAX = 10.0
TEMP_STEP = 0.5
TEMPERATURES = list(np.round(np.arange(TEMP_MIN, TEMP_MAX + 1e-9, TEMP_STEP), 4))
print(f"Temperature sweep: {TEMPERATURES}")

# =============================================================================
# PINN CONFIGURATION — adaptive temperature DISABLED
# =============================================================================
PINN_CONFIG = {
    # Phase 1
    'phase1_external_field': True,
    'phase1_adaptive_temp': False,       # << DISABLED — using fixed sweep
    # Phase 2
    'phase2_neural_coupling': True,
    # Phase 3
    'phase3_spectral_cleaner': True,
    'phase3_free_energy': True,
    # Training
    'n_epochs_external_field': 200,
    'n_epochs_coupling': 150,
    'n_epochs_spectral': 200,
    'n_epochs_free_energy': 300,
    'learning_rate': 1e-3,
}

# =============================================================================
# MARKET CONFIG
# =============================================================================
MARKET_TICKERS_FALLBACK = {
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
    'NIFTY50': [
        'RELIANCE.NS', 'TCS.NS', 'HDFCBANK.NS', 'INFY.NS', 'ICICIBANK.NS',
        'HINDUNILVR.NS', 'SBIN.NS', 'BHARTIARTL.NS', 'ITC.NS', 'KOTAKBANK.NS',
        'LT.NS', 'HCLTECH.NS', 'AXISBANK.NS', 'ASIANPAINT.NS', 'MARUTI.NS',
        'SUNPHARMA.NS', 'TITAN.NS', 'BAJFINANCE.NS', 'ULTRACEMCO.NS', 'WIPRO.NS',
        'NESTLEIND.NS', 'ONGC.NS', 'NTPC.NS', 'POWERGRID.NS', 'M&M.NS',
        'TATAMOTORS.NS', 'ADANIENT.NS', 'JSWSTEEL.NS', 'TATASTEEL.NS', 'TECHM.NS'
    ],
    'CAC40': [
        'MC.PA', 'OR.PA', 'TTE.PA', 'SAN.PA', 'AIR.PA', 'SU.PA', 'AI.PA', 'BNP.PA', 'DG.PA', 'CS.PA',
        'SAF.PA', 'RI.PA', 'DSY.PA', 'EL.PA', 'KER.PA', 'STMPA.PA', 'HO.PA', 'CAP.PA', 'SGO.PA', 'VIV.PA',
        'BN.PA', 'EN.PA', 'GLE.PA', 'ORA.PA', 'ACA.PA', 'LR.PA', 'ML.PA', 'PUB.PA', 'RNO.PA', 'VIE.PA'
    ],
    'ASX50': [
        'BHP.AX', 'CBA.AX', 'CSL.AX', 'NAB.AX', 'WBC.AX', 'ANZ.AX', 'WES.AX', 'MQG.AX', 'FMG.AX', 'WOW.AX',
        'TLS.AX', 'RIO.AX', 'WDS.AX', 'NCM.AX', 'ALL.AX', 'GMG.AX', 'TCL.AX', 'STO.AX', 'COL.AX', 'REA.AX',
        'QBE.AX', 'SHL.AX', 'AMC.AX', 'ORG.AX', 'IAG.AX', 'RMD.AX', 'JHX.AX', 'SUN.AX', 'SCG.AX', 'MIN.AX'
    ]
}

# This dictionary is resolved dynamically to full constituents at runtime.
MARKET_TICKERS = {k: v.copy() for k, v in MARKET_TICKERS_FALLBACK.items()}

MARKET_NAMES = {
    'SP500': 'S&P 500 (USA)', 'FTSE100': 'FTSE 100 (UK)',
    'DAX40': 'DAX 40 (Germany)', 'NIKKEI225': 'Nikkei 225 (Japan)',
    'HANGSENG': 'Hang Seng (Hong Kong)', 'NIFTY50': 'Nifty 50 (India)',
    'CAC40': 'CAC 40 (France)', 'ASX50': 'ASX 50 (Australia)',
    'GLOBAL_COMBINED': 'Global Combined Index Portfolio'
}

BASE_MARKETS = ['SP500', 'FTSE100', 'DAX40', 'NIKKEI225', 'HANGSENG', 'NIFTY50', 'CAC40', 'ASX50']

INDEX_BENCHMARK_TICKERS = {
    'SP500': '^GSPC',
    'FTSE100': '^FTSE',
    'DAX40': '^GDAXI',
    'NIKKEI225': '^N225',
    'HANGSENG': '^HSI',
    'NIFTY50': '^NSEI',
    'CAC40': '^FCHI',
    'ASX50': '^AXJO',
}

CONSTITUENT_WIKI_SOURCES = {
    'SP500': {
        'url': 'https://en.wikipedia.org/wiki/List_of_S%26P_500_companies',
        'columns': ['Symbol'],
    },
    'FTSE100': {
        'url': 'https://en.wikipedia.org/wiki/FTSE_100_Index',
        'columns': ['EPIC', 'Ticker', 'Symbol'],
    },
    'DAX40': {
        'url': 'https://en.wikipedia.org/wiki/DAX',
        'columns': ['Ticker symbol', 'Ticker', 'Symbol'],
    },
    'NIKKEI225': {
        'url': 'https://en.wikipedia.org/wiki/Nikkei_225',
        'columns': ['Ticker code', 'Code', 'Ticker', 'Symbol'],
    },
    'HANGSENG': {
        'url': 'https://en.wikipedia.org/wiki/Hang_Seng_Index',
        'columns': ['Code', 'Ticker', 'Stock code'],
    },
    'NIFTY50': {
        'url': 'https://en.wikipedia.org/wiki/NIFTY_50',
        'columns': ['Symbol', 'Ticker'],
    },
    'CAC40': {
        'url': 'https://en.wikipedia.org/wiki/CAC_40',
        'columns': ['Ticker', 'Ticker symbol', 'Symbol'],
    },
    'ASX50': {
        'url': 'https://en.wikipedia.org/wiki/S%26P/ASX_50',
        'columns': ['Code', 'ASX code', 'Ticker', 'Symbol'],
    },
}


# #############################################################################
#  PART 1 — PINN NEURAL MODULES
# #############################################################################

class PINNExternalField(nn.Module):
    """Learn h_i = f_theta(features_i) subject to physics constraints."""
    def __init__(self, input_dim: int = 7, hidden_dim: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim), nn.Tanh(),
            nn.Linear(hidden_dim, 1), nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class NeuralCouplingFunction(nn.Module):
    """Learn J_ij = g_theta(d_H), positive & monotonically decreasing."""
    def __init__(self, hidden_dim: int = 16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, hidden_dim), nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim), nn.Tanh(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, d_H: torch.Tensor) -> torch.Tensor:
        return F.softplus(self.net(d_H)).squeeze(-1)

    def monotonicity_penalty(self, d_samples: torch.Tensor) -> torch.Tensor:
        d = d_samples.clone().detach().requires_grad_(True)
        J = self.forward(d)
        grad = torch.autograd.grad(J.sum(), d, create_graph=True, retain_graph=True)[0]
        return F.relu(grad).mean()


class NeuralSpectralCleaner(nn.Module):
    """Learned spectral denoising: lambda_tilde = f_theta(lambda, q)."""
    def __init__(self, hidden_dim: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, hidden_dim), nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim), nn.Tanh(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, eigenvalues: torch.Tensor, q: float) -> torch.Tensor:
        q_t = torch.full_like(eigenvalues, q)
        x = torch.stack([eigenvalues, q_t], dim=-1)
        return F.softplus(self.net(x)).squeeze(-1)


class NeuralFreeEnergy(nn.Module):
    """Neural surrogate F_theta(summary_stats, T)."""
    def __init__(self, input_dim: int = 9, hidden_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim), nn.Tanh(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


# #############################################################################
#  PART 2 — FEATURE EXTRACTION
# #############################################################################

def extract_asset_features(returns: np.ndarray) -> np.ndarray:
    T, N = returns.shape
    features = np.zeros((N, 7))
    for i in range(N):
        r = returns[:, i]
        m, s = np.mean(r), np.std(r) + 1e-10
        z = (r - m) / s
        features[i, 0] = m * 252
        features[i, 1] = s * np.sqrt(252)
        features[i, 2] = np.mean(z ** 3)
        features[i, 3] = np.mean(z ** 4) - 3
        features[i, 4] = np.sum(r[-min(60, T):])
        features[i, 5] = np.sum(r[-min(20, T):])
        cumret = np.cumsum(r)
        features[i, 6] = np.min(cumret - np.maximum.accumulate(cumret))
    for j in range(7):
        fj = features[:, j]
        features[:, j] = (fj - fj.mean()) / (fj.std() + 1e-10)
    return features


# #############################################################################
#  PART 3 — PINN TRAINING FUNCTIONS (adaptive temperature removed)
# #############################################################################

def train_pinn_external_field(
    returns_df: pd.DataFrame, n_epochs: int = 200, lr: float = 1e-3,
    lookback: int = 120, horizon: int = 20
) -> Optional[PINNExternalField]:
    returns = returns_df.values
    T_total, N = returns.shape
    all_features, all_targets = [], []
    for t in range(lookback, T_total - horizon, 5):
        window = returns[t - lookback:t]
        forward = returns[t:t + horizon]
        feat = extract_asset_features(window)
        fwd_ret = forward.mean(axis=0) * 252
        target = (fwd_ret - fwd_ret.min()) / (fwd_ret.max() - fwd_ret.min() + 1e-10)
        all_features.append(feat)
        all_targets.append(target)
    if len(all_features) < 5:
        print("    [PINN] Not enough windows for external-field training.")
        return None
    features_t = torch.tensor(np.array(all_features), dtype=torch.float32, device=device)
    targets_t = torch.tensor(np.array(all_targets), dtype=torch.float32, device=device)
    n_windows = features_t.shape[0]
    model = PINNExternalField(input_dim=7).to(device)
    opt = optim.Adam(model.parameters(), lr=lr)
    for epoch in range(n_epochs):
        perm = torch.randperm(n_windows)
        epoch_loss = 0.0
        for i in range(0, n_windows, 16):
            batch_f = features_t[perm[i:i + 16]]
            batch_t = targets_t[perm[i:i + 16]]
            B = batch_f.shape[0]
            pred = model(batch_f.reshape(-1, 7)).reshape(B, N)
            pred_loss = F.mse_loss(pred, batch_t)
            smooth_loss = torch.mean((pred[1:] - pred[:-1]) ** 2) if B > 1 else torch.tensor(0.0, device=device)
            reg_loss = torch.mean(pred ** 2)
            budget_loss = (pred.mean() - 0.5) ** 2
            loss = pred_loss + 0.1 * smooth_loss + 0.01 * reg_loss + 0.005 * budget_loss
            opt.zero_grad(); loss.backward(); opt.step()
            epoch_loss += loss.item()
    print(f"    [PINN] External field trained ({n_epochs} epochs, "
          f"final loss {epoch_loss / max(1, n_windows // 16):.6f})")
    return model


def train_neural_coupling(
    n_assets: int, poincare_positions: Dict, n_epochs: int = 150, lr: float = 1e-3,
    max_pairs: int = 50000
) -> Optional[NeuralCouplingFunction]:
    d_list, J_list = [], []
    for i in range(n_assets):
        for j in range(i + 1, n_assets):
            if i in poincare_positions and j in poincare_positions:
                z1, z2 = poincare_positions[i], poincare_positions[j]
                num = abs(z1 - z2) ** 2
                denom = (1 - abs(z1) ** 2) * (1 - abs(z2) ** 2)
                d = np.arccosh(max(1.0, 1.0 + 2.0 * num / (denom + 1e-10)))
                d_list.append(d)
                J_list.append(np.exp(-ALPHA * d))
    if len(d_list) < 10:
        return None
    if len(d_list) > max_pairs:
        idx = np.random.choice(len(d_list), size=max_pairs, replace=False)
        d_list = [d_list[i] for i in idx]
        J_list = [J_list[i] for i in idx]
    d_t = torch.tensor(d_list, dtype=torch.float32, device=device).unsqueeze(-1)
    J_t = torch.tensor(J_list, dtype=torch.float32, device=device)
    model = NeuralCouplingFunction().to(device)
    opt = optim.Adam(model.parameters(), lr=lr)
    for epoch in range(n_epochs):
        J_pred = model(d_t)
        fit_loss = F.mse_loss(J_pred, J_t)
        mono_loss = model.monotonicity_penalty(d_t)
        smooth_loss = torch.mean(torch.diff(J_pred.sort()[0]) ** 2)
        loss = fit_loss + 0.1 * mono_loss + 0.01 * smooth_loss
        opt.zero_grad(); loss.backward(); opt.step()
    print(f"    [PINN] Neural coupling trained ({n_epochs} epochs, "
          f"fit_loss {fit_loss.item():.6f})")
    return model


def train_spectral_cleaner(N: int, T_samples: int, n_epochs: int = 200,
                           lr: float = 1e-3) -> NeuralSpectralCleaner:
    q = N / T_samples
    model = NeuralSpectralCleaner().to(device)
    opt = optim.Adam(model.parameters(), lr=lr)
    for epoch in range(n_epochs):
        n_blocks = min(5, N // 3)
        block_size = N // max(n_blocks, 1)
        true_corr = np.eye(N) * 0.4 + 0.1
        for b in range(n_blocks):
            s, e = b * block_size, min((b + 1) * block_size, N)
            for ii in range(s, e):
                for jj in range(s, e):
                    if ii != jj:
                        true_corr[ii, jj] = 0.5 + 0.3 * np.random.rand()
        eig_v, eig_vec = np.linalg.eigh(true_corr)
        eig_v = np.maximum(eig_v, 0.01)
        true_corr = eig_vec @ np.diag(eig_v) @ eig_vec.T
        d_diag = np.sqrt(np.diag(true_corr))
        true_corr = true_corr / np.outer(d_diag, d_diag)
        true_eigs = np.sort(np.linalg.eigvalsh(true_corr))
        L = np.linalg.cholesky(true_corr + 1e-6 * np.eye(N))
        data = np.random.randn(T_samples, N) @ L.T
        sample_corr = np.corrcoef(data.T)
        sample_eigs = np.sort(np.linalg.eigvalsh(sample_corr))
        sample_t = torch.tensor(sample_eigs, dtype=torch.float32, device=device)
        true_t = torch.tensor(true_eigs, dtype=torch.float32, device=device)
        cleaned = model(sample_t, q)
        recon_loss = F.mse_loss(cleaned, true_t)
        trace_loss = (cleaned.sum() - N) ** 2
        signal_loss = F.mse_loss(cleaned[-3:], true_t[-3:])
        loss = recon_loss + 0.1 * trace_loss + 0.5 * signal_loss
        opt.zero_grad(); loss.backward(); opt.step()
    print(f"    [PINN] Spectral cleaner trained ({n_epochs} epochs, "
          f"loss {loss.item():.6f})")
    return model


def train_neural_free_energy(
    mean_returns: np.ndarray, cov_matrix: np.ndarray,
    temperatures: List[float], tn_free_energies: Dict[float, float],
    n_epochs: int = 300, lr: float = 1e-3
) -> Optional[NeuralFreeEnergy]:
    eigenvalues = np.linalg.eigvalsh(cov_matrix)
    summary = np.array([
        eigenvalues.mean(), eigenvalues.std(), eigenvalues.max(),
        np.trace(cov_matrix),
        mean_returns.mean(), mean_returns.std(),
        mean_returns.max(), mean_returns.min()
    ])
    inputs, targets = [], []
    for _ in range(50):
        noisy = summary + 0.02 * np.random.randn(8) * (np.abs(summary) + 1e-8)
        for T in temperatures:
            if T in tn_free_energies:
                inputs.append(np.concatenate([noisy, [T]]))
                targets.append(tn_free_energies[T] + 0.01 * np.random.randn())
    if len(inputs) < 10:
        return None
    inp_t = torch.tensor(np.array(inputs), dtype=torch.float32, device=device)
    tgt_t = torch.tensor(np.array(targets), dtype=torch.float32, device=device)
    model = NeuralFreeEnergy(input_dim=9).to(device)
    opt = optim.Adam(model.parameters(), lr=lr)
    for epoch in range(n_epochs):
        pred = model(inp_t)
        recon_loss = F.mse_loss(pred, tgt_t)
        T_col = inp_t[:, -1].clone().requires_grad_(True)
        inp_grad = torch.cat([inp_t[:, :-1], T_col.unsqueeze(-1)], dim=-1)
        F_grad = model(inp_grad)
        dF_dT = torch.autograd.grad(F_grad.sum(), T_col, create_graph=True)[0]
        thermo_loss = F.relu(dF_dT).mean()
        loss = recon_loss + 0.1 * thermo_loss
        opt.zero_grad(); loss.backward(); opt.step()
    print(f"    [PINN] Free energy surrogate trained ({n_epochs} epochs, "
          f"loss {loss.item():.6f})")
    return model


# #############################################################################
#  PART 4 — TENSOR NETWORK CLASSES
# #############################################################################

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
    def __init__(self, n_max: int = 8, beta: float = 1.0,
                 pinn_coupling: Optional[NeuralCouplingFunction] = None):
        self.n_max = n_max
        self.D = 2 * n_max + 1
        self.beta = beta
        self.nodes: Dict[int, TreeNode] = {}
        self.root_id: Optional[int] = None
        self.n_leaves: int = 0
        self.modes = torch.arange(-n_max, n_max + 1, device=device)
        self._bessel_cache: Dict = {}
        self.poincare_positions: Dict = {}
        self.pinn_coupling = pinn_coupling

    def _bessel_coeffs(self, beta_J: float) -> torch.Tensor:
        key = round(beta_J, 6)
        if key not in self._bessel_cache:
            n_vals = np.arange(0, self.n_max + 1)
            I_pos = bessel_i(n_vals, beta_J)
            I_full = np.zeros(self.D)
            I_full[self.n_max:] = I_pos
            I_full[:self.n_max] = I_pos[self.n_max:0:-1]
            self._bessel_cache[key] = torch.tensor(I_full, dtype=torch.float64, device=device)
        return self._bessel_cache[key]

    def build_from_data(self, corr_matrix: np.ndarray, returns: np.ndarray,
                        pinn_external_field: Optional[PINNExternalField] = None,
                        asset_features: Optional[np.ndarray] = None):
        n_assets = len(returns)
        self.n_leaves = n_assets
        if pinn_external_field is not None and asset_features is not None:
            with torch.no_grad():
                feat_t = torch.tensor(asset_features, dtype=torch.float32, device=device)
                returns_norm = pinn_external_field(feat_t).cpu().numpy()
        else:
            returns_norm = (returns - returns.min()) / (returns.max() - returns.min() + 1e-10)
        dist = np.sqrt(np.clip((1 - corr_matrix) / 2, 0, 1))
        dist = (dist + dist.T) / 2
        np.fill_diagonal(dist, 0)
        linkage_matrix = linkage(squareform(dist), method='ward')
        self._embed_poincare(linkage_matrix, n_assets, corr_matrix)
        for i in range(n_assets):
            self.nodes[i] = TreeNode(id=i, is_leaf=True, external_field=returns_norm[i])
        for k, (left, right, d, count) in enumerate(linkage_matrix):
            left, right = int(left), int(right)
            node_id = n_assets + k
            self.nodes[node_id] = TreeNode(id=node_id, children_ids=[left, right], is_leaf=False)
            self.nodes[left].parent_id = node_id
            self.nodes[right].parent_id = node_id
            if left < n_assets and right < n_assets:
                z1, z2 = self.poincare_positions[left], self.poincare_positions[right]
                d_hyp = self._hyperbolic_distance(z1, z2)
                if self.pinn_coupling is not None:
                    with torch.no_grad():
                        d_t = torch.tensor([[d_hyp]], dtype=torch.float32, device=device)
                        coupling = self.pinn_coupling(d_t).item()
                else:
                    coupling = np.exp(-ALPHA * d_hyp)
            else:
                coupling = 0.5
            self.nodes[left].coupling_to_parent = coupling
            self.nodes[right].coupling_to_parent = coupling
        self.root_id = n_assets + len(linkage_matrix) - 1
        self._compute_depths()

    def _embed_poincare(self, linkage_matrix, n_assets, corr_matrix):
        tree_root = to_tree(linkage_matrix)
        def embed_node(node, center, radius, a_start, a_end):
            if node.is_leaf():
                angle = (a_start + a_end) / 2
                r = radius * 0.8
                self.poincare_positions[node.id] = complex(r * np.cos(angle), r * np.sin(angle))
            else:
                lc = node.left.get_count() if hasattr(node.left, 'get_count') else 1
                rc = node.right.get_count() if hasattr(node.right, 'get_count') else 1
                ls = (a_end - a_start) * lc / (lc + rc)
                nr = min(0.95, radius + 0.1)
                embed_node(node.left, center, nr, a_start, a_start + ls)
                embed_node(node.right, center, nr, a_start + ls, a_end)
        embed_node(tree_root, 0, 0.3, 0, 2 * np.pi)

    @staticmethod
    def _hyperbolic_distance(z1, z2):
        num = abs(z1 - z2) ** 2
        denom = (1 - abs(z1) ** 2) * (1 - abs(z2) ** 2)
        return np.arccosh(max(1.0, 1.0 + 2.0 * num / (denom + 1e-10)))

    def _compute_depths(self):
        def _set(nid, d):
            self.nodes[nid].depth = d
            for cid in self.nodes[nid].children_ids:
                _set(cid, d + 1)
        _set(self.root_id, 0)
        self.max_depth = max(n.depth for n in self.nodes.values())

    def initialize_tensors(self):
        for nid, node in self.nodes.items():
            if node.is_leaf:
                bond = self._bessel_coeffs(self.beta * node.coupling_to_parent)
                fld = self._bessel_coeffs(self.beta * node.external_field)
                node.tensor = bond * fld
            elif nid == self.root_id:
                lid, rid = node.children_ids
                bl = self._bessel_coeffs(self.beta * self.nodes[lid].coupling_to_parent)
                br = self._bessel_coeffs(self.beta * self.nodes[rid].coupling_to_parent)
                T = torch.zeros((self.D, self.D), dtype=torch.float64, device=device)
                for i, nl in enumerate(range(-self.n_max, self.n_max + 1)):
                    nr_val = -nl
                    if -self.n_max <= nr_val <= self.n_max:
                        T[i, nr_val + self.n_max] = bl[i] * br[nr_val + self.n_max]
                node.tensor = T
            else:
                Jp = node.coupling_to_parent
                lid, rid = node.children_ids
                bp = self._bessel_coeffs(self.beta * Jp)
                bl = self._bessel_coeffs(self.beta * self.nodes[lid].coupling_to_parent)
                br = self._bessel_coeffs(self.beta * self.nodes[rid].coupling_to_parent)
                T = torch.zeros((self.D, self.D, self.D), dtype=torch.float64, device=device)
                for i, np_ in enumerate(range(-self.n_max, self.n_max + 1)):
                    for j, nl in enumerate(range(-self.n_max, self.n_max + 1)):
                        nr_val = -np_ - nl
                        if -self.n_max <= nr_val <= self.n_max:
                            T[i, j, nr_val + self.n_max] = bp[i] * bl[j] * br[nr_val + self.n_max]
                node.tensor = T


# #############################################################################
#  PART 5 — TN CONTRACTOR
# #############################################################################

class TNContractor:
    def __init__(self, network: TensorNetworkXY):
        self.net = network
        self.contracted: Dict = {}
        self.env: Dict = {}

    def contract(self) -> float:
        for depth in range(self.net.max_depth, -1, -1):
            for node in self.net.nodes.values():
                if node.depth == depth:
                    self._contract_node(node.id)
        root = self.contracted[self.net.root_id]
        Z = root.sum()
        return torch.log(Z + 1e-300).item()

    def _contract_node(self, nid):
        node = self.net.nodes[nid]
        if node.is_leaf:
            self.contracted[nid] = node.tensor.clone()
            return
        children = [self.contracted[cid] for cid in node.children_ids]
        if nid == self.net.root_id:
            T = node.tensor; left, right = children
            lp, rp = self._pad(left, T.shape[0]), self._pad(right, T.shape[0])
            self.contracted[nid] = torch.einsum('ij,i,j->', T, lp, rp).unsqueeze(0)
        else:
            T = node.tensor; left, right = children
            lp, rp = self._pad(left, T.shape[1]), self._pad(right, T.shape[1])
            self.contracted[nid] = torch.einsum('plr,l,r->p', T, lp, rp)

    @staticmethod
    def _pad(tensor, target):
        if tensor.shape[0] == target:
            return tensor
        elif tensor.shape[0] < target:
            p = target - tensor.shape[0]
            return torch.nn.functional.pad(tensor, (p // 2, p - p // 2))
        else:
            s = (tensor.shape[0] - target) // 2
            return tensor[s:s + target]

    def compute_environment(self):
        self.env[self.net.root_id] = torch.ones(1, dtype=torch.float64, device=device)
        for depth in range(self.net.max_depth + 1):
            for node in self.net.nodes.values():
                if node.depth == depth and not node.is_leaf:
                    self._push_env(node.id)

    def _push_env(self, nid):
        node = self.net.nodes[nid]
        env_p = self.env.get(nid, torch.ones(1, dtype=torch.float64, device=device))
        T = node.tensor
        for i, cid in enumerate(node.children_ids):
            sid = node.children_ids[1 - i]
            sib = self.contracted.get(sid, torch.ones(self.net.D, dtype=torch.float64, device=device))
            if nid == self.net.root_id:
                Ds = min(sib.shape[0], T.shape[1])
                env = (torch.einsum('lr,r->l', T[:, :Ds], sib[:Ds]) if i == 0
                       else torch.einsum('lr,l->r', T[:Ds, :], sib[:Ds]))
            else:
                De = min(env_p.shape[0], T.shape[0])
                Ds = sib.shape[0]
                if i == 0:
                    Dr = min(Ds, T.shape[2])
                    env = torch.einsum('plr,p,r->l', T[:De, :, :Dr], env_p[:De], sib[:Dr])
                else:
                    Dl = min(Ds, T.shape[1])
                    env = torch.einsum('plr,p,l->r', T[:De, :Dl, :], env_p[:De], sib[:Dl])
            self.env[cid] = env

    def get_marginals(self) -> Dict[int, torch.Tensor]:
        marginals = {}
        for nid, node in self.net.nodes.items():
            if node.is_leaf:
                T = self.contracted.get(nid, node.tensor)
                env = self.env.get(nid, torch.ones_like(T))
                D = min(T.shape[0], env.shape[0])
                m = T[:D] * env[:D]
                marginals[nid] = m / (m.sum() + 1e-10)
        return marginals


# #############################################################################
#  PART 6 — RMT CLEANING
# #############################################################################

def rmt_clean_correlation(corr: np.ndarray, T_samples: int) -> Tuple[np.ndarray, dict]:
    """Marcenko-Pastur eigenvalue clipping.  Returns cleaned matrix + diagnostics."""
    N = corr.shape[0]
    q = N / T_samples
    lam_m = (1 - np.sqrt(q)) ** 2
    lam_p = (1 + np.sqrt(q)) ** 2
    eigs, vecs = np.linalg.eigh(corr)
    eigs_orig = eigs.copy()
    mask = (eigs >= lam_m) & (eigs <= lam_p)
    if mask.any():
        eigs[mask] = eigs[mask].mean()
    eigs = np.maximum(eigs, 1e-10)
    C = vecs @ np.diag(eigs) @ vecs.T
    C = (C + C.T) / 2
    d = np.sqrt(np.diag(C))
    C = C / np.outer(d, d)
    C = np.clip(C, -1, 1)
    np.fill_diagonal(C, 1.0)
    diag = {
        'q': q, 'lam_m': lam_m, 'lam_p': lam_p,
        'eigs_before': eigs_orig, 'eigs_after': eigs,
        'n_clipped': int(mask.sum())
    }
    return C, diag


def neural_spectral_clean(corr: np.ndarray, T_samples: int,
                          model: NeuralSpectralCleaner) -> np.ndarray:
    N = corr.shape[0]
    q = N / T_samples
    eigs, vecs = np.linalg.eigh(corr)
    with torch.no_grad():
        eig_t = torch.tensor(eigs, dtype=torch.float32, device=device)
        cleaned = model(eig_t, q).cpu().numpy()
    cleaned = np.maximum(cleaned, 1e-10)
    C = vecs @ np.diag(cleaned) @ vecs.T
    C = (C + C.T) / 2
    d = np.sqrt(np.diag(C))
    C = C / np.outer(d, d)
    C = np.clip(C, -1, 1)
    np.fill_diagonal(C, 1.0)
    return C


# #############################################################################
#  PART 7 — PORTFOLIO OPTIMISER
# #############################################################################

class PINNPortfolioOptimizer:
    def __init__(self, n_max: int = 8, pinn_models: Optional[Dict] = None):
        self.n_max = n_max
        self.pinn_models = pinn_models or {}

    def optimize(self, returns: np.ndarray, cov: np.ndarray,
                 temperatures: List[float],
                 T_samples: Optional[int] = None,
                 asset_features: Optional[np.ndarray] = None) -> Dict:
        n_assets = len(returns)
        std = np.sqrt(np.diag(cov))
        corr = cov / np.outer(std, std)
        corr = (corr + corr.T) / 2
        corr = np.clip(corr, -1, 1)
        np.fill_diagonal(corr, 1.0)

        # Store original covariance/corr for plotting
        corr_original = corr.copy()
        cov_original = cov.copy()

        rmt_diag = None
        if 'spectral_cleaner' in self.pinn_models and T_samples is not None:
            corr = neural_spectral_clean(corr, T_samples, self.pinn_models['spectral_cleaner'])
            print(f"    Neural spectral cleaning applied")
        elif T_samples is not None and T_samples > n_assets:
            corr, rmt_diag = rmt_clean_correlation(corr, T_samples)
            q = n_assets / T_samples
            print(f"    RMT cleaning applied (q={q:.3f})")

        pinn_field = self.pinn_models.get('external_field', None)
        pinn_coupling = self.pinn_models.get('coupling', None)

        results = {}
        for T in temperatures:
            beta = 1.0 / T
            net = TensorNetworkXY(n_max=self.n_max, beta=beta, pinn_coupling=pinn_coupling)
            net.build_from_data(corr, returns,
                                pinn_external_field=pinn_field,
                                asset_features=asset_features)
            net.initialize_tensors()
            contractor = TNContractor(net)
            log_Z = contractor.contract()
            contractor.compute_environment()
            marginals = contractor.get_marginals()
            weights = self._extract_weights(net, marginals, T)
            port_ret = np.dot(weights, returns)
            port_vol = np.sqrt(np.dot(weights.T, np.dot(cov, weights)))
            results[T] = {
                'weights': weights,
                'return': port_ret,
                'volatility': port_vol,
                'sharpe': port_ret / (port_vol + 1e-10),
                'free_energy': -log_Z / beta,
                'poincare_positions': net.poincare_positions.copy()
            }

        # Attach auxiliary data to results dict at a special key
        results['_aux'] = {
            'cov_original': cov_original,
            'corr_original': corr_original,
            'corr_cleaned': corr,
            'rmt_diag': rmt_diag,
        }
        return results

    @staticmethod
    def _extract_weights(net, marginals, T) -> np.ndarray:
        n_assets = net.n_leaves
        beta = 1.0 / T
        angles = np.zeros(n_assets)
        n_pts = 360
        theta = np.linspace(0, 2 * np.pi, n_pts)
        for i in range(n_assets):
            marg = marginals[i].cpu().numpy()
            nmax = (len(marg) - 1) // 2
            P = np.zeros(n_pts)
            for k, n in enumerate(range(-nmax, nmax + 1)):
                if k < len(marg):
                    P += marg[k] * np.cos(n * theta)
            P = np.maximum(P, 0); P /= P.sum() + 1e-10
            angles[i] = np.arctan2(np.sum(P * np.sin(theta)), np.sum(P * np.cos(theta)))
        rets_norm = np.array([net.nodes[i].external_field for i in range(n_assets)])
        h = np.cos(angles - PHI) + rets_norm
        logits = beta * h
        w = np.exp(logits - logits.max()); w /= w.sum()
        return w


# #############################################################################
#  PART 8 — DATA LOADING
# #############################################################################

def _normalize_col_name(name) -> str:
    return ''.join(ch for ch in str(name).lower() if ch.isalnum())


def _flatten_columns(df: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(df.columns, pd.MultiIndex):
        return df
    out = df.copy()
    out.columns = [
        ' '.join([str(x) for x in tup if str(x).lower() != 'nan']).strip()
        for tup in out.columns
    ]
    return out


def _dedupe_keep_order(items: List[str]) -> List[str]:
    seen = set()
    out = []
    for x in items:
        if x and x not in seen:
            out.append(x)
            seen.add(x)
    return out


def _format_ticker_for_market(raw_symbol: str, market: str) -> Optional[str]:
    s = str(raw_symbol).strip().upper()
    s = s.replace('\u00a0', '').replace(' ', '')
    s = re.sub(r'[^A-Z0-9.\-_/&]', '', s)
    if not s or s in {'N/A', 'NA', '-'}:
        return None

    if market == 'SP500':
        s = s.replace('.', '-')
        return s
    if market == 'FTSE100':
        if re.search(r'\.[A-Z]{1,4}$', s):
            return s.replace('/', '-')
        s = s.replace('.L', '').replace('.', '-').replace('/', '-')
        return f'{s}.L'
    if market == 'DAX40':
        if re.search(r'\.[A-Z]{1,4}$', s):
            return s.replace('/', '-')
        s = s.replace('.DE', '').replace('/', '-')
        return f'{s}.DE'
    if market == 'NIKKEI225':
        digits = re.findall(r'\d+', s)
        if not digits:
            return None
        return f'{int(digits[0]):04d}.T'
    if market == 'HANGSENG':
        digits = re.findall(r'\d+', s)
        if not digits:
            return None
        return f'{int(digits[0]):04d}.HK'
    if market == 'NIFTY50':
        if re.search(r'\.[A-Z]{1,4}$', s):
            return s.replace('/', '-')
        s = s.replace('.NS', '').replace('&', '%26')
        return f'{s}.NS'
    if market == 'CAC40':
        if re.search(r'\.[A-Z]{1,4}$', s):
            return s.replace('/', '-')
        s = s.replace('.PA', '').replace('/', '-')
        return f'{s}.PA'
    if market == 'ASX50':
        if re.search(r'\.[A-Z]{1,4}$', s):
            return s.replace('/', '-')
        s = s.replace('.AX', '').replace('/', '-')
        return f'{s}.AX'
    return s


def _extract_symbols_from_tables(tables: List[pd.DataFrame], candidate_columns: List[str]) -> List[str]:
    candidate_norm = {_normalize_col_name(c) for c in candidate_columns}
    for tbl in tables:
        t = _flatten_columns(tbl)
        col_map = {_normalize_col_name(c): c for c in t.columns}
        selected = None
        for c_norm in candidate_norm:
            if c_norm in col_map:
                selected = col_map[c_norm]
                break
        if selected is None:
            continue
        vals = [str(v).strip() for v in t[selected].dropna().tolist()]
        vals = [v for v in vals if v and v.lower() not in {'nan', 'none'}]
        if len(vals) >= 10:
            return vals
    return []


def _resolve_nikkei_from_blackrock() -> List[str]:
    """Fetch Nikkei 225 constituents from iShares Nikkei ETF holdings CSV endpoint."""
    try:
        import requests
        page_url = 'https://www.blackrock.com/jp/products/251897/ishares-nikkei-225-fund'
        headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}
        page = requests.get(page_url, headers=headers, timeout=20)
        page.raise_for_status()
        match = re.search(r'/jp/individual/ja/products/251897/[^"\']+\.ajax\?fileType=csv[^"\']*fileName=1329_holdings[^"\']*', page.text)
        if not match:
            return []
        csv_url = 'https://www.blackrock.com' + match.group(0)
        csv_resp = requests.get(csv_url, headers=headers, timeout=20)
        csv_resp.raise_for_status()
        csv_text = csv_resp.text
        idx = csv_text.find('Ticker')
        if idx < 0:
            return []
        df = pd.read_csv(StringIO(csv_text[idx:]))
        if 'Ticker' not in df.columns:
            return []
        tickers = []
        for raw in df['Ticker'].dropna().astype(str).tolist():
            sym = _format_ticker_for_market(raw, 'NIKKEI225')
            if sym:
                tickers.append(sym)
        tickers = _dedupe_keep_order(tickers)
        # Holdings can include non-equity lines; keep plausible equity range.
        tickers = [t for t in tickers if t.endswith('.T')]
        return tickers
    except Exception:
        return []


def resolve_market_constituents(market: str) -> List[str]:
    meta = CONSTITUENT_WIKI_SOURCES.get(market, {})
    fallback = MARKET_TICKERS_FALLBACK.get(market, []).copy()
    if not meta:
        return fallback

    try:
        if market == 'NIKKEI225':
            nky = _resolve_nikkei_from_blackrock()
            if len(nky) >= 150:
                return nky

        try:
            import requests
            headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}
            resp = requests.get(meta['url'], headers=headers, timeout=20)
            resp.raise_for_status()
            tables = pd.read_html(StringIO(resp.text))
        except Exception:
            tables = pd.read_html(meta['url'])
        raw_symbols = _extract_symbols_from_tables(tables, meta.get('columns', []))
        if not raw_symbols:
            return fallback
        tickers = [_format_ticker_for_market(sym, market) for sym in raw_symbols]
        tickers = [t for t in tickers if t]
        tickers = _dedupe_keep_order(tickers)
        if len(tickers) < max(10, len(fallback) // 2):
            return fallback
        return tickers
    except Exception:
        return fallback


def resolve_all_market_constituents():
    print("\nResolving index constituents (full-universe mode)...")
    for market in BASE_MARKETS:
        resolved = resolve_market_constituents(market)
        MARKET_TICKERS[market] = resolved
        print(f"  {market:<10} constituents resolved: {len(resolved)}")


def _extract_close_prices(raw_data, tickers: List[str]) -> pd.DataFrame:
    if raw_data is None or len(raw_data) == 0:
        return pd.DataFrame()

    if isinstance(raw_data, pd.Series):
        name = tickers[0] if tickers else (raw_data.name or 'Close')
        return raw_data.to_frame(name=name)

    data = raw_data.copy()
    if isinstance(data.columns, pd.MultiIndex):
        level0 = [str(x) for x in data.columns.get_level_values(0)]
        level1 = [str(x) for x in data.columns.get_level_values(1)]
        if 'Adj Close' in level0:
            close = data['Adj Close']
        elif 'Close' in level0:
            close = data['Close']
        elif 'Adj Close' in level1:
            close = data.xs('Adj Close', axis=1, level=1, drop_level=True)
        elif 'Close' in level1:
            close = data.xs('Close', axis=1, level=1, drop_level=True)
        else:
            close = data
        if isinstance(close, pd.Series):
            close = close.to_frame(name=tickers[0] if tickers else 'Close')
        return close

    if 'Adj Close' in data.columns:
        return data[['Adj Close']].rename(columns={'Adj Close': tickers[0] if tickers else 'Close'})
    if 'Close' in data.columns:
        return data[['Close']].rename(columns={'Close': tickers[0] if tickers else 'Close'})
    return data


def download_price_frame(tickers: List[str], start: str, end: str, chunk_size: int = 80) -> pd.DataFrame:
    try:
        import yfinance as yf
    except Exception:
        return pd.DataFrame()

    tickers = _dedupe_keep_order([str(t) for t in tickers if t])
    if not tickers:
        return pd.DataFrame()

    frames = []
    for i in range(0, len(tickers), chunk_size):
        chunk = tickers[i:i + chunk_size]
        try:
            raw = yf.download(chunk, start=start, end=end, progress=False, threads=False)
            close = _extract_close_prices(raw, chunk)
            if len(chunk) > 1 and (len(close.columns) <= 1):
                # Some mixed-symbol chunks can collapse to a single failed ticker.
                per_ticker_frames = []
                for tk in chunk:
                    try:
                        tk_raw = yf.download([tk], start=start, end=end, progress=False, threads=False)
                        tk_close = _extract_close_prices(tk_raw, [tk])
                        if len(tk_close) > 0:
                            per_ticker_frames.append(tk_close)
                    except Exception:
                        continue
                if per_ticker_frames:
                    close = pd.concat(per_ticker_frames, axis=1)
            if len(close) > 0:
                frames.append(close)
        except Exception:
            continue

    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, axis=1)
    out = out.loc[:, ~out.columns.duplicated()]
    out = out.sort_index()
    return out


def download_market_index_series(market: str) -> Optional[pd.Series]:
    idx_ticker = INDEX_BENCHMARK_TICKERS.get(market)
    if not idx_ticker:
        return None
    px = download_price_frame([idx_ticker], TEST_START, TEST_END, chunk_size=1)
    if len(px) == 0:
        return None
    s = px.iloc[:, 0].dropna()
    s.name = idx_ticker
    return s


def download_global_index_data() -> Tuple[pd.DataFrame, pd.DataFrame]:
    tickers = [INDEX_BENCHMARK_TICKERS[m] for m in BASE_MARKETS if m in INDEX_BENCHMARK_TICKERS]
    train = download_price_frame(tickers, TRAIN_START, TRAIN_END, chunk_size=8)
    test = download_price_frame(tickers, TEST_START, TEST_END, chunk_size=8)
    if len(train) == 0 or len(test) == 0:
        return pd.DataFrame(), pd.DataFrame()

    rename = {INDEX_BENCHMARK_TICKERS[m]: m for m in BASE_MARKETS if m in INDEX_BENCHMARK_TICKERS}
    train = train.rename(columns=rename)
    test = test.rename(columns=rename)
    common = [c for c in train.columns if c in test.columns]
    train = train[common]
    test = test[common]

    min_train_obs = int(len(train) * 0.75)
    min_test_obs = int(len(test) * 0.75)
    train = train.dropna(axis=1, thresh=min_train_obs)
    test = test.dropna(axis=1, thresh=min_test_obs)
    common = [c for c in train.columns if c in test.columns]
    train = train[common].ffill().bfill().dropna()
    test = test[common].ffill().bfill().dropna()
    return train, test


def download_market_data(market: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    tickers = MARKET_TICKERS[market]
    try:
        print(f"  Downloading {market} data...")
        train = download_price_frame(tickers, TRAIN_START, TRAIN_END, chunk_size=80)
        test = download_price_frame(tickers, TEST_START, TEST_END, chunk_size=80)
        train = train.dropna(axis=1, thresh=int(len(train) * 0.6))
        test = test.dropna(axis=1, thresh=int(len(test) * 0.6))
        common = list(set(train.columns) & set(test.columns))
        train, test = train[common], test[common]
        train = train.ffill().bfill().dropna()
        test = test.ffill().bfill().dropna()
        if len(train) > 100 and len(common) >= 15:
            print(f"    Train: {len(train)} days, Test: {len(test)} days, {len(common)} assets")
            return train, test
    except Exception as e:
        print(f"    Download failed: {e}")
    return generate_synthetic_data(market)


def generate_synthetic_data(market: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    np.random.seed(hash(market) % 2 ** 32)
    n_assets = max(30, len(MARKET_TICKERS.get(market, [])))
    n_train, n_test = 750, 250
    n_sectors = max(6, n_assets // 8)
    sectors = np.arange(n_assets) % n_sectors
    corr = np.eye(n_assets) * 0.5 + 0.1
    for i in range(n_assets):
        for j in range(i + 1, n_assets):
            v = 0.4 + 0.4 * np.random.rand() if sectors[i] == sectors[j] else 0.05 + 0.25 * np.random.rand()
            corr[i, j] = corr[j, i] = v
    ev, evc = np.linalg.eigh(corr)
    corr = evc @ np.diag(np.maximum(ev, 0.01)) @ evc.T
    L = np.linalg.cholesky(corr)
    mu = 0.08 + 0.20 * np.random.randn(n_assets)
    sigma = 0.20 * (0.6 + 0.8 * np.random.rand(n_assets))
    z = np.random.randn(n_train, n_assets)
    tr = mu / 252 + (z @ L.T) * sigma / np.sqrt(252)
    tp = 100 * np.exp(np.cumsum(tr, axis=0))
    z2 = np.random.randn(n_test, n_assets)
    ter = mu / 252 + (z2 @ L.T) * sigma / np.sqrt(252)
    tep = tp[-1] * np.exp(np.cumsum(ter, axis=0))
    tickers = [f'{market[:3]}_{i:02d}' for i in range(n_assets)]
    train_df = pd.DataFrame(tp, index=pd.date_range(TRAIN_START, periods=n_train, freq='B'), columns=tickers)
    test_df = pd.DataFrame(tep, index=pd.date_range(TEST_START, periods=n_test, freq='B'), columns=tickers)
    print(f"    Synthetic: Train {n_train}, Test {n_test}, {n_assets} assets")
    return train_df, test_df


# #############################################################################
#  PART 9 - MARKOWITZ BENCHMARKS
# #############################################################################

def regularize_covariance(cov_matrix: np.ndarray, min_eig: float = 1e-8) -> np.ndarray:
    """Symmetrize and clip eigenvalues to ensure a positive semi-definite covariance matrix."""
    cov = (cov_matrix + cov_matrix.T) / 2
    eigvals, eigvecs = np.linalg.eigh(cov)
    eigvals = np.maximum(eigvals, min_eig)
    cov_reg = eigvecs @ np.diag(eigvals) @ eigvecs.T
    return (cov_reg + cov_reg.T) / 2


def normalize_weights(weights: np.ndarray) -> np.ndarray:
    w = np.clip(np.asarray(weights, dtype=float), 0.0, None)
    total = w.sum()
    if total <= 1e-12:
        return np.full(len(w), 1.0 / len(w))
    return w / total


def portfolio_stats(weights: np.ndarray, mean_returns: np.ndarray,
                    cov_matrix: np.ndarray) -> Dict[str, float]:
    w = normalize_weights(weights)
    ret = float(np.dot(w, mean_returns))
    var = float(w.T @ cov_matrix @ w)
    vol = float(np.sqrt(max(var, 1e-12)))
    return {
        'return': ret,
        'volatility': vol,
        'sharpe': ret / (vol + 1e-12),
    }


def solve_min_covariance_portfolio(cov_matrix: np.ndarray) -> np.ndarray:
    n_assets = cov_matrix.shape[0]
    x0 = np.full(n_assets, 1.0 / n_assets)
    bounds = [(0.0, 1.0)] * n_assets
    constraints = ({'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0},)
    maxiter = 800 if n_assets <= 120 else 400 if n_assets <= 300 else 220

    def objective(w):
        return float(w.T @ cov_matrix @ w)

    res = minimize(
        objective, x0, method='SLSQP', bounds=bounds, constraints=constraints,
        options={'maxiter': maxiter, 'ftol': 1e-12, 'disp': False}
    )
    if not res.success:
        return x0
    return normalize_weights(res.x)


def solve_max_sharpe_portfolio(mean_returns: np.ndarray, cov_matrix: np.ndarray,
                               risk_free_rate: float = 0.0) -> np.ndarray:
    n_assets = len(mean_returns)
    x0 = np.full(n_assets, 1.0 / n_assets)
    bounds = [(0.0, 1.0)] * n_assets
    constraints = ({'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0},)
    maxiter = 800 if n_assets <= 120 else 400 if n_assets <= 300 else 220
    excess = mean_returns - risk_free_rate

    def objective(w):
        ret = float(np.dot(w, excess))
        var = float(w.T @ cov_matrix @ w)
        vol = float(np.sqrt(max(var, 1e-12)))
        return -(ret / (vol + 1e-12))

    res = minimize(
        objective, x0, method='SLSQP', bounds=bounds, constraints=constraints,
        options={'maxiter': maxiter, 'ftol': 1e-12, 'disp': False}
    )
    if not res.success:
        return x0
    return normalize_weights(res.x)


def compute_markowitz_frontier(mean_returns: np.ndarray, cov_matrix: np.ndarray,
                               n_points: int = 60) -> List[Dict]:
    """Compute a long-only efficient frontier using target-return constrained QP."""
    n_assets = len(mean_returns)
    min_cov_w = solve_min_covariance_portfolio(cov_matrix)
    min_cov_ret = float(np.dot(min_cov_w, mean_returns))
    max_ret = float(np.max(mean_returns))

    target_returns = np.linspace(min_cov_ret, max_ret, n_points)
    bounds = [(0.0, 1.0)] * n_assets
    maxiter = 600 if n_assets <= 120 else 300 if n_assets <= 300 else 160

    def variance_obj(w):
        return float(w.T @ cov_matrix @ w)

    frontier = []
    x_prev = min_cov_w.copy()
    for target in target_returns:
        constraints = (
            {'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0},
            {'type': 'eq', 'fun': lambda w, target_ret=target: np.dot(w, mean_returns) - target_ret}
        )
        res = minimize(
            variance_obj, x_prev, method='SLSQP',
            bounds=bounds, constraints=constraints,
            options={'maxiter': maxiter, 'ftol': 1e-10, 'disp': False}
        )
        if not res.success:
            res = minimize(
                variance_obj, np.full(n_assets, 1.0 / n_assets), method='SLSQP',
                bounds=bounds, constraints=constraints,
                options={'maxiter': maxiter, 'ftol': 1e-10, 'disp': False}
            )
        if not res.success:
            continue

        w = normalize_weights(res.x)
        stats = portfolio_stats(w, mean_returns, cov_matrix)
        if abs(stats['return'] - target) > 1e-2:
            continue
        frontier.append({
            'weights': w,
            'return': stats['return'],
            'volatility': stats['volatility'],
            'sharpe': stats['sharpe'],
        })
        x_prev = w

    if len(frontier) < 2:
        max_sharpe_w = solve_max_sharpe_portfolio(mean_returns, cov_matrix)
        frontier = []
        for w in [min_cov_w, max_sharpe_w]:
            stats = portfolio_stats(w, mean_returns, cov_matrix)
            frontier.append({
                'weights': w,
                'return': stats['return'],
                'volatility': stats['volatility'],
                'sharpe': stats['sharpe'],
            })
    return frontier


def compute_markowitz_analysis(mean_returns: np.ndarray, cov_matrix: np.ndarray,
                               test_mean: np.ndarray, test_cov: np.ndarray) -> Dict:
    train_cov = regularize_covariance(cov_matrix)
    test_cov_reg = regularize_covariance(test_cov)
    n_assets = len(mean_returns)
    frontier_points = 80 if n_assets <= 60 else 50 if n_assets <= 150 else 30 if n_assets <= 300 else 20

    w_equal = np.full(n_assets, 1.0 / n_assets)
    w_min_cov = solve_min_covariance_portfolio(train_cov)
    w_max_sharpe = solve_max_sharpe_portfolio(mean_returns, train_cov, risk_free_rate=0.0)
    frontier = compute_markowitz_frontier(mean_returns, train_cov, n_points=frontier_points)

    benchmarks = {}
    for key, weights in {
        'min_covariance': w_min_cov,
        'max_sharpe': w_max_sharpe,
        'equal_weight': w_equal,
    }.items():
        benchmarks[key] = {
            'weights': weights,
            'train': portfolio_stats(weights, mean_returns, train_cov),
            'test': portfolio_stats(weights, test_mean, test_cov_reg),
        }

    return {
        'frontier': frontier,
        'benchmarks': benchmarks,
    }


# #############################################################################
#  PART 10 — COMPREHENSIVE PLOTTING
# #############################################################################

def plot_covariance_heatmaps(cov_original, corr_original, corr_cleaned,
                             rmt_diag, market, tickers, save_dir):
    """Plot 1: Original correlation + post-MP-clipping correlation heatmaps (same colormap)."""
    fig, axes = plt.subplots(1, 2, figsize=(24, 10))
    fig.suptitle(f'{MARKET_NAMES[market]} — Correlation Matrix: Original vs Marcenko-Pastur Cleaned',
                 fontsize=16, fontweight='bold', color='#58a6ff', y=0.98)

    short_tickers = [t[:6] for t in tickers]
    n = len(tickers)

    # --- Original correlation (before MP clipping) ---
    ax1 = axes[0]
    im1 = ax1.imshow(corr_original, cmap=CMAP_MATRIX, vmin=-1, vmax=1, aspect='auto')
    ax1.set_title('Original Correlation Matrix', fontsize=13, color='#ffa657', pad=10)
    if n <= 30:
        ax1.set_xticks(range(0, n, max(1, n // 10)))
        ax1.set_xticklabels([short_tickers[i] for i in range(0, n, max(1, n // 10))],
                            rotation=45, ha='right', fontsize=7)
        ax1.set_yticks(range(0, n, max(1, n // 10)))
        ax1.set_yticklabels([short_tickers[i] for i in range(0, n, max(1, n // 10))], fontsize=7)
    cb1 = plt.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)
    cb1.ax.yaxis.set_tick_params(color='#8b949e')

    # --- Cleaned correlation (after MP clipping) ---
    ax2 = axes[1]
    im2 = ax2.imshow(corr_cleaned, cmap=CMAP_MATRIX, vmin=-1, vmax=1, aspect='auto')
    title2 = 'Correlation After Marcenko-Pastur Clipping'
    if rmt_diag is not None:
        title2 += f"\n(q={rmt_diag['q']:.3f}, {rmt_diag['n_clipped']} eigenvalues clipped)"
    ax2.set_title(title2, fontsize=13, color='#ffa657', pad=10)
    if n <= 30:
        ax2.set_xticks(range(0, n, max(1, n // 10)))
        ax2.set_xticklabels([short_tickers[i] for i in range(0, n, max(1, n // 10))],
                            rotation=45, ha='right', fontsize=7)
        ax2.set_yticks(range(0, n, max(1, n // 10)))
        ax2.set_yticklabels([short_tickers[i] for i in range(0, n, max(1, n // 10))], fontsize=7)
    cb2 = plt.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)
    cb2.ax.yaxis.set_tick_params(color='#8b949e')

    plt.tight_layout(rect=[0, 0.02, 1, 0.94])
    path = f'{save_dir}/{market}_covariance_heatmaps.png'
    plt.savefig(path, dpi=220, bbox_inches='tight')
    plt.close()
    print(f"    Saved: {path}")


def plot_eigenvalue_spectrum(rmt_diag, market, save_dir):
    """Plot eigenvalue spectrum before and after MP clipping."""
    if rmt_diag is None:
        return
    fig, ax = plt.subplots(figsize=(14, 8))
    eigs_before = np.sort(rmt_diag['eigs_before'])
    eigs_after = np.sort(rmt_diag['eigs_after'])
    idx = np.arange(len(eigs_before))

    ax.bar(idx - 0.2, eigs_before, width=0.4, color='#f0883e', alpha=0.85, label='Before MP Clipping')
    ax.bar(idx + 0.2, eigs_after, width=0.4, color='#58a6ff', alpha=0.85, label='After MP Clipping')
    ax.axhline(rmt_diag['lam_m'], color='#3fb950', ls='--', lw=1.2, alpha=0.8, label=f'$\\lambda_-$ = {rmt_diag["lam_m"]:.3f}')
    ax.axhline(rmt_diag['lam_p'], color='#f778ba', ls='--', lw=1.2, alpha=0.8, label=f'$\\lambda_+$ = {rmt_diag["lam_p"]:.3f}')
    ax.axhspan(rmt_diag['lam_m'], rmt_diag['lam_p'], alpha=0.08, color='#f778ba')

    ax.set_xlabel('Eigenvalue Index', fontsize=12)
    ax.set_ylabel('Eigenvalue', fontsize=12)
    ax.set_title(f'{MARKET_NAMES[market]} — Eigenvalue Spectrum (MP Denoising)',
                 fontsize=14, color='#58a6ff', pad=10)
    ax.legend(fontsize=10, loc='upper left')
    ax.grid(True, alpha=0.3)

    path = f'{save_dir}/{market}_eigenvalue_spectrum.png'
    plt.savefig(path, dpi=220, bbox_inches='tight')
    plt.close()
    print(f"    Saved: {path}")


def plot_markowitz_temperature_frontier(market: str, train_results: Dict,
                                        markowitz_analysis: Dict, save_dir: str):
    """Plot Markowitz frontier + TN temperature sweep + benchmark portfolios."""
    sorted_temps = sorted([T for T in train_results.keys() if T != '_aux'])

    fig, ax = plt.subplots(figsize=(16, 10))
    fig.suptitle(f'{MARKET_NAMES[market]} — Markowitz Frontier vs Temperature Sweep',
                 fontsize=15, fontweight='bold', color='#58a6ff', y=0.98)

    frontier = markowitz_analysis.get('frontier', [])
    if frontier:
        frontier_vol = np.array([p['volatility'] * 100 for p in frontier])
        frontier_ret = np.array([p['return'] * 100 for p in frontier])
        order = np.argsort(frontier_vol)
        frontier_vol, frontier_ret = frontier_vol[order], frontier_ret[order]
        ax.plot(frontier_vol, frontier_ret, color='#79c0ff', lw=2.5,
                label='Markowitz Efficient Frontier (Long-only)', zorder=2)

    temp_vols = [train_results[T]['volatility'] * 100 for T in sorted_temps]
    temp_rets = [train_results[T]['return'] * 100 for T in sorted_temps]
    sc = ax.scatter(temp_vols, temp_rets, c=sorted_temps, cmap='plasma',
                    s=130, edgecolors='white', lw=0.8, zorder=4,
                    label='TN Temperature Sweep Portfolios')
    ax.plot(temp_vols, temp_rets, '--', color='#8b949e', alpha=0.5, lw=1.2, zorder=3)
    for i, T in enumerate(sorted_temps):
        ax.annotate(f'T={T:.1f}', (temp_vols[i], temp_rets[i]),
                    textcoords='offset points', xytext=(6, 6),
                    fontsize=7, color='#c9d1d9')

    benchmark_styles = {
        'min_covariance': ('Minimum Covariance', '#3fb950', 'X', 180),
        'max_sharpe': ('Max Sharpe', '#f0883e', '*', 300),
        'equal_weight': ('Equal Weight', '#bc8cff', 'D', 150),
    }
    benchmarks = markowitz_analysis.get('benchmarks', {})
    for key, (label, color, marker, size) in benchmark_styles.items():
        if key not in benchmarks:
            continue
        stats = benchmarks[key]['train']
        x = stats['volatility'] * 100
        y = stats['return'] * 100
        ax.scatter([x], [y], marker=marker, s=size, c=color, edgecolors='white',
                   lw=0.8, zorder=6, label=label)
        ax.annotate(label, (x, y), textcoords='offset points', xytext=(8, -12),
                    fontsize=8, color=color, fontweight='bold')

    cbar = plt.colorbar(sc, ax=ax, pad=0.02)
    cbar.set_label('Temperature')
    ax.set_xlabel('Annualized Volatility (%)', fontsize=12)
    ax.set_ylabel('Annualized Return (%)', fontsize=12)
    ax.set_title('In-Sample Risk-Return Space', fontsize=12, color='#ffa657', pad=8)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9, loc='best')

    path = f'{save_dir}/{market}_markowitz_frontier_temp_sweep.png'
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(path, dpi=220, bbox_inches='tight')
    plt.close()
    print(f"    Saved: {path}")


def _cumulative_from_log_returns(log_returns: pd.Series, base: float = 100.0) -> pd.Series:
    return base * np.exp(log_returns.cumsum())


def plot_actual_vs_optimized(market: str, test_returns_df: pd.DataFrame,
                             train_results: Dict, markowitz_analysis: Dict,
                             actual_series: Optional[pd.Series], save_dir: str,
                             actual_label: str = 'Actual Index') -> Dict[str, float]:
    """Compare actual benchmark path vs optimized portfolios on the test period."""
    sorted_temps = sorted([T for T in train_results.keys() if T != '_aux'])
    if not sorted_temps or len(test_returns_df) == 0:
        return {}

    best_T = max(sorted_temps, key=lambda T: train_results[T].get('test_sharpe', train_results[T]['sharpe']))
    weights_map = {
        f'TN Best (T={best_T:.1f})': train_results[best_T]['weights'],
        'Minimum Covariance': markowitz_analysis['benchmarks']['min_covariance']['weights'],
        'Max Sharpe': markowitz_analysis['benchmarks']['max_sharpe']['weights'],
        'Equal Weight': markowitz_analysis['benchmarks']['equal_weight']['weights'],
    }

    test_log = test_returns_df.copy()
    curves = {}
    for label, w in weights_map.items():
        port_log = pd.Series(test_log.values @ w, index=test_log.index)
        curves[label] = _cumulative_from_log_returns(port_log)

    actual_curve = None
    if actual_series is not None and len(actual_series) > 10:
        idx_log = np.log(actual_series / actual_series.shift(1)).dropna()
        common_idx = idx_log.index
        for k in curves:
            common_idx = common_idx.intersection(curves[k].index)
        if len(common_idx) > 10:
            idx_log = idx_log.loc[common_idx]
            actual_curve = _cumulative_from_log_returns(idx_log)
            for k in curves:
                curves[k] = curves[k].loc[common_idx]

    fig, ax = plt.subplots(figsize=(16, 10))
    fig.suptitle(f'{MARKET_NAMES[market]} — Actual vs Optimized (Out-of-Sample)',
                 fontsize=16, fontweight='bold', color='#58a6ff', y=0.98)

    if actual_curve is not None:
        ax.plot(actual_curve.index, actual_curve.values, color='#79c0ff', lw=2.8,
                label=actual_label, zorder=5)

    style = {
        f'TN Best (T={best_T:.1f})': ('#f0883e', 2.6),
        'Minimum Covariance': ('#3fb950', 2.0),
        'Max Sharpe': ('#f778ba', 2.0),
        'Equal Weight': ('#bc8cff', 2.0),
    }
    for label, series in curves.items():
        color, lw = style.get(label, ('#c9d1d9', 1.8))
        ax.plot(series.index, series.values, color=color, lw=lw, label=label, alpha=0.95)

    ax.set_xlabel('Date', fontsize=12)
    ax.set_ylabel('Portfolio Value (Base = 100)', fontsize=12)
    ax.set_title('Test Period Performance Comparison', fontsize=13, color='#ffa657', pad=8)
    ax.grid(True, alpha=0.28)
    ax.legend(fontsize=10, loc='best')

    path = f'{save_dir}/{market}_actual_vs_optimized.png'
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(path, dpi=220, bbox_inches='tight')
    plt.close()
    print(f"    Saved: {path}")

    metrics = {}
    if actual_curve is not None:
        metrics['actual_final'] = float(actual_curve.iloc[-1])
    for label, series in curves.items():
        key = label.lower().replace(' ', '_').replace('(', '').replace(')', '').replace('=', '')
        metrics[f'{key}_final'] = float(series.iloc[-1])
    return metrics


def plot_market_results(market, tickers, train_results, pinn_models,
                        asset_features, mean_returns, save_dir):
    """Comprehensive 8-panel figure for each market."""
    sorted_temps = sorted([T for T in train_results.keys() if T != '_aux'])
    aux = train_results.get('_aux', {})
    n_assets = len(tickers)

    fig = plt.figure(figsize=(30, 22))
    gs = GridSpec(3, 3, figure=fig, hspace=0.35, wspace=0.35)
    fig.suptitle(f'{MARKET_NAMES[market]} — PINN-Enhanced TTN Portfolio (Temperature Sweep)',
                 fontsize=17, fontweight='bold', color='#58a6ff', y=0.98)

    # ── 1. Correlation heatmap (cleaned) ──────────────────────────────────
    ax1 = fig.add_subplot(gs[0, 0])
    corr_cleaned = aux.get('corr_cleaned', np.eye(n_assets))
    im1 = ax1.imshow(corr_cleaned, cmap=CMAP_MATRIX, vmin=-1, vmax=1, aspect='auto')
    ax1.set_title('Cleaned Correlation Matrix', fontsize=12, color='#ffa657', pad=8)
    plt.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)

    # ── 2. Poincaré disk embedding ────────────────────────────────────────
    ax2 = fig.add_subplot(gs[0, 1])
    pos = train_results[sorted_temps[0]]['poincare_positions']
    th = np.linspace(0, 2 * np.pi, 200)
    ax2.plot(np.cos(th), np.sin(th), color='#30363d', lw=1.5)
    ax2.fill(np.cos(th), np.sin(th), color='#0d1117', alpha=0.3)
    colors_disk = plt.cm.plasma(np.linspace(0.15, 0.85, n_assets))
    for i, (nid, z) in enumerate(pos.items()):
        if nid < n_assets:
            ax2.scatter(z.real, z.imag, c=[colors_disk[i]], s=55,
                        edgecolors='white', lw=0.4, zorder=3)
    ax2.set_xlim(-1.15, 1.15); ax2.set_ylim(-1.15, 1.15)
    ax2.set_aspect('equal')
    ax2.set_title('Poincaré Disk Embedding', fontsize=12, color='#ffa657', pad=8)

    # ── 3. Risk-return frontier (in-sample) ───────────────────────────────
    ax3 = fig.add_subplot(gs[0, 2])
    vols = [train_results[T]['volatility'] * 100 for T in sorted_temps]
    rets = [train_results[T]['return'] * 100 for T in sorted_temps]
    sc = ax3.scatter(vols, rets, c=sorted_temps, cmap='cool', s=160,
                     edgecolors='white', lw=0.8, zorder=3)
    ax3.plot(vols, rets, '--', color='#8b949e', alpha=0.5, lw=1)
    for i, T in enumerate(sorted_temps):
        ax3.annotate(f'T={T:.1f}', (vols[i], rets[i]), fontsize=7,
                     textcoords='offset points', xytext=(6, 6), color='#c9d1d9')
    ax3.set_xlabel('Volatility (%)', fontsize=11)
    ax3.set_ylabel('Return (%)', fontsize=11)
    ax3.set_title('In-Sample Risk-Return Frontier', fontsize=12, color='#ffa657', pad=8)
    ax3.grid(True, alpha=0.3)
    plt.colorbar(sc, ax=ax3, label='Temperature')

    # ── 4. Weight evolution (top 5 assets) ────────────────────────────────
    ax4 = fig.add_subplot(gs[1, 0])
    wm = np.array([train_results[T]['weights'] for T in sorted_temps])
    top5 = np.argsort(wm.mean(axis=0))[-5:][::-1]
    for idx_i, asset_idx in enumerate(top5):
        label = tickers[asset_idx][:10] if asset_idx < len(tickers) else f'A{asset_idx}'
        ax4.plot(sorted_temps, [train_results[T]['weights'][asset_idx] * 100 for T in sorted_temps],
                 'o-', color=ACCENT_COLORS[idx_i % len(ACCENT_COLORS)],
                 label=label, lw=1.5, markersize=5)
    ax4.set_xlabel('Temperature', fontsize=11)
    ax4.set_ylabel('Weight (%)', fontsize=11)
    ax4.set_title('Weight Evolution (Top 5 Assets)', fontsize=12, color='#ffa657', pad=8)
    ax4.legend(fontsize=8, loc='upper right')
    ax4.grid(True, alpha=0.3)

    # ── 5. Sharpe: In vs Out-of-sample ────────────────────────────────────
    ax5 = fig.add_subplot(gs[1, 1])
    x = np.arange(len(sorted_temps))
    w_ = 0.35
    ax5.bar(x - w_ / 2,
            [train_results[T]['sharpe'] for T in sorted_temps],
            w_, label='In-Sample', color='#58a6ff', alpha=0.85)
    ax5.bar(x + w_ / 2,
            [train_results[T].get('test_sharpe', 0) for T in sorted_temps],
            w_, label='Out-of-Sample', color='#f0883e', alpha=0.85)
    ax5.set_xticks(x)
    ax5.set_xticklabels([f'T={T:.1f}' for T in sorted_temps], fontsize=7, rotation=30)
    ax5.set_ylabel('Sharpe Ratio', fontsize=11)
    ax5.set_title('Sharpe Ratio: In vs Out-of-Sample', fontsize=12, color='#ffa657', pad=8)
    ax5.legend(fontsize=9); ax5.grid(True, alpha=0.3, axis='y')

    # ── 6. Free energy vs temperature ─────────────────────────────────────
    ax6 = fig.add_subplot(gs[1, 2])
    free_energies = [train_results[T]['free_energy'] for T in sorted_temps]
    ax6.plot(sorted_temps, free_energies, 'o-', color='#bc8cff', lw=2, markersize=7)
    ax6.fill_between(sorted_temps, free_energies,
                     min(free_energies) - 0.5 * abs(min(free_energies)),
                     alpha=0.15, color='#bc8cff')
    ax6.set_xlabel('Temperature', fontsize=11)
    ax6.set_ylabel('Free Energy  F = -T ln Z', fontsize=11)
    ax6.set_title('Free Energy vs Temperature', fontsize=12, color='#ffa657', pad=8)
    ax6.grid(True, alpha=0.3)

    # ── 7. PINN external fields vs original ───────────────────────────────
    ax7 = fig.add_subplot(gs[2, 0])
    orig_h = (mean_returns - mean_returns.min()) / (mean_returns.max() - mean_returns.min() + 1e-10)
    if 'external_field' in pinn_models and asset_features is not None:
        with torch.no_grad():
            ft = torch.tensor(asset_features, dtype=torch.float32, device=device)
            pinn_h = pinn_models['external_field'](ft).cpu().numpy()
        ax7.scatter(orig_h, pinn_h, c='#58a6ff', s=50, edgecolors='white', lw=0.5, zorder=3)
        ax7.plot([0, 1], [0, 1], '--', color='#f0883e', alpha=0.6, lw=1.5)
        ax7.set_xlabel('Original h_i', fontsize=11)
        ax7.set_ylabel('PINN h_i', fontsize=11)
        ax7.set_title('External Fields: PINN vs Original', fontsize=12, color='#ffa657', pad=8)
    else:
        ax7.text(0.5, 0.5, 'PINN External Field\nnot enabled',
                 ha='center', va='center', fontsize=12, color='#8b949e',
                 transform=ax7.transAxes)
        ax7.set_title('External Fields', fontsize=12, color='#ffa657', pad=8)
    ax7.grid(True, alpha=0.3)

    # ── 8. Portfolio weight distribution at best temperature ──────────────
    ax8 = fig.add_subplot(gs[2, 1])
    best_T = max(sorted_temps, key=lambda T: train_results[T].get('test_sharpe',
                                                                    train_results[T]['sharpe']))
    best_w = train_results[best_T]['weights']
    top10 = np.argsort(best_w)[-10:][::-1]
    top_labels = [tickers[i][:10] if i < len(tickers) else f'A{i}' for i in top10]
    top_vals = [best_w[i] * 100 for i in top10]
    bars = ax8.barh(range(len(top_labels)), top_vals,
                     color=ACCENT_COLORS[:len(top_labels)], edgecolor='white', lw=0.3)
    ax8.set_yticks(range(len(top_labels)))
    ax8.set_yticklabels(top_labels, fontsize=8)
    ax8.set_xlabel('Weight (%)', fontsize=11)
    ax8.set_title(f'Top 10 Holdings (Best T={best_T:.1f}, SR={train_results[best_T].get("test_sharpe", train_results[best_T]["sharpe"]):.2f})',
                  fontsize=12, color='#ffa657', pad=8)
    ax8.invert_yaxis()
    ax8.grid(True, alpha=0.3, axis='x')

    # ── 9. Herfindahl concentration vs temperature ────────────────────────
    ax9 = fig.add_subplot(gs[2, 2])
    hhi = [np.sum(train_results[T]['weights'] ** 2) for T in sorted_temps]
    ax9.plot(sorted_temps, hhi, 'o-', color='#3fb950', lw=2, markersize=7)
    ax9.axhline(1.0 / n_assets, ls='--', color='#f778ba', alpha=0.6,
                label=f'1/N = {1.0/n_assets:.4f}')
    ax9.set_xlabel('Temperature', fontsize=11)
    ax9.set_ylabel('Herfindahl Index (HHI)', fontsize=11)
    ax9.set_title('Portfolio Concentration vs Temperature', fontsize=12, color='#ffa657', pad=8)
    ax9.legend(fontsize=9); ax9.grid(True, alpha=0.3)

    path = f'{save_dir}/{market}_pinn_results.png'
    plt.savefig(path, dpi=220, bbox_inches='tight')
    plt.close()
    print(f"    Saved: {path}")


def plot_cross_market_summary(all_results, save_dir):
    """Cross-market comparison figure."""
    markets = [m for m in all_results.keys()]
    n_markets = len(markets)

    fig, axes = plt.subplots(2, 2, figsize=(24, 16))
    fig.suptitle(f'Cross-Market Summary — PINN-Enhanced TTN ({len(TEMPERATURES)}-Point Temperature Sweep)',
                 fontsize=17, fontweight='bold', color='#58a6ff', y=0.98)

    # ── 1. Best out-of-sample Sharpe per market ───────────────────────────
    ax1 = axes[0, 0]
    best_sharpes = []
    best_temps = []
    for m in markets:
        r = all_results[m]['results']
        temps = all_results[m]['temperatures']
        best_T = max(temps, key=lambda T: r[T].get('test_sharpe', r[T]['sharpe']))
        best_sharpes.append(r[best_T].get('test_sharpe', r[best_T]['sharpe']))
        best_temps.append(best_T)
    x = np.arange(n_markets)
    bars = ax1.bar(x, best_sharpes, color=ACCENT_COLORS[:n_markets],
                   edgecolor='white', lw=0.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels([MARKET_NAMES[m].split('(')[0].strip() for m in markets],
                        fontsize=8, rotation=30, ha='right')
    ax1.set_ylabel('Best Out-of-Sample Sharpe', fontsize=11)
    ax1.set_title('Best Sharpe Ratio per Market', fontsize=13, color='#ffa657', pad=8)
    for i, (v, t) in enumerate(zip(best_sharpes, best_temps)):
        ax1.text(i, v + 0.02, f'T={t:.1f}', ha='center', fontsize=7, color='#c9d1d9')
    ax1.grid(True, alpha=0.3, axis='y')

    # ── 2. Sharpe across all temperatures (heatmap) ───────────────────────
    ax2 = axes[0, 1]
    temps = TEMPERATURES
    sharpe_matrix = np.zeros((n_markets, len(temps)))
    for i, m in enumerate(markets):
        for j, T in enumerate(temps):
            r = all_results[m]['results']
            if T in r:
                sharpe_matrix[i, j] = r[T].get('test_sharpe', r[T]['sharpe'])
    im = ax2.imshow(sharpe_matrix, cmap='magma', aspect='auto')
    ax2.set_xticks(range(len(temps)))
    ax2.set_xticklabels([f'{T:.1f}' for T in temps], fontsize=8)
    ax2.set_yticks(range(n_markets))
    ax2.set_yticklabels([MARKET_NAMES[m].split('(')[0].strip() for m in markets], fontsize=8)
    ax2.set_xlabel('Temperature', fontsize=11)
    ax2.set_title('Out-of-Sample Sharpe (Heatmap)', fontsize=13, color='#ffa657', pad=8)
    plt.colorbar(im, ax=ax2, label='Sharpe')

    # ── 3. Volatility comparison ──────────────────────────────────────────
    ax3 = axes[1, 0]
    for i, m in enumerate(markets):
        r = all_results[m]['results']
        vols = [r[T]['volatility'] * 100 for T in temps if T in r]
        ax3.plot(temps[:len(vols)], vols, 'o-',
                 color=ACCENT_COLORS[i % len(ACCENT_COLORS)],
                 label=MARKET_NAMES[m].split('(')[0].strip(), lw=1.5, markersize=4)
    ax3.set_xlabel('Temperature', fontsize=11)
    ax3.set_ylabel('In-Sample Volatility (%)', fontsize=11)
    ax3.set_title('Volatility vs Temperature (All Markets)', fontsize=13, color='#ffa657', pad=8)
    ax3.legend(fontsize=7, ncol=2); ax3.grid(True, alpha=0.3)

    # ── 4. Return comparison ──────────────────────────────────────────────
    ax4 = axes[1, 1]
    for i, m in enumerate(markets):
        r = all_results[m]['results']
        rets_list = [r[T]['return'] * 100 for T in temps if T in r]
        ax4.plot(temps[:len(rets_list)], rets_list, 'o-',
                 color=ACCENT_COLORS[i % len(ACCENT_COLORS)],
                 label=MARKET_NAMES[m].split('(')[0].strip(), lw=1.5, markersize=4)
    ax4.set_xlabel('Temperature', fontsize=11)
    ax4.set_ylabel('In-Sample Return (%)', fontsize=11)
    ax4.set_title('Return vs Temperature (All Markets)', fontsize=13, color='#ffa657', pad=8)
    ax4.legend(fontsize=7, ncol=2); ax4.grid(True, alpha=0.3)

    plt.tight_layout(rect=[0, 0.02, 1, 0.94])
    path = f'{save_dir}/CROSS_MARKET_summary.png'
    plt.savefig(path, dpi=220, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {path}")


# #############################################################################
#  PART 10 — MAIN ANALYSIS
# #############################################################################

def build_runtime_profile(base_cfg: Dict, n_assets: int) -> Dict:
    """Scale expensive PINN settings for very large universes."""
    cfg = dict(base_cfg)
    if n_assets >= 400:
        scale = 0.18
    elif n_assets >= 250:
        scale = 0.28
    elif n_assets >= 150:
        scale = 0.45
    elif n_assets >= 80:
        scale = 0.65
    else:
        scale = 1.0

    cfg['n_epochs_external_field'] = max(40, int(cfg['n_epochs_external_field'] * scale))
    cfg['n_epochs_coupling'] = max(30, int(cfg['n_epochs_coupling'] * scale))
    cfg['n_epochs_spectral'] = max(60, int(cfg['n_epochs_spectral'] * scale))
    cfg['n_epochs_free_energy'] = max(80, int(cfg['n_epochs_free_energy'] * scale))

    if n_assets > 350:
        cfg['phase2_neural_coupling'] = False
    return cfg


def select_tn_nmax(n_assets: int) -> int:
    if n_assets <= 80:
        return 8
    if n_assets <= 200:
        return 6
    return 4


def analyze_market_pinn(market: str, save_dir: str, pinn_config: Dict) -> Dict:
    """Complete PINN-enhanced analysis for one market."""
    print(f"\n{'=' * 60}")
    print(f"PINN-Enhanced Analysis: {MARKET_NAMES[market]}")
    print(f"{'=' * 60}")

    # --- Load data ---
    train_data, test_data = download_market_data(market)
    tickers = list(train_data.columns)
    n_assets = len(tickers)
    runtime_cfg = build_runtime_profile(pinn_config, n_assets)
    tn_nmax = select_tn_nmax(n_assets)
    print(f"  Universe size: {n_assets} assets | TN n_max={tn_nmax} | Epoch profile={runtime_cfg['n_epochs_external_field']}/{runtime_cfg['n_epochs_coupling']}/{runtime_cfg['n_epochs_spectral']}/{runtime_cfg['n_epochs_free_energy']}")

    train_returns = np.log(train_data / train_data.shift(1)).dropna()
    mean_returns = train_returns.mean().values * 252
    cov_matrix = train_returns.cov().values * 252

    test_returns_df = np.log(test_data / test_data.shift(1)).dropna()
    test_mean = test_returns_df.mean().values * 252
    test_cov = test_returns_df.cov().values * 252

    n_train_obs = len(train_returns)
    returns_np = train_returns.values

    # === PINN TRAINING ===
    pinn_models: Dict = {}

    # Phase 1a: External fields
    if runtime_cfg.get('phase1_external_field', False):
        print("\n  Phase 1a: Training PINN external fields...")
        ef_model = train_pinn_external_field(
            train_returns, n_epochs=runtime_cfg.get('n_epochs_external_field', 200))
        if ef_model is not None:
            pinn_models['external_field'] = ef_model

    # Phase 2: Neural coupling
    if runtime_cfg.get('phase2_neural_coupling', False):
        print("  Phase 2: Training neural coupling...")
        std_ = np.sqrt(np.diag(cov_matrix))
        corr_ = cov_matrix / np.outer(std_, std_)
        corr_ = np.clip((corr_ + corr_.T) / 2, -1, 1)
        np.fill_diagonal(corr_, 1.0)
        tmp_net = TensorNetworkXY(n_max=min(4, tn_nmax), beta=1.0)
        tmp_net.build_from_data(corr_, mean_returns)
        nc_model = train_neural_coupling(
            n_assets, tmp_net.poincare_positions,
            n_epochs=runtime_cfg.get('n_epochs_coupling', 150),
            max_pairs=50000 if n_assets <= 200 else 20000)
        if nc_model is not None:
            pinn_models['coupling'] = nc_model

    # Phase 3a: Spectral cleaner
    if runtime_cfg.get('phase3_spectral_cleaner', False):
        print("  Phase 3a: Training neural spectral cleaner...")
        spectral_N = min(n_assets, 120)
        sc_model = train_spectral_cleaner(
            spectral_N, n_train_obs,
            n_epochs=runtime_cfg.get('n_epochs_spectral', 200))
        pinn_models['spectral_cleaner'] = sc_model

    # === RUN PINN OPTIMISATION ===
    print(f"\n  Running PINN-enhanced TN optimisation ({len(TEMPERATURES)} temperatures)...")
    asset_features = extract_asset_features(returns_np)

    optimizer = PINNPortfolioOptimizer(n_max=tn_nmax, pinn_models=pinn_models)
    train_results = optimizer.optimize(
        mean_returns, cov_matrix, TEMPERATURES,
        T_samples=n_train_obs,
        asset_features=asset_features)

    # Phase 3b: Free energy surrogate
    if runtime_cfg.get('phase3_free_energy', False):
        print("  Phase 3b: Training neural free energy surrogate...")
        fe_dict = {T: r['free_energy'] for T, r in train_results.items() if T != '_aux'}
        fe_model = train_neural_free_energy(
            mean_returns, cov_matrix, TEMPERATURES, fe_dict,
            n_epochs=runtime_cfg.get('n_epochs_free_energy', 300))
        if fe_model is not None:
            pinn_models['free_energy'] = fe_model

    # Out-of-sample evaluation
    print("  Evaluating out-of-sample...")
    for T in TEMPERATURES:
        if T in train_results:
            w = train_results[T]['weights']
            tr = np.dot(w, test_mean)
            tv = np.sqrt(np.dot(w.T, np.dot(test_cov, w)))
            train_results[T]['test_return'] = tr
            train_results[T]['test_volatility'] = tv
            train_results[T]['test_sharpe'] = tr / (tv + 1e-10)

    # Markowitz benchmarks and efficient frontier (long-only)
    markowitz_analysis = compute_markowitz_analysis(
        mean_returns, cov_matrix, test_mean, test_cov
    )

    # === VISUALISATIONS ===
    print("  Creating visualisations...")
    aux = train_results.get('_aux', {})

    # 1. Covariance heatmaps (original + cleaned)
    plot_covariance_heatmaps(
        aux.get('cov_original', cov_matrix),
        aux.get('corr_original', np.eye(n_assets)),
        aux.get('corr_cleaned', np.eye(n_assets)),
        aux.get('rmt_diag', None),
        market, tickers, save_dir)

    # 2. Eigenvalue spectrum
    plot_eigenvalue_spectrum(aux.get('rmt_diag', None), market, save_dir)

    # 3. Markowitz frontier + temperature sweep + benchmark portfolios
    plot_markowitz_temperature_frontier(
        market, train_results, markowitz_analysis, save_dir
    )

    # 4. Comprehensive 9-panel figure
    plot_market_results(market, tickers, train_results, pinn_models,
                        asset_features, mean_returns, save_dir)

    # 5. Actual index (test period) vs optimized portfolios
    actual_series = download_market_index_series(market)
    comparison_metrics = plot_actual_vs_optimized(
        market, test_returns_df, train_results, markowitz_analysis,
        actual_series, save_dir, actual_label='Actual Index'
    )

    # Print summary
    sorted_temps = sorted([T for T in train_results.keys() if T != '_aux'])
    print(f"\n  {'T':<8} {'Train SR':<10} {'Test SR':<10} {'Max Wt%':<10}")
    print(f"  {'-' * 42}")
    for T in sorted_temps:
        r = train_results[T]
        print(f"  {T:<8.3f} {r['sharpe']:<10.3f} {r.get('test_sharpe', 0):<10.3f} "
              f"{r['weights'].max() * 100:<10.1f}")

    print(f"\n  {'Benchmark':<20} {'Train SR':<10} {'Test SR':<10}")
    print(f"  {'-' * 44}")
    benchmark_order = [
        ('min_covariance', 'Minimum Covariance'),
        ('max_sharpe', 'Max Sharpe'),
        ('equal_weight', 'Equal Weight'),
    ]
    for key, label in benchmark_order:
        b = markowitz_analysis['benchmarks'][key]
        print(f"  {label:<20} {b['train']['sharpe']:<10.3f} {b['test']['sharpe']:<10.3f}")

    if comparison_metrics:
        tn_keys = [k for k in comparison_metrics if k.startswith('tn_best_') and k.endswith('_final')]
        tn_final = comparison_metrics.get(tn_keys[0], np.nan) if tn_keys else np.nan
        actual_final = comparison_metrics.get('actual_final', np.nan)
        print(f"\n  Actual vs Optimized Final Value (Base=100):")
        print(f"  Actual Index: {actual_final:.2f} | TN Best: {tn_final:.2f}")

    return {
        'market': market, 'n_assets': n_assets, 'tickers': tickers,
        'results': train_results, 'temperatures': sorted_temps,
        'pinn_models': pinn_models,
        'markowitz': markowitz_analysis,
        'comparison': comparison_metrics,
    }


def analyze_global_combined(save_dir: str, pinn_config: Dict) -> Dict:
    """Portfolio optimization where assets are the global benchmark indices themselves."""
    market = 'GLOBAL_COMBINED'
    print(f"\n{'=' * 60}")
    print(f"PINN-Enhanced Analysis: {MARKET_NAMES[market]}")
    print(f"{'=' * 60}")

    train_data, test_data = download_global_index_data()
    if len(train_data) == 0 or len(test_data) == 0 or train_data.shape[1] < 4:
        print("  Global combined index download unavailable; using synthetic fallback.")
        synth_market = 'GLOBAL'
        train_data, test_data = generate_synthetic_data(synth_market)

    tickers = list(train_data.columns)
    n_assets = len(tickers)
    runtime_cfg = build_runtime_profile(pinn_config, n_assets)
    tn_nmax = select_tn_nmax(n_assets)
    print(f"  Universe size: {n_assets} indices | TN n_max={tn_nmax}")

    train_returns = np.log(train_data / train_data.shift(1)).dropna()
    mean_returns = train_returns.mean().values * 252
    cov_matrix = train_returns.cov().values * 252
    test_returns_df = np.log(test_data / test_data.shift(1)).dropna()
    test_mean = test_returns_df.mean().values * 252
    test_cov = test_returns_df.cov().values * 252
    n_train_obs = len(train_returns)
    returns_np = train_returns.values

    pinn_models: Dict = {}
    if runtime_cfg.get('phase1_external_field', False):
        print("\n  Phase 1a: Training PINN external fields...")
        ef_model = train_pinn_external_field(
            train_returns, n_epochs=runtime_cfg.get('n_epochs_external_field', 200))
        if ef_model is not None:
            pinn_models['external_field'] = ef_model

    if runtime_cfg.get('phase2_neural_coupling', False):
        print("  Phase 2: Training neural coupling...")
        std_ = np.sqrt(np.diag(cov_matrix))
        corr_ = cov_matrix / np.outer(std_, std_)
        corr_ = np.clip((corr_ + corr_.T) / 2, -1, 1)
        np.fill_diagonal(corr_, 1.0)
        tmp_net = TensorNetworkXY(n_max=min(4, tn_nmax), beta=1.0)
        tmp_net.build_from_data(corr_, mean_returns)
        nc_model = train_neural_coupling(
            n_assets, tmp_net.poincare_positions,
            n_epochs=runtime_cfg.get('n_epochs_coupling', 150), max_pairs=20000)
        if nc_model is not None:
            pinn_models['coupling'] = nc_model

    if runtime_cfg.get('phase3_spectral_cleaner', False):
        print("  Phase 3a: Training neural spectral cleaner...")
        sc_model = train_spectral_cleaner(
            min(n_assets, 120), n_train_obs,
            n_epochs=runtime_cfg.get('n_epochs_spectral', 200))
        pinn_models['spectral_cleaner'] = sc_model

    print(f"\n  Running PINN-enhanced TN optimisation ({len(TEMPERATURES)} temperatures)...")
    asset_features = extract_asset_features(returns_np)
    optimizer = PINNPortfolioOptimizer(n_max=tn_nmax, pinn_models=pinn_models)
    train_results = optimizer.optimize(
        mean_returns, cov_matrix, TEMPERATURES,
        T_samples=n_train_obs, asset_features=asset_features)

    if runtime_cfg.get('phase3_free_energy', False):
        print("  Phase 3b: Training neural free energy surrogate...")
        fe_dict = {T: r['free_energy'] for T, r in train_results.items() if T != '_aux'}
        fe_model = train_neural_free_energy(
            mean_returns, cov_matrix, TEMPERATURES, fe_dict,
            n_epochs=runtime_cfg.get('n_epochs_free_energy', 300))
        if fe_model is not None:
            pinn_models['free_energy'] = fe_model

    print("  Evaluating out-of-sample...")
    for T in TEMPERATURES:
        if T in train_results:
            w = train_results[T]['weights']
            tr = np.dot(w, test_mean)
            tv = np.sqrt(np.dot(w.T, np.dot(test_cov, w)))
            train_results[T]['test_return'] = tr
            train_results[T]['test_volatility'] = tv
            train_results[T]['test_sharpe'] = tr / (tv + 1e-10)

    markowitz_analysis = compute_markowitz_analysis(mean_returns, cov_matrix, test_mean, test_cov)

    # Actual proxy: equal-weight basket of global index returns
    basket_log = np.log(test_data / test_data.shift(1)).dropna().mean(axis=1)
    actual_basket = _cumulative_from_log_returns(basket_log)
    comparison_metrics = plot_actual_vs_optimized(
        market, test_returns_df, train_results, markowitz_analysis,
        actual_basket, save_dir, actual_label='Actual Global Equal-Weight Basket'
    )

    print("  Creating visualisations...")
    aux = train_results.get('_aux', {})
    plot_covariance_heatmaps(
        aux.get('cov_original', cov_matrix),
        aux.get('corr_original', np.eye(n_assets)),
        aux.get('corr_cleaned', np.eye(n_assets)),
        aux.get('rmt_diag', None),
        market, tickers, save_dir)
    plot_eigenvalue_spectrum(aux.get('rmt_diag', None), market, save_dir)
    plot_markowitz_temperature_frontier(market, train_results, markowitz_analysis, save_dir)
    plot_market_results(market, tickers, train_results, pinn_models, asset_features, mean_returns, save_dir)

    sorted_temps = sorted([T for T in train_results.keys() if T != '_aux'])
    return {
        'market': market, 'n_assets': n_assets, 'tickers': tickers,
        'results': train_results, 'temperatures': sorted_temps,
        'pinn_models': pinn_models, 'markowitz': markowitz_analysis,
        'comparison': comparison_metrics,
    }


def main():
    print("=" * 70)
    print("PINN-Enhanced TTN Portfolio — Full Constituents + Temperature Step Sweep")
    print("=" * 70)
    print(f"\nPhase 1: PINN External Fields (Adaptive Temperature DISABLED)")
    print(f"Phase 2: Neural Coupling Decay")
    print(f"Phase 3: Neural Spectral Cleaning + Free Energy Surrogate")
    print(f"\nTemperatures: {TEMPERATURES} (step={TEMP_STEP})")
    print(f"Train: {TRAIN_START} to {TRAIN_END}")
    print(f"Test:  {TEST_START} to {TEST_END}")

    save_dir = os.path.dirname(os.path.abspath(__file__))
    print(f"\nOutput directory: {save_dir}")

    resolve_all_market_constituents()

    all_results = {}
    for market in BASE_MARKETS:
        result = analyze_market_pinn(market, save_dir, PINN_CONFIG)
        all_results[market] = result

    all_results['GLOBAL_COMBINED'] = analyze_global_combined(save_dir, PINN_CONFIG)

    # Cross-market summary plot
    print("\n  Creating cross-market summary...")
    plot_cross_market_summary(all_results, save_dir)

    # Cross-market table
    print(f"\n{'=' * 70}")
    print("CROSS-MARKET SUMMARY (PINN-Enhanced, Full-Constituent Sweep)")
    print(f"{'=' * 70}")
    print(f"\n{'Market':<18} {'Assets':<8} {'Best T':<10} {'Train SR':<12} {'Test SR':<12}")
    print("-" * 50)
    for market, data in all_results.items():
        r = data['results']
        best_T = max(data['temperatures'], key=lambda T: r[T].get('test_sharpe', r[T]['sharpe']))
        print(f"{market:<18} {data.get('n_assets', 0):<8} {best_T:<10.3f} {r[best_T]['sharpe']:<12.3f} "
              f"{r[best_T].get('test_sharpe', 0):<12.3f}")

    # Summary report
    report_path = f'{save_dir}/PINN_TEMP_SWEEP_REPORT.txt'
    with open(report_path, 'w') as f:
        f.write("=" * 70 + "\n")
        f.write("PINN-ENHANCED TTN — FULL CONSTITUENTS + 0.5 TEMPERATURE SWEEP\n")
        f.write("=" * 70 + "\n\n")
        f.write(f"Train: {TRAIN_START} to {TRAIN_END}\n")
        f.write(f"Test:  {TEST_START} to {TEST_END}\n")
        f.write(f"Temperatures: {TEMPERATURES} (step={TEMP_STEP})\n")
        f.write(f"PINN Config: {PINN_CONFIG}\n\n")
        for market, data in all_results.items():
            r = data['results']
            mk = data.get('markowitz', {}).get('benchmarks', {})
            best_T = max(data['temperatures'], key=lambda T: r[T].get('test_sharpe', r[T]['sharpe']))
            f.write(f"{MARKET_NAMES.get(market, market):<25} "
                    f"Assets={data.get('n_assets', 0):<5d} "
                    f"Best T={best_T:<8.3f} "
                    f"Train SR={r[best_T]['sharpe']:<8.3f} "
                    f"Test SR={r[best_T].get('test_sharpe', 0):<8.3f}\n")
            if mk:
                f.write(f"  MinCov(Test SR)={mk['min_covariance']['test']['sharpe']:<8.3f} "
                        f"MaxSharpe(Test SR)={mk['max_sharpe']['test']['sharpe']:<8.3f} "
                        f"EqualW(Test SR)={mk['equal_weight']['test']['sharpe']:<8.3f}\n")
            cmp_m = data.get('comparison', {})
            if cmp_m:
                actual_final = cmp_m.get('actual_final', np.nan)
                tn_keys = [k for k in cmp_m if k.startswith('tn_best_') and k.endswith('_final')]
                tn_final = cmp_m.get(tn_keys[0], np.nan) if tn_keys else np.nan
                f.write(f"  ActualFinal={actual_final:<8.2f} TNBestFinal={tn_final:<8.2f}\n")
        f.write("\n" + "=" * 70 + "\n")
    print(f"\nSaved: {report_path}")

    print(f"\n{'=' * 70}")
    print("ALL OUTPUTS SAVED")
    print(f"{'=' * 70}")
    return all_results


if __name__ == "__main__":
    results = main()
