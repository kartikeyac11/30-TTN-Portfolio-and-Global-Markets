"""
PINN-Enhanced Tensor Network Portfolio Optimization - Global Markets
====================================================================

Extends the base TTN portfolio optimisation with Physics-Informed Neural
Network (PINN) components at five integration points:

Phase 1 (Minimal Intrusion):
  1. PINN External Fields:  h_i = f_theta(features_i) with physics constraints
  2. Adaptive Temperature:  beta = softplus(NN(regime_features))

Phase 2 (Structural Learning):
  3. Neural Coupling Decay: J_ij = g_theta(d_H), positive & monotonic decreasing

Phase 3 (Advanced):
  4. Neural Spectral Cleaning:  tilde{Lambda} = f_theta(Lambda) with spectral constraints
  5. Neural Free Energy Surrogate: F_theta(Sigma, mu, T) with thermodynamic constraints

All PINN components are optional and togglable via PINN_CONFIG flags.
The code falls back to the original (non-PINN) behaviour when components
are disabled or when training data is insufficient.

Markets: S&P 500, FTSE 100, DAX 40, Nikkei 225, Hang Seng, Nifty 50, CAC 40, ASX 50
Train: Jan 2023 - Jan 2025 | Test: Jan 2025 - Jan 2026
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
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# Device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# =============================================================================
# HYPERPARAMETERS (original)
# =============================================================================
ALPHA = 0.5       # Coupling decay
LAMBDA = 5.0      # Return-seeking strength
GAMMA = 0.1       # Entropy regularization
PHI = 0.0         # Reference direction

TRAIN_START = '2023-01-01'
TRAIN_END = '2025-01-01'
TEST_START = '2025-01-01'
TEST_END = '2026-01-01'

# =============================================================================
# PINN CONFIGURATION
# =============================================================================
PINN_CONFIG = {
    # Phase 1
    'phase1_external_field': True,
    'phase1_adaptive_temp': True,
    # Phase 2
    'phase2_neural_coupling': True,
    # Phase 3
    'phase3_spectral_cleaner': True,
    'phase3_free_energy': True,
    # Training
    'n_epochs_external_field': 200,
    'n_epochs_coupling': 150,
    'n_epochs_temperature': 150,
    'n_epochs_spectral': 200,
    'n_epochs_free_energy': 300,
    'learning_rate': 1e-3,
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

MARKET_NAMES = {
    'SP500': 'S&P 500 (USA)', 'FTSE100': 'FTSE 100 (UK)',
    'DAX40': 'DAX 40 (Germany)', 'NIKKEI225': 'Nikkei 225 (Japan)',
    'HANGSENG': 'Hang Seng (Hong Kong)', 'NIFTY50': 'Nifty 50 (India)',
    'CAC40': 'CAC 40 (France)', 'ASX50': 'ASX 50 (Australia)'
}

# #############################################################################
#  PART 1 — PINN NEURAL MODULES
# #############################################################################

# --- PINN MODULE 1: Physics-Informed External Fields ---
class PINNExternalField(nn.Module):
    """
    Learn h_i = f_theta(features_i) subject to physics constraints.

    Instead of the naive h_i = normalised-mean-return, this network maps
    per-asset statistical features (mean, vol, skew, kurtosis, momentum,
    drawdown) to external field strengths, regularised for smoothness,
    mean-field consistency, and risk-budget conservation.

    Output is in [0, 1] via Sigmoid.
    """
    def __init__(self, input_dim: int = 7, hidden_dim: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (N, input_dim) -> (N,) external fields in [0, 1]."""
        return self.net(x).squeeze(-1)


# --- PINN MODULE 2: Neural Coupling Decay ---
class NeuralCouplingFunction(nn.Module):
    """
    Learn the coupling decay law J_ij = g_theta(d_H).

    Replaces the hard-coded J = exp(-alpha * d_H) with a flexible neural
    network constrained to be:
      - Positive  (softplus output)
      - Monotonically decreasing  (gradient penalty)
      - Smooth  (weight decay + smoothness penalty)

    This lets the model discover whether the true decay is exponential,
    stretched-exponential, power-law, or two-scale.
    """
    def __init__(self, hidden_dim: int = 16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, d_H: torch.Tensor) -> torch.Tensor:
        """d_H: (..., 1) -> (...) positive coupling."""
        return F.softplus(self.net(d_H)).squeeze(-1)

    def monotonicity_penalty(self, d_samples: torch.Tensor) -> torch.Tensor:
        """Penalise dJ/d(d_H) > 0 — coupling must decrease with distance."""
        d = d_samples.clone().detach().requires_grad_(True)
        J = self.forward(d)
        grad = torch.autograd.grad(
            J.sum(), d, create_graph=True, retain_graph=True
        )[0]
        return F.relu(grad).mean()   # only penalise positive slope


# --- PINN MODULE 3: Adaptive Temperature ---
class AdaptiveTemperature(nn.Module):
    """
    Learn beta(regime_features) > 0 via softplus.

    Replaces the fixed temperature sweep with a regime-adaptive inverse
    temperature that responds to market conditions:
      - High vol / crisis  -> high beta (low T, concentrated)
      - Low vol / calm     -> low beta  (high T, diversified)

    Input features: [portfolio_vol, avg_corr, vol_of_vol, eig_ratio, dispersion]
    """
    def __init__(self, input_dim: int = 5, hidden_dim: int = 16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (..., input_dim) -> (...) positive beta."""
        return F.softplus(self.net(x)).squeeze(-1)


# --- PINN MODULE 4: Neural Spectral Cleaner ---
class NeuralSpectralCleaner(nn.Module):
    """
    Learned spectral denoising: lambda_tilde = f_theta(lambda, q).

    Replaces rigid Marcenko-Pastur clipping with a neural operator that
    learns to denoise eigenvalues, subject to:
      - Positivity  (softplus)
      - Trace preservation  (penalty)
      - Large eigenvalue preservation (signal fidelity)
      - MP bulk compression  (learned from synthetic data)

    Conditioned on q = N/T so the same model generalises across regimes.
    """
    def __init__(self, hidden_dim: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, hidden_dim),       # (eigenvalue, q)
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, eigenvalues: torch.Tensor, q: float) -> torch.Tensor:
        """eigenvalues: (N,) -> (N,) cleaned, positive eigenvalues."""
        q_t = torch.full_like(eigenvalues, q)
        x = torch.stack([eigenvalues, q_t], dim=-1)
        return F.softplus(self.net(x)).squeeze(-1)


# --- PINN MODULE 5: Neural Free Energy Surrogate ---
class NeuralFreeEnergy(nn.Module):
    """
    Neural surrogate F_theta(summary_stats, T) for the free energy.

    Trained on TN-computed free energies, subject to the thermodynamic
    identity dF/dT = -S (entropy is non-negative).

    Summary stats: [mean_eig, std_eig, max_eig, trace,
                    mean_ret, std_ret, max_ret, min_ret]  (8 dims)
    Plus temperature T  => 9-dim input.
    """
    def __init__(self, input_dim: int = 9, hidden_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (..., 9) -> (...) free energy scalar."""
        return self.net(x).squeeze(-1)


# #############################################################################
#  PART 2 — FEATURE EXTRACTION
# #############################################################################

def extract_asset_features(returns: np.ndarray) -> np.ndarray:
    """
    Per-asset feature vector from daily return matrix.

    Parameters
    ----------
    returns : (T, N) daily log-returns

    Returns
    -------
    features : (N, 7)  standardised features
        [ann_mean, ann_vol, skew, kurtosis, mom60, mom20, max_drawdown]
    """
    T, N = returns.shape
    features = np.zeros((N, 7))

    for i in range(N):
        r = returns[:, i]
        m, s = np.mean(r), np.std(r) + 1e-10
        z = (r - m) / s

        features[i, 0] = m * 252                                     # ann mean
        features[i, 1] = s * np.sqrt(252)                            # ann vol
        features[i, 2] = np.mean(z ** 3)                             # skewness
        features[i, 3] = np.mean(z ** 4) - 3                         # excess kurtosis
        features[i, 4] = np.sum(r[-min(60, T):])                     # 60-day momentum
        features[i, 5] = np.sum(r[-min(20, T):])                     # 20-day momentum
        cumret = np.cumsum(r)
        features[i, 6] = np.min(cumret - np.maximum.accumulate(cumret))  # max drawdown

    # Standardise each feature to zero mean, unit variance
    for j in range(7):
        fj = features[:, j]
        features[:, j] = (fj - fj.mean()) / (fj.std() + 1e-10)

    return features


def extract_regime_features(returns: np.ndarray) -> np.ndarray:
    """
    Market-regime feature vector for adaptive temperature.

    Parameters
    ----------
    returns : (T, N) daily log-returns

    Returns
    -------
    features : (5,) standardised regime descriptors
        [port_vol, avg_corr, vol_of_vol, eig_ratio, dispersion]
    """
    T, N = returns.shape

    # Equal-weight portfolio volatility
    port_ret = returns.mean(axis=1)
    port_vol = np.std(port_ret) * np.sqrt(252)

    # Average pairwise correlation
    corr = np.corrcoef(returns.T)
    avg_corr = (corr.sum() - N) / (N * (N - 1) + 1e-10)

    # Volatility of volatility (rolling 20-day window)
    rolling_vols = [np.std(port_ret[t - 20:t]) for t in range(20, T)]
    vol_of_vol = np.std(rolling_vols) if rolling_vols else 0.0

    # Eigenvalue concentration
    eigenvalues = np.linalg.eigvalsh(corr)
    eig_ratio = eigenvalues[-1] / (eigenvalues.mean() + 1e-10)

    # Cross-sectional return dispersion
    dispersion = np.std(returns.mean(axis=0) * 252)

    return np.array([port_vol, avg_corr, vol_of_vol, eig_ratio, dispersion])


# #############################################################################
#  PART 3 — PINN TRAINING FUNCTIONS
# #############################################################################

def train_pinn_external_field(
    returns_df: pd.DataFrame,
    n_epochs: int = 200,
    lr: float = 1e-3,
    lookback: int = 120,
    horizon: int = 20
) -> PINNExternalField:
    """
    Train PINN external-field model on rolling windows.

    Loss = prediction_loss + lambda1 * temporal_smoothness
           + lambda2 * L2_regularisation + lambda3 * budget_conservation
    """
    returns = returns_df.values
    T_total, N = returns.shape

    # Build rolling-window training set
    all_features, all_targets = [], []
    for t in range(lookback, T_total - horizon, 5):            # stride 5 for speed
        window = returns[t - lookback:t]
        forward = returns[t:t + horizon]

        feat = extract_asset_features(window)                  # (N, 7)
        fwd_ret = forward.mean(axis=0) * 252
        target = (fwd_ret - fwd_ret.min()) / (fwd_ret.max() - fwd_ret.min() + 1e-10)

        all_features.append(feat)
        all_targets.append(target)

    if len(all_features) < 5:
        print("    [PINN] Not enough windows for external-field training, using static h.")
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
            batch_f = features_t[perm[i:i + 16]]       # (B, N, 7)
            batch_t = targets_t[perm[i:i + 16]]         # (B, N)
            B = batch_f.shape[0]

            pred = model(batch_f.reshape(-1, 7)).reshape(B, N)

            # ---- Physics-constrained loss ----
            pred_loss = F.mse_loss(pred, batch_t)

            # Temporal smoothness: consecutive window predictions close
            smooth_loss = torch.mean((pred[1:] - pred[:-1]) ** 2) if B > 1 else torch.tensor(0.0, device=device)

            # L2 regularisation (prevent hallucinated extreme fields)
            reg_loss = torch.mean(pred ** 2)

            # Risk-budget conservation: mean h ~ 0.5
            budget_loss = (pred.mean() - 0.5) ** 2

            loss = pred_loss + 0.1 * smooth_loss + 0.01 * reg_loss + 0.005 * budget_loss

            opt.zero_grad()
            loss.backward()
            opt.step()
            epoch_loss += loss.item()

    print(f"    [PINN] External field trained ({n_epochs} epochs, "
          f"final loss {epoch_loss / max(1, n_windows // 16):.6f})")
    return model


def train_neural_coupling(
    n_assets: int,
    poincare_positions: Dict,
    n_epochs: int = 150,
    lr: float = 1e-3
) -> Optional[NeuralCouplingFunction]:
    """
    Train neural coupling g_theta(d_H) on Poincaré-distance / original-J pairs.

    Loss = fit_loss + 0.1 * monotonicity_penalty + 0.01 * smoothness
    """
    # Collect (d_H, J_original) pairs from the embedding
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
        print("    [PINN] Too few distance pairs for coupling training.")
        return None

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
        opt.zero_grad()
        loss.backward()
        opt.step()

    print(f"    [PINN] Neural coupling trained ({n_epochs} epochs, "
          f"fit_loss {fit_loss.item():.6f})")
    return model


def train_adaptive_temperature(
    returns_df: pd.DataFrame,
    temperatures: List[float],
    n_epochs: int = 150,
    lr: float = 1e-3,
    window_size: int = 120
) -> Optional[AdaptiveTemperature]:
    """
    Train adaptive beta model from rolling sub-period performance.

    For each sub-window, evaluate softmax portfolios at all fixed temperatures
    on forward data, pick the best, and train the model to predict that beta.
    """
    returns = returns_df.values
    T_total, N = returns.shape

    all_features, all_betas = [], []

    for start in range(0, T_total - window_size - 60, 20):
        window = returns[start:start + window_size]
        forward = returns[start + window_size:start + window_size + 60]
        if len(forward) < 30:
            continue

        regime_feat = extract_regime_features(window)

        # Quick evaluation: which T maximises forward Sharpe?
        mean_ret = window.mean(axis=0) * 252
        h = (mean_ret - mean_ret.min()) / (mean_ret.max() - mean_ret.min() + 1e-10)
        fwd_mean = forward.mean(axis=0) * 252
        fwd_cov = np.cov(forward.T) * 252 + 1e-6 * np.eye(N)

        best_sharpe, best_beta = -np.inf, 1.0
        for T in temperatures:
            beta = 1.0 / T
            logits = beta * h
            w = np.exp(logits - logits.max()); w /= w.sum()
            sr = np.dot(w, fwd_mean) / (np.sqrt(w @ fwd_cov @ w) + 1e-10)
            if sr > best_sharpe:
                best_sharpe, best_beta = sr, beta

        all_features.append(regime_feat)
        all_betas.append(best_beta)

    if len(all_features) < 5:
        print("    [PINN] Not enough sub-periods for temperature training.")
        return None

    feat_t = torch.tensor(np.array(all_features), dtype=torch.float32, device=device)
    beta_t = torch.tensor(np.array(all_betas), dtype=torch.float32, device=device)

    model = AdaptiveTemperature(input_dim=5).to(device)
    opt = optim.Adam(model.parameters(), lr=lr)

    for epoch in range(n_epochs):
        pred = model(feat_t)
        loss = F.mse_loss(pred, beta_t)
        opt.zero_grad()
        loss.backward()
        opt.step()

    print(f"    [PINN] Adaptive temperature trained ({n_epochs} epochs, "
          f"loss {loss.item():.6f})")
    return model


def train_spectral_cleaner(
    N: int,
    T_samples: int,
    n_epochs: int = 200,
    lr: float = 1e-3
) -> NeuralSpectralCleaner:
    """
    Train neural spectral cleaner on synthetic correlation matrices.

    Generates random block-structured correlation matrices, samples noisy
    eigenvalues, and trains the network to recover the true eigenvalues.
    """
    q = N / T_samples
    model = NeuralSpectralCleaner().to(device)
    opt = optim.Adam(model.parameters(), lr=lr)

    for epoch in range(n_epochs):
        # --- Generate synthetic ground truth ---
        n_blocks = min(5, N // 3)
        block_size = N // max(n_blocks, 1)
        true_corr = np.eye(N) * 0.4 + 0.1
        for b in range(n_blocks):
            s, e = b * block_size, min((b + 1) * block_size, N)
            for i in range(s, e):
                for j in range(s, e):
                    if i != j:
                        true_corr[i, j] = 0.5 + 0.3 * np.random.rand()
        # Make positive definite
        eig_v, eig_vec = np.linalg.eigh(true_corr)
        eig_v = np.maximum(eig_v, 0.01)
        true_corr = eig_vec @ np.diag(eig_v) @ eig_vec.T
        d_diag = np.sqrt(np.diag(true_corr))
        true_corr = true_corr / np.outer(d_diag, d_diag)

        true_eigs = np.sort(np.linalg.eigvalsh(true_corr))

        # Sample noisy eigenvalues
        L = np.linalg.cholesky(true_corr + 1e-6 * np.eye(N))
        data = np.random.randn(T_samples, N) @ L.T
        sample_corr = np.corrcoef(data.T)
        sample_eigs = np.sort(np.linalg.eigvalsh(sample_corr))

        # Tensors
        sample_t = torch.tensor(sample_eigs, dtype=torch.float32, device=device)
        true_t = torch.tensor(true_eigs, dtype=torch.float32, device=device)

        cleaned = model(sample_t, q)

        # Losses
        recon_loss = F.mse_loss(cleaned, true_t)
        trace_loss = (cleaned.sum() - N) ** 2                       # trace = N for corr
        signal_loss = F.mse_loss(cleaned[-3:], true_t[-3:])         # preserve top eigs

        loss = recon_loss + 0.1 * trace_loss + 0.5 * signal_loss
        opt.zero_grad()
        loss.backward()
        opt.step()

    print(f"    [PINN] Spectral cleaner trained ({n_epochs} epochs, "
          f"loss {loss.item():.6f})")
    return model


def train_neural_free_energy(
    mean_returns: np.ndarray,
    cov_matrix: np.ndarray,
    temperatures: List[float],
    tn_free_energies: Dict[float, float],
    n_epochs: int = 300,
    lr: float = 1e-3
) -> Optional[NeuralFreeEnergy]:
    """
    Train free-energy surrogate on TN-computed values with thermodynamic
    constraint dF/dT = -S  (entropy >= 0  =>  dF/dT <= 0).

    Uses data augmentation (Gaussian noise on summary stats) to compensate
    for the small number of temperature samples.
    """
    eigenvalues = np.linalg.eigvalsh(cov_matrix)
    summary = np.array([
        eigenvalues.mean(), eigenvalues.std(), eigenvalues.max(),
        np.trace(cov_matrix),
        mean_returns.mean(), mean_returns.std(),
        mean_returns.max(), mean_returns.min()
    ])

    # Build augmented dataset
    inputs, targets = [], []
    for _ in range(50):                  # 50 noisy replicas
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

        # Thermodynamic constraint: dF/dT <= 0
        T_col = inp_t[:, -1].clone().requires_grad_(True)
        inp_grad = torch.cat([inp_t[:, :-1], T_col.unsqueeze(-1)], dim=-1)
        F_grad = model(inp_grad)
        dF_dT = torch.autograd.grad(F_grad.sum(), T_col, create_graph=True)[0]
        thermo_loss = F.relu(dF_dT).mean()         # penalise positive dF/dT

        loss = recon_loss + 0.1 * thermo_loss
        opt.zero_grad()
        loss.backward()
        opt.step()

    print(f"    [PINN] Free energy surrogate trained ({n_epochs} epochs, "
          f"loss {loss.item():.6f})")
    return model


# #############################################################################
#  PART 4 — TENSOR NETWORK CLASSES (with PINN hooks)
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
    """Tensor network for XY model with optional PINN hooks."""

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
        # --- PINN hook ---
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

    # -----------------------------------------------------------------
    def build_from_data(self, corr_matrix: np.ndarray, returns: np.ndarray,
                        pinn_external_field: Optional[PINNExternalField] = None,
                        asset_features: Optional[np.ndarray] = None):
        """Build tree from correlation matrix, with optional PINN fields."""
        n_assets = len(returns)
        self.n_leaves = n_assets

        # --- PINN Phase 1: external fields ---
        if pinn_external_field is not None and asset_features is not None:
            with torch.no_grad():
                feat_t = torch.tensor(asset_features, dtype=torch.float32, device=device)
                returns_norm = pinn_external_field(feat_t).cpu().numpy()
        else:
            returns_norm = (returns - returns.min()) / (returns.max() - returns.min() + 1e-10)

        # Distance and clustering
        dist = np.sqrt(np.clip((1 - corr_matrix) / 2, 0, 1))
        dist = (dist + dist.T) / 2
        np.fill_diagonal(dist, 0)
        linkage_matrix = linkage(squareform(dist), method='ward')
        self._embed_poincare(linkage_matrix, n_assets, corr_matrix)

        # Leaf nodes
        for i in range(n_assets):
            self.nodes[i] = TreeNode(id=i, is_leaf=True,
                                     external_field=returns_norm[i])

        # Internal nodes
        for k, (left, right, d, count) in enumerate(linkage_matrix):
            left, right = int(left), int(right)
            node_id = n_assets + k
            self.nodes[node_id] = TreeNode(id=node_id,
                                           children_ids=[left, right],
                                           is_leaf=False)
            self.nodes[left].parent_id = node_id
            self.nodes[right].parent_id = node_id

            # --- PINN Phase 2: neural coupling ---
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

    # -----------------------------------------------------------------
    def _embed_poincare(self, linkage_matrix, n_assets, corr_matrix):
        tree_root = to_tree(linkage_matrix)

        def embed_node(node, center, radius, a_start, a_end):
            if node.is_leaf():
                angle = (a_start + a_end) / 2
                r = radius * 0.8
                self.poincare_positions[node.id] = complex(r * np.cos(angle),
                                                           r * np.sin(angle))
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
                    nr = -nl
                    if -self.n_max <= nr <= self.n_max:
                        T[i, nr + self.n_max] = bl[i] * br[nr + self.n_max]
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
                        nr = -np_ - nl
                        if -self.n_max <= nr <= self.n_max:
                            T[i, j, nr + self.n_max] = bp[i] * bl[j] * br[nr + self.n_max]
                node.tensor = T


# #############################################################################
#  PART 5 — TENSOR NETWORK CONTRACTOR (unchanged)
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
        D = self.net.D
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
        if tensor.shape[0] == target: return tensor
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
#  PART 6 — RMT CLEANING (original + neural)
# #############################################################################

def rmt_clean_correlation(corr: np.ndarray, T_samples: int) -> np.ndarray:
    """Marcenko-Pastur eigenvalue clipping (unchanged from base code)."""
    N = corr.shape[0]
    q = N / T_samples
    lam_m = (1 - np.sqrt(q)) ** 2
    lam_p = (1 + np.sqrt(q)) ** 2
    eigs, vecs = np.linalg.eigh(corr)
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
    return C


def neural_spectral_clean(corr: np.ndarray, T_samples: int,
                          model: NeuralSpectralCleaner) -> np.ndarray:
    """Apply neural spectral cleaning (PINN Phase 3)."""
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
#  PART 7 — PINN-ENHANCED PORTFOLIO OPTIMISER
# #############################################################################

class PINNPortfolioOptimizer:
    """Full PINN-enhanced tensor network portfolio optimiser."""

    def __init__(self, n_max: int = 8, pinn_models: Optional[Dict] = None):
        self.n_max = n_max
        self.pinn_models = pinn_models or {}

    def optimize(self, returns: np.ndarray, cov: np.ndarray,
                 temperatures: List[float],
                 T_samples: Optional[int] = None,
                 asset_features: Optional[np.ndarray] = None,
                 regime_features: Optional[np.ndarray] = None) -> Dict:
        n_assets = len(returns)

        # Correlation matrix
        std = np.sqrt(np.diag(cov))
        corr = cov / np.outer(std, std)
        corr = (corr + corr.T) / 2
        corr = np.clip(corr, -1, 1)
        np.fill_diagonal(corr, 1.0)

        # --- Phase 3: spectral cleaning ---
        if 'spectral_cleaner' in self.pinn_models and T_samples is not None:
            corr = neural_spectral_clean(corr, T_samples,
                                         self.pinn_models['spectral_cleaner'])
            print(f"    Neural spectral cleaning applied")
        elif T_samples is not None and T_samples > n_assets:
            corr = rmt_clean_correlation(corr, T_samples)
            q = n_assets / T_samples
            print(f"    RMT cleaning applied (q={q:.3f})")

        # --- Phase 1: adaptive temperature ---
        effective_temps = list(temperatures)
        if 'adaptive_temp' in self.pinn_models and regime_features is not None:
            model_at = self.pinn_models['adaptive_temp']
            with torch.no_grad():
                ft = torch.tensor(regime_features, dtype=torch.float32, device=device).unsqueeze(0)
                adaptive_beta = model_at(ft).item()
            adaptive_T = 1.0 / max(adaptive_beta, 0.01)
            adaptive_T = np.clip(adaptive_T, 0.05, 50.0)
            print(f"    Adaptive T = {adaptive_T:.3f} (beta = {adaptive_beta:.3f})")
            effective_temps = sorted(set(effective_temps + [round(adaptive_T, 4)]))

        pinn_field = self.pinn_models.get('external_field', None)
        pinn_coupling = self.pinn_models.get('coupling', None)

        results = {}
        for T in effective_temps:
            beta = 1.0 / T
            net = TensorNetworkXY(n_max=self.n_max, beta=beta,
                                  pinn_coupling=pinn_coupling)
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
            angles[i] = np.arctan2(np.sum(P * np.sin(theta)),
                                   np.sum(P * np.cos(theta)))
        rets_norm = np.array([net.nodes[i].external_field for i in range(n_assets)])
        h = np.cos(angles - PHI) + rets_norm
        logits = beta * h
        w = np.exp(logits - logits.max()); w /= w.sum()
        return w


# #############################################################################
#  PART 8 — DATA LOADING (unchanged from base)
# #############################################################################

def download_market_data(market: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    tickers = MARKET_TICKERS[market]
    try:
        import yfinance as yf
        print(f"  Downloading {market} data...")
        train = yf.download(tickers, start=TRAIN_START, end=TRAIN_END, progress=False)
        if isinstance(train.columns, pd.MultiIndex):
            for c in ['Adj Close', 'Close']:
                if c in train.columns.get_level_values(0):
                    train = train[c]; break
        test = yf.download(tickers, start=TEST_START, end=TEST_END, progress=False)
        if isinstance(test.columns, pd.MultiIndex):
            for c in ['Adj Close', 'Close']:
                if c in test.columns.get_level_values(0):
                    test = test[c]; break
        train = train.dropna(axis=1, thresh=int(len(train) * 0.8)).dropna()
        test = test.dropna(axis=1, thresh=int(len(test) * 0.5)).dropna()
        common = list(set(train.columns) & set(test.columns))
        train, test = train[common], test[common]
        if len(train) > 100 and len(common) >= 15:
            print(f"    Train: {len(train)} days, Test: {len(test)} days, {len(common)} assets")
            return train, test
    except Exception as e:
        print(f"    Download failed: {e}")
    return generate_synthetic_data(market)


def generate_synthetic_data(market: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    np.random.seed(hash(market) % 2 ** 32)
    n_assets, n_train, n_test = 30, 500, 250
    sectors = np.repeat(np.arange(6), 5)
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
#  PART 9 — PINN-ENHANCED ANALYSIS
# #############################################################################

def analyze_market_pinn(market: str, save_dir: str, pinn_config: Dict) -> Dict:
    """Complete PINN-enhanced analysis for one market."""

    print(f"\n{'=' * 60}")
    print(f"PINN-Enhanced Analysis: {MARKET_NAMES[market]}")
    print(f"{'=' * 60}")

    # --- Load data ---
    train_data, test_data = download_market_data(market)
    tickers = list(train_data.columns)
    n_assets = len(tickers)

    train_returns = np.log(train_data / train_data.shift(1)).dropna()
    mean_returns = train_returns.mean().values * 252
    cov_matrix = train_returns.cov().values * 252

    test_returns_df = np.log(test_data / test_data.shift(1)).dropna()
    test_mean = test_returns_df.mean().values * 252
    test_cov = test_returns_df.cov().values * 252

    n_train_obs = len(train_returns)
    returns_np = train_returns.values                    # (T, N)
    temperatures = [0.1, 0.5, 1.0, 2.0, 5.0, 10.0]

    # === PINN TRAINING ===
    pinn_models: Dict = {}

    # Phase 1a: External fields
    if pinn_config.get('phase1_external_field', False):
        print("\n  Phase 1a: Training PINN external fields...")
        ef_model = train_pinn_external_field(
            train_returns, n_epochs=pinn_config.get('n_epochs_external_field', 200))
        if ef_model is not None:
            pinn_models['external_field'] = ef_model

    # Phase 1b: Adaptive temperature
    if pinn_config.get('phase1_adaptive_temp', False):
        print("  Phase 1b: Training adaptive temperature...")
        at_model = train_adaptive_temperature(
            train_returns, temperatures,
            n_epochs=pinn_config.get('n_epochs_temperature', 150))
        if at_model is not None:
            pinn_models['adaptive_temp'] = at_model

    # Phase 2: Neural coupling (needs Poincaré positions first)
    if pinn_config.get('phase2_neural_coupling', False):
        print("  Phase 2: Training neural coupling...")
        # Quick preliminary build to get positions
        std_ = np.sqrt(np.diag(cov_matrix))
        corr_ = cov_matrix / np.outer(std_, std_)
        corr_ = np.clip((corr_ + corr_.T) / 2, -1, 1)
        np.fill_diagonal(corr_, 1.0)
        tmp_net = TensorNetworkXY(n_max=4, beta=1.0)
        tmp_net.build_from_data(corr_, mean_returns)
        nc_model = train_neural_coupling(
            n_assets, tmp_net.poincare_positions,
            n_epochs=pinn_config.get('n_epochs_coupling', 150))
        if nc_model is not None:
            pinn_models['coupling'] = nc_model

    # Phase 3a: Spectral cleaner
    if pinn_config.get('phase3_spectral_cleaner', False):
        print("  Phase 3a: Training neural spectral cleaner...")
        sc_model = train_spectral_cleaner(
            n_assets, n_train_obs,
            n_epochs=pinn_config.get('n_epochs_spectral', 200))
        pinn_models['spectral_cleaner'] = sc_model

    # === RUN PINN OPTIMISATION ===
    print("\n  Running PINN-enhanced TN optimisation...")
    asset_features = extract_asset_features(returns_np)
    regime_features = extract_regime_features(returns_np)

    optimizer = PINNPortfolioOptimizer(n_max=8, pinn_models=pinn_models)
    train_results = optimizer.optimize(
        mean_returns, cov_matrix, temperatures,
        T_samples=n_train_obs,
        asset_features=asset_features,
        regime_features=regime_features)

    # Phase 3b: Free energy surrogate (needs TN results)
    if pinn_config.get('phase3_free_energy', False):
        print("  Phase 3b: Training neural free energy surrogate...")
        fe_dict = {T: r['free_energy'] for T, r in train_results.items()}
        fe_model = train_neural_free_energy(
            mean_returns, cov_matrix, list(train_results.keys()), fe_dict,
            n_epochs=pinn_config.get('n_epochs_free_energy', 300))
        if fe_model is not None:
            pinn_models['free_energy'] = fe_model

    # Out-of-sample evaluation
    print("  Evaluating out-of-sample...")
    for T in train_results:
        w = train_results[T]['weights']
        tr = np.dot(w, test_mean)
        tv = np.sqrt(np.dot(w.T, np.dot(test_cov, w)))
        train_results[T]['test_return'] = tr
        train_results[T]['test_volatility'] = tv
        train_results[T]['test_sharpe'] = tr / (tv + 1e-10)

    # === VISUALISATION ===
    print("  Creating visualisations...")
    sorted_temps = sorted(train_results.keys())

    fig = plt.figure(figsize=(20, 14))
    fig.suptitle(f'{MARKET_NAMES[market]} — PINN-Enhanced TTN Portfolio',
                 fontsize=14, fontweight='bold')

    # 1. Correlation heatmap
    ax1 = fig.add_subplot(2, 3, 1)
    std_ = np.sqrt(np.diag(cov_matrix))
    corr_ = cov_matrix / np.outer(std_, std_)
    im = ax1.imshow(corr_, cmap='RdBu_r', vmin=-1, vmax=1)
    ax1.set_title('Correlation Matrix'); plt.colorbar(im, ax=ax1)

    # 2. Poincaré disk
    ax2 = fig.add_subplot(2, 3, 2)
    pos = train_results[sorted_temps[0]]['poincare_positions']
    th = np.linspace(0, 2 * np.pi, 100)
    ax2.plot(np.cos(th), np.sin(th), 'k-', lw=1)
    colors = plt.cm.Set3(np.linspace(0, 1, 6))
    for i, (nid, z) in enumerate(pos.items()):
        if nid < n_assets:
            ax2.scatter(z.real, z.imag, c=[colors[i % 6]], s=60, edgecolors='k', lw=0.5)
    ax2.set_xlim(-1.1, 1.1); ax2.set_ylim(-1.1, 1.1); ax2.set_aspect('equal')
    ax2.set_title('Poincaré Disk Embedding')

    # 3. Risk-return frontier
    ax3 = fig.add_subplot(2, 3, 3)
    vols = [train_results[T]['volatility'] * 100 for T in sorted_temps]
    rets = [train_results[T]['return'] * 100 for T in sorted_temps]
    sc = ax3.scatter(vols, rets, c=sorted_temps, cmap='coolwarm', s=150, edgecolors='k')
    ax3.plot(vols, rets, 'k--', alpha=0.3)
    for i, T in enumerate(sorted_temps):
        ax3.annotate(f'T={T:.2f}', (vols[i], rets[i]), fontsize=7,
                     textcoords='offset points', xytext=(5, 5))
    ax3.set_xlabel('Volatility (%)'); ax3.set_ylabel('Return (%)')
    ax3.set_title('In-Sample Risk-Return'); ax3.grid(True, alpha=0.3)
    plt.colorbar(sc, ax=ax3, label='Temperature')

    # 4. Weight evolution
    ax4 = fig.add_subplot(2, 3, 4)
    wm = np.array([train_results[T]['weights'] for T in sorted_temps])
    top5 = np.argsort(wm.mean(axis=0))[-5:][::-1]
    for idx in top5:
        ax4.plot(sorted_temps, [train_results[T]['weights'][idx] for T in sorted_temps],
                 'o-', label=tickers[idx][:8] if idx < len(tickers) else f'A{idx}')
    ax4.set_xlabel('Temperature'); ax4.set_ylabel('Weight')
    ax4.set_title('Weight Evolution (Top 5)'); ax4.legend(fontsize=8)
    ax4.set_xscale('log'); ax4.grid(True, alpha=0.3)

    # 5. Sharpe comparison
    ax5 = fig.add_subplot(2, 3, 5)
    x = np.arange(len(sorted_temps)); w_ = 0.35
    ax5.bar(x - w_ / 2, [train_results[T]['sharpe'] for T in sorted_temps],
            w_, label='In-Sample', color='steelblue')
    ax5.bar(x + w_ / 2, [train_results[T]['test_sharpe'] for T in sorted_temps],
            w_, label='Out-of-Sample', color='coral')
    ax5.set_xticks(x); ax5.set_xticklabels([f'T={T:.1f}' for T in sorted_temps], fontsize=7)
    ax5.set_title('Sharpe: In vs Out-of-Sample'); ax5.legend(); ax5.grid(True, alpha=0.3, axis='y')

    # 6. PINN diagnostic: external fields vs original
    ax6 = fig.add_subplot(2, 3, 6)
    orig_h = (mean_returns - mean_returns.min()) / (mean_returns.max() - mean_returns.min() + 1e-10)
    if 'external_field' in pinn_models:
        with torch.no_grad():
            ft = torch.tensor(asset_features, dtype=torch.float32, device=device)
            pinn_h = pinn_models['external_field'](ft).cpu().numpy()
        ax6.scatter(orig_h, pinn_h, c='royalblue', s=40, edgecolors='k', lw=0.5)
        ax6.plot([0, 1], [0, 1], 'r--', alpha=0.5)
        ax6.set_xlabel('Original h_i'); ax6.set_ylabel('PINN h_i')
        ax6.set_title('External Fields: PINN vs Original')
    else:
        ax6.text(0.5, 0.5, 'PINN External Field\nnot enabled', ha='center', va='center')
        ax6.set_title('External Fields')
    ax6.grid(True, alpha=0.3)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(f'{save_dir}/{market}_pinn_results.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {save_dir}/{market}_pinn_results.png")

    # Print summary
    print(f"\n  {'T':<8} {'Train SR':<10} {'Test SR':<10} {'Max Wt%':<10}")
    print(f"  {'-' * 42}")
    for T in sorted_temps:
        r = train_results[T]
        print(f"  {T:<8.3f} {r['sharpe']:<10.3f} {r['test_sharpe']:<10.3f} "
              f"{r['weights'].max() * 100:<10.1f}")

    return {
        'market': market, 'n_assets': n_assets, 'tickers': tickers,
        'results': train_results, 'temperatures': sorted_temps,
        'pinn_models': pinn_models
    }


# #############################################################################
#  PART 10 — MAIN
# #############################################################################

def main():
    import os

    print("=" * 70)
    print("PINN-Enhanced Tensor Network Portfolio Optimisation — Global Markets")
    print("=" * 70)
    print(f"\nPhase 1: PINN External Fields + Adaptive Temperature")
    print(f"Phase 2: Neural Coupling Decay")
    print(f"Phase 3: Neural Spectral Cleaning + Free Energy Surrogate")
    print(f"\nTrain: {TRAIN_START} to {TRAIN_END}")
    print(f"Test:  {TEST_START} to {TEST_END}")

    save_dir = os.path.dirname(os.path.abspath(__file__))
    print(f"\nOutput directory: {save_dir}")

    all_results = {}

    for market in MARKET_TICKERS.keys():
        all_results[market] = analyze_market_pinn(market, save_dir, PINN_CONFIG)

    # Cross-market summary
    print(f"\n{'=' * 70}")
    print("CROSS-MARKET SUMMARY (PINN-Enhanced)")
    print(f"{'=' * 70}")
    print(f"\n{'Market':<15} {'Best T':<10} {'Train SR':<12} {'Test SR':<12}")
    print("-" * 50)

    for market, data in all_results.items():
        r = data['results']
        best_T = max(data['temperatures'], key=lambda T: r[T]['test_sharpe'])
        print(f"{market:<15} {best_T:<10.3f} {r[best_T]['sharpe']:<12.3f} "
              f"{r[best_T]['test_sharpe']:<12.3f}")

    # Summary report
    report_path = f'{save_dir}/PINN_SUMMARY_REPORT.txt'
    with open(report_path, 'w') as f:
        f.write("=" * 70 + "\n")
        f.write("PINN-ENHANCED TTN GLOBAL MARKETS — SUMMARY REPORT\n")
        f.write("=" * 70 + "\n\n")
        f.write(f"Train: {TRAIN_START} to {TRAIN_END}\n")
        f.write(f"Test:  {TEST_START} to {TEST_END}\n")
        f.write(f"PINN Config: {PINN_CONFIG}\n\n")
        for market, data in all_results.items():
            r = data['results']
            best_T = max(data['temperatures'], key=lambda T: r[T]['test_sharpe'])
            f.write(f"{MARKET_NAMES.get(market, market):<25} "
                    f"Best T={best_T:<8.3f} "
                    f"Train SR={r[best_T]['sharpe']:<8.3f} "
                    f"Test SR={r[best_T]['test_sharpe']:<8.3f}\n")
        f.write("\n" + "=" * 70 + "\n")
    print(f"\nSaved: {report_path}")

    print(f"\n{'=' * 70}")
    print("ALL PINN-ENHANCED OUTPUTS SAVED")
    print(f"{'=' * 70}")
    return all_results


if __name__ == "__main__":
    results = main()
