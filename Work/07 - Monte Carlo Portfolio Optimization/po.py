import torch

# ============================================================
# Device setup
# ============================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

torch.manual_seed(42)

# ============================================================
# Problem parameters
# ============================================================
n_assets = 10
n_samples = 500_000   # Monte Carlo samples (GPU-friendly)

# ============================================================
# Random expected returns
# ============================================================
mu = torch.empty(n_assets, device=device).uniform_(0.05, 0.20)

# ============================================================
# Random positive-definite covariance matrix
# ============================================================
A = torch.randn(n_assets, n_assets, device=device)
Sigma = A @ A.T

# Normalize scale (numerical stability / realism)
Sigma = Sigma / torch.max(torch.diag(Sigma))

# ============================================================
# -------- Analytic (Unconstrained) Markowitz Solution --------
# ============================================================
Sigma_inv = torch.linalg.inv(Sigma)
w_analytic = Sigma_inv @ mu
w_analytic = w_analytic / w_analytic.sum()

analytic_return = w_analytic @ mu
analytic_risk = torch.sqrt(w_analytic @ Sigma @ w_analytic)
analytic_sharpe = analytic_return / analytic_risk

# ============================================================
# -------- Monte Carlo (Long-only) Optimization ---------------
# ============================================================
# Sample random portfolios on the simplex
W = torch.rand(n_samples, n_assets, device=device)
W = W / W.sum(dim=1, keepdim=True)

# Portfolio returns
portfolio_returns = W @ mu

# Portfolio risks (quadratic form)
portfolio_variances = torch.einsum("bi,ij,bj->b", W, Sigma, W)
portfolio_risk = torch.sqrt(portfolio_variances + 1e-12)

# Sharpe ratios
sharpe = portfolio_returns / portfolio_risk

# Best portfolio
best_idx = torch.argmax(sharpe)
w_mc = W[best_idx]

mc_return = w_mc @ mu
mc_risk = torch.sqrt(w_mc @ Sigma @ w_mc)
mc_sharpe = sharpe[best_idx]

# ============================================================
# Results
# ============================================================
print("\n==================== ASSET DATA ====================")
print("Expected returns (mu):")
print(mu.cpu().numpy())

print("\n================ ANALYTIC SOLUTION =================")
print("Weights (may include negatives):")
print(w_analytic.cpu().numpy())
print("Return:", analytic_return.item())
print("Risk:", analytic_risk.item())
print("Sharpe:", analytic_sharpe.item())

print("\n============= MONTE CARLO (LONG-ONLY) ===============")
print("Weights (long-only, sum to 1):")
print(w_mc.cpu().numpy())
print("Return:", mc_return.item())
print("Risk:", mc_risk.item())
print("Sharpe:", mc_sharpe.item())

print("\n====================================================")
