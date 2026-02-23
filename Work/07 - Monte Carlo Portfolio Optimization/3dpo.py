import torch
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# ============================================================
# Device setup
# ============================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)
torch.manual_seed(42)

# ============================================================
# Parameters
# ============================================================
n_assets = 10
n_sets = 100              # number of random financial worlds
n_samples_mc = 150_000    # Monte Carlo portfolios per world

# Storage: [return, risk, sharpe, entropy]
observables = []

# ============================================================
# Generate random financial worlds and optimize
# ============================================================
for k in range(n_sets):

    # ----- Random expected returns -----
    mu = torch.empty(n_assets, device=device).uniform_(0.05, 0.20)

    # ----- Random positive-definite covariance -----
    A = torch.randn(n_assets, n_assets, device=device)
    Sigma = A @ A.T
    Sigma = Sigma / torch.max(torch.diag(Sigma))  # normalize scale

    # ----- Monte Carlo long-only portfolios -----
    W = torch.rand(n_samples_mc, n_assets, device=device)
    W = W / W.sum(dim=1, keepdim=True)

    # Portfolio metrics
    returns = W @ mu
    variances = torch.einsum("bi,ij,bj->b", W, Sigma, W)
    risk = torch.sqrt(variances + 1e-12)
    sharpe = returns / risk

    # Optimal portfolio
    best_idx = torch.argmax(sharpe)
    w_star = W[best_idx]

    # ----- Portfolio observables -----
    port_return = (w_star @ mu).item()
    port_risk = torch.sqrt(w_star @ Sigma @ w_star).item()
    port_sharpe = port_return / port_risk

    eps = 1e-12
    entropy = -(w_star * torch.log(w_star + eps)).sum().item()

    observables.append([
        port_return,
        port_risk,
        port_sharpe,
        entropy
    ])

    print(
        f"Set {k+1:03d} | "
        f"Return={port_return:.3f}  "
        f"Risk={port_risk:.3f}  "
        f"Sharpe={port_sharpe:.3f}  "
        f"Entropy={entropy:.3f}"
    )

# ============================================================
# Convert to NumPy
# ============================================================
X = np.array(observables)
print("\nObservable matrix shape:", X.shape)

# ============================================================
# Plot 1: Risk–Return (colored by entropy)
# ============================================================
plt.figure(figsize=(6, 5))
sc = plt.scatter(
    X[:, 1],        # Risk
    X[:, 0],        # Return
    c=X[:, 3],      # Entropy
    cmap="viridis",
    s=60,
    edgecolors="k"
)
plt.xlabel("Portfolio Risk")
plt.ylabel("Portfolio Return")
plt.title("Optimized Portfolios (Risk–Return)")
plt.colorbar(sc, label="Entropy (Diversification)")
plt.grid(True)
plt.tight_layout()
plt.show()

# ============================================================
# Plot 2: 3D Observable-Space Geometry (MAIN RESULT)
# ============================================================
fig = plt.figure(figsize=(8, 6))
ax = fig.add_subplot(111, projection="3d")

sc = ax.scatter(
    X[:, 1],        # Risk
    X[:, 0],        # Return
    X[:, 3],        # Entropy
    c=X[:, 2],      # Sharpe
    cmap="plasma",
    s=70,
    edgecolors="k"
)

ax.set_xlabel("Portfolio Risk")
ax.set_ylabel("Portfolio Return")
ax.set_zlabel("Portfolio Entropy")

fig.colorbar(sc, ax=ax, label="Sharpe Ratio")

ax.set_title("3D Geometry of Optimized Portfolios")
plt.tight_layout()
plt.show()
