# =========================================================
# Hierarchical Parity Tree Clustering
# PyTorch + CUDA | Safe & Correct GPU Usage
# =========================================================

import time
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.cluster.hierarchy import linkage, dendrogram
from scipy.spatial.distance import squareform

# ---------------------------------------------------------
# 1. Runtime Input & Device
# ---------------------------------------------------------
n = int(input("Enter number of variables (n): "))

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"\nUsing device: {device}")
print(f"Running hierarchical clustering for n = {n}\n")

torch.manual_seed(42)
if device.type == "cuda":
    torch.cuda.manual_seed_all(42)

start_time = time.time()

# ---------------------------------------------------------
# 2. Generate Covariance Matrix (GPU)
# ---------------------------------------------------------
A = torch.rand(n, n, device=device)
cov_matrix = A @ A.T
cov_matrix = cov_matrix / cov_matrix.max()

print("✔ Covariance matrix generated on GPU")

# ---------------------------------------------------------
# 3. Optional Visualization (CPU, small n)
# ---------------------------------------------------------
if n <= 200:
    cov_np = cov_matrix.detach().cpu().numpy()

    plt.figure(figsize=(6, 5))
    sns.heatmap(cov_np, cmap="coolwarm")
    plt.title("Original Covariance Matrix")
    plt.tight_layout()
    plt.show()
else:
    print("ℹ Skipping original heatmap (n too large)")

# ---------------------------------------------------------
# 4. Hierarchical Clustering (CPU — unavoidable)
# ---------------------------------------------------------
print("⏳ Performing hierarchical clustering (CPU)...")

cov_cpu = cov_matrix.detach().cpu().numpy()
distance_matrix = 1.0 - cov_cpu
condensed_dist = squareform(distance_matrix, checks=False)

Z = linkage(condensed_dist, method="ward")

print("✔ Hierarchical clustering completed")

# ---------------------------------------------------------
# 5. Dendrogram (small n only)
# ---------------------------------------------------------
if n <= 200:
    plt.figure(figsize=(8, 4))
    dendrogram(Z)
    plt.title("Hierarchical Parity Tree Structure")
    plt.tight_layout()
    plt.show()
else:
    print("ℹ Skipping dendrogram (n too large)")

# ---------------------------------------------------------
# 6. Reorder Covariance Matrix (Back to GPU)
# ---------------------------------------------------------
order = dendrogram(Z, no_plot=True)["leaves"]
order_t = torch.tensor(order, device=device)

clustered_cov = cov_matrix[order_t][:, order_t]

print("✔ Covariance matrix reordered on GPU")

# ---------------------------------------------------------
# 7. Clustered Matrix Visualization
# ---------------------------------------------------------
if n <= 200:
    clustered_np = clustered_cov.detach().cpu().numpy()

    plt.figure(figsize=(6, 5))
    sns.heatmap(clustered_np, cmap="coolwarm")
    plt.title("Clustered Covariance Matrix")
    plt.tight_layout()
    plt.show()
else:
    clustered_np = clustered_cov[:100, :100].detach().cpu().numpy()

    plt.figure(figsize=(5, 4))
    sns.heatmap(clustered_np, cmap="coolwarm")
    plt.title("Clustered Covariance (Top-left 100 × 100)")
    plt.tight_layout()
    plt.show()

# ---------------------------------------------------------
# 8. Metrics (GPU)
# ---------------------------------------------------------
block_energy = torch.sum(torch.abs(clustered_cov))
elapsed_time = time.time() - start_time

print("\n===== METRICS =====")
print(f"Matrix size               : {n} × {n}")
print(f"Mean interaction strength : {cov_matrix.mean().item():.6f}")
print(f"Max interaction strength  : {cov_matrix.max().item():.6f}")
print(f"Min interaction strength  : {cov_matrix.min().item():.6f}")
print(f"Total interaction energy  : {block_energy.item():.6f}")
print(f"Total runtime (seconds)   : {elapsed_time:.2f}")

print("\n✔ Finished successfully")
