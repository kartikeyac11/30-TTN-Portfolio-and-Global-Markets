import numpy as np

# -----------------------------
# 1. Problem parameters
# -----------------------------
np.random.seed(42)

N = 8          # number of assets
K = 4          # bits per asset (resolution)
lam = 0.7      # risk aversion (0 = return only, 1 = risk only)

# -----------------------------
# 2. Random returns & covariance
# -----------------------------
mu = np.random.uniform(0.05, 0.20, size=N)

A = np.random.randn(N, N)
Sigma = A @ A.T
Sigma /= np.max(np.abs(Sigma))  # normalize for numerical stability

# -----------------------------
# 3. Binary weight encoding
# -----------------------------
num_bits = N * K

def bit_index(i, k):
    return i * K + k

# -----------------------------
# 4. Build QUBO matrix
# -----------------------------
Q = np.zeros((num_bits, num_bits))

# Quadratic risk term
for i in range(N):
    for j in range(N):
        for k in range(K):
            for l in range(K):
                idx1 = bit_index(i, k)
                idx2 = bit_index(j, l)
                Q[idx1, idx2] += (
                    lam * Sigma[i, j] * (2**-(k+1)) * (2**-(l+1))
                )

# Linear return term
for i in range(N):
    for k in range(K):
        idx = bit_index(i, k)
        Q[idx, idx] -= (1 - lam) * mu[i] * (2**-(k+1))

# Budget constraint penalty: (sum w_i - 1)^2
gamma = 10.0
for i in range(N):
    for j in range(N):
        for k in range(K):
            for l in range(K):
                idx1 = bit_index(i, k)
                idx2 = bit_index(j, l)
                Q[idx1, idx2] += gamma * (2**-(k+1)) * (2**-(l+1))

for i in range(N):
    for k in range(K):
        idx = bit_index(i, k)
        Q[idx, idx] -= 2 * gamma * (2**-(k+1))

# -----------------------------
# 5. Ising-style simulated annealing
# -----------------------------
def energy(b, Q):
    return b @ Q @ b

def simulated_annealing(Q, steps=50000, T0=5.0, Tf=1e-3):
    n = Q.shape[0]
    b = np.random.randint(0, 2, size=n)
    E = energy(b, Q)

    for t in range(steps):
        T = T0 * (Tf / T0) ** (t / steps)
        i = np.random.randint(n)

        b_new = b.copy()
        b_new[i] ^= 1
        E_new = energy(b_new, Q)

        if E_new < E or np.random.rand() < np.exp((E - E_new) / T):
            b, E = b_new, E_new

    return b

b_opt = simulated_annealing(Q)

# -----------------------------
# 6. Decode spins → weights
# -----------------------------
weights = np.zeros(N)
for i in range(N):
    for k in range(K):
        weights[i] += b_opt[bit_index(i, k)] * 2**-(k+1)

weights /= np.sum(weights)

# -----------------------------
# 7. Output
# -----------------------------
print("\nExpected Returns:")
print(np.round(mu, 3))

print("\nCovariance Matrix:")
print(np.round(Sigma, 3))

print("\nOptimized Portfolio Weights:")
for i, w in enumerate(weights):
    print(f"Asset {i+1}: {w:.3f}")

print("\nSum of weights:", round(np.sum(weights), 6))
