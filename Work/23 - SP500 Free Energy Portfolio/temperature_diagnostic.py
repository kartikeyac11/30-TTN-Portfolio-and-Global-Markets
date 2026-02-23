"""
TEMPERATURE DIAGNOSTIC

Shows exactly what happens at each temperature:
- Weight distribution
- Entropy
- Top holdings
- Why results look the way they do
"""

import numpy as np
import matplotlib.pyplot as plt

# Simple demonstration without external data
np.random.seed(42)

N = 10  # 10 assets for clarity
asset_names = ['NVDA', 'LLY', 'AAPL', 'MSFT', 'GOOGL', 'JPM', 'XOM', 'PG', 'KO', 'VZ']

# Simulated expected returns (annualized %)
mu = np.array([80, 60, 25, 20, 15, 12, 10, 8, 5, 3])  # NVDA highest, VZ lowest

# Simulated local field (return + geometry alignment)
# For simplicity: h_i = mu_i (normalized)
h = mu / np.std(mu)

print("=" * 70)
print("  TEMPERATURE DIAGNOSTIC: Understanding Softmax Weights")
print("=" * 70)

print("\n[1] ASSET LOCAL FIELDS (h_i = normalized returns)")
print("-" * 50)
for i, (name, hi) in enumerate(zip(asset_names, h)):
    print(f"    {name}: h = {hi:.2f}")

print("\n[2] SOFTMAX FORMULA")
print("-" * 50)
print("    w_i = exp(beta * h_i) / Sum_j exp(beta * h_j)")
print("    where beta = 1/T")
print()
print("    At low T (beta large):  exp(beta * h_max) >> exp(beta * h_others)")
print("    At high T (beta small): exp(beta * h_i) ~ 1 for all i")

# Temperature sweep
temperatures = [0.01, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 100.0]

print("\n[3] WEIGHT DISTRIBUTIONS AT DIFFERENT TEMPERATURES")
print("=" * 70)

results = {}
for T in temperatures:
    beta = 1.0 / T
    
    # Compute softmax weights
    logits = beta * h
    logits_shifted = logits - np.max(logits)  # Numerical stability
    exp_logits = np.exp(logits_shifted)
    weights = exp_logits / np.sum(exp_logits)
    
    # Entropy
    w_safe = np.maximum(weights, 1e-10)
    entropy = -np.sum(weights * np.log(w_safe))
    max_entropy = np.log(N)
    
    # Expected return
    mu_portfolio = np.sum(weights * mu)
    
    results[T] = {
        'weights': weights,
        'entropy': entropy,
        'mu': mu_portfolio
    }
    
    print(f"\nT = {T}, beta = {beta:.2f}")
    print(f"  Entropy: {entropy:.3f} / {max_entropy:.3f} (max)")
    print(f"  Expected Return: {mu_portfolio:.1f}%")
    print(f"  Weights:")
    
    # Sort by weight
    sorted_idx = np.argsort(weights)[::-1]
    for idx in sorted_idx:
        bar = '#' * int(weights[idx] * 50)
        print(f"    {asset_names[idx]:6s}: {weights[idx]:6.3f} {bar}")

print("\n" + "=" * 70)
print("  KEY INSIGHT")
print("=" * 70)
print("""
The problem with our earlier results:

When h_i values are VERY different (NVDA has 80% return vs VZ at 3%),
even at "moderate" temperatures like T=1 or T=5, the softmax still
concentrates heavily on the top asset.

The "temperature transition" happens at a SCALE that depends on the
SPREAD of h_i values:

    Effective temperature scale ~ std(h_i)

If std(h) = 25 (large spread), you need T >> 25 to see uniform weights.
If std(h) = 1 (normalized), T ~ 1 gives meaningful variation.

THIS IS WHY we saw similar results at T=0.1 through T=5:
The spread in returns was so large that all these temperatures
were effectively "low temperature" (concentrated).
""")

# Visualization
fig, axes = plt.subplots(2, 4, figsize=(16, 8), facecolor='#080810')

for idx, T in enumerate(temperatures):
    ax = axes[idx // 4, idx % 4]
    ax.set_facecolor('#080810')
    
    weights = results[T]['weights']
    colors = plt.cm.coolwarm(np.linspace(0, 1, N))
    
    ax.barh(asset_names, weights, color=colors)
    ax.set_xlim(0, 1)
    ax.set_title(f'T = {T}\nH = {results[T]["entropy"]:.2f}', 
                 fontsize=12, color='white', fontweight='bold')
    ax.tick_params(colors='white', labelsize=9)
    ax.spines['bottom'].set_color('#4a6fa5')
    ax.spines['left'].set_color('#4a6fa5')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.invert_yaxis()

fig.suptitle('WEIGHT DISTRIBUTION vs TEMPERATURE\n'
             'Notice: Real diversification only at very high T', 
             fontsize=14, color='white', fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(r'C:\Users\Admin\Downloads\Market_plots\temperature_diagnostic.png', 
            dpi=150, bbox_inches='tight', facecolor='#080810')
plt.close()

print("\n[4] SAVED: temperature_diagnostic.png")

# Show the math explicitly
print("\n" + "=" * 70)
print("  EXPLICIT CALCULATION FOR T=1")
print("=" * 70)

T = 1.0
beta = 1.0 / T
print(f"\nbeta = 1/T = {beta}")
print(f"\nLocal fields h_i:")
for name, hi in zip(asset_names, h):
    print(f"  {name}: h = {hi:.3f}")

print(f"\nExp(beta * h_i):")
exp_vals = np.exp(beta * h)
for name, ev in zip(asset_names, exp_vals):
    print(f"  {name}: exp(beta*h) = {ev:.3f}")

print(f"\nSum = {np.sum(exp_vals):.3f}")

print(f"\nWeights = exp(beta*h) / Sum:")
weights = exp_vals / np.sum(exp_vals)
for name, w in zip(asset_names, weights):
    print(f"  {name}: w = {w:.4f} = {w*100:.2f}%")

print("\n" + "=" * 70)
print("  THE FIX: NORMALIZE h_i TO UNIT SCALE")
print("=" * 70)

# Normalize h to have std=1
h_normalized = (h - np.mean(h)) / np.std(h)

print("\nNormalized local fields (mean=0, std=1):")
for name, hi in zip(asset_names, h_normalized):
    print(f"  {name}: h = {hi:.3f}")

print("\nNow temperature T=1 is meaningful!")
print("\nWeights at different T with normalized h:")

for T in [0.5, 1.0, 2.0, 5.0]:
    beta = 1.0 / T
    logits = beta * h_normalized
    logits_shifted = logits - np.max(logits)
    exp_logits = np.exp(logits_shifted)
    weights = exp_logits / np.sum(exp_logits)
    
    entropy = -np.sum(weights * np.log(np.maximum(weights, 1e-10)))
    
    print(f"\n  T={T}: Entropy={entropy:.2f}")
    sorted_idx = np.argsort(weights)[::-1][:3]
    for idx in sorted_idx:
        print(f"    {asset_names[idx]}: {weights[idx]*100:.1f}%")

print("\n" + "=" * 70)
