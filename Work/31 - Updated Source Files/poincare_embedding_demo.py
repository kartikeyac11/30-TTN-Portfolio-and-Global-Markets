"""
Poincaré Disk Embedding Demo
==============================
Simulates the tree embedding process from ttn_global_markets.py
with a small 8-asset example, visualises every step.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy.cluster.hierarchy import linkage, to_tree
from scipy.spatial.distance import squareform

# ── 1. Create 8 fake assets with sector structure ──────────────
np.random.seed(42)
n_assets = 8
asset_names = ['AAPL', 'MSFT', 'GOOGL', 'JPM',   # Tech, Tech, Tech, Finance
               'GS',   'XOM',  'CVX',   'JNJ']    # Finance, Energy, Energy, Health
sectors      = [0, 0, 0, 1, 1, 2, 2, 3]
sector_names = {0: 'Tech', 1: 'Finance', 2: 'Energy', 3: 'Health'}
sector_colors = {0: '#2196F3', 1: '#FF9800', 2: '#4CAF50', 3: '#E91E63'}

# Build a correlation matrix reflecting sector structure
corr = np.eye(n_assets)
for i in range(n_assets):
    for j in range(i + 1, n_assets):
        if sectors[i] == sectors[j]:
            corr[i, j] = corr[j, i] = 0.7 + 0.2 * np.random.rand()
        else:
            corr[i, j] = corr[j, i] = 0.1 + 0.2 * np.random.rand()

print("Correlation matrix:")
print(np.round(corr, 2))

# ── 2. Distance + Ward clustering ──────────────────────────────
dist = np.sqrt(np.clip((1 - corr) / 2, 0, 1))
np.fill_diagonal(dist, 0)
dist = (dist + dist.T) / 2

Z = linkage(squareform(dist), method='ward')
print("\nLinkage matrix (left, right, distance, count):")
for row in Z:
    print(f"  merge({int(row[0])}, {int(row[1])})  dist={row[2]:.3f}  size={int(row[3])}")

# ── 3. Poincaré embedding (step by step) ───────────────────────
tree_root = to_tree(Z)
positions = {}        # leaf_id -> complex position
embed_log = []        # log every recursive call for visualisation

INIT_RADIUS = 0.3
RADIUS_STEP = 0.1
MAX_RADIUS  = 0.95
LEAF_FACTOR = 0.8


def embed_node(node, radius, angle_start, angle_end, depth=0):
    """Recursively embed the dendrogram into the Poincaré disk."""

    if node.is_leaf():
        angle = (angle_start + angle_end) / 2
        r = radius * LEAF_FACTOR
        z = complex(r * np.cos(angle), r * np.sin(angle))
        positions[node.id] = z

        embed_log.append({
            'type': 'leaf',
            'id': node.id,
            'name': asset_names[node.id],
            'sector': sector_names[sectors[node.id]],
            'depth': depth,
            'radius': r,
            'angle_deg': np.degrees(angle),
            'span_deg': np.degrees(angle_end - angle_start),
            'z': z,
        })
    else:
        left_count  = node.left.get_count()
        right_count = node.right.get_count()
        total = left_count + right_count
        left_span  = (angle_end - angle_start) * left_count / total
        right_span = (angle_end - angle_start) * right_count / total
        new_radius = min(MAX_RADIUS, radius + RADIUS_STEP)

        embed_log.append({
            'type': 'split',
            'depth': depth,
            'radius': radius,
            'new_radius': new_radius,
            'angle_start_deg': np.degrees(angle_start),
            'angle_end_deg': np.degrees(angle_end),
            'left_count': left_count,
            'right_count': right_count,
            'left_span_deg': np.degrees(left_span),
            'right_span_deg': np.degrees(right_span),
        })

        embed_node(node.left,  new_radius, angle_start,              angle_start + left_span, depth + 1)
        embed_node(node.right, new_radius, angle_start + left_span,  angle_end,               depth + 1)


embed_node(tree_root, INIT_RADIUS, 0, 2 * np.pi)

# ── 4. Print the step-by-step log ──────────────────────────────
print("\n" + "=" * 65)
print("EMBEDDING LOG  (step by step)")
print("=" * 65)

for step in embed_log:
    if step['type'] == 'split':
        print(f"\n[depth {step['depth']}] SPLIT  "
              f"arc=[{step['angle_start_deg']:.1f}°, {step['angle_end_deg']:.1f}°]  "
              f"r={step['radius']:.2f} -> {step['new_radius']:.2f}")
        print(f"    left  ({step['left_count']} leaves) gets {step['left_span_deg']:.1f}° of arc")
        print(f"    right ({step['right_count']} leaves) gets {step['right_span_deg']:.1f}° of arc")
    else:
        print(f"  [depth {step['depth']}] LEAF  {step['name']:>5s} ({step['sector']})  "
              f"angle={step['angle_deg']:.1f}°  r={step['radius']:.3f}  "
              f"z=({step['z'].real:+.3f}{step['z'].imag:+.3f}j)  "
              f"arc width={step['span_deg']:.1f}°")

# ── 5. Compute hyperbolic distances ────────────────────────────
def hyperbolic_distance(z1, z2):
    num   = abs(z1 - z2) ** 2
    denom = (1 - abs(z1) ** 2) * (1 - abs(z2) ** 2)
    arg   = 1 + 2 * num / (denom + 1e-10)
    return np.arccosh(max(1.0, arg))


print("\n" + "=" * 65)
print("PAIRWISE HYPERBOLIC DISTANCES")
print("=" * 65)
print(f"{'':>8s}", end='')
for name in asset_names:
    print(f"{name:>8s}", end='')
print()

for i in range(n_assets):
    print(f"{asset_names[i]:>8s}", end='')
    for j in range(n_assets):
        d = hyperbolic_distance(positions[i], positions[j])
        print(f"{d:8.2f}", end='')
    print()

ALPHA = 0.5
print(f"\nCoupling J = exp(-{ALPHA} * d_H):")
print(f"{'':>8s}", end='')
for name in asset_names:
    print(f"{name:>8s}", end='')
print()
for i in range(n_assets):
    print(f"{asset_names[i]:>8s}", end='')
    for j in range(n_assets):
        d = hyperbolic_distance(positions[i], positions[j])
        J = np.exp(-ALPHA * d)
        print(f"{J:8.3f}", end='')
    print()

# ── 6. Visualise ───────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(20, 6.5))

# --- Panel A: Correlation matrix ---
ax = axes[0]
im = ax.imshow(corr, cmap='RdBu_r', vmin=-1, vmax=1)
ax.set_xticks(range(n_assets))
ax.set_xticklabels(asset_names, rotation=45, ha='right', fontsize=9)
ax.set_yticks(range(n_assets))
ax.set_yticklabels(asset_names, fontsize=9)
ax.set_title('A) Correlation Matrix', fontsize=13, fontweight='bold')
plt.colorbar(im, ax=ax, fraction=0.046)

# --- Panel B: Poincaré disk embedding ---
ax = axes[1]
theta_circle = np.linspace(0, 2 * np.pi, 200)
ax.plot(np.cos(theta_circle), np.sin(theta_circle), 'k-', linewidth=1.5)

# Draw concentric reference circles
for r_ref in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
    ax.plot(r_ref * np.cos(theta_circle), r_ref * np.sin(theta_circle),
            color='gray', linewidth=0.3, linestyle='--', alpha=0.4)

# Plot each leaf
for i in range(n_assets):
    z = positions[i]
    color = sector_colors[sectors[i]]
    ax.scatter(z.real, z.imag, c=color, s=140, edgecolors='black',
               linewidth=0.8, zorder=5)
    ax.annotate(asset_names[i], (z.real, z.imag),
                textcoords='offset points', xytext=(8, 6),
                fontsize=9, fontweight='bold')

# Draw lines between same-sector pairs
for i in range(n_assets):
    for j in range(i + 1, n_assets):
        if sectors[i] == sectors[j]:
            z1, z2 = positions[i], positions[j]
            ax.plot([z1.real, z2.real], [z1.imag, z2.imag],
                    color=sector_colors[sectors[i]], linewidth=1.2, alpha=0.4)

# Legend
handles = [mpatches.Patch(color=sector_colors[s], label=sector_names[s]) for s in sorted(sector_colors)]
ax.legend(handles=handles, loc='lower left', fontsize=8, framealpha=0.9)

ax.set_xlim(-1.15, 1.15)
ax.set_ylim(-1.15, 1.15)
ax.set_aspect('equal')
ax.set_title('B) Poincaré Disk Embedding', fontsize=13, fontweight='bold')
ax.set_xlabel('Re(z)')
ax.set_ylabel('Im(z)')
ax.axhline(0, color='gray', linewidth=0.3)
ax.axvline(0, color='gray', linewidth=0.3)

# --- Panel C: Coupling strengths J = exp(-alpha * d_H) ---
ax = axes[2]
J_matrix = np.zeros((n_assets, n_assets))
for i in range(n_assets):
    for j in range(n_assets):
        d = hyperbolic_distance(positions[i], positions[j])
        J_matrix[i, j] = np.exp(-ALPHA * d)

im2 = ax.imshow(J_matrix, cmap='YlOrRd', vmin=0, vmax=1)
ax.set_xticks(range(n_assets))
ax.set_xticklabels(asset_names, rotation=45, ha='right', fontsize=9)
ax.set_yticks(range(n_assets))
ax.set_yticklabels(asset_names, fontsize=9)
ax.set_title(r'C) Coupling $J = e^{-\alpha\, d_{\mathbb{H}}}$',
             fontsize=13, fontweight='bold')
plt.colorbar(im2, ax=ax, fraction=0.046)

plt.tight_layout()
save_path = 'C:/Users/Admin/Downloads/poincare_embedding_demo.png'
plt.savefig(save_path, dpi=150, bbox_inches='tight')
plt.show()
print(f"\nFigure saved to: {save_path}")
