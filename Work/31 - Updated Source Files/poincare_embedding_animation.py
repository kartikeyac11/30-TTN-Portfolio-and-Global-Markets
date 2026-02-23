"""
Poincaré Disk Embedding — Animated Step-by-Step
=================================================
Shows the tree embedding process one step at a time:
  1. Draw the empty Poincaré disk
  2. Show the angular arc split at each internal node
  3. Place each leaf as it is embedded
  4. Draw coupling lines at the end

Saves to: poincare_embedding_animation.gif
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import Arc, Wedge
from matplotlib.animation import FuncAnimation, PillowWriter
from scipy.cluster.hierarchy import linkage, to_tree
from scipy.spatial.distance import squareform

# ── 1. Setup: 8 assets, 4 sectors ──────────────────────────────
np.random.seed(42)
n_assets = 8
asset_names = ['AAPL', 'MSFT', 'GOOGL', 'JPM', 'GS', 'XOM', 'CVX', 'JNJ']
sectors      = [0, 0, 0, 1, 1, 2, 2, 3]
sector_names = {0: 'Tech', 1: 'Finance', 2: 'Energy', 3: 'Health'}
sector_colors = {0: '#2196F3', 1: '#FF9800', 2: '#4CAF50', 3: '#E91E63'}

# Correlation matrix with sector structure
corr = np.eye(n_assets)
for i in range(n_assets):
    for j in range(i + 1, n_assets):
        if sectors[i] == sectors[j]:
            corr[i, j] = corr[j, i] = 0.7 + 0.2 * np.random.rand()
        else:
            corr[i, j] = corr[j, i] = 0.1 + 0.2 * np.random.rand()

# Distance + Ward clustering
dist = np.sqrt(np.clip((1 - corr) / 2, 0, 1))
np.fill_diagonal(dist, 0)
dist = (dist + dist.T) / 2
Z = linkage(squareform(dist), method='ward')
tree_root = to_tree(Z)

# ── 2. Collect embedding steps ──────────────────────────────────
INIT_RADIUS = 0.3
RADIUS_STEP = 0.1
MAX_RADIUS  = 0.95
LEAF_FACTOR = 0.8

frames = []   # Each frame is a dict describing what to draw

# Frame 0: empty disk
frames.append({'action': 'init', 'text': 'Empty Poincaré disk $\\mathbb{D}$'})


def embed_node(node, radius, angle_start, angle_end, depth=0):
    if node.is_leaf():
        angle = (angle_start + angle_end) / 2
        r = radius * LEAF_FACTOR
        z = complex(r * np.cos(angle), r * np.sin(angle))

        frames.append({
            'action': 'leaf',
            'id': node.id,
            'name': asset_names[node.id],
            'sector': sectors[node.id],
            'z': z,
            'radius': r,
            'angle': angle,
            'arc_start': angle_start,
            'arc_end': angle_end,
            'depth': depth,
            'text': (f'Place leaf: {asset_names[node.id]} '
                     f'({sector_names[sectors[node.id]]})\n'
                     f'depth={depth}  r={r:.2f}  '
                     f'θ={np.degrees(angle):.0f}°  '
                     f'arc=[{np.degrees(angle_start):.0f}°–{np.degrees(angle_end):.0f}°]'),
        })
    else:
        left_count  = node.left.get_count()
        right_count = node.right.get_count()
        total = left_count + right_count
        left_span  = (angle_end - angle_start) * left_count / total
        new_radius = min(MAX_RADIUS, radius + RADIUS_STEP)

        frames.append({
            'action': 'split',
            'radius': new_radius,
            'arc_start': angle_start,
            'arc_mid': angle_start + left_span,
            'arc_end': angle_end,
            'left_count': left_count,
            'right_count': right_count,
            'depth': depth,
            'text': (f'Split arc [{np.degrees(angle_start):.0f}°–{np.degrees(angle_end):.0f}°] '
                     f'at depth {depth}\n'
                     f'Left ({left_count} leaves) → '
                     f'[{np.degrees(angle_start):.0f}°–{np.degrees(angle_start + left_span):.0f}°]   '
                     f'Right ({right_count} leaves) → '
                     f'[{np.degrees(angle_start + left_span):.0f}°–{np.degrees(angle_end):.0f}°]\n'
                     f'Radius: {radius:.2f} → {new_radius:.2f}'),
        })

        embed_node(node.left,  new_radius, angle_start,             angle_start + left_span, depth + 1)
        embed_node(node.right, new_radius, angle_start + left_span, angle_end,               depth + 1)


embed_node(tree_root, INIT_RADIUS, 0, 2 * np.pi)

# Final frame: show couplings
frames.append({'action': 'couplings', 'text': 'Final: coupling lines $J = e^{-\\alpha\\, d_{\\mathbb{H}}}$'})

# ── 3. Build the animation ──────────────────────────────────────
fig, ax = plt.subplots(figsize=(9, 9))
placed_leaves = {}          # id -> z  (accumulated)
drawn_arcs = []             # (start, end, radius, color) accumulated
split_colors = ['#E8EAF6', '#FFF3E0', '#E8F5E9', '#FCE4EC',
                '#F3E5F5', '#E0F7FA', '#FFF8E1', '#EFEBE9',
                '#E1F5FE', '#F1F8E9', '#FBE9E7', '#EDE7F6']
split_idx = [0]


def draw_frame(frame_num):
    ax.clear()

    # ── Disk boundary + grid ──
    theta_c = np.linspace(0, 2 * np.pi, 300)
    ax.plot(np.cos(theta_c), np.sin(theta_c), 'k-', linewidth=2)
    for r_ref in [0.2, 0.4, 0.6, 0.8]:
        ax.plot(r_ref * np.cos(theta_c), r_ref * np.sin(theta_c),
                color='gray', linewidth=0.3, linestyle=':', alpha=0.35)
    ax.axhline(0, color='gray', linewidth=0.2, alpha=0.3)
    ax.axvline(0, color='gray', linewidth=0.2, alpha=0.3)

    frame = frames[frame_num]

    # Accumulate state
    if frame['action'] == 'leaf':
        placed_leaves[frame['id']] = frame
    elif frame['action'] == 'split':
        c = split_colors[split_idx[0] % len(split_colors)]
        split_idx[0] += 1
        drawn_arcs.append((frame['arc_start'], frame['arc_mid'], frame['radius'], '#4FC3F7'))
        drawn_arcs.append((frame['arc_mid'], frame['arc_end'], frame['radius'], '#FFB74D'))

    # ── Draw accumulated arc wedges ──
    for (a_start, a_end, r, color) in drawn_arcs:
        wedge = Wedge((0, 0), r, np.degrees(a_start), np.degrees(a_end),
                       width=0.02, facecolor=color, edgecolor='none', alpha=0.4, zorder=1)
        ax.add_patch(wedge)
        # Small ticks at arc boundaries
        for a in [a_start, a_end]:
            x0, y0 = (r - 0.03) * np.cos(a), (r - 0.03) * np.sin(a)
            x1, y1 = (r + 0.03) * np.cos(a), (r + 0.03) * np.sin(a)
            ax.plot([x0, x1], [y0, y1], color='gray', linewidth=0.8, alpha=0.6)

    # ── Highlight current split arc ──
    if frame['action'] == 'split':
        r = frame['radius']
        # Left arc (blue)
        n_pts = 60
        th_left = np.linspace(frame['arc_start'], frame['arc_mid'], n_pts)
        ax.plot(r * np.cos(th_left), r * np.sin(th_left),
                color='#1565C0', linewidth=3, alpha=0.9, zorder=3)
        # Right arc (orange)
        th_right = np.linspace(frame['arc_mid'], frame['arc_end'], n_pts)
        ax.plot(r * np.cos(th_right), r * np.sin(th_right),
                color='#E65100', linewidth=3, alpha=0.9, zorder=3)
        # Divider line
        xm, ym = r * np.cos(frame['arc_mid']), r * np.sin(frame['arc_mid'])
        ax.plot([0, xm], [0, ym], color='red', linewidth=1.5, linestyle='--', alpha=0.7, zorder=2)
        ax.scatter([xm], [ym], color='red', s=40, zorder=4)

    # ── Draw all placed leaves ──
    for lid, lf in placed_leaves.items():
        z = lf['z']
        color = sector_colors[lf['sector']]
        ax.scatter(z.real, z.imag, c=color, s=180, edgecolors='black',
                   linewidth=1, zorder=6)
        ax.annotate(lf['name'], (z.real, z.imag),
                    textcoords='offset points', xytext=(10, 8),
                    fontsize=10, fontweight='bold', zorder=7,
                    bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='gray', alpha=0.85))

    # ── Highlight the leaf being placed this frame ──
    if frame['action'] == 'leaf':
        z = frame['z']
        # Pulsing ring
        ax.scatter(z.real, z.imag, s=500, facecolors='none',
                   edgecolors='gold', linewidth=3, zorder=5)
        # Arrow from origin to leaf
        ax.annotate('', xy=(z.real, z.imag), xytext=(0, 0),
                    arrowprops=dict(arrowstyle='->', color='gold',
                                    linewidth=2, linestyle='--'))

    # ── Final frame: draw coupling lines ──
    if frame['action'] == 'couplings':
        ALPHA = 0.5
        for i in placed_leaves:
            for j in placed_leaves:
                if i < j:
                    z1 = placed_leaves[i]['z']
                    z2 = placed_leaves[j]['z']
                    num   = abs(z1 - z2) ** 2
                    denom = (1 - abs(z1)**2) * (1 - abs(z2)**2)
                    arg   = 1 + 2 * num / (denom + 1e-10)
                    d_h   = np.arccosh(max(1.0, arg))
                    J     = np.exp(-ALPHA * d_h)
                    if J > 0.45:
                        ax.plot([z1.real, z2.real], [z1.imag, z2.imag],
                                color='black', linewidth=2.5 * J, alpha=J,
                                zorder=2)

    # ── Legend ──
    handles = [mpatches.Patch(color=sector_colors[s], label=sector_names[s])
               for s in sorted(sector_colors)]
    ax.legend(handles=handles, loc='lower left', fontsize=10, framealpha=0.9)

    # ── Title / subtitle ──
    ax.set_title('Poincaré Disk Embedding — Step by Step',
                 fontsize=15, fontweight='bold', pad=15)
    ax.text(0, -1.25, frame['text'], ha='center', va='top',
            fontsize=11, fontstyle='italic',
            bbox=dict(boxstyle='round,pad=0.4', fc='lightyellow', ec='gray', alpha=0.95))

    # Step counter
    ax.text(0.98, 0.98, f'Step {frame_num}/{len(frames)-1}',
            transform=ax.transAxes, ha='right', va='top',
            fontsize=10, fontweight='bold',
            bbox=dict(boxstyle='round', fc='white', ec='gray'))

    ax.set_xlim(-1.18, 1.18)
    ax.set_ylim(-1.35, 1.18)
    ax.set_aspect('equal')
    ax.set_xlabel('Re(z)', fontsize=11)
    ax.set_ylabel('Im(z)', fontsize=11)


# ── 4. Create animation ─────────────────────────────────────────
n_frames = len(frames)
# Each frame stays for 2 seconds (500ms interval × 4 repeats → we just set interval)
anim = FuncAnimation(fig, draw_frame, frames=n_frames,
                     interval=2000, repeat=True)

save_path = 'C:/Users/Admin/Downloads/poincare_embedding_animation.gif'
print(f"Rendering {n_frames} frames...")
anim.save(save_path, writer=PillowWriter(fps=0.7), dpi=120)
print(f"Animation saved to: {save_path}")
plt.close()

# Also save each frame as a separate PNG for reference
print("Saving individual frames...")
for i in range(n_frames):
    fig2, ax2_unused = plt.subplots(figsize=(9, 9))
    plt.close(fig2)

fig_frames, ax_f = plt.subplots(figsize=(9, 9))
placed_leaves.clear()
drawn_arcs.clear()
split_idx[0] = 0

for i in range(n_frames):
    draw_frame(i)
    fig.savefig(f'C:/Users/Admin/Downloads/poincare_frame_{i:02d}.png',
                dpi=100, bbox_inches='tight')
plt.close('all')

print(f"Done! {n_frames} individual frames saved as poincare_frame_XX.png")
