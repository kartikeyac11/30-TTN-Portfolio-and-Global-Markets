"""
Tensor Network Contraction Animation
======================================
Visualises the two-pass algorithm on a small 4-asset binary tree:

  Phase 1 — Bottom-Up contraction (leaves → root)  → computes Z
  Phase 2 — Top-Down environment   (root → leaves)  → computes marginals

Saves:  tn_contraction_animation.gif
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.animation import FuncAnimation, PillowWriter

# ═══════════════════════════════════════════════════════════════
# 1. TREE LAYOUT  (4 leaves, 3 internal nodes, 1 root)
# ═══════════════════════════════════════════════════════════════
#
#              Root (6)
#             /        \
#          I1 (4)     I2 (5)
#         /    \      /    \
#       L0     L1   L2     L3
#      AAPL  MSFT  XOM    JPM
#
# Node positions (x, y) for plotting
node_pos = {
    0: (-3.0, 0.0),   # L0  AAPL
    1: (-1.0, 0.0),   # L1  MSFT
    2: ( 1.0, 0.0),   # L2  XOM
    3: ( 3.0, 0.0),   # L3  JPM
    4: (-2.0, 2.0),   # I1
    5: ( 2.0, 2.0),   # I2
    6: ( 0.0, 4.0),   # Root
}

node_names = {
    0: 'AAPL', 1: 'MSFT', 2: 'XOM', 3: 'JPM',
    4: '$T_1$', 5: '$T_2$', 6: 'Root',
}

node_types = {
    0: 'leaf', 1: 'leaf', 2: 'leaf', 3: 'leaf',
    4: 'internal', 5: 'internal', 6: 'root',
}

edges = [(0, 4), (1, 4), (2, 5), (3, 5), (4, 6), (5, 6)]

# Children mapping
children = {4: [0, 1], 5: [2, 3], 6: [4, 5]}

# Dummy tensor "bars" — small arrays to show visually
# Leaf tensors: 1-D vector (5 modes for visual)
# Internal tensors: 3-index (parent, left, right)
# Root tensor: 2-index (left, right)
np.random.seed(7)
D = 5
tensors = {
    0: np.abs(np.random.randn(D)) + 0.3,
    1: np.abs(np.random.randn(D)) + 0.3,
    2: np.abs(np.random.randn(D)) + 0.3,
    3: np.abs(np.random.randn(D)) + 0.3,
    4: np.abs(np.random.randn(D, D, D)) + 0.1,
    5: np.abs(np.random.randn(D, D, D)) + 0.1,
    6: np.abs(np.random.randn(D, D)) + 0.1,
}

# ═══════════════════════════════════════════════════════════════
# 2. DEFINE ANIMATION FRAMES
# ═══════════════════════════════════════════════════════════════

# Colors
C_IDLE      = '#E0E0E0'   # grey — not yet processed
C_ACTIVE    = '#FFEB3B'   # yellow — currently being processed
C_CONTRACT  = '#4CAF50'   # green — contracted (bottom-up done)
C_ENV       = '#2196F3'   # blue  — environment computed (top-down done)
C_MARGINAL  = '#E91E63'   # pink  — marginal ready
C_EDGE      = '#BDBDBD'
C_EDGE_ACTIVE = '#FF5722'
C_EDGE_DONE = '#4CAF50'
C_ENV_EDGE  = '#2196F3'

frames = []

# --- Phase 0: Initial state ---
frames.append({
    'phase': 'init',
    'title': 'Tensor Network — Initial State',
    'subtitle': '4 assets on a binary tree.  Each node holds a local tensor.\n'
                'Goal: compute partition function Z and single-site marginals.',
    'node_colors': {i: C_IDLE for i in range(7)},
    'edge_colors': {e: C_EDGE for e in edges},
    'active_edges': [],
    'annotations': {},
    'bar_nodes': [],
})

# --- Phase 1: Bottom-Up Contraction ---

# Step 1a: Contract leaf 0 (trivial copy)
frames.append({
    'phase': 'bottom_up',
    'title': 'Bottom-Up Contraction — Step 1',
    'subtitle': 'Leaf AAPL: $C_0[n] = T_0[n]$  (copy local tensor)\n'
                'Leaf MSFT: $C_1[n] = T_1[n]$  (copy local tensor)',
    'node_colors': {0: C_ACTIVE, 1: C_ACTIVE, 2: C_IDLE, 3: C_IDLE,
                    4: C_IDLE, 5: C_IDLE, 6: C_IDLE},
    'edge_colors': {e: C_EDGE for e in edges},
    'active_edges': [],
    'annotations': {0: '$C_0$', 1: '$C_1$'},
    'bar_nodes': [0, 1],
})

# Step 1b: Leaves 0,1 contracted
frames.append({
    'phase': 'bottom_up',
    'title': 'Bottom-Up Contraction — Step 2',
    'subtitle': 'Leaf XOM: $C_2[n] = T_2[n]$\n'
                'Leaf JPM: $C_3[n] = T_3[n]$',
    'node_colors': {0: C_CONTRACT, 1: C_CONTRACT, 2: C_ACTIVE, 3: C_ACTIVE,
                    4: C_IDLE, 5: C_IDLE, 6: C_IDLE},
    'edge_colors': {e: C_EDGE for e in edges},
    'active_edges': [],
    'annotations': {0: '$C_0$', 1: '$C_1$', 2: '$C_2$', 3: '$C_3$'},
    'bar_nodes': [0, 1, 2, 3],
})

# Step 2a: All leaves done
frames.append({
    'phase': 'bottom_up',
    'title': 'Bottom-Up Contraction — Step 3',
    'subtitle': 'All leaves contracted. Now absorb children into $T_1$:\n'
                '$C_4[n_p] = \\sum_{n_l, n_r} T_1[n_p, n_l, n_r] \\cdot C_0[n_l] \\cdot C_1[n_r]$',
    'node_colors': {0: C_CONTRACT, 1: C_CONTRACT, 2: C_CONTRACT, 3: C_CONTRACT,
                    4: C_ACTIVE, 5: C_IDLE, 6: C_IDLE},
    'edge_colors': {(0, 4): C_EDGE_ACTIVE, (1, 4): C_EDGE_ACTIVE,
                    (2, 5): C_EDGE, (3, 5): C_EDGE,
                    (4, 6): C_EDGE, (5, 6): C_EDGE},
    'active_edges': [(0, 4), (1, 4)],
    'annotations': {0: '$C_0$', 1: '$C_1$', 2: '$C_2$', 3: '$C_3$',
                    4: 'contracting...'},
    'bar_nodes': [0, 1, 2, 3],
})

# Step 2b: I1 contracted, now do I2
frames.append({
    'phase': 'bottom_up',
    'title': 'Bottom-Up Contraction — Step 4',
    'subtitle': '$C_4$ computed (absorbed AAPL + MSFT). Now contract $T_2$:\n'
                '$C_5[n_p] = \\sum_{n_l, n_r} T_2[n_p, n_l, n_r] \\cdot C_2[n_l] \\cdot C_3[n_r]$',
    'node_colors': {0: C_CONTRACT, 1: C_CONTRACT, 2: C_CONTRACT, 3: C_CONTRACT,
                    4: C_CONTRACT, 5: C_ACTIVE, 6: C_IDLE},
    'edge_colors': {(0, 4): C_EDGE_DONE, (1, 4): C_EDGE_DONE,
                    (2, 5): C_EDGE_ACTIVE, (3, 5): C_EDGE_ACTIVE,
                    (4, 6): C_EDGE, (5, 6): C_EDGE},
    'active_edges': [(2, 5), (3, 5)],
    'annotations': {4: '$C_4$', 5: 'contracting...'},
    'bar_nodes': [0, 1, 2, 3, 4],
})

# Step 3: Root contraction
frames.append({
    'phase': 'bottom_up',
    'title': 'Bottom-Up Contraction — Step 5',
    'subtitle': '$C_5$ computed (absorbed XOM + JPM). Now contract Root:\n'
                '$Z = \\sum_{n_l, n_r} T_{\\mathrm{root}}[n_l, n_r] \\cdot C_4[n_l] \\cdot C_5[n_r]$',
    'node_colors': {0: C_CONTRACT, 1: C_CONTRACT, 2: C_CONTRACT, 3: C_CONTRACT,
                    4: C_CONTRACT, 5: C_CONTRACT, 6: C_ACTIVE},
    'edge_colors': {(0, 4): C_EDGE_DONE, (1, 4): C_EDGE_DONE,
                    (2, 5): C_EDGE_DONE, (3, 5): C_EDGE_DONE,
                    (4, 6): C_EDGE_ACTIVE, (5, 6): C_EDGE_ACTIVE},
    'active_edges': [(4, 6), (5, 6)],
    'annotations': {4: '$C_4$', 5: '$C_5$', 6: 'contracting...'},
    'bar_nodes': [0, 1, 2, 3, 4, 5],
})

# Step 4: Z computed
frames.append({
    'phase': 'bottom_up',
    'title': 'Bottom-Up Contraction — Complete!',
    'subtitle': '$Z = \\sum_{n_l,n_r} T_{\\mathrm{root}}[n_l,n_r] \\cdot C_4[n_l] \\cdot C_5[n_r]$\n'
                'Partition function computed:  $\\ln Z$ = result.   Free energy $F = -T \\ln Z$.',
    'node_colors': {0: C_CONTRACT, 1: C_CONTRACT, 2: C_CONTRACT, 3: C_CONTRACT,
                    4: C_CONTRACT, 5: C_CONTRACT, 6: C_CONTRACT},
    'edge_colors': {e: C_EDGE_DONE for e in edges},
    'active_edges': [],
    'annotations': {6: '$\\ln Z$ ✓'},
    'bar_nodes': [0, 1, 2, 3, 4, 5, 6],
})

# --- Phase 2: Top-Down Environment ---

# Separator frame
frames.append({
    'phase': 'transition',
    'title': 'Phase 2 — Top-Down Environment',
    'subtitle': 'Now compute environment tensors $E_i[n]$.\n'
                '$E_i$ = contribution of everything EXCEPT node $i$\'s subtree.\n'
                'Needed to get single-site marginals: $P_i[n] \\propto C_i[n] \\cdot E_i[n]$.',
    'node_colors': {i: C_CONTRACT for i in range(7)},
    'edge_colors': {e: C_EDGE for e in edges},
    'active_edges': [],
    'annotations': {},
    'bar_nodes': [],
})

# Step E1: Root environment = 1
frames.append({
    'phase': 'top_down',
    'title': 'Top-Down Environment — Step 1',
    'subtitle': 'Root environment is trivial: $E_{\\mathrm{root}} = 1$\n'
                '(Nothing exists outside the root.)',
    'node_colors': {0: C_CONTRACT, 1: C_CONTRACT, 2: C_CONTRACT, 3: C_CONTRACT,
                    4: C_CONTRACT, 5: C_CONTRACT, 6: C_ENV},
    'edge_colors': {e: C_EDGE for e in edges},
    'active_edges': [],
    'annotations': {6: '$E_6 = 1$'},
    'bar_nodes': [],
})

# Step E2: Push to I1, I2
frames.append({
    'phase': 'top_down',
    'title': 'Top-Down Environment — Step 2',
    'subtitle': 'Push environment to children of Root:\n'
                '$E_4[n_l] = \\sum_{n_r} T_{\\mathrm{root}}[n_l, n_r] \\cdot C_5[n_r]$\n'
                '$E_5[n_r] = \\sum_{n_l} T_{\\mathrm{root}}[n_l, n_r] \\cdot C_4[n_l]$',
    'node_colors': {0: C_CONTRACT, 1: C_CONTRACT, 2: C_CONTRACT, 3: C_CONTRACT,
                    4: C_ACTIVE, 5: C_ACTIVE, 6: C_ENV},
    'edge_colors': {(0, 4): C_EDGE, (1, 4): C_EDGE,
                    (2, 5): C_EDGE, (3, 5): C_EDGE,
                    (4, 6): C_ENV_EDGE, (5, 6): C_ENV_EDGE},
    'active_edges': [(4, 6), (5, 6)],
    'annotations': {6: '$E_6$', 4: 'computing $E_4$...', 5: 'computing $E_5$...'},
    'bar_nodes': [],
})

# Step E3: I1, I2 have environments
frames.append({
    'phase': 'top_down',
    'title': 'Top-Down Environment — Step 3',
    'subtitle': '$E_4$ uses sibling $C_5$ to capture "right half of tree".\n'
                '$E_5$ uses sibling $C_4$ to capture "left half of tree".\n'
                'Now push from $T_1$ to leaves AAPL, MSFT...',
    'node_colors': {0: C_CONTRACT, 1: C_CONTRACT, 2: C_CONTRACT, 3: C_CONTRACT,
                    4: C_ENV, 5: C_ENV, 6: C_ENV},
    'edge_colors': {(0, 4): C_EDGE, (1, 4): C_EDGE,
                    (2, 5): C_EDGE, (3, 5): C_EDGE,
                    (4, 6): C_ENV_EDGE, (5, 6): C_ENV_EDGE},
    'active_edges': [],
    'annotations': {4: '$E_4$ ✓', 5: '$E_5$ ✓'},
    'bar_nodes': [],
})

# Step E4: Push to leaves from I1
frames.append({
    'phase': 'top_down',
    'title': 'Top-Down Environment — Step 4',
    'subtitle': 'Push from $T_1$ to leaves:\n'
                '$E_0[n_0] = \\sum_{n_p, n_1} T_1[n_p, n_0, n_1] \\cdot E_4[n_p] \\cdot C_1[n_1]$\n'
                '$E_1[n_1] = \\sum_{n_p, n_0} T_1[n_p, n_0, n_1] \\cdot E_4[n_p] \\cdot C_0[n_0]$',
    'node_colors': {0: C_ACTIVE, 1: C_ACTIVE, 2: C_CONTRACT, 3: C_CONTRACT,
                    4: C_ENV, 5: C_ENV, 6: C_ENV},
    'edge_colors': {(0, 4): C_ENV_EDGE, (1, 4): C_ENV_EDGE,
                    (2, 5): C_EDGE, (3, 5): C_EDGE,
                    (4, 6): C_ENV_EDGE, (5, 6): C_ENV_EDGE},
    'active_edges': [(0, 4), (1, 4)],
    'annotations': {0: 'computing $E_0$', 1: 'computing $E_1$', 4: '$E_4$'},
    'bar_nodes': [],
})

# Step E5: Push to leaves from I2
frames.append({
    'phase': 'top_down',
    'title': 'Top-Down Environment — Step 5',
    'subtitle': 'Push from $T_2$ to leaves:\n'
                '$E_2[n_2] = \\sum_{n_p, n_3} T_2[n_p, n_2, n_3] \\cdot E_5[n_p] \\cdot C_3[n_3]$\n'
                '$E_3[n_3] = \\sum_{n_p, n_2} T_2[n_p, n_2, n_3] \\cdot E_5[n_p] \\cdot C_2[n_2]$',
    'node_colors': {0: C_ENV, 1: C_ENV, 2: C_ACTIVE, 3: C_ACTIVE,
                    4: C_ENV, 5: C_ENV, 6: C_ENV},
    'edge_colors': {(0, 4): C_ENV_EDGE, (1, 4): C_ENV_EDGE,
                    (2, 5): C_ENV_EDGE, (3, 5): C_ENV_EDGE,
                    (4, 6): C_ENV_EDGE, (5, 6): C_ENV_EDGE},
    'active_edges': [(2, 5), (3, 5)],
    'annotations': {2: 'computing $E_2$', 3: 'computing $E_3$', 5: '$E_5$'},
    'bar_nodes': [],
})

# Step E6: All environments done
frames.append({
    'phase': 'top_down',
    'title': 'Top-Down Environment — Complete!',
    'subtitle': 'All environments computed.  Every leaf now has both:\n'
                '• Contracted tensor $C_i[n]$ (from bottom-up)\n'
                '• Environment tensor $E_i[n]$ (from top-down)',
    'node_colors': {i: C_ENV for i in range(7)},
    'edge_colors': {e: C_ENV_EDGE for e in edges},
    'active_edges': [],
    'annotations': {i: '$E_i$ ✓' for i in range(7)},
    'bar_nodes': [],
})

# --- Phase 3: Marginals ---
frames.append({
    'phase': 'marginals',
    'title': 'Marginal Computation',
    'subtitle': 'For each leaf asset $i$:\n'
                '$P_i[n] = \\frac{C_i[n] \\cdot E_i[n]}{\\sum_{n\'} C_i[n\'] \\cdot E_i[n\']}$\n'
                'These marginals → mean angles → portfolio weights!',
    'node_colors': {0: C_MARGINAL, 1: C_MARGINAL, 2: C_MARGINAL, 3: C_MARGINAL,
                    4: C_ENV, 5: C_ENV, 6: C_ENV},
    'edge_colors': {e: C_ENV_EDGE for e in edges},
    'active_edges': [],
    'annotations': {0: '$P_0[n]$', 1: '$P_1[n]$', 2: '$P_2[n]$', 3: '$P_3[n]$'},
    'bar_nodes': [0, 1, 2, 3],
    'show_marginals': True,
})

# Final summary
frames.append({
    'phase': 'done',
    'title': 'Tensor Network Contraction — Summary',
    'subtitle': 'Bottom-Up (green ↑): contract leaves into root → $\\ln Z$\n'
                'Top-Down (blue ↓): push environments root to leaves → $E_i$\n'
                'Combine: $P_i \\propto C_i \\cdot E_i$ → angles → weights',
    'node_colors': {0: C_MARGINAL, 1: C_MARGINAL, 2: C_MARGINAL, 3: C_MARGINAL,
                    4: C_CONTRACT, 5: C_CONTRACT, 6: C_CONTRACT},
    'edge_colors': {e: '#757575' for e in edges},
    'active_edges': [],
    'annotations': {0: '$w_0$', 1: '$w_1$', 2: '$w_2$', 3: '$w_3$',
                    6: '$\\ln Z$'},
    'bar_nodes': [0, 1, 2, 3],
    'show_marginals': True,
})


# ═══════════════════════════════════════════════════════════════
# 3. DRAWING FUNCTION
# ═══════════════════════════════════════════════════════════════

fig, ax = plt.subplots(figsize=(12, 9))


def draw_frame(frame_idx):
    ax.clear()
    f = frames[frame_idx]

    # ── Phase indicator bar at top ──
    phase_colors = {
        'init': '#9E9E9E', 'bottom_up': '#4CAF50', 'transition': '#FFC107',
        'top_down': '#2196F3', 'marginals': '#E91E63', 'done': '#9C27B0'
    }
    phase_labels = {
        'init': 'INITIAL', 'bottom_up': 'BOTTOM-UP ↑', 'transition': 'TRANSITION',
        'top_down': 'TOP-DOWN ↓', 'marginals': 'MARGINALS', 'done': 'COMPLETE'
    }

    bar_color = phase_colors.get(f['phase'], '#9E9E9E')
    ax.axhspan(5.6, 6.0, color=bar_color, alpha=0.3, zorder=0)
    ax.text(0, 5.8, phase_labels.get(f['phase'], ''),
            ha='center', va='center', fontsize=12, fontweight='bold',
            color=bar_color)

    # ── Draw edges ──
    for (n1, n2) in edges:
        x1, y1 = node_pos[n1]
        x2, y2 = node_pos[n2]
        ec = f['edge_colors'].get((n1, n2), C_EDGE)
        lw = 4 if (n1, n2) in f.get('active_edges', []) else 2
        ax.plot([x1, x2], [y1, y2], color=ec, linewidth=lw, zorder=1,
                solid_capstyle='round')

        # Arrow for active edges
        if (n1, n2) in f.get('active_edges', []):
            mx, my = (x1 + x2) / 2, (y1 + y2) / 2
            if f['phase'] == 'bottom_up':
                # Arrow pointing up (child → parent)
                dx, dy = (x2 - x1) * 0.15, (y2 - y1) * 0.15
            else:
                # Arrow pointing down (parent → child)
                dx, dy = (x1 - x2) * 0.15, (y1 - y2) * 0.15
            ax.annotate('', xy=(mx + dx, my + dy), xytext=(mx - dx, my - dy),
                        arrowprops=dict(arrowstyle='->', color=ec,
                                        linewidth=2.5, mutation_scale=20),
                        zorder=3)

    # ── Draw nodes ──
    for nid in range(7):
        x, y = node_pos[nid]
        nc = f['node_colors'].get(nid, C_IDLE)
        ntype = node_types[nid]

        if ntype == 'leaf':
            size = 0.45
            circle = plt.Circle((x, y), size, facecolor=nc,
                                edgecolor='black', linewidth=2, zorder=4)
            ax.add_patch(circle)
            ax.text(x, y, node_names[nid], ha='center', va='center',
                    fontsize=10, fontweight='bold', zorder=5)
        elif ntype == 'internal':
            rect = FancyBboxPatch((x - 0.55, y - 0.35), 1.1, 0.7,
                                   boxstyle='round,pad=0.1',
                                   facecolor=nc, edgecolor='black',
                                   linewidth=2, zorder=4)
            ax.add_patch(rect)
            ax.text(x, y, node_names[nid], ha='center', va='center',
                    fontsize=13, fontweight='bold', zorder=5)
        else:  # root
            size = 0.55
            circle = plt.Circle((x, y), size, facecolor=nc,
                                edgecolor='black', linewidth=2.5, zorder=4)
            ax.add_patch(circle)
            ax.text(x, y, 'Root', ha='center', va='center',
                    fontsize=11, fontweight='bold', zorder=5)

        # Annotations
        ann = f.get('annotations', {}).get(nid, '')
        if ann:
            ax.text(x, y - 0.7, ann, ha='center', va='top',
                    fontsize=10, fontstyle='italic',
                    bbox=dict(boxstyle='round,pad=0.15', fc='white',
                              ec='gray', alpha=0.9),
                    zorder=6)

    # ── Tensor bars (mini bar-chart beneath leaves) ──
    show_marg = f.get('show_marginals', False)
    for nid in f.get('bar_nodes', []):
        if node_types[nid] != 'leaf':
            continue
        x, y_base = node_pos[nid]
        y_off = -1.4
        bar_w = 0.08
        vals = tensors[nid] / tensors[nid].max()

        if show_marg:
            # Fake marginal: product of two random-ish things, normalised
            marg = vals * (np.abs(np.random.RandomState(nid + 100).randn(D)) + 0.3)
            marg = marg / marg.sum()
            for k, v in enumerate(marg):
                bx = x + (k - D / 2) * bar_w * 1.5
                ax.bar(bx, v * 1.2, width=bar_w, bottom=y_off,
                       color='#E91E63', edgecolor='black', linewidth=0.5,
                       zorder=4, alpha=0.85)
            ax.text(x, y_off - 0.25, '$P_i[n]$', ha='center', fontsize=8,
                    color='#C2185B', fontweight='bold')
        else:
            for k, v in enumerate(vals):
                bx = x + (k - D / 2) * bar_w * 1.5
                ax.bar(bx, v * 0.6, width=bar_w, bottom=y_off,
                       color='#81C784', edgecolor='black', linewidth=0.5,
                       zorder=4, alpha=0.8)
            ax.text(x, y_off - 0.25, '$C_i[n]$', ha='center', fontsize=8,
                    color='#2E7D32')

    # ── Bond labels on edges ──
    bond_labels = {
        (0, 4): '$n_0$', (1, 4): '$n_1$', (2, 5): '$n_2$', (3, 5): '$n_3$',
        (4, 6): '$n_L$', (5, 6): '$n_R$',
    }
    for (n1, n2), label in bond_labels.items():
        x1, y1 = node_pos[n1]
        x2, y2 = node_pos[n2]
        mx, my = (x1 + x2) / 2 + 0.25, (y1 + y2) / 2
        ax.text(mx, my, label, ha='center', va='center', fontsize=8,
                color='#555', alpha=0.6, zorder=2)

    # ── Depth labels ──
    for depth, y_val, label in [(0, 4.0, 'Depth 0'), (1, 2.0, 'Depth 1'), (2, 0.0, 'Depth 2 (leaves)')]:
        ax.text(-4.8, y_val, label, ha='left', va='center', fontsize=9,
                color='gray', fontstyle='italic', alpha=0.5)

    # ── Up / Down arrows on sides ──
    if f['phase'] == 'bottom_up':
        ax.annotate('', xy=(-4.5, 4.5), xytext=(-4.5, -0.5),
                    arrowprops=dict(arrowstyle='->', color=C_CONTRACT,
                                    linewidth=3, mutation_scale=25),
                    zorder=1)
        ax.text(-4.5, 2.0, 'CONTRACT\n↑', ha='center', va='center',
                fontsize=10, color=C_CONTRACT, fontweight='bold', alpha=0.5,
                rotation=90)
    elif f['phase'] == 'top_down':
        ax.annotate('', xy=(4.5, -0.5), xytext=(4.5, 4.5),
                    arrowprops=dict(arrowstyle='->', color=C_ENV,
                                    linewidth=3, mutation_scale=25),
                    zorder=1)
        ax.text(4.5, 2.0, 'ENVIRONMENT\n↓', ha='center', va='center',
                fontsize=10, color=C_ENV, fontweight='bold', alpha=0.5,
                rotation=90)

    # ── Title & subtitle ──
    ax.set_title(f['title'], fontsize=16, fontweight='bold', pad=30)
    ax.text(0, -2.5, f['subtitle'], ha='center', va='top',
            fontsize=11, fontstyle='italic',
            bbox=dict(boxstyle='round,pad=0.4', fc='lightyellow',
                      ec='gray', alpha=0.95),
            linespacing=1.5)

    # ── Step counter ──
    ax.text(4.8, 5.5, f'Frame {frame_idx + 1}/{len(frames)}',
            ha='right', va='top', fontsize=10,
            bbox=dict(boxstyle='round', fc='white', ec='gray'))

    # ── Legend ──
    legend_items = [
        mpatches.Patch(color=C_IDLE, label='Not processed'),
        mpatches.Patch(color=C_ACTIVE, label='Currently active'),
        mpatches.Patch(color=C_CONTRACT, label='Contracted (C)'),
        mpatches.Patch(color=C_ENV, label='Environment (E)'),
        mpatches.Patch(color=C_MARGINAL, label='Marginal (P)'),
    ]
    ax.legend(handles=legend_items, loc='upper right', fontsize=8,
              framealpha=0.9)

    ax.set_xlim(-5.2, 5.2)
    ax.set_ylim(-3.5, 6.2)
    ax.set_aspect('equal')
    ax.axis('off')


# ═══════════════════════════════════════════════════════════════
# 4. RENDER
# ═══════════════════════════════════════════════════════════════
n_frames = len(frames)
print(f"Rendering {n_frames} frames...")

anim = FuncAnimation(fig, draw_frame, frames=n_frames,
                     interval=2500, repeat=True)

save_path = 'C:/Users/Admin/Downloads/tn_contraction_animation.gif'
anim.save(save_path, writer=PillowWriter(fps=0.5), dpi=120)
print(f"Animation saved to: {save_path}")
plt.close()
print("Done!")
